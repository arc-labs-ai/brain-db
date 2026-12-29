# 09. Vector Indexes

> **TL;DR.** A recall's memory-vector lane reads one exact space generation through up to three structures: the **exact scan** over the space's sealed vector frames, a **RAM ANN** (`MemoryAnn`, an `hnsw_rs` graph built on demand and never persisted), and an **on-disk IVF + RaBitQ index** (`DiskIvf`) for spaces whose RAM ANN can never fit. Which structures a generation builds is decided in bytes against the shard's vector budget, never in row counts. Which one a recall uses is decided per query by the planner: the cheaper path by measured estimate, bounded by the lane's deadline share. The executor runs exactly the planned path. An approximate path marks the frame `SemanticApproximate`; a path stopped at its share marks it `SemanticPartial`. QUERY_EXPLAIN prints the plan, and the recall trace reports the plan beside what executed. No index is trusted for a result: every candidate is re-read from the query's records snapshot and scored exactly from its sealed vector, so an index can miss a row but never return a wrong one.

## Status

| Field | Value |
|---|---|
| Status | Exact scan and RAM ANN built; disk IVF specified ([`07_hnsw_pq.md`](07_hnsw_pq.md)) with its codes, list values, chunk store and page reads built and not yet wired into a recall |
| Audience | Implementers of the vector lane, the planner and the recall trace; capacity planners |
| Voice | Normative |
| Depends on | [01. System Architecture](../01_architecture/00_purpose.md), [02. Data Model](../02_data_model/00_purpose.md), [08. Storage](../08_storage/00_purpose.md) |
| Referenced by | [12. Query Optimizer](../12_query_optimizer/00_purpose.md), [15. Background Workers](../15_background_workers/00_purpose.md) |

## What this chapter covers

| File | Subject |
|---|---|
| this file | the tiers, the planner's choice, markers, trace and budgets |
| [`01_hnsw_basics.md`](01_hnsw_basics.md) | HNSW and its parameters, as used by the RAM ANN and the shard-level corpora |
| [`02_hnsw_operations.md`](02_hnsw_operations.md) | insert, probe and retire on the RAM ANN; the shard-level HNSW's operations |
| [`03_hnsw_lifecycle.md`](03_hnsw_lifecycle.md) | when each structure is built, dropped and rebuilt |
| [`04_concurrency.md`](04_concurrency.md), [`05_filtering.md`](05_filtering.md) | concurrency and filtering |
| [`06_persistence.md`](06_persistence.md) | the tiers' persistence, crash recovery and the shared budget |
| [`07_hnsw_pq.md`](07_hnsw_pq.md) | the disk IVF: RaBitQ codes, the probe, the cost model and its trace |
| [`08_failure_modes.md`](08_failure_modes.md) | failure modes |

**Out of scope.** Where a vector's bytes live and how they are sealed is
[08.03 §7](../08_storage/03_write_path.md). How RECALL fuses the lanes is
[05. Operations](../05_operations/00_purpose.md). The rest of the query
plan is [12. Query Optimizer](../12_query_optimizer/00_purpose.md).

## 1. The source of truth

A memory's vector lives only in its space's append-only vector frames,
sealed under its subject's key or the space payload key
([08.03 §7a](../08_storage/03_write_path.md)). Membership, liveness and the
embedding model are the memory's row in `MEMORIES_TABLE`. Every vector index
is derived from those two and can be rebuilt from them. Plaintext vectors and
decrypted codes live only in RAM, and no index is read through `mmap`.

A memory enters the semantic lane when its memory-vector record commits,
after ENCODE has acknowledged ([08.03 §7, §9](../08_storage/03_write_path.md)).
An index that has not admitted a committed row yet can only miss it.

## 2. The tiers of a generation

| Tier | Structure | Resident | Persisted | Result |
|---|---|---|---|---|
| **Exact** | none: scan the generation's vector frames | the slot's warm set | nothing to persist | exact |
| **RAM ANN** | `MemoryAnn`: `hnsw_rs` graph whose nodes hold 8-bit RaBitQ codes | the whole graph, `ann_bytes_per_node` = code record + half-width + `2·m × 16` bytes per node (1,556 B at `VECTOR_DIM` 1024, `m` 16) | no; `Absent` after a restart, rebuilt on demand | approximate candidates, exact re-scores |
| **Disk IVF** | `DiskIvf`: resident centroids and list directory over sealed 1-bit RaBitQ code chunks | about 2 B per memory, plus cached chunks and tails | yes; manifest and chunk segments beside the space's lexical indexes | approximate candidates, exact rerank from the frames |

Rules ([`06_persistence.md §2`](06_persistence.md)):

- **No index** while the exact scan is the cheaper path. The planner asks
  for one (`ann_wanted`) only when a scan's estimate is dearer than a probe's
  by more than recall-to-recall noise, or does not fit its share.
- **RAM ANN** when the generation's rows × node bytes fit what the shard's
  budget has not reserved for other generations. Rows × node bytes above the
  budget's capacity less its pinned bytes are `Refused` before any build work,
  and the plan's EXPLAIN carries the refusal.
- **Disk IVF** when they can never fit the budget, or the budget refuses the
  RAM ANN (`OverBudget`).
- **Back to RAM ANN** only at half the budget; the factor of two bounds
  rebuild work at O(1) amortised per row.

A tier says which structures exist. It never says which one runs.

## 3. The planner chooses the cheaper path

Each recall's memory-vector lane is planned before it executes
(`brain-planner` `query/vector_access.rs`). The plan reads O(1) values: the
generation's rows, each index's state, the shard's measured costs, and the
time the request has left.

| Path | Structure | When planned |
|---|---|---|
| `exact` | exact scan | no cost measured yet (the scan is how it is learned), or no ready index is cheaper and the scan fits its share |
| `ann` | RAM ANN | the index is `Ready`, the read is unfiltered, the beam fits what the index runs, and the probe is estimated cheaper than the scan |
| `ivf` | disk IVF | the index is `Ready` or `Loading` and `ivf(p)` is the cheapest estimate; `p` is the largest list count that fits the share |
| `exact-bounded` | exact scan | nothing cheaper is ready and the scan does not fit its share: rows are scored until the share ends |

Estimates come from per-shard measured running means, never from literal
per-row costs: `exact_row`, `ann_probe` and the rest of execution today, and
`io_round`, `chunk_byte`, `rerank_row`, `record_row` and `manifest_load` for
the disk path ([`07_hnsw_pq.md §5`](07_hnsw_pq.md)). The lane's share is the
request's time left minus the measured rest of execution; it bounds a path
and never selects one.

A read that admits rows the index does not hold (a row predicate, or a
memory state other than current) never probes an index and never asks for
one. A beam wider than the index runs is never planned; the scan runs
instead.

**The executor runs exactly the planned path.** It never swaps paths, never
re-checks a row count and never refuses a recall because the space grew.
Its only early stop is the share's end, reported as incomplete.

## 4. What the caller is told

| Marker on the recall frame | Meaning |
|---|---|
| none | an exact path scored every row |
| `SemanticApproximate` | the lane's candidates came from an approximate index (`ann` or `ivf`); ranks and scores of returned memories are exact |
| `SemanticPartial` | the lane read part of the space: an exact path stopped at its share, or an `ivf` path's share ended before its rerank |
| `SemanticUnavailable` | no semantic lane ran (embedder down) |
| `SlotsPartial` | binding the cue's subject slots stopped at its share or work allowance before every slot was bound |

Precedence, most information lost first: `SemanticUnavailable`,
`SemanticPartial`, `SlotsPartial`, `SemanticApproximate`, `GraphWalk`.

## 5. Planned versus executed

**QUERY_EXPLAIN** prints the planned access line:

```
Access strategy=Vector path=ann ef=64 rows=10000 estimate_us=… share_us=… regime=unfiltered
Access strategy=Vector path=ivf lists=12/487 rerank_est=38 io_rounds=2 estimate_us=… share_us=…
```

**The recall trace** reports, per `space_reads[]` entry, both sides:

| Side | Fields |
|---|---|
| planned | `path`, `regime` (`Unfiltered`, `ScanFiltered`, `OverMatches`, `MatchAware`, `Deepened`), `ef`, `rows`, `estimate_micros`, `share_micros`, `index_wanted` |
| executed | `strategy` (`Rescore` for exact paths, `ResidentHnsw` for `ann`, `DiskIvf` for `ivf`), `coverage` (`Covered` when the path ran to its end, `Behind` when it stopped at its share), `rows_visited`, `rows_scored`, `frames_opened`, `latency_micros` |

The disk path adds `lists_read`, `chunks_opened`, `codes_scored`,
`rows_reranked`, `bytes_read`, `cache_hits` and `io_wait_us`
([`07_hnsw_pq.md §7`](07_hnsw_pq.md)). The executed path always equals the
planned path; the trace shows both so a reader can compare estimate with
latency.

## 6. Budgets

| Budget | Sized from | Charges |
|---|---|---|
| shard vector budget | the machine's graph-cache share per shard (`MachineBounds::space_graph_cache_bytes_per_store`) | RAM ANN nodes; disk IVF manifests, tails and cached chunks ([`06_persistence.md §8`](06_persistence.md)) |
| slot warm budget | the slot's page cache | the warm statement-vector, answered-question and entity sets ([`06_persistence.md §9`](06_persistence.md)) |
| lane deadline share | the request's time left minus the measured rest of execution | the vector lane's run time |
| lane depth | `VECTOR_CANDIDATES` = the lexical lane's candidate depth (fusion weighs ranked lanes symmetrically) | the candidates the lane hands fusion |

Every resident reservation is RAII and released when its structure drops.
A RAM ANN refused by the budget first evicts finished indexes last probed
before it began, least recently probed first; when nothing colder remains it
moves to `OverBudget`, which is retryable once other indexes release bytes.
An index whose rows × node bytes exceed the budget's capacity less its pinned
bytes is refused before its build (`Refused`) and wanted again once its rows
fit. The budget is never exceeded.

## 7. The shard-level HNSW corpora

Each shard also holds HNSW corpora over its namespace store: memory, entity,
statement, HyPE question and statement question, with the memory graph
snapshotted into snapshot bundles. Files 01–03 specify them where they
differ from the RAM ANN. No exact-space read reaches them: exact-space
recall reads the tiers above, and its statement-vector, answered-question and
entity lanes read the warm sets of [`06_persistence.md §9`](06_persistence.md).

---

*Continue to [`01_hnsw_basics.md`](01_hnsw_basics.md) for HNSW basics.*
