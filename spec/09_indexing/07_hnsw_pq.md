# 09.07 The Disk Vector Index: IVF + RaBitQ

> **TL;DR.** A space too large for its memory-vector index to stay in RAM is
> served by an on-disk IVF index. Its list centroids and directory are
> resident (about 2 B per memory). Its posting lists hold 1-bit RaBitQ codes in
> chunks sealed under each subject's key. A probe reads the planned lists in
> one batched I/O round and the full vectors of the rerank set in a second.
> RaBitQ's error bound picks the rerank set. Every candidate is reranked
> exactly from its sealed vector and re-read from the query's records
> snapshot, so the index can miss a row but never vouch for one.

## Status

| Field | Value |
|---|---|
| Status | Specified; the intended design for spaces past the RAM budget |
| Audience | Implementers of the disk tier, the planner and the recall trace; capacity planners |
| Voice | Normative |
| Depends on | [09.06 Persistence](06_persistence.md), [08.03 Write Path](../08_storage/03_write_path.md) |

Product quantization is not part of Brain. RaBitQ replaces it.

## 1. Tiers and the planner

A space generation's memory vectors are reachable through up to three
structures ([`06_persistence.md §1`](06_persistence.md)):

| Path | Structure | Result |
|---|---|---|
| `exact` / `exact-bounded` | exact scan over the vector frames | exact; `exact-bounded` stops at its deadline share |
| `ann` | RAM ANN (`MemoryAnn`) | approximate candidates, exact re-scores |
| `ivf` | disk IVF (`DiskIvf`) | approximate candidates, exact rerank |

The tier says which structures a generation has. The planner picks the path
per query, by estimate (§5). The executor runs exactly the planned path; it
never swaps a path at execution.

## 2. Sizes per memory

| Item | Bytes per memory | At 1M |
|---|---:|---:|
| Disk: full vector row, sealed on its own | 4,128 | 4.1 GB |
| Disk: code row | 152 | 152 MB |
| Disk: `MEMORY_IVF_LIST` entry | 20 (+ B-tree overhead) | ~40 MB |
| RAM: centroids + directory | ~2 | ~2 MB |
| RAM: cached chunks | bounded by `VectorBudget`, not per memory | |
| RAM ANN node (for comparison) | 1,556 | 1.56 GB |

## 3. Codes

- **One bit per dimension.** A code is `VECTOR_DIM` bits of the rotated,
  centroid-normalised vector (RaBitQ, [arXiv 2405.12497](https://arxiv.org/abs/2405.12497)).
  No codebook is trained, so codes do not drift as the data grows.
- **Rotation.** A randomised fast Walsh–Hadamard transform: random sign flips
  followed by a Hadamard transform, O(D log D) per vector. Its seed is in the
  manifest.
- **Normalisation.** Each vector is encoded relative to its list's centroid.
- **Code row.** Memory id (16 B) + `VECTOR_DIM` bits (128 B) + two f32
  factors, `‖o − c‖` and `⟨ō, o⟩` (8 B) = 152 B.
- **Estimator.** For a query, each code yields a distance estimate with a lower
  and an upper bound. The bound's confidence parameter ε₀ = 1.9 is the
  paper's (failure probability ≤ 2·exp(−c₀ε₀²)), a protocol fact, not a tuned
  value.

## 4. Probe

One plan, one execution:

1. **Centroids.** Score the query against every resident centroid
   (`nlist × VECTOR_DIM` flops).
2. **List order.** Order lists by centroid distance. The plan fixes
   `lists_planned` from its share (§5).
3. **Round 1.** Read every planned list's extent in one I/O batch (§6). Open
   each chunk with its key domain's key. A chunk whose key is destroyed fails to
   open and is skipped. Score every code and keep its bounds.
4. **Early stop.** A list whose triangle lower bound `d(q, c) − radius`
   exceeds the current k-th smallest upper bound cannot hold a top-k row, and
   is not read.
5. **Rerank set.** Every candidate whose lower bound is below the k-th
   smallest upper bound, k being the lane depth the plan asks for. No
   oversampling factor exists.
6. **Round 2.** Read the full vector row of every rerank candidate in one I/O
   batch, open it with its key, and score it exactly. Re-read each candidate's
   `MEMORIES_TABLE` row from the query's snapshot: liveness, `admits_row`,
   model fingerprint and the caller's predicate, the same routine the exact
   scan uses.
7. **Candidates.** Keep the best `VECTOR_CANDIDATES` by exact score.

A forgotten, tombstoned, erased or not-yet-visible memory never surfaces: the
re-read refuses it whatever the codes say.

A memory whose vector record has committed but is not yet in a flushed chunk
is in its list's resident tail and is scored with the chunk codes.

## 5. Planner cost model

The planner holds per-shard measured running means (`MeasuredCost`, atomics):

| Cost | What it measures |
|---|---|
| `exact_row` | one exact-scan row |
| `ann_probe` | one RAM ANN probe including its re-scores |
| `io_round` | one batched I/O round trip |
| `chunk_byte` | read + open + score, per byte of codes |
| `rerank_row` | one full-row read + open + exact score |
| `record_row` | one records re-read |
| `manifest_load` | loading a manifest |

Estimates for each structure that is ready:

```
exact   = n × exact_row
ann     = ann_probe
ivf(p)  = 2 × io_round + p × list_bytes × chunk_byte
          + rerank_expected × (rerank_row + record_row)
          [+ manifest_load while Loading]
```

`rerank_expected` is the generation's measured mean rerank-set size, starting
at the lane depth.

The rule: **the cheaper path by estimate, bounded by the deadline share.**

1. `exact_row` unmeasured → `exact`, bounded by its share; running it is how
   the cost is learned.
2. Among the ready approximate structures, the one with the lowest estimate
   below `exact` → `ann` or `ivf`. For `ivf`, `p` is the largest list count
   whose `ivf(p)` fits the share, at least one; the early stop (§4) may read
   fewer.
3. Otherwise `exact` if it fits its share, else `exact-bounded`.
4. `ann_wanted` is set when no approximate structure is ready and a probe
   would be cheaper than the scan; the server then builds the tier
   [`06_persistence.md §2`](06_persistence.md) selects.

Disk index states visible to the planner: `Absent`, `Building`, `Loading`
(manifest not resident; costs one manifest read), `Ready { lists, codes, dead }`.

## 6. Reads

- **Port.** `PageSource::read_batch(&[Extent])` returns the extents' bytes in
  request order.
- **Mechanism.** glommio `DmaFile` (O_DIRECT) on the shard executor. Its reads
  are io_uring submissions. Each probe step issues its extents as one batched,
  vectored submission: all planned list chunks in round 1, all rerank rows in
  round 2. Queue depth per batch is the number of extents in it.
- **Fallback.** Buffered reads where O_DIRECT is unavailable (for example
  overlay or tmpfs filesystems). The choice is made when the file is opened,
  from a probe of the filesystem, not from a flag.
- **No blocking reads on the recall path.** No `pread` on a blocking pool and
  no `mmap`.
- **Alignment.** Extents are aligned to the device's direct-I/O alignment; a
  read returns the requested range within the aligned buffer.

## 7. Visibility

**EXPLAIN** prints the planned path, its estimate and its share:

```
Access strategy=Vector path=ivf lists=12/487 rerank_est=38 io_rounds=2 estimate_us=… share_us=…
```

**Trace.** `space_reads[]` reports strategy `DiskIvf` for an `ivf` path, with:

| Field | Meaning |
|---|---|
| `lists_read` | lists whose chunks were read |
| `chunks_opened` | chunks opened (destroyed-key chunks excluded) |
| `codes_scored` | codes scored by the estimator |
| `rows_reranked` | full rows read and scored exactly |
| `bytes_read` | bytes read in both rounds |
| `cache_hits` | chunks served from the chunk cache |
| `io_wait_us` | time spent waiting on I/O completions |
| `complete` | the path ran to its end within its share |

The RAM ANN path reports strategy `ResidentHnsw`; the exact paths report
`Rescore`.

**Degraded markers** on the recall frame:

| Marker | Meaning |
|---|---|
| `SemanticApproximate` | the semantic lane's candidates came from an approximate index (`ann` or `ivf`); ranks and scores are exact |
| `SemanticPartial` | the semantic lane read part of the space: an exact path stopped at its share, or an `ivf` path's share ended before round 2 |

Precedence, most information lost first: `SemanticUnavailable`,
`SemanticPartial`, `SlotsPartial`, `SemanticApproximate`, `GraphWalk`.

## 8. Accuracy

- **Guarantee.** Whenever a probed list holds the true nearest neighbour, it
  reaches the rerank set with the bound's stated probability, and its returned
  score is exact.
- **Target.** Lane recall@10 ≥ 0.95 at the default share, measured against an
  exact scan. This is an acceptance observation, not a code constant.
- **Online audit.** On recalls that finish with slack under their share, the
  shard queues the query vector for a background exact audit on the build
  seat. Each tier's recall@k is kept as a running mean in metrics and reported
  in the trace of later recalls, so drift or compaction regressions are
  visible without a benchmark.

## 9. What this file does not cover

- **A navigation graph over centroids.** Spaces beyond about 10M rows would
  need one to keep the centroid scan small. Not specified.
- **Boundary replication** (a row in several lists). Off.
- **Multi-bit codes.** One bit per dimension unless measurement shows the
  rerank set too large.

---

*Continues from [`06_persistence.md`](06_persistence.md); continue to
[`08_failure_modes.md`](08_failure_modes.md).*
