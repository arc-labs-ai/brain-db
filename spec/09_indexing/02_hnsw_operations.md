# 09.02 HNSW Operations

Insertion, search, and deletion. The first part specifies them on the RAM ANN of an exact space generation; the rest specifies the shard-level memory HNSW over the namespace store.

## The RAM ANN of an exact space

`MemoryAnn` (`brain-planner` `executor/resident_space_vectors/memory_ann.rs`) holds one `CompactHnsw` graph of 8-bit codes per resident generation, with the memory parameters of [`01_hnsw_basics.md §15`](01_hnsw_basics.md). Its states are `Absent → Wanted → Building → Ready`, plus `OverBudget` and `Refused`; `Wanted` reads as `Building` to the planner.

### R1. Build

A plan that wants an index (`ann_wanted`) moves it from `Absent` to `Wanted` with the rows it planned over. After the recall, one builder per generation admits it: when rows × `ann_bytes_per_node` exceed the budget's capacity less its pinned bytes, the index moves to `Refused` before any build work, holds no byte and logs one INFO line with the rows, needed and available bytes. While refused, the planner does not want it and its EXPLAIN line ends `index=refused(rows=… bytes_per_node=… needed_bytes=… available_bytes=…)`; once the rows fit the bytes available now (fewer rows, or pinned bytes released), the plan wants it again and the next admission builds it. An admitted index moves to `Building` and runs as a background job: each step reads the next `WARM_ROWS_PER_STEP` rows after its cursor over `MEMORIES_TABLE` from one vector snapshot and inserts the active rows that have a usable vector. Inserts take the graph's write lock outside the slot lock, so the generation's frame reader stays free for recalls while the graph grows. The last step leaves the index `Ready`. One INFO line per build reports `nodes`, `build_ms` and the outcome.

### R2. Insert

There is no insert on the ENCODE path: ENCODE acknowledges before its embedding ([08.03 §1](../08_storage/03_write_path.md)). After a memory-vector record commits, the lane admits the batch's vectors into a `Building` or `Ready` index (`MemoryAnn::admit`), skipping ids it already holds. A row the build cursor passed before its vector committed is covered this way. Until it is admitted a committed row can only be missed.

Every node reserves `ann_bytes_per_node` of the shard's vector budget ([`00_purpose.md §6`](00_purpose.md)). A refused reservation first evicts finished indexes of the shard last probed before the refused index began, least recently probed first; when nothing colder remains, the index moves to `OverBudget` and drops its graph and every byte it reserved.

### R3. Probe

A probe returns candidates for the `ef` nodes nearest the query, nearest estimate first; tombstoned nodes are never returned. Each node found carries the interval `estimate ± w` of its cosine distance, `w` its own RaBitQ half-width (Thm 3.2 at ε₀ = 1.9). The probe returns every node whose interval's lower end is at most the `ef`-th smallest upper end it found. When every top-`ef` node's distance lies within its interval, each is returned, so the expected share the rule loses is at most the interval's two-sided tail (about 5.7%) plus what the graph search misses. A node outside the top `ef` is re-scored only when its interval overlaps the threshold, so the rows re-scored beyond `ef` shrink with the code width: one-bit codes (half-width about 0.045 at `VECTOR_DIM` 1024) re-scored up to `ef_search_max` rows on near-duplicate clusters, eight-bit codes (about 128 times narrower) stay within `2·ef` on the generated clustered set. The search window doubles from `ef` while a node it has not reached could still qualify, up to `max(ef, ef_search_max)` nodes. Each graph counts the candidates its probes were asked for and the rows they returned; until the shard has measured a probe's time, the plan estimates a probe as the expected rows (`ef` × measured rows per asked candidate, or `ef` before the graph's first probe) at the exact row cost, and EXPLAIN shows them as `rescore_rows`. The plan sets `ef = ⌈max(limit, ef_search) × nodes ÷ live⌉`, clamped to the node count, so tombstones are paid for by a wider beam; a beam wider than `ef_search_max` is never planned, and the exact scan runs instead.

**The probe never vouches for a row.** Each returned id is re-read from the query's `MEMORIES_TABLE` snapshot (liveness, `admits_row`, model fingerprint, the caller's predicate) and scored from its sealed vector with its subject's key, through the same row routine the exact scan uses. A forgotten, tombstoned, erased or not-yet-visible memory never surfaces. A read with a row predicate, or for a memory state other than current, never probes.

The executor runs a probe only when the plan says `ann` and the pin it planned against holds a graph; the plan and the execution see one pin.

### R4. Retire and invalidate

A retired memory (FORGET, supersession, reclamation) is tombstoned in the index; while the index builds, its id is withheld so no build step inserts it. An invalidation (a restore or a subject erasure) drops the index to `Absent`, so no plaintext of an erased subject stays resident; the next material scan asks for it again. There is no rebuild worker and no tombstone-ratio trigger: a heavily tombstoned index widens its planned beam (R3) until the beam exceeds `ef_search_max`, after which the scan runs.

## The shard-level memory HNSW

The sections below specify the namespace store's per-shard memory HNSW (`SharedHnsw`). No exact-space read or write reaches it.

## Insertion

The procedure for inserting a memory's vector into the HNSW index.

### 1. The insert call

```rust
fn insert(
    writer: &mut Writer,
    memory_id: MemoryId,
    vector: &[f32; VECTOR_DIM],
) -> Result<(), HnswError> {
    // Appends to the pending buffer, keeping the full-precision
    // vector. Re-inserting an id overwrites its buffered vector and
    // clears any tombstone on it.
    writer.insert(memory_id, vector)
}
```

The write path's insert is a buffer append, not a graph insert. The vector lands in the pending buffer at full precision and is searchable from that moment; the graph edges for it are built later, when a flush folds pending into a freshly-built main graph (§09.04 §4).

The insert is in-memory and doesn't directly touch disk. The associated WAL record (ENCODE) was already appended before this call ([08.03 Write Path](../08_storage/03_write_path.md)).

### 2. The internal ID

hnsw_rs uses sequential u32 IDs for nodes internally. These are mapped to the public 16-byte MemoryId via two HashMaps:

```rust
struct HnswIndex {
    inner: Hnsw<'static, f32, DistCosine>,
    params: IndexParams,
    id_map: IdMap,          // forward + reverse HashMaps, next_id
    tombstones: TombstoneBitmap,
}
```

The maps are kept in sync with the graph they belong to: each one is built with its graph and is immutable for that graph's lifetime, so an id resolved against a published graph can never be resolved against a different one.

The maps live in memory only. On startup they come from the snapshot wrapper when one loads — it carries the id-map entries and the tombstone bitmap alongside the graph hashes — and are otherwise rebuilt with the graph ([`03_hnsw_lifecycle.md`](03_hnsw_lifecycle.md) §5.1).

### 3. Insertion order

The HNSW insert runs inside the write submission, after the WAL append and before the redb write transaction opens — so a graph insert that fails abandons the encode before any metadata commits, and the wtxn's lifetime stays as short as possible. The insert body holds no await, so within a shard the inserts of overlapping requests do not interleave.

Different shards' HNSWs are independent; their insertion orders don't coordinate.

### 4. Insertion latency

What the encode pays is the buffer append: a vector copy plus a scan of the pending buffer for a matching id. It does not grow with corpus size — it grows with how many entries are waiting for the next flush.

The graph-build cost is paid by the flush, once per vector, off the request path. Per-vector it depends on the size of the graph being built:

| N (nodes) | Per-vector graph build |
|---|---|
| 1K | ~50 µs |
| 10K | ~100 µs |
| 100K | ~300 µs |
| 1M | ~1 ms |
| 10M | ~3 ms |

The growth is roughly O(M log N) — logarithmic in N.

Against the 25 ms p99 encode **target** — no encode p99 has been measured — none of that is in the budget: the encode's index cost is the append, and the embedding dominates. What the table bounds is the flush, which must finish between flushes at the shard's write rate.

### 5. Concurrent inserts

A **single-writer-per-shard** discipline applies. A shard holds exactly one HNSW `Writer` — a non-`Clone` handle, so the type system permits no second one — and the insert it performs runs to completion without an await. Requests on a shard overlap, but on the shard's single-threaded executor nothing can interleave with an insert, so there is no concurrent-insert path within a shard.

Across shards, inserts run in parallel (each shard has its own writer).

The hnsw_rs crate itself supports multi-threaded inserts via internal locking, but that mode is not used — the single-writer discipline avoids the lock contention while still giving cross-shard parallelism.

The writer model this rests on is specified in [14. Concurrency](../14_concurrency/02_writer_model.md).

### 6. Layer assignment

When inserting, hnsw_rs randomly assigns the new node to a target layer using an exponential distribution:

```
P(layer = L) = exp(-L / mL) × (1 - exp(-1/mL))
```

where `mL = 1 / ln(M)` ≈ 0.36 for M=16.

So:
- ~70% of nodes go to layer 0 only.
- ~25% go up to layer 1.
- ~5% go up to layer 2.
- ~0.1% go up to layer 3.

The distribution gives an approximately balanced multi-layer structure.

### 7. The neighbor selection

Inserting at layer L:

1. From the current entry point, greedy-search to find the closest node at layer L.
2. From that node, run an `ef_construction`-wide beam search at layer L to find candidates.
3. Among the candidates, select the M closest as the new node's neighbors.
4. Add bidirectional edges between the new node and each selected neighbor.
5. If a neighbor's edge count now exceeds M (or 2M for the bottom layer), prune that neighbor's edge list — keep the M most useful edges.

Edge pruning uses a heuristic: prefer edges that diversify connectivity (avoid keeping only the closest neighbors, which can fragment the graph).

The hnsw_rs crate handles all this internally.

### 8. The entry point update

If the new node is at a layer higher than the current entry point's layer, the entry point is updated to the new node. This is rare (only ~0.1% of nodes go above layer 3 with M=16), but it's important for navigation through the upper layers.

The entry point update is atomic — readers see either the old or the new entry, never an inconsistent state.

### 9. Batched inserts

Batching is where the graph build already lives. Every write appends to the pending buffer individually; the flush then builds one graph from the whole accumulated set, so the entry-point lookups and allocations that make single-insert calls expensive are amortized across everything buffered since the last flush — without any insert-time batching rule to state.

The build itself is single-threaded: it runs on the shard's executor, and hnsw_rs's parallel insert mode is not used.

For typical agent workloads (low to moderate write rate) a flush folds a handful of vectors. For high-throughput runs (bulk import) it folds a large set at once, which is the regime the amortization is worth something in.

### 10. Insert failures

HNSW inserts can fail for:

- **Out of memory.** The insert needs to allocate edge lists; if the process is OOM, the allocation fails.
- **Internal HNSW error.** Very rare; would indicate a bug.
- **Duplicate MemoryId.** If the same MemoryId is inserted twice, the second insert overwrites the first internally. This is treated as a bug — the writer should never re-insert an existing memory.

On insert failure the encode **fails**. There is no degraded success and no repair worker.

The insert runs after the WAL append and before the redb write transaction opens, so a failed insert abandons the encode before any metadata commits: the client gets an error, no `memories` row exists, and nothing has to be reconciled later. The WAL record for that attempt is already durable, and WAL replay is what the arena is populated from — so the abandoned attempt is a WAL record whose redb row was never written, which recovery resolves by replaying the record.

What does **not** exist: a partially-completed-encode state, a degraded-state response, and a maintenance worker that retries failed HNSW inserts. The maintenance worker's only action is a full rebuild on tombstone ratio ([`03_hnsw_lifecycle.md`](03_hnsw_lifecycle.md) §14).

### 11. Arena growth does not touch the index

The index does not reference the arena at all at query time — `hnsw_rs` holds its own copy of every vector (§12). So an arena growth event that remaps the mmap (see [08.01 Arena](../08_storage/01_arena.md)) is invisible to search: there is no slot pointer to recompute and no node to update.

The arena matters to the index in exactly one place: the boot rebuild reads it to reconstruct the graph. Every runtime rebuild reads redb instead ([`06_persistence.md`](06_persistence.md) §2a).

### 12. The vector copy question

When inserting, does HNSW store its own copy of the vector, or does it reference the arena?

hnsw_rs stores its own copy (a Vec<f32>) per node. This is duplicate data: 1.5 KB per memory, 1.5 GB at 1M nodes.

Modifying hnsw_rs to reference the arena directly was considered and rejected:

- Significant fork of hnsw_rs.
- The arena's mmap pages may be evicted under memory pressure; HNSW search would then take page faults during distance computations, hurting tail latency.
- The duplicate is only ~10% of total RAM at typical sizes (HNSW graph + index-owned vectors + metadata arena mapping).

The duplication is accepted. It's the simpler choice that gives more predictable performance.

### 13. Insertion in a near-full arena

The arena and HNSW grow together. When the arena's slot_count_in_use approaches the arena's slot_count_capacity, growth happens (see [08.01 Arena](../08_storage/01_arena.md)).

HNSW doesn't have an analogous capacity limit; it grows incrementally with each insert. Internal hnsw_rs structures may resize occasionally (similar to a Vec growing), which is amortized O(1).

So an arena growth event is independent of HNSW growth. Each just handles its own resize.

### 14. The "first node" special case

The very first node inserted into an empty HNSW becomes the entry point. Subsequent inserts use this entry point as their starting traversal node.

For the first-insert path, hnsw_rs handles this internally; the API call is the same as any insert.

## Search

The procedure for finding nearest neighbors of a query vector.

### 15. The search call

```rust
impl HnswIndex {
    pub fn search<F>(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
        filter: F,
    ) -> Vec<(MemoryId, f32)>
    where
        F: Fn(MemoryId) -> bool,
    { /* ... */ }
}
```

The filter is a closure over `MemoryId`, not a filter struct, and `ef` is optional: `None` takes `max(params.ef_search, k · params.ef_factor)`, `Some` is used as given; either is clamped to `[k, params.ef_search_max]`. `k` itself is capped at the live node count and at `ef_search_max`.

The body is a widening loop, not a single pass. Its first window is `max(ef, OVER_FACTOR · k)` (`OVER_FACTOR = 2`), capped at that same ceiling; the graph is asked for `window` neighbours with a beam of `window`. Each pass drops tombstoned and hidden nodes, then offers the remaining candidates to the closure in nearest-first order. The closure is asked about each candidate once and about at most `ceiling` candidates per search; results sort by descending score, ties by ascending id.

**A window covering the index is exact.** When the window reaches the node count, the pass does not walk the graph: it scores every stored point against the query by exact cosine and offers them in descending score, ties by ascending id. Small indexes and wide windows therefore return the true top `k`, with a deterministic order among equal scores.

The loop stops when it holds `k` hits whose `k`th score differs from the score of the window's last neighbour. When the `k`th score ties with that boundary, a tied neighbour may lie just outside the window, so the loop widens: first to the ceiling, then doubling, up to the node count plus the tombstoned and hidden nodes it skipped (and never past the node count). It also stops when the window reaches that limit or the closure has been asked about `ceiling` candidates, and then returns a short list if fewer than `k` survived.

`search_all` is the convenience form, passing `|_| true`. Scores are cosine (`1.0 - distance` on a graph pass, computed from the stored direction on a covering pass); no re-rank pass follows.

### 16. The HNSW search algorithm

Internally, hnsw_rs implements:

1. Start at the entry point (top layer).
2. At each layer above 0, greedy-search: visit the closest neighbor, take it as the new starting point. Stop when no neighbor improves on the current node.
3. At layer 0, beam search with width `ef`: maintain a candidate set of size `ef`; iteratively expand the most promising candidate; add neighbors that beat the worst in the set.
4. Return the K closest from the candidate set.

The greedy walk through upper layers is fast (O(log N) hops); the beam search at layer 0 is the expensive part (O(ef × M) distance computations).

A pass whose window covers the index skips this walk and scores every stored point exactly (§15), so its order among equal scores is ascending id rather than whatever the beam visited first.

### 17. Distance computation

For normalized vectors of `VECTOR_DIM` lanes, the distance between query q and node v is:

```
distance = 1 - dot_product(q, v)
        = 1 - sum(q[i] * v[i] for i in 0..VECTOR_DIM)
```

The dot product uses SIMD (AVX2 on x86, NEON on ARM):

- AVX2: 8 floats per FMA instruction → 48 instructions per dot product.
- NEON: 4 floats per FMA → 96 instructions.

Per dot product, ~50 ns on modern x86 with AVX2. A search visiting 1000 nodes takes ~50 µs of pure distance computation, plus traversal overhead.

### 18. Search latency breakdown

For ef_search=64 on a 1M-node index:

| Phase | Cost |
|---|---|
| Top-layer greedy traversal | ~100 ns |
| Layer 1-N greedy traversal | ~5 µs (log N hops × distance) |
| Layer 0 beam search | ~1-2 ms (ef × M distance computations) |
| ID mapping and filtering | ~10 µs |
| Result sorting | ~1 µs |
| **Total** | **~1-2 ms** |

The bottom-layer beam search dominates. Reducing ef_search reduces this proportionally.

### 19. K and ef_search relationship

The search returns the K closest from the ef-wide candidate set:

- If `ef >= K`, search returns K results.
- If `ef < K`, search returns at most `ef` results.

The implementation enforces `ef >= K`, raising ef to K when needed. For typical RECALL with K=10 and ef_search=64, no adjustment is needed.

### 20. Concurrent searches

Multiple searches run concurrently against the same HNSW index. The HNSW data structure is read-only during search — reads don't modify the graph.

Searches are lock-free with respect to the published graph, via the atomic publication detailed in [`04_concurrency.md`](04_concurrency.md). A search body is synchronous, so on the shard's executor no insert can land while it runs: it sees the graph it loaded plus the pending buffer as it stood, and every insert is either entirely before it or entirely after.

### 21. Search and tombstones

A tombstoned memory's node stays in the graph until the next rebuild, so the graph still returns it as a neighbour. The search loop drops it before it can occupy a result slot: `TombstoneBitmap::is_set` on the node's internal id is the first check after the graph hands a neighbour back, ahead of the id-map resolution and ahead of the caller's filter.

Tombstone attrition is therefore paid out of the over-fetch, and when it eats the whole over-fetch the loop escalates (§15). It never returns a tombstoned memory, and it may return fewer than K.

### 22. Filtering inside the search loop

HNSW cannot evaluate a predicate during graph traversal, so Brain does not try to. The caller's closure is evaluated on each neighbour the graph returns, inside the same loop that applies the tombstone check and takes the top K — not in a second pass over a finished result list.

The trade-off is unchanged by where it runs: a selective filter means more candidates must be gathered per returned result. If a filter excludes 99% of memories, the loop escalates the fetch multiplier and the beam until one of them saturates.

What the implementation does **not** do is cache filter results across queries. `05_filtering.md` §12 states why: metadata changes under the cache and invalidation is not worth its complexity.

Detailed in [`05_filtering.md`](05_filtering.md).

### 23. Returned similarity scores

Each result carries a similarity score in [-1, 1]:

- 1.0 = identical vectors.
- 0.0 = orthogonal.
- -1.0 = opposite.

For agent queries, scores below ~0.3 are typically too dissimilar to be useful. There is no default filter by score; the agent can filter on its end or use the `confidence_min` parameter.

### 24. The single-space exact-scan lane

The namespace store's retriever has a brute-force lane, and its gate is **the queried space's size, not the index's**. The shared HNSW is per shard and holds every tenant on it; a sparse tenant on a crowded shard is exactly the case a filtered graph walk serves badly, because the beam fills with other spaces' neighbours before it reaches the caller's.

So when a query names exactly one space and the shard's read path is active, the retriever reads that space's live `memory_count` from the `spaces` registry and, if it is at most `SPACE_BRUTEFORCE_MAX = 20_000`, scans only that space:

- Range-scan the space's keyspace in `memories_by_space_timeline`.
- Resolve each candidate's vector from redb's by-id vector store.
- Drop tombstoned rows unless `include_tombstoned`.
- Score exact cosine, keep what clears the threshold, and apply the same HyPE union the graph path applies.

Recall on this lane is 1.0 by construction. It falls through to the shared HNSW when the registry row is absent, the count is above the cap, or candidates existed but none resolved to a vector — the last case guarding against a degraded empty answer when the vector store is momentarily behind the timeline index.

The threshold is a compiled constant with no config key. Exact spaces have no such threshold: their planner chooses among the exact scan, the RAM ANN and the disk IVF by measured cost ([`00_purpose.md §3`](00_purpose.md)).

### 25. Search caching

Repeated identical queries could be cached. The implementation does not currently cache search results because:

- Results depend on the current state, which changes as memories are added or removed.
- Cache invalidation is complex.
- Search is fast enough that caching's benefit is marginal for typical workloads.

The cue cache (in the embedding layer, [07.03 Caching](../07_embedding/03_caching.md)) is the only cache; it caches text→vector mappings, not search results.

### 26. There is no "search before commit" race in the index

For a namespace-store write, the HNSW insert happens **before** the client sees the ack. By the time the write returns, the vector is in the pending buffer and the next search merges it (§09.04 §6).

An exact-space ENCODE differs: it acknowledges before its embedding, and its memory enters the semantic lane when its memory-vector record commits ([08.03 §9](../08_storage/03_write_path.md)). An index that has not admitted the row by then can only miss it (R2).

What is not instantaneous is the **lexical** lane. A memory's tantivy entry lands on a group commit, so the fused RECALL answer can shift for about a second after the ack. That is a property of chapter 10's tantivy layout, not of this index — see [`../10_metadata/06_tantivy_layout.md`](../10_metadata/06_tantivy_layout.md) §3.

### 27. Result quality monitoring

The per-shard HNSW gauges on `GET /metrics` are exactly three:

- `brain_hnsw_node_count`
- `brain_hnsw_tombstone_count`
- `brain_hnsw_tombstone_ratio`

Nodes-visited, recall-estimate and rebuild-timing metric families are **deferred and not emitted**. Nothing in the engine computes recall against ground truth, sampled or otherwise.

Per-query diagnostics come from `TRACE` instead, which renders per-retriever latency, status and result count plus filter-chain survivor counts for the query it executed.

### 28. The empty-index case

If a search runs against an empty HNSW (no nodes), it returns an empty result set. No error.

Newly-created shards start with an empty HNSW; queries against them simply return empty until memories are encoded.

## Deletion

HNSW doesn't support efficient direct deletion. This section covers how forgotten memories are handled — tombstones, lazy cleanup, and rebuild triggers.

### 29. Why deletion is hard

To delete a node from an HNSW graph, the algorithm would need to:

1. Remove the node's edges (easy).
2. Repair its neighbors' edge lists (the deleted node was their neighbor; now they have one fewer connection).
3. Possibly add new edges to maintain navigability.

Step 3 is expensive. In the worst case, removing one node requires re-evaluating many other nodes' connectivity. For many deletions, the index degrades — the average path length grows, search recall drops.

The standard solution: **don't delete eagerly**. Mark nodes as deleted but keep them in the graph. Periodically rebuild the affected sections to actually remove them.

### 30. Tombstones

When a memory is forgotten:

1. The arena slot is tombstoned (flag bit 1 = 1).
2. The metadata is updated (memory's `forgot_at` set, `tombstoned_at` set).
3. The HNSW node remains in the graph.

The HNSW node still has its edges; navigation through it works. Search may return the tombstoned node as a candidate.

Tombstoned candidates are filtered from search results:

```rust
fn search_results_filter(candidates: Vec<...>, k: usize) -> Vec<...> {
    candidates.into_iter()
        .filter(|c| !memory_is_tombstoned(c.memory_id))
        .take(k)
        .collect()
}
```

The filter is implicit in every search.

### 31. Tombstone overhead

Each tombstoned node is "graph noise":
- It still consumes graph edges.
- Searches visit it but discard it.
- It contributes to navigation but produces no results.

For a small fraction of tombstones (< 5%), the overhead is negligible. For large fractions (> 30%), search quality degrades — too many candidates need to be gathered to return K results.

`tombstone_ratio` is tracked per shard. When it exceeds a threshold, the maintenance worker schedules rebuild. See [`03_hnsw_lifecycle.md`](03_hnsw_lifecycle.md).

### 32. Soft vs hard FORGET

From the data model ([02.02 Memory](../02_data_model/02_memory.md)):

- **Soft FORGET** marks tombstone, retains data for grace period. Default grace: 7 days.
- **Hard FORGET** tombstones and removes sealed text/vector payloads in one redb transaction, then marks matching arena metadata.

Both result in the same HNSW state: the node remains in the graph, marked tombstoned in metadata.

The difference is that hard-forgotten nodes have zeroed vectors. If a search somehow reads such a vector (via a bug), it gets noise — a zero vector. But the filter discards tombstoned nodes before this happens, so the zeroed vector is never returned to clients.

### 33. Slot reclamation retires the slot

After the grace period, slot reclamation removes the memory's `memories` row, its adjacent edges, its plaintext and its write-artifact bundle. The slot it vacates is **retired, not freed**:

1. There is no free list and no slot reuse. Every ENCODE mints a fresh slot from a monotonic counter.
2. Removing the `memories` row takes the slot out of the boot-time high-water scan that seeds that counter, so reclamation records the slot's next version in `slot_versions`.
3. That row holds the high-water mark above the freed slot. If the slot is ever minted again, the version is forced above the one just reclaimed.

Without step 3 a restart would hand the next ENCODE the exact `MemoryId` of the reclaimed memory, and the references reclamation deliberately leaves behind — dangling forward edges, the tombstoned HNSW node, any id a client still holds — would resolve to a different memory.

**Reclamation does not touch the HNSW.** The node was already marked tombstoned when the FORGET committed, so the semantic lane excludes it; the node itself leaves the graph at the next rebuild and not before.

### 34. There is no per-node removal

`HnswIndex` has no `remove`. Its only deletion operation is `mark_tombstoned(memory_id)`, which resolves the id through the forward map and sets one bit in the `TombstoneBitmap`. The node keeps its vector and its edges; search skips it on the way out of the candidate list.

`IdMap` is insert-only at this layer. Nothing removes an entry from it, because nothing removes a node.

Memory comes back only when the generation is replaced: a rebuild constructs a fresh graph from the live set, with a fresh id map and an empty bitmap, and the old graph is freed once the last in-flight search drops its `Arc` ([`04_concurrency.md`](04_concurrency.md) §5a).

### 35. Rebuild triggers

The memory HNSW is rebuilt when:

- Tombstone ratio > 0.30, observed by the maintenance worker on its 300 s tick.
- An operator calls `POST /v1/rebuild-ann?shard=N`, or `POST /v1/rebuild?index=memory_hnsw&shard=N`.

That is the whole list. A ratio above 0.15 records the intent and rebuilds nothing. The worker also has recall-based thresholds in its decision function, but they can never fire: `recall_estimate` is stamped `1.0` because query-sample logging is not wired, so **no recall signal triggers a rebuild**. The thresholds themselves are compiled defaults, not config keys.

Rebuild is described in [`03_hnsw_lifecycle.md`](03_hnsw_lifecycle.md). Briefly: a new HNSW is built from the live set in redb, and atomically swapped in.

### 36. Rebuild cost

For N active memories:

- An upper bound: the 1M-scale per-insert figure (~1 ms, §4) × N. For N=1M that gives ~17 minutes.
- It is only an upper bound because it charges every insert the cost of the last one. A build grows the graph from empty, so most inserts happen at a smaller N and a cheaper rate; the measured end-to-end figure for 1M is ~30 seconds ([03_hnsw_lifecycle.md](03_hnsw_lifecycle.md) §17).
- Memory: 2× HNSW size during rebuild (old + new), with nothing capping it.

Rebuild runs as a background task. Doesn't block reads or writes. The new index is swapped in atomically once complete.

### 37. The "delete then re-insert" pattern

Users sometimes want to update a memory's vector (e.g., re-embedding with a new model). The pattern:

1. New encode with the same text → new MemoryId.
2. Old memory FORGET (soft).
3. Optional: copy edges from old to new.

Changing the bound model requires a [store reset and ingest](../07_embedding/06_model_cutover.md).

### 38. Tombstones in the id map

The forward and reverse id maps retain entries for tombstoned memories for as long as the generation lives, because nothing removes an entry from an `IdMap` (§34). A rebuild builds a fresh map from the live set, and the old map is freed with the old graph.

So the maps' size is bounded by what bounds the generation's lifetime — in practice the 0.30 tombstone ratio, since nothing below it triggers a rebuild. A shard whose ratio sits between 0.15 and 0.30 holds its tombstoned entries indefinitely.

### 39. The version field and stale ids

A `MemoryId` packs `shard_id` (u16), `slot_id` (u48) and `version` (u32). When a slot is retired, `slot_versions` records a version above the one just reclaimed, so a future mint of that slot produces an id the old one can never equal.

What the version field protects is the **vector read**, not the index. `SpaceVectorSource::vector_at(slot, expected_version)` returns `None` when the slot is out of range, unoccupied, tombstoned, hard-forgotten, or its stored version does not match — and the brute-force lane drops that candidate fail-soft.

The index needs no such check and performs none: `hnsw_rs` holds its own vector copy, so a node resolves to no slot. There is no periodic scrub comparing HNSW nodes against slot versions, and no mechanism that removes a node for failing one.

### 40. The deletion path latency

For a single FORGET:

- WAL append + fsync: ~0.3 ms.
- Metadata update: ~0.5 ms.
- Tombstone the slot: ~0.001 ms (memcpy a flag byte).
- Remove from HNSW: ~0.1 ms (set the flag).
- Total: ~0.9 ms.

Hard FORGET adds: vector zeroing (~0.001 ms). Negligible.

### 41. Deletion observability

Per-shard gauges on `GET /metrics`:

- `brain_hnsw_node_count{shard}` — active HNSW node count.
- `brain_hnsw_tombstone_count{shard}` — tombstoned HNSW node count.
- `brain_hnsw_tombstone_ratio{shard}` — tombstoned / (active + tombstoned), 0..1.

All three are sampled from the shard's live index. The tombstone ratio is what the maintenance worker decides on. There is **no** `last_rebuild_at` series — the rebuild-timing metric family is deferred.

### 42. Bulk deletion

Bulk deletes come from an explicit FORGET per memory; each gets its own WAL record and its own tombstone. **There is no eviction anywhere in the engine** — no salience threshold, no capacity pressure and no background process removes a memory the caller did not ask to forget. Decay lowers salience to a floor of 0.05 and erases nothing.

So a bulk delete looks like this:

1. Each FORGET is processed on its own, tombstoning the memory and its HNSW node.
2. The tombstone ratio rises.
3. The maintenance worker rebuilds once the ratio passes 0.30 — and not before, since the 0.15 branch rebuilds nothing.

Until that rebuild, the forgotten memories hold their full index footprint. An operator who wants the space back sooner calls `POST /v1/rebuild-ann?shard=N`, which rebuilds that shard's memory HNSW immediately. `shard` is required, and the route is **synchronous**: it answers `201` with the entry count and elapsed time once the rebuild has finished.

---

*Continue to [`03_hnsw_lifecycle.md`](03_hnsw_lifecycle.md) for persistence and maintenance.*
