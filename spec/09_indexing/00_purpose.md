# 09. ANN Index (HNSW)

> **TL;DR.** HNSW per shard, via the `hnsw_rs` crate. Memory HNSW defaults `M=16, ef_construction=200, ef_search=64, ef_search_max=500, ef_factor=1`; the other corpora use per-corpus parameters documented in [`01_hnsw_basics.md`](01_hnsw_basics.md) § 25. Every shard owns five HNSW corpora — memory, entity, statement, HyPE question and statement-question — and two tantivy indexes (memory text, statement text) from byte zero; none of them activate on schema upload. redb's `memory_vectors` is the durable home of a memory's full-precision embedding; every index holds its own copy of what it searches. Single-writer-per-shard inserts, lock-free reads through ArcSwap plus a pending buffer searched alongside the published graph, per-candidate admission filtering by namespace, space, kind, created-at and session. The p99 search and recall@10 figures in this chapter are **design targets, not measurements** — no retrieval-only recall evaluation exists.

## Status

| Field | Value |
|---|---|
| Status | Draft |
| Audience | Implementers of the ANN layer; performance engineers tuning recall quality |
| Voice | Hybrid (rationale + normative) |
| Depends on | [01. System Architecture](../01_architecture/00_purpose.md), [02. Data Model](../02_data_model/00_purpose.md), [08. Storage: Arena & WAL](../08_storage/00_purpose.md) |
| Referenced by | [12. Query Optimizer](../12_query_optimizer/00_purpose.md), [15. Background Workers](../15_background_workers/00_purpose.md) |

## What this spec defines

The Hierarchical Navigable Small World (HNSW) graph that indexes vectors for approximate nearest neighbor (ANN) search. It defines:

- The HNSW algorithm at the level needed to understand Brain's specific implementation choices.
- The parameters Brain ships with and the rationale.
- Insertion, search, and deletion procedures.
- Persistence: the memory HNSW's graph snapshot, and the rebuild from durable state underneath it.
- Maintenance: when and how the index is rebuilt.
- Concurrency: the lock-free read path, single-writer writes.

This document specifies the vector index — the data structure that makes similarity search over millions of vectors fast enough for interactive use.

## What this document covers

- The HNSW graph structure and why Brain uses it.
- The parameters Brain ships with and the rationale.
- Insertion, search, and deletion procedures.
- The memory HNSW's graph snapshot and the rebuild path on startup.
- The maintenance worker, which rebuilds on tombstone ratio alone.
- The concurrency model: lock-free reads, single-writer writes, atomic publication of each rebuilt graph.
- Per-candidate admission filtering by namespace, space, kind, created-at and session.

## What this document does not cover

- **The HNSW algorithm itself** is summarized in [`01_hnsw_basics.md`](01_hnsw_basics.md) but the original paper ([Malkov & Yashunin, "Efficient and robust approximate nearest neighbor search using Hierarchical Navigable Small World graphs"](https://arxiv.org/abs/1603.09320)) is the authoritative source for the algorithm.

- **Vector storage** — a memory's durable vector lives in redb's `memory_vectors`, with the arena as the boot-time image of it; this spec assumes they're available. See [08. Storage: Arena & WAL](../08_storage/00_purpose.md) and [`06_persistence.md`](06_persistence.md) §2a.

- **The operations that use ANN search** — defined in [05. Operations](../05_operations/00_purpose.md). This spec specifies the search primitive; how RECALL/PLAN/REASON use it is over there.

- **The query planner that decides when to use ANN search vs. other strategies** — defined in [12. Query Optimizer](../12_query_optimizer/00_purpose.md).

## 1. The role of the vector index

The vector index answers one question: "given a query vector q, what are the K most-similar memory vectors in the shard?"

This question must be answered:

- **Quickly.** Better than O(N) scan of all vectors. HNSW achieves O(log N) typical case.
- **Accurately enough.** The "approximate" in ANN means Brain may miss the literal top-K; Brain accepts high but not perfect recall. The recall figures quoted in this chapter are design targets drawn from the HNSW literature, not measurements of this index.
- **Concurrently.** Many queries in flight; insertions happening; reads see consistent state without locks.

## 2. Why HNSW

Brain selected HNSW over alternatives:

- **Brute-force scan.** O(N). Fine for tiny indexes; doesn't scale.
- **IVF (Inverted File Index).** Cluster-based. Simpler than HNSW. Better for very large indexes; HNSW better for mid-scale (Brain's target).
- **Annoy (random forest of trees).** Simpler. Worse recall at high K.
- **DiskANN.** Designed for SSDs holding indexes too large for RAM. Adds I/O complexity Brain does not need at this scale.
- **ScaNN.** Google's competitive ANN. Excellent quality. Less mature in Rust ecosystem.
- **PQ + IVF combinations.** Compression + clustering. Useful at extreme scale; pure IVF (no graph) remains overkill for Brain's mid-scale target. **Product quantization is not in Brain's read path.** A PQ trainer, codebook, encoder and distance kernels exist as a compiled-but-unreferenced module; nothing in the index lifecycle, the shard or the search path calls them, and the snapshot format carries no codebook. See [`07_hnsw_pq.md`](07_hnsw_pq.md), which states exactly what exists and what does not.

HNSW wins because:

- It targets high recall at competitive speed.
- It works in-memory; no I/O overhead per query.
- It supports incremental updates (insert/delete without full rebuild).
- It's well-implemented in [`hnsw_rs`](https://github.com/jean-pierreBoth/hnswlib-rs), providing a Rust crate Brain does not have to write.

## 3. The crate: hnsw_rs

Brain uses [`hnsw_rs`](https://github.com/jean-pierreBoth/hnswlib-rs) (also known as `hnswlib-rs`). Pure Rust, MIT/Apache 2.0 licensed.

What the crate provides:

- The HNSW algorithm with insertion and search.
- Multi-layer graph structure.
- Customizable distance functions (Brain uses cosine / dot product).
- Reasonable performance.

What Brain adds on top:

- The single-writer-per-shard discipline ([`04_concurrency.md`](04_concurrency.md)).
- Lock-free reads via an atomically published graph plus a pending buffer searched alongside it.
- A per-candidate admission closure for namespace / space / kind / created-at / session.
- The maintenance worker that rebuilds on tombstone ratio.
- Integration with Brain's redb metadata, and with the arena at boot.

Brain does not fork hnsw_rs. Brain uses it as a library and layers concurrency and filtering on top.

## 4. Per-shard HNSW

Each shard has one memory HNSW index. The index covers all of the shard's active (non-tombstoned) memories. Each shard also owns four more HNSW corpora (parameters in [`01_hnsw_basics.md`](01_hnsw_basics.md) §25) — entity, statement, HyPE question and statement-question — for the typed-graph and question-bridge retrievers. All five are core per-shard state alongside the arena and redb, not optional extensions that activate on schema upload.

The statement HNSW is the one corpus with no synchronous write path: it is filled only by the `StatementEmbed` worker draining the per-shard `statement_embed_queue` redb table. Without that worker running, the statement corpus stays empty indefinitely and statement-scoped semantic search returns nothing.

Cross-shard queries don't combine HNSW indexes; the query is fanned out to each shard, each shard runs its own HNSW search, and results are merged. See [16. Sharding](../16_sharding/00_purpose.md) §Cross-Shard Queries.

### 4a. Tantivy is mandatory per shard

Every shard owns the two tantivy indexes — `memory_text.tantivy/` and `statements.tantivy/` — at spawn. The lexical retriever (`§13/02`) operates over these two indexes. They are core capabilities, not optional extensions:

- If either tantivy index fails to open at shard spawn (corrupt segment, missing meta.json, snapshot-restore failure), the shard refuses to start: `ShardError::TantivyInitFailed { source }`. A degraded shard with a missing lexical lane would silently drop results the operator expects to see, which is worse than a missing shard the operator can diagnose.
- The post-recovery `IndexStatus::NeedsRebuild` signal is **not** a spawn failure — the tantivy maintenance worker handles rebuilds in the background while normal queries continue.
- There is no "lexical retrieval unavailable" runtime degradation. The lexical retriever is `Arc<dyn LexicalRetriever>` (non-optional) in `OpsContext`.

Operators who don't want to pay the disk + RAM cost of tantivy on a particular deployment have to opt out at build time, not at runtime — see the wedge note in [`../01_architecture/07_wedges_and_roadmap.md`](../01_architecture/07_wedges_and_roadmap.md).

## 5. Index size

For a shard with N memories at 384-dim vectors:

- HNSW graph nodes: N entries, each with a small list of edges.
- Default `M = 16` edges per layer, plus higher layers (typically <10% of N is in higher layers).
- Memory overhead: ~150 bytes per memory of graph structure (edges + id-map entry).
- Total: ~150 MB of graph for 1M memories.

The graph is **in addition** to a second full-precision copy of every vector: `hnsw_rs` stores its own `Vec<f32>` per node, so the index also holds 1.5 KB per memory (§02 §12). That is on top of redb's `memory_vectors` row and the arena slot.

## 6. Latency targets

For a single-shard ANN search. These are **design targets, not measurements** — no p99 has been measured on this index:

- p50: 1-3 ms.
- p99: 5-10 ms.

These targets assume:

- Memories range from 100K to 10M.
- ef_search = 64 (default).
- Vectors fit in memory (page cache hit on the arena).

For very large shards (10M+) or cold caches, latency grows. Brain's targets in [01.05 Hardware and Targets](../01_architecture/05_hardware_and_targets.md) are calibrated against the typical case.

## 7. Recall targets

"Recall@10" means: of the true top-10 nearest neighbors, what fraction does the ANN return?

These are **targets, not measurements.** Brain has no retrieval-only recall evaluation, so no figure below has been measured against this index — they are the ordering the HNSW literature reports at these beam widths:

- Default ef_search = 64: recall@10 target 95-98%.
- ef_search = 128: recall@10 target 98-99.5%.
- ef_search = 256: recall@10 target 99.5-100%.

Higher ef_search costs more compute. The default 64 is the balance most workloads accept. Note that at the shipped `ef_factor = 1` and a default top-K of 64 the beam equals `k` exactly; §01 §19 covers what that costs.

## 8. The interface

The vector index is a concrete type, not a trait. `HnswIndex` exposes:

```rust
impl HnswIndex {
    fn new(params: IndexParams) -> Result<Self, HnswError>;

    fn insert(&mut self, memory_id: MemoryId, vector: &[f32; VECTOR_DIM])
        -> Result<(), HnswError>;

    /// `ef = None` uses `params.ef_search`; `Some` is clamped to
    /// `[k, params.ef_search_max]`. Scores are exact cosine, sorted
    /// descending. Tombstoned and filtered-out ids are excluded.
    fn search<F>(&self, query: &[f32; VECTOR_DIM], k: usize, ef: Option<usize>, filter: F)
        -> Vec<(MemoryId, f32)>
    where
        F: Fn(MemoryId) -> bool;

    fn mark_tombstoned(&mut self, memory_id: MemoryId) -> Result<(), HnswError>;

    fn len(&self) -> usize;
}
```

There is no `remove`: deletion sets a bit in the index's tombstone bitmap and the node leaves the graph only at the next rebuild ([`04_concurrency.md`](04_concurrency.md) §5a).

The filter is a caller-supplied closure, not a filter struct. It is evaluated per candidate the graph returns, inside the search loop, before the top-K cut — so a selective filter is paid for with over-fetch and beam escalation rather than a second pass ([`05_filtering.md`](05_filtering.md) §2).

`insert` and `mark_tombstoned` are called through the shard's single writer handle. `search` is called concurrently by reader tasks, through the `SharedHnsw` reader handle that merges the published graph with the pending buffer.

## 9. Insert + search must coexist

Brain sustains writes and reads simultaneously. The HNSW must support:

- A search seeing every memory inserted before the search started.
- A search not observing an insert that lands while it runs — the search body is synchronous, so on the shard's executor none can.
- An insert not blocking the search.

This requires concurrency management, detailed in [`04_concurrency.md`](04_concurrency.md).

## 10. Position in the architecture

The vector index sits between the storage layer (which holds vectors) and the query planner (which orchestrates search):

```
Query Planner
     │
     │  search(query, k, ef, filter)
     ▼
ANN Index (HNSW)  ── holds its own copy of every vector it searches
     │
     │  rebuilt from
     ▼
redb `memory_vectors`  (the arena, at boot only)
```

The index holds the graph structure **and its own full-precision copy** of each vector; it does not reference arena slots. What a rebuild reads depends on when it runs: the boot rebuild reads the freshly-replayed arena, every runtime rebuild reads redb ([`06_persistence.md`](06_persistence.md) §2a).

---

*Continue to [`01_hnsw_basics.md`](01_hnsw_basics.md) for HNSW basics.*
