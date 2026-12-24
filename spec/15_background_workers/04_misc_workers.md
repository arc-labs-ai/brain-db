# 15.04 Miscellaneous Workers

The remaining workers, smaller in scope but still important for shard health.

---

## 1. Edge Scrub Worker

Removes orphaned edges — edges whose source or target memory no longer exists.

### 1.1 The problem

Edges are stored in both directions, in `EDGES_TABLE` and `EDGES_REVERSE_TABLE`. Slot reclamation deletes only the rows **keyed at** the reclaimed memory:

- `EDGES_OUT` where `source = M` — M's outgoing edges.
- `EDGES_IN` where `target = M` — M's incoming edges.

The paired entries, where M appears but is not the indexing key, survive:

- `EDGES_OUT[X, kind, M]` — X alive, target M gone.
- `EDGES_IN[X, kind, M]` — X alive, source M gone.

Those dangling rows are what the edge scrub worker removes. When it finds one, it removes the mirror in the other direction in the same write transaction.

### 1.2 The cycle

Every 30 minutes (`[workers] edge_scrub_interval_sec`):

1. Walk the tables, checking each row's source and target against `MEMORIES_TABLE`.
2. If either endpoint is gone, delete the row and its mirror in the same write transaction.

The two tables are walked differently, and the asymmetry is deliberate: `EDGES_OUT` is **cursor-driven across cycles**, resuming where the last cycle stopped, while `EDGES_IN` gets a full pass every cycle. Once slot reclamation has done its job `EDGES_IN` is the smaller of the two, so a second cursor would buy little. The cursor is in-process and lost on restart, which is harmless — deleting an already-deleted row is a no-op.

A cycle is bounded by `batch_size` (5 000) and `max_runtime` (5 s), both code defaults.

### 1.3 Cost

Per row the work is up to two `MEMORIES_TABLE` point lookups. A cycle's cost is bounded by `batch_size` and `max_runtime`; a full pass over `EDGES_OUT` takes as many cycles as the table needs at 5 000 rows each, while `EDGES_IN` is fully covered every cycle.

No figure has been measured.

### 1.4 Optimization

Pre-computing the scrub set at reclamation time — the reclaim worker recording which paired rows it orphaned — would remove the scan entirely. It is a design goal, not shipped; the periodic walk is smaller and needs no extra state.

---

## 2. Counter Reconciliation Worker

Verifies and corrects denormalized counters.

### 2.1 The problem

Brain denormalizes `MemoryMetadata.edges_out_count` and `edges_in_count` — a memory's edge counts, maintained by the mutations that create and delete edges. Bugs or partial recoveries could let them drift from the edge tables.

**That pair is all this worker reconciles.** `SessionMetadata.memory_count`, space-level counters and per-shard totals are not touched: there is no sessions table, no space admin op and no cluster layer for them to be reconciled against. Extending the worker to them is a design goal, not shipped.

### 2.2 The cycle

Hourly (`[workers] counter_reconciliation_interval_sec`, default 3 600):

1. Walk `MEMORIES_TABLE` above an in-process cursor.
2. For each row, recompute `edges_out_count` and `edges_in_count` from the edge tables.
3. Compare against the stored counts and correct any that differ.

**This is a cursor walk, not a sample.** There is no sampling and no random selection: the cursor advances each cycle and wraps at the end of the table, so the whole table is covered eventually and in key order.

The cycle is bounded by `batch_size` and `max_runtime` (30 s). `batch_size` for this worker **defaults to 1**, so a default deployment checks one memory per hour — the walk is deliberately a trickle, because drift is expected to be absent and the check exists to catch a bug rather than to keep a hot counter honest. An operator who wants real coverage raises the cadence; the batch size is a code default with no key.

The persisted cursor is exactly one 16-byte big-endian memory ID. A malformed
cursor is reported as storage corruption before any repairs. Repairs and
cursor advancement commit in one transaction
(`crates/brain-metadata/src/tables/counter_reconcile_cursor.rs`,
`crates/brain-workers/src/workers/counter_reconcile.rs`).

### 2.3 The drift detection

A corrected row is a fixed bug symptom, not a routine event: in normal operation the drift rate is zero. There is no percentage threshold and no alert — the signal is `brain_worker_processed_total{worker="counter_reconcile"}` rising at all, together with the worker's trace output.

Any nonzero rate is worth investigating.

### 2.4 The cost

Per memory the work is two edge-table scans. At the default batch of one row per hour the cost is immaterial; `max_runtime` (30 s) bounds the cycle whatever the batch size. No figure has been measured.

---

## 3. Embedder Cache Eviction

Age-prunes the embedder's cue cache (recall queries with cached embeddings).

**The worker is a no-op in every deployment today.** Read §3.4 before relying on anything here.

### 3.1 The cache

The cue cache (described in [07.03 Caching](../07_embedding/03_caching.md)) maps `(text, model_fp) → vector`. It is an LRU on `brain_embed::CachingDispatcher`, bounded by entry count: `[embedder] cache_size`, 10 000 in `config/dev.toml`, validated ≥ 1 at boot.

### 3.2 What the worker adds

The LRU already evicts by size on each access. This worker is the **age**-based prune on top of it: entries older than `DEFAULT_CACHE_MAX_AGE` (7 days) are removed whether or not the cache is near its size bound, so a long-lived entry nobody uses does not hold a slot.

### 3.3 The cycle

Every 60 seconds (`[workers] embedder_cache_eviction_interval_sec`) — not hourly:

1. Call `prune_older_than(max_age)` on the injected `CacheEvictionSource`.
2. Report the number of entries pruned.

### 3.4 The source is disabled

The worker is wired to `DisabledCacheEvictionSource`, whose `prune_older_than` returns `Disabled`. **Nothing is pruned, on any deployment.**

Two things are missing, and both are outside this worker: `brain_embed`'s `CachingDispatcher` exposes no `prune_older_than`, and `OpsContext.executor.embedder` is an `Arc<dyn Dispatcher>` with no way to reach the cache through the trait. Until both land, the worker ticks every minute and returns zero.

The consequence is bounded rather than alarming: the LRU's size bound still holds, so the cache cannot grow without limit — it simply keeps stale entries that the age prune would have dropped. A real eviction source is a design goal, not shipped.

This is the same pluggable-seam shape as the WAL-retention and snapshot workers, both of which *do* have a live source injected.

---

## 4. There is no cluster worker

Brain is a single-node server. Clustering, replication and failover are **not shipped and not planned** — see [01.05 Hardware and Targets](../01_architecture/05_hardware_and_targets.md).

There is therefore no heartbeat worker, no node-failure detector, no rebalancer and no cluster-wide stats collector, and no `WorkerKind` variant reserved for one. Every one of the 32 workers is per-shard.

---

## 5. Snapshot Worker

**On by default.** Its checkpoint bounds the WAL replay the next restart has to do, which is why it is not opt-in.

### 5.1 The cycle

The worker polls every half of the boot replay budget (`[server] boot_replay_budget_ms`, default 5 000). A poll checkpoints only when the log bytes appended since the last checkpoint began reach the derived threshold:

- threshold = replay floor × (budget − poll);
- replay floor = the larger of the boots' measured replay throughput less `sqrt(n − 1)` standard deviations (`n` boots measured; Cantelli bounds the share of measured replay time slower than it by `1/n`), and the fastest the log has grown between two polls of this process;
- a boot measures the log bytes recovery read over the wall time it took, and the shard keeps the time-weighted record in `replay-rate` at its root.

The threshold's bytes replay within `budget − poll` at the floor, and the bytes appended during one poll replay within the poll, because a shard cannot append faster than it replays. A shard with no measurement and no observed growth checkpoints whenever its log has grown.

When it checkpoints, it:

1. Takes a snapshot through the injected `SnapshotSource`.
2. Applies the retention policy, deleting older snapshots but never dropping below `MIN_SNAPSHOTS_KEPT = 1`.

A shard whose HNSW is empty is skipped, so an idle shard does not write redundant `CHECKPOINT` records.

### 5.2 What a snapshot contains

Partial, and the gap matters for restore expectations: `ShardSnapshotSource` persists **the memory HNSW graph** (`SharedHnsw::save_snapshot`), which is what gives a fast index cold-start. Full-shard orchestration — the arena plus metadata-redb plus WAL-tail reflink bundle, its `manifest.json`, and the checkpoint-then-copy sequencing — is **not wired**. A snapshot is an index accelerator, not a backup.

Deployments that want real backups use external tooling against the data directory. That remains the recommendation.

### 5.3 Configuration

One key, the boot replay budget, and the worker derives its threshold and cadence from it:

```toml
[server]
boot_replay_budget_ms = 5000
```

There is **no `[workers.snapshot]` section** — no `enabled`, no `retention_count`, no `retention_max_age`. Writing one fails boot under `deny_unknown_fields`. The retention policy and `MIN_SNAPSHOTS_KEPT` are code defaults.

An operator who wants snapshots off pauses the worker: `POST /v1/workers/snapshot/stop`. On-demand snapshots and restore are admin routes — `POST /v1/snapshots`, `GET /v1/snapshots`, `POST /v1/snapshots/{id}/restore`, `DELETE /v1/snapshots/{id}` — and are independent of this worker.

---

## 6. The "all workers" list

Twelve of the 32 `WorkerKind` variants belong to the **substrate maintenance** family. The other twenty are in [`00_purpose.md`](00_purpose.md) and [`06_typed_graph_workers.md`](06_typed_graph_workers.md).

Each row's key is the one `[workers]` cadence key that governs it. There is no `[workers.<name>]` section for any of them, and no `enabled` key for any of them:

| Worker | Registry name | Cadence key | Default |
|---|---|---|---|
| Decay | `decay` | `decay_interval_sec` | 3 600 |
| Access boost | `access_boost` | **none** | 10 s, a property of the build |
| Consolidation | `consolidation` | `consolidation_interval_sec` | 300 |
| HNSW maintenance | `hnsw_maintenance` | `hnsw_maintenance_interval_sec` | 300 |
| Space graph warming | `space_graph_warm` | `space_graph_warm_interval_sec` | 30 |
| Idempotency cleanup | `idempotency_cleanup` | `idempotency_cleanup_interval_sec` | 3 600 |
| Slot reclamation | `slot_reclamation` | `slot_reclamation_interval_sec` | 600 |
| WAL retention | `wal_retention` | `wal_retention_interval_sec` | 60 |
| Edge scrub | `edge_scrub` | `edge_scrub_interval_sec` | 1 800 |
| Counter reconciliation | `counter_reconcile` | `counter_reconciliation_interval_sec` | 3 600 |
| Embedder cache eviction | `embedder_cache_evict` | `embedder_cache_eviction_interval_sec` | 60 |
| Snapshot | `snapshot` | — (derived from `[server] boot_replay_budget_ms`) | budget ÷ 2 |

Ten of the twelve workers have cadence keys. The registry name is also the `worker=` metric label and the `{name}` in `POST /v1/workers/{name}/{stop|start|run-now}`. The keys for `counter_reconcile` and `embedder_cache_evict` are `counter_reconciliation_interval_sec` and `embedder_cache_eviction_interval_sec`, respectively.

All run per-shard. No server-global or cluster worker exists (§4).

In a default deployment, consolidation has no summarizer backend, embedder cache eviction uses a disabled source (§3.4), and the recall branches of HNSW maintenance lack recall estimates.

---

## 7. The "should you add a worker?" question

When considering a new worker, ask:

- Is the work needed for shard health (correctness, performance)?
- Can it be done in the request path? (Probably not — that's why it's a worker.)
- Can it be done by an operator action instead? (If yes, prefer that.)
- What's the maintenance cost (testing, debugging)?

Workers add complexity. Each one is a long-running task that can fail. Add them sparingly.

---

*Continue to [`05_failure_modes.md`](05_failure_modes.md) for failure modes.*
