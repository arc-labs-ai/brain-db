# 09.08 Vector Index Failure Modes

What can go wrong with the vector indexes and how Brain responds. The first part covers an exact space's tiers ([`00_purpose.md §2`](00_purpose.md)); the rest covers the shard-level memory HNSW over the namespace store.

## The tiers of an exact space

No failure of an index fails a recall or a write. Every index is derived from the space's vector frames and `MEMORIES_TABLE`, and every candidate is re-read and re-scored from the query's snapshot, so an index fault can lose candidates but never return a wrong row ([`00_purpose.md §1`](00_purpose.md)).

### X1. The budget refuses the RAM ANN

**Failure mode.** The shard's `VectorBudget` cannot hold the generation's graph.

**Response.** An index whose rows × `ann_bytes_per_node` exceed the budget's
capacity less its pinned bytes is `Refused` before any build work; the plan
carries the refusal in EXPLAIN and wants the index again once its rows fit.
A build step short of bytes requests one eviction pass in GDSF
order. Eligible entries are unheld chunks and finished, unpinned graphs last
probed before the build began. If the step still cannot finish, the index
moves to `OverBudget` and releases its reservation. A later want rebuilds it
once fewer bytes are reserved elsewhere in the shard's budget. Meanwhile the
planner runs `exact` or `exact-bounded` according to the scan's share. The
frame carries `SemanticPartial` for a bounded read
([`00_purpose.md §4`](00_purpose.md)).

**Detection.** One INFO line per build, `memory ann index built`, with `outcome=over_budget`, `nodes`, `index_bytes` and `build_ms` (`crates/brain-server/src/shard/space_operations/memory_ann_build.rs:63-89`). The recall trace's `index_wanted` and `strategy` show which path ran.

**Operator action.** None required. Give the shard more index memory (the machine's graph-cache share) if large spaces should probe instead of scan.

### X2. A build step cannot read a row or frame

**Response.** The index is dropped and the build ends `Failed`; a later recall asks for a new one. Recalls run exact meanwhile.

**Detection.** WARN `memory ann index build failed` with the error (`memory_ann_build.rs:80-86`).

**Operator action.** Investigate the space's storage; the same fault surfaces on the exact path.

### X3. The generation changes during a build

**Response.** A build whose generation left residency, was replaced, or whose index was invalidated (a restore or a subject erasure) ends `Withdrawn` and changes nothing (`memory_ann_build.rs:22-35`, `:74-79`).

### X4. Restart

**Response.** The RAM ANN is never persisted, so every generation starts `Absent` after a restart (`memory_ann.rs:19-21`). Recalls are exact, or `exact-bounded` with `SemanticPartial`, until a plan asks for the index and its background build finishes. Nothing blocks the shard on it.

### X5. A heavily tombstoned RAM ANN

**Response.** There is no rebuild worker for the RAM ANN. The planned beam widens by the index's tombstoned share; a beam wider than `ef_search_max` is never planned, and the scan runs instead ([`02_hnsw_operations.md` R3–R4](02_hnsw_operations.md)). An invalidation or eviction drops the graph, and the next want rebuilds it from the live rows.

## The shard-level memory HNSW

## 1. Pending overlay full

**Failure mode.** A write's index mutations do not fit the bounded pending overlay ([`04_concurrency.md §4`](04_concurrency.md)).

**Response.** The write reserves its overlay slots **before** its WAL append, so a refusal leaves nothing durable: `PendingIndexFull` is retryable once a publication or a dropped reservation frees slots, and a batch larger than the whole capacity is refused as an invalid request (`crates/brain-ops/src/writer/submit.rs:653-675`). A refusal also signals the maintenance worker to publish (`crates/brain-index/src/shared.rs:468-470`).

Once reserved, the overlay commit after the redb commit cannot be refused (`submit.rs:928-932`).

**Operator action.** None for transient refusals. Sustained refusals mean publication cannot keep up; see §11.

## 2. Search returns empty when results expected

**Failure mode.** A search returns 0 results when the agent expects more.

**Possible causes:**
- The shard is empty (no memories yet).
- All matching memories are tombstoned.
- Filters are too restrictive — most often the namespace wall, which is unconditional.
- The query named a space that holds nothing.
- The statement corpus is being queried and the `StatementEmbed` worker is not running, so it is empty.
- The HNSW is corrupted.

**Detection.** No automatic detection. Application observes "empty results" and investigates.

**Response.** None automatic. The diagnostic is `TRACE`, which executes the query and renders per-retriever latency, status and result count plus the filter chain's survivor counts, alongside the effective fusion `k`. `EXPLAIN` renders the plan without executing it.

There are no per-search candidate-count metrics and no HNSW series on `GET /metrics`. `GET /v1/diagnostics/debug-snapshot` reports each shard's HNSW `node_count` and `tombstone_count` (`crates/brain-server/src/admin/handlers/diagnostics/debug_snapshot.rs:67-72`).

## 3. HNSW corruption

**Failure mode.** The in-memory HNSW data structure is corrupted (a bug, hardware fault).

**Detection.** Searches return clearly-wrong results, panics during traversal, etc. Nothing detects this automatically.

**Response.** None automatic. A rebuild produces a graph consistent with the live set.

**Operator action.** `POST /v1/rebuild-ann?shard=N`. Investigate the cause; check error logs.

## 4. Recall regression

**Failure mode.** Recall has dropped over time (degraded graph quality).

**Detection. None. This is unmonitored.** The maintenance worker's decision function carries recall thresholds — full rebuild below 0.90, record-intent below 0.93 — but `recall_estimate` is stamped `1.0` on every tick because query-sample logging is not wired. The branches are unit-tested as pure functions and can never fire in a running shard.

**Response.** None. No rebuild is ever triggered by recall.

**Operator action.** Recall degradation has to be noticed from outside the engine. The only lever is an explicit rebuild. Tombstone accumulation — which is the mechanism most likely to degrade recall — *is* monitored, via §5.

## 5. Excessive tombstones

**Failure mode.** Tombstone ratio rises; search spends its over-fetch on tombstoned candidates and escalates its beam to compensate.

**Detection.** The debug snapshot's `node_count` and `tombstone_count` (§2), and the maintenance worker's own sample every `workers.hnsw_maintenance_interval_sec` (300 s by default, `crates/brain-workers/src/config.rs:195`).

**Response.** Above 0.30 the worker rebuilds, and the rebuild drops every tombstoned node. Between 0.15 and 0.30 it records the intent and **rebuilds nothing** — the forgotten memories keep their full index footprint indefinitely in that band.

**Operator action.** For high deletion rates, call `POST /v1/rebuild-ann?shard=N` rather than waiting for the ratio. The thresholds are compiled defaults, not config keys, so "adjust the threshold" is a code change.

## 6. Insert during entry-point change

**Failure mode.** A read sees a stale entry point because an insert was updating it.

**Detection.** This cannot occur. A write commits to the pending overlay and never touches a published graph, so no write changes an entry point that a reader can observe. The entry point changes only when a publication builds a new graph and swaps the whole read view through `ArcSwap` ([`04_concurrency.md §4`](04_concurrency.md)).

**Response.** None needed; this is correctness-preserving.

**Operator action.** None.

## 7. ID map inconsistency

**Failure mode.** The forward and reverse maps disagree about a node — forward says id X maps to internal 5, reverse says 5 maps to id Y ≠ X.

**Detection.** Not detected by a scrub, and there is no periodic consistency assertion. What `IdMap` does catch is the case that would *create* the inconsistency: inserting a `MemoryId` already present returns `IdMapError::AlreadyInserted` without advancing the counter, which surfaces as `HnswError::DuplicateMemoryId` and fails the encode rather than letting `hnsw_rs` silently overwrite. Exhausting `u32` internal ids returns `IdMapError::Exhausted`, unreachable at the 10M per-shard ceiling.

A reverse-map lookup that finds no `MemoryId` for an internal id the graph returned logs a warning and drops that candidate; the search continues.

**Response.** Fail the write, or drop the candidate. Neither triggers a rebuild.

**Operator action.** Report the bug; rebuild to get a fresh map.

## 8. Reclaimed slots and stale ids

**Failure mode.** A memory's slot has been reclaimed and a reader still holds its `MemoryId`.

**Detection.** On the brute-force lane, `SpaceVectorSource::vector_at(slot, expected_version)` returns `None` when the stored slot version does not match, and the candidate is dropped fail-soft. There is **no** periodic scrub comparing HNSW nodes against slot versions.

**Response.** The index needs none: `hnsw_rs` holds its own vector copy, so a node references no slot and a reclaimed slot cannot corrupt a search result. The tombstoned node leaves the graph at the next rebuild.

What makes the id itself safe is retirement: reclamation records a version above the one it freed in `slot_versions`, so a re-minted slot can never reproduce the old `MemoryId`.

**Operator action.** None.

## 9. Search latency spike

**Failure mode.** Search latency jumps far above the ~5 ms p99 target. No p99 has been measured, so the baseline is a target rather than an observed figure.

**Possible causes:**
- Tombstone accumulation, which makes the search escalate its over-fetch and beam.
- A large `ef` from the planner, since the beam is derived from `k`.
- Concurrent heavy operations on the same shard executor.
- A full pending overlay, since a search brute-forces it alongside the graph; its size is bounded by the overlay capacity.

**Detection.** `TRACE` reports per-retriever latency for the query it ran.

**Response.** None automatic.

**Operator action.** Investigate. Possibly trigger a manual rebuild, allocate more RAM, or split the shard.

## 10. The "first search after restart" cold path

**Failure mode.** The first searches after restart are slow.

**Detection.** Implicit; nothing reports it.

**Response. There is no index warmup.** Brain does not issue startup queries and does not pre-touch graph paths. What a restart does pay for is the boot rebuild or snapshot load, and the shard does not serve until that completes — so the first query meets a fully built index, just a cold page cache.

**Operator action.** For latency-sensitive deployments, drive synthetic traffic after restart before redirecting real traffic.

## 11. Rebuild can't keep up

**Failure mode.** The workload generates tombstones faster than rebuilds remove them.

**Detection.** The debug snapshot's tombstone count stays high across the worker's cycles, or writes keep returning `PendingIndexFull` (§1). There is no `last_rebuild_at` series.

**Response.** None automatic, and nothing rate-limits a rebuild either: the worker's only cadence is its interval.

**Operator action.** Reduce the deletion rate, increase shard count so each shard's churn is lower, or move to faster hardware. Note that two copies of the graph are resident during a rebuild and nothing caps that; a shard sized so two copies do not fit is a shard whose rebuild cannot run.

## 12. Concurrent query during rebuild

**Failure mode.** A search runs during a rebuild. Which HNSW does it use?

**Detection.** Implementation handles this via arc-swap: the search uses the read view it loaded. Rebuilds run on the blocking pool and publish atomically; searches don't see partial state. A publication whose captured view was overtaken by another epoch or a subject erasure is discarded rather than installed (`crates/brain-index/src/shared.rs:553-565`).

**Response.** None needed.

**Operator action.** None.

## 13. The hnsw_rs internal bug

**Failure mode.** A bug in the underlying hnsw_rs crate causes wrong results, panics, or memory issues.

**Detection.** Hard to detect generally; specific bugs may show up as crashes or poor recall.

**Response.** Upgrade hnsw_rs; report upstream.

**Operator action.** Stay on stable hnsw_rs versions.
