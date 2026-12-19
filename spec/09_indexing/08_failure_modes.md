# 09.08 ANN Index Failure Modes

What can go wrong with the HNSW index and how Brain responds.

## 1. Insert OOM

**Failure mode.** The HNSW insert tries to allocate (for new edges, ID maps, etc.) and fails.

**Detection.** Allocation returns null / error.

**Response.** The encode **fails**. The insert runs after the WAL append and before the redb write transaction opens, so a failed insert abandons the encode before any metadata commits: the client gets an error and no `memories` row exists.

There is no degraded-success state and no retry worker. A WAL record for the attempt is durable, and replay is what resolves it.

**Operator action.** Address memory pressure: add RAM, reduce shard count per node, restart.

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

There are no per-search candidate-count metrics. The only HNSW series on `GET /metrics` are `brain_hnsw_node_count`, `brain_hnsw_tombstone_count` and `brain_hnsw_tombstone_ratio`.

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

**Detection.** `brain_hnsw_tombstone_ratio{shard}` on `GET /metrics`, and the maintenance worker's own 300 s sample.

**Response.** Above 0.30 the worker rebuilds, and the rebuild drops every tombstoned node. Between 0.15 and 0.30 it records the intent and **rebuilds nothing** — the forgotten memories keep their full index footprint indefinitely in that band.

**Operator action.** For high deletion rates, call `POST /v1/rebuild-ann?shard=N` rather than waiting for the ratio. The thresholds are compiled defaults, not config keys, so "adjust the threshold" is a code change.

## 6. Insert during entry-point change

**Failure mode.** A read sees a stale entry point because an insert was updating it.

**Detection.** This cannot occur. An insert on the write path appends to the pending buffer and never touches a published graph, so no insert changes an entry point that a reader can observe. The entry point changes only when a flush builds a new graph and publishes it whole through `ArcSwap`, and a published `MainEpoch` is immutable.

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
- The pending buffer being large, since a search brute-forces it alongside the graph.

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

**Detection.** `brain_hnsw_tombstone_ratio` stays high across the worker's 300 s ticks. There is no `last_rebuild_at` series to pair it with — that metric family is deferred.

**Response.** None automatic, and nothing rate-limits a rebuild either: the worker's only cadence is its interval.

**Operator action.** Reduce the deletion rate, increase shard count so each shard's churn is lower, or move to faster hardware. Note that two copies of the graph are resident during a rebuild and nothing caps that; a shard sized so two copies do not fit is a shard whose rebuild cannot run.

## 12. Concurrent query during rebuild

**Failure mode.** A search runs during a rebuild. Which HNSW does it use?

**Detection.** Implementation handles this via arc-swap: the search uses whichever HNSW was published when it loaded its reference. Rebuilds publish atomically; searches don't see partial state.

**Response.** None needed.

**Operator action.** None.

## 13. The hnsw_rs internal bug

**Failure mode.** A bug in the underlying hnsw_rs crate causes wrong results, panics, or memory issues.

**Detection.** Hard to detect generally; specific bugs may show up as crashes or poor recall.

**Response.** Upgrade hnsw_rs; report upstream.

**Operator action.** Stay on stable hnsw_rs versions.
