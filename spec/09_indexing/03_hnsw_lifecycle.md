# 09.03 HNSW Lifecycle

Persistence and maintenance. Every vector index is derived state. The first part states the lifecycle of an exact space's tiers; the rest specifies how the shard-level memory HNSW over the namespace store is rebuilt on startup, snapshotted for fast restart, and maintained.

## The tiers of an exact space

| Event | Exact scan | RAM ANN | Disk IVF |
|---|---|---|---|
| Generation becomes resident | nothing to load | `Absent` | `Loading` once planned: the first recall that plans it reads the manifest |
| Scan dearer than a probe, by more than noise or past its share | runs (`exact` or `exact-bounded`) and sets `ann_wanted` | built in background steps when the rows fit the vector budget; `Refused` before any build when they cannot | built in background steps when they can never fit, or the budget refuses the RAM ANN |
| Vector record commits | reads it from the committed pointers | admits the vectors | appends codes to the list tails |
| Forget, supersede, reclaim | the re-read refuses the row | tombstones the node | raises the list's dead count; compaction at `dead_bytes ≥ live_bytes` |
| Subject erased | the key is gone; rows fail to open | dropped to `Absent` | chunks under the key fail to open; the domain's cached chunks are dropped |
| Budget pressure | none | evicted coldest first, else `OverBudget` (retryable) | cached chunks evicted by the budget's CLOCK; the index stays on disk |
| Restart | nothing to recover | `Absent`, rebuilt on demand | manifest loaded lazily; tail rebuilt from placements past its watermark |

[`06_persistence.md`](06_persistence.md) specifies the disk layout, publish
protocol, crash recovery and the shared budget; [`02_hnsw_operations.md`](02_hnsw_operations.md)
R1–R4 specify the RAM ANN's build, admit, probe and retire. Builds, compaction
and splits run on the shard's build seat; a build step is sized so a
foreground recall waits at most one step. While a structure is not ready the
planner serves the space from the paths that are
([`00_purpose.md §3`](00_purpose.md)), so no build or rebuild blocks a recall.

No exact-space index takes part in a snapshot bundle or a checkpoint
([08.05 §3](../08_storage/05_checkpointing.md)).

## Persistence of the shard-level memory HNSW

The shard-level HNSW index is never a primary on-disk structure. A graph dump is written on every snapshot cycle and loaded at startup when it verifies, and the rebuild from durable state is always there underneath it. This section specifies both paths and how a restart chooses between them.

### 1. Why no primary persistence

The HNSW graph is derived state — given the sealed vectors in redb and which memories are active (in the metadata), the graph can be rebuilt deterministically.

The graph is never the primary copy of anything, and the rebuild path is always
available:

- **The graph is large** — ~150 MB per million memories.
- **The graph is fragile** — a partial write or corruption corrupts the entire structure; partial recovery is hard.
- **The rebuild is affordable** — ~30 seconds for 1M memories.
- **redb payloads and metadata are the source of truth** — the graph is derived state, so a dump is an optimisation and never an authority.

That is why a dump is refused rather than trusted whenever anything about it
fails to verify (§5.2), and why a restored backup rebuilds instead of loading
one (§9). What the dump buys is restart time, which is the whole reason the
snapshot worker writes one on every cycle (§5).

### 2. The rebuild procedure

At startup, after WAL replay completes ([08.04 Recovery](../08_storage/04_recovery.md)):

```
1. Initialize an empty HNSW with configured parameters.
2. Enumerate active memory rows and resolve their sealed vectors from redb
   through RedbRebuildSource, using the same source as runtime rebuilds
   ([06_persistence.md](06_persistence.md) §2a).
3. For each pair, in order:
   a. Insert into HNSW.
   b. Update the id map.
4. Publish the result, folding in the pending buffer so a boot-time
   insert cannot be lost.
5. The shard is marked ready.
```

Step 3 is **sequential**. The insert loop runs on the shard's own executor, one
vector at a time, which keeps the build deterministic and keeps the ordering
that graph quality depends on (§4).

For 1M memories on commodity hardware the sequential build is ~30 seconds. The
`hnsw_rs` parallel insert path would bring that to ~5 seconds on 16 threads;
Brain does not use it, so that figure is headroom rather than a measurement of
this path. The snapshot path (§5) is what makes the 30 seconds rare, not
parallelism.

### 3. Active memories only

Only active (non-tombstoned) memories are inserted into the rebuilt HNSW. Tombstoned memories are skipped — the rebuild is also a "compaction" in the sense that it strips out tombstones.

### 4. Memory order

The order of insertion during rebuild affects HNSW quality slightly. Metadata-store order is used, which is roughly insertion order — but not because of a timestamp. A `MemoryId` packs `shard_id` (u16), `slot_id` (u48) and `version` (u32), with no time component anywhere in it. Within one shard the leading `shard_id` is constant, so byte order is slot order, and slots come from a monotonic counter: later encodes get higher slots. That is what makes a keyed scan approximate creation order.

For pathological inputs (e.g., memories that lie exactly on a 1D manifold), insertion order matters more. For typical workloads, the order is effectively random.

### 5. Fast-restart persistence

For deployments wanting faster restart, a serialized HNSW can be written to disk during checkpointing. This is the **HNSW snapshot**.

#### 5.1 Procedure

Taking a snapshot brackets a checkpoint and then lays out a bundle. The graph dump belongs to the **bundle**, not to the checkpoint sequence: CHECKPOINT_BEGIN → msync the arena → CHECKPOINT_END carries no index step at all. After CHECKPOINT_END, alongside the reflinked arena, metadata and WAL segments:

1. Write the published graph as three files under the bundle directory, at the basename `hnsw`.
2. Stamp the checkpoint's durable LSN into the wrapper as `taken_at_lsn`.

Writes are never paused — not for the checkpoint and not for the dump. There is no drain anywhere in the path, and no stall to budget for. The shard runs blocking persistence and bundle I/O on the blocking pool. Recovery replays writes above the durable checkpoint. See [08.05 Replay Checkpoints](../08_storage/05_checkpointing.md) §3.1 for why the durable watermark makes a drain unnecessary.

A snapshot is a **triple**, because hnsw_rs's own dump is two files and Brain's wrapper is the third:

```
<dir>/hnsw.hnsw.graph     hnsw_rs graph dump
<dir>/hnsw.hnsw.data      hnsw_rs data dump
<dir>/hnsw.brain          Brain's wrapper, written LAST
```

The wrapper is written last, so its presence is the marker for "snapshot complete", and it carries the BLAKE3 of each sibling so cross-file integrity is verifiable from the wrapper alone:

```
[header: 64 bytes]
  magic: "BHNS"
  shard_uuid: [u8; 16]
  taken_at_lsn: u64
  graph_node_count: u64
  parameters: { m, ef_construction, ef_search, ef_search_max }
  vector_dim: u32
  ef_factor: u32
  header_crc32c: u32             (CRC32C over bytes [0..60))
[id_map: count, then (memory_id, internal_id) pairs, then next_internal_id]
[tombstones: bitmap words + set count]
[graph_hash: BLAKE3 of hnsw.hnsw.graph]
[data_hash:  BLAKE3 of hnsw.hnsw.data]
[footer: 8 bytes — BLAKE3 of everything before it, truncated to u64]
```

#### 5.2 Restore

At startup, the shard takes the most recent snapshot directory and, if its triple loads and verifies:

1. Verify the wrapper magic, exact payload length, shard UUID, header CRC, footer checksum, and both sibling hashes. Check that the header parameters are in range and that its vector dimension matches the build’s `VECTOR_DIM`.
2. Parse the wrapper body, refusing it when it is truncated or carries trailing bytes. Check that the header's `graph_node_count` equals the ID map's entry count.
3. Rebuild the ID map and tombstone bitmap, refusing an ID map whose entry count differs from `next_internal_id`, that holds an internal id at or above `next_internal_id`, or that repeats a memory id or an internal id, and a tombstone bitmap with a bit set at or above `next_internal_id` or whose set count differs from its population.
4. Check that the graph file's M and dimension match the header, and that the graph's point count (`nb_point`) equals `next_internal_id`. Deserialize the graph. At server boot the index then takes the configured parameters: a graph whose M or ef_construction differs from the configuration is refused and the shard rebuilds; otherwise the configured `ef_search`, `ef_search_max` and `ef_factor` replace the header's.
5. Tail-replay: scan the arena and push every memory the loaded graph doesn't hold into the pending buffer. Those are the writes that landed after `taken_at_lsn`.
6. Reconcile deletes: for every id the snapshot holds, re-tombstone the ones redb now marks inactive. The arena tail carries only active memories, so a FORGET that landed after `taken_at_lsn` is invisible to step 5 and would otherwise leave a ghost node — a live top-k slot diverging from redb indefinitely.
7. The HNSW active set now matches redb's.

Any failure along the way — no snapshot, wrong magic, malformed payload length, wrong shard_uuid, failed CRC or hash, out-of-range header parameters, a dimension mismatch with the build, a truncated or over-long wrapper body, a node count that disagrees between the header, the ID map and the graph, an invalid ID map or tombstone bitmap, a graph M or dimension mismatch with the header, construction parameters that differ from the configuration, hnsw_rs deserialization error — logs and falls through to the full rebuild. The rebuild is correct on its own; the snapshot only makes it faster.

For a snapshot covering 1M memories plus 1000 post-snapshot WAL records:
- Snapshot deserialize: ~1-2 seconds.
- WAL replay for HNSW: ~1 second.
- Total: ~3 seconds.

Compared to ~5 seconds rebuild from scratch, the gain is modest at this size. For larger shards (10M+) or slower hardware, the gain is more meaningful.

#### 5.3 Failure modes

If the snapshot is corrupted (CRC fails, deserialize errors), the system falls back to full rebuild. No data loss; just slower startup.

If the snapshot is older than the metadata (some checkpointing failure), the LSN comparison detects this and the system rebuilds rather than using a stale snapshot.

### 6. What a restart actually costs

The graph dump rides in the backup bundle, taken every
`[workers] snapshot_interval_sec` (3 600 seconds by default). Boot uses the
dump when it verifies and rebuilds the index when it is missing or refused.

| Path | Restart time (1M) | Disk overhead |
|---|---|---|
| Dump loads | 3-5 s | ~150 MB per snapshot |
| Dump missing or refused | ~30 s | — |

WAL replay is governed separately by `[server] boot_replay_budget_ms` (5 000 ms
by default). The checkpoint worker uses this budget and measured rates to
bound the WAL above the durable checkpoint. The replay checkpoint writes no
graph dump. See [Background workers §5](../15_background_workers/04_misc_workers.md#5-replay-checkpoints-and-backup-bundles).

### 7. Rebuild after restoring durable state

The memory HNSW reads active membership and sealed vectors from redb at boot
and runtime. An arena image cannot substitute for missing or damaged payload
rows: it contains only 64-byte slot metadata. Restore a verified coherent
snapshot and its WAL rather than mixing independently dated arena and redb
files. Ordinary replay skips through the snapshot's durable watermark.

### 8. Recovery integration

HNSW rebuild happens after WAL replay during startup recovery:

```
1. Open metadata store.
2. Open arena.
3. Replay WAL.
4. (Optional: deserialize HNSW snapshot if present and valid.)
5. Rebuild HNSW from active memories (or replay-from-snapshot path).
6. Mark shard ready.
```

Steps 1-5 are sequential within a shard. Across shards, they happen in parallel.

### 9. Snapshot vs full backup

The HNSW snapshot is a fast-restart artifact, not a backup. The arena and metadata are sufficient to reconstruct everything, so the snapshot bundle's manifest ([08.06 Snapshots](../08_storage/06_snapshots.md)) deliberately leaves the HNSW triple out of the files it hashes: a restored bundle rebuilds the index rather than trusting a graph from it.

What the triple does serve is this shard's own restart, where the directory it was written into is still the one the shard reads.

### 10. Cross-version persistence


So a restart on a binary whose snapshot format moved is a slower first start, never a wrong index and never data loss — the graph is derived state, and the arena and metadata it derives from are untouched.

### 11. The "warm" rebuild

For large shards where rebuild takes a meaningful fraction of a minute, a "warm" path could expose: respond to read queries against the partially-built index (with degraded recall) while rebuild completes.

This is not implemented, and it is not planned. The shard is not registered as serving until its boot rebuild or snapshot load completes; a query routed to a shard that is not there answers `ShardUnavailable`.

The shard-level HNSW has no partial readiness. Exact spaces never wait on an index: the planner serves them from the paths that are ready and marks an approximate or partial read on the recall frame (`SemanticApproximate`, `SemanticPartial`; [`00_purpose.md §4`](00_purpose.md)).

## Maintenance of the shard-level memory HNSW

The shard-level HNSW index degrades over time as memories are added and removed. The maintenance worker monitors quality and rebuilds when needed.

### 12. Why maintenance

Two kinds of degradation:

#### 12.1 Tombstone accumulation

Each FORGET adds a tombstone. Tombstones consume graph edges without contributing to results. Above ~30%, search recall and latency suffer noticeably.

#### 12.2 Topological drift

The HNSW graph's quality depends on the order of insertions. Over time, with many inserts and pseudo-deletes (tombstones), the graph's edge structure becomes suboptimal — the M edges per node may not be the best M edges for current navigability.

Rebuilding from scratch produces a graph that's optimal for the current memory set.

### 13. The maintenance worker

A background task per shard:

```
loop {
    sleep(hnsw_maintenance_interval_sec);  // 300 s in both shipped configs

    let stats = collect_index_stats(shard);   // IndexStats
    match decide_action(stats, thresholds) {
        Action::None => continue,
        Action::ScheduleRebuildSoon => record_intent(shard),
        Action::FullRebuild => full_rebuild(shard),
    }
}
```

`Action` has exactly those three variants. There is no `PartialRebuild` — see §19. The worker is also the only thing that flushes pending into the main graph on a cadence; nothing rate-limits it beyond its own interval.

### 14. Decision criteria

```rust
pub fn decide_action(stats: IndexStats, t: RebuildThresholds) -> Action {
    if stats.tombstone_ratio > t.tombstone_full_rebuild {   // 0.30
        return Action::FullRebuild;
    }
    if stats.recall_estimate < t.recall_full_rebuild {      // 0.90 — unreachable
        return Action::FullRebuild;
    }
    if stats.tombstone_ratio > t.tombstone_schedule         // 0.15
        || stats.recall_estimate < t.recall_schedule {      // 0.93 — unreachable
        return Action::ScheduleRebuildSoon;
    }
    Action::None
}
```

`RebuildThresholds::default()` supplies 0.30 / 0.90 / 0.15 / 0.93. **These are compiled defaults, not config keys** — no TOML section carries them, and the config structs use `deny_unknown_fields`, so inventing one is a boot failure.

**The tombstone ratio is the only live signal.** `IndexStats.recall_estimate` is stamped `1.0` on every tick, so neither recall branch can ever be taken. They are unit-tested as pure functions and dead in a running shard.

### 15. There is no recall estimate

Nothing in the engine measures recall. The field exists on `IndexStats` and the worker fills it with `1.0` because query-sample logging is not wired: no query's results are retained, so there is nothing to re-run at a wider beam and nothing to compute an overlap against.

The consequence is worth stating plainly: **topological drift (§12.2) is unmonitored.** A graph whose quality has degraded without its tombstone ratio rising triggers no rebuild and raises no metric. The only recourse is an operator-triggered rebuild (§22).

A recall evaluation is a design goal, not shipped. It would need a retrieval-only ground-truth harness, which does not exist.

### 16. Full rebuild

Procedure:

1. **Read the live set.** Ask redb for every active memory's write-time vector. The arena has no embeddings at boot or runtime ([06_persistence.md](06_persistence.md) §2a).
2. **Build.** Allocate a new HNSW and insert each vector sequentially, with no lock held.
3. **Fold and publish, as one step.** `flush_with_rebuild` takes the pending buffer's entries, lets them shadow the redb snapshot for any id in both (the buffered vector is the later write), builds the graph from the union, then stores the new epoch and drains the folded entries under the same guard.

Step 3 is the catch-up, and it is why no WAL replay is needed between
build-start and swap: anything written while the build ran is in the pending
buffer, and the buffer is read inside the publishing call rather than before
it. The old graph is freed once the last reader holding its `Arc` drops the
reference — there is no separate cleanup step.

The rebuild is non-blocking — reads and writes continue against the old index during the build. The atomic swap is a brief moment (microseconds).

### 17. Rebuild duration

For 1M active memories:

- Build phase: ~30 seconds sequential (5 seconds is what the unused parallel insert path would give).
- Fold: proportional to the pending buffer, which is bounded by the writes taken since the last publish — typically well under a second.
- Swap: microseconds.

For larger shards (10M), build phase scales linearly. Very large rebuilds may be spread across multiple cycles to avoid using too much memory at once.

### 18. Memory pressure during rebuild

During rebuild, both the old and new HNSW are in memory: ~300 MB for 1M memories. For larger shards, rebuild memory peaks proportionally.

Nothing bounds this today: there is no memory cap on a rebuild and no phase-splitting, so a shard sized such that two copies of its graph do not fit is a shard whose rebuild cannot run. Sizing is the operator's lever — the 0.30 tombstone threshold is what decides when the second copy appears.

### 19. Partial rebuild

A partial rebuild repairs only sections of the graph that are degraded:

- Identify regions with high tombstone density.
- Re-insert the active memories in those regions.
- Don't touch the rest.

This is faster than a full rebuild but more complex. Brain doesn't currently implement partial rebuild; full rebuild is the only mechanism. Partial rebuild is an open question.

### 20. The maintenance worker schedule

The worker runs on its interval and nothing else: `[workers] hnsw_maintenance_interval_sec`, 300 in both shipped configs. **It is not event-driven.** No bulk operation — consolidation, a large FORGET run — wakes it early; those raise the tombstone ratio and the next tick observes it. An operator who does not want to wait for a tick uses the route in §22, which rebuilds directly rather than nudging the worker.

The worker's check itself is cheap (reading entry and tombstone counts); only the rebuild action is expensive.

### 21. Maintenance and snapshots

The snapshot worker writes the graph dump as part of its bundle (§5.1), so a snapshot's graph reflects the generation published when it ran.

**Nothing serialises maintenance against snapshot creation.** There is no mutual-exclusion gate, no deferral and no wait: both run as tasks on the shard's own single-threaded executor, which is what keeps them from interleaving mid-operation. A rebuild that publishes a new generation while a snapshot is being laid out leaves the snapshot describing the older one — correct, because the dump's `taken_at_lsn` is what a restore reconciles against, not the generation id.

### 22. Manual rebuild

`POST /v1/rebuild-ann?shard=N` triggers an immediate full rebuild of that shard's memory HNSW. `POST /v1/rebuild?index=<target>&shard=N` does the same for any derived index. `shard` is **required** on both — there is no all-shards form.

Use cases:

- After a known event that degraded the index (mass deletion).
- Before a benchmark, to get a fresh graph.
- To reclaim a FORGET-heavy shard's index footprint without waiting for the 0.30 ratio.
- For debugging.

The route is **synchronous**: it awaits the rebuild and answers `201` with the entry count and elapsed time, or `500` with a generic message (the detail goes to the log). There is no status to poll and no job id.

It does **not** reject a concurrent rebuild — no in-progress guard exists. Two overlapping calls on one shard are serialised by the shard's executor rather than refused.

### 23. Failure handling

A rebuild can fail due to:

- **OOM** during build. The build is aborted; the old HNSW remains active.
- **Crash during build.** Same as OOM — the old HNSW is what remains at startup.
- **A duplicate MemoryId** in the source set. `IdMap::insert` refuses it and the build fails rather than letting `hnsw_rs` overwrite a node.

A failed rebuild doesn't degrade the running state; the old index continues to serve, because the new generation is only published once the build completes.

There is no per-memory "flagged for repair" state. A memory that cannot be inserted fails the build; nothing records it for a later pass.

### 24. Monitoring

The maintenance worker exposes no metrics of its own. The three HNSW gauges on `GET /metrics` are sampled from the shard's live index, not from the worker:

- `brain_hnsw_node_count{shard}`
- `brain_hnsw_tombstone_count{shard}`
- `brain_hnsw_tombstone_ratio{shard}`

The richer families an operator would want here — search visits, recall estimate, and rebuild timing including `last_rebuild_at` and `last_rebuild_duration_ms` — are **deferred and not emitted**. What the worker leaves behind is log lines: its decision each tick, and the entry count and elapsed time of any rebuild it ran.

So "is the worker functioning" is a log question today, not a metrics question.

### 25. Maintenance and write throughput

During a rebuild, write throughput may dip slightly because:

- The build phase consumes CPU.
- The catch-up phase blocks the writer briefly (to apply pending inserts).

The dip is typically 10-20% during the build phase, recovering after. For most workloads, this is acceptable. For latency-critical workloads, schedule rebuilds during low-traffic windows.

### 26. Future: continuous incremental cleanup

A more sophisticated maintenance approach: as inserts happen, periodically clean up nearby tombstoned nodes. This avoids the "stop the world" feel of full rebuilds.

The technique is well-documented but implementation-heavy. Brain sticks with the simpler full-rebuild approach.

---

*Continue to [`04_concurrency.md`](04_concurrency.md) for concurrency.*
