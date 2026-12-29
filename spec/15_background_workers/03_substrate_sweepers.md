# 15.03 Substrate Sweepers

The three substrate cleanup workers: the idempotency table sweeper, the slot reclamation worker (arena GC), and the WAL retention worker.

## Idempotency Cleanup Worker

The idempotency sweep worker prunes expired entries from the idempotency table. Without it, the table would grow indefinitely.

### 1. The lifetime of an idempotency entry

From [10. Metadata + Graph Store — substrate tables](../10_metadata/03_substrate_tables.md):

- Created at: when a state-mutating request is processed.
- TTL: 24 hours (`DEFAULT_IDEMPOTENCY_TTL`, a code constant).
- Deleted: by this worker, after the TTL expires.

### 2. The cycle

Every hour (configurable), the worker:

1. Determines the cutoff time (now - TTL).
2. Scans the idempotency table for entries older than the cutoff.
3. Deletes them in batches.

### 3. Implementation

```rust
async fn cleanup_cycle(state: &ShardState) -> Result<usize> {
    let cutoff = Timestamp::now() - state.config.idempotency_ttl;
    let mut total_deleted = 0;

    loop {
        let mut deleted_in_batch = 0;
        let mut wtxn = state.metadata.begin_write()?;
        let mut idem = wtxn.open_table(IDEMPOTENCY)?;
        
        // Collect candidates first (can't delete while iterating)
        let to_delete: Vec<RequestId> = idem.iter()?
            .take_while(|(_, e)| deleted_in_batch < 1000)
            .filter(|(_, e)| e.created_at < cutoff)
            .map(|(k, _)| k.to_owned())
            .collect();
        
        for key in &to_delete {
            idem.remove(key)?;
            deleted_in_batch += 1;
        }
        
        wtxn.commit()?;
        total_deleted += deleted_in_batch;

        if deleted_in_batch < 1000 {
            break;    // No more to delete
        }
        
        glommio::yield_now().await;
    }

    Ok(total_deleted)
}
```

The cleanup is incremental — at most 1000 deletes per transaction. Multiple iterations cover all expired entries.

### 4. The size implications

The table's steady-state size is the mutation rate times the TTL. For a shard sustaining 1 000 mutations per second against the 24-hour TTL that is on the order of 86 million entries. The cleanup keeps it from growing past that; it scales linearly with the rate.

The figures here are arithmetic, not measurements — no steady-state table size has been measured.

### 5. The TTL choice

24 hours is the default. The trade-off:

- Shorter TTL: smaller table, less memory/disk usage.
  - Risk: a slow client retry might miss the idempotency window and produce a duplicate.
- Longer TTL: larger table, more storage.
  - Benefit: more retry tolerance.

For typical clients (which retry within seconds to minutes), 24 hours is more than enough. For unusual cases (clients that crash and restart hours later), 24 hours covers most.

### 6. The configuration

One key, and it sets the cadence only:

```toml
[workers]
idempotency_cleanup_interval_sec = 3600
```

There is no `[idempotency]` section and no `[workers.idempotency_cleanup]` section. The config uses `deny_unknown_fields`, so writing either **fails boot**.

The TTL (24 h) and the per-cycle bounds (`batch_size` 10 000, `max_runtime` 5 s) are code defaults. The worker exposes a `with_ttl` builder that the shard does not call, so 24 hours is the only TTL a deployment can have.

With the hourly cadence against the 24-hour TTL, the table holds at most an hour's worth of already-expired entries — the lag is bounded by the cadence, not by the TTL.

### 7. The "lazy deletion" alternative

Instead of a worker, expired entries could be deleted lazily — when a duplicate request hits an expired entry, treat it as a miss and proceed.

Proactive deletion via the worker is used because:
- Lazy deletion doesn't bound table size.
- The cost of regular cleanup is small.

### 8. The cycle's cost

A cycle calls `prune_expired_bounded` in a loop bounded by `batch_size` and `max_runtime`, so its cost is capped at 5 s of wall-clock in the worker lane however large the expired set is. A backlog larger than one cycle clears over several.

No figure has been measured; `max_runtime` is the only bound that is enforced.

### 9. The "no work" path

If no entries are expired:

```
1. Open transaction.
2. Scan: find no expired entries.
3. Close transaction.
4. Sleep until next cycle.
```

An empty cycle is one bounded scan that finds nothing and returns.

### 10. Concurrency with mutations

While the cleanup is running, new mutations are happening. Their idempotency entries are inserted (creating new "young" entries). The cleanup only deletes "old" entries.

The single-writer-per-shard discipline serializes the cleanup's writes with mutation writes. They don't conflict; redb's serialization is sufficient.

### 11. The order of deletion

The cleanup deletes in batch order — typically the order entries were inserted (because the table is sorted by RequestId, which is roughly time-ordered via UUIDv7).

The order doesn't matter for correctness. It does mean the oldest entries are deleted first — natural FIFO.

### 12. Monitoring

Per-cycle metrics:

- `idem_cleanup_entries_deleted` — counter.
- `idem_cleanup_table_size` — current size.
- `idem_cleanup_oldest_age` — age of the oldest entry.

If `oldest_age` grows beyond the TTL, the cleanup is failing or behind.

### 13. The "cleanup paused" risk

If the cleanup worker is paused (e.g., during heavy load), the table grows. Operators should watch the table size metric.

When the cleanup resumes, it catches up over a few cycles.

### 14. The "manual cleanup" override

An immediate full cleanup that bypasses the timer was specified as `ADMIN_IDEMPOTENCY_PRUNE` and **not built**. The nearest live equivalent is `POST /v1/workers/idempotency_cleanup/run-now`, which runs one ordinary cycle — bounded by `batch_size`, so a table that has grown unexpectedly clears over several.

### 15. The TTL change scenario

If an operator changes the TTL (e.g., from 24h to 1h):

- New entries are created normally.
- The cleanup worker uses the new TTL on its next cycle.
- The next cleanup cycle deletes everything older than 1h ago — potentially a large batch.

The worker handles this by spreading the large batch across multiple cycles. Eventually, the table converges to 1h-of-data steady state.

### 16. The deletion vs replay race

When a client retries a request just as the cleanup is deleting the entry:

- If the cleanup's transaction commits first: the lookup misses; the request is processed as new. May produce a duplicate.
- If the replay's lookup happens first: the cleanup's transaction is delayed; the lookup finds the entry; replay returns the cached response.

The race window is small (microseconds). For workloads where it matters, increase the TTL.

### 17. The "long-tail retry" caveat

A pathological client could retry days after the original request. By the time it retries, the idempotency entry is gone. The retry is processed as a new request, possibly producing a duplicate.

For typical clients, this isn't a concern. The contract is "idempotency within the TTL window".

## Slot Reclamation Worker

The arena GC worker reclaims arena slots from memories that have been forgotten beyond the grace period.

### 18. The lifecycle (recap)

From [02. Data Model — Memory lifecycle](../02_data_model/02_memory.md):

1. Memory is encoded → a slot index is handed out from a durably reserved run in the shard-wide cursor.
2. Memory is forgotten (FORGET) → tombstoned. The slot stays allocated. A **hard** forget additionally purges sealed payloads and marks matching arena metadata; the arena contains no vector.
3. The configured grace window elapses (7 days by default, see §31).
4. The slot is **retired**: the metadata row, the text, the adjacent edges and the write-artifact bundle are deleted, and `SLOT_VERSIONS` records the slot's next version.

Step 4 is this worker's job.

**Slot indexes are retired, not recycled.** Nothing reuses a reclaimed index while the process is up — the encode path uses the persisted reservation cursor and never pops a free list — and the `SLOT_VERSIONS` row exists so that if the index were ever minted again after a restart it would carry a version above the one just reclaimed. See §21.

### 19. The cycle

Every 10 minutes (configurable):

1. Fix one decision instant for the cycle; a tombstone is due once the instant reaches its restore deadline (tombstone instant + grace).
2. Sweep each namespace store: find due tombstoned memories and reclaim each one (§20).
3. Sweep the created spaces: visit each active space placement and ask the space's owner to reclaim its due memories (§20, "Created spaces"), with the time left of the cycle's runtime cap.

### 20. Reclamation procedure

The worker scans namespace-local tombstones past grace, then asks the shard
writer to reclaim each ID. The writer reserves that memory's lifecycle so
Restore and Forget cannot interleave while the WAL append awaits durability.
It rechecks eligibility and version exhaustion before logging. Contending
reclaims skip; contending Restore/Forget writes return Conflict before WAL.

A 32-byte `ReclaimPayload` names the full MemoryId, slot, old version and
monotonic new retirement version. Its framed WAL record is 72 bytes. Only
after WAL durability does the shared live/replay apply open one redb
transaction and remove the memory, scope membership, text, sealed artifact
and vector, adjacent edges, evidence reverse-index rows and forget undo
rows; it records the retirement in the same transaction. Repeating the
record uses `max(stored, new_version)` rather than incrementing again.

HyPE aids are deleted in their separate derived-cache transaction after the
row commit, on both live apply and replay. The record's committed watermark
advances after both succeed. A failed apply leaves the WAL reservation
outstanding; cancellation after append also keeps it outstanding, and the
memory's lifecycle stays blocked until restart/recovery completes teardown.
No transaction or mutex guard is held across a WAL await.

Nothing is pushed to an arena free list. Recovery applies the recorded arena
retirement unless a newer slot version already exists.

#### Created spaces

A memory of a created space lives in that space's generation records, not in
the namespace store, so the namespace sweep never sees it. After the namespace
sweep, each cycle walks the active space placements and calls the space's
owner (a required `SpaceReclaimOwner`) with the cycle's decision instant and
the remaining row budget. The owner runs a background job on the space's
write lane:

1. It reads up to the budget (at most 1 000) due tombstones from the space's
   `reclaim_due` index, in ascending tombstone order. A closed generation whose
   summary holds nothing reclaimable is not opened.
2. It stages them as **one logged space transaction**, one `Reclaim` member per
   memory, and appends it to the WAL before anything is removed.
3. Once the record is durable, the shared live/replay apply removes each
   memory exactly as the namespace path does and records its slot retirement.

A space `Reclaim` member (space-transaction operation tag 11) carries the space
id, the full memory id, the tombstone instant the decision saw and the slot's
next version; the decision instant is the transaction's own timestamp, and a
tombstone newer than the decision is refused when the member is built. The
apply removes the row **only** when it belongs to the transaction's namespace
and space and its tombstone instant still equals the recorded one; a row that
was restored, re-forgotten or belongs to another space is left as it is. So a
replay applies the same decision and nothing else.

A space that is busy, overloaded or still closing is deferred to the next
cycle (the same rule as backfill, [`06_typed_graph_workers.md`](06_typed_graph_workers.md)
§"Maintenance deferral"). A space that is gone, retiring or failed its repair
check reclaims nothing. Any other failure ends the cycle with that error, and
the next cycle resumes at the following placement.

### 21. The slot_version increment

Slot allocation uses a persisted shard-wide high-water cursor and witness,
reserving runs before use. Deleting the highest memory does not lower that
cursor. The namespace-local version retirement remains atomic with deletion
and preserves stale-reference safety if reuse is ever introduced.

```
Before: slot 1234 at version 5; MemoryId M = (slot=1234, version=5).
After reclaim: SLOT_VERSIONS[1234] = 6; M still names version 5.
```

Deleting a memory MUST NOT lower or reset the shard cursor or its witness.
The retirement row separately preserves a version above the departed occupant
if reuse is ever introduced. A stale full MemoryId no longer resolves because
its primary row is absent.

Lookups use the full MemoryId primary key; no arena vector or separate arena version lookup participates.

### 22. The hard-forget special case

A hard forget removes sealed payloads at FORGET time and stamps a matching occupied arena slot. The arena has no vector region.

Reclamation then runs the normal procedure of §20 and records the slot's next version. The data is already gone; reclamation retires the slot's identity.

### 23. Edge cleanup

When a memory is reclaimed, its edges are deleted. This means edges that pointed to the reclaimed memory are dangling.

Edges are bidirectional in the metadata (see [10. Metadata + Graph Store — substrate tables](../10_metadata/03_substrate_tables.md)). For each `(source, kind, target)` edge:
- It exists in `edges[source, kind, target]`.
- It exists in `edges_reverse[target, kind, source]`.

Reclamation of memory M removes:
- All entries in `edges` where source=M.
- All entries in `edges_reverse` where target=M.

It does NOT remove:
- Entries in `edges` where target=M (the source's outgoing edges to M).
- Entries in `edges_reverse` where source=M (the target's incoming edges from M).

These dangling references are cleaned up by the edge scrub worker (see [`04_misc_workers.md`](04_misc_workers.md)).

### 24. The vector index reference

**Reclamation does not touch any vector index.** The memory left every vector path when the FORGET committed:

- every candidate of every path is re-read from the query's records snapshot, which refuses a forgotten row;
- an exact space's RAM ANN tombstoned the memory's node, and its disk IVF raised the list's dead count ([09.06 §5](../09_indexing/06_persistence.md));
- the shard-level HNSW over the namespace store tombstoned the node through the writer's `Tombstone(Memory)` side effect.

Nothing a search returns depends on reclamation having run. Bytes come back later and elsewhere: a RAM ANN drops its tombstoned nodes when it is dropped and rebuilt, a disk IVF list is rewritten by compaction once its dead bytes reach its live bytes, and the shard-level HNSW omits tombstoned memories at its next maintenance rebuild ([`02_memory_maintenance.md`](02_memory_maintenance.md) §39).

### 25. Batch reclamation

Per cycle the worker reclaims up to `batch_size` (1 000) memories from each namespace store and up to `batch_size` across the created spaces, bounded also by `max_runtime` (5 s), which the space sweep shares with the namespace sweep. Both are code defaults; the only operator knob is `[workers] slot_reclamation_interval_sec`. Multiple cycles cover a larger eligible set.

Each accepted namespace reclaim appends one WAL record and awaits durability, then
commits one primary redb transaction and, when a cache is attached, one aid
cache transaction. The runtime cap is checked between candidates; it does
not cancel an accepted reclaim midway through its durability wait. A space
logs one transaction per space visit, holding every memory it reclaims.

### 26. The cost

Each accepted memory adds a 32-byte payload and 40 bytes of framing to the
WAL, plus the WAL durability wait, primary teardown transaction and optional
separate aid-cache transaction. At the default 1000-candidate cap, record
bytes total at most 72,000 per fully reclaimed batch before I/O amplification.
Serial per-row waits are not guaranteed to share a group commit. Neither
latency nor backlog-clearing throughput has been measured.

### 27. The "active" check

Before reclaiming, the worker re-checks that the memory is still tombstoned. A race could happen:

- Memory is tombstoned at time T.
- Just before T+7d, a caller sends RESTORE (or `POST /v1/memories/{id}/restore`) to undo the FORGET.
- Grace period elapses at time T+7d and the worker schedules reclamation from a scan that still saw the tombstone.

A RESTORE that arrives at or after T+7d never enters this race: it is refused with `restore_window_closed` (`past_grace` on the admin route) before any write (`crates/brain-server/src/shard/space_operations/admin.rs:574-588`).

The writer reserves the memory lifecycle and rechecks its row before append.
If Restore completed first, the memory is no longer tombstoned and reclaim
skips it. If reclamation was admitted first, a new Restore/Forget submission
returns Conflict before WAL append until reclamation completes. Cached
successful retries can still return their earlier acknowledgement. The
reservation is a logical entry, not a mutex guard held across an await.


### 28. The free list

The free list (in the arena layer, see [08. Storage — Arena](../08_storage/01_arena.md) §10) is a per-shard `Vec` of slot indexes owned outright by the slot allocator. Both `alloc` and `free` take the allocator by exclusive reference, so there is no concurrent structure, no shared version for a reader to be holding, and nothing for a reclamation protocol to protect.

**This worker does not push to it.** Reclamation retires a slot rather than freeing it; there is no free-list push in the reclaim path at all. The list is rebuilt by scanning the arena's slot flags at startup for bookkeeping after replay (see [08. Storage — Write path](../08_storage/03_write_path.md) §2); the live encode path never pops from it either, using the persisted shard-wide cursor instead.

So a reclaimed index is not reissued — not because the free list is managed carefully, but because nothing adds to it and nothing reads from it on the write path.

Returning reclaimed indexes to the allocator is a design goal, not shipped; §21's `SLOT_VERSIONS` row is what makes it safe to add later.

### 29. The free list overflow

The list is bounded by the number of slots, which is bounded by the arena size. Each entry is a few bytes, so even a list covering every slot is a few megabytes.

Since reclamation adds nothing to it (§28), its size is set entirely by what the startup scan finds.

### 30. The "no eligible work" path

If no slots are eligible for reclamation:

- The worker scans, finds none.
- Cycles end quickly.
- Sleep until next cycle.

For shards with little churn, this is the common case. The worker is mostly idle.

### 31. The grace period configuration

Set `forget_grace` in the `[memory]` section to configure the grace window in nonnegative whole seconds. When omitted, the grace defaults to 604800 seconds (7 days). Startup rejects a value whose duration in nanoseconds exceeds the unsigned 64-bit Unix timestamp range.

Shorter grace allows earlier reclamation and gives callers less time to restore a soft-forgotten memory. Longer grace extends the restore window and delays reclamation.

What an operator can do is pause the worker (`POST /v1/workers/slot_reclamation/stop`), which holds every tombstoned memory's rows indefinitely. Pausing does not extend the restore window: RESTORE and `POST /v1/memories/{id}/restore` refuse once a memory's `restore_until` deadline passes (`restore_window_closed`, `past_grace`), whether or not reclamation has run (`crates/brain-server/src/shard/space_operations/admin.rs:574-588`).

### 32. There is no "bypass grace" flag

The worker applies the configured grace window to every eligible slot. `force_reclaim_now` does not exist on any surface.

A hard FORGET gets its immediacy a different way: it deletes sealed vector/text payloads and marks matching arena metadata at FORGET time (§22), and the text indexer commits and force-merges any segment carrying the delete so the stored text is physically gone from the on-disk segments. The row and the slot identity still wait out the grace window — but what a bypass would have been *for* has already happened.

`POST /v1/workers/slot_reclamation/run-now` runs one ordinary cycle, which respects the cutoff like any other.

### 33. The cycle interactions

The reclaim worker and the edge scrub worker may operate on the same memory:

- Reclaim deletes the memory's outgoing edges.
- Edge scrub finds dangling edges that point to it (from other memories) and deletes them.

These are independent operations; each transaction is atomic. They don't conflict beyond redb's normal serialization.

### 34. Audit logging

**The reclaim worker writes no audit row.** There is no `slot_reclaimed` audit record on any plane, and no structured log event carrying the memory id, the slot id and the two timestamps. What exists is the worker's trace output and `brain_worker_processed_total{worker="slot_reclamation"}`, which counts memories reclaimed without naming them.

The WAL records the reclamation decision (a `Reclaim` record, or a space transaction's `Reclaim` members), which is what replay applies; no audit table records it. A per-reclamation audit row is a design goal, not shipped — and a deployment with an audit obligation over deletions cannot meet it from Brain's own records today.

## WAL Retention Worker

The WAL retention worker deletes old WAL segments after a checkpoint has covered them.

### 35. The WAL segment lifecycle

From [08. Storage — WAL](../08_storage/02_wal.md):

- WAL is split into segments (256 MiB each by default).
- New writes append to the current segment.
- When a segment fills, it's closed; a new segment is started.
- Closed segments are kept until they're "covered" by a checkpoint.

A segment is **covered** when:
- Its highest LSN is less than the latest checkpoint's `durable_lsn`.
- Equivalently: the metadata reflects all changes from this segment.

A covered segment is no longer needed for recovery.

### 36. The cycle

Every 1 minute (`[workers] wal_retention_interval_sec`):

1. Read the checkpoint's `durable_lsn` — a single cached `u64` read from the metadata store, not a disk scan.
2. List the shard's segments, each with its true `first_lsn` / `last_lsn`.
3. Run `decide_deletions` and unlink the segments it returns.

### 37. Implementation

The decision is a pure function, unit-testable without a runtime:

```rust
pub fn decide_deletions(
    segments: &[SegmentDesc],
    checkpoint: CheckpointDesc,
    retention_extra_lsns: u64,
) -> Vec<u64> {
    let safe_cutoff = checkpoint.durable_lsn.saturating_sub(retention_extra_lsns);
    let active_segment_id = segments.iter().map(|s| s.segment_id).max();
    segments
        .iter()
        .filter(|s| Some(s.segment_id) != active_segment_id)
        .filter(|s| s.last_lsn < safe_cutoff)
        .map(|s| s.segment_id)
        .collect()
}
```

Two rails, and both are about not losing data silently:

- **Straddlers stay.** The comparison uses the segment's *true* `last_lsn`. A segment straddling the cutoff (`first_lsn < cutoff <= last_lsn`) still holds records past the checkpoint that live only in the WAL, so it is kept. This is why a completed segment's `last_lsn` must never be under-reported: the source derives it as the next segment's `starting_lsn - 1`, which the reader guarantees is gap-free.
- **The active segment stays**, unconditionally, whatever its reported `last_lsn`. It is the live append target, and records appended since the last checkpoint live only there. The source cannot know the active segment's true highest LSN — it has no live WAL state — so it reports `durable_lsn` as a floor; under-reporting is harmless precisely because the segment is never eligible.

`retention_extra_lsns` **defaults to `0`**. The worker exposes `with_retention_extra_lsns`, which the shard does not call, so the cutoff is the checkpoint's `durable_lsn` itself and the two rails above are the whole of the safety. The cutoff saturates at 0 early in a shard's life, so nothing is deleted.

### 38. Why retain a buffer

The buffer exists as a parameter and is **not used**: it is zero in every deployment (§37).

It is unnecessary because the checkpoint's `durable_lsn` is already a *contiguous committed prefix*, not a maximum. A write that is WAL-durable but whose redb commit has not run sits strictly above the frontier, so the checkpoint never claims it and deleting below the frontier cannot delete a record the metadata has not absorbed. See [14.02 Writer Model](../14_concurrency/02_writer_model.md) §13a — the watermark is what makes the buffer redundant, and it is why snapshots do not pause writes either.

The parameter stays because it costs nothing and gives an operator a lever if a future checkpoint path is ever less conservative.

### 39. The recovery dependency

WAL retention is critical for recovery: if a needed segment is deleted, recovery fails.

The worker is conservative about deletion:
- Only delete a segment whose true `last_lsn` is strictly below the checkpoint's `durable_lsn`.
- Never delete the active segment.
- Never delete on an under-reported `last_lsn`: a completed segment's bound is derived from the next segment's `starting_lsn`, over a range the reader has already proved gap-free.

### 40. The disk usage tradeoff

WAL disk usage depends on checkpoint progress and the retention sweep, not on a retention period. The snapshot worker checkpoints hourly by default; WAL rollover also forces a checkpoint when retained bytes exceed the compiled 1 GiB per-shard threshold (§41).

With `[shard] wal_segment_size_bytes` at 256 MiB, steady state is on the order of the active segment plus whatever has accumulated since the last checkpoint. The figures are arithmetic from the segment size and cadence; no steady-state WAL footprint has been measured.

### 41. The configuration

Two real keys touch WAL retention, and neither is in a `[wal]` or `[workers.wal_retention]` section — those do not exist and **fail boot**:

```toml
[shard]
wal_segment_size_bytes = "256MiB"   # how big a segment gets before it is closed

[workers]
wal_retention_interval_sec = 60     # how often the worker looks
```

The total-bytes checkpoint threshold is **1 GiB per shard**: `WAL_MAX_TOTAL_BYTES = 4 * WAL_SEGMENT_SIZE_BYTES`, with `WAL_SEGMENT_SIZE_BYTES = 256 MiB`. Both factors are compiled in, and the threshold is not configurable today; the configured segment rollover size does not change it. Rollover above the threshold forces a checkpoint, rather than enforcing a strict disk ceiling. A failed checkpoint leaves the WAL over the threshold and the next rollover retries it. Retention deletes only non-active segments whose last LSN is below `durable_lsn`, since `retention_extra_lsns` is 0 in every deployment. The highest-sequence active segment is never deleted and remains indefinitely without a rollover.

Per-segment cleanup happens within the next cycle after a checkpoint covers it.

### 42. The "audit"

Deletions appear in the worker's trace output and in `brain_worker_processed_total{worker="wal_retention"}`, which counts segments removed per cycle.

There is **no structured audit event** carrying the segment id and its LSN range, on any plane. A per-deletion audit record is a design goal, not shipped. The delete itself is idempotent: a `NotFound` on unlink is treated as success, so a retry or a concurrent removal is harmless.

### 43. The safety check

The two rails of §37 are the check, and they are applied before any unlink: the segment is not the active one, and its true `last_lsn` is strictly below the checkpoint frontier.

The source may additionally deny a single delete, in which case that segment is skipped and retried next cycle rather than failing the pass. There is no separate "is the shard recovering" test and no checkpoint-staleness test: recovery completes before the shard's receive loop starts, so the worker cannot run during it, and a stale checkpoint makes the worker delete *less*, never more.

### 44. The "rare failure" case

If a segment is somehow deleted prematurely (a bug), recovery fails:

- Recovery sees a gap in the WAL (LSN X exists in metadata but the WAL for LSN X-1 is missing).
- The system refuses to start.
- An operator must restore from backup.

Such failures are bugs and should be caught in testing. The retention buffer provides defense-in-depth.

### 45. The interaction with snapshots

When a snapshot is taken (`POST /v1/snapshots`):

- The snapshot includes the current state up to a known LSN.
- The snapshot is not a substitute for the WAL.

WAL retention is independent of snapshots. A snapshot may exist that includes the deleted WAL data, but recovery uses snapshots only through an explicit `POST /v1/snapshots/{id}/restore`.

### 46. The cleanup cost

Per segment the work is one `unlink`. A cycle also opens the WAL reader to list segments and reads one cached `u64` for the frontier.

No figure has been measured; `max_runtime` (2 s) bounds the cycle.

### 47. The "no deletions" path

If no segments are eligible for deletion:

- The worker checks, finds none.
- Sleep until next cycle.

For low-write shards, most cycles have nothing to delete.

### 48. The disk full prevention

If the disk is filling, nothing here deletes more aggressively — that would risk recoverability. The worker's rails do not relax under pressure, because nothing measures the pressure.

Nor does Brain shed write load to protect disk space: when a shard saturates it parks its receive and requests queue in arrival order ([14.02 Writer Model](../14_concurrency/02_writer_model.md) §4). A full disk surfaces as a WAL flush failure, which latches the WAL broken for the life of the committer. Addressing disk space is the operator's job, and there is no automatic response to lean on.

### 49. The audit log itself

The deletion logs are in the structured log stream. They can be exported or stored separately for compliance.

For high-compliance deployments, the logs may include cryptographic hashes of segments before deletion (so an auditor can verify what was deleted).

For now, simple structured logs are enough. Cryptographic logging is a future enhancement.

### 50. The "manual delete" override

An immediate retention pass with an operator-supplied LSN cutoff was specified as `ADMIN_WAL_PRUNE` and **not built**; `POST /v1/workers/wal_retention/run-now` runs one ordinary pass, which computes its own cutoff. It would be useful for:

- Reclaiming space after operator confirmation.
- Cleaning up after a known recovery completion.

The operation respects the safety checks; if the cutoff is unsafe (would delete uncheckpointed data), it's rejected.

---

*Continue to [`04_misc_workers.md`](04_misc_workers.md) for the remaining workers.*
