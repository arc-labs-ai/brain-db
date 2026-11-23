# 18.02 Crash Recovery

How Brain recovers from crashes — the WAL-based recovery procedure.

## 1. The crash scenario

A "crash" is any abrupt termination:

- Brain process panics.
- OS kills the process (OOM killer).
- Power loss.
- Hardware reset.

In all cases, in-memory state is lost; on-disk state is what persists.

## 2. The recovery contract

After crash + restart:

- All committed data is recovered.
- No half-applied operations are visible.
- No data appears that wasn't committed.

In other words: crash recovery is "as if the crash never happened", up to and including the latest WAL-fsynced commit.

## 3. The on-disk state

What persists across crash:

```
data/<shard>/
├── arena.bin                # Slot vectors + slot metadata, mmap'd
├── shard.uuid               # 16 raw bytes, generated once on first open
├── wal/
│   ├── segment-N.bin        # WAL records, durable per write_at + fdatasync
│   └── ...
├── metadata.redb            # Authoritative state; redb transactions are durable
└── snapshots/<id:020>/      # Optional bundles: arena + metadata + WAL + manifest
```

`llm_credentials.redb` and `llm_credential_kek` sit at the **data-directory root**, not under a shard, because there is one answer per scope and every shard resolves the same one. No shard snapshot contains either; see [`06_disaster_recovery.md`](06_disaster_recovery.md) §3a.

Where the authority lies matters for every procedure below. **redb holds the authoritative state** — the memory rows, the texts, the graph, and the durable full-precision embedding in `memory_vectors`. The arena holds vectors and slot metadata, but **the live encode path never writes it**: it is populated by WAL recovery at startup and read once per restart, to rebuild the memory HNSW (`crates/brain-ops/src/apply/memory.rs:305-314`, `crates/brain-storage/src/arena/file.rs:504-515`). The one live write that does reach it is a hard FORGET, which zeroes the slot's floats so a plaintext-derived embedding is not recoverable from the file without waiting for a restart.

A snapshot bundle may or may not exist; it is an optimization, and `[workers] snapshot_interval_sec` decides whether one is taken.

## 4. The recovery procedure

```
1. Open the arena file.
2. Open the metadata store.
3. Read the latest checkpoint marker; identify durable_lsn.
4. List WAL segments; identify the start of unprocessed records.
5. Replay each WAL record:
   a. Verify CRC.
   b. Apply to metadata if not already applied (idempotent via LSN).
   c. Apply to arena if not already applied.
6. After all records replayed:
   a. The metadata is now caught up.
   b. The arena is consistent.
   c. The next_lsn is set to last_replayed_lsn + 1.
7. Build the derived indexes: the memory HNSW from its snapshot plus an
   arena tail-replay, or from the arena outright; the entity, HyPE and
   statement-question indexes from redb.
8. Start workers and request handlers.
```

Brain is now ready to serve.

## 5. The checkpoint

A checkpoint marker is in the metadata store:

```rust
struct Checkpoint {
    durable_lsn: LSN,             // Highest contiguous prefix of WAL records applied to metadata
    timestamp: SystemTime,
    arena_size_bytes: u64,
    memory_count: u64,
}
```

The checkpoint is updated periodically (every minute or every N records).

Recovery starts from `durable_lsn + 1` and skips everything at or below `durable_lsn` unconditionally. The word that carries the weight is **contiguous**. A shard's writes commit one at a time but not in LSN order — several requests are in flight at once, so a write that appended earlier may commit later. A `durable_lsn` defined as the maximum committed LSN would therefore sit above a record whose metadata transaction had not run; recovery would skip it, and an acknowledged write would vanish on restart with nothing in any log to say so.

Defined as the contiguous prefix, the skip is sound: a record at or below `durable_lsn` either committed, or mutates no metadata at all (a checkpoint or a subscribe-event record), or belongs to a failed write whose records were abandoned beneath a later real commit. See [`../08_storage/04_recovery.md`](../08_storage/04_recovery.md) §3 and [`../14_concurrency/02_writer_model.md`](../14_concurrency/02_writer_model.md) §13a.

## 6. The WAL replay

```rust
async fn replay_wal(state: &mut ShardState, from_lsn: LSN) -> Result<LSN> {
    let mut current_lsn = from_lsn;
    let segments = list_wal_segments(&state.dir)?;
    
    for segment in segments {
        if segment.last_lsn < from_lsn { continue; }
        
        let mut reader = WalReader::open(&segment.path)?;
        while let Some(record) = reader.next_record()? {
            if record.lsn < from_lsn { continue; }
            verify_crc(&record)?;
            apply_record(state, record)?;
            current_lsn = record.lsn;
        }
    }
    
    Ok(current_lsn)
}
```

Each WAL record is processed in order. Records are applied to the metadata and arena.

## 7. The CRC verification

Each WAL record carries a CRC32C over its header and payload, and decode verifies it before the record is handed to the apply path (`crates/brain-storage/src/wal/record.rs:198-206`). There is no policy switch: a mismatch is an error out of decode, not something recovery chooses to skip.

A bad CRC mid-log indicates corruption — typically hardware. Recovery stops there; getting past it means investigation, and a snapshot restore or the offline surgery of [`03_corruption_recovery.md`](03_corruption_recovery.md) §9.

A corrupt record **at the tail** is the common and benign case, and is handled as a torn write rather than as corruption (§8): it describes an operation that never acked.

## 8. The "torn write" handling

A torn write is a partially-written record (e.g., crash mid-pwrite).

The wire framing detects torn writes:

- Each record has a length prefix.
- If the actual data ends short, the record is truncated.
- Brain ignores truncated records at the tail of the WAL.

Truncated records mean the operation didn't fully commit. Their data isn't visible. Subsequent ENCODEs / etc. are correct.

## 9. The replay performance

Replay speed depends on record types. These are targets, not measured rates:

- ENCODE: arena write (~5 µs), metadata write (~10 µs). ~50 µs total.
- FORGET: tombstone update (~10 µs).
- Other: similar.

For 100K records: ~5-10 seconds. For 1M records: ~50-100 seconds.

The checkpoint cadence keeps the replay window bounded. Typical replay: 100K-1M records (1 hour's worth).

## 10. The HNSW reconstruction

Two paths:

### Path A: from snapshot + WAL diff

If a snapshot exists:

```
1. Load HNSW from snapshot file.
2. Apply WAL records since the snapshot.
3. Now caught up.
```

Fast (~10s of seconds).

### Path B: fresh from the arena

Without a usable snapshot — none exists, or its load failed on a CRC, version or shard-UUID mismatch:

```
1. Scan every occupied, non-tombstoned, non-hard-forgotten arena slot.
2. Build the HNSW from those (MemoryId, vector) pairs in one pass.
3. Publish it as a new epoch in one atomic swap.
```

Slower — an O(N log N) graph build against Path A's O(load) — but simpler, and correct on its own (`crates/brain-server/src/shard/mod.rs:4041-4096`).

**The arena is the right substrate here and only here.** At this point in startup it is the freshly-WAL-replayed image of every durable memory, so it is complete. The same scan during a *running* shard would not be: a live encode never writes the arena, so a runtime rebuild uses redb instead (§10a).

Brain prefers Path A when a snapshot loads; falls back to Path B otherwise. Either failing is **logged, not fatal** — a shard with a degraded memory HNSW still starts, and semantic recall stays degraded until the next maintenance rebuild.

### 10a. The other indexes, and every runtime rebuild

The entity, HyPE and statement-question HNSW indexes are in-RAM only and are rebuilt from the authoritative redb tables, at boot and on demand through the same implementation (`crates/brain-server/src/shard/rebuild.rs:1-21`). So is every **runtime** rebuild of the memory HNSW, whether the maintenance worker or `POST /v1/rebuild` triggers it: it joins `MEMORIES_TABLE` for membership and tombstone state with the per-memory artifact bundle for the durable vector (`crates/brain-server/src/shard/adapters.rs:179-193`). Rebuilding from the arena at runtime would silently drop every memory encoded since the last restart.

## 11. The startup time bound

Recovery startup time. **Every figure is a target, not a measured recovery:**

| Memory count | Target, with snapshot | Target, without snapshot |
|---|---|---|
| 100K | ~5 sec | ~10 sec |
| 1M | ~10-30 sec | ~1-2 min |
| 10M | ~30 sec - 2 min | ~5-15 min |

The gap between the columns is the graph build the snapshot avoids, so it is the part that scales with memory count. For a deployment that cares about startup time, taking regular snapshots is the lever.

## 12. The post-replay verification

After replay:

- The next_lsn matches the last replayed record + 1.
- The arena's expected slot count matches metadata.
- The HNSW node count matches active memory count.

Mismatches indicate corruption or a bug. Brain logs and may refuse to come up.

## 13. The "WAL gap" detection

If a record is missing (gap in LSN sequence):

```
Records ... 1000, 1001, 1003, 1004 ...
          missing 1002
```

This indicates:
- WAL retention deleted a needed record (bug).
- Disk corruption.
- Manual file manipulation.

Brain detects gaps via LSN continuity check. Refuses to come up; restoration from backup needed.

## 14. The "no committed data lost"

Assuming no corruption:

- All operations that received a success response are recovered.
- Operations that didn't get a success response may or may not be (the WAL might or might not have been fsynced, and the metadata commit might or might not have run).
- Operations that received an error are not applied.

Brain's contract: an operation that got "success" is durable. An operation that got "error" is not applied. Operations in between (no response yet) are ambiguous; the application should retry.

The success response is sent after the metadata commit, not merely after the WAL fsync, so "success" means the record is fsync'd *and* the row is committed. That is what makes the first bullet hold without qualification — and the contiguous durable watermark is what keeps it holding across a restart, since a watermark that could run ahead of an uncommitted record would let recovery skip a write that had already answered "success".

The "error" bullet is the mirror image. A write can fail after its WAL records are durable (a metadata commit failure, an index failure, a dropped future). Those records stay in the log, but the write's reserved LSN range is abandoned, so a later real commit closes the contiguous prefix across them and recovery skips them. If the failure was the last thing before the crash, recovery replays them instead and the apply re-derives the same refusal; see [`../08_storage/04_recovery.md`](../08_storage/04_recovery.md) §5a.

## 15. The retry-after-crash semantics

When a client retries an operation after Brain crashed:

- Brain is recovering or restored.
- The client's RequestId is in the idempotency table (from before crash, if applied).
- The retry hits the idempotency cache; returns the original response.

So clients don't see duplicates after recovery, as long as the WAL captured the original.

## 16. The "incomplete recovery"

If recovery encounters errors that prevent full success:

- Brain logs and refuses to come up.
- An operator decides:
  - Fix and retry.
  - Restore from backup.
  - Recover partial state (advanced; requires manual procedures).

Brain doesn't auto-degrade — it prefers fail-stop to silent partial recovery.

## 17. What recovery reports

**There is no `brain_recovery_*` metric family.** Nothing counts restarts,
times a replay, or records when the last one happened, and unlike the families
in [17.03](../17_observability/03_alerts.md) these are not declared deferred
either — a rule or dashboard written against them would simply never fire.
Recovery reports itself in two places instead.

**One log line per shard, at `info`**, emitted after `recover()` returns:

```text
WAL recovery complete
  shard_id, records_replayed, records_skipped, records_discarded,
  next_lsn, tail_segment_seq, tail_offset
```

That is the per-recovery record: `records_replayed` is what the spec above
describes, `records_discarded` is what the cut dropped, and the tail pair is
where the log resumes. Timing is the gap between this line and the shard's
spawn line, not a field.

**Two gauges on `/metrics`** describe the WAL afterwards rather than the
recovery itself: `brain_wal_size_bytes` and `brain_wal_segments`, per shard.
Bounding the replay window is what they are for — a WAL that keeps growing
across restarts is the thing an operator can act on.

One gap worth knowing: when boot takes the loss-free cut, `recover()` returns
a `hole_discard` report carrying the first discarded LSN, the bytes dropped and
the count of well-formed records found past the hole. The shard's log line does
not include those fields, so today the extent is available to a caller of the
library and not to an operator reading logs.

## 18. The "warm restart" shape

For a planned, operator-initiated restart, graceful shutdown narrows the replay window: the shard drains, checkpoints, and leaves little for the next startup to replay. Crash recovery has the full window since the last checkpoint.

A snapshot taken before a planned restart narrows it further, because it also removes the graph build (§11).

## 19. The recovery testing

In the ordinary workspace test sweep, which CI runs on every PR and every push to `main`:

- `crates/brain-storage/tests/random_kill.rs` — kills at random points, including mid-WAL-write, and checks that recovery reaches the right state.
- `crates/brain-storage/tests/bit_flip.rs` — in-place corruption of a cleanly-written segment.
- `crates/brain-storage/tests/io_fault.rs` — a metadata sink that errors mid-replay, checking the error propagates and nothing past it is half-applied.
- `crates/brain-metadata/tests/recovery_chaos.rs` and `recovery_integration.rs` — truncated and corrupted WAL, replay idempotency, and a tombstone missing its sidecar.
- Miri over `brain-storage --lib`, as its own CI job, for the unsafe slot and record byte logic.

**There is no separate crash-scenario suite at a longer cadence.** CI has one cadence; what runs per PR is what runs.

---

*Continue to [`03_corruption_recovery.md`](03_corruption_recovery.md) for corruption recovery.*
