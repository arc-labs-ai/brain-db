# 08.05 Replay Checkpoints and WAL Retention

A **replay checkpoint** makes every store the shard writes durable through an LSN and records that LSN in the
shard's metadata store. Recovery replays only the WAL above it, and WAL segments wholly below it may be retired.

A replay checkpoint copies nothing. It is not a backup: a restorable copy of the shard is a **backup bundle**
([`06_snapshots.md`](06_snapshots.md)), taken on its own cadence. The two share the checkpoint procedure (a bundle
opens with one) and nothing else; replay checkpoints never consume a bundle's retention slot and a bundle never gates
replay.

This file specifies:

- What a replay checkpoint records and why recovery may trust it.
- The procedure.
- When one is taken.
- How WAL retention follows it.
- The checkpoints table and its bound.

## 1. Why checkpoint

Without checkpoints recovery replays the whole WAL, and boot time grows with the log. A checkpoint bounds the replay
a restart performs to the log written since the last one, and lets the WAL shrink.

## 2. The checkpoint record

```rust
pub struct CheckpointMeta {
    pub checkpoint_id: u64,                   // unique per shard, across restarts
    pub durable_lsn: u64,                     // contiguous prefix every store holds durably
    pub arena_capacity_at_checkpoint: u64,
    pub started_at_unix_nanos: u64,
    pub completed_at_unix_nanos: u64,
}
```

`durable_lsn` is the shard's applied watermark sampled after the arena flush, clamped to the WAL tail sampled at
`CHECKPOINT_BEGIN`. The watermark advances past a record only once that record's store transaction has committed, and
the checkpoint then makes every such commit durable (§3 step 3), so everything at or below `durable_lsn` is in the
stores on disk and recovery may skip it. A record that is WAL-durable but not yet applied sits strictly above it and is
replayed ([`04_recovery.md`](04_recovery.md) §3).

### 2.1 The checkpoints table

```
table: checkpoints
key:   checkpoint_id (u64)
value: CheckpointMeta
```

Two things read it:

- **Recovery's resume point** is the highest `durable_lsn` over the rows.
- **Checkpoint id allocation** seeds the next id from the highest key, together with the bundle ids and the bundle-id
  high-water file, so an id is never reused across restarts.

Checkpoint ids and durable points are not ordered together: a checkpoint that began later may complete first. So each
completed checkpoint, in the same transaction that records it, deletes every row except the one with the highest key
and the one with the highest `durable_lsn`. The table holds at most two rows whatever the checkpoint rate, and both
readers return what they would return with every row kept.

## 3. The procedure

1. **Begin.** Append `CHECKPOINT_BEGIN`. Sample the WAL tail as `target_lsn_hint`.
2. **Flush the arena.** Sample the applied watermark, then `msync` the arena on the blocking pool. The arena is a
   derived image: nothing recovery needs lives only there.
3. **Persist the stores.** Generation records stores commit with deferred durability while the shard runs. The
   checkpoint issues one durable commit per generation store with deferred commits outstanding
   (`CheckpointDurability::persist`). A store that closed since the last checkpoint persisted its commits as it closed;
   a close that failed refuses every later checkpoint until the shard has replayed.
4. **Read the durable point.** `durable_lsn = min(watermark sampled at step 2, target_lsn_hint)`.
5. **End.** Append `CHECKPOINT_END` carrying `durable_lsn` and the arena capacity.
6. **Record.** Commit the checkpoint row (§2.1), then advance the in-memory durable point WAL retention reads. The row
   is durable before the point moves, so retention retires a segment only once recovery would resume above it.

Recovery applies `CHECKPOINT_END` through the same recording step, so a checkpoint taken live and one met during
replay establish the same recovery target.

A failure at any step leaves no `CHECKPOINT_END`, or no row; the previous checkpoint stays the recovery target and the
next trigger retries.

### 3.1 No write stall

Writes are neither drained nor paused. A write whose WAL record is appended but whose store commit has not run sits
above the watermark, so the checkpoint does not claim it and recovery replays it. The store commits at step 3 take
each generation's write slot briefly, as any writer does.

## 4. When a replay checkpoint is taken

The `CheckpointWorker` (`WorkerKind::Checkpoint`) drives replay checkpoints from WAL growth, against the boot replay
budget `[server] boot_replay_budget_ms` (default 5 s):

- It polls every half budget.
- The replay throughput it assumes is the larger of the rate earlier boots measured and the fastest live append rate
  this process observed; a shard cannot append faster than it replays.
- The threshold is the bytes that replay within the other half budget, less the appends expected while a checkpoint
  runs (the longest measured checkpoint duration times the peak append rate), so
  `threshold / rate + (poll + duration) × append_rate / rate ≤ budget`. When the checkpoint's own overrun exceeds the
  share, the threshold is zero and every poll with replay work checkpoints.
- A shard with no measured rate checkpoints whenever its log has grown.

The worker holds only a `CheckpointSource`, so it cannot produce a bundle.

Three other paths run the same procedure:

- **The WAL's forced checkpoint**, when retained segments outgrow the log's total-bytes bound.
- **Graceful shutdown**, once, after the worker scheduler drains.
- **A backup bundle**, which opens with one ([`06_snapshots.md`](06_snapshots.md) §2).

While a bundle is being captured, replay checkpoints wait for it (§5).

## 5. Concurrency

- Replay checkpoints on one shard run one at a time with respect to bundle capture: a bundle holds the shard's bundle
  exclusion from just after its own checkpoint until it is published or failed, and every replay checkpoint takes it.
  So the durable point a bundle captured, and the WAL segments retention may retire, cannot move under the capture.
- The checkpoint's own two WAL records are appended directly and never reserved against the watermark: they mutate no
  store, so a reservation nothing resolves would hold the frontier down.

## 6. WAL retention

`WalRetentionWorker` deletes a segment when it is not the highest-sequence segment and its true last LSN (the next
segment's `starting_lsn - 1`) is strictly below the durable point. A segment straddling the durable point holds records
that live only in the WAL and is kept; the active segment is never deleted.

Retention takes no input from subscribers: a segment covered by the durable point is deleted whether or not a
subscriber is reading it ([`02_wal.md`](02_wal.md)). A subscription asking for history below the oldest retained
segment is refused with `SubscriptionLsnTooOld`.

## 7. A missing or corrupt checkpoint

With no checkpoint row, recovery replays from the oldest segment. A table row that fails to decode refuses the boot
naming the row; an operator restores a backup bundle.

## 8. Observability

No series counts or times checkpoints. `GET /metrics` exposes `brain_wal_size_bytes`, `brain_wal_segments` and
`brain_metadata_size_bytes` per shard; a checkpoint is visible as the WAL shrinking after the retention sweep that
follows it.

---

*Continue to [`06_snapshots.md`](06_snapshots.md) for backup bundles.*
