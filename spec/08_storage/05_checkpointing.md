# 08.05 Checkpointing and WAL Retention

A **checkpoint** is a marker indicating that all WAL records up to a specific LSN are reflected in the arena and metadata store. After a checkpoint, the WAL records before the checkpoint LSN are eligible for deletion (subject to SUBSCRIBE retention).

This file specifies:

- What a checkpoint is and why Brain requires it.
- How checkpoints are created.
- How WAL retention works.
- How recovery uses checkpoints.

## 1. Why checkpoint

Without checkpointing, recovery would always replay the entire WAL from the very first record. As the WAL grows, recovery time grows with it, eventually becoming prohibitive.

Checkpointing bounds recovery time. After a checkpoint, recovery can skip everything before the checkpoint's LSN and start from there.

## 2. The checkpoint marker

A checkpoint is a record in the metadata store:

```rust
pub struct CheckpointMeta {
    pub checkpoint_id: u64,                   // monotonic counter
    pub durable_lsn: u64,                     // highest contiguous prefix accounted for in metadata
    pub arena_capacity_at_checkpoint: u64,
    pub started_at_unix_nanos: u64,
    pub completed_at_unix_nanos: u64,
}
```

`durable_lsn` is the shard's published durable watermark, clamped to the WAL tail sampled at `CHECKPOINT_BEGIN`. It is *not* the WAL-appended tail. The watermark only advances past a record once that record's redb transaction has committed, so everything at or below `durable_lsn` is genuinely reflected in metadata and recovery may skip it; a record that is WAL-durable but not yet committed sits strictly above and is replayed.

The clamp is there because the watermark is read after `CHECKPOINT_BEGIN`: the watermark is always ≤ the true WAL tail, but a commit concurrent with the checkpoint could push it past the tail that was sampled, and `min` keeps the checkpoint consistent with the WAL bundled alongside it.

The metadata store has a singleton table holding the most recent checkpoint:

```
table: checkpoints
key: checkpoint_id (u64)
value: Checkpoint struct
```

Multiple checkpoints can exist; Brain keeps the most recent one as the recovery target.

## 3. The checkpoint procedure

A checkpoint is initiated by the snapshot worker, as the opening of a snapshot
(`crates/brain-server/src/shard/adapters.rs:549`). §4 says why there is no
separate checkpoint worker to initiate one.

1. **Begin.** Write a `CHECKPOINT_BEGIN` WAL record. Sample the WAL tail (`next_lsn - 1`) as `target_lsn_hint`.
2. **Sync arena.** Issue `msync(MS_SYNC)` on the arena. This ensures all dirty pages are written back. The arena borrow is held only across this synchronous call, never across an await.
3. **Read the watermark.** `durable_lsn = min(published_watermark, target_lsn_hint)`.
4. **End.** Write a `CHECKPOINT_END` WAL record carrying `durable_lsn` and the arena capacity observed at step 2. Recovery picks the new checkpoint up via `apply(CheckpointEnd)` rather than having it pushed at runtime, which avoids a window in which the sink and the WAL disagree.

A Reclaim LSN remains outstanding until the shared primary teardown and the
separate aid-cache cleanup both succeed. A cancelled submit or failed apply
MUST NOT abandon a durable Reclaim reservation. Later commits cannot move the
checkpoint across that gap; restart/replay completes the decision. A snapshot
with a lower watermark remains valid, but recovery must replay that tail.

Metadata needs no separate sync step: redb flushes on commit, so every write that the watermark counts is already durable in the metadata file.

The `CHECKPOINT_BEGIN`/`CHECKPOINT_END` pair carries no index step at all:

- **Exact-space indexes** take no part in a checkpoint or a snapshot bundle.
  The RAM ANN is never persisted. The disk IVF publishes its own manifests
  (write chunks and fsync, write the manifest and fsync, no-replace rename,
  fsync the directory) at build completion, after each compaction or split,
  and when its list tails reach `CHUNK × nlist` bytes
  ([09.06 §6](../09_indexing/06_persistence.md)). Its recovery reads its own
  manifest and watermark, not the checkpoint's.
- **The shard-level memory HNSW** over the namespace store is dumped after
  `CHECKPOINT_END`, as part of the same snapshot bundle
  ([09.03 §5](../09_indexing/03_hnsw_lifecycle.md)).

## 3a. Checkpoints do not pause writes

There is no drain and no write stall. The shard keeps accepting and committing writes throughout the sequence above.

The watermark is what makes a drain unnecessary. A write whose records are in the WAL but whose redb commit has not run sits strictly above the published frontier, so step 3 does not claim it and recovery replays it. A write that commits concurrently with the checkpoint either lands below the clamp (and is claimed, correctly, because it committed) or above it (and is replayed). Both outcomes are consistent with the WAL bundled alongside.

A drain would buy nothing the watermark does not already guarantee, and would cost a stall on every checkpoint.

Vector indexes add no pause either. A disk IVF manifest publish and a checkpoint never wait on each other: the manifest's watermark names the vector placement it covers, and recovery rebuilds codes past it from the frames. A memory-vector record that commits during a checkpoint is in the frames before its pointer commits ([08.03 §7](03_write_path.md)), so whichever side of the clamp it lands on, its vector is recoverable.

If step 2 fails, `CHECKPOINT_END` is not written. The next recovery sees a `CHECKPOINT_BEGIN` with no matching `END` and ignores it; the previous checkpoint stays the recovery target.

## 4. Checkpoint frequency

There is no checkpoint worker and no checkpoint-only cadence. The
`CHECKPOINT_BEGIN` → arena `msync` → `CHECKPOINT_END` sequence of §3 runs only
as the opening of a snapshot, inlined in the snapshot path
(`crates/brain-server/src/shard/adapters.rs:563`, `:586`, `:620`, with the
snapshot bundle laid out from `:638`). A checkpoint therefore happens exactly
when a snapshot happens, and the snapshot worker's cadence is the whole of the
answer.

Three things take a snapshot, and so three things write a checkpoint:

- **The snapshot worker, on its configured cadence.** The worker adopts
  `WorkerKind::Snapshot`'s defaults at construction
  (`crates/brain-workers/src/workers/snapshot.rs:177`), and the scheduler loop
  reads the interval **once** when the loop starts and sleeps on it
  (`crates/brain-workers/src/scheduler.rs:377`, `:462`). The worker skips its
  first tick (`snapshot.rs:211`), so a shard's first checkpoint lands one
  interval after spawn rather than at spawn. A cycle whose vector index is
  empty returns without checkpointing (`snapshot.rs:235`), so a shard that has
  never taken an encode never writes a checkpoint record at all.
- **Graceful shutdown**, once, after the worker scheduler has drained and
  under the same non-empty-index condition
  (`crates/brain-server/src/shard/mod.rs:5237`). This is the fast-restart path
  of §11.
- **An operator**, on demand, through `POST /v1/snapshots?shard=N`
  (`crates/brain-server/src/admin/handlers/snapshot/create.rs:21`) and the
  shard request it dispatches (`crates/brain-server/src/shard/mod.rs:1395`,
  `:4809`). The manual path does not apply the empty-index condition.

### The cadence is configurable, and the shipped files set it to an hour

`[workers] snapshot_interval_sec` reaches the worker. The path:

1. The key is parsed as an optional override
   (`crates/brain-server/src/config/mod.rs:587`) and, when set, validated as
   non-zero at boot.
2. `WorkersConfig::maintenance_worker_configs` resolves it against
   `WorkerKind::Snapshot`'s built-in default of 3600 s
   (`crates/brain-workers/src/config.rs:186`) and returns it as one of eleven
   `(kind, config)` pairs (`crates/brain-server/src/config/mod.rs:658`,
   `:692`).
3. Production ferries that array into the shard's spawn config
   (`crates/brain-server/src/lib.rs:762`).
4. Registration applies it: the `register_tuned!` macro reads the kind off the
   worker instance, finds the matching pair, and calls `with_config`
   (`crates/brain-server/src/shard/mod.rs:2723`, `:2750`). Reading the kind
   from the instance rather than from the call site is what stops a cadence
   being paired with the wrong worker.

The shipped configuration files both set `snapshot_interval_sec = 3600`
(`config/dev.toml:106`, `config/docker.toml:155`), which is also the built-in
default — so a shipped deployment checkpoints hourly, and it does so *because
the file says so*.

There is no `[workers.snapshot]` sub-section; the single key is the whole
surface. The scheduler reads a worker's interval once when its loop starts, so
a change takes effect at the next **restart**, not live: the admin surface
offers pause, resume and run-now, and nothing that rewrites a cadence
(`crates/brain-workers/src/scheduler.rs:185`, `:197`, `:214`). To shorten the
window without a restart, drive `POST /v1/snapshots` on a schedule of your own.

### No size trigger

Nothing counts bytes. Neither the worker cycle nor the checkpoint-and-bundle
sequence it drives consults WAL size, segment count or arena growth. A
checkpoint is a function of elapsed time, of shutdown, or of an operator, and
of nothing else. WAL volume is the reason a checkpoint matters — §6 — but it is
not an input to when one is taken.

### The trade-off

- **Frequent checkpoints:** low recovery time, more checkpoint overhead.
- **Infrequent checkpoints:** high recovery time on crash, low overhead.

The interval is the replay tail a crash exposes, and the restart cost scales
with whatever that interval accumulated. The snapshot bundle holds the cost
down in practice, because the vector graph loads from its dump instead of
rebuilding (see
[09.06 Index Persistence & Recovery](../09_indexing/06_persistence.md)), but
the WAL written since the last checkpoint is replayed regardless.

Shortening it is not free: a checkpoint is the opening of a **snapshot**, so a
shorter interval means more bundles — more reflinks or full copies, more BLAKE3
hashing of the arena and metadata files, and more disk for every bundle kept
(§9, [`06_snapshots.md`](06_snapshots.md) §8). There is no way to checkpoint
more often without snapshotting more often.

## 5. Concurrency during checkpoint

Checkpoints are non-blocking:

- Writes in flight at `CHECKPOINT_BEGIN` keep running; nothing waits for them.
- Writes arriving during the sequence are appended and committed normally.
- Whether a given write is covered by this checkpoint is decided by the watermark at step 3, not by when it arrived.

The checkpoint's own two records compete for the group-commit window like any other append, and the arena `msync` is a synchronous call that holds the shard's core for its duration — so the shard is not *idle* during a checkpoint, but it is never closed to writes.

The checkpoint path appends its records directly rather than through the writer, and those records are deliberately never reserved against the watermark: they mutate no redb state, so a reservation nothing could resolve would hold the frontier down for the life of the shard.

## 6. WAL retention

After a checkpoint completes, WAL segments containing only records older than `durable_lsn` are eligible for deletion. The retention policy decides whether to delete or keep them.

Retention reasons:

1. **SUBSCRIBE clients.** A client subscribed from an old LSN needs those records still on disk.
2. **Backup window.** Operators may want some hours of WAL retained to support point-in-time recovery from snapshots.
3. **Debugging.** Operators may want WAL retained for forensics.

Those are the reasons retention *matters*. Only the first is partly honoured, and not by tracking subscribers — see below.

What the shipped sweep actually computes is narrower than those three reasons together. `WalRetentionWorker` deletes a segment when **both** hold:

- It is **not** the highest-sequence segment. The active segment is never eligible, whatever its reported `last_lsn`.
- Its **true** `last_lsn` is strictly below `durable_lsn - retention_extra_lsns`.

Two safety rails are built into that, both about never losing data silently:

- **Straddlers stay.** The comparison uses the segment's true last LSN, which the source derives as the *next* segment's `starting_lsn - 1` — exact, because the reader enforces a contiguous range. A segment straddling the cutoff still holds records that live only in the WAL, so it is kept. An under-reported last LSN would wrongly delete one.
- **The active segment stays.** Records appended since the last checkpoint live only there, and the source cannot know its true last LSN from on-disk headers alone; it reports `durable_lsn` as a safe floor, and the worker never deletes it anyway.

What is **not** in the computation:

- **No SUBSCRIBE-LSN input.** Nothing tracks the oldest active subscriber and nothing feeds it to the sweep. A segment covered by the checkpoint is deleted whether or not a subscriber is still reading it; that subscriber then gets `SubscriptionLsnTooOld` (§7).
- **No time floor and no size floor.** Neither exists.
- **`retention_extra_lsns` is 0.** The field is settable on the worker and **no production path sets it**, so the cutoff is the checkpoint's `durable_lsn` exactly.

The WAL's total-bytes checkpoint threshold is **1 GiB per shard**, compiled as `WAL_MAX_TOTAL_BYTES = 4 * WAL_SEGMENT_SIZE_BYTES` with `WAL_SEGMENT_SIZE_BYTES = 256 MiB`. Both factors are hardcoded and the threshold is not configurable today. The live `[shard] wal_segment_size_bytes` setting controls segment rollover size independently. Rollover above the threshold forces a checkpoint; it is not a strict disk ceiling, and a failed checkpoint leaves the WAL over the threshold until a later retry succeeds. The sweep deletes only non-active segments whose last LSN is below `durable_lsn`, with the zero margin above. The highest-sequence active segment is never deleted and remains indefinitely if no rollover occurs.

The source is wired in production (`WalDirRetentionSource`): `current_checkpoint` reads the metadata store's in-memory `durable_lsn`, `list_segments` opens a fresh reader to enumerate headers, and `delete_segment` is a `remove_file` that treats a missing file as success so a retry is idempotent.

## 7. The retention horizon and SubscriptionLsnTooOld

A subscription that asks for history — an explicit `from_lsn`, or `include_history`, which anchors at LSN 0 — is validated against the **oldest segment still on disk** when it opens. A `from_lsn` below that oldest segment's `starting_lsn` is refused with `SubscriptionLsnTooOld`, carrying the oldest LSN the server still has, so the client learns it up front rather than mid-stream. `from_lsn = 0` means "everything still retained" and is never an error.

A live-tail subscription (no `from_lsn`, no `include_history`) does not read the WAL at all and cannot hit this: it rides the shard's event bus.

What the missing subscriber input (§6) costs is a client **in the middle of a replay**: because the sweep does not consult subscribers, a segment it has not yet reached can be deleted once the checkpoint covers it, and the replay then fails on a read rather than with this error. A client that needs a wide replay window must take it quickly, or hold its own copy.

A refused client must either:

- Restart from the current LSN (losing the gap).
- Restore from a snapshot at an older point and replay forward.

The horizon itself is **not exposed.** What `GET /metrics` carries is the WAL's size and segment count per shard — `brain_wal_size_bytes` and `brain_wal_segments` — from which an operator can see the log shrinking after a sweep but cannot read the cutoff LSN. There is no `wal_oldest_lsn` and no retention-target series.

## 8. Checkpoint corruption

If the checkpoint marker in the metadata store is corrupted or missing, Brain falls back to replaying the WAL from the beginning of the oldest available segment. This is slow but correct.

In the worst case (oldest segment plus checkpoint both corrupted), Brain refuses to start. Restore from a backup.

## 9. The relationship between checkpoint and snapshot

A **checkpoint** is an internal consistency point; the WAL records before it are no longer needed for recovery.

A **snapshot** is a backup; the entire shard's state at a point in time, copied or referenced for offline use.

A snapshot includes the arena, metadata store, and recent WAL. Snapshots typically include the most recent checkpoint plus the WAL records since.

Detailed snapshot procedure is in [`06_snapshots.md`](06_snapshots.md).

## 10. Checkpoint observability

**There are no checkpoint metrics.** No series counts checkpoints, times them, or names the last one — not `checkpoint_count`, not `last_checkpoint_at`, not `last_checkpoint_duration_ms`, and not a retention-target LSN.

What the storage layer does expose per shard on `GET /metrics`:

- `brain_wal_size_bytes` — total size of the shard's WAL segments.
- `brain_wal_segments` — segment count.
- `brain_metadata_size_bytes` — size of the shard's `metadata.redb`.

No series reports arena occupancy. What resident spaces hold in memory is `brain_space_footprint_bytes{structure}` and `brain_space_memories`, summed from each resident space's published structures.

So a checkpoint is observable only indirectly: the WAL's size and segment count drop after the retention sweep that follows one. An operator who needs to know when the last checkpoint happened has to list snapshots (`GET /v1/snapshots`), since a checkpoint happens exactly when a snapshot does (§4).

## 11. The "fast restart" path

For a graceful shutdown, Brain runs a checkpoint just before exit. This means:

- Recovery on next startup has minimal work.
- Shutdown takes a few hundred milliseconds longer due to the final checkpoint.

For ungraceful shutdown (kill -9, OOM), no final checkpoint happens. Recovery uses the most recent prior checkpoint.

## 12. Checkpoint failures

### 12.1 Disk full during checkpoint

The arena `msync` in step 2 and the two WAL appends sync data to disk. If the disk is full, a sync fails. The checkpoint aborts:

- The CHECKPOINT_BEGIN record is in the WAL.
- No CHECKPOINT_END record is written.
- The previous checkpoint remains the active recovery target.

When disk space is freed, a future checkpoint may complete — on the next worker tick, or on an operator's `POST /v1/snapshots`.

A failed WAL append is the harsher case: a durability failure latches the shard's terminal WAL fault, after which every write on the shard is refused until the process restarts ([`02_wal.md`](02_wal.md) §9 under Durability). A checkpoint that cannot append is a symptom of that, not a separate condition to recover from.

### 12.2 Watermark behind the WAL tail

A checkpoint whose watermark lags far behind the WAL tail still succeeds; it simply claims less. Recovery then replays more records than strictly necessary, which costs startup time and nothing else.

This is the honest outcome of a long-running write or a stalled commit, and it is why the checkpoint reads the watermark rather than the tail: claiming the tail would be faster to recover from and wrong.

### 12.3 Metadata commit failure

If the metadata store fails to commit the checkpoint table update, the checkpoint is incomplete. The previous checkpoint stays valid; Brain retries.

In all failure cases, Brain is left with a valid (older) checkpoint as the recovery target. Forward progress on checkpoints is the goal; failure is non-catastrophic.

## 13. Checkpoint of a shard with many memories

For shards with many memories (10M+), the per-checkpoint work scales:

- Arena msync: proportional to the number of dirty pages. Most pages aren't dirty between checkpoints (only pages of recently-modified slots), so this is bounded.
- The two WAL appends and the watermark read: constant.

The checkpoint sequence does not scale with memory count, and neither does any exact-space index's part in it, which is none (§3). A large space's disk IVF publishes manifests on its own schedule; each publish writes the chunks sealed since the last one plus a manifest of centroids and list directory (about 2 B per memory), not the whole index ([09.06 §6](../09_indexing/06_persistence.md)).

The shard-level memory HNSW's graph dump does scale — a graph snapshot for 10M memories is ~30-60 seconds — and runs after `CHECKPOINT_END` as part of the same snapshot bundle ([09.03 §5](../09_indexing/03_hnsw_lifecycle.md)).

## 14. The reverse: very small shards

For a shard holding a few hundred memories the `CHECKPOINT_BEGIN` → `msync` → `CHECKPOINT_END` sequence is cheap, and more frequent checkpoints would cost almost nothing while bringing recovery time near zero.

Shortening the interval is the lever, and `[workers] snapshot_interval_sec` is the knob (§4) — but it is a restart-time change, and it buys a shorter replay tail at the cost of a snapshot bundle per tick. There is no size-based trigger, so a small shard cannot ask for "a checkpoint per N megabytes of WAL". A shard that wants a shorter window without more bundles has no option but `POST /v1/snapshots` on its own schedule.

A shard that has never taken an encode writes no checkpoint record at all, because the worker returns early on an empty vector index.

---

*Continue to [`06_snapshots.md`](06_snapshots.md) for snapshots.*
