# 08.04 Crash Recovery

The procedure for bringing a shard back to a consistent state after a crash. The "log is truth" invariant ([`00_purpose.md`](00_purpose.md) §4) makes recovery straightforward: replay the WAL.

## 1. Recovery goals

After recovery, the shard's state satisfies:

- All WAL records that were durably written before the crash are reflected in the in-memory state, arena, metadata and vector frames; every derived index either reflects them or is rebuilt from them (§8).
- All WAL records that weren't durably written are absent from all derived state (as if they never happened).
- The shard is ready to accept new operations.

## 2. The high-level procedure

```
1. Open the arena (header validated) and the metadata store (redb).
2. Read the sink's durable_lsn — the highest durable point a replay checkpoint recorded.
3. Open a WalReader over the whole wal/ directory; every segment's header is validated.
4. Replay records in strict LSN order:
   a. Skip any record whose lsn <= durable_lsn.
   b. Buffer records between TXN_BEGIN and its matching TXN_COMMIT.
   c. For each applied record, write the slot into the arena and call sink.apply.
5. Rebuild the SlotAllocator from the post-replay arena.
6. Restore the shard-level HNSW corpora (§8). The five corpora do not recover alike. The memory HNSW tries the graph snapshot in the newest backup bundle first, inserts active redb entries past `taken_at_lsn` and reconciles snapshot membership; on any snapshot failure it falls through to a full rebuild from sealed vectors in redb. Exact-space vector indexes restore nothing at boot (§8).
7. Open the WAL for new appends at next_lsn.
8. Mark the shard ready.
```

**There is no integrity-verification step.** Replay does not cross-check a slot's version against the metadata row, does not check a vector's norm, and does not verify a slot CRC. §7 says what that leaves undetected.

Step 5's allocator rebuild is bookkeeping with no consumer: nothing allocates from it afterwards ([`01_arena.md`](01_arena.md) §10 under Overview).

Duration scales with the volume of un-checkpointed WAL plus the index restore, and no figure has been measured.

## 3. Identifying the start point

Brain starts replay above the highest `durable_lsn` any recorded replay checkpoint promises. The checkpoints table is in the shard metadata store and holds at most two rows ([`05_checkpointing.md`](05_checkpointing.md) §2.1); each includes:

- `durable_lsn` — the highest **contiguous** prefix of WAL records every store holds durably.
- `arena_capacity_at_checkpoint` — for cross-validation.

Recovery skips every record whose `lsn <= durable_lsn` and replays everything above it. That skip is unconditional, which is the whole reason `durable_lsn` must be a contiguous prefix and not merely the highest LSN seen to commit.

A shard's writes do not commit in LSN order: several requests are in flight at once, and one that appended earlier may commit later ([14.02 §13a](../14_concurrency/02_writer_model.md)). A watermark defined as "the maximum committed LSN" would therefore sit *above* records whose redb transaction had not run. Recovery would skip them, and the write would be silently lost on restart despite having been acknowledged. Defining it as the contiguous prefix makes the skip safe: a record at or below `durable_lsn` either committed, or was never reserved because it mutates no metadata (a checkpoint or subscribe-event record), or belongs to a write that failed and was abandoned beneath a later real commit.

Reclaim is stricter than abandoned ordinary writes: after its WAL decision
is durable, a cancelled submit or failed teardown leaves the LSN outstanding
until recovery. The WAL drain must not abandon a Reclaim reservation merely
because its reply receiver disappeared. This prevents checkpoint/pruning
from losing an irreversible grace-expiry deletion.

The complement holds too. A record that is WAL-durable but whose redb commit has not run sits strictly *above* `durable_lsn`, so it is replayed rather than skipped.

If no checkpoint row exists (a fresh shard), recovery starts from LSN 1 (the very beginning of the WAL). A checkpoint row that fails to decode refuses the boot.

## 4. Reading WAL segments

`WalReader::open` enumerates `wal/*.wal`, sorts by sequence number, and validates every segment's header on the calling thread — magic, CRC, shard UUID, and that each segment's `starting_lsn` is its predecessor's last plus one, so the LSN range across segments is contiguous and gap-free. The reader is **synchronous and `mmap`-based**; the io_uring path belongs to the writer, not to recovery.

The iteration then yields records in strict LSN order. Per record:

- Read the 32-byte header. Running out of bytes mid-record is **truncation**, which is normal at the tail of a segment that crashed mid-write.
- Read `payload_length` bytes, then the 8-byte footer.
- Recompute CRC32C over the **header and payload as one contiguous run** and compare it to the footer's `payload_crc32c`. It is a single CRC over both, not a combination of two separate CRCs.
- A mismatch on a fully-present record is **corruption**, which the reader reports separately from truncation so the driver can treat the two differently (§10.3).

Recovery skips a record whose `lsn <= durable_lsn` and applies the rest.

## 5. Applying records

For each valid record, recovery applies its effect:

| Record type | Recovery action |
|---|---|
| ENCODE | Grow the arena if the record's slot index is beyond capacity, write slot metadata at that index, insert the memory row, and restore the idempotency row and, when the record carries a content hash, the fingerprint row |
| LINK | Insert edge into metadata's edge table |
| UNLINK | Delete edge from metadata |
| UPDATE_SALIENCE | Update memory's salience in metadata |
| RECLAIM | Delete the exact memory and scoped/by-id residue atomically with monotonic version retirement; complete aid-cache cleanup; preserve a newer arena version |
| CONSOLIDATE | Materialize metadata for the recorded slot, copy sealed payloads to redb, add DERIVED_FROM edges |
| SPACE_TRANSACTION | Apply the ordered members atomically in the exact records generation. FORGET applies the tombstone and cascade. RESTORE reactivates a soft-forgotten memory and reverses the applicable cascade effects. A matching committed receipt skips reapplication. |
| TXN_BEGIN | Note the txn_id; queue subsequent records |
| TXN_COMMIT | Apply queued records atomically |
| TXN_ABORT | Discard queued records |
| CHECKPOINT_BEGIN | Note the checkpoint started |
| CHECKPOINT_END | Update durable_lsn marker |

The raw record decoder refuses the reserved standalone lifecycle tags `0x02`
and `0x64`. See [grouped memory lifecycle members](02_wal.md#6-grouped-memory-lifecycle-members).

Subscribe-replay change-feed events are the exception: they ride the WAL under the same record kinds as the durable write records, distinguished only by a flag, and they are skipped. They are not state mutations — the durable record carries the data recovery needs — and decoding their body as a typed-graph row would fail outright. A flagged event outside a transaction is a clean tail boundary; one buffered inside an open transaction is not, so the good-tail marker only advances across a flagged event when no transaction is open. The same flag is what keeps these records from ever being reserved against the durable watermark.

Each apply is idempotent — if recovery is re-run on the same WAL, the result is the same. This is important because:

- Recovery may itself crash and be retried.
- Brain may detect inconsistency and re-run recovery on a subset.

Idempotency is achieved by checking the current state before applying each record:

```rust
fn apply_encode(record: EncodeRecord) {
    if metadata.get_memory(record.memory_id).is_some() {
        return;  // Already applied
    }
    // ... otherwise apply
}
```

### 5a. The WAL logs attempts, not only outcomes

A record is appended before the apply decides whether it is legal. The log therefore contains **operations the API refused**, and replay must reproduce the refusal rather than the write.

The concrete case: an `ENTITY_CREATE` whose canonical name was already taken by a different entity. A fresh id was minted for the attempt and journalled; the apply rejected it, and the caller got a conflict at the time. The row never existed.

Replaying that record must not write it — and must not treat it as corruption either. Treating it as corruption makes the shard **permanently unbootable**: the record replays on every subsequent boot, there is no repair path, and the trigger is a request the API handled correctly. One refused duplicate costs the whole dataset.

Skipping is safe precisely *because* the name is taken: the invariant the apply protects is already held by the row that legitimately owns it. Recovery logs the skip with the record's LSN and continues.

The general rule: **a replay failure whose cause is the record's own illegality is a skip; a replay failure whose cause is damaged or unreadable state is corruption.** The two are not interchangeable, because only the second is something an operator can repair.

The same rule covers re-validation during replay. A journalled schema record must re-validate under the same context the live path used — for a narrowing operation, the shared system entity types (see [`../03_schema/05_versioning.md`](../03_schema/05_versioning.md) §9a). Re-validating it in isolation reports every shared type as undeclared, and recovery then refuses to read back a durable record the server itself wrote.

## 6. Transactional record handling

When recovery encounters a TXN_BEGIN, it buffers subsequent records until TXN_COMMIT or TXN_ABORT:

```
state = Normal
buffer = []

for record in records:
    if record.is_txn_begin:
        state = InTxn(record.txn_id)
        buffer = []
    elif record.is_txn_commit and matches(state):
        apply(buffer)
        state = Normal
    elif record.is_txn_abort and matches(state):
        buffer = []
        state = Normal
    elif state == InTxn:
        buffer.append(record)
    else:
        apply(record)

# At end of WAL:
if state == InTxn:
    log::info!("Discarding partial transaction at end of WAL")
    # buffer is discarded
```

A partial transaction at the end of the WAL is treated as TXN_ABORT — the operation didn't complete, so Brain does not apply it.

## 7. Verifying integrity

**Brain runs no post-replay integrity checks.** There is no verification pass, no configuration to enable one, and no "fast checks only" default. Specifically, none of these happens:

- No cross-check of a slot's `slot_version` against the metadata store's row.
- No slot CRC verification; slots contain metadata only.
- No check that each memory row references an addressable arena slot.
- No check that each edge's endpoints still exist — the `EdgeScrub` worker cleans dangling edges on its own cadence while the server runs, which is a different thing from a recovery-time check.

What recovery *does* validate is structural, and refuses rather than logs:

- The **arena header**: magic, CRC32C over bytes `[0..76)`, dimension, slot size, shard UUID, and exact file geometry ([`01_arena.md`](01_arena.md) §11 under Byte-Level Layout).
- Every **WAL segment header**: complete 4096-byte header, magic, CRC32C over bytes `[0..44)`, shard UUID, segment sequence, and a contiguous LSN range across segments.
- Every **vector segment header**: 64 bytes with dimension at byte 8, lane width at 12, space at 13, segment sequence at 29, creation timestamp at 37, CRC at 45 and 15 zero reserved bytes. CRC covers all 64 bytes with the checksum field zeroed. Recovery checks type, space and segment identity before reading frames (`crates/brain-storage/src/frames/segment.rs`).
- Every **record's CRC**, with truncation and corruption distinguished (§4, §10.3).
- Every ENCODE payload's **vector dimension**, which must be `VECTOR_DIM` or empty.

A structurally plausible corrupt slot can affect allocator bookkeeping or the
version-checked hard-forget marker without being detected. It cannot supply
a corrupt vector to HNSW: both boot and runtime rebuilds resolve vectors from
redb. Replay repairs only slots touched by the replay tail; records at or
below the checkpoint are skipped, so restart is not a complete arena scrub.

## 8. Restoring the vector indexes

Every vector index is derived state. The source of truth for a memory's
vector is its sealed row in the space's vector frames; membership and
liveness are its `MEMORIES_TABLE` row.

### 8.1 Exact-space indexes

Nothing is restored at boot, and the shard's readiness waits on no vector
index ([09.06 §7](../09_indexing/06_persistence.md)):

- **Exact scan** — reads the frames; nothing to recover.
- **RAM ANN** — never persisted. Every generation starts `Absent` and is
  rebuilt on demand when a plan asks for it.
- **Disk IVF** — loaded lazily. The first recall that plans it reads the
  manifest (`Loading`); codes for vector placements past the manifest's
  watermark are rebuilt into the list tails from the frames, at most one
  chunk per list. A manifest that fails its CRC or seal, or is bound to other
  records, generation or model, is refused; the index is `Absent` and rebuilt
  in the background. A torn chunk segment tail is truncated at open.

Until a structure is ready the planner serves the space from the paths that
are: the RAM ANN if one fits, otherwise the exact scan bounded by its share
and marked `SemanticPartial` when it stops early
([09.00 §3–§4](../09_indexing/00_purpose.md)).

### 8.2 Shard-level HNSW corpora

The shard's namespace store carries **five** HNSW corpora. They recover by
three different routes, and the difference is operationally visible:

- **Memory HNSW** — prefer a valid graph snapshot, then replay live redb
  entries whose `encoded_at_lsn > snapshot.taken_at_lsn` into the pending
  buffer. Reconcile snapshot IDs against current metadata and tombstone those
  now absent or inactive. On snapshot failure, rebuild the complete active
  set from the sealed redb vectors through `RedbRebuildSource`. The arena is
  not a vector source on either path. Reconciliation failure is logged as a
  warning under the current implementation.

- **Entity HNSW** — rebuild from `ENTITIES_TABLE`, preferring each row's durable per-entity vector and re-embedding `canonical_name` only as a fallback.
- **HyPE pool** — rebuild from the durable `hype_question_vectors` rows.
- **Statement-question bridge** — rebuild from the durable `statement_question_vectors` rows.
- **Statement HNSW** — **not rebuilt.** It has no rebuild target and no synchronous write path. It is populated only by the per-shard `StatementEmbed` worker draining the `STATEMENT_EMBED_QUEUE` redb table, so after a restart it fills in the background rather than being reconstructed. Until the worker catches up, statement retrieval degenerates to BM25 plus graph.

The four rebuildable corpora are also the four HNSW variants of `RebuildTarget`, which is what `POST /v1/rebuild-ann` drives. The statement HNSW is absent from that enum, which is the same fact seen from the admin surface: there is nothing to ask for.

Memory and entity restores complete before the shard is marked ready (step 8). The statement index fills asynchronously after ready, and nothing blocks on it.

No restore time has been measured. A snapshot-load is dominated by the on-disk graph read; the WAL-tail replay is bounded by the replay checkpoint's boot replay budget ([`05_checkpointing.md`](05_checkpointing.md) §4). Each shard's indexes are owned by that shard's executor, so shards restore concurrently.

**No silent corruption.** A snapshot whose header CRC, footer hash, file-level BLAKE3, or shard_uuid fails verification is refused with a warn-level log; the shard then runs the full-rebuild fallback rather than loading a possibly-wrong graph.

## 9. Recovery time

**No recovery time has been measured.** The design targets are 100K WAL records/second and a shard-level memory HNSW rebuild in the tens of seconds for a million memories ([`00_purpose.md`](00_purpose.md) §5); treat both as what the design aims at. Exact-space vector indexes add nothing to boot (§8.1).

Recovery time scales with the volume of **un-checkpointed** WAL. Replay checkpoints are driven by WAL growth against `[server] boot_replay_budget_ms` (default 5 s): the `CheckpointWorker` checkpoints once the log since the last checkpoint would take the rest of that budget to replay at the throughput earlier boots measured or this process observed ([`05_checkpointing.md`](05_checkpointing.md) §4). The tail a crash exposes is therefore bounded by the budget, not by the backup cadence; backup bundles run on their own interval and do not affect replay.

## 10. Recovery failures

### 10.1 Segment file missing

If a segment file is missing in the middle of the segment sequence (e.g., segment 5 is missing while segment 6 exists), recovery refuses to start. The operator must investigate (filesystem corruption, accidental deletion, restore from backup).

### 10.2 Segment header invalid

Recovery refuses a truncated WAL segment header or one with invalid magic, CRC, shard UUID or sequence.

### 10.3 Mid-segment corruption

A CRC failure on a fully-present record in the middle of a segment is reported separately from running out of bytes at the tail, and the two outcomes differ.

The rule follows from the durability guarantee of [`02_wal.md`](02_wal.md) §1: the committer owns the file, append offsets increase strictly, and `fdatasync` flushes the *whole* file's dirty data, so **a record beyond a non-durable hole cannot have been acknowledged.** Truncating to the last good record therefore keeps every promise made to a client.

So Brain **discards the hole and continues** when both of these hold:

- The hole is in the **active** (highest-sequence) segment. A hole in a segment that has already rolled over is different: later segments can hold acked records whose `fdatasync` says nothing about this file.
- No surviving record past the hole sits at or below `durable_lsn`. One that does was already durably applied to metadata, so it was acknowledged.

The discard logs a `WARN` naming the segment, the hole's offset, the bytes discarded, the first discarded LSN, the highest LSN still recognizable past the hole, and how many well-formed records were found there. Those survivors are reported, not replayed. The LSNs lost inside the hole itself are unknowable — the bytes are zeros — so the recognizable figure is a floor.

If either condition fails, recovery returns `AcknowledgedDataBehindHole` and **the shard does not come up.** That is the case where truncating would drop an acknowledged write, and an operator has to investigate: disk corruption, a restore from a partial backup, or a bug.

So "refuses to proceed" is right for the dangerous case and wrong for the common one. The common one — a crash mid-write in the active segment — truncates and continues, which is the normal crash path.

### 10.4 Metadata store corruption

redb has its own corruption detection. If redb fails to open the metadata store, recovery cannot proceed. The operator restores from backup.

### 10.5 Arena corruption

The arena's **header** CRC is verified at open, and a mismatch refuses shard spawn — along with a wrong magic, an embedding dimension other than 1024, a slot size other than 64, a foreign shard UUID, and a file size inconsistent with the header's capacity.

**Slot CRCs are not verified in production.** Header validation does not
verify slot metadata. A malformed slot can affect allocator bookkeeping or
a hard-forget version guard; HNSW vectors are read from redb. Replay may
replace metadata for records above the checkpoint, but MUST NOT be described
as reconstructing all slots when older records are skipped or pruned.

A file with a slot stride other than 64 bytes fails the geometry check.

## 11. Recovery and backup restore

Restoring a backup bundle is a separate path from crash recovery, and it works by *placing files and then letting recovery run* — it never hot-swaps a live shard's mapping or open store:

1. The bundle is verified: `shard_uuid` must match the target shard, every manifest path must stay inside the bundle, every file's BLAKE3 must match the manifest, and the bundle must be complete — every catalog namespace's control store and, for every active placement, its generation's records store. Verification touches nothing in the data directory.
2. The shard root's durable tree, everything but `snapshots/`, is replaced by the bundle's files: the shard metadata store, arena, catalog, namespace control stores, key custody, generation stores, vector segments and the bundled WAL. Derived indexes are not in a bundle and are rebuilt.
3. The shard spawns, and normal recovery replays the bundled WAL above the bundle's `snapshot_lsn`.

The bundle is a crash-consistent cut ([`06_snapshots.md`](06_snapshots.md) §4), so once the files are in place recovery is exactly a crash recovery. The target may be an empty directory: a bundle alone restores the shard on any deployment holding the same key material.

The shard must be **offline** for step 2. `POST /v1/snapshots/{id}/restore` always performs step 1 and performs step 2 only when the shard is confirmed not serving; while it is live the route answers `409 Conflict`. See [`06_snapshots.md`](06_snapshots.md) §5.

## 12. Recovery progress reporting

Brain exposes recovery progress via:

- A startup log line per checkpoint encountered, per WAL segment opened, per N records replayed.
- A separate admin endpoint returning current state during recovery. **Not built**: a recovering shard has not finished spawning, so there is nothing for an admin route to query. The log line above is what exists.

For very long recoveries (multi-shard or slow disks), this lets operators monitor progress and estimate completion.

## 13. Post-recovery state

When recovery completes, Brain is in a state equivalent to one that:

- Was up and running normally.
- Had received exactly the operations whose WAL records were durably written.

The shard is ready to accept new operations. The next LSN is the last good record's plus one — and "last good" is the last record applied at a **clean boundary**, never inside an open transaction, so a dangling `TXN_BEGIN` and its members at the end of the WAL leave the resumption point *before* the begin. A flagged subscribe event advances the boundary only when no transaction is open.

The replay tail has been applied to metadata and arena slot metadata, and the derived indexes have been restored from their documented sources. The arena allocator is rebuilt; live hard FORGET may subsequently update matching slot metadata. No recovery or request path reads an embedding from the arena.

---

*Continue to [`05_checkpointing.md`](05_checkpointing.md) for replay checkpoints.*
