# 08.07 Storage Layer Failure Modes

What can go wrong in the storage layer and Brain's response. Failures that span multiple layers are documented in [18. Failure Recovery](../18_failure_recovery/00_purpose.md); this file covers the storage-specific cases.

## 1. WAL write failure

**There is no transient case.** A durability failure is terminal for the process on its first occurrence. Brain draws no distinction between a one-off I/O error and a failing device, because it cannot: a shard that could not prove one write reached stable storage cannot prove it for the next one either.

**Failure mode.** A `write_at` or an `fdatasync` fails — device removed, kernel allocation failure, ENOSPC — or a `write_at` lands fewer bytes than it was given.

**Detection.** The io_uring completion carries an error, which Glommio surfaces from the awaited call. A short write is detected by comparing the bytes written to the bytes submitted, and reported as `ShortWrite { wanted, got }`.

**Response.**

- The shard's `WalFault` latch is set, carrying the reason.
- Every in-flight `AppendHandle` receives `CommitError::WalBroken`.
- Every subsequent append receives the same, for the life of the process.
- The latch is shared by every committer the shard will ever start, including one a segment rollover installs, so replacing the committer task cannot lose the refusal.

**No retry, no circuit breaker, no sliding window, and no threshold.** The first failure latches.

**Clients** see `ShardStorageFaulted` (`0x00A0`, category `OperatorIntervention`). It is explicitly terminal: do **not** back off and retry. Reads continue to work — the arena and metadata store are still readable — but every write on that shard is refused.

**Operator action.** Investigate disk health, free space, or restore from backup, then **restart the shard process.** That is the only thing that clears the latch, because a restart re-derives the WAL tail from the bytes actually on disk. If the underlying cause persists, the first flush after restart latches again immediately.

**Nothing is written to disk to record the fault.** A sticky on-disk marker would turn a transient device fault into a shard that refuses to boot until an operator deletes an undocumented file, and recovery already derives `next_lsn` and the physical tail from the bytes themselves, so the dangerous divergence cannot survive a restart.

## 3. Arena page cache OOM

**Failure mode.** The system runs out of memory; the kernel evicts arena pages aggressively.

**Detection.** Brain doesn't directly detect this; it manifests as elevated read latency (page faults to disk on every search).

**Response.** Continue operating; performance degrades but correctness holds.

**Operator action.** Add memory, reduce concurrent shards on the node, or split the workload across more nodes.

## 4. Arena partial write before fsync (Brain does not fsync arena)

**Failure mode.** The arena is being written by `memcpy` into the mmap region. Brain crashes before the kernel writes the dirty pages back.

**Detection.** Recovery doesn't directly check this — but the WAL replay re-writes the affected slots, repairing any partial write.

**Response.** Recovery is correct because the WAL is the source of truth. The arena is "fixed" by replay.

**Implication.** None for the operator. This is expected behavior.

## 5. Arena bit flip

**Failure mode.** A vector in the arena has a bit flipped (cosmic ray, RAM error, disk error).

**Detection. None.**

- **Not on read.** No read path recomputes a vector's norm or checks it for finiteness. The boot rebuild inserts the slot's bytes as they stand.
- **Not in the background.** There is no scrubbing worker. None of the 29 `WorkerKind` variants walks arena slots; `EdgeScrub` walks the edge tables. The per-slot `metadata_crc32c` is refreshed on every slot write and **verified by nothing**.
- **Not at startup.** The arena *header's* CRC is checked at open, over bytes `[0..80]`. No slot is.

**Response. None, and none is needed.** The arena is derived state: a corrupt slot produces a wrong HNSW edge for one memory, not a wrong stored memory. The durable full-precision vector lives in redb's `memory_vectors`, untouched, and the next restart's replay overwrites the slot from the same WAL record. There is no repair path because there is nothing to repair — the damage is confined to one boot's index.

**What this does cost.** Until that restart, searches may rank that one memory wrongly, silently. Nothing tells an operator it happened, and nothing can.

**Operator implication.** If a shard is on hardware you suspect, the cheap mitigation is a restart: it rebuilds the whole arena from the WAL. Use ECC memory and a checksumming filesystem if the content matters.

## 6. Slot version overflow

**Failure mode.** A slot's `slot_version` reaches `u32::MAX` after many reclamation cycles.

**Detection.** `retire_slot` reads the slot's current version and refuses to write when it is already `u32::MAX`, returning `Exhausted { slot_id }`. The check is before the write, so no wrap ever reaches disk.

**Response.** The write is refused and the caller decides. **Brain does not auto-retire**: the storage layer surfaces the error and nothing above it implements a retirement strategy, so a reclaim of that slot fails rather than completing silently. Nothing counts exhausted slots.

Why refusing rather than wrapping: a wrapped version would let one `MemoryId` identify two different memories, which breaks the single identifier guarantee the engine makes — that an id which once named memory M never names a different one.

**Operator implication.** Unreachable in practice, and not for the reason it looks. Slot indexes are **retired, not recycled**: the live path mints each index from a monotonic counter and reclamation never hands one back, so a given index's version is bumped once, not four billion times. The guard is correctness insurance against a future recycling path, not a capacity limit.

## 7. Segment file deleted externally

**Failure mode.** A WAL segment file is deleted by an external actor (operator mistake, runaway script).

**Detection.** Not at deletion time — nothing watches the directory. If the deleted file is the active segment, the next flush fails and latches the terminal fault (§1). If it is an older one, the running server may never notice, because nothing re-reads a closed segment.

**Response on the next restart** is where it surfaces: `WalReader::open` requires each segment's `starting_lsn` to equal its predecessor's last plus one, so a missing segment in the middle breaks the contiguity check and the shard refuses to spawn.

A segment the retention sweep would have deleted anyway is the benign case: once every record it held is at or below `durable_lsn`, recovery skips that range, and the sweep itself deletes from the oldest end so the remaining set stays contiguous.

**Operator action.** Restore from backup. Don't delete WAL segments by hand — the sweep already does it safely ([`05_checkpointing.md`](05_checkpointing.md) §6).

## 8. Segment file truncated externally

**Failure mode.** A WAL segment file is truncated by an external actor.

**Detection.** Not reliably while running. Appends go to `WAL_SEGMENT_HEADER_LEN + bytes_on_disk`, an offset the segment tracks in memory, so a write after an external truncation lands at the tracked offset and leaves a sparse hole behind it rather than failing.

The next restart finds it: the reader reports a durability hole, and §10.3 of [`04_recovery.md`](04_recovery.md) decides. In the **active** segment, with no surviving record at or below `durable_lsn` past the hole, recovery truncates to the last good record and continues with a warn. Anywhere else — a rolled-over segment, or an acknowledged survivor past the hole — it returns `AcknowledgedDataBehindHole` and the shard does not come up.

**Implication.** Records Brain acknowledged as durable may be gone. That is the one case the engine refuses to paper over, which is why the second branch refuses to boot rather than quietly truncating.

## 9. Metadata store corruption

**Failure mode.** redb's internal checks detect corruption in `metadata.redb`.

**Detection.** redb's `Database::open` returns an error.

**Response.** Brain refuses to start. Recovery cannot proceed without the metadata store.

**Operator action.** Restore from backup. The most recent snapshot's metadata.redb is the recovery point; replay any newer WAL records against it.

## 10. Disk full during normal operation

**Failure mode.** No disk space for new WAL records or arena growth.

**Detection.** `write_at` or `fdatasync` returns ENOSPC; `fallocate` returns ENOSPC.

**Response.**

- **A WAL write failing is terminal** (§1). The shard latches its `WalFault` and refuses every subsequent write with `ShardStorageFaulted` until the process restarts. It does **not** transition to a recoverable read-only mode and does **not** auto-resume when space is freed.
- **Arena growth** only happens during replay, so ENOSPC there fails recovery with `RecoveryError::ArenaGrow` and the shard does not spawn. A client write never grows the arena ([`01_arena.md`](01_arena.md) §6 under Growth).
- **Segment pre-allocation** is best-effort and logs a warn on failure, so it is not an early warning for this: a deployment whose `pre_allocate` silently no-ops meets ENOSPC mid-record instead.
- Reads continue throughout.

**Operator action.** Free disk space — delete old snapshots, which accumulate with no retention policy ([`06_snapshots.md`](06_snapshots.md) §6), or expand storage. Then **restart the shard.** Freeing space alone does not bring writes back.

## 11. Filesystem corruption

**Failure mode.** The underlying filesystem is corrupted (extreme case, e.g., disk hardware failure).

**Detection.** Various errors from kernel I/O calls (EIO, EUCLEAN).

**Response.** Brain logs the error and treats the affected files as inaccessible. The shard may transition to read-only or refuse to operate at all, depending on which file is affected.

**Operator action.** This is a serious event. Run `fsck`, restore from backup, or replace storage.

## 12. Power loss without battery-backed cache

**Failure mode.** The host loses power. Data in the storage device's volatile cache is lost.

**Detection.** On restart, recovery may find that the last few WAL records have CRC mismatches — they were buffered but never made it to non-volatile storage.

**Response.** Recovery treats the CRC failure as a truncation point; everything after is lost. This is the same as a normal crash, except more records may be lost.

**Implication.** Use storage with non-volatile write caches (battery-backed, supercap-backed) for production. Without such storage, Brain's durability is "best effort" — it promises what the kernel promises, which depends on the device.

## 13. Concurrent open of arena from multiple processes

**Failure mode.** Two Brain processes (or other processes) attempt to open the same shard's data directory.

**Detection.** redb takes its own exclusive lock on `metadata.redb`, so a second process fails to open the metadata store. There is no separate `shard.lock` file; the arena mmap and the WAL directory are not independently guarded.

**Response.** The shard whose metadata store cannot be opened fails to start, logging the conflict. A WAL IO failure at open fails the shard spawn for the same reason — a shard that cannot own its storage must not come up and serve requests.

**Operator action.** Ensure only one Brain process has access to a given shard's data directory. This is typical for any embedded database. Note that the guard is redb's, so a process that opens the arena or the WAL *without* opening the metadata store is not stopped by it.

## 14. Mmap pointer becomes invalid (mremap relocation)

**Failure mode.** During arena growth, `mremap` relocates the mapping to a new address. Code that captured the old base pointer would now see invalid memory.

**Detection.** Compile-time, by the borrow checker. `grow_to` takes `&mut ArenaFile` and `slot` takes `&ArenaFile`, so a borrow into the old mapping cannot be alive across the call that moves it. The bug class is unrepresentable rather than guarded against.

**There is no `arc-swap` on the arena** and no published generation. Those exist on the HNSW and Tantivy handles, which do have concurrent readers; the arena does not, because growth happens during replay before the shard serves anything, and the only runtime arena write is a hard forget on the shard's own executor.

**Implication.** None operationally.

## 15. Arena read past end of file

**Failure mode.** A bug somewhere in Brain causes a read at an offset beyond the arena file's allocated size.

**Detection.** An explicit bounds check. `slot` and `slot_mut` assert `idx < capacity_slots` and **panic** with the index and the capacity before computing any pointer, so an out-of-range index never reaches the mapping. `hard_forget_slot` returns `false` instead of panicking, since a stale index there is an expected condition rather than a bug.

A SIGBUS would require a read inside `capacity_slots` but outside the file, which the `FileSizeInconsistent` check at open rules out: the file is exactly `4096 + capacity × 1600` bytes or the shard does not start. **There is no SIGBUS handler** — nothing installs one, and nothing needs to.

**Response.** The panic aborts the shard's task with a message naming the index.

**Operator action.** This is a bug; report it with the panic message.

## 16. Snapshot file corruption

**Failure mode.** Snapshot files become corrupted — a bit flip on archival storage, a bad copy to another host.

**Detection.** At **restore** time, and only then: every file listed in `manifest.json` is re-hashed with BLAKE3 and checked against its recorded size and digest. Taking a snapshot records digests without re-reading to verify them, and there is no periodic verification sweep ([`06_snapshots.md`](06_snapshots.md) §11).

**Response.** Restore refuses, naming the file and the mismatch, and **the data directory is not touched.** Verification is deliberately the first step, before any placement. The operator uses a different bundle.

Two things the manifest does not cover: the `hnsw.*` triple, excluded because restore rebuilds the index rather than trusting it, and a bundle with **no manifest at all** — which is what an interrupted snapshot leaves, and which the same step rejects.

**Implication.** Keep multiple bundles, in more than one place. A bundle's integrity is unknown until someone restores it; if that matters, restore one into a scratch data directory on a schedule.

## 17. A kernel upgrade changes fdatasync behaviour

**Failure mode.** A kernel upgrade regresses `fdatasync` — it returns before the data is durable, or an io_uring `fdatasync` completion no longer means what it meant.

**Detection.** None automatic. Brain's entire durability claim rests on that completion meaning the data is on stable storage; there is no independent check, and there could not usefully be one.

**Response.** None automatic. Brain trusts the kernel's documented semantics.

**Implication.** Test kernel upgrades on staging before production. The surface is `BufferedFile::write_at` and `BufferedFile::fdatasync` through io_uring — not `pwritev2(RWF_DSYNC)`, which Brain does not use ([`02_wal.md`](02_wal.md) §2 under Durability).
