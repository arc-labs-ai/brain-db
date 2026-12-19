# 08.06 Snapshots

A **snapshot** is a point-in-time, self-consistent backup of a shard. Snapshots can be used for:

- Disaster recovery.
- Cloning a shard for analysis.
- Transfer to a node serving the same store identity.
- Long-term archival.

This file specifies the snapshot mechanism.

## 1. The mechanism: filesystem reflinks

Brain's snapshots are built on filesystem-level **reflinks** — a copy operation that shares underlying disk blocks via copy-on-write semantics.

Reflinks let Brain snapshot a multi-gigabyte arena in milliseconds, without consuming additional disk space until the original or the snapshot is modified.

Supported filesystems:

- **btrfs** — reflinks are intrinsic and always available.
- **xfs** — reflinks are available with `mkfs.xfs -m reflink=1`. (xfs without `-m reflink=1` does not support reflinks.)
- **ext4** — does **not** support reflinks. Operators on ext4 must use full-copy snapshots, which are slower.
- **zfs** — has its own snapshot mechanism (zfs snapshot); Brain doesn't drive it directly.

The reflink ioctl is `FICLONE`, whose number Brain encodes directly (`0x4004_9409`) rather than taking a crate dependency; it is stable in the kernel UAPI ([`include/uapi/linux/fs.h`](https://github.com/torvalds/linux/blob/master/include/uapi/linux/fs.h)) across the architectures Brain targets. `FICLONERANGE` is not used — every clone is whole-file.

Every clone goes through one helper, `reflink_or_copy`, which creates (truncating) the destination, attempts `FICLONE`, and on failure falls back to `std::fs::copy`. The fallback is not an error path: on ext4 it is the normal path, and the snapshot completes either way.

## 2. The snapshot procedure

A snapshot is created by `POST /v1/snapshots[?shard=N]` on the admin plane. The operation:

1. **Checkpoint.** Run the checkpoint sequence inline: append `CHECKPOINT_BEGIN` and sample the WAL tail as `target_lsn_hint`, `msync` the arena, then append `CHECKPOINT_END` carrying `min(durable watermark, target_lsn_hint)`. Writes are neither drained nor paused.
2. **Copy.** `reflink_or_copy` `arena.bin`, then `metadata.redb`, then `shard.uuid` (best-effort), then every WAL segment whose `starting_lsn <= target_lsn_hint`. The arena copy is taken straight after step 1's `msync_all`, so its on-disk image matches the checkpoint; the metadata copy is taken with a read transaction held and released first.
3. **Dump the memory HNSW.** `SharedHnsw::save_snapshot` writes the `hnsw.graph` / `hnsw.data` / `hnsw.brain` triple into the same directory, stamped with the shard UUID and the metadata store's current `durable_lsn`.
4. **Manifest.** Hash `arena.bin`, `metadata.redb` and each copied WAL segment with BLAKE3, and write `manifest.json` carrying those digests, the as-of LSN, the checkpoint id, the shard UUID and the wall-clock instant.

**The HNSW triple is deliberately excluded from the manifest's digests.** It is rebuildable derived state, never trusted from the bundle: restore verifies the files it will place and rebuilds the index rather than loading an unverified graph.

**Nothing is verified after the write.** Step 4 computes each digest from the file it has just created and records it; it does not re-read and compare. Verification happens at **restore** (§5), which is where a wrong byte would actually do damage.

Snapshot IDs are assigned from the highest numerically-named directory already under the snapshots root. A read error there is treated as "no snapshots", which can delay an id but never reuses one, so a transient `stat` failure cannot overwrite a prior bundle.

The shard's core is occupied for the duration — the arena `msync` and the copies are synchronous — but no write is rejected or made to wait on a drain. On NVMe the checkpoint portion is typically 10–50 ms.

## 3. Snapshot files

A snapshot is a directory:

```
snapshots/
└── 00000000000000000007/
    ├── manifest.json
    ├── arena.bin             # reflink of arena.bin
    ├── metadata.redb         # reflink of metadata.redb
    ├── shard.uuid            # so the bundle is self-describing
    ├── hnsw.*                # memory HNSW graph + data + wrapper
    └── wal/
        ├── 0000000005.wal    # Every segment whose starting_lsn <= the snapshot LSN
        ├── 0000000006.wal
        └── ...
```

`shard.uuid` is copied best-effort — the manifest's `shard_uuid` is the authoritative identity, so a missing uuid file does not fail the snapshot. It is there so a restore onto a freshly-laid-out data directory lands the identity file too.

A snapshot is **per shard**, and that is the whole of what it covers. Two
pieces of durable state sit at the data-directory root instead, shared by
every shard, and neither is reflinked here:

| File | In a snapshot? |
|---|---|
| `llm_credentials.redb` | **No.** Tenant LLM provider keys, sealed. A DR backup must pick it up explicitly — see [`../18_failure_recovery/06_disaster_recovery.md`](../18_failure_recovery/06_disaster_recovery.md) §3a. |
| `llm_credential_kek` | **No, deliberately.** Shipping the sealing key beside the rows it seals would make the copy plaintext-equivalent. |

The directory name is the snapshot ID, zero-padded to 20 digits. The timestamp lives in the manifest, not the name, so the lexical order of the directories is the numeric order of the IDs. The manifest:

```json
{
    "snapshot_lsn": 1234567,
    "checkpoint_id": 7,
    "shard_uuid": "<32 lowercase hex chars>",
    "taken_at_unix_nanos": 1705321800000000000,
    "files": {
        "arena.bin":          { "size": 69632, "blake3": "<64 hex>" },
        "metadata.redb":      { "size": 8388608, "blake3": "<64 hex>" },
        "wal/0000000005.wal": { "size": 4096,    "blake3": "<64 hex>" }
    }
}
```

Five fields, and no more. `checkpoint_id` doubles as the directory-name id, so there is no separate `snapshot_id`. `taken_at_unix_nanos` is an integer, not an ISO string. `files` keys are paths **relative to the snapshot directory**, and `blake3` is the lowercase hex of the full 32-byte digest.

`snapshot_lsn` is the **WAL tail sampled at `CHECKPOINT_BEGIN`** — the same `target_lsn_hint` that chose which segments to copy — not the clamped watermark that `CHECKPOINT_END` carries. The two can differ when a write is WAL-durable but not yet committed in redb. That is consistent, not a discrepancy: the manifest's LSN bounds the *bytes in the bundle*, while recovery replays from the checkpoint's `durable_lsn`, which sits at or below it. A record between the two is in the bundle's WAL and gets replayed, which is exactly what §14 requires.

## 4. Snapshot consistency

The snapshot is a consistent point-in-time view because:

- The checkpoint's `durable_lsn` is the shard's contiguous committed prefix, so every record at or below it is genuinely in metadata and every record above it is replayed on restore. In-flight writes are therefore safe to ignore rather than drain: whichever side of the line they fall on, the restore is correct.
- Each clone captures its file at a point in time — a `FICLONE` atomically, a full copy as a read of the file as it then stands.

A restored bundle brings the shard to the checkpoint's `durable_lsn`, by replaying the bundled WAL. The manifest's `snapshot_lsn` bounds which bytes are in the bundle and sits at or above that point (§3).

## 5. Restore procedure

Restore has an admin route: `POST /v1/snapshots/{id}/restore?shard=N`, with a body of `{"confirm": true}`. Anything else is a `400` — the operation overwrites the shard's `arena.bin`, `metadata.redb` and `wal/`, so it will not run on an empty body.

The route works by **placing files and then letting normal recovery run.** It never hot-swaps a live shard's mapping or open redb file, which means the target shard must be **offline** for the placement:

1. **Verify, always.** The bundle's `shard_uuid` must equal the target shard's — a snapshot restores only onto the shard it came from — and every file listed in `manifest.json` must match its recorded size and BLAKE3. Verification touches nothing in the data directory, so a corrupt or foreign bundle is rejected before anything is overwritten.
2. **Place**, only when the shard is confirmed not serving. While it is live the route answers `409 Conflict` with the offline-restore instruction, so a bundle is never swapped out from under a running mapping.
3. **Recover.** The next shard spawn replays the bundled WAL and restores or rebuilds the HNSW from the restored redb vectors. Arena header validation requires dimension 1024 and stride 64, the arena type magic, matching checksum and shard UUID, and exact file size.

The one error that can leave the data directory inconsistent is a failure *during* placement; it is reported distinctly, and the shard must not be re-spawned until the directory is repaired. Every other failure is pre-swap.

Doing it by hand is the same shape: stop the shard, move the existing files aside, copy the bundle's in, start the shard. The route exists so the verification is not the operator's job to remember.

If the snapshot is older than the data the operator wants back, newer WAL records captured separately can be applied on top (point-in-time recovery, § 9).

## 6. Snapshot retention

Operators decide how many snapshots to keep, and they decide it by hand. Brain offers:

- `GET /v1/snapshots` — list all snapshots with their metadata, fanned out across shards.
- `POST /v1/snapshots[?shard=N]` — take one.
- `POST /v1/snapshots/{id}/restore?shard=N` — restore one (§5).
- `DELETE /v1/snapshots/{id}[?shard=N]` — remove one.

**There is no automatic retention policy.** No "keep last N", no age-based expiry, and no configuration key for either. Snapshots accumulate under `snapshots/` until an operator deletes them, and at an hourly cadence ([`05_checkpointing.md`](05_checkpointing.md) §4) that is a bundle per shard per hour — each one at least an `arena.bin` and a `metadata.redb`, sharing blocks on a reflink filesystem and not sharing them on ext4. Budgeting the disk and pruning is the operator's job.

Snapshot ids never repeat: the next id is one past the highest numerically-named directory already present, and a read error on that directory is treated as "no snapshots", which can delay an id but never reuse one. That matters because `reflink_or_copy` truncates its destination, so a reused id would destroy a valid backup.

Old snapshots can be moved to colder storage for archival. Brain doesn't manage that either.

## 7. Cross-host restore

The snapshot files are self-contained — including `shard.uuid`, which is copied best-effort precisely so a restore onto a freshly-laid-out data directory lands the identity file too. The bundle can be moved to a different host:

1. Take the snapshot on host A.
2. Copy the snapshot directory to host B.
3. On host B, place the bundle's files into the shard's data directory.
4. Start Brain on host B; recovery completes the restore.

The manifest's `shard_uuid` must match the destination shard's UUID, and the restore path enforces it. **This is a restore of the same shard, not a way to create a new one**: there is no re-identification step and no snapshot-based provisioning path. Brain is a single-node server, so "cross-host" here means moving a shard's data, not cloning it into a cluster ([`01_arena.md`](01_arena.md) §11 under Growth).

`manifest.json`'s `shard_uuid` is the authoritative identity; a missing `shard.uuid` file does not fail the snapshot.

## 8. Snapshot performance

**No snapshot has been timed.** The cost decomposes into four parts, three of which scale with the data:

- **The checkpoint**, including the arena `msync` of every dirty page. Constant in memory count, proportional to pages dirtied since the last `msync`.
- **The clones.** On a reflink filesystem, effectively O(1) per file. On ext4, a full byte copy of `arena.bin` plus `metadata.redb` plus every WAL segment at or below the as-of LSN.
- **The HNSW dump**, proportional to the graph's size.
- **The BLAKE3 hashing** of `arena.bin`, `metadata.redb` and each WAL segment, which is a full read of each regardless of whether the copy was a reflink. This is the part a reflink does *not* make cheap, and on a large arena it is likely to dominate.

No write is rejected or drained in that window; the cost shows up as the shard's core being busy, not as a closed door.

Brain recommends btrfs or xfs with reflinks enabled for production: it removes the copy, though not the hashing.

## 9. Point-in-time recovery

A snapshot at LSN X plus WAL records LSN X+1 to Y can recover to any LSN in the range [X, Y].

Brain doesn't directly implement point-in-time recovery, but provides the building blocks:

1. Operator restores a snapshot at LSN X.
2. Operator applies additional WAL records (from a backed-up WAL stream) up to the desired LSN Y.
3. The shard is now at LSN Y.

Step 2 requires the WAL records to be available somewhere — either retained in Brain (subject to retention policy) or backed up externally.

For external WAL backup, the SUBSCRIBE feature is the natural mechanism: a long-running consumer copies WAL records to external storage as they're produced.

## 10. Snapshot atomicity guarantee

The reflink ioctls are per-file atomic. A snapshot of multiple files (arena, metadata, WAL segments) is therefore *not* a single atomic operation — there's a brief window during the snapshot where, e.g., the arena has been reflinked but the metadata hasn't.

Brain handles this by:

- Fixing the bundle's as-of LSN *before* any copy, at `CHECKPOINT_END`. Every file is then read against a line already drawn, so a write that lands mid-sequence cannot move it.
- Reflinking files in a specific order: `arena.bin` first (immediately after the checkpoint's `msync_all`, so its image matches `durable_lsn`), then `metadata.redb` under a held-then-released read transaction, then `shard.uuid`, then the WAL tail — every segment whose `starting_lsn <= ` the sampled tail, so the bundle always carries the segment containing the as-of LSN and all earlier ones.
- Writing `manifest.json` **last**, after every file it describes. A bundle without a manifest is not restorable, and a bundle with one has every file it names.

Writes continuing during the sequence are harmless. Anything they commit above the as-of LSN is replayed on restore from the copied WAL; anything at or below it was already committed when the watermark was read.

If Brain crashes mid-snapshot, the partial directory **stays on disk.** Nothing detects it at startup and nothing discards it: the next snapshot takes the next id and leaves the partial one alone, and `GET /v1/snapshots` lists any numerically-named directory it finds. What keeps a partial bundle from being restored is the manifest: it is written last, so an interrupted snapshot has none and the restore path refuses at step 1 with an unreadable-manifest error, before touching the data directory. Cleaning the directory up is the operator's job (`DELETE /v1/snapshots/{id}`).

## 11. Snapshot integrity

Each snapshot's manifest carries a size and a BLAKE3 digest for `arena.bin`, `metadata.redb` and every copied WAL segment. The HNSW triple is excluded by design (§2).

**Verification happens at restore, not after the snapshot.** Taking one computes each digest from the file just written and records it; it does not re-read and compare. Restoring one re-hashes every listed file and refuses the bundle on any mismatch, before overwriting anything (§5).

That placement is the useful one: what the digests protect against is restoring damaged bytes, and the damage a bundle is exposed to — bit rot on archival storage, a bad copy to another host, a filesystem bug — accumulates between the two moments, not before the first. The cost is that a bundle silently corrupted at creation is not discovered until someone needs it.

There is no periodic verification sweep and no "snapshot marked invalid" state. An operator who wants assurance re-hashes the bundle themselves, or restores it into a scratch data directory.

## 12. Encrypted snapshots

For deployments with encryption requirements, Brain doesn't directly implement snapshot encryption — that's a filesystem or volume-level concern. Operators use:

- LUKS encryption on the underlying block device.
- Filesystem-level encryption (ext4 with fscrypt, btrfs with encryption, ZFS native).
- Per-snapshot post-processing with `gpg` or similar.

Brain's snapshots are byte-for-byte the same regardless of encryption, because encryption happens below the filesystem.

## 13. Failure modes

### 13.1 Reflink not supported

If the underlying filesystem doesn't support reflinks (e.g. ext4), the snapshot operation falls back to full-copy. The copy behaviour is correct either way; only the cost differs. Operators should consider btrfs or xfs.

**The warning is latched per `errno`, not emitted per file.** On a filesystem with no reflink support the `FICLONE` ioctl can never succeed, so warning on each call emits the same unactionable line for every file of every snapshot, forever — an hourly snapshot of four files is ~96 `WARN` lines a day whose only effect is to teach operators that `WARN` on this service means nothing.

Latching on `errno` rather than on a plain "already warned" flag matters, because the two failures are different problems:

| `errno` | Meaning | Operator action |
|---|---|---|
| `EOPNOTSUPP` | the filesystem has no reflinks at all | expected on ext4; switch filesystem, or accept full copies |
| `EXDEV` | source and destination are on different mounts | a real misconfiguration — the snapshot target should be on the same filesystem |

A single flag would hide whichever arrived second, and `EXDEV` is the one worth seeing.

**The create response does not say which happened.** `POST /v1/snapshots` answers `{"id":N,"shard":M}` and nothing more. A `used_reflink` field exists on the wire type for the operation, and the server does not populate it — so an operator infers the filesystem's behaviour from the first warn line per `errno`, or from the bundle's disk usage.

### 13.2 Disk full during reflink

A reflink itself doesn't consume disk space. But if the snapshot manifest write fails (out of space), the snapshot is incomplete and discarded.

### 13.3 Concurrent admin operations

Two `POST /v1/snapshots` calls cannot run concurrently on the same shard. The shard's receive loop handles the snapshot request inline rather than detaching it, so a second one waits in the channel until the first returns.

A snapshot runs concurrently with normal user operations. Writes already in flight when the snapshot starts keep going, and each one's inclusion is decided by the durable watermark the snapshot reads, not by timing.

## 14. Snapshots are live

Snapshots take no drain and impose no write stall:

1. The metadata store is reflinked after a read transaction has flushed in-memory state to disk — redb's read transactions are snapshot-isolated, so a copy taken while one is alive is a consistent point-in-time image.
2. The WAL segments are captured at their current state, including the active segment with its current write offset.
3. The arena is reflinked immediately after the checkpoint sequence's `msync_all`, so the on-disk image is consistent with the checkpoint's `durable_lsn`.
4. The checkpoint's `durable_lsn` — the point a restore recovers to — is `min(the shard's durable watermark, the WAL tail sampled at CHECKPOINT_BEGIN)`.

Step 4 is what removes the need for a drain. A write that is WAL-durable but not yet committed in redb sits strictly above that LSN, so restoring this snapshot replays it rather than skipping it. Partial writes in the active WAL segment need no special handling for the same reason: they are above it, and recovery truncates at the durability hole ([`04_recovery.md`](04_recovery.md) §10.3).

Where the filesystem supports it, every copy is a reflink sharing blocks copy-on-write; otherwise each falls back to a full byte copy. The BLAKE3 hashing that follows is a full read either way (§8).

---

*Continue to [`07_failure_modes.md`](07_failure_modes.md) for storage failure modes.*
