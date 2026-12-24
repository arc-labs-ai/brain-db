# 08.06 Backup Bundles

A **backup bundle** is a restorable copy of one shard's durable state: every store, key file, catalog and vector
segment the shard needs to serve its spaces, plus the WAL that brings them to one consistent point. Restoring a bundle
alone, into an empty shard directory on a deployment holding the same key material, brings back every space it held.

A bundle is distinct from a **replay checkpoint** ([`05_checkpointing.md`](05_checkpointing.md)), which makes the
stores durable and records a WAL position but copies nothing. A bundle opens with a replay checkpoint; replay
checkpoints run far more often and never produce a bundle.

The admin and worker surfaces still call a bundle a "snapshot" (`POST /v1/snapshots`, `SnapshotWorker`,
`snapshots/`); the words name the same thing.

## 1. Copying files: reflinks

Every file is cloned through `reflink_or_copy`: the `FICLONE` ioctl (`0x4004_9409`, stable in the kernel UAPI
[`include/uapi/linux/fs.h`](https://github.com/torvalds/linux/blob/master/include/uapi/linux/fs.h)), falling back to a
byte copy where the filesystem has no reflinks (ext4). btrfs and xfs with `reflink=1` share blocks copy-on-write and
clone a file in near-constant time. The first fallback per `errno` logs one `WARN` (`EOPNOTSUPP`: the filesystem has
no reflinks; `EXDEV`: source and destination on different mounts).

## 2. The procedure

`SnapshotSource::take_snapshot` (`crates/brain-server/src/shard/adapters.rs`):

1. **Replay checkpoint.** Run the procedure of [`05_checkpointing.md`](05_checkpointing.md) §3. Its `durable_lsn` is
   the bundle's `snapshot_lsn`; its id is the bundle id.
2. **Bundle exclusion.** Take the shard's bundle exclusion and hold it until step 6 ends. No replay checkpoint
   completes meanwhile, so the durable point recorded in the shard metadata store and the set of WAL segments
   retention may retire stay fixed for the whole capture.
3. **Capture**, on the blocking pool, into `snapshots/<id>.tmp/`, every file at its path relative to the shard root.
   Each artifact is captured after every artifact that refers to it (§4):
   1. every generation records store (`ns/<ns>/spaces/<space>/generations/<gen>/records.redb`);
   2. every WAL segment present — the whole tail, not cut at the checkpoint;
   3. every other file under the shard root, except the snapshots root, every `derived/` directory, every `.staging/`
      directory and the layout's derived and cache files (`entity.hnsw`, `statement.hnsw`, `llm_cache.redb`,
      `aids.cache`).
4. **Completeness.** The staged bundle is checked by the same rule restore applies (§5): every catalog namespace's
   control store, and for every active placement in it the generation's `space.json` and `records.redb`, must be
   present. A space created during the capture fails the check; the bundle fails, its staging directory is removed
   and the next cycle retries. An incomplete bundle is never published.
5. **Derived snapshots.** The memory HNSW and the derived HNSW indexes are dumped into the same directory. They are
   caches over the captured rows, outside the manifest; a restore rebuilds them when their currency proof fails.
6. **Publish.** Hash every captured file with BLAKE3 into `manifest.json`; fsync every file and directory, write and
   fsync the manifest, rename `<id>.tmp` to `<id>` and fsync the snapshots root. A crash at any point leaves either no
   bundle or a complete one; boot removes interrupted staging directories.

## 3. Layout

```
snapshots/
└── 00000000000000000007/
    ├── manifest.json
    ├── shard.uuid
    ├── arena.bin
    ├── metadata.redb                      # shard registry, checkpoints table
    ├── namespaces.catalog
    ├── wal/0000000005.wal …
    ├── ns/<uuid>/metadata.redb            # namespace control store, space placements
    ├── ns/<uuid>/keystore/…               # namespace key custody
    ├── ns/<uuid>/llm_credentials.redb     # sealed provider keys, when present
    ├── ns/<uuid>/spaces/<space>/tip, vectors/…
    ├── ns/<uuid>/spaces/<space>/generations/<gen>/space.json, records.redb, tip, vectors/…
    └── hnsw.*, entity_hnsw.*, …           # derived snapshots, not in the manifest
```

The deployment key-encryption key and the destruction-log replica are outside the shard directory and never in a
bundle: a copy that carried the key would be plaintext-equivalent, and the destruction log must not be removable by
the party it is a proof against. A restore onto another host needs the deployment's key material in place.

The manifest:

```json
{
    "snapshot_lsn": 1234567,
    "checkpoint_id": 7,
    "shard_uuid": "<32 lowercase hex>",
    "taken_at_unix_nanos": 1705321800000000000,
    "files": { "<relative path>": { "size": 4096, "blake3": "<64 hex>" } },
    "memory_graph_present": true
}
```

`snapshot_lsn` is the opening checkpoint's `durable_lsn`: recovery resumes replay above it. The bundled WAL may hold
later records, captured after the stores, and recovery replays them too.

## 4. Consistency: one crash-consistent cut

A restored bundle must be a state a crash of the shard could have left, so that recovery is exactly crash recovery.
That holds when every file is a consistent image of itself and every reference between files is satisfied:

- **Each file is a consistent image.** A store the shard writes in place — the shard metadata store, each namespace
  control store, each generation records store — is copied while no commit can land in it: an open store is copied
  under its write slot; a closed store is copied and then confirmed still closed (a store opened during the copy is
  copied again under its write slot). The WAL is append-only, and a torn final record in the active segment is what a
  crash leaves; recovery truncates it ([`04_recovery.md`](04_recovery.md) §10.3). Vector segments are append-only
  and published through their tip.
- **References point backwards in capture order.** A generation store holds effects of WAL records, so the WAL is
  captured after the stores and holds every record they reflect; no store holds an LSN the bundled WAL lacks, which
  matters because some rows carry the LSN that last applied them. WAL records name space placements, keys and vector
  frames, so those are captured after the WAL. The shard's durable point cannot move during the capture (§2 step 2),
  so the WAL captured covers everything above it.
- **The one forward reference is checked.** A placement names its generation's files. A space created after its
  namespace's generations were captured would be named by a placement the bundle holds while its records store is
  absent; step 4 refuses such a bundle.

The cost: a copy holds one store's write slot at a time, for that store's clone. On a reflink filesystem that is the
ioctl; on a byte-copy filesystem it is proportional to the store's size, and that store's writes wait for it. Replay
checkpoints wait for the whole capture.

## 5. Restore

`restore::restore_snapshot(bundle, shard_root, shard_uuid)` (admin route `POST /v1/snapshots/{id}/restore?shard=N`
with `{"confirm": true}`) places files and lets normal recovery run; it never touches a live shard's open files. The
admin route verifies always and places only when the shard is not serving (`409` otherwise).

1. **Verify.** The manifest's `shard_uuid` must equal the target's; every manifest path must be relative with normal
   components only; every file must match its size and BLAKE3.
2. **Completeness.** The manifest must list `shard.uuid`, `metadata.redb`, `arena.bin` and at least one WAL segment;
   `namespaces.catalog` when it lists anything under `ns/`; each catalog namespace's control store; and for each
   active placement in it the generation's `space.json` and `records.redb`. The bundled control stores are read
   without writing to the bundle. A bundle missing any of them is refused (`Incomplete`, naming the file) before the
   target is touched.
3. **Place.** Every entry of the shard root except the snapshots root is removed — the durable tree is replaced whole,
   and derived indexes are rebuilt from the restored rows — then every manifest file is cloned to its relative path
   and fsynced, followed by every directory placed into and the shard root. The target may be an empty or missing
   directory.
4. **Recover.** The next spawn replays the bundled WAL above `snapshot_lsn` and rebuilds the derived indexes.

A failure during step 3 leaves the shard root partially replaced and is reported as such (`Place`); the shard must
not spawn until the restore is re-run. Every other failure is before any change.

## 6. Cadence and retention

`SnapshotWorker` takes a bundle every `[workers] snapshot_interval_sec` (default 3 600 s, set in the shipped
configurations). It skips its first tick and any cycle whose memory index is empty. After each bundle it applies
`RetentionPolicy`: keep at most 7 bundles and none older than 30 days, never deleting the newest one. Since replay
checkpoints never take a bundle slot, the retained history spans about 7 bundle intervals however busy the shard is.

Operators also take, list, restore and delete bundles through `POST /v1/snapshots[?shard=N]`, `GET /v1/snapshots`,
`POST /v1/snapshots/{id}/restore?shard=N` and `DELETE /v1/snapshots/{id}[?shard=N]`. Bundle ids never repeat: they are
allocated past the highest bundle directory, the persisted bundle-id high-water mark and the highest checkpoint id.

## 7. Cost

No bundle has been timed. The cost is the opening checkpoint, the clones (near-constant per file with reflinks, a
full copy of the shard's durable files without), the derived dumps, and BLAKE3 over every captured file — a full read
of each whether or not the copy was a reflink.

## 8. Integrity

Verification happens at restore. Taking a bundle hashes each file it just wrote and does not re-read it; restore
re-hashes every listed file and refuses on any mismatch before changing anything. There is no periodic sweep; an
operator who wants assurance restores into a scratch directory.

## 9. Point-in-time recovery

A bundle plus WAL captured elsewhere (for example by a SUBSCRIBE consumer) can be carried forward by replaying that
WAL after the restore. Brain provides the pieces, not the procedure.

---

*Continue to [`07_failure_modes.md`](07_failure_modes.md) for storage failure modes.*
