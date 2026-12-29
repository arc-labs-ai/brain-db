# 08.06 Backup Bundles

A **backup bundle** is a restorable copy of one shard's durable state: every store, key file, catalog and vector
segment the shard needs to serve its spaces, plus the WAL that brings them to one consistent point. Restoring a bundle
alone, into an empty shard directory on a deployment holding the same key material, brings back every space it held.

A bundle is distinct from a **replay checkpoint** ([`05_checkpointing.md`](05_checkpointing.md)), which makes the
stores durable and records a WAL position but copies nothing. A bundle opens with a replay checkpoint; replay
checkpoints run far more often and never produce a bundle.

The admin and worker surfaces still call a bundle a "snapshot" (`POST /v1/snapshots`, `SnapshotWorker`,
`snapshots/`); the words name the same thing.

## 1. Copying files

An in-place redb store is imaged at one boundary in its file writes. A supported filesystem can
clone it with `FICLONE`. Otherwise, the writer preserves the original bytes of a block before its
first overwrite and the blocking copier fills in the untouched blocks, releasing the lock between
blocks. The arena uses the same block image. Other files are cloned or copied through
`reflink_or_copy`.

## 2. The procedure

`SnapshotSource::take_snapshot` (`crates/brain-server/src/shard/adapters.rs`):

1. **Replay checkpoint.** Run the procedure of [`05_checkpointing.md`](05_checkpointing.md) §3.
   Its id is the bundle id.
2. **Recovery point.** Acquire the shard's bundle exclusion, read the live durable point `P`,
   and pin WAL retention at `P`. Stage the shard's `metadata.redb` on the blocking pool and begin
   the arena image on the shard reactor. Release the exclusion so replay checkpoints can proceed.
3. **Capture.** Use the blocking pool to stage the remaining durable files in
   `snapshots/<id>.tmp/` at their shard-relative paths:
   1. every generation records store (`ns/<ns>/spaces/<space>/generations/<gen>/records.redb`);
   2. the WAL tail covering replay above `P`;
   3. the remaining files allowed by the layout's capture policy, including namespace control
      stores, the catalog, key custody, and vector tips and segments.
   Complete the arena image before verifying the staging directory.
4. **Completeness.** The staged bundle is checked by the same rule restore applies (§5): every catalog namespace's
   control store, and for every active placement in it the generation's `space.json` and `records.redb`, must be
   present. Every catalog namespace must also be registered in the captured shard metadata.
   A namespace or generation created during capture can fail these checks. A failed capture is discarded.
5. **Derived snapshots.** The memory HNSW and the derived HNSW indexes are dumped into the same directory. They are
   caches over the captured rows, outside the manifest. They are labelled with `P`. Restore rebuilds
   indexes whose currency proof fails.
6. **Publish.** Hash every captured file with BLAKE3 into `manifest.json`; fsync every file and directory, write and
   fsync the manifest, rename `<id>.tmp` to `<id>` and fsync the snapshots root. A crash at any point leaves either no
   bundle or a complete one. Boot removes interrupted staging directories. The detached task owns the WAL pin through capture and publication, including if the caller cancels.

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

`snapshot_lsn` is the durable point in the bundle's shard metadata image. Recovery resumes replay
above it. The WAL captured after the generation stores can include later records, which recovery
replays as well.

## 4. Consistency: one crash-consistent cut

A restored bundle must be a state a crash of the shard could have left, so that recovery is exactly crash recovery.
That holds when every file is a consistent image of itself and every reference between files is satisfied:

- The shard metadata image records `P`. The checkpoint that recorded `P` persisted every
  generation store before advancing the durable point. Each generation image is captured after
  the shard metadata image and includes at least that prefix.
- The WAL is captured after the generation images. Retention preserves replay from `P` while
  the live durable point can advance. Restore replays `(P, tail]` using the same idempotent
  application as crash recovery. A torn final record in the active segment is handled by normal
  WAL recovery ([`04_recovery.md`](04_recovery.md) §10.3).
- The staged inventory must contain the control and generation files referenced by the catalog
  and active placements. The staged catalog must agree with the captured shard registry.
- The arena captures its header, slots and file extent at one reactor mutation boundary. Growth
  and later slot writes leave that image intact.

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
