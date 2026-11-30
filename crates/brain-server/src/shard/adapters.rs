//! Background-worker source adapters wired to per-shard state.
//!
//! There are three pluggable "source" traits with `Disabled*` defaults:
//!
//! - `WalRetentionSource`: tells `WalRetentionWorker` which segments
//!   are past `durable_lsn` and removes them.
//! - `SnapshotSource`: backs `SnapshotWorker`'s take / list / delete.
//! - `CacheEvictionSource`: always `DisabledCacheEvictionSource`. The
//!   shard's embedder is a `CachingDispatcher`, but no adapter exposes
//!   its cache to the worker, so `EmbedderCacheEvict` evicts nothing
//!   and `[workers] embedder_cache_eviction_interval_sec` only changes
//!   how often that no-op ticks.
//!
//! Every worker is registered against the per-shard scheduler with the
//! `Disabled*` defaults; real adapters are plugged in for the first
//! two. The third — cache eviction — stays disabled and is
//! constructed at the call-site (no adapter struct here).
//!
//! All adapters are `!Send + !Sync` by construction (they hold
//! `Rc<RefCell<…>>` references into per-shard state). Their trait
//! contracts dropped `Send + Sync` to match.

#![cfg(target_os = "linux")]
// `ShardSnapshotSource::take_snapshot` holds immutable `borrow()` on
// `self.wal` across two `Wal::append(...).await` points. The single-
// threaded Glommio executor + the discipline that `borrow_mut` only
// runs at shutdown (after the scheduler drains) means a runtime panic
// is structurally impossible. See shard.rs's module-level note for
// the full rationale.
#![allow(clippy::await_holding_refcell_ref)]

use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::{SlotIndex, SlotVersion};
use brain_index::{SpaceVectorSource, VECTOR_DIM};
use brain_ops::RedbCommittedWatermark;
use brain_planner::SharedMetadataDb;
use brain_storage::arena::ArenaFile;
use brain_storage::wal::payload::{CheckpointBeginPayload, CheckpointEndPayload, WalPayload};
use brain_storage::wal::reader::WalReader;
use brain_storage::wal::record::{Lsn, WalRecord};
use brain_storage::wal::CheckpointFuture as WalCheckpointFuture;
use brain_storage::wal::Wal;
use brain_workers::snapshot::{
    DeleteFuture as SnapshotDeleteFuture, ListFuture as SnapshotListFuture, SnapshotDesc,
    SnapshotId, SnapshotSource, SnapshotSourceError, TakeFuture,
};
use brain_workers::wal_retention::{
    CheckpointDesc, CheckpointFuture, DeleteFuture as WalDeleteFuture, SegmentDesc,
    SegmentListFuture, WalRetentionSource, WalRetentionSourceError,
};

use crate::shard::snapshot_manifest::{blake3_hex, FileDigest, SnapshotManifest, MANIFEST_FILE};

// ---------------------------------------------------------------------------
// ArenaSpaceVectorSource — the shard read path's presence marker.
// ---------------------------------------------------------------------------

/// The shard read path's PRESENCE marker. It holds no vector and returns
/// none.
///
/// The arena holds no embedding. Recovery stopped copying one into the
/// mapping — a WAL record's embedding is sealed, and the arena is an mmap
/// inside the snapshot set, so a decrypted copy there would put a plaintext
/// payload in every Active space's snapshot. A slot carries occupancy, a
/// slot version, an embedding-model fingerprint and timestamps, and nothing
/// a reader could return.
///
/// What this type is still FOR: the semantic retriever reads
/// `arena.is_some()` to decide that the shard read path is active, which is
/// what admits the single-space brute-force lane. Every vector that lane
/// scores comes from the sealed by-id row, which is the embedding's only
/// durable home.
///
/// It takes the shared arena handle and drops it, so the shard's wiring is
/// unchanged and nothing holds a borrow across an `.await`.
pub(crate) struct ArenaSpaceVectorSource;

impl ArenaSpaceVectorSource {
    pub(crate) fn new(_arena: Rc<RefCell<ArenaFile>>) -> Self {
        Self
    }
}

impl SpaceVectorSource for ArenaSpaceVectorSource {
    /// Always `None`: the arena carries no embedding.
    ///
    /// Returning `None` rather than the slot's zeroed bytes is the whole
    /// point. A zero vector scores against every cue, so handing one back
    /// would put a silent wrong answer on the brute-force lane where an
    /// honest absence belongs.
    fn vector_at(
        &self,
        _slot: SlotIndex,
        _expected_version: SlotVersion,
    ) -> Option<[f32; VECTOR_DIM]> {
        None
    }
}

// ---------------------------------------------------------------------------
// WalRetentionSource — list & delete on-disk segments past durable_lsn.
// ---------------------------------------------------------------------------

/// Backs `WalRetentionWorker` against the shard's on-disk WAL
/// directory.
///
/// `current_checkpoint` reads `MetadataDb::durable_lsn` (cheap,
/// in-memory after open). `list_segments` opens a fresh `WalReader`
/// to enumerate headers (a directory walk + 4 KB header read per
/// segment). `delete_segment` is `std::fs::remove_file` — the worker
/// is expected to call it only with segment ids strictly below the
/// active segment.
pub(crate) struct WalDirRetentionSource {
    wal_dir: PathBuf,
    shard_uuid: [u8; 16],
    metadata: SharedMetadataDb,
    /// Where each namespace's pending replay is recorded (§4b). A segment
    /// holding a deferred record is never retired, whatever the checkpoint.
    stores: Option<brain_planner::executor::context::NamespaceStores>,
}

impl WalDirRetentionSource {
    pub(crate) fn new(wal_dir: PathBuf, shard_uuid: [u8; 16], metadata: SharedMetadataDb) -> Self {
        Self {
            wal_dir,
            shard_uuid,
            metadata,
            stores: None,
        }
    }

    /// Cap retirement below every space's pending-replay LSN.
    #[must_use]
    pub(crate) fn with_replay_pending(
        mut self,
        stores: brain_planner::executor::context::NamespaceStores,
    ) -> Self {
        self.stores = Some(stores);
        self
    }

    /// The highest LSN retention may retire through: the checkpoint, held
    /// below the first record any deferred space still needs.
    fn retirement_floor(&self) -> u64 {
        let durable = brain_storage::recovery::MetadataSink::durable_lsn(self.metadata.as_ref());
        let pending = self
            .stores
            .as_ref()
            .and_then(|stores| crate::shard::replay_pending(stores).into_values().min());
        retirement_floor(durable, pending)
    }

    fn segment_path(&self, segment_seq: u64) -> PathBuf {
        // Mirrors brain_storage::wal::wal::segment_path. The WAL crate
        // doesn't export it (it's a module-private helper); we replicate
        // the format here: zero-padded 10-digit decimal.
        self.wal_dir.join(format!("{:010}.wal", segment_seq))
    }
}

/// The highest LSN retention may retire through: `durable`, held below
/// `pending_from`, the first record a deferred space still has to read.
fn retirement_floor(durable: u64, pending_from: Option<u64>) -> u64 {
    pending_from.map_or(durable, |from| durable.min(from.saturating_sub(1)))
}

impl WalRetentionSource for WalDirRetentionSource {
    fn current_checkpoint(&self) -> CheckpointFuture<'_> {
        // The checkpoint, capped below any space's pending replay (§4b): a
        // segment a deferred space still has to read is never retired.
        let lsn = self.retirement_floor();
        Box::pin(async move { Ok(CheckpointDesc { durable_lsn: lsn }) })
    }

    fn list_segments(&self) -> SegmentListFuture<'_> {
        let dir = self.wal_dir.clone();
        let uuid = self.shard_uuid;
        // The active segment's true highest LSN is only knowable from live
        // WAL state, which this source doesn't hold. `durable_lsn` is a
        // safe floor: it is at least as high as any completed segment's
        // last record and lies within (or just before) the active segment.
        // Under-reporting the active segment here is harmless — the worker
        // never deletes it — but reporting the true last_lsn of every
        // *completed* segment is essential.
        let durable_lsn =
            brain_storage::recovery::MetadataSink::durable_lsn(self.metadata.as_ref());
        Box::pin(async move {
            let reader = WalReader::open(&dir, uuid)
                .map_err(|e| WalRetentionSourceError::Failed(format!("WalReader::open: {e}")))?;
            let infos = reader.segments();
            let mut segs = Vec::with_capacity(infos.len());
            for (i, s) in infos.iter().enumerate() {
                // Segments carry a contiguous, gap-free LSN range (the
                // reader enforces `next.starting_lsn == prev.last + 1`), so
                // a completed segment's true last LSN is the next segment's
                // `starting_lsn - 1`. The active (highest-seq) segment has
                // no successor; use `durable_lsn` as a lower bound. Both
                // are correct for retention: they never *under*-report a
                // completed segment (which would risk deleting a straddler),
                // and the active segment is guarded against deletion anyway.
                let last_lsn = match infos.get(i + 1) {
                    Some(next) => next.starting_lsn.saturating_sub(1),
                    None => durable_lsn,
                };
                segs.push(SegmentDesc {
                    segment_id: s.segment_seq,
                    first_lsn: s.starting_lsn,
                    last_lsn: last_lsn.max(s.starting_lsn),
                    size_bytes: s.file_size,
                });
            }
            Ok(segs)
        })
    }

    fn delete_segment(&self, segment_id: u64) -> WalDeleteFuture<'_> {
        let path = self.segment_path(segment_id);
        Box::pin(async move {
            match std::fs::remove_file(&path) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    // Idempotent. The worker may retry, or a concurrent
                    // path may have removed the file.
                    Ok(())
                }
                Err(e) => Err(WalRetentionSourceError::Failed(format!(
                    "remove_file {}: {e}",
                    path.display()
                ))),
            }
        })
    }
}

// ---------------------------------------------------------------------------
// SnapshotSource — orchestrate write_checkpoint → arena msync → copy.
// ---------------------------------------------------------------------------

/// Backs `SnapshotWorker` against the per-shard arena + WAL + metadata.
///
/// Snapshot directory layout:
///
/// ```text
///   <data_dir>/<shard_id>/snapshots/<snapshot_id>/
///     arena.bin       (copy of the arena at checkpoint time)
///     metadata.redb   (copy of the redb file under read txn)
///     manifest.toml   ({ shard_uuid, durable_lsn, taken_at, ... })
/// ```
///
/// `take_snapshot` runs the procedure (CHECKPOINT_BEGIN →
/// msync arena → CHECKPOINT_END), copies the on-disk arena + metadata
/// files. No vector structure rides in the bundle: every one is per space and
/// derived from the rows the bundle carries.
/// Taking the snapshot advances the shard's durable
/// point so retention can retire the bytes covered by that bound.
///
/// The checkpoint's `durable_lsn` is covered by the bundled `metadata.redb`:
/// every record at or below it reached a successful redb commit, and that
/// commit is in the copied redb file. Recovery replays the bundled WAL from
/// `durable_lsn` forward. `arena.bin` is a derived at-rest image, never the
/// sole home of anything recovery needs. A live memory's embedding is
/// committed to redb `memory_vectors` on the ENCODE ack path, arena slot
/// contents are materialised only by WAL replay, and every index rebuild
/// enumerates redb. A torn or stale arena image therefore
/// costs nothing a rebuild from redb does not restore. The msync guarantees
/// that every arena write made on the shard reactor before the checkpoint — the
/// allocator's pending-write flags and the slot contents materialised by a
/// previous replay — is on stable storage. Arena writes run only on the shard
/// reactor, and the checkpoint sequence holds the reactor from the msync
/// through the `durable_lsn` sample without awaiting, so the bytes msynced
/// cover every write the sampled `durable_lsn` admits.
pub(crate) struct ShardSnapshotSource {
    shard_uuid: [u8; 16],
    snapshots_root: PathBuf,
    arena_path: PathBuf,
    metadata_path: PathBuf,
    wal_dir: PathBuf,
    arena: Rc<RefCell<ArenaFile>>,
    wal: Rc<RefCell<Option<Wal>>>,
    metadata: SharedMetadataDb,
    /// Namespace→store resolution: the bundle carries each namespace's
    /// `ns.meta` and each space's rows, never only `metadata` above, which
    /// holds the namespace registry and no tenant row. Resolved at checkpoint
    /// time rather than held as a list, because a namespace can be
    /// provisioned after the shard started.
    tenant_stores: brain_planner::executor::context::NamespaceStores,
    next_checkpoint_id: RefCell<u64>,
    /// The per-shard writer's redb-committed-LSN watermark. The
    /// checkpoint's `durable_lsn` must be this value (clamped to the
    /// WAL-durable tail at CHECKPOINT_BEGIN), NOT the WAL-appended tail:
    /// the WAL tail advances at enqueue time, before the writer's redb
    /// commit, so stamping it would let recovery skip a WAL-durable
    /// record whose redb commit had not run at power loss.
    redb_committed_watermark: RedbCommittedWatermark,
}

impl ShardSnapshotSource {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        shard_uuid: [u8; 16],
        snapshots_root: PathBuf,
        arena_path: PathBuf,
        metadata_path: PathBuf,
        arena: Rc<RefCell<ArenaFile>>,
        wal: Rc<RefCell<Option<Wal>>>,
        metadata: SharedMetadataDb,
        tenant_stores: brain_planner::executor::context::NamespaceStores,
        redb_committed_watermark: RedbCommittedWatermark,
    ) -> Self {
        // metadata.redb lives at the shard root; the WAL directory is a
        // sibling. Derive it through ShardPaths so the snapshot bundle's
        // WAL-tail copy reads from the same layout the writer uses.
        let wal_dir = metadata_path
            .parent()
            .map(|root| brain_storage::ShardPaths::at(root).wal_dir())
            .unwrap_or_else(|| metadata_path.clone());
        // Resume the checkpoint counter past the highest snapshot id that
        // already exists on disk. Snapshot directory names *are* the id
        // (`snapshots/{id:020}`), and `reflink_or_copy` truncates an
        // existing destination — so if we restarted at 1 the next cycle
        // would overwrite the oldest surviving bundle, destroying a valid
        // backup (invariant #7). A missing/empty dir yields 0 → start at 1.
        let next_id = scan_max_snapshot_id(&snapshots_root).saturating_add(1);
        Self {
            shard_uuid,
            snapshots_root,
            arena_path,
            metadata_path,
            wal_dir,
            arena,
            wal,
            metadata,
            tenant_stores,
            next_checkpoint_id: RefCell::new(next_id),
            redb_committed_watermark,
        }
    }

    fn next_ckpt_id(&self) -> u64 {
        let mut g = self.next_checkpoint_id.borrow_mut();
        let id = *g;
        *g = g.saturating_add(1);
        id
    }

    fn snapshot_dir(&self, id: SnapshotId) -> PathBuf {
        self.snapshots_root.join(format!("{:020}", id.0))
    }
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// Highest numeric snapshot id present under `root`, or 0 if the
/// directory is missing, empty, or holds no numerically-named
/// sub-directories. Non-numeric entries are ignored (mirrors
/// `list_snapshots`). A read error is treated as "no snapshots" (0) so a
/// transient stat failure never lets the counter reset and overwrite a
/// prior bundle — the worst case is a delayed id, never a reused one.
fn scan_max_snapshot_id(root: &std::path::Path) -> u64 {
    let entries = match std::fs::read_dir(root) {
        Ok(e) => e,
        Err(_) => return 0,
    };
    let mut max_id = 0u64;
    for entry in entries.flatten() {
        if !entry.file_type().map(|t| t.is_dir()).unwrap_or(false) {
            continue;
        }
        if let Some(id) = entry
            .file_name()
            .to_str()
            .and_then(|s| s.parse::<u64>().ok())
        {
            max_id = max_id.max(id);
        }
    }
    max_id
}

impl SnapshotSource for ShardSnapshotSource {
    fn take_snapshot(&self) -> TakeFuture<'_> {
        Box::pin(async move {
            let ckpt_id = self.next_ckpt_id();
            let started = now_unix_nanos();

            // 1-3. Inline the checkpoint sequence so the
            //      arena borrow only lives across the sync msync_all
            //      step — never across a `.await`. The wal RefCell is
            //      borrowed immutably across the wal.append awaits; the
            //      single-threaded executor + interior-mutability of
            //      `Wal` keeps that sound (other tasks may take their
            //      own immutable borrows; `borrow_mut` only happens at
            //      shutdown after the scheduler has drained).

            // Step 1: CHECKPOINT_BEGIN.
            let target_lsn_hint: u64;
            {
                let wal_guard = self.wal.borrow();
                let wal = match wal_guard.as_ref() {
                    Some(w) => w,
                    None => {
                        return Err(SnapshotSourceError::Failed(
                            "wal not initialised (shutdown?)".into(),
                        ));
                    }
                };
                let payload = WalPayload::CheckpointBegin(CheckpointBeginPayload {
                    checkpoint_id: ckpt_id,
                    started_at_unix_nanos: started,
                });
                let record = WalRecord::from_typed(Lsn(0), 0, started, 0, &payload);
                wal.append(record)
                    .await
                    .map_err(|e| SnapshotSourceError::Failed(format!("checkpoint begin: {e}")))?;
                target_lsn_hint = wal.next_lsn().saturating_sub(1);
            }
            self.metadata.note_checkpoint_begin(ckpt_id, started);

            // Step 3: msync arena (sync). Short mutex-style borrow.
            let arena_capacity_at_checkpoint = {
                let arena = self.arena.borrow();
                arena
                    .msync_all()
                    .map_err(|e| SnapshotSourceError::Failed(format!("arena msync_all: {e}")))?;
                arena.capacity_slots()
            };

            // The checkpoint's durable_lsn is the redb-committed
            // watermark, NOT the WAL-appended tail (`target_lsn_hint`).
            // The watermark only advances after `wtxn.commit()`, so
            // every record at or below it is durable in metadata; a
            // record that is WAL-durable but whose redb commit had not
            // yet run sits strictly above it and is therefore replayed
            // (not skipped) on recovery. Clamp to `target_lsn_hint` so
            // the checkpoint never claims a durable_lsn past the WAL
            // tail bundled with this snapshot — the watermark is always
            // <= the true WAL tail, but a concurrent commit could push
            // it past the tail we sampled at CHECKPOINT_BEGIN, and
            // `min` keeps the checkpoint consistent with the copied WAL.
            let checkpoint_durable_lsn = self.redb_committed_watermark.load().min(target_lsn_hint);

            // Step 6: CHECKPOINT_END.
            let end_payload = CheckpointEndPayload {
                checkpoint_id: ckpt_id,
                durable_lsn: checkpoint_durable_lsn,
                arena_capacity: arena_capacity_at_checkpoint,
            };
            let completed_at = now_unix_nanos();
            let end_lsn = {
                let wal_guard = self.wal.borrow();
                let wal = match wal_guard.as_ref() {
                    Some(w) => w,
                    None => {
                        return Err(SnapshotSourceError::Failed(
                            "wal disappeared mid-checkpoint".into(),
                        ));
                    }
                };
                let record = WalRecord::from_typed(
                    Lsn(0),
                    0,
                    completed_at,
                    0,
                    &WalPayload::CheckpointEnd(end_payload),
                );
                wal.append(record)
                    .await
                    .map_err(|e| SnapshotSourceError::Failed(format!("checkpoint end: {e}")))?
                    .raw()
            };

            // The checkpoint becomes the recovery target here: the row is
            // durable in metadata before the durable point it promises is
            // reported, so WAL retention retires a segment only once every
            // record in it is recoverable without the log.
            self.metadata
                .record_checkpoint_end(end_lsn, completed_at, &end_payload)
                .map_err(|e| SnapshotSourceError::Failed(format!("record checkpoint end: {e}")))?;

            // 4. Lay out the snapshot directory.
            let snap_id = SnapshotId(ckpt_id);
            let dir = self.snapshot_dir(snap_id);
            std::fs::create_dir_all(&dir).map_err(|e| {
                SnapshotSourceError::Failed(format!("create_dir_all {}: {e}", dir.display()))
            })?;

            // 5. Reflink arena.bin. The checkpoint-sequence msync has already
            //    put every reactor-side arena write on disk. This image is a
            //    derived copy; the bundle's authoritative record of the
            //    checkpoint's durable_lsn is metadata.redb. The reflink
            //    (FICLONE) shares blocks copy-on-write where the filesystem
            //    supports it, falling back to a full copy.
            let arena_dst = dir.join("arena.bin");
            brain_storage::reflink_or_copy(&self.arena_path, &arena_dst).map_err(|e| {
                SnapshotSourceError::Failed(format!(
                    "reflink arena.bin → {}: {e}",
                    arena_dst.display()
                ))
            })?;

            // 6. Reflink metadata.redb. Take a read txn first to flush
            //    any in-memory state to disk; release it before copying
            //    so redb's file lock is dropped. (redb's read txns are
            //    snapshot-isolated; a copy of the file *while a read txn
            //    is alive* gives a consistent point-in-time image.)
            let metadata_dst = dir.join("metadata.redb");
            {
                let _rtxn = self
                    .metadata
                    .read_txn()
                    .map_err(|e| SnapshotSourceError::Failed(format!("metadata read_txn: {e}")))?;
                brain_storage::reflink_or_copy(&self.metadata_path, &metadata_dst).map_err(
                    |e| {
                        SnapshotSourceError::Failed(format!(
                            "reflink metadata.redb → {}: {e}",
                            metadata_dst.display()
                        ))
                    },
                )?;
            }

            // 6a. Copy shard.uuid so the bundle is self-describing and a
            //     restore onto a freshly-laid-out data dir lands the
            //     identity file too. Best-effort: the manifest's
            //     shard_uuid is the authoritative identity, so a missing
            //     uuid file here doesn't fail the snapshot.
            let uuid_src = self
                .metadata_path
                .parent()
                .map(|root| brain_storage::ShardPaths::at(root).shard_uuid());
            if let Some(uuid_src) = uuid_src {
                if uuid_src.exists() {
                    let uuid_dst = dir.join(brain_storage::layout::SHARD_UUID_FILE);
                    if let Err(e) = brain_storage::reflink_or_copy(&uuid_src, &uuid_dst) {
                        tracing::warn!(
                            error = %e,
                            "snapshot: copying shard.uuid into bundle failed (non-fatal)"
                        );
                    }
                }
            }

            // 6c. Each namespace's `ns.meta`, each space's `rows.redb` and
            //     each Offloaded space's `archive/`, at their own relative
            //     paths (architecture I2: the snapshot set is rows + arena +
            //     archive, and the archive is authoritative — an Offloaded
            //     space's rows exist nowhere else). A live store is copied
            //     while a read txn pins a consistent point in it; an archived
            //     store is closed by construction. The payloads are
            //     ciphertext and the keys are not in the bundle, so a key
            //     destroyed after this snapshot leaves its rows unreadable in
            //     it too.
            let mut store_rel_paths: Vec<String> = Vec::new();
            for (namespace, meta) in self.tenant_stores.sweep_namespaces() {
                let ordinals = meta.space_ordinals(namespace.raw()).map_err(|e| {
                    SnapshotSourceError::Failed(format!(
                        "namespace {} ordinals: {e}",
                        namespace.raw()
                    ))
                })?;
                let mut copies = vec![(
                    format!("ns/{}/{}", namespace.raw(), brain_storage::NS_META_FILE),
                    meta,
                )];
                let spaces = self
                    .tenant_stores
                    .namespace_spaces(namespace)
                    .map_err(|e| {
                        SnapshotSourceError::Failed(format!(
                            "namespace {} spaces: {e}",
                            namespace.raw()
                        ))
                    })?;
                for (ord, store) in spaces {
                    copies.push((
                        space_rel(namespace, ord, brain_storage::ROWS_DB_FILE),
                        store,
                    ));
                }
                // Offloaded spaces: their rows are in the archive store, not
                // in a store `namespace_spaces` opens. Each object of their
                // partition is bundled at `archive/<key>`, where restore puts
                // it back into the archive store.
                let archive = crate::archive::shard_archive(
                    self.metadata_path
                        .parent()
                        .unwrap_or_else(|| std::path::Path::new(".")),
                );
                for (_, ord) in ordinals {
                    let prefix = crate::archive::partition(namespace.raw(), ord);
                    let keys = crate::archive::ArchiveStore::list(archive.as_ref(), &prefix)
                        .map_err(|e| {
                            SnapshotSourceError::Failed(format!("list archive {prefix}: {e}"))
                        })?;
                    for key in keys {
                        let bytes = crate::archive::ArchiveStore::get(archive.as_ref(), &key)
                            .map_err(|e| {
                                SnapshotSourceError::Failed(format!("read archive {key}: {e}"))
                            })?
                            .ok_or_else(|| {
                                SnapshotSourceError::Failed(format!("archive {key} vanished"))
                            })?;
                        let rel = format!("{}/{key}", crate::archive::ARCHIVE_DIR);
                        let dst = dir.join(&rel);
                        if let Some(parent) = dst.parent() {
                            std::fs::create_dir_all(parent).map_err(|e| {
                                SnapshotSourceError::Failed(format!(
                                    "mkdir {}: {e}",
                                    parent.display()
                                ))
                            })?;
                        }
                        std::fs::write(&dst, bytes).map_err(|e| {
                            SnapshotSourceError::Failed(format!("write {rel}: {e}"))
                        })?;
                        store_rel_paths.push(rel);
                    }
                }
                for (rel, store) in copies {
                    let dst = dir.join(&rel);
                    if let Some(parent) = dst.parent() {
                        std::fs::create_dir_all(parent).map_err(|e| {
                            SnapshotSourceError::Failed(format!("mkdir {}: {e}", parent.display()))
                        })?;
                    }
                    let _rtxn = store
                        .read_txn()
                        .map_err(|e| SnapshotSourceError::Failed(format!("{rel} read_txn: {e}")))?;
                    brain_storage::reflink_or_copy(store.path(), &dst)
                        .map_err(|e| SnapshotSourceError::Failed(format!("reflink {rel}: {e}")))?;
                    store_rel_paths.push(rel);
                }
            }

            // 6b. Copy the WAL tail. A snapshot that can't be replayed
            //     back to its LSN is useless, so the bundle must carry
            //     every segment that covers [.. durable_lsn]. We copy
            //     each segment whose starting_lsn <= durable_lsn — that
            //     set always includes the segment containing durable_lsn
            //     and every earlier one, so recovery can replay the WAL
            //     to the snapshot LSN. Segments live in `<dir>/wal/`.
            let wal_dst_dir = dir.join("wal");
            std::fs::create_dir_all(&wal_dst_dir).map_err(|e| {
                SnapshotSourceError::Failed(format!(
                    "create_dir_all {}: {e}",
                    wal_dst_dir.display()
                ))
            })?;
            let mut wal_segment_rel_paths: Vec<String> = Vec::new();
            {
                let reader = WalReader::open(&self.wal_dir, self.shard_uuid).map_err(|e| {
                    SnapshotSourceError::Failed(format!("WalReader::open for snapshot tail: {e}"))
                })?;
                for seg in reader.segments() {
                    if seg.starting_lsn > target_lsn_hint {
                        // Segment begins after the snapshot LSN — its
                        // records are entirely post-snapshot. Skip so the
                        // bundle is a true point-in-time view.
                        continue;
                    }
                    let name = format!("{:010}.wal", seg.segment_seq);
                    let src = self.wal_dir.join(&name);
                    let dst = wal_dst_dir.join(&name);
                    brain_storage::reflink_or_copy(&src, &dst).map_err(|e| {
                        SnapshotSourceError::Failed(format!(
                            "reflink wal segment {} → {}: {e}",
                            src.display(),
                            dst.display()
                        ))
                    })?;
                    wal_segment_rel_paths.push(format!("wal/{name}"));
                }
            }

            // 7. Manifest. The snapshot's LSN is the checkpoint's
            //    durable_lsn — the point recovery replays the bundled WAL
            //    up to. Hash every bundle file (arena, metadata, each WAL
            //    segment) with BLAKE3 so restore can verify integrity
            //    before swapping files into the live data dir.
            let mut files = std::collections::BTreeMap::new();
            for rel in std::iter::once("arena.bin".to_string())
                .chain(std::iter::once("metadata.redb".to_string()))
                .chain(store_rel_paths.iter().cloned())
                .chain(wal_segment_rel_paths.iter().cloned())
            {
                let path = dir.join(&rel);
                let size = std::fs::metadata(&path)
                    .map_err(|e| {
                        SnapshotSourceError::Failed(format!("stat {}: {e}", path.display()))
                    })?
                    .len();
                let blake3 = blake3_hex(&path).map_err(|e| {
                    SnapshotSourceError::Failed(format!("blake3 {}: {e}", path.display()))
                })?;
                files.insert(rel, FileDigest { size, blake3 });
            }

            let manifest = SnapshotManifest {
                snapshot_lsn: target_lsn_hint,
                checkpoint_id: ckpt_id,
                shard_uuid: hex_lower(&self.shard_uuid),
                taken_at_unix_nanos: started,
                files,
            };
            manifest
                .write_to(&dir.join(MANIFEST_FILE))
                .map_err(|e| SnapshotSourceError::Failed(format!("write manifest: {e}")))?;

            Ok(snap_id)
        })
    }

    fn list_snapshots(&self) -> SnapshotListFuture<'_> {
        let root = self.snapshots_root.clone();
        Box::pin(async move {
            if !root.exists() {
                return Ok(Vec::new());
            }
            let mut out = Vec::new();
            let entries = std::fs::read_dir(&root).map_err(|e| {
                SnapshotSourceError::Failed(format!("read_dir {}: {e}", root.display()))
            })?;
            for entry in entries {
                let entry = entry
                    .map_err(|e| SnapshotSourceError::Failed(format!("read_dir entry: {e}")))?;
                let file_type = entry
                    .file_type()
                    .map_err(|e| SnapshotSourceError::Failed(format!("file_type: {e}")))?;
                if !file_type.is_dir() {
                    continue;
                }
                let name = entry.file_name();
                let name_str = match name.to_str() {
                    Some(s) => s,
                    None => continue,
                };
                let id_u64: u64 = match name_str.parse() {
                    Ok(v) => v,
                    Err(_) => continue,
                };
                let manifest_path = entry.path().join(MANIFEST_FILE);
                let taken_at = SnapshotManifest::read_from(&manifest_path)
                    .map(|m| m.taken_at_unix_nanos)
                    .unwrap_or(0);
                let size_bytes = dir_size_bytes(&entry.path()).unwrap_or(0);
                out.push(SnapshotDesc {
                    id: SnapshotId(id_u64),
                    taken_at_unix_nanos: taken_at,
                    size_bytes,
                });
            }
            Ok(out)
        })
    }

    fn delete_snapshot(&self, id: SnapshotId) -> SnapshotDeleteFuture<'_> {
        let dir = self.snapshot_dir(id);
        Box::pin(async move {
            match std::fs::remove_dir_all(&dir) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(SnapshotSourceError::Failed(format!(
                    "remove_dir_all {}: {e}",
                    dir.display()
                ))),
            }
        })
    }
}

// ---------------------------------------------------------------------------
// CheckpointBarrier — back the WAL's total-retention bound with the shard's
// checkpoint.
// ---------------------------------------------------------------------------

/// The checkpoint a shard's log forces once its retained bytes outgrow
/// `WalConfig::max_total_bytes`.
///
/// One log serves every namespace a shard owns, so a segment may be retired
/// only once every record in it is reproducible from the data directory alone.
/// Running the snapshot is what makes that true: it brackets the arena msync in
/// CHECKPOINT_BEGIN / CHECKPOINT_END and lays down a verifiable bundle. The LSN
/// reported back is the shard's redb-committed frontier — the highest WAL record
/// whose state a restart finds in metadata without replay — so retention never
/// retires a segment holding a record redb has not committed.
pub(crate) struct ShardCheckpointBarrier {
    snapshot: Rc<dyn SnapshotSource>,
    redb_committed_watermark: RedbCommittedWatermark,
}

impl brain_storage::wal::CheckpointBarrier for ShardCheckpointBarrier {
    fn checkpoint(&self) -> WalCheckpointFuture<'_> {
        Box::pin(async move {
            self.snapshot
                .take_snapshot()
                .await
                .map_err(|e| e.to_string())?;
            Ok(self.redb_committed_watermark.load())
        })
    }
}

/// Install the checkpoint `wal` forces once it outgrows its retention bound.
/// A shard installs exactly one barrier for the whole log, over the same
/// snapshot source its snapshot worker drives, so one shared log shrinks on a
/// single LSN rather than on whichever namespace checkpointed last.
pub(crate) fn install_wal_checkpoint_barrier(
    wal: &Wal,
    snapshot: Rc<dyn SnapshotSource>,
    redb_committed_watermark: RedbCommittedWatermark,
) {
    wal.install_checkpoint_barrier(Rc::new(ShardCheckpointBarrier {
        snapshot,
        redb_committed_watermark,
    }));
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn hex_lower(bytes: &[u8]) -> String {
    let mut s = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

fn dir_size_bytes(dir: &std::path::Path) -> std::io::Result<u64> {
    let mut total = 0u64;
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let ft = entry.file_type()?;
        if ft.is_dir() {
            total = total.saturating_add(dir_size_bytes(&entry.path())?);
        } else if ft.is_file() {
            total = total.saturating_add(entry.metadata()?.len());
        }
    }
    Ok(total)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

/// A space file's path relative to the shard root, as the bundle stores it
/// and restore places it: the layout's own directory for the space —
/// `ns/<id>/<ord>/…`, or `ns/<id>/kb/…` for the knowledge base.
fn space_rel(namespace: brain_core::NamespaceId, ord: u16, file: &str) -> String {
    let dir = brain_storage::SpacePaths::at("", namespace, ord);
    format!("{}/{file}", dir.root().display())
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_embed::VECTOR_DIM;
    use brain_metadata::MetadataDb;
    use brain_storage::arena::ArenaFile;
    use brain_storage::wal::{Wal, WalConfig};
    use glommio::LocalExecutorBuilder;
    use std::sync::Arc;
    use tempfile::TempDir;

    /// A namespace resolver over the same shard root the snapshot bundle uses.
    ///
    /// The derived-index snapshots' currency proofs read the per-namespace
    /// stores under `ns/`, so the source needs the resolver and not just the
    /// shard store. These bundle tests provision no namespace, so the sweep is
    /// empty and the derived proofs are taken over no rows.
    fn test_resolver(
        metadata: &SharedMetadataDb,
    ) -> brain_planner::executor::context::NamespaceStores {
        let root = metadata.path().parent().map_or_else(
            || metadata.path().to_path_buf(),
            std::path::Path::to_path_buf,
        );
        brain_planner::executor::context::NamespaceStores::new(metadata.clone(), root)
            .with_key_sources(std::sync::Arc::new(
                brain_planner::executor::context::FixtureKeySources,
            ))
    }

    fn glommio_run<F, Fut, T>(f: F) -> T
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: std::future::Future<Output = T>,
        T: Send + 'static,
    {
        let handle = LocalExecutorBuilder::default()
            .spawn(move || async move { f().await })
            .expect("spawn glommio executor");
        handle.join().expect("join glommio executor")
    }

    /// A segment a deferred space still has to read is never retired: the
    /// floor stops below its first pending record, whatever the checkpoint.
    #[test]
    fn retention_stops_below_the_first_pending_replay() {
        assert_eq!(super::retirement_floor(100, None), 100);
        assert_eq!(super::retirement_floor(100, Some(40)), 39);
        assert_eq!(super::retirement_floor(10, Some(40)), 10);
        assert_eq!(super::retirement_floor(100, Some(0)), 0);
    }

    #[test]
    fn retention_source_durable_lsn_round_trips_via_metadata_db() {
        let tmp = TempDir::new().unwrap();
        let wal_dir = tmp.path().join("wal");
        std::fs::create_dir_all(&wal_dir).unwrap();
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        let md_path = tmp.path().join("metadata.redb");
        let md = MetadataDb::open(&md_path)
            .expect("MetadataDb::open")
            .with_entity_keys(std::sync::Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ));
        let metadata: SharedMetadataDb = Arc::new(md);

        // The source's future returns are `!Send` (their trait dropped
        // Send), so construct it inside the executor closure
        // rather than across the spawn boundary.
        let cp = glommio_run(move || async move {
            let src = WalDirRetentionSource::new(wal_dir, uuid, metadata);
            src.current_checkpoint().await
        })
        .expect("current_checkpoint");
        assert_eq!(cp.durable_lsn, 0, "fresh MetadataDb has durable_lsn = 0");
    }

    #[test]
    fn retention_source_delete_segment_is_idempotent() {
        let tmp = TempDir::new().unwrap();
        let wal_dir = tmp.path().join("wal");
        std::fs::create_dir_all(&wal_dir).unwrap();
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        let md_path = tmp.path().join("metadata.redb");
        let md = MetadataDb::open(&md_path)
            .expect("MetadataDb::open")
            .with_entity_keys(std::sync::Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ));
        let metadata: SharedMetadataDb = Arc::new(md);

        glommio_run(move || async move {
            let src = WalDirRetentionSource::new(wal_dir, uuid, metadata);
            src.delete_segment(99)
                .await
                .expect("delete_segment idempotent on missing file");
        });
    }

    #[test]
    fn retention_source_list_segments_round_trips_real_wal() {
        let tmp = TempDir::new().unwrap();
        let wal_dir = tmp.path().join("wal");
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        let md_path = tmp.path().join("metadata.redb");
        let md = MetadataDb::open(&md_path)
            .expect("MetadataDb::open")
            .with_entity_keys(std::sync::Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ));
        let metadata: SharedMetadataDb = Arc::new(md);

        let segs = glommio_run(move || async move {
            std::fs::create_dir_all(&wal_dir).unwrap();
            // Create a fresh WAL, then immediately drain so the segment
            // file is closed and listable by a fresh WalReader.
            let wal = Wal::create_with_config(&wal_dir, uuid, WalConfig::default())
                .await
                .expect("Wal::create_with_config");
            wal.shutdown().await.expect("Wal::shutdown");

            let src = WalDirRetentionSource::new(wal_dir, uuid, metadata);
            src.list_segments().await
        })
        .expect("list_segments");
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].segment_id, 0);
        assert_eq!(segs[0].first_lsn, 1);
    }

    #[test]
    fn wal_segments_are_retired_after_a_runtime_checkpoint() {
        let tmp = TempDir::new().unwrap();
        let snapshots_root = tmp.path().join("snapshots");
        let arena_path = tmp.path().join("arena.bin");
        let metadata_path = tmp.path().join("metadata.redb");
        let wal_dir = tmp.path().join("wal");
        std::fs::create_dir_all(&wal_dir).unwrap();
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        let metadata: SharedMetadataDb = Arc::new(
            MetadataDb::open(&metadata_path)
                .expect("MetadataDb::open")
                .with_entity_keys(std::sync::Arc::new(
                    brain_metadata::tables::entity_mention::fixture_entity_keys(),
                )),
        );

        let (doomed, active_segment_seq) = glommio_run({
            let metadata = metadata.clone();
            let snapshots_root = snapshots_root.clone();
            let arena_path = arena_path.clone();
            let metadata_path = metadata_path.clone();
            let wal_dir = wal_dir.clone();
            move || async move {
                let arena = ArenaFile::open(&arena_path, uuid, 64).expect("ArenaFile::open");
                let arena_cell = Rc::new(RefCell::new(arena));
                let wal = Wal::create_with_config(
                    &wal_dir,
                    uuid,
                    WalConfig {
                        max_segment_bytes: 16 * 1024,
                        max_total_bytes: usize::MAX,
                        ..WalConfig::default()
                    },
                )
                .await
                .expect("Wal::create_with_config");
                for slot in 0..12 {
                    wal.append(encode_record(slot)).await.expect("wal append");
                }
                let wal_cell = Rc::new(RefCell::new(Some(wal)));
                let initial_segments = WalReader::open(&wal_dir, uuid)
                    .expect("WalReader::open")
                    .segments()
                    .len();
                assert!(
                    initial_segments >= 3,
                    "expected at least 3 WAL segments, got {initial_segments}"
                );
                let active_segment_seq = WalReader::open(&wal_dir, uuid)
                    .expect("WalReader::open")
                    .segments()
                    .last()
                    .expect("active segment")
                    .segment_seq;
                let src = ShardSnapshotSource::new(
                    uuid,
                    snapshots_root,
                    arena_path,
                    metadata_path,
                    arena_cell,
                    wal_cell.clone(),
                    metadata.clone(),
                    test_resolver(&metadata),
                    RedbCommittedWatermark::sealed_through(u64::MAX),
                );
                src.take_snapshot().await.expect("take_snapshot");
                let durable_lsn =
                    brain_storage::recovery::MetadataSink::durable_lsn(metadata.as_ref());
                assert!(durable_lsn > 0);
                let ret = WalDirRetentionSource::new(wal_dir.clone(), uuid, metadata);
                let cp = ret.current_checkpoint().await.expect("checkpoint");
                assert_eq!(cp.durable_lsn, durable_lsn);
                let segs = ret.list_segments().await.expect("list segments");
                let doomed = brain_workers::decide_deletions(&segs, cp, 0);
                assert!(!doomed.is_empty(), "no segments selected from {segs:?}");
                for id in &doomed {
                    ret.delete_segment(*id).await.expect("delete segment");
                }
                (doomed, active_segment_seq)
            }
        });

        for seq in &doomed {
            assert!(!wal_dir.join(format!("{seq:010}.wal")).exists());
        }
        assert!(wal_dir
            .join(format!("{active_segment_seq:010}.wal"))
            .exists());
    }

    // ---- ShardSnapshotSource ----------------------------------------------

    /// Take a snapshot of a populated shard (≥1 HNSW vector + ≥1 WAL
    /// record) and assert the bundle is complete: arena.bin,
    /// metadata.redb, ≥1 WAL segment, and a manifest.json whose BLAKE3
    /// digests match the on-disk files. Then list + delete it.
    #[test]
    fn snapshot_bundle_is_complete_and_blake3_matches() {
        use crate::shard::snapshot_manifest::{blake3_hex, SnapshotManifest, MANIFEST_FILE};
        use brain_core::MemoryId;

        let tmp = TempDir::new().unwrap();
        let snapshots_root = tmp.path().join("snapshots");
        // metadata.redb at the root, wal/ as a sibling — the layout
        // ShardSnapshotSource::new derives the WAL dir from.
        let arena_path = tmp.path().join("arena.bin");
        let md_path = tmp.path().join("metadata.redb");
        let wal_dir = tmp.path().join("wal");
        std::fs::create_dir_all(&wal_dir).unwrap();
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();

        let md = brain_metadata::MetadataDb::open(&md_path)
            .expect("MetadataDb::open")
            .with_entity_keys(std::sync::Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ));
        let metadata: SharedMetadataDb = std::sync::Arc::new(md);

        // A non-empty `aids.cache` beside the row store, so the exclusion
        // assertion below has something to exclude. Without a seeded file the
        // test would pass on a shard that simply never derived an aid.
        let aids_path = tmp.path().join(brain_metadata::AIDS_CACHE_FILE);
        {
            let aids = brain_metadata::AidsCache::open(&aids_path).expect("aids.cache");
            let wtxn = aids.write_txn().expect("aid write txn");
            brain_metadata::hype_vector_put(
                &wtxn,
                MemoryId::from_raw(1),
                0,
                &[0.25; brain_core::VECTOR_DIM],
            )
            .expect("aid put");
            wtxn.commit().expect("aid commit");
            assert_eq!(aids.len().expect("len"), 1);
        }
        assert!(
            aids_path.is_file(),
            "the aid cache is on disk beside the row store"
        );

        let arena_path_cloned = arena_path.clone();
        let md_path_cloned = md_path.clone();
        let snapshots_root_cloned = snapshots_root.clone();
        let wal_dir_cloned = wal_dir.clone();

        let snap_dir = glommio_run({
            let metadata = metadata.clone();
            move || async move {
                let mut arena =
                    ArenaFile::open(&arena_path_cloned, uuid, 8).expect("ArenaFile::open");
                // Occupy a slot so the arena image isn't all-zero.
                {
                    let s = arena.slot_mut(0);
                    s.metadata.flags = brain_storage::arena::slot::flags::OCCUPIED;
                    s.metadata.slot_version = 1;
                    s.refresh_crc();
                }
                arena.msync_all().expect("arena msync");
                let arena_cell = Rc::new(RefCell::new(arena));

                let wal = Wal::create_with_config(&wal_dir_cloned, uuid, WalConfig::default())
                    .await
                    .expect("Wal::create_with_config");
                let wal_cell = Rc::new(RefCell::new(Some(wal)));

                let src = ShardSnapshotSource::new(
                    uuid,
                    snapshots_root_cloned.clone(),
                    arena_path_cloned,
                    md_path_cloned,
                    arena_cell,
                    wal_cell.clone(),
                    metadata.clone(),
                    test_resolver(&metadata),
                    // Watermark seeded past the WAL tail so this
                    // bundle-completeness test exercises the normal
                    // (all-committed) checkpoint path.
                    RedbCommittedWatermark::sealed_through(u64::MAX),
                );

                let id = src.take_snapshot().await.expect("take_snapshot");
                assert_eq!(id.0, 1);

                let listed = src.list_snapshots().await.expect("list_snapshots");
                assert_eq!(listed.len(), 1);
                assert_eq!(listed[0].id, id);

                let dir = snapshots_root_cloned.join(format!("{:020}", id.0));

                // Drain the WAL cleanly so the test doesn't leak.
                let mut g = wal_cell.borrow_mut();
                if let Some(w) = g.take() {
                    w.shutdown().await.expect("Wal::shutdown");
                }
                dir
            }
        });

        // Bundle assertions (sync, outside the executor).
        assert!(snap_dir.join("arena.bin").is_file(), "arena.bin present");
        assert!(
            snap_dir.join("metadata.redb").is_file(),
            "metadata.redb present"
        );
        let wal_segs: Vec<_> = std::fs::read_dir(snap_dir.join("wal"))
            .expect("bundle wal/ dir")
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("wal"))
            .collect();
        assert!(
            !wal_segs.is_empty(),
            "bundle must carry ≥1 WAL segment (the checkpoint tail)"
        );
        // No graph or vector pool rides in the bundle, at any depth: an
        // HNSW dump carries plaintext vectors.
        let mut stack = vec![snap_dir.clone()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).unwrap().flatten() {
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                } else {
                    let name = entry.file_name();
                    assert!(
                        !name.to_string_lossy().contains("hnsw"),
                        "no graph file belongs in the bundle; found {}",
                        path.display()
                    );
                }
            }
        }

        let manifest =
            SnapshotManifest::read_from(&snap_dir.join(MANIFEST_FILE)).expect("manifest.json");
        assert!(manifest.files.contains_key("arena.bin"));
        assert!(manifest.files.contains_key("metadata.redb"));
        assert!(
            manifest.files.keys().any(|k| k.starts_with("wal/")),
            "manifest lists ≥1 wal segment"
        );
        // Every manifest digest matches the on-disk file.
        for (rel, digest) in &manifest.files {
            let path = snap_dir.join(rel);
            assert_eq!(
                std::fs::metadata(&path).unwrap().len(),
                digest.size,
                "size mismatch for {rel}"
            );
            assert_eq!(
                blake3_hex(&path).unwrap(),
                digest.blake3,
                "blake3 mismatch for {rel}"
            );
        }

        // §2's `aids.cache` is NOT in the bundle, at any depth, and the
        // manifest does not name it.
        //
        // The exclusion is structural rather than a list to maintain: the
        // bundle is built by NAMING the files it takes — `arena.bin`,
        // `metadata.redb`, the WAL segments whose starting LSN is at or below
        // the snapshot's, each `ns.meta` and each space's rows — so a
        // file nothing names is excluded by default and joining the set takes
        // an edit to the code above. That is what **I2**'s declared set
        // (`rows.redb` + `vectors.arena` + `archive/`) asks for, and it is why
        // the aid vectors could be MOVED instead of sealed: a plaintext vector
        // outside the snapshot set is not a snapshot's plaintext index.
        let mut found: Vec<String> = Vec::new();
        let mut stack = vec![snap_dir.clone()];
        while let Some(dir) = stack.pop() {
            for entry in std::fs::read_dir(&dir).expect("walk bundle") {
                let entry = entry.expect("bundle entry");
                let path = entry.path();
                if path.is_dir() {
                    stack.push(path);
                    continue;
                }
                if path.file_name().and_then(|n| n.to_str())
                    == Some(brain_metadata::AIDS_CACHE_FILE)
                {
                    found.push(path.display().to_string());
                }
            }
        }
        assert!(
            found.is_empty(),
            "a snapshot must carry no retrieval-aid cache, found {found:?}",
        );
        assert!(
            !manifest
                .files
                .keys()
                .any(|k| k.contains(brain_metadata::AIDS_CACHE_FILE)),
            "the manifest must not name the aid cache: {:?}",
            manifest.files.keys().collect::<Vec<_>>(),
        );

        // Delete cleans the directory; the root persists.
        glommio_run({
            let metadata = metadata.clone();
            let snapshots_root = snapshots_root.clone();
            let arena_path = arena_path.clone();
            let md_path = md_path.clone();
            move || async move {
                let arena = ArenaFile::open(&arena_path, uuid, 8).expect("reopen arena");
                let arena_cell = Rc::new(RefCell::new(arena));
                let wal_cell = Rc::new(RefCell::new(None));
                let src = ShardSnapshotSource::new(
                    uuid,
                    snapshots_root,
                    arena_path,
                    md_path,
                    arena_cell,
                    wal_cell,
                    metadata.clone(),
                    test_resolver(&metadata),
                    RedbCommittedWatermark::new(),
                );
                src.delete_snapshot(SnapshotId(1))
                    .await
                    .expect("delete_snapshot");
                let after = src.list_snapshots().await.expect("list after delete");
                assert!(after.is_empty());
            }
        });
        assert!(snapshots_root.exists());
    }

    /// The snapshot's `durable_lsn` is reconstructible without the arena. A
    /// memory whose vector is committed to redb but whose arena slot was never
    /// materialised is still enumerable from redb, so the arena image the
    /// checkpoint msyncs is never the sole home of a live vector.
    ///
    /// The enumeration reads the LIVE shard root rather than the bundle,
    /// because the row is in the per-namespace store where the writer puts it
    /// and `take_snapshot` reflinks only the shard root's own `metadata.redb`.
    /// A bundle therefore carries no tenant row today; that is a gap in the
    /// bundle, not a property of the rebuild source, and this test is about
    /// the rebuild source.
    #[test]
    fn snapshot_bundle_reconstructs_vectors_from_redb_not_arena() {
        use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
        use brain_ops::memory_artifact::put_memory_vector;
        use brain_planner::executor::context::NamespaceStores;

        let tmp = TempDir::new().unwrap();
        let shard_root = tmp.path().to_path_buf();
        let arena_path = tmp.path().join("arena.bin");
        let md_path = brain_storage::ShardPaths::at(&shard_root).metadata_db();
        let wal_dir = tmp.path().join("wal");
        std::fs::create_dir_all(&wal_dir).unwrap();
        let snapshots_root = tmp.path().join("snapshots");
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();

        let md = MetadataDb::open(&md_path)
            .expect("MetadataDb::open")
            .with_entity_keys(std::sync::Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ));
        let shard_store: SharedMetadataDb = Arc::new(md);
        let resolver = NamespaceStores::new(shard_store.clone(), shard_root.clone())
            .with_key_sources(std::sync::Arc::new(
                brain_planner::executor::context::FixtureKeySources,
            ));
        let metadata = resolver
            .space(NamespaceId::SYSTEM, [0u8; 16])
            .expect("the namespace store opens");
        let memory_id = MemoryId::pack(0, 3, 1);
        {
            let wtxn = metadata.write_txn().expect("write_txn");
            let row = MemoryMetadata::new_active(
                memory_id,
                NamespaceId::SYSTEM,
                SpaceId::from([0u8; 16]),
                SessionId(1),
                3,
                1,
                None,
                brain_core::TrustTier::Asserted,
                MemoryKind::Episodic,
                [0u8; 16],
                0.5,
                8,
                1_700_000_000_000_000_000,
            );
            {
                let mut table = wtxn.open_table(MEMORIES_TABLE).expect("open memories");
                table
                    .insert(&row.memory_id_bytes, &row)
                    .expect("insert memory metadata");
            }
            let mut v = vec![0.0_f32; VECTOR_DIM];
            v[0] = 0.75;
            put_memory_vector(
                &wtxn,
                Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
                &brain_metadata::tables::memory_payload::keying_of_row_in_write(&wtxn, memory_id)
                    .expect("keying"),
                memory_id.to_be_bytes(),
                &v,
            )
            .expect("seed vector");
            wtxn.commit().expect("commit");
        }

        let (snap_dir, durable_lsn) = glommio_run({
            let arena_path = arena_path.clone();
            let md_path = md_path.clone();
            let snapshots_root = snapshots_root.clone();
            let wal_dir = wal_dir.clone();
            let shard_store = shard_store.clone();
            let resolver = resolver.clone();
            move || async move {
                let arena = ArenaFile::open(&arena_path, uuid, 8).expect("ArenaFile::open");
                let arena_cell = Rc::new(RefCell::new(arena));
                let wal = Wal::create_with_config(&wal_dir, uuid, WalConfig::default())
                    .await
                    .expect("Wal::create_with_config");
                let wal_cell = Rc::new(RefCell::new(Some(wal)));
                let src = ShardSnapshotSource::new(
                    uuid,
                    snapshots_root.clone(),
                    arena_path,
                    md_path,
                    arena_cell,
                    wal_cell.clone(),
                    shard_store.clone(),
                    resolver,
                    RedbCommittedWatermark::sealed_through(u64::MAX),
                );
                let id = src.take_snapshot().await.expect("take_snapshot");
                let durable_lsn =
                    brain_storage::recovery::MetadataSink::durable_lsn(shard_store.as_ref());
                let mut guard = wal_cell.borrow_mut();
                if let Some(w) = guard.take() {
                    w.shutdown().await.expect("Wal::shutdown");
                }
                (snapshots_root.join(format!("{:020}", id.0)), durable_lsn)
            }
        });

        assert!(durable_lsn > 0, "the checkpoint must advance durable_lsn");
        let bundled_arena =
            ArenaFile::open(snap_dir.join("arena.bin"), uuid, 8).expect("open bundled arena");
        for idx in 0..bundled_arena.capacity_slots() {
            assert!(
                !bundled_arena.slot(idx).is_occupied(),
                "the arena contributed nothing to this checkpoint"
            );
        }

        assert!(
            snap_dir.join("metadata.redb").exists(),
            "the bundle carries the shard store"
        );
        // The bundled space store carries the memory's vector row, which is
        // the only home its embedding needs: nothing is rebuilt from the arena.
        let manifest =
            SnapshotManifest::read_from(&snap_dir.join(MANIFEST_FILE)).expect("manifest.json");
        let rows = manifest
            .files
            .keys()
            .find(|k| k.ends_with("/rows.redb"))
            .expect("the bundle carries the space's rows");
        let bundled = MetadataDb::open(snap_dir.join(rows)).expect("open bundled space store");
        let rtxn = bundled.read_txn().expect("read_txn");
        let vectors = rtxn
            .open_table(brain_metadata::tables::memory_vector::MEMORY_VECTORS_TABLE)
            .expect("open memory vectors");
        assert!(
            vectors
                .get(&memory_id.to_be_bytes())
                .expect("vector read")
                .is_some(),
            "the bundled store holds the memory's vector row"
        );
    }

    // ---- HIGH-1: snapshot-id resume across restart ------------------------

    #[test]
    fn scan_max_snapshot_id_handles_missing_empty_and_populated() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join("snapshots");
        // Missing dir → 0.
        assert_eq!(scan_max_snapshot_id(&root), 0);
        // Empty dir → 0.
        std::fs::create_dir_all(&root).unwrap();
        assert_eq!(scan_max_snapshot_id(&root), 0);
        // Populated {1,2,3} using the 20-digit names take_snapshot writes,
        // plus a stray non-numeric entry that must be ignored.
        for id in [1u64, 2, 3] {
            std::fs::create_dir_all(root.join(format!("{id:020}"))).unwrap();
        }
        std::fs::create_dir_all(root.join("not-a-snapshot")).unwrap();
        assert_eq!(scan_max_snapshot_id(&root), 3);
    }

    /// After a restart the checkpoint counter must resume past the highest
    /// existing snapshot id — restarting at 1 would let the next cycle's
    /// `reflink_or_copy` truncate and overwrite bundle #1 (invariant #7).
    #[test]
    fn new_resumes_checkpoint_counter_past_existing_snapshots() {
        let tmp = TempDir::new().unwrap();
        let tmp_path = tmp.path().to_path_buf();
        let next_id = glommio_run(move || async move {
            let snapshots_root = tmp_path.join("snapshots");
            for id in [1u64, 2, 3] {
                std::fs::create_dir_all(snapshots_root.join(format!("{id:020}"))).unwrap();
            }
            let arena_path = tmp_path.join("arena.bin");
            let md_path = tmp_path.join("metadata.redb");
            let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
            let md = MetadataDb::open(&md_path)
                .expect("MetadataDb::open")
                .with_entity_keys(std::sync::Arc::new(
                    brain_metadata::tables::entity_mention::fixture_entity_keys(),
                ));
            let metadata: SharedMetadataDb = Arc::new(md);
            let arena = ArenaFile::open(&arena_path, uuid, 8).expect("ArenaFile::open");
            let arena_cell = Rc::new(RefCell::new(arena));
            let wal_cell = Rc::new(RefCell::new(None));
            let src = ShardSnapshotSource::new(
                uuid,
                snapshots_root,
                arena_path,
                md_path,
                arena_cell,
                wal_cell,
                metadata.clone(),
                test_resolver(&metadata),
                RedbCommittedWatermark::new(),
            );
            // The next allocated checkpoint id is 4 → bundle #3 is safe.
            src.next_ckpt_id()
        });
        assert_eq!(next_id, 4);
    }

    // ---- CORE-DURABILITY: checkpoint durable_lsn vs redb-committed watermark

    /// A minimal Encode WAL record for a given arena slot. Mirrors the
    /// storage crate's recovery-test fixture: recovery decodes + applies
    /// it, so it counts toward `records_replayed` / `applied()`.
    fn encode_record(slot: u64) -> WalRecord {
        use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
        use brain_storage::wal::payload::{EncodePayload, WalPayload};

        let p = EncodePayload {
            memory_id: MemoryId::pack(1, slot, 1),
            request_id: [0u8; 16].into(),
            space_id: SpaceId::default(),
            namespace_id: NamespaceId::SYSTEM,
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [0xAB; 16],
            // Opaque bytes standing in for a seal the encode path made. This
            // fixture drives the checkpoint / watermark tests, which care
            // about record counts and LSNs and never about the payload.
            sealed_text: vec![0xAA; 48],
            text_len: 5,
            sealed_vector: vec![0xBB; VECTOR_DIM * 4 + 16],
            vector_dims: u16::try_from(VECTOR_DIM).expect("VECTOR_DIM fits in u16"),
            edges: vec![],
            request_hash: [0; 32],
            response_payload: vec![],
            deduplicate: false,
            occurred_at_unix_nanos: None,
            subject: None,
            tier: brain_metadata::statement::resolve::tier_to_byte(brain_core::TrustTier::Asserted),
            content_hash: None,
        };
        WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_000,
            0xCAFE,
            &WalPayload::Encode(p),
        )
    }

    /// Append `n_data` Encode records (LSN `1..=n_data`), set the
    /// redb-committed watermark to `watermark`, take exactly one
    /// snapshot, then drain the WAL. Returns `(tempdir, wal_dir, uuid,
    /// arena_path)` for a subsequent recovery pass. The tempdir is
    /// returned so the caller keeps it alive.
    fn snapshot_with_watermark(
        n_data: u64,
        watermark: u64,
    ) -> (TempDir, std::path::PathBuf, [u8; 16], std::path::PathBuf) {
        let tmp = TempDir::new().unwrap();
        let base = tmp.path().to_path_buf();
        let arena_path = base.join("arena.bin");
        let md_path = base.join("metadata.redb");
        let wal_dir = base.join("wal");
        std::fs::create_dir_all(&wal_dir).unwrap();
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        let md = MetadataDb::open(&md_path)
            .expect("MetadataDb::open")
            .with_entity_keys(std::sync::Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ));
        let metadata: SharedMetadataDb = Arc::new(md);

        let wm = RedbCommittedWatermark::sealed_through(watermark);

        {
            let arena_path = arena_path.clone();
            let md_path = md_path.clone();
            let wal_dir = wal_dir.clone();
            let snap_root = base.join("snapshots");
            let metadata = metadata.clone();
            glommio_run(move || async move {
                let arena = ArenaFile::open(&arena_path, uuid, 16).expect("ArenaFile::open");
                let arena_cell = Rc::new(RefCell::new(arena));
                let wal = Wal::create_with_config(&wal_dir, uuid, WalConfig::default())
                    .await
                    .expect("Wal::create_with_config");
                for slot in 0..n_data {
                    wal.append(encode_record(slot)).await.expect("wal append");
                }
                let wal_cell = Rc::new(RefCell::new(Some(wal)));
                let src = ShardSnapshotSource::new(
                    uuid,
                    snap_root,
                    arena_path.clone(),
                    md_path,
                    arena_cell,
                    wal_cell.clone(),
                    metadata.clone(),
                    test_resolver(&metadata),
                    wm,
                );
                src.take_snapshot().await.expect("take_snapshot");
                let mut g = wal_cell.borrow_mut();
                if let Some(w) = g.take() {
                    w.shutdown().await.expect("Wal::shutdown");
                }
            });
        }
        (tmp, wal_dir, uuid, arena_path)
    }

    #[test]
    fn crossing_the_total_bound_runs_the_shard_checkpoint() {
        let tmp = TempDir::new().unwrap();
        let base = tmp.path().to_path_buf();
        let arena_path = base.join("arena.bin");
        let metadata_path = base.join("metadata.redb");
        let wal_dir = base.join("wal");
        let snapshots_root = base.join("snapshots");
        std::fs::create_dir_all(&wal_dir).unwrap();
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        let metadata: SharedMetadataDb = Arc::new(
            MetadataDb::open(&metadata_path)
                .expect("MetadataDb::open")
                .with_entity_keys(std::sync::Arc::new(
                    brain_metadata::tables::entity_mention::fixture_entity_keys(),
                )),
        );
        let record_len = encode_record(0).encoded_len();
        let cfg = WalConfig {
            group_commit: brain_storage::wal::group_commit::GroupCommitConfig::default(),
            max_segment_bytes: brain_storage::wal::segment::WAL_SEGMENT_HEADER_LEN + 2 * record_len,
            max_total_bytes: 2 * brain_storage::wal::segment::WAL_SEGMENT_HEADER_LEN,
        };

        let snapshot_root_for_executor = snapshots_root.clone();
        glommio_run(move || async move {
            let arena = ArenaFile::open(&arena_path, uuid, 16).expect("ArenaFile::open");
            let arena_cell = Rc::new(RefCell::new(arena));
            let wal = Wal::create_with_config(&wal_dir, uuid, cfg)
                .await
                .expect("Wal::create_with_config");
            let wal_cell = Rc::new(RefCell::new(Some(wal)));
            let watermark = RedbCommittedWatermark::sealed_through(2);
            let snapshot: Rc<dyn SnapshotSource> = Rc::new(ShardSnapshotSource::new(
                uuid,
                snapshot_root_for_executor,
                arena_path,
                metadata_path,
                arena_cell,
                wal_cell.clone(),
                metadata.clone(),
                test_resolver(&metadata),
                watermark.clone(),
            ));
            install_wal_checkpoint_barrier(
                wal_cell.borrow().as_ref().unwrap(),
                snapshot,
                watermark,
            );
            for i in 0..6 {
                wal_cell
                    .borrow()
                    .as_ref()
                    .unwrap()
                    .append(encode_record(i))
                    .await
                    .expect("wal append");
            }
            let wal = wal_cell.borrow_mut().take().unwrap();
            wal.shutdown().await.expect("Wal::shutdown");
        });

        let snapshot_dir = snapshots_root.join("00000000000000000001");
        assert!(
            snapshot_dir.join(MANIFEST_FILE).is_file(),
            "crossing the log's total bound must run the shard's checkpoint"
        );
        assert!(
            snapshot_dir.join("arena.bin").is_file(),
            "crossing the log's total bound must write the checkpoint arena"
        );
    }

    #[test]
    fn the_barrier_reports_the_redb_committed_frontier() {
        let tmp = TempDir::new().unwrap();
        let base = tmp.path().to_path_buf();
        let arena_path = base.join("arena.bin");
        let metadata_path = base.join("metadata.redb");
        let wal_dir = base.join("wal");
        std::fs::create_dir_all(&wal_dir).unwrap();
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        let metadata: SharedMetadataDb = Arc::new(
            MetadataDb::open(&metadata_path)
                .expect("MetadataDb::open")
                .with_entity_keys(std::sync::Arc::new(
                    brain_metadata::tables::entity_mention::fixture_entity_keys(),
                )),
        );
        let watermark = RedbCommittedWatermark::sealed_through(3);
        glommio_run(move || async move {
            let arena = ArenaFile::open(&arena_path, uuid, 16).expect("ArenaFile::open");
            let arena_cell = Rc::new(RefCell::new(arena));
            let wal = Wal::create_with_config(&wal_dir, uuid, WalConfig::default())
                .await
                .expect("Wal::create_with_config");
            let wal_cell = Rc::new(RefCell::new(Some(wal)));
            let snapshot: Rc<dyn SnapshotSource> = Rc::new(ShardSnapshotSource::new(
                uuid,
                base.join("snapshots"),
                arena_path,
                metadata_path,
                arena_cell,
                wal_cell.clone(),
                metadata.clone(),
                test_resolver(&metadata),
                watermark.clone(),
            ));
            let barrier = ShardCheckpointBarrier {
                snapshot,
                redb_committed_watermark: watermark,
            };
            let lsn = brain_storage::wal::CheckpointBarrier::checkpoint(&barrier)
                .await
                .expect("checkpoint");
            assert_eq!(lsn, 3);
            let wal = wal_cell.borrow_mut().take().unwrap();
            wal.shutdown().await.expect("Wal::shutdown");
        });
    }

    /// The gap: three writes are WAL-durable (LSN 1,2,3) but only the
    /// first has been committed to redb (watermark = 1). The periodic
    /// snapshot stamps CHECKPOINT_END while records 2 and 3 are still
    /// uncommitted. The checkpoint's `durable_lsn` MUST be the
    /// redb-committed watermark (1), NOT the WAL tail — otherwise a
    /// crash-then-recovery would skip LSN 2 and 3 and silently drop
    /// WAL-durable data.
    #[test]
    fn checkpoint_durable_lsn_is_redb_watermark_not_wal_tail() {
        use brain_storage::recovery::{RecoverySinks, RoutedInMemorySinks};
        let (_tmp, wal_dir, uuid, arena_path) = snapshot_with_watermark(3, 1);

        // Pass 1 (fresh sink): reads the CHECKPOINT_END record, which
        // carries durable_lsn = watermark.
        let mut arena = ArenaFile::open(&arena_path, uuid, 16).expect("reopen arena");
        let sink = RoutedInMemorySinks::for_namespace(brain_core::NamespaceId::SYSTEM.raw());
        let (report1, _alloc) = brain_storage::recovery::recover(&mut arena, &wal_dir, uuid, &sink)
            .expect("recover pass 1");
        assert_eq!(
            sink.durable_lsn(),
            1,
            "CHECKPOINT_END.durable_lsn must equal the redb-committed watermark (1), \
             not the WAL tail",
        );
        assert!(
            sink.durable_lsn() < report1.next_lsn.saturating_sub(1),
            "durable_lsn ({}) must be strictly below the WAL tail (next_lsn-1 = {})",
            sink.durable_lsn(),
            report1.next_lsn.saturating_sub(1),
        );

        // Pass 2 (sink seeded with the checkpoint's durable_lsn): proves
        // recovery REPLAYS the WAL-durable-but-redb-uncommitted records
        // rather than skipping them.
        let mut arena2 = ArenaFile::open(&arena_path, uuid, 16).expect("reopen arena 2");
        let sink2 = RoutedInMemorySinks::for_namespace(brain_core::NamespaceId::SYSTEM.raw());
        sink2.set_durable_lsn(sink.durable_lsn());
        let (report2, _alloc2) =
            brain_storage::recovery::recover(&mut arena2, &wal_dir, uuid, &sink2)
                .expect("recover pass 2");
        assert!(
            sink2.applied_everywhere().contains_key(&2),
            "LSN 2 (WAL-durable, redb-uncommitted) must be REPLAYED",
        );
        assert!(
            sink2.applied_everywhere().contains_key(&3),
            "LSN 3 (WAL-durable, redb-uncommitted) must be REPLAYED",
        );
        assert_eq!(
            report2.records_skipped, 1,
            "only LSN 1 (at/below the watermark) may be skipped",
        );
    }

    /// Normal case: every write has committed to redb (watermark past
    /// the WAL tail). The checkpoint then advances `durable_lsn` to the
    /// latest LSN (clamped to the WAL tail sampled at CHECKPOINT_BEGIN),
    /// so recovery correctly skips the whole already-durable prefix.
    #[test]
    fn checkpoint_durable_lsn_advances_when_all_writes_committed() {
        use brain_storage::recovery::{RecoverySinks, RoutedInMemorySinks};
        // watermark = u64::MAX → "everything committed"; durable_lsn is
        // clamped to the WAL tail (the CHECKPOINT_BEGIN LSN, 4).
        let (_tmp, wal_dir, uuid, arena_path) = snapshot_with_watermark(3, u64::MAX);

        let mut arena = ArenaFile::open(&arena_path, uuid, 16).expect("reopen arena");
        let sink = RoutedInMemorySinks::for_namespace(brain_core::NamespaceId::SYSTEM.raw());
        brain_storage::recovery::recover(&mut arena, &wal_dir, uuid, &sink).expect("recover");
        // Three data records (1,2,3) + CHECKPOINT_BEGIN (4); the tail
        // sampled at BEGIN is 4, so the checkpoint advances there.
        assert_eq!(
            sink.durable_lsn(),
            4,
            "with all writes committed the checkpoint advances durable_lsn to the WAL tail",
        );
    }

    /// One gap case: `n_data` Encode records are WAL-durable (LSN
    /// `1..=n_data`) but only the first `watermark` (`1 <= watermark <
    /// n_data`) have committed to redb. A snapshot stamps CHECKPOINT_END
    /// while records `watermark+1..=n_data` are still uncommitted.
    ///
    /// Asserts the watermark contract holds end-to-end:
    /// - the checkpoint's `durable_lsn` equals the redb-committed watermark
    ///   (`< n_data`, strictly below the WAL tail);
    /// - recovery seeded with that `durable_lsn` REPLAYS every
    ///   WAL-durable-but-redb-uncommitted record (`watermark+1..=n_data`)
    ///   and skips exactly the `watermark` truly-committed ones — never
    ///   silently dropping a WAL-durable record.
    fn assert_watermark_gap_replays(n_data: u64, watermark: u64) {
        use brain_storage::recovery::{RecoverySinks, RoutedInMemorySinks};
        assert!(
            (1..n_data).contains(&watermark),
            "gap case requires 1 <= watermark < n_data (got n_data={n_data}, watermark={watermark})",
        );
        let (_tmp, wal_dir, uuid, arena_path) = snapshot_with_watermark(n_data, watermark);

        // Pass 1 (fresh sink): CHECKPOINT_END carries durable_lsn = watermark.
        let mut arena = ArenaFile::open(&arena_path, uuid, 16).expect("reopen arena");
        let sink = RoutedInMemorySinks::for_namespace(brain_core::NamespaceId::SYSTEM.raw());
        let (report1, _alloc) = brain_storage::recovery::recover(&mut arena, &wal_dir, uuid, &sink)
            .expect("recover pass 1");
        assert_eq!(
            sink.durable_lsn(),
            watermark,
            "n_data={n_data}: durable_lsn must equal the redb-committed watermark",
        );
        assert!(
            sink.durable_lsn() < report1.next_lsn.saturating_sub(1),
            "n_data={n_data}: durable_lsn ({}) must be strictly below the WAL tail ({})",
            sink.durable_lsn(),
            report1.next_lsn.saturating_sub(1),
        );

        // Pass 2 (sink seeded with the checkpoint's durable_lsn): every
        // uncommitted record is replayed; exactly `watermark` are skipped.
        let mut arena2 = ArenaFile::open(&arena_path, uuid, 16).expect("reopen arena 2");
        let sink2 = RoutedInMemorySinks::for_namespace(brain_core::NamespaceId::SYSTEM.raw());
        sink2.set_durable_lsn(sink.durable_lsn());
        let (report2, _alloc2) =
            brain_storage::recovery::recover(&mut arena2, &wal_dir, uuid, &sink2)
                .expect("recover pass 2");
        for lsn in (watermark + 1)..=n_data {
            assert!(
                sink2.applied_everywhere().contains_key(&lsn),
                "n_data={n_data}, watermark={watermark}: LSN {lsn} \
                 (WAL-durable, redb-uncommitted) must be REPLAYED",
            );
        }
        assert_eq!(
            report2.records_skipped, watermark,
            "n_data={n_data}, watermark={watermark}: only records at/below the \
             watermark may be skipped",
        );
    }

    /// The S5 scenario, swept across several deterministic watermark/tail
    /// gaps: for each `(n_data, watermark)` the checkpoint's durable_lsn is
    /// the redb-committed watermark and recovery replays every uncommitted
    /// record. Extends the single-case
    /// `checkpoint_durable_lsn_is_redb_watermark_not_wal_tail` with wider
    /// coverage of the gap size.
    #[test]
    fn checkpoint_watermark_gap_replays_uncommitted_records() {
        for (n_data, watermark) in [(3, 1), (4, 2), (4, 3), (5, 1), (5, 4), (6, 3), (8, 5)] {
            assert_watermark_gap_replays(n_data, watermark);
        }
    }

    /// Randomized watermark/tail gaps over a handful of deterministic seeds:
    /// the same replay-never-skip invariant must hold for arbitrary gap
    /// positions, not just the hand-picked ones above.
    #[test]
    fn checkpoint_watermark_gap_replays_uncommitted_records_randomized() {
        // Deterministic xorshift64* — reproducible, no dependency.
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next = || {
            let mut x = state;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            state = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        for _ in 0..10 {
            // n_data in 3..=9; watermark in 1..n_data.
            let n_data = 3 + next() % 7;
            let watermark = 1 + next() % (n_data - 1);
            assert_watermark_gap_replays(n_data, watermark);
        }
    }

    /// The arena source answers "no vector", whatever the slot says.
    ///
    /// Even an occupied metadata slot has no vector region to read.
    #[test]
    fn the_arena_vector_source_returns_no_vector_for_a_live_slot() {
        let tmp = TempDir::new().unwrap();
        let arena_path = tmp.path().join("arena.bin");
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        let mut arena = ArenaFile::open(&arena_path, uuid, 8).expect("ArenaFile::open");
        {
            let s = arena.slot_mut(3);
            s.metadata.flags = brain_storage::arena::slot::flags::OCCUPIED;
            s.metadata.slot_version = 1;
            s.refresh_crc();
        }
        let source = ArenaSpaceVectorSource::new(Rc::new(RefCell::new(arena)));
        assert!(
            source.vector_at(3, 1).is_none(),
            "the arena holds no embedding, and a zeroed or stale slot read as \
             one would score against every cue",
        );
    }
}
