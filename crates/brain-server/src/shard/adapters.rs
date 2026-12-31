//! Background-worker source adapters wired to per-shard state.
//!
//! These shard adapters implement the worker source traits:
//!
//! - `RebuildSource`: feeds `HnswMaintenanceWorker` the active
//!   `(MemoryId, vector)` pairs for full rebuild.
//! - `WalRetentionSource`: tells `WalRetentionWorker` which segments
//!   are past `durable_lsn` and removes them.
//! - `CheckpointSource`: advances the durable replay point.
//! - `SnapshotSource`: takes, lists and deletes restorable backup bundles.
//! - `CacheEvictionSource`: always `DisabledCacheEvictionSource`. The
//!   process's `CueCache` has no age-based prune for an adapter to call,
//!   so `EmbedderCacheEvict` evicts nothing
//!   and `[workers] embedder_cache_eviction_interval_sec` only changes
//!   how often that no-op ticks.
//!
//! The snapshot adapter holds reactor-local shard state. WAL retention's
//! pin is shared with the blocking task that publishes the backup.

#![cfg(target_os = "linux")]
// `ShardSnapshotSource::run_checkpoint` holds immutable `borrow()` on
// `self.wal` across two `Wal::append(...).await` points. The single-
// threaded Glommio executor + the discipline that `borrow_mut` only
// runs at shutdown (after the scheduler drains) means a runtime panic
// is structurally impossible. See the shard module-level note for
// the full rationale.
#![allow(clippy::await_holding_refcell_ref)]

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::future::Future;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_core::{MemoryId, SlotIndex, SlotVersion};
use brain_index::{SharedHnsw, SpaceVectorSource, VECTOR_DIM};
use brain_metadata::memory_frames::{RebuildFrameError, RebuildFrameReader};
use brain_metadata::tables::memory::{decode_memory_row, RAW_MEMORIES_TABLE};
use brain_ops::RedbCommittedWatermark;
use brain_planner::SharedMetadataDb;
use brain_storage::arena::ArenaFile;
use brain_storage::layout::{ARENA_FILE, METADATA_DB_FILE};
use brain_storage::recovery::MetadataSink;
use brain_storage::wal::payload::{CheckpointBeginPayload, CheckpointEndPayload, WalPayload};
use brain_storage::wal::reader::WalReader;
use brain_storage::wal::record::{Lsn, WalRecord};
use brain_storage::wal::CheckpointFuture as WalCheckpointFuture;
use brain_storage::wal::Wal;
use brain_workers::hnsw_maint::{RebuildScan, RebuildSource, RebuildSourceError};
use brain_workers::snapshot::{
    DeleteFuture as SnapshotDeleteFuture, ListFuture as SnapshotListFuture, SnapshotDesc,
    SnapshotId, SnapshotSource, SnapshotSourceError, TakeFuture,
};
use brain_workers::wal_retention::{
    CheckpointDesc, CheckpointFuture as RetentionCheckpointFuture, DeleteFuture as WalDeleteFuture,
    SegmentDesc, SegmentListFuture, WalRetentionSource, WalRetentionSourceError,
};
use brain_workers::{CheckpointFuture, CheckpointSource, CheckpointSourceError, WalProgress};
use redb::ReadableTable;

use crate::shard::snapshot_bundle::{parse_snapshot_id, staging_dir, NewSnapshotManifest};
use crate::shard::snapshot_capture::{capture_tree, digest_tree};
#[cfg(test)]
use crate::shard::snapshot_manifest::{blake3_hex, FileDigest};
use crate::shard::snapshot_manifest::{SnapshotManifest, MANIFEST_FILE};

// ---------------------------------------------------------------------------
// EntityVectorIndex — expose the per-shard entity HNSW to the resolver's
// tier-3 embedding tie-break (brain-ops queries through the trait object).
// ---------------------------------------------------------------------------

/// Adapts the shard's `Arc<RwLock<EntityHnswIndex>>` to the object-safe
/// [`brain_index::EntityVectorIndex`] the resolve handler holds. Reads under a
/// short lock and returns an empty result on a wrong-width query or an empty
/// index, matching the resolver's "no in-band hit ⇒ create fallback" contract.
pub struct ShardEntityVectorIndex {
    index: std::sync::Arc<parking_lot::RwLock<brain_index::entity_hnsw::EntityHnswIndex>>,
}

impl ShardEntityVectorIndex {
    pub fn new(
        index: std::sync::Arc<parking_lot::RwLock<brain_index::entity_hnsw::EntityHnswIndex>>,
    ) -> Self {
        Self { index }
    }
}

impl brain_index::EntityVectorIndex for ShardEntityVectorIndex {
    fn search(&self, query: &[f32], k: usize) -> Vec<(brain_core::EntityId, f32)> {
        let Ok(vector) = <&[f32; VECTOR_DIM]>::try_from(query) else {
            return Vec::new();
        };
        let guard = self.index.read();
        if guard.is_empty() {
            return Vec::new();
        }
        guard.search(vector, k).unwrap_or_default()
    }

    fn insert(&self, entity_id: brain_core::EntityId, vector: &[f32]) {
        let Ok(vector) = <&[f32; VECTOR_DIM]>::try_from(vector) else {
            return;
        };
        let mut guard = self.index.write();
        if guard.contains(entity_id) {
            return;
        }
        if let Err(e) = guard.insert(entity_id, vector) {
            tracing::warn!(
                target: "brain_server::shard",
                ?entity_id,
                error = %e,
                "entity-HNSW insert failed; entity is durable but tier-3-unreachable until a rebuild",
            );
        }
    }
}

// ---------------------------------------------------------------------------
// RedbRebuildSource — enumerate live vectors from the authoritative redb store.
// ---------------------------------------------------------------------------

/// Scan live (active, non-hard-forgotten) memories and their sealed frames
/// for periodic and admin rebuilds and boot recovery (`recover_memory_index`).
/// Carry forward an existing graph vector only when the frame reader verifies
/// the row's binding and matching payload key.
///
/// A memory row has two durable homes, and a complete rebuild reads both. A
/// live write lands in its own namespace's store under `ns/<id>/`; WAL replay
/// applies into the shard store, which is what makes a crashed shard
/// restartable. So a rebuild over either one alone publishes a graph missing
/// the other's memories, and the index is shard-wide, so the scan gathers every
/// namespace plus the shard store and the caller publishes once.
///
/// **A namespace store's row wins** wherever a memory is in both. Replay runs
/// at boot and live writes follow it, so the namespace copy is the later one —
/// and a memory FORGOTten after a restart is tombstoned there while the shard
/// store still holds the active row replay wrote. Preferring the shard store
/// would put a forgotten memory back in the searchable graph.
///
/// Each store's scan runs under its own redb read txn (snapshot-isolated), so a
/// concurrent writer on the shard can't tear an enumeration. One bounded
/// segment-offset index is local to that scan. Cache churn or index overflow
/// retains the exact point-read fallback and its O(rows * frames) worst case.
pub struct RedbRebuildSource<const D: usize> {
    stores: brain_planner::executor::context::NamespaceStores,
    shard_root: PathBuf,
    read_index_budget_bytes: usize,
}

impl<const D: usize> RedbRebuildSource<D> {
    pub fn new(
        stores: brain_planner::executor::context::NamespaceStores,
        shard_root: PathBuf,
    ) -> Self {
        let read_index_budget_bytes = usize::try_from(
            (brain_core::bounds::active().metadata_page_cache_bytes / 64).min(64 * 1024),
        )
        .unwrap_or(0);
        Self {
            stores,
            shard_root,
            read_index_budget_bytes,
        }
    }
}

impl<const D: usize> RebuildSource<D> for RedbRebuildSource<D> {
    fn snapshot_vectors(&self) -> Result<RebuildScan<D>, RebuildSourceError> {
        // A rebuild replaces the live graph, so a store set missing one
        // namespace would publish that tenant's memories as unsearchable.
        // Refuse instead and leave the graph as it is.
        // A quarantined namespace is the one exception: it is left out because
        // it refuses every read until its quarantine lifts.
        let stores =
            crate::shard::rebuild::NamespaceSweep::complete(&self.stores, &self.shard_root)
                .map_err(RebuildSourceError::Failed)?;
        let shard_store = self.stores.shared().clone();
        let mut out = RebuildScan::new(Vec::new());
        // The first tenant row in sweep order claims each ID, including rows
        // excluded by the live-row filter. Replay contributes only unclaimed IDs.
        let mut claimed: std::collections::HashSet<[u8; 16]> = std::collections::HashSet::new();
        let scan = |metadata: &SharedMetadataDb,
                    claimed: &mut std::collections::HashSet<[u8; 16]>,
                    out: &mut RebuildScan<D>,
                    claim: bool|
         -> Result<(), RebuildSourceError> {
            let rtxn = metadata
                .read_txn()
                .map_err(|e| RebuildSourceError::Failed(format!("read_txn: {e}")))?;
            let table = rtxn
                .open_table(RAW_MEMORIES_TABLE)
                .map_err(|e| RebuildSourceError::Failed(format!("open memories: {e}")))?;
            let mut vectors =
                RebuildFrameReader::new(metadata, &rtxn, self.read_index_budget_bytes);
            for entry in table
                .iter()
                .map_err(|e| RebuildSourceError::Failed(format!("memories iter: {e}")))?
            {
                let (key_guard, row_guard) =
                    entry.map_err(|e| RebuildSourceError::Failed(format!("memories row: {e}")))?;
                let key = key_guard.value();
                let authoritative = if claim {
                    claimed.insert(key)
                } else {
                    !claimed.contains(&key)
                };
                if !authoritative {
                    continue;
                }
                let row = decode_memory_row(key, row_guard.value()).map_err(|source| {
                    RebuildSourceError::StoredRow {
                        store: metadata.path().to_owned(),
                        source,
                    }
                })?;
                // A tombstoned (inactive) or hard-forgotten memory must not
                // re-enter the searchable graph. This is the durable live-row
                // filter used by the metadata source.
                if !row.is_active() || row.is_hard_forgotten() {
                    continue;
                }

                let id = MemoryId::from_be_bytes(key);
                let vec = match vectors.read_for_rebuild(&row) {
                    Ok(Some(v)) => v,
                    Ok(None) => continue,
                    Err(error) => {
                        let carry_forward = matches!(&error, RebuildFrameError::VerifiedBinding(_));
                        tracing::debug!(
                            memory_id = %format_args!("{:032x}", id.raw()),
                            error = %error,
                            "memory HNSW vector read failed"
                        );
                        out.record_unreadable(carry_forward.then_some(id));
                        continue;
                    }
                };
                let mut v = [0.0_f32; D];
                // D == VECTOR_DIM in every shard monomorphisation; the min
                // guard keeps a mismatched const from panicking.
                let n = v.len().min(vec.len());
                v[..n].copy_from_slice(&vec[..n]);
                out.push_vector(id, v);
            }
            Ok(())
        };
        stores.try_visit(
            |_, metadata| scan(metadata, &mut claimed, &mut out, true),
            RebuildSourceError::Failed,
        )?;
        scan(&shard_store, &mut claimed, &mut out, false)?;
        Ok(out)
    }
}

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
/// scores comes from the pointer-selected sealed frame, the embedding's
/// durable home.
///
/// It takes the shared arena handle and drops it, so the shard's wiring is
/// unchanged and nothing holds a borrow across an `.await`.
pub struct ArenaSpaceVectorSource;

impl ArenaSpaceVectorSource {
    pub fn new(_arena: Rc<RefCell<ArenaFile>>) -> Self {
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

/// The oldest durable point still needed by an in-progress backup.
#[derive(Clone, Default)]
struct WalRetentionFloor(Arc<parking_lot::Mutex<BTreeMap<u64, usize>>>);

impl WalRetentionFloor {
    fn pin(&self, lsn: u64) -> WalRetentionPin {
        *self.0.lock().entry(lsn).or_default() += 1;
        WalRetentionPin {
            floor: self.clone(),
            lsn,
        }
    }

    fn limit(&self, durable: u64) -> u64 {
        self.0
            .lock()
            .first_key_value()
            .map_or(durable, |(&lsn, _)| durable.min(lsn))
    }
}

struct WalRetentionPin {
    floor: WalRetentionFloor,
    lsn: u64,
}

impl Drop for WalRetentionPin {
    fn drop(&mut self) {
        let mut pins = self.floor.0.lock();
        let count = pins.get_mut(&self.lsn).expect("the held pin is registered");
        *count -= 1;
        if *count == 0 {
            pins.remove(&self.lsn);
        }
    }
}

/// Backs `WalRetentionWorker` against the shard's on-disk WAL
/// directory.
///
/// `current_checkpoint` caps the live durable point at the oldest backup pin. `list_segments` opens a fresh `WalReader`
/// to enumerate headers (a directory walk + 4 KB header read per
/// segment). `delete_segment` is `std::fs::remove_file` — the worker
/// is expected to call it only with segment ids strictly below the
/// active segment.
pub struct WalDirRetentionSource {
    wal_dir: PathBuf,
    shard_uuid: [u8; 16],
    metadata: SharedMetadataDb,
    floor: WalRetentionFloor,
}

impl WalDirRetentionSource {
    fn new(
        wal_dir: PathBuf,
        shard_uuid: [u8; 16],
        metadata: SharedMetadataDb,
        floor: WalRetentionFloor,
    ) -> Self {
        Self {
            wal_dir,
            shard_uuid,
            metadata,
            floor,
        }
    }

    fn retention_lsn(&self) -> u64 {
        self.floor.limit(self.metadata.durable_lsn())
    }

    fn segment_path(&self, segment_seq: u64) -> PathBuf {
        // Mirrors brain_storage::wal::wal::segment_path. The WAL crate
        // doesn't export it (it's a module-private helper); we replicate
        // the format here: zero-padded 10-digit decimal.
        self.wal_dir.join(format!("{:010}.wal", segment_seq))
    }
}

impl WalRetentionSource for WalDirRetentionSource {
    fn current_checkpoint(&self) -> RetentionCheckpointFuture<'_> {
        Box::pin(async move {
            Ok(CheckpointDesc {
                durable_lsn: self.retention_lsn(),
            })
        })
    }

    fn list_segments(&self) -> SegmentListFuture<'_> {
        let dir = self.wal_dir.clone();
        let uuid = self.shard_uuid;
        Box::pin(async move {
            let durable_lsn = self.retention_lsn();
            let (tx, rx) = flume::bounded(1);
            glommio::spawn_local(async move {
                let listed =
                    brain_blocking::spawn(move || list_retention_segments(dir, uuid, durable_lsn))
                        .await;
                let _ = tx.send_async(listed).await;
            })
            .detach();
            rx.recv_async().await.map_err(|_| {
                WalRetentionSourceError::Failed("WAL segment listing ended without a result".into())
            })?
        })
    }

    fn delete_segment(&self, segment_id: u64) -> WalDeleteFuture<'_> {
        let path = self.segment_path(segment_id);
        Box::pin(async move {
            brain_blocking::spawn(move || match std::fs::remove_file(&path) {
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
            })
            .await
        })
    }
}

fn list_retention_segments(
    dir: PathBuf,
    uuid: [u8; 16],
    durable_lsn: u64,
) -> Result<Vec<SegmentDesc>, WalRetentionSourceError> {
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
}

// ---------------------------------------------------------------------------
// SnapshotSource — checkpoint the arena and generation stores, then copy.
// ---------------------------------------------------------------------------

/// Backs replay checkpoints and backup bundles against the same shard state.
///
/// Snapshot directory layout:
///
/// ```text
///   <shard>/snapshots/<snapshot_id>/
///     arena.bin, metadata.redb, shard.uuid, namespaces.catalog
///     wal/<segment>.wal
///     ns/<uuid>/metadata.redb, keystore/…, spaces/<space>/…
///     hnsw.{graph,data,brain} and derived HNSW snapshots
///     manifest.json
/// ```
///
/// A backup checkpoints the shard, pins WAL retention at the durable point
/// in its shard metadata image, and begins a point-in-time arena image. Replay
/// checkpoints can proceed once these capture boundaries are set. The later
/// generation images include at least that durable point, and the WAL tail
/// captured after them supplies replay above it. Publication verifies
/// completeness, hashes the durable files and syncs the bundle before rename.
/// HNSW snapshots carry the bundle's durable point for index recovery.
///
///
/// The shard's `durable_lsn` covers redb commits through the sampled applied
/// watermark that the checkpoint has made durable. Recovery replays the WAL
/// above `durable_lsn`. `arena.bin` is a derived at-rest image, never the
/// sole home of anything recovery needs. A live memory's embedding is
/// committed to sealed frames on the ENCODE ack path, arena slot
/// contents are materialised only by WAL replay, and every HNSW rebuild — at
/// boot and at runtime — enumerates redb. The checkpoint flush guarantees
/// that every arena write made on the shard reactor before the checkpoint — the
/// allocator's pending-write flags and the slot contents materialised by a
/// previous replay — is on stable storage. Arena writes run only on the shard
/// reactor, and the checkpoint samples the applied watermark immediately
/// after the msync, before awaiting generation persistence.
pub struct ShardSnapshotSource {
    shard_uuid: [u8; 16],
    snapshots_root: PathBuf,
    wal_dir: PathBuf,
    arena: Rc<RefCell<ArenaFile>>,
    wal: Rc<RefCell<Option<Wal>>>,
    metadata: SharedMetadataDb,
    /// Namespace→store resolution. The derived snapshots' currency proofs read
    /// the per-namespace stores, never `metadata` above: that one holds the
    /// namespace registry and no tenant row, so a proof taken over it would
    /// certify an empty index as current and a restore would serve it.
    /// Resolved at checkpoint time rather than held as a list, because a
    /// namespace can be provisioned after the shard started.
    tenant_stores: brain_planner::executor::context::NamespaceStores,
    shard_root: PathBuf,
    hnsw: SharedHnsw,
    /// The derived HNSW indexes whose snapshots ride in the same bundle as
    /// the memory graph's.
    derived: crate::shard::rebuild::DerivedIndexes,
    next_checkpoint_id: Cell<Option<u64>>,
    snapshot_id_persist: Rc<glommio::sync::Semaphore>,
    backup_runs: Rc<glommio::sync::Semaphore>,
    bundle_exclusion: Rc<glommio::sync::Semaphore>,
    wal_retention_floor: WalRetentionFloor,
    /// The applied redb prefix. A checkpoint makes this sampled prefix
    /// durable, clamped to the WAL tail sampled at CHECKPOINT_BEGIN.
    redb_committed_watermark: RedbCommittedWatermark,
    /// Log bytes appended before the last checkpoint BEGIN used for byte
    /// accounting. A restart may replay bytes appended after it.
    checkpoint_began_at_appended: Cell<u64>,
    /// Replay bytes before the accounting baseline. At boot this is the
    /// startup replay estimate. After a checkpoint it is the unapplied gap
    /// before CHECKPOINT_BEGIN.
    checkpoint_carry_bytes: Cell<u64>,
}

// Allocated ids survive snapshot deletion and restore; losing this marker leaves
// only surviving directories as evidence, so deleted ids can be reused. A reused
// id is destructive rather than cosmetic: a snapshot directory name IS the id,
// `reflink_or_copy` truncates an existing destination, and restore verifies only
// the shard uuid and the bundle digest — so the second holder of an id overwrites
// the first, and an external reference to it verifies clean against other bytes.
const SNAPSHOT_ID_HIGH_WATER_FILE: &str = "snapshot-id-high-water";

struct CompletedCheckpoint {
    id: u64,
    started: u64,
}

#[derive(Clone, Copy)]
enum CheckpointMode {
    Replay,
    Backup,
}

impl CheckpointMode {
    async fn append(
        self,
        wal: &Wal,
        record: WalRecord,
    ) -> Result<Lsn, brain_storage::wal::WalError> {
        match self {
            Self::Replay => wal.append_checkpoint_marker(record).await,
            Self::Backup => wal.append(record).await,
        }
    }
}

impl ShardSnapshotSource {
    #[allow(clippy::too_many_arguments)]
    pub async fn new(
        shard_uuid: [u8; 16],
        snapshots_root: PathBuf,
        metadata_path: PathBuf,
        arena: Rc<RefCell<ArenaFile>>,
        wal: Rc<RefCell<Option<Wal>>>,
        metadata: SharedMetadataDb,
        tenant_stores: brain_planner::executor::context::NamespaceStores,
        hnsw: SharedHnsw,
        redb_committed_watermark: RedbCommittedWatermark,
        derived: crate::shard::rebuild::DerivedIndexes,
    ) -> Result<Self, CheckpointSourceError> {
        // metadata.redb lives at the shard root; the WAL directory is a
        // sibling. Derive it through ShardPaths so the snapshot bundle's
        // WAL-tail copy reads from the same layout the writer uses.
        let wal_dir = metadata_path
            .parent()
            .map(|root| brain_storage::ShardPaths::at(root).wal_dir())
            .unwrap_or_else(|| metadata_path.clone());
        let shard_root = metadata_path
            .parent()
            .map_or_else(|| metadata_path.clone(), std::path::Path::to_path_buf);
        let next_id = {
            let root = snapshots_root.clone();
            let metadata = metadata.clone();
            brain_blocking::spawn(move || {
                let id_error =
                    |error| CheckpointSourceError::Failed(format!("read snapshot IDs: {error}"));
                let high_water = read_snapshot_high_water(&root.join(SNAPSHOT_ID_HIGH_WATER_FILE))
                    .map_err(id_error)?;
                let scanned = scan_max_snapshot_id(&root).map_err(id_error)?;
                let recorded = metadata.last_checkpoint_id().map_err(|error| {
                    CheckpointSourceError::Failed(format!("read last checkpoint ID: {error}"))
                })?;
                Ok::<_, CheckpointSourceError>(
                    high_water
                        .max(scanned)
                        .max(recorded.unwrap_or(0))
                        .checked_add(1),
                )
            })
            .await?
        };
        Ok(Self {
            shard_uuid,
            snapshots_root,
            wal_dir,
            arena,
            wal,
            metadata,
            tenant_stores,
            shard_root,
            hnsw,
            derived,
            next_checkpoint_id: Cell::new(next_id),
            snapshot_id_persist: Rc::new(glommio::sync::Semaphore::new(1)),
            // Serialize backups and protect their metadata and arena capture boundary.
            backup_runs: Rc::new(glommio::sync::Semaphore::new(1)),
            bundle_exclusion: Rc::new(glommio::sync::Semaphore::new(1)),
            wal_retention_floor: WalRetentionFloor::default(),
            redb_committed_watermark,
            checkpoint_began_at_appended: Cell::new(0),
            checkpoint_carry_bytes: Cell::new(0),
        })
    }

    pub fn wal_retention_source(&self) -> WalDirRetentionSource {
        WalDirRetentionSource::new(
            self.wal_dir.clone(),
            self.shard_uuid,
            self.metadata.clone(),
            self.wal_retention_floor.clone(),
        )
    }

    /// Counts `bytes` of log that boot replayed toward the next restart's
    /// replay, until this process completes a checkpoint.
    #[must_use]
    pub fn with_boot_replay_bytes(self, bytes: u64) -> Self {
        self.checkpoint_carry_bytes.set(bytes);
        self
    }

    fn next_ckpt_id(&self) -> Result<u64, CheckpointSourceError> {
        let id = self
            .next_checkpoint_id
            .get()
            .ok_or_else(|| CheckpointSourceError::Failed("checkpoint ID space exhausted".into()))?;
        self.next_checkpoint_id.set(id.checked_add(1));
        Ok(id)
    }

    async fn persist_bundle_id(&self, id: u64) -> Result<(), SnapshotSourceError> {
        let permit = self
            .snapshot_id_persist
            .acquire_static_permit(1)
            .await
            .map_err(|e| {
                SnapshotSourceError::Failed(format!("persist snapshot id high-water mark: {e}"))
            })?;
        let root = self.snapshots_root.clone();
        #[cfg(test)]
        let reactor_thread = std::thread::current().id();

        // One persist runs at a time, even after a snapshot caller is canceled, and the
        // persisted high-water mark only grows.
        glommio::spawn_local(async move {
            let _permit = permit;
            brain_blocking::spawn(move || {
                #[cfg(test)]
                assert_ne!(std::thread::current().id(), reactor_thread);
                persist_snapshot_high_water(&root, id)
            })
            .await
        })
        .detach()
        .await
        .ok_or_else(|| {
            SnapshotSourceError::Failed(
                "persist snapshot id high-water mark: persistence task ended without a result"
                    .into(),
            )
        })?
        .map_err(|e| {
            SnapshotSourceError::Failed(format!("persist snapshot id high-water mark: {e}"))
        })
    }

    fn snapshot_dir(&self, id: SnapshotId) -> PathBuf {
        self.snapshots_root.join(format!("{:020}", id.0))
    }
}

fn read_snapshot_high_water(path: &std::path::Path) -> std::io::Result<u64> {
    match std::fs::read_to_string(path) {
        Ok(value) => value
            .trim()
            .parse()
            .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(error) => Err(error),
    }
}

fn persist_snapshot_high_water(root: &std::path::Path, id: u64) -> std::io::Result<()> {
    use std::io::Write;

    let path = root.join(SNAPSHOT_ID_HIGH_WATER_FILE);
    if read_snapshot_high_water(&path)? >= id {
        return Ok(());
    }

    std::fs::create_dir_all(root)?;
    let temporary = root.join(format!("{SNAPSHOT_ID_HIGH_WATER_FILE}.tmp"));
    let mut file = std::fs::File::create(&temporary)?;
    writeln!(file, "{id}")?;
    file.sync_all()?;
    std::fs::rename(&temporary, path)?;
    sync_path(root)?;
    if let Some(parent) = root.parent() {
        sync_path(parent)?;
    }
    Ok(())
}

fn sync_path(path: &std::path::Path) -> std::io::Result<()> {
    std::fs::File::open(path)?.sync_all()
}

/// Sync the staged files and nested directories before writing the manifest.
fn sync_snapshot_contents(dir: &std::path::Path) -> std::io::Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if entry.file_type()?.is_dir() {
            sync_snapshot_contents(&path)?;
        }
        sync_path(&path)?;
    }
    Ok(())
}

/// A staging directory exists only while its snapshot is being built or after a crash.
struct SnapshotStagingDir {
    path: PathBuf,
    published: bool,
}

impl SnapshotStagingDir {
    fn create(path: PathBuf) -> Result<Self, SnapshotSourceError> {
        std::fs::create_dir(&path).map_err(|e| {
            SnapshotSourceError::Failed(format!("create_dir {}: {e}", path.display()))
        })?;
        Ok(Self {
            path,
            published: false,
        })
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn publish(mut self, final_dir: &Path) -> std::io::Result<()> {
        std::fs::rename(&self.path, final_dir)?;
        self.published = true;
        Ok(())
    }
}

impl Drop for SnapshotStagingDir {
    fn drop(&mut self) {
        if self.published {
            return;
        }
        let path = &self.path;
        match std::fs::remove_dir_all(path) {
            Ok(()) => tracing::debug!(path = %path.display(), "removed snapshot staging directory"),
            Err(error) => tracing::warn!(
                path = %path.display(),
                %error,
                "snapshot staging cleanup failed"
            ),
        }
    }
}

fn publish_snapshot_bundle(
    staging: SnapshotStagingDir,
    manifest: &SnapshotManifest,
    final_dir: &Path,
    snapshots_root: &Path,
    snap_id: SnapshotId,
    sync_root: impl FnOnce(&Path) -> std::io::Result<()>,
) -> Result<(), SnapshotSourceError> {
    let dir = staging.path();
    sync_snapshot_contents(dir).map_err(|e| {
        SnapshotSourceError::Failed(format!("sync snapshot files in {}: {e}", dir.display()))
    })?;
    let manifest_path = dir.join(MANIFEST_FILE);
    manifest
        .write_to(&manifest_path)
        .map_err(|e| SnapshotSourceError::Failed(format!("write manifest: {e}")))?;
    sync_path(&manifest_path)
        .and_then(|()| sync_path(dir))
        .map_err(|e| {
            SnapshotSourceError::Failed(format!("sync manifest in {}: {e}", dir.display()))
        })?;
    staging.publish(final_dir).map_err(|e| {
        SnapshotSourceError::Failed(format!("publish snapshot {}: {e}", final_dir.display()))
    })?;
    sync_root(snapshots_root).map_err(|e| {
        SnapshotSourceError::Failed(format!(
            "sync snapshots root {} after publishing snapshot {}: {e}",
            snapshots_root.display(),
            snap_id.0
        ))
    })
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// The highest numeric bundle ID. A missing snapshots root holds no bundles.
fn scan_max_snapshot_id(root: &Path) -> std::io::Result<u64> {
    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => return Err(error),
    };
    let mut max_id = 0;
    for entry in entries {
        let entry = entry?;
        if entry.file_type()?.is_dir() {
            if let Some(id) = entry.file_name().to_str().and_then(parse_snapshot_id) {
                max_id = max_id.max(id);
            }
        }
    }
    Ok(max_id)
}

impl ShardSnapshotSource {
    async fn run_checkpoint(
        &self,
        mode: CheckpointMode,
    ) -> Result<CompletedCheckpoint, CheckpointSourceError> {
        let acquire_exclusion = || async {
            self.bundle_exclusion
                .acquire_static_permit(1)
                .await
                .map_err(|error| {
                    CheckpointSourceError::Failed(format!("acquire checkpoint permit: {error}"))
                })
        };
        let exclusion = match mode {
            CheckpointMode::Replay => Some(acquire_exclusion().await?),
            // A backup marker can roll the WAL and enter the replay barrier.
            CheckpointMode::Backup => None,
        };
        let ckpt_id = self.next_ckpt_id()?;
        let started = now_unix_nanos();

        // CHECKPOINT_BEGIN.
        let target_lsn_hint: u64;
        let began_at_appended: u64;
        let before_begin_lsn: u64;
        {
            let wal_guard = self.wal.borrow();
            let wal = match wal_guard.as_ref() {
                Some(w) => w,
                None => {
                    return Err(CheckpointSourceError::Failed(
                        "wal not initialised (shutdown?)".into(),
                    ));
                }
            };
            let payload = WalPayload::CheckpointBegin(CheckpointBeginPayload {
                checkpoint_id: ckpt_id,
                started_at_unix_nanos: started,
            });
            let record = WalRecord::from_typed(Lsn(0), 0, started, 0, &payload);
            began_at_appended = wal.appended_bytes();
            before_begin_lsn = wal.next_lsn().saturating_sub(1);
            mode.append(wal, record)
                .await
                .map_err(|e| CheckpointSourceError::Failed(format!("checkpoint begin: {e}")))?;
            target_lsn_hint = wal.next_lsn().saturating_sub(1);
        }

        // The flush covers the arena extent and applied prefix sampled before
        // it starts. Writes applied while the flush is running stay replayable.
        let (flush, arena_capacity_at_checkpoint) = {
            let arena = self.arena.borrow();
            (arena.msync_task(), arena.capacity_slots())
        };
        let covered = self.redb_committed_watermark.load();
        brain_blocking::spawn(flush)
            .await
            .map_err(|error| CheckpointSourceError::Failed(format!("arena msync_all: {error}")))?;

        let applied_through = self.redb_committed_watermark.load().min(covered);
        let checkpoint = self.metadata.checkpoint_durability().clone();
        let wal_dir = self.wal_dir.clone();
        let shard_uuid = self.shard_uuid;
        let (checkpoint_durable_lsn, carry_bytes) = brain_blocking::spawn(move || {
            checkpoint
                .persist()
                .map_err(|error| CheckpointSourceError::Failed(error.to_string()))?;
            let durable_lsn = applied_through.min(target_lsn_hint);
            let carry_bytes = log_gap_bytes(&wal_dir, shard_uuid, durable_lsn, before_begin_lsn);
            Ok::<_, CheckpointSourceError>((durable_lsn, carry_bytes))
        })
        .await?;

        // CHECKPOINT_END.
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
                    return Err(CheckpointSourceError::Failed(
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
            mode.append(wal, record)
                .await
                .map_err(|e| CheckpointSourceError::Failed(format!("checkpoint end: {e}")))?
                .raw()
        };

        // The checkpoint becomes the recovery target here: the row is
        // durable in metadata before the durable point it promises is
        // reported, so WAL retention retires a segment only once every
        // record in it is recoverable without the log.
        let exclusion = match exclusion {
            Some(permit) => permit,
            None => acquire_exclusion().await?,
        };
        let metadata = self.metadata.clone();
        let record_error =
            |error| CheckpointSourceError::Failed(format!("record checkpoint end: {error}"));
        glommio::spawn_local(async move {
            let _exclusion = exclusion;
            brain_blocking::spawn(move || {
                metadata.note_checkpoint_begin(ckpt_id, started);
                metadata.record_checkpoint_end(end_lsn, completed_at, &end_payload)
            })
            .await
            .map_err(record_error)
        })
        .detach()
        .await
        .ok_or_else(|| {
            CheckpointSourceError::Failed("checkpoint recording ended without a result".into())
        })??;
        // A later BEGIN may complete first. Keep the newest usable baseline.
        if let Some(bytes) = carry_bytes {
            if began_at_appended >= self.checkpoint_began_at_appended.get() {
                self.checkpoint_began_at_appended.set(began_at_appended);
                self.checkpoint_carry_bytes.set(bytes);
            }
        }

        Ok(CompletedCheckpoint {
            id: ckpt_id,
            started,
        })
    }
}

impl CheckpointSource for ShardSnapshotSource {
    fn checkpoint(&self) -> CheckpointFuture<'_> {
        Box::pin(async move {
            self.run_checkpoint(CheckpointMode::Replay)
                .await
                .map(|_| ())
        })
    }

    fn wal_progress(&self) -> WalProgress {
        let appended_bytes = self
            .wal
            .borrow()
            .as_ref()
            .map_or(0, brain_storage::wal::Wal::appended_bytes);
        WalProgress {
            appended_bytes,
            since_checkpoint_bytes: self.checkpoint_carry_bytes.get().saturating_add(
                appended_bytes.saturating_sub(self.checkpoint_began_at_appended.get()),
            ),
        }
    }
}

struct SnapshotCut {
    durable_lsn: u64,
    metadata_capture: Duration,
    permit_held: Duration,
}

impl SnapshotCut {
    fn log(&self, span: &tracing::Span) {
        tracing::debug!(
            parent: span,
            durable_lsn = self.durable_lsn,
            metadata_capture_us = self.metadata_capture.as_micros() as u64,
            capture_permit_us = self.permit_held.as_micros() as u64,
            "backup recovery point captured"
        );
    }
}

impl ShardSnapshotSource {
    async fn take_snapshot_with<F: Future<Output = ()> + 'static>(
        &self,
        after_cut: impl FnOnce(SnapshotCut) -> F + 'static,
    ) -> Result<SnapshotId, SnapshotSourceError> {
        let backup = self
            .backup_runs
            .acquire_static_permit(1)
            .await
            .map_err(|e| SnapshotSourceError::Failed(format!("acquire backup permit: {e}")))?;
        let CompletedCheckpoint {
            id: ckpt_id,
            started,
        } = self
            .run_checkpoint(CheckpointMode::Backup)
            .await
            .map_err(|error| SnapshotSourceError::Failed(error.to_string()))?;
        self.persist_bundle_id(ckpt_id).await?;
        let snap_id = SnapshotId(ckpt_id);
        let final_dir = self.snapshot_dir(snap_id);
        let snapshots_root = self.snapshots_root.clone();
        let metadata = self.metadata.clone();
        let shard_uuid = self.shard_uuid;
        let hnsw = self.hnsw.clone();
        let tenant_stores = self.tenant_stores.clone();
        let shard_root = self.shard_root.clone();
        let derived = self.derived.clone();
        let snapshot_span = tracing::Span::current();
        let arena = self.arena.clone();
        let bundle_exclusion = self.bundle_exclusion.clone();
        let floor = self.wal_retention_floor.clone();
        glommio::spawn_local(async move {
            // The backup permit and WAL pin live until the detached task
            // publishes or discards the staged image.
            let _backup = backup;
            // No durable file is removed from before the first store image
            // until the tree copy ends, so every file an image names is copied.
            let fence = {
                let checkpoint = metadata.checkpoint_durability().clone();
                brain_blocking::spawn(move || checkpoint.capture_fence().hold()).await
            };
            let exclusion = bundle_exclusion
                .acquire_static_permit(1)
                .await
                .map_err(|error| {
                    SnapshotSourceError::Failed(format!("acquire capture permit: {error}"))
                })?;
            let held_since = Instant::now();
            let durable_lsn = metadata.durable_lsn();
            let retention = floor.pin(durable_lsn);
            let (staging, arena_target, metadata_capture) = {
                let final_dir = final_dir.clone();
                let shard_root = shard_root.clone();
                let checkpoint = metadata.checkpoint_durability().clone();
                brain_blocking::spawn(move || {
                    let staging = SnapshotStagingDir::create(staging_dir(&final_dir))?;
                    let before = Instant::now();
                    checkpoint
                        .capture_store(
                            &shard_root.join(METADATA_DB_FILE),
                            &staging.path().join(METADATA_DB_FILE),
                        )
                        .map_err(|error| SnapshotSourceError::Failed(error.to_string()))?;
                    let elapsed = before.elapsed();
                    let target = std::fs::File::create_new(staging.path().join(ARENA_FILE))
                        .map_err(|error| {
                            SnapshotSourceError::Failed(format!("stage arena: {error}"))
                        })?;
                    Ok::<_, SnapshotSourceError>((staging, target, elapsed))
                })
                .await?
            };
            let arena_image = arena
                .borrow()
                .begin_capture(arena_target)
                .map_err(|error| {
                    SnapshotSourceError::Failed(format!("begin arena capture: {error}"))
                })?;
            drop(exclusion);
            let cut = SnapshotCut {
                durable_lsn,
                metadata_capture,
                permit_held: held_since.elapsed(),
            };
            cut.log(&snapshot_span);
            after_cut(cut).await;
            brain_blocking::spawn(move || {
                let _retention = retention;
                let _entered = snapshot_span.enter();
                let dir = staging.path();
                let files = capture_tree(
                    &shard_root,
                    dir,
                    metadata.checkpoint_durability(),
                    shard_uuid,
                    durable_lsn,
                    arena_image,
                )
                .map_err(|error| {
                    SnapshotSourceError::Failed(format!("capture durable tree: {error}"))
                })?;
                drop(fence);

                // 7. HNSW snapshot (graph + data + brain wrapper). Writes
                //    three files under `dir` with basename "hnsw"; per
                //    SD-4.5-1, `hnsw_rs::file_dump` is a 2-file format and
                //    the wrapper carries shard_uuid + durable_lsn + the
                //    BLAKE3 footer.
                let memory_graph_present = hnsw
                    .save_snapshot(dir, "hnsw", durable_lsn, shard_uuid)
                    .map_err(|e| SnapshotSourceError::Failed(format!("hnsw save_snapshot: {e}")))?;
                // The derived snapshots are caches over rows this bundle already
                // captured, so a sweep that cannot be completed costs the bundle
                // nothing but the snapshots: the restore rebuilds them from rows.
                // A quarantined namespace makes the currency proof ineligible,
                // so the bundle never records its rows as absent.
                match crate::shard::rebuild::NamespaceSweep::complete(&tenant_stores, &shard_root) {
                    Ok(stores) => crate::shard::rebuild::save_derived_snapshots(
                        dir,
                        shard_uuid,
                        durable_lsn,
                        &stores,
                        &derived,
                    ),
                    Err(reason) => tracing::debug!(
                        %reason,
                        "derived HNSW snapshots skipped: the per-namespace stores could not be \
                         swept completely",
                    ),
                }

                let files = digest_tree(dir, files).map_err(|error| {
                    SnapshotSourceError::Failed(format!("digest durable tree: {error}"))
                })?;

                let manifest = SnapshotManifest::new(
                    durable_lsn,
                    ckpt_id,
                    hex_lower(&shard_uuid),
                    started,
                    files,
                    memory_graph_present,
                );
                publish_snapshot_bundle(
                    staging,
                    &manifest,
                    &final_dir,
                    &snapshots_root,
                    snap_id,
                    sync_path,
                )?;
                Ok(snap_id)
            })
            .await
        })
        .detach()
        .await
        .ok_or_else(|| SnapshotSourceError::Failed("backup task ended without a result".into()))?
    }
}

impl SnapshotSource for ShardSnapshotSource {
    fn take_snapshot(&self) -> TakeFuture<'_> {
        Box::pin(self.take_snapshot_with(|_| async {}))
    }

    fn list_snapshots(&self) -> SnapshotListFuture<'_> {
        let root = self.snapshots_root.clone();
        Box::pin(async move {
            brain_blocking::spawn(move || {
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
                    let Some(id_u64) = entry.file_name().to_str().and_then(parse_snapshot_id)
                    else {
                        continue;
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
            .await
        })
    }

    fn delete_snapshot(&self, id: SnapshotId) -> SnapshotDeleteFuture<'_> {
        let dir = self.snapshot_dir(id);
        Box::pin(brain_blocking::spawn(
            move || match std::fs::remove_dir_all(&dir) {
                Ok(()) => Ok(()),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
                Err(e) => Err(SnapshotSourceError::Failed(format!(
                    "remove_dir_all {}: {e}",
                    dir.display()
                ))),
            },
        ))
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
/// The returned LSN is the applied prefix sampled before the checkpoint
/// began and made recoverable by the source.
pub struct ShardCheckpointBarrier {
    source: Rc<dyn CheckpointSource>,
    redb_committed_watermark: RedbCommittedWatermark,
}

impl brain_storage::wal::CheckpointBarrier for ShardCheckpointBarrier {
    fn checkpoint(&self) -> WalCheckpointFuture<'_> {
        Box::pin(async move {
            let applied = self.redb_committed_watermark.load();
            self.source.checkpoint().await.map_err(|e| e.to_string())?;
            Ok(applied)
        })
    }
}

/// Install the checkpoint `wal` forces once it outgrows its retention bound.
/// The shared log retires segments through the shard-wide durable point.
pub fn install_wal_checkpoint_barrier(
    wal: &Wal,
    source: Rc<dyn CheckpointSource>,
    redb_committed_watermark: RedbCommittedWatermark,
) {
    wal.install_checkpoint_barrier(Rc::new(ShardCheckpointBarrier {
        source,
        redb_committed_watermark,
    }));
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Count the WAL above the checkpoint watermark that predates BEGIN.
fn log_gap_bytes(dir: &Path, shard_uuid: [u8; 16], durable: u64, before_begin: u64) -> Option<u64> {
    if durable >= before_begin {
        return Some(0);
    }
    let mut records = WalReader::iter_from(dir, shard_uuid, durable + 1).ok()?;
    let mut bytes = 0u64;
    for expected in durable + 1..=before_begin {
        let record = records.next()?.ok()?;
        if record.lsn.raw() != expected {
            return None;
        }
        bytes = bytes.saturating_add(record.encoded_len() as u64);
    }
    Some(bytes)
}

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

#[cfg(test)]
mod tests {
    use super::*;
    use brain_embed::VECTOR_DIM;
    use brain_metadata::MetadataDb;
    use brain_storage::layout::{NAMESPACE_CATALOG_FILE, SHARD_UUID_FILE, SNAPSHOTS_DIR, WAL_DIR};
    use brain_storage::wal::{Wal, WalConfig};
    use brain_storage::ShardPaths;
    use glommio::LocalExecutorBuilder;
    use std::sync::{Arc, Mutex};
    use tempfile::TempDir;

    struct TestLogWriter(Arc<Mutex<Vec<u8>>>);

    impl std::io::Write for TestLogWriter {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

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

    // ---- RedbRebuildSource ------------------------------------------------

    #[test]
    fn corrupt_memory_row_refuses_boot_vector_scan() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        let path = brain_storage::ShardPaths::at(&root).metadata_db();
        let metadata = Arc::new(MetadataDb::open(&path).unwrap());
        let key = [0xab; 16];
        let txn = metadata.write_txn().unwrap();
        {
            let mut table = txn.open_table(RAW_MEMORIES_TABLE).unwrap();
            table.insert(key, &[0xff][..]).unwrap();
        }
        txn.commit().unwrap();

        let source = RedbRebuildSource::<VECTOR_DIM>::new(test_resolver(&metadata), root);
        let Err(RebuildSourceError::StoredRow { store, source }) = source.snapshot_vectors() else {
            panic!("the boot scan must return a stored row error");
        };
        assert_eq!(store, path);
        assert!(source.to_string().contains("memories"));
        assert!(source.to_string().contains(&format!("{key:02x?}")));
        assert!(std::error::Error::source(&source).is_some());
    }

    /// The runtime rebuild source must enumerate the durable redb store, not
    /// the arena: a memory encoded in the current run has its vector in redb
    /// (written on the ENCODE ack path) but never in the arena (populated only
    /// by WAL recovery). This proves the source returns exactly the live
    /// (active, vector-bearing) memories and skips tombstoned rows and rows
    /// with no stored vector.
    ///
    /// The rows are seeded in the **per-namespace** store, which is where the
    /// writer puts them, and the shard store is left empty: a source reading
    /// the shard store returns nothing and publishing that empties the memory
    /// graph on the first maintenance rebuild.
    #[test]
    fn redb_rebuild_source_enumerates_live_same_run_memories() {
        use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
        use brain_metadata::tables::memory::{flags, MemoryMetadata, MEMORIES_TABLE};
        use brain_planner::executor::context::NamespaceStores;

        let tmp = TempDir::new().unwrap();
        let shard_root = tmp.path().to_path_buf();
        let md_path = brain_storage::ShardPaths::at(&shard_root).metadata_db();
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
            .get(NamespaceId::SYSTEM)
            .expect("the namespace store opens");

        let space: SpaceId = [0u8; 16].into();
        let row = |namespace, slot: u64| {
            MemoryMetadata::new_active(
                MemoryId::pack(0, slot, 1),
                namespace,
                space,
                SessionId(1),
                slot,
                1,
                None,
                brain_core::TrustTier::Asserted,
                MemoryKind::Episodic,
                [0u8; 16],
                0.5,
                8,
                1_700_000_000_000_000_000,
            )
        };
        let live_vec = |first: f32| {
            let mut v = vec![0.0_f32; VECTOR_DIM];
            v[0] = first;
            v
        };

        // slot 1 + 2: active vectors in one physical frame.
        // slot 3: tombstoned with a vector.
        // slot 4: active with no vector.
        let grouped_segment = {
            let wtxn = metadata.write_txn().expect("write_txn");
            {
                let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open memories");
                let m1 = row(NamespaceId::SYSTEM, 1);
                let m2 = row(NamespaceId::SYSTEM, 2);
                let mut m3 = row(NamespaceId::SYSTEM, 3);
                m3.set_flag(flags::ACTIVE, false);
                let m4 = row(NamespaceId::SYSTEM, 4);
                t.insert(&m1.memory_id_bytes, &m1).unwrap();
                t.insert(&m2.memory_id_bytes, &m2).unwrap();
                t.insert(&m3.memory_id_bytes, &m3).unwrap();
                t.insert(&m4.memory_id_bytes, &m4).unwrap();
            }
            use brain_storage::frames::{pipeline::FrameAppender, writer::FrameKey};
            use brain_storage::layout::SpacePaths;

            let scope =
                brain_metadata::RowScope::from_bytes(NamespaceId::SYSTEM.into(), space.into());
            let paths = SpacePaths::at(metadata.path().parent().unwrap(), space);
            let keys = metadata.subject_keys(scope).unwrap();
            let crypto = brain_metadata::FrameCrypto::new(scope, &*keys);
            let key = FrameKey {
                space,
                subject: None,
            };
            let mut appender =
                FrameAppender::open(paths.clone(), space, "memory_embedding").unwrap();
            for (slot, first) in [(1u64, 0.25_f32), (2, 0.5)] {
                let id = MemoryId::pack(0, slot, 1);
                let vector: [f32; VECTOR_DIM] = live_vec(first).try_into().unwrap();
                assert!(appender
                    .push(&crypto, key, id.raw(), vector)
                    .unwrap()
                    .is_empty());
            }
            let placements = appender.flush(&crypto).unwrap();
            assert_eq!(placements.len(), 2);
            assert_eq!(placements[0].segment, placements[1].segment);
            assert_eq!(placements[0].frame_offset, placements[1].frame_offset);
            assert_ne!(placements[0].row_index, placements[1].row_index);
            let segment = paths.vector_segment(placements[0].segment);
            for placement in placements {
                let id = MemoryId::from_be_bytes(placement.row_id.to_be_bytes());
                let pointer = brain_metadata::VectorPointer::new(
                    placement.segment,
                    placement.frame_offset,
                    placement.row_index,
                    brain_metadata::SealedUnder::Space,
                )
                .unwrap();
                brain_metadata::memory_vector_pointer_put(&wtxn, id, pointer).unwrap();
            }
            drop(appender);
            brain_metadata::memory_frames::append_memory_frame(
                &metadata,
                &wtxn,
                MemoryId::pack(0, 3, 1),
                live_vec(0.75).as_slice().try_into().unwrap(),
            )
            .unwrap();
            wtxn.commit().expect("commit");
            segment
        };

        // The shard store is where WAL replay applies, so it holds two kinds
        // of row and the rebuild must treat them differently.
        //
        // slot 9: replay-only — no namespace store has it, so it is the sole
        //         home of a live memory and must be returned.
        // slot 3: a replayed copy of a row the namespace store has TOMBSTONED,
        //         which is what a FORGET after a restart leaves behind. The
        //         namespace store's row wins, so this one must not resurrect it.
        {
            let wtxn = shard_store.write_txn().expect("write_txn");
            {
                let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open memories");
                let replay_only = row(NamespaceId::SYSTEM, 9);
                let forgotten_live = row(NamespaceId::SYSTEM, 3);
                t.insert(&replay_only.memory_id_bytes, &replay_only)
                    .unwrap();
                t.insert(&forgotten_live.memory_id_bytes, &forgotten_live)
                    .unwrap();
            }
            for (slot, first) in [(9u64, 0.9_f32), (3, 0.75)] {
                let id = MemoryId::pack(0, slot, 1);
                brain_metadata::memory_frames::append_memory_frame(
                    &shard_store,
                    &wtxn,
                    id,
                    live_vec(first).as_slice().try_into().unwrap(),
                )
                .expect("seed vector");
            }
            wtxn.commit().expect("commit");
        }

        let source = Arc::new(RedbRebuildSource::<VECTOR_DIM>::new(resolver, shard_root));
        let scan = source.snapshot_vectors().expect("snapshot_vectors");
        assert_eq!(scan.unreadable_rows(), 0);
        let (pairs, carry_forward) = scan.into_vectors_and_carry_forward();
        assert!(carry_forward.is_empty());

        assert_eq!(
            pairs.len(),
            3,
            "the two live namespace rows plus the replay-only row"
        );
        let (_m1, v1) = pairs
            .iter()
            .find(|(m, _)| m.slot() == 1)
            .expect("slot 1 present");
        assert!((v1[0] - 0.25).abs() < f32::EPSILON);
        let (_m2, v2) = pairs
            .iter()
            .find(|(m, _)| m.slot() == 2)
            .expect("slot 2 present");
        assert!((v2[0] - 0.5).abs() < f32::EPSILON);
        assert!(
            pairs.iter().all(|(m, _)| m.slot() != 3),
            "a memory tombstoned in its namespace store stays excluded, whatever the \
             shard store's replayed copy says"
        );
        assert!(
            pairs.iter().all(|(m, _)| m.slot() != 4),
            "vectorless memory must be excluded"
        );
        assert!(
            pairs.iter().any(|(m, _)| m.slot() == 9),
            "a replay-only row is the sole home of a live memory and is rebuild input"
        );

        let id = MemoryId::pack(0, 1, 1);
        let second = MemoryId::pack(0, 2, 1);
        let query = {
            let read = metadata.read_txn().unwrap();
            brain_metadata::memory_frames::read_memory_frame(&metadata, &read, id)
                .unwrap()
                .unwrap()
        };

        drop(metadata);

        // A live copy in a later tenant store must not contribute a second outcome.
        let duplicate_namespace = source.stores.admit_namespace("duplicate").unwrap();
        assert_ne!(duplicate_namespace, NamespaceId::SYSTEM);
        {
            let duplicate_store = source.stores.get(duplicate_namespace).unwrap();
            let write = duplicate_store.write_txn().unwrap();
            let duplicate = row(duplicate_namespace, 1);
            write
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(id.to_be_bytes(), duplicate)
                .unwrap();
            brain_metadata::memory_frames::append_memory_frame(
                &duplicate_store,
                &write,
                id,
                &query,
            )
            .unwrap();
            write.commit().unwrap();
        }

        std::fs::remove_file(grouped_segment).unwrap();
        let logs = Arc::new(Mutex::new(Vec::new()));
        let damaged = {
            let writer = logs.clone();
            let subscriber = tracing_subscriber::fmt()
                .json()
                .with_max_level(tracing::Level::DEBUG)
                .with_writer(move || TestLogWriter(writer.clone()))
                .finish();
            tracing::subscriber::with_default(subscriber, || source.snapshot_vectors().unwrap())
        };
        let logs = Arc::try_unwrap(logs).unwrap().into_inner().unwrap();
        let events: Vec<serde_json::Value> = std::str::from_utf8(&logs)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .filter(|event: &serde_json::Value| {
                event["fields"]["message"] == "memory HNSW vector read failed"
            })
            .collect();
        assert_eq!(events.len(), 2);
        for memory_id in [id, second] {
            let hex = format!("{:032x}", memory_id.raw());
            let matching: Vec<_> = events
                .iter()
                .filter(|event| event["fields"]["memory_id"].as_str() == Some(hex.as_str()))
                .collect();
            assert_eq!(matching.len(), 1);
            assert_eq!(matching[0]["level"], "DEBUG");
            assert!(matching[0]["fields"]["error"]
                .as_str()
                .unwrap()
                .contains("absent segment"));
        }
        assert_eq!(damaged.unreadable_rows(), 2);
        let (pairs, carry_forward) = damaged.into_vectors_and_carry_forward();
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].0, MemoryId::pack(0, 9, 1));
        assert_eq!(carry_forward, std::collections::HashSet::from([id, second]));

        let (index, _) = brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
        let mut previous = brain_index::HnswIndex::new(index.params()).unwrap();
        previous.insert(id, &query).unwrap();
        previous
            .insert(second, live_vec(0.5).as_slice().try_into().unwrap())
            .unwrap();
        index.swap(previous);
        let after = index.clone();
        glommio_run(move || async move {
            let outcome = brain_workers::rebuild_memory_index(&index, source)
                .await
                .unwrap();
            let brain_workers::RebuildOutcome::Published {
                unreadable_rows, ..
            } = outcome
            else {
                panic!("periodic rebuild must publish");
            };
            assert_eq!(unreadable_rows, 2);
        });
        let hits = after.search_active(&query, after.len(), None);
        assert_eq!(hits.len(), 3);
        for expected in [id, second, MemoryId::pack(0, 9, 1)] {
            assert!(hits.iter().any(|(found, _)| *found == expected));
        }
    }

    // ---- WalDirRetentionSource --------------------------------------------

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
            let src =
                WalDirRetentionSource::new(wal_dir, uuid, metadata, WalRetentionFloor::default());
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
            let src =
                WalDirRetentionSource::new(wal_dir, uuid, metadata, WalRetentionFloor::default());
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

            let src =
                WalDirRetentionSource::new(wal_dir, uuid, metadata, WalRetentionFloor::default());
            src.list_segments().await
        })
        .expect("list_segments");
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].segment_id, 0);
        assert_eq!(segs[0].first_lsn, 1);
    }

    #[test]
    fn held_retention_pins_keep_segments_that_reach_the_oldest_bundle_point() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        glommio_run(move || async move {
            let source = snapshot_id_test_source(&root, *uuid::Uuid::now_v7().as_bytes()).await;
            let data = encode_record(0);
            let segment_bytes = brain_storage::wal::WAL_SEGMENT_HEADER_LEN + data.encoded_len();
            let wal = Wal::create_with_config(
                &source.wal_dir,
                source.shard_uuid,
                WalConfig {
                    max_segment_bytes: segment_bytes,
                    max_total_bytes: usize::MAX,
                },
            )
            .await
            .unwrap();
            let oldest = wal.append(data).await.unwrap().raw();
            let second = wal.append(encode_record(1)).await.unwrap().raw();
            let newest = wal.append(encode_record(2)).await.unwrap().raw();
            source.redb_committed_watermark.reserve(oldest, newest);
            source.redb_committed_watermark.commit(oldest, newest);
            source.wal.replace(Some(wal));
            source.checkpoint().await.unwrap();

            let floor = &source.wal_retention_floor;
            let first_pin = floor.pin(oldest);
            let duplicate = floor.pin(oldest);
            let later_pin = floor.pin(second);
            let retention = source.wal_retention_source();

            drop(first_pin);
            let checkpoint = retention.current_checkpoint().await.unwrap();
            assert_eq!(checkpoint.durable_lsn, oldest);
            let segments = retention.list_segments().await.unwrap();
            let doomed = brain_workers::decide_deletions(&segments, checkpoint, 0);
            assert!(doomed.is_empty());
            drop(duplicate);
            assert_eq!(
                retention.current_checkpoint().await.unwrap().durable_lsn,
                second
            );
            drop(later_pin);
            let checkpoint = retention.current_checkpoint().await.unwrap();
            assert_eq!(checkpoint.durable_lsn, newest);
            assert!(!brain_workers::decide_deletions(&segments, checkpoint, 0).is_empty());

            let wal = source.wal.take().unwrap();
            wal.shutdown().await.unwrap();
        });
    }

    #[test]
    fn wal_segments_are_retired_after_a_runtime_checkpoint() {
        let tmp = TempDir::new().unwrap();
        let snapshots_root = tmp.path().join(SNAPSHOTS_DIR);
        let arena_path = tmp.path().join("arena.bin");
        let metadata_path = tmp.path().join("metadata.redb");
        let wal_dir = tmp.path().join("wal");
        std::fs::create_dir_all(&wal_dir).unwrap();
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        std::fs::write(ShardPaths::at(tmp.path()).shard_uuid(), uuid).unwrap();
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
                let (hnsw, _writer) =
                    brain_index::SharedHnsw::new(brain_index::IndexParams::default())
                        .expect("SharedHnsw::new");
                let src = ShardSnapshotSource::new(
                    uuid,
                    snapshots_root,
                    metadata_path,
                    arena_cell,
                    wal_cell.clone(),
                    metadata.clone(),
                    test_resolver(&metadata),
                    hnsw,
                    RedbCommittedWatermark::sealed_through(u64::MAX),
                    crate::shard::rebuild::DerivedIndexes::empty(),
                )
                .await
                .unwrap();
                src.take_snapshot().await.expect("take_snapshot");
                let durable_lsn =
                    brain_storage::recovery::MetadataSink::durable_lsn(metadata.as_ref());
                assert!(durable_lsn > 0);
                let ret = src.wal_retention_source();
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
    /// metadata.redb, shard.uuid, the catalog, every WAL segment, and a manifest.json whose BLAKE3
    /// digests match the on-disk files. Then list + delete it.
    #[test]
    fn snapshot_bundle_is_complete_and_blake3_matches() {
        assert_snapshot_bundle(true);
    }

    #[test]
    fn snapshot_bundle_with_pending_memory_has_no_graph() {
        assert_snapshot_bundle(false);
    }

    #[test]
    fn snapshot_publish_fails_when_root_sync_fails_after_rename() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path();
        let snap_id = SnapshotId(1);
        let final_dir = root.join(format!("{:020}", snap_id.0));
        let staging = SnapshotStagingDir::create(staging_dir(&final_dir)).unwrap();
        let file = staging.path().join("arena.bin");
        std::fs::write(&file, b"arena").unwrap();
        let files = std::collections::BTreeMap::from([(
            "arena.bin".to_string(),
            FileDigest {
                size: std::fs::metadata(&file).unwrap().len(),
                blake3: blake3_hex(&file).unwrap(),
            },
        )]);
        let manifest = SnapshotManifest::new(1, snap_id.0, hex_lower(&[0; 16]), 1, files, false);
        let manifest_path = final_dir.join(MANIFEST_FILE);

        let err = publish_snapshot_bundle(staging, &manifest, &final_dir, root, snap_id, |path| {
            assert_eq!(path, root);
            assert!(manifest_path.is_file());
            Err(std::io::Error::other("injected"))
        })
        .expect_err("unsynced snapshot root is not a confirmed publish");

        match err {
            SnapshotSourceError::Failed(msg) => {
                assert!(msg.contains(&root.display().to_string()), "{msg}");
                assert!(msg.contains("injected"), "{msg}");
            }
            other => panic!("unexpected error {other:?}"),
        }
        assert!(manifest_path.is_file());
        assert!(std::fs::read_dir(root).unwrap().all(|entry| {
            let name = entry.unwrap().file_name();
            !name.to_string_lossy().ends_with(".tmp")
        }));
        assert_eq!(scan_max_snapshot_id(root).unwrap(), snap_id.0);
    }

    #[test]
    fn snapshot_removes_staging_directory_when_a_required_file_is_missing() {
        glommio_run(|| async {
            let tmp = TempDir::new().unwrap();
            let snapshots_root = tmp.path().join(SNAPSHOTS_DIR);
            let md_path = tmp.path().join("metadata.redb");
            let wal_dir = tmp.path().join("wal");
            std::fs::create_dir(&wal_dir).unwrap();
            let uuid = *uuid::Uuid::now_v7().as_bytes();
            let metadata = std::sync::Arc::new(
                brain_metadata::MetadataDb::open(&md_path)
                    .unwrap()
                    .with_entity_keys(std::sync::Arc::new(
                        brain_metadata::tables::entity_mention::fixture_entity_keys(),
                    )),
            );
            let arena = ArenaFile::open(tmp.path().join("arena.bin"), uuid, 8).unwrap();
            let wal = Wal::create_with_config(&wal_dir, uuid, WalConfig::default())
                .await
                .unwrap();
            let wal_cell = Rc::new(RefCell::new(Some(wal)));
            let (hnsw_shared, _) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
            let src = ShardSnapshotSource::new(
                uuid,
                snapshots_root.clone(),
                md_path,
                Rc::new(RefCell::new(arena)),
                wal_cell.clone(),
                metadata.clone(),
                test_resolver(&metadata),
                hnsw_shared,
                RedbCommittedWatermark::sealed_through(u64::MAX),
                crate::shard::rebuild::DerivedIndexes::empty(),
            )
            .await
            .unwrap();

            let error = src.take_snapshot().await.unwrap_err();
            assert!(error.to_string().contains(SHARD_UUID_FILE), "{error}");
            assert!(std::fs::read_dir(&snapshots_root).unwrap().all(|entry| {
                !entry
                    .unwrap()
                    .file_name()
                    .to_string_lossy()
                    .ends_with(".tmp")
            }));
            assert!(src.list_snapshots().await.unwrap().is_empty());

            let wal = wal_cell.borrow_mut().take().unwrap();
            wal.shutdown().await.unwrap();
        });
    }

    fn assert_snapshot_bundle(memory_graph_present: bool) {
        use crate::shard::snapshot_manifest::{blake3_hex, SnapshotManifest, MANIFEST_FILE};
        use brain_core::MemoryId;

        const FIXTURE_REVISION: u64 = 1;

        let tmp = TempDir::new().unwrap();
        let snapshots_root = tmp.path().join(SNAPSHOTS_DIR);
        // metadata.redb at the root, wal/ as a sibling — the layout
        // ShardSnapshotSource::new derives the WAL dir from.
        let arena_path = tmp.path().join("arena.bin");
        let md_path = tmp.path().join("metadata.redb");
        let wal_dir = tmp.path().join("wal");
        std::fs::create_dir_all(&wal_dir).unwrap();
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        std::fs::write(ShardPaths::at(tmp.path()).shard_uuid(), uuid).unwrap();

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
                FIXTURE_REVISION,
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

                let (hnsw_shared, mut writer) =
                    brain_index::SharedHnsw::new(brain_index::IndexParams::default())
                        .expect("SharedHnsw::new");
                let mut v = [0.0_f32; VECTOR_DIM];
                v[0] = 1.0;
                let mid = MemoryId::pack(0, 0, 1);
                if memory_graph_present {
                    let mut index = brain_index::HnswIndex::new(hnsw_shared.params())
                        .expect("create snapshot graph");
                    index.insert(mid, &v).expect("insert snapshot vector");
                    hnsw_shared.swap(index);
                } else {
                    writer.insert(mid, &v).expect("insert pending vector");
                    assert_eq!(hnsw_shared.pending_len(), 1);
                }
                assert!(!hnsw_shared.is_empty());

                let src = ShardSnapshotSource::new(
                    uuid,
                    snapshots_root_cloned.clone(),
                    md_path_cloned,
                    arena_cell,
                    wal_cell.clone(),
                    metadata.clone(),
                    test_resolver(&metadata),
                    hnsw_shared,
                    // Watermark seeded past the WAL tail so this
                    // bundle-completeness test exercises the normal
                    // (all-committed) checkpoint path.
                    RedbCommittedWatermark::sealed_through(u64::MAX),
                    crate::shard::rebuild::DerivedIndexes::empty(),
                )
                .await
                .unwrap();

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
        assert!(snap_dir.is_dir());
        assert!(!staging_dir(&snap_dir).exists());
        for name in ["hnsw.brain", "hnsw.hnsw.graph", "hnsw.hnsw.data"] {
            assert_eq!(snap_dir.join(name).is_file(), memory_graph_present);
        }

        let manifest =
            SnapshotManifest::read_from(&snap_dir.join(MANIFEST_FILE)).expect("manifest.json");
        assert_eq!(manifest.memory_graph_present(), memory_graph_present);
        for name in [
            ARENA_FILE,
            METADATA_DB_FILE,
            SHARD_UUID_FILE,
            NAMESPACE_CATALOG_FILE,
        ] {
            assert!(
                manifest.files.contains_key(name),
                "manifest must list {name}"
            );
        }
        for segment in wal_segs {
            let relative = Path::new(WAL_DIR).join(segment.file_name());
            assert!(manifest.files.contains_key(relative.to_str().unwrap()));
        }
        crate::shard::restore::verify_snapshot(&snap_dir, uuid).expect("complete bundle verifies");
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

        // The rebuildable aid cache is excluded at every depth.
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
                let (hnsw_shared, _w) =
                    brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
                let src = ShardSnapshotSource::new(
                    uuid,
                    snapshots_root,
                    md_path,
                    arena_cell,
                    wal_cell,
                    metadata.clone(),
                    test_resolver(&metadata),
                    hnsw_shared,
                    RedbCommittedWatermark::new(),
                    crate::shard::rebuild::DerivedIndexes::empty(),
                )
                .await
                .unwrap();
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
    #[test]
    fn snapshot_bundle_reconstructs_vectors_from_redb_not_arena() {
        use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
        use brain_planner::executor::context::NamespaceStores;

        let tmp = TempDir::new().unwrap();
        let shard_root = tmp.path().to_path_buf();
        let arena_path = tmp.path().join("arena.bin");
        let md_path = brain_storage::ShardPaths::at(&shard_root).metadata_db();
        let wal_dir = tmp.path().join("wal");
        std::fs::create_dir_all(&wal_dir).unwrap();
        let snapshots_root = tmp.path().join(SNAPSHOTS_DIR);
        let uuid: [u8; 16] = *uuid::Uuid::now_v7().as_bytes();
        std::fs::write(ShardPaths::at(tmp.path()).shard_uuid(), uuid).unwrap();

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
            .get(NamespaceId::SYSTEM)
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
            brain_metadata::memory_frames::append_memory_frame(
                &metadata,
                &wtxn,
                memory_id,
                v.as_slice().try_into().unwrap(),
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
                let (hnsw_shared, _hnsw_writer) =
                    brain_index::SharedHnsw::new(brain_index::IndexParams::default())
                        .expect("SharedHnsw::new");
                let src = ShardSnapshotSource::new(
                    uuid,
                    snapshots_root.clone(),
                    md_path,
                    arena_cell,
                    wal_cell.clone(),
                    shard_store.clone(),
                    resolver,
                    hnsw_shared,
                    RedbCommittedWatermark::sealed_through(u64::MAX),
                    crate::shard::rebuild::DerivedIndexes::empty(),
                )
                .await
                .unwrap();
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
        let restored = TempDir::new().unwrap();
        crate::shard::restore::restore_snapshot(&snap_dir, restored.path(), uuid).unwrap();
        let restored_store =
            Arc::new(MetadataDb::open(restored.path().join(METADATA_DB_FILE)).unwrap());
        let scan = RedbRebuildSource::<VECTOR_DIM>::new(
            test_resolver(&restored_store),
            restored.path().to_owned(),
        )
        .snapshot_vectors()
        .expect("snapshot_vectors");
        assert_eq!(scan.unreadable_rows(), 0);
        let (pairs, carry_forward) = scan.into_vectors_and_carry_forward();
        assert!(carry_forward.is_empty());
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].0.slot(), 3);
        assert!((pairs[0].1[0] - 0.75).abs() < f32::EPSILON);
    }

    // ---- HIGH-1: snapshot-id resume across restart ------------------------

    #[test]
    fn scan_max_snapshot_id_handles_missing_empty_and_populated() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().join(SNAPSHOTS_DIR);
        // Missing dir → 0.
        assert_eq!(scan_max_snapshot_id(&root).unwrap(), 0);
        // Empty dir → 0.
        std::fs::create_dir_all(&root).unwrap();
        assert_eq!(scan_max_snapshot_id(&root).unwrap(), 0);
        // Populated {1,2,3} using the 20-digit names take_snapshot writes,
        // plus a stray non-numeric entry that must be ignored.
        for id in [1u64, 2, 3] {
            std::fs::create_dir_all(root.join(format!("{id:020}"))).unwrap();
        }
        std::fs::create_dir_all(root.join("not-a-snapshot")).unwrap();
        std::fs::create_dir(root.join(format!("{:020}.tmp", 4))).unwrap();
        std::fs::create_dir(root.join("+5")).unwrap();
        assert_eq!(scan_max_snapshot_id(&root).unwrap(), 3);
    }

    async fn snapshot_id_test_source(
        shard_root: &std::path::Path,
        uuid: [u8; 16],
    ) -> ShardSnapshotSource {
        let paths = ShardPaths::at(shard_root);
        std::fs::write(paths.shard_uuid(), uuid).unwrap();
        let arena_path = paths.arena();
        let md_path = paths.metadata_db();
        let md = MetadataDb::open(&md_path)
            .expect("MetadataDb::open")
            .with_entity_keys(std::sync::Arc::new(
                brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ));
        let metadata: SharedMetadataDb = Arc::new(md);
        let arena = ArenaFile::open(&arena_path, uuid, 8).expect("ArenaFile::open");
        let arena_cell = Rc::new(RefCell::new(arena));
        let wal_cell = Rc::new(RefCell::new(None));
        let (hnsw_shared, _w) =
            brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
        ShardSnapshotSource::new(
            uuid,
            shard_root.join(SNAPSHOTS_DIR),
            md_path,
            arena_cell,
            wal_cell,
            metadata.clone(),
            test_resolver(&metadata),
            hnsw_shared,
            RedbCommittedWatermark::new(),
            crate::shard::rebuild::DerivedIndexes::empty(),
        )
        .await
        .unwrap()
    }

    #[test]
    fn a_replay_checkpoint_completes_when_its_marker_rolls_the_wal() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        glommio_run(move || async move {
            let uuid = *uuid::Uuid::now_v7().as_bytes();
            let source = Rc::new(snapshot_id_test_source(&root, uuid).await);
            std::fs::create_dir_all(&source.wal_dir).unwrap();
            // Fill one segment exactly. The next record rolls it and passes
            // the total-retention bound as soon as the new header lands.
            let data = encode_record(u64::MIN);
            let full_segment = brain_storage::wal::WAL_SEGMENT_HEADER_LEN + data.encoded_len();
            let wal = Wal::create_with_config(
                &source.wal_dir,
                uuid,
                WalConfig {
                    max_segment_bytes: full_segment,
                    max_total_bytes: full_segment,
                },
            )
            .await
            .unwrap();
            let data_lsn = wal.append(data).await.unwrap().raw();
            let initial_segment = wal.active_segment_seq();
            source.redb_committed_watermark.reserve(data_lsn, data_lsn);
            source.redb_committed_watermark.commit(data_lsn, data_lsn);
            install_wal_checkpoint_barrier(
                &wal,
                source.clone(),
                source.redb_committed_watermark.clone(),
            );
            source.wal.replace(Some(wal));

            // Use the shard's request deadline as the upper bound for this
            // single checkpoint, including segment rollover.
            let timeout = crate::config::Config::for_tests()
                .server
                .request_deadline_ms;
            glommio::timer::timeout(
                std::time::Duration::from_millis(u64::from(timeout.get())),
                async { Ok::<_, glommio::GlommioError<()>>(source.checkpoint().await) },
            )
            .await
            .expect("checkpoint has no recursive barrier wait")
            .expect("checkpoint completes");
            let wal = source.wal.borrow_mut().take().unwrap();
            assert!(wal.active_segment_seq() > initial_segment);
            wal.shutdown().await.unwrap();
        });
    }

    fn register_backup_namespace(
        source: &ShardSnapshotSource,
        name: &str,
    ) -> brain_core::NamespaceId {
        let write = source.metadata.write_txn().unwrap();
        let id = brain_metadata::namespace::namespace_intern_or_get(&write, name, 1).unwrap();
        write.commit().unwrap();
        source.tenant_stores.get(id).unwrap();
        id
    }

    fn backup_memory_payload(
        namespace: brain_core::NamespaceId,
        slot: u64,
        vector: &[f32; VECTOR_DIM],
    ) -> WalPayload {
        let WalPayload::Encode(mut payload) = encode_record(slot).typed_payload().unwrap() else {
            unreachable!("fixture is an ENCODE");
        };
        let id = MemoryId::pack(namespace.raw(), slot, 1);
        let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
        let sealed = brain_metadata::recovery::memory::seal_encode_payloads(
            Some(&keys),
            brain_metadata::RowScope::new(namespace, payload.space_id),
            id,
            None,
            "captured memory",
            vector,
        )
        .unwrap();
        payload.memory_id = id;
        payload.request_id = id.to_be_bytes().into();
        payload.namespace_id = namespace;
        payload.sealed_text = sealed.sealed_text;
        payload.text_len = sealed.text_len;
        payload.sealed_vector = sealed.sealed_vector;
        payload.vector_dims = sealed.vector_dims;
        WalPayload::Encode(payload)
    }

    #[test]
    fn a_replay_checkpoint_completes_during_a_capture_and_the_bundle_restores_from_its_own_durable_point(
    ) {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        let uuid = *uuid::Uuid::now_v7().as_bytes();
        let query = std::array::from_fn(|dimension| if dimension == 0 { 1.0 } else { 0.0 });
        let (bundle, namespace, point, replay_point) = glommio_run(move || async move {
            let source = Rc::new(snapshot_id_test_source(&root, uuid).await);
            let namespace = register_backup_namespace(&source, "backup");
            let store = source.tenant_stores.get(namespace).unwrap();
            let wal = Wal::create(&source.wal_dir, uuid).await.unwrap();
            let mut acknowledged = Vec::new();
            for slot in 0..2 {
                let payload = backup_memory_payload(namespace, slot, &query);
                let lsn = wal
                    .append(WalRecord::from_typed(Lsn::ZERO, 0, 1, 0, &payload))
                    .await
                    .unwrap()
                    .raw();
                source.redb_committed_watermark.reserve(lsn, lsn);
                let store = store.clone();
                brain_blocking::spawn(move || store.apply(lsn, 1, &payload))
                    .await
                    .unwrap();
                acknowledged.push(lsn);
            }
            let [point, replay_point]: [u64; 2] = acknowledged.try_into().unwrap();
            source.redb_committed_watermark.commit(point, point);
            source.wal.replace(Some(wal));

            let paused_source = source.clone();
            let id = source
                .take_snapshot_with(move |captured| async move {
                    eprintln!(
                        "capture timing: metadata_capture_us={} capture_permit_us={}",
                        captured.metadata_capture.as_micros(),
                        captured.permit_held.as_micros(),
                    );
                    assert_eq!(captured.durable_lsn, point);
                    assert_eq!(paused_source.metadata.durable_lsn(), point);
                    paused_source
                        .redb_committed_watermark
                        .commit(replay_point, replay_point);
                    let timeout = crate::config::Config::for_tests()
                        .server
                        .request_deadline_ms;
                    glommio::timer::timeout(
                        std::time::Duration::from_millis(u64::from(timeout.get())),
                        async {
                            Ok::<_, glommio::GlommioError<()>>(paused_source.checkpoint().await)
                        },
                    )
                    .await
                    .expect("replay checkpoint must finish while capture is paused")
                    .unwrap();
                    assert_eq!(paused_source.metadata.durable_lsn(), replay_point);
                    assert_eq!(
                        paused_source
                            .wal_retention_source()
                            .current_checkpoint()
                            .await
                            .unwrap()
                            .durable_lsn,
                        point,
                    );

                    // This durable WAL record has not reached the row store.
                    // Restoring it requires replay from the bundle's WAL tail.
                    let payload = backup_memory_payload(namespace, 2, &query);
                    paused_source
                        .wal
                        .borrow()
                        .as_ref()
                        .unwrap()
                        .append(WalRecord::from_typed(Lsn::ZERO, 0, 1, 0, &payload))
                        .await
                        .unwrap();
                })
                .await
                .unwrap();
            assert_eq!(
                source
                    .wal_retention_source()
                    .current_checkpoint()
                    .await
                    .unwrap()
                    .durable_lsn,
                replay_point,
            );
            let wal = source.wal.take().unwrap();
            wal.shutdown().await.unwrap();
            (source.snapshot_dir(id), namespace, point, replay_point)
        });

        let manifest = SnapshotManifest::read_from(&bundle.join(MANIFEST_FILE)).unwrap();
        assert_eq!(manifest.snapshot_lsn, point);
        let wal = WalReader::open(bundle.join(WAL_DIR), uuid).unwrap();
        assert!(wal.segments().first().unwrap().starting_lsn <= point);

        let restored = TempDir::new().unwrap();
        crate::shard::restore::restore_snapshot(&bundle, restored.path(), uuid).unwrap();
        let paths = ShardPaths::at(restored.path());
        let metadata = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
        assert_eq!(metadata.durable_lsn(), point);
        let stores = test_resolver(&metadata);
        let sinks = crate::shard::ShardRecoverySinks::new(stores.clone());
        let mut arena = ArenaFile::open(paths.arena(), uuid, 1).unwrap();
        brain_storage::recovery::recover(&mut arena, &paths.wal_dir(), uuid, &sinks).unwrap();
        assert_eq!(metadata.durable_lsn(), replay_point);

        let scan = RedbRebuildSource::<VECTOR_DIM>::new(stores, restored.path().to_owned())
            .snapshot_vectors()
            .unwrap();
        let expected: Vec<_> = (0..3)
            .map(|slot| MemoryId::pack(namespace.raw(), slot, 1))
            .collect();
        let (index, _) =
            crate::shard::recover_memory_index(brain_index::IndexParams::default(), None, scan)
                .unwrap();
        let hits = index.search(&query, expected.len(), None, |_| true);
        for id in expected {
            assert!(
                hits.iter().any(|(found, _)| *found == id),
                "missing recalled memory {id:?}"
            );
        }
    }

    /// Every vector segment a pointer in the bundle's captured namespace
    /// store names, read from the bundle itself.
    fn bundle_segments_named_by_its_store(
        bundle: &std::path::Path,
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
    ) -> Vec<std::path::PathBuf> {
        use redb::ReadableDatabase;

        let catalog = brain_storage::load_catalog(bundle).unwrap();
        let entry = catalog
            .into_iter()
            .find(|entry| entry.id == namespace.raw())
            .unwrap();
        let paths = brain_storage::NamespacePaths::at(bundle, entry.uuid);
        let inspection = TempDir::new().unwrap();
        let copy = inspection.path().join(METADATA_DB_FILE);
        std::fs::copy(paths.metadata_db(), &copy).unwrap();
        let db = redb::Database::open(copy).unwrap();
        let read = db.begin_read().unwrap();
        let segments = brain_metadata::frames::referenced_segments(
            &read,
            brain_metadata::RowScope::new(namespace, space),
        )
        .unwrap();
        assert!(!segments.is_empty(), "the captured store names its frames");
        segments
            .into_iter()
            .map(|segment| paths.space(space).vector_segment(segment))
            .collect()
    }

    #[test]
    fn segment_removal_waits_for_a_running_capture_and_the_bundle_holds_every_segment_its_stores_name(
    ) {
        use brain_storage::frames::segment::read_tip;
        use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};

        let tmp = TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        let uuid = *uuid::Uuid::now_v7().as_bytes();
        let query = std::array::from_fn(|dimension| if dimension == 0 { 1.0 } else { 0.0 });
        let space = brain_core::SpaceId::default();
        let (bundle, namespace) = glommio_run(move || async move {
            let source = Rc::new(snapshot_id_test_source(&root, uuid).await);
            let namespace = register_backup_namespace(&source, "backup");
            let store = source.tenant_stores.get(namespace).unwrap();
            {
                let write = store.write_txn().unwrap();
                write
                    .open_table(brain_metadata::tables::space::SPACES_TABLE)
                    .unwrap()
                    .insert(
                        brain_metadata::tables::space::space_key(
                            namespace.raw(),
                            *space.0.as_bytes(),
                        ),
                        brain_metadata::tables::space::SpaceMetadata::new(
                            1,
                            "backup-space".into(),
                            None,
                        ),
                    )
                    .unwrap();
                write.commit().unwrap();
            }
            let wal = Wal::create(&source.wal_dir, uuid).await.unwrap();
            let mut last = 0;
            for slot in 0..3 {
                let payload = backup_memory_payload(namespace, slot, &query);
                let lsn = wal
                    .append(WalRecord::from_typed(Lsn::ZERO, 0, 1, 0, &payload))
                    .await
                    .unwrap()
                    .raw();
                source.redb_committed_watermark.reserve(lsn, lsn);
                let store = store.clone();
                brain_blocking::spawn(move || store.apply(lsn, 1, &payload))
                    .await
                    .unwrap();
                last = lsn;
            }
            source.redb_committed_watermark.commit(last, last);
            source.wal.replace(Some(wal));

            // A hard forget leaves dead bytes in the segment the live rows share.
            let forget = ForgetPayload {
                memory_id: MemoryId::pack(namespace.raw(), 0, 1),
                request_id: brain_core::RequestId::new(),
                namespace_id: namespace,
                space_id: space,
                mode: ForgetMode::Hard,
                reason: ForgetReason::ClientRequest,
            };
            let write = store.write_txn().unwrap();
            store
                .forget_memory_in_txn(&write, last, 1_700_000_000_001, &forget)
                .unwrap();
            write.commit().unwrap();

            let frames = source
                .tenant_stores
                .namespace_paths(namespace)
                .unwrap()
                .space(space);
            let scope = brain_metadata::RowScope::new(namespace, space);
            let reclaim = {
                let store = store.clone();
                let frames = frames.clone();
                move || {
                    brain_metadata::frames::reclaim_memory_frames(
                        &store,
                        scope,
                        &frames,
                        &*store.subject_keys(scope).unwrap(),
                    )
                    .unwrap()
                }
            };
            let superseded = frames.vector_segment(read_tip(&frames).unwrap().sequence);
            // The first pass moves the live rows to a new segment and keeps the
            // superseded one for readers that resolved a pointer before it.
            let first = reclaim();
            assert!(first.frames_rewritten > 0);
            assert!(superseded.exists());

            let during = reclaim.clone();
            let kept = superseded.clone();
            let id = source
                .take_snapshot_with(move |_| async move {
                    let report = brain_blocking::spawn(during).await;
                    assert!(
                        report.segments_retired.is_empty(),
                        "no segment is removed while a capture copies the shard"
                    );
                    assert!(kept.exists());
                })
                .await
                .unwrap();

            let after = brain_blocking::spawn(reclaim).await;
            assert_eq!(after.segments_retired.len(), 1, "{after:?}");
            assert!(!superseded.exists());
            let wal = source.wal.take().unwrap();
            wal.shutdown().await.unwrap();
            (source.snapshot_dir(id), namespace)
        });

        let named = bundle_segments_named_by_its_store(&bundle, namespace, space);
        for segment in &named {
            assert!(segment.is_file(), "bundle lacks {}", segment.display());
        }
        let manifest = crate::shard::restore::verify_snapshot(&bundle, uuid).unwrap();

        // The completeness check follows the captured store's pointers: a
        // bundle without a segment its store names is refused.
        let missing = named[0]
            .strip_prefix(&bundle)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let files: std::collections::BTreeSet<String> = manifest
            .files
            .keys()
            .filter(|file| **file != missing)
            .cloned()
            .collect();
        match crate::shard::restore::require_complete(&bundle, &files) {
            Err(crate::shard::restore::RestoreError::Incomplete { file }) => {
                assert_eq!(file, missing);
            }
            other => panic!("a bundle without {missing} must be incomplete: {other:?}"),
        }
    }

    #[test]
    fn a_bundle_refuses_a_namespace_registered_after_its_metadata_image() {
        let tmp = TempDir::new().unwrap();
        let root = tmp.path().to_path_buf();
        glommio_run(move || async move {
            let uuid = *uuid::Uuid::now_v7().as_bytes();
            let source = Rc::new(snapshot_id_test_source(&root, uuid).await);
            source
                .wal
                .replace(Some(Wal::create(&source.wal_dir, uuid).await.unwrap()));
            let paused_source = source.clone();
            let error = source
                .take_snapshot_with(move |_| async move {
                    register_backup_namespace(&paused_source, "late-backup-namespace");
                })
                .await
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("absent from the captured shard registry"),
                "{error}"
            );
            assert!(source.list_snapshots().await.unwrap().is_empty());
            assert!(source.wal_retention_floor.0.lock().is_empty());
            let wal = source.wal.take().unwrap();
            wal.shutdown().await.unwrap();
        });
    }

    #[test]
    fn a_deleted_highest_snapshot_id_is_not_reused() {
        let tmp = TempDir::new().unwrap();
        let tmp_path = tmp.path().to_path_buf();
        let next_id = glommio_run(move || async move {
            let uuid = *uuid::Uuid::now_v7().as_bytes();
            let src = snapshot_id_test_source(&tmp_path, uuid).await;
            std::fs::create_dir_all(&src.wal_dir).unwrap();
            let wal = Wal::create_with_config(&src.wal_dir, src.shard_uuid, WalConfig::default())
                .await
                .expect("Wal::create_with_config");
            src.wal.replace(Some(wal));

            assert_eq!(
                src.take_snapshot().await.expect("first snapshot"),
                SnapshotId(1),
            );
            assert_eq!(
                src.take_snapshot().await.expect("second snapshot"),
                SnapshotId(2),
            );
            src.delete_snapshot(SnapshotId(2))
                .await
                .expect("delete highest snapshot");
            assert_eq!(scan_max_snapshot_id(&src.snapshots_root).unwrap(), 1);

            let wal = src.wal.borrow_mut().take().expect("active WAL");
            wal.shutdown().await.expect("Wal::shutdown");
            drop(src);

            let restarted = snapshot_id_test_source(&tmp_path, uuid).await;
            restarted.next_ckpt_id().expect("allocate after restart")
        });
        assert_eq!(next_id, 3);
    }

    /// A missing high-water marker still resumes past every existing snapshot.
    #[test]
    fn new_resumes_checkpoint_counter_past_existing_snapshots() {
        let tmp = TempDir::new().unwrap();
        let tmp_path = tmp.path().to_path_buf();
        let next_id = glommio_run(move || async move {
            let snapshots_root = tmp_path.join(SNAPSHOTS_DIR);
            for id in [1u64, 2, 3] {
                std::fs::create_dir_all(snapshots_root.join(format!("{id:020}"))).unwrap();
            }
            assert!(!snapshots_root.join(SNAPSHOT_ID_HIGH_WATER_FILE).exists());
            let src = snapshot_id_test_source(&tmp_path, *uuid::Uuid::now_v7().as_bytes()).await;
            src.next_ckpt_id()
                .expect("allocate past existing snapshots")
        });
        assert_eq!(next_id, 4);
    }

    #[test]
    fn new_resumes_checkpoint_counter_past_high_water_ahead_of_snapshots() {
        let tmp = TempDir::new().unwrap();
        let tmp_path = tmp.path().to_path_buf();
        let next_id = glommio_run(move || async move {
            let snapshots_root = tmp_path.join(SNAPSHOTS_DIR);
            std::fs::create_dir_all(snapshots_root.join(format!("{:020}", 1))).unwrap();
            let uuid = *uuid::Uuid::now_v7().as_bytes();
            let src = snapshot_id_test_source(&tmp_path, uuid).await;
            let reserved = src.next_ckpt_id().expect("allocate a bundle ID");
            assert_eq!(reserved, 2);
            src.persist_bundle_id(reserved).await.unwrap();
            assert_eq!(scan_max_snapshot_id(&snapshots_root).unwrap(), 1);
            drop(src);

            let restarted = snapshot_id_test_source(&tmp_path, uuid).await;
            restarted
                .next_ckpt_id()
                .expect("allocate past high-water mark")
        });
        assert_eq!(next_id, 3);
    }

    #[test]
    fn snapshot_high_water_preserves_the_larger_id_when_persisted_out_of_order() {
        let tmp = TempDir::new().unwrap();
        let snapshots_root = tmp.path().join(SNAPSHOTS_DIR);
        persist_snapshot_high_water(&snapshots_root, 5).unwrap();
        persist_snapshot_high_water(&snapshots_root, 3).unwrap();
        let path = snapshots_root.join(SNAPSHOT_ID_HIGH_WATER_FILE);
        assert_eq!(std::fs::read_to_string(path).unwrap().trim(), "5");
    }

    #[test]
    fn overlapping_snapshot_id_reservations_persist_the_larger_id() {
        let tmp = TempDir::new().unwrap();
        let tmp_path = tmp.path().to_path_buf();
        glommio_run(move || async move {
            let src = snapshot_id_test_source(&tmp_path, *uuid::Uuid::now_v7().as_bytes()).await;
            let first = src.next_ckpt_id().expect("first snapshot ID");
            let second = src.next_ckpt_id().expect("second snapshot ID");
            let (a, b) = futures_lite::future::zip(
                src.persist_bundle_id(first),
                src.persist_bundle_id(second),
            )
            .await;
            a.unwrap();
            b.unwrap();
            assert_ne!(first, second);
            let high_water =
                std::fs::read_to_string(src.snapshots_root.join(SNAPSHOT_ID_HIGH_WATER_FILE))
                    .expect("read snapshot id high-water mark");
            assert_eq!(high_water.trim().parse::<u64>().unwrap(), first.max(second));
        });
    }

    // ---- CORE-DURABILITY: checkpoint durable_lsn vs redb-committed watermark

    /// A minimal Encode WAL record for a given arena slot. Mirrors the
    /// storage crate's recovery-test fixture: recovery decodes + applies
    /// it, so it counts toward `records_replayed` / `applied()`.
    fn encode_record(slot: u64) -> WalRecord {
        use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
        use brain_storage::wal::payload::{EncodePayload, WalPayload};

        let p = EncodePayload {
            sealed_source_context: Vec::new(),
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
            created_at_unix_nanos: 1_700_000_000_000_000_000,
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
        std::fs::write(ShardPaths::at(&base).shard_uuid(), uuid).unwrap();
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
            let snap_root = base.join(SNAPSHOTS_DIR);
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
                let (hnsw, _w) =
                    brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
                let src = ShardSnapshotSource::new(
                    uuid,
                    snap_root,
                    md_path,
                    arena_cell,
                    wal_cell.clone(),
                    metadata.clone(),
                    test_resolver(&metadata),
                    hnsw,
                    wm,
                    crate::shard::rebuild::DerivedIndexes::empty(),
                )
                .await
                .unwrap();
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
        let snapshots_root = base.join(SNAPSHOTS_DIR);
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
            let (hnsw, _writer) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
            let source: Rc<dyn CheckpointSource> = Rc::new(
                ShardSnapshotSource::new(
                    uuid,
                    snapshot_root_for_executor,
                    metadata_path,
                    arena_cell,
                    wal_cell.clone(),
                    metadata.clone(),
                    test_resolver(&metadata),
                    hnsw,
                    watermark.clone(),
                    crate::shard::rebuild::DerivedIndexes::empty(),
                )
                .await
                .unwrap(),
            );
            install_wal_checkpoint_barrier(wal_cell.borrow().as_ref().unwrap(), source, watermark);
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

        assert!(!snapshots_root.exists(), "WAL retention writes no bundle");
        let metadata = MetadataDb::open(base.join("metadata.redb")).unwrap();
        assert!(brain_storage::recovery::MetadataSink::durable_lsn(&metadata) > 0);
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
            // The watermark covers the three records placed in this fixture.
            for slot in 1..=watermark.load() {
                wal.append(encode_record(slot)).await.unwrap();
            }
            let wal_cell = Rc::new(RefCell::new(Some(wal)));
            let (hnsw, _writer) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
            let source: Rc<dyn CheckpointSource> = Rc::new(
                ShardSnapshotSource::new(
                    uuid,
                    base.join(SNAPSHOTS_DIR),
                    metadata_path,
                    arena_cell,
                    wal_cell.clone(),
                    metadata.clone(),
                    test_resolver(&metadata),
                    hnsw,
                    watermark.clone(),
                    crate::shard::rebuild::DerivedIndexes::empty(),
                )
                .await
                .unwrap(),
            );
            let barrier = ShardCheckpointBarrier {
                source,
                redb_committed_watermark: watermark.clone(),
            };
            let lsn = brain_storage::wal::CheckpointBarrier::checkpoint(&barrier)
                .await
                .expect("checkpoint");
            assert_eq!(lsn, watermark.load());
            assert_eq!(
                lsn,
                brain_storage::recovery::MetadataSink::durable_lsn(metadata.as_ref())
            );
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
