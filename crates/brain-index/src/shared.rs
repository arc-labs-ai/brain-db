//! Two-tier memory HNSW with an atomically published read view.
//!
//! Each search pins one graph epoch and its pending overlay. Both tiers
//! score with exact cosine similarity, and pending mutations shadow
//! published vectors for the same memory ID.

use std::cell::Cell;
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering as AtomicOrdering};
use std::sync::Arc;

use arc_swap::ArcSwap;
use brain_core::MemoryId;
use parking_lot::Mutex;

use crate::hnsw::{HnswError, HnswIndex};
use crate::params::{IndexParams, VECTOR_DIM};
use crate::tombstones::TombstoneBitmap;

#[cfg(test)]
mod pending_measurement;

impl SharedHnsw {
    /// Build an empty [`SharedHnsw`] / [`Writer`] pair.
    ///
    /// Errors:
    /// - [`HnswError::InvalidParams`] if `params` doesn't validate.
    pub fn new(params: IndexParams) -> Result<(Self, Writer), HnswError> {
        Self::new_with_pending_capacity(params, PendingCapacity::default())
    }

    /// Build an empty index with the specified live pending capacity.
    pub fn new_with_pending_capacity(
        params: IndexParams,
        capacity: PendingCapacity,
    ) -> Result<(Self, Writer), HnswError> {
        Ok(Self::from_index_with_capacity(
            HnswIndex::new(params)?,
            capacity,
        ))
    }

    /// Persist the published main to a directory at the given basename.
    /// Writes three files:
    /// `<basename>.hnsw.graph`, `<basename>.hnsw.data`, and
    /// `<basename>.brain` (the wrapper, written **last** so its presence
    /// marks "snapshot complete"). The wrapper carries BLAKE3 hashes of
    /// the two sibling files so cross-file integrity is verifiable from
    /// the wrapper alone.
    ///
    /// `taken_at_lsn` is recorded in the wrapper header so recovery
    /// knows the WAL position to replay past. Pending-buffer state is
    /// **not** included; the convention is that the snapshot worker
    /// runs after a checkpoint, so any pending entry at that point
    /// either landed in the arena (will be replayed on load) or hadn't
    /// reached durable state yet (no WAL record → not visible at all).
    ///
    /// `dir` must already exist. Returns false for an empty published graph
    /// without creating files.
    pub fn save_snapshot(
        &self,
        dir: &std::path::Path,
        basename: &str,
        taken_at_lsn: u64,
        shard_uuid: [u8; 16],
    ) -> Result<bool, HnswError> {
        use crate::persistence::{compute_footer, Body, Header};

        // 1. Snapshot the published main. ArcSwap → no writer locking.
        let view = self.state.view.load_full();
        let epoch = &view.epoch;
        let idx = &epoch.index;
        let params = idx.params();

        // 2. Only a published graph is eligible for a snapshot.
        if idx.is_empty() {
            return Ok(false);
        }

        // 3. Dump the inner graph: hnsw_rs writes
        //    <basename>.hnsw.graph + <basename>.hnsw.data into `dir`.
        let _basename_used = idx.file_dump(dir, basename)?;

        // 4. BLAKE3 each sibling file. Read-once, no streaming — the
        //    largest will be the graph file; load time will repeat the
        //    same hash before trusting the load (see load_snapshot).
        let graph_hash = blake3_file(&dir.join(format!("{basename}.hnsw.graph")))?;
        let data_hash = blake3_file(&dir.join(format!("{basename}.hnsw.data")))?;

        // 5. Build the wrapper. Header.encode → 64 bytes; Body.encode →
        //    variable; Footer = BLAKE3(header || body) truncated.
        let header = Header::new::<{ crate::params::VECTOR_DIM }>(
            shard_uuid,
            taken_at_lsn,
            idx.id_map().len() as u64,
            params,
        );
        let tombstones = epoch.snapshot_tombstones();
        let body = Body::encode(
            idx.id_map(),
            idx.id_map().next_id(),
            &tombstones,
            graph_hash,
            data_hash,
        );

        let mut wrapper = Vec::with_capacity(
            crate::persistence::HEADER_LEN + body.bytes.len() + crate::persistence::FOOTER_LEN,
        );
        wrapper.extend_from_slice(&header.encode());
        wrapper.extend_from_slice(&body.bytes);
        let footer = compute_footer(&wrapper);
        wrapper.extend_from_slice(&footer);

        // 6. `.brain` is the snapshot-complete marker. Write last so a
        //    partial directory (only graph + data written before crash)
        //    fails the "load .brain first" probe and the caller cleanly
        //    falls back to arena rebuild.
        std::fs::write(dir.join(format!("{basename}.brain")), &wrapper)?;
        Ok(true)
    }

    /// Reload a snapshot triple+wrapper into `(HnswIndex, taken_at_lsn)`.
    /// Verifies the wrapper's magic + version + header CRC + footer
    /// BLAKE3, refuses on a `shard_uuid` mismatch, then verifies each
    /// sibling file's BLAKE3 matches the wrapper body. Any failure
    /// returns a clear error so the caller can fall back to a fresh
    /// rebuild.
    ///
    /// Returns the bare index rather than a wrapped `(Self, Writer)`
    /// so the caller (`spawn_shard`) can `swap()` the loaded index into
    /// an already-constructed `SharedHnsw` without disturbing the
    /// writer it has already wired into the rest of the stack.
    pub fn load_snapshot(
        dir: &std::path::Path,
        basename: &str,
        expected_shard_uuid: [u8; 16],
    ) -> Result<(HnswIndex, u64), HnswError> {
        use crate::persistence::{
            read_brain_file, verify_footer, BodyError, Header, HeaderError, ParsedBody, FOOTER_LEN,
            HEADER_LEN,
        };

        // 1. Wrapper.
        let wrapper_path = dir.join(format!("{basename}.brain"));
        let wrapper = read_brain_file(&wrapper_path)?;
        if !verify_footer(&wrapper) {
            return Err(HnswError::SnapshotCorrupt(
                "wrapper footer BLAKE3 mismatch".into(),
            ));
        }
        if wrapper.len() < HEADER_LEN + FOOTER_LEN {
            return Err(HnswError::SnapshotCorrupt(
                "wrapper smaller than header+footer".into(),
            ));
        }
        let header = Header::parse(&wrapper[..HEADER_LEN]).map_err(|e: HeaderError| {
            HnswError::SnapshotCorrupt(format!("wrapper header: {e:?}"))
        })?;
        if header.shard_uuid != expected_shard_uuid {
            return Err(HnswError::SnapshotCorrupt(format!(
                "shard_uuid mismatch: expected {:?}, got {:?}",
                expected_shard_uuid, header.shard_uuid
            )));
        }
        let body_bytes = &wrapper[HEADER_LEN..wrapper.len() - FOOTER_LEN];
        let body = ParsedBody::parse(body_bytes)
            .map_err(|e: BodyError| HnswError::SnapshotCorrupt(format!("wrapper body: {e:?}")))?;

        // 2. Graph + data sibling-hash verification.
        let graph_path = dir.join(format!("{basename}.hnsw.graph"));
        let data_path = dir.join(format!("{basename}.hnsw.data"));
        let graph_hash = blake3_file(&graph_path)?;
        if graph_hash != body.graph_hash {
            return Err(HnswError::SnapshotCorrupt("graph BLAKE3 mismatch".into()));
        }
        let data_hash = blake3_file(&data_path)?;
        if data_hash != body.data_hash {
            return Err(HnswError::SnapshotCorrupt("data BLAKE3 mismatch".into()));
        }

        // 3. hnsw_rs reload as the full-precision cosine graph.
        //    `load_hnsw` returns `Hnsw<'b, ...>` where `'b` is bounded by
        //    the `HnswIo`'s lifetime. Brain stores the inner Hnsw as
        //    `'static` (the `HnswIndex` contract), so we leak the io. The
        //    leaked struct is small and the leak is bounded by
        //    `O(shard restarts)`, freed at process exit. The graph itself
        //    is owned by `Hnsw` after `load_hnsw` returns, so we're not
        //    leaking the graph bytes — only the small handle.
        let io_ref: &'static mut hnsw_rs::hnswio::HnswIo =
            Box::leak(Box::new(hnsw_rs::hnswio::HnswIo::new(dir, basename)));
        let inner = io_ref
            .load_hnsw::<f32, hnsw_rs::prelude::DistCosine>()
            .map_err(|e| HnswError::SnapshotCorrupt(format!("hnsw_rs load: {e}")))?;

        // 4. Rebuild IdMap + TombstoneBitmap + params.
        let id_map = crate::idmap::IdMap::from_snapshot(body.id_map_entries, body.next_internal_id);
        let tombstones = crate::tombstones::TombstoneBitmap::from_snapshot(
            body.tombstone_words,
            body.tombstone_set_count as usize,
        );
        let params = crate::params::IndexParams::default_v1();

        // 5. Assemble. Caller decides whether to wrap with `from_index`
        //    (standalone usage / tests) or `swap` into an existing
        //    SharedHnsw (recovery in spawn_shard).
        let idx = HnswIndex::from_persisted_parts(params, inner, id_map, tombstones);
        Ok((idx, header.taken_at_lsn))
    }
}

/// Stream BLAKE3 over a file. Used at save+load time to verify
/// cross-file integrity in the snapshot triple.
fn blake3_file(path: &std::path::Path) -> Result<[u8; 32], HnswError> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hasher = blake3::Hasher::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(*hasher.finalize().as_bytes())
}

/// A published graph with monotonic subject-erasure visibility.
struct MainEpoch {
    index: HnswIndex,
    epoch_id: u64,
    revoked: Box<[AtomicU64]>,
    revoked_count: AtomicUsize,
}

impl MainEpoch {
    fn new(index: HnswIndex, epoch_id: u64) -> Self {
        let words = (index.id_map().next_id() as usize).div_ceil(64);
        Self {
            index,
            epoch_id,
            revoked: (0..words).map(|_| AtomicU64::new(0)).collect(),
            revoked_count: AtomicUsize::new(0),
        }
    }

    fn is_revoked(&self, id: MemoryId) -> bool {
        self.index.id_map().lookup_forward(id).is_some_and(|id| {
            let (word, mask) = Self::revocation_bit(id);
            self.revoked[word].load(AtomicOrdering::Acquire) & mask != 0
        })
    }

    /// Returns `None` when the ID is absent from the published index,
    /// `Some(true)` when this call set its revocation bit, and
    /// `Some(false)` when the bit was already set.
    fn revoke(&self, id: MemoryId) -> Option<bool> {
        let id = self.index.id_map().lookup_forward(id)?;
        let (word, mask) = Self::revocation_bit(id);
        let previous = self.revoked[word].fetch_or(mask, AtomicOrdering::AcqRel);
        let newly_revoked = previous & mask == 0;
        if newly_revoked && !self.index.tombstones().is_set(id) {
            self.revoked_count.fetch_add(1, AtomicOrdering::Relaxed);
        }
        Some(newly_revoked)
    }

    fn revocation_bit(id: u32) -> (usize, u64) {
        (id as usize / 64, 1_u64 << (id % 64))
    }

    fn is_tombstoned(&self, id: MemoryId) -> bool {
        self.index.is_tombstoned(id) || self.is_revoked(id)
    }

    fn snapshot_tombstones(&self) -> TombstoneBitmap {
        let mut tombstones = self.index.tombstones().clone();
        for (word, revoked) in self.revoked.iter().enumerate() {
            let mut bits = revoked.load(AtomicOrdering::Acquire);
            while bits != 0 {
                let id = word as u32 * 64 + bits.trailing_zeros();
                tombstones.set(id);
                bits &= bits - 1;
            }
        }
        tombstones
    }
}

#[derive(Clone)]
enum PendingValue {
    Vector(Arc<[f32; VECTOR_DIM]>),
    Tombstone,
}

#[derive(Clone)]
struct PendingEntryState {
    revision: u64,
    value: PendingValue,
}

#[derive(Clone, Default)]
struct PendingView {
    entries: HashMap<MemoryId, PendingEntryState>,
    revision: u64,
}

impl PendingView {
    fn apply(&mut self, id: MemoryId, value: PendingValue) {
        self.revision = self
            .revision
            .checked_add(1)
            .expect("pending revision exhausted");
        self.entries.insert(
            id,
            PendingEntryState {
                revision: self.revision,
                value,
            },
        );
    }

    fn live_vectors(&self) -> impl Iterator<Item = (MemoryId, &[f32; VECTOR_DIM])> {
        self.entries
            .iter()
            .filter_map(|(&id, entry)| match &entry.value {
                PendingValue::Vector(vector) => Some((id, vector.as_ref())),
                PendingValue::Tombstone => None,
            })
    }
}

#[derive(Clone)]
struct ReadView {
    epoch: Arc<MainEpoch>,
    pending: PendingView,
}

impl ReadView {
    fn shadows_published(&self, id: MemoryId) -> bool {
        self.pending.entries.contains_key(&id) || self.epoch.is_revoked(id)
    }
}

/// Maximum number of occupied or reserved slots in the live pending overlay.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(transparent)]
pub struct PendingCapacity(NonZeroUsize);

impl PendingCapacity {
    /// Create a pending slot limit, rejecting zero slots.
    #[must_use]
    pub const fn new(slots: usize) -> Option<Self> {
        match NonZeroUsize::new(slots) {
            Some(slots) => Some(Self(slots)),
            None => None,
        }
    }

    /// Return the maximum number of occupied or reserved pending slots.
    #[must_use]
    pub const fn get(self) -> usize {
        self.0.get()
    }
}

impl Default for PendingCapacity {
    fn default() -> Self {
        Self(NonZeroUsize::new(1024).unwrap())
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum PendingAdmissionError {
    /// Permanent refusal because the batch exceeds the total pending capacity.
    #[error("pending batch needs {requested} slots but capacity is {capacity}")]
    BatchTooLarge { requested: usize, capacity: usize },
    /// Retryable refusal until publication or dropped reservations free enough slots.
    #[error("pending batch needs {requested} slots but only {available} are available")]
    Full { requested: usize, available: usize },
}

/// A memory mutation applied in batch order.
#[derive(Clone, Copy, Debug)]
pub enum PendingMutation<'a> {
    Upsert(MemoryId, &'a [f32; VECTOR_DIM]),
    Tombstone(MemoryId),
}

/// Credits for one batch. Dropping the reservation releases its credits.
pub struct PendingReservation {
    state: Arc<SharedState>,
    credits: usize,
}

impl PendingReservation {
    /// Apply a batch atomically to the pending overlay without a capacity refusal.
    ///
    /// # Panics
    ///
    /// Panics if the batch exceeds the reserved credits, at one credit per mutation.
    pub fn commit(mut self, batch: &[PendingMutation<'_>]) {
        assert!(
            batch.len() <= self.credits,
            "pending batch exceeds its reservation"
        );
        if batch.is_empty() {
            return;
        }
        let count_demand = self.state.update(|view, mutations| {
            for mutation in batch {
                let (id, value) = match *mutation {
                    PendingMutation::Upsert(id, vector) => {
                        (id, PendingValue::Vector(Arc::new(*vector)))
                    }
                    PendingMutation::Tombstone(id) => (id, PendingValue::Tombstone),
                };
                view.pending.apply(id, value);
            }
            mutations.reserved -= self.credits;
            self.state
                .has_count_demand(mutations, view.pending.entries.len())
        });
        self.credits = 0;
        if count_demand {
            self.state.signal_pending_count();
        }
    }
}

impl Drop for PendingReservation {
    fn drop(&mut self) {
        if self.credits != 0 {
            self.state.mutations.lock().reserved -= self.credits;
        }
    }
}

struct SharedState {
    view: ArcSwap<ReadView>,
    capacity: PendingCapacity,
    mutations: Mutex<MutationState>,
    pending_count_tx: flume::Sender<()>,
    pending_count_rx: flume::Receiver<()>,
}

#[derive(Default)]
struct MutationState {
    reserved: usize,
    publication_active: bool,
    retired_epoch: RetiredEpoch,
    erasure_generation: u64,
    pending_refused: bool,
}

#[derive(Default)]
enum RetiredEpoch {
    #[default]
    Empty,
    Held(Arc<MainEpoch>),
    Reclaiming,
}

impl SharedState {
    fn signal_pending_count(&self) {
        let _ = self.pending_count_tx.try_send(());
    }

    fn has_count_demand(&self, mutations: &MutationState, occupied: usize) -> bool {
        occupied >= self.capacity.get().div_ceil(2) || (mutations.pending_refused && occupied > 0)
    }

    fn update<R>(&self, update: impl FnOnce(&mut ReadView, &mut MutationState) -> R) -> R {
        let (result, retired) = {
            let mut mutations = self.mutations.lock();
            let mut next = self.view.load().as_ref().clone();
            let result = update(&mut next, &mut mutations);
            (result, self.view.swap(Arc::new(next)))
        };
        drop(retired);
        result
    }
}

/// Exclusive ownership of a rebuild captured before scanning durable vectors.
pub struct PendingPublication {
    state: Arc<SharedState>,
    captured: Arc<ReadView>,
    erasure_generation: u64,
}

/// Count demand could not claim the lease because a build is active.
#[derive(Debug)]
pub struct PublicationBusy;

/// A replacement epoch bound to the lease that captured its build input.
pub struct PreparedPublication {
    epoch: Arc<MainEpoch>,
    lease: PendingPublication,
}

impl PendingPublication {
    /// Supply searchable vectors from the captured epoch, then apply pending mutations.
    /// Unreadable IDs must be disjoint from the supplied vector IDs.
    pub fn fold_unreadable_and_pending_into(
        &self,
        unreadable: &std::collections::HashSet<MemoryId>,
        vectors: &mut Vec<(MemoryId, [f32; VECTOR_DIM])>,
    ) {
        self.captured
            .epoch
            .index
            .append_searchable_vectors(unreadable, vectors);
        self.fold_pending_into(vectors);
    }

    /// Apply the captured overlay to a durable list of unique memory IDs.
    pub fn fold_pending_into(&self, vectors: &mut Vec<(MemoryId, [f32; VECTOR_DIM])>) {
        let positions: HashMap<_, _> = vectors
            .iter()
            .enumerate()
            .map(|(position, (id, _))| (*id, position))
            .collect();
        let entries = &self.captured.pending.entries;
        for (&id, entry) in entries {
            if let PendingValue::Vector(vector) = &entry.value {
                if let Some(&position) = positions.get(&id) {
                    vectors[position].1 = **vector;
                } else {
                    vectors.push((id, **vector));
                }
            }
        }
        vectors.retain(|(id, _)| {
            !self.captured.epoch.is_revoked(*id)
                && !entries
                    .get(id)
                    .is_some_and(|entry| matches!(&entry.value, PendingValue::Tombstone))
        });
    }

    /// Construct the replacement epoch on the blocking pool.
    pub fn prepare(self, index: HnswIndex) -> PreparedPublication {
        let epoch_id = self.captured.epoch.epoch_id.wrapping_add(1);
        PreparedPublication {
            epoch: Arc::new(MainEpoch::new(index, epoch_id)),
            lease: self,
        }
    }
}

impl PreparedPublication {
    /// Install the epoch or return it for disposal on the blocking pool.
    pub fn publish(self) -> Result<FlushReport, Self> {
        let lease = &self.lease;
        let (report, retired, count_demand) = {
            let mut mutations = lease.state.mutations.lock();
            let current = lease.state.view.load();
            if current.epoch.epoch_id != lease.captured.epoch.epoch_id
                || mutations.erasure_generation != lease.erasure_generation
                || !matches!(mutations.retired_epoch, RetiredEpoch::Empty)
            {
                drop(mutations);
                return Err(self);
            }

            let mut pending = current.pending.clone();
            let before = pending.entries.len();
            pending.entries.retain(|id, entry| {
                lease
                    .captured
                    .pending
                    .entries
                    .get(id)
                    .is_none_or(|folded| folded.revision != entry.revision)
            });
            let remaining = pending.entries.len();
            let report = FlushReport {
                entries_flushed: before - remaining,
                new_epoch: self.epoch.epoch_id,
                main_len_after: self.epoch.index.len(),
            };
            let retired = lease.state.view.swap(Arc::new(ReadView {
                epoch: self.epoch,
                pending,
            }));
            mutations.retired_epoch = RetiredEpoch::Held(Arc::clone(&retired.epoch));
            mutations.pending_refused = false;
            let count_demand = lease.state.has_count_demand(&mutations, remaining);
            (report, retired, count_demand)
        };
        if count_demand {
            lease.state.signal_pending_count();
        }
        drop(retired);
        Ok(report)
    }
}

impl Drop for PendingPublication {
    fn drop(&mut self) {
        self.state.mutations.lock().publication_active = false;
    }
}

/// Result of installing a rebuilt graph.
#[derive(Debug, Clone)]
pub struct FlushReport {
    pub entries_flushed: usize,
    pub new_epoch: u64,
    pub main_len_after: usize,
}

/// Cloneable reader handle for the shared memory index.
#[derive(Clone)]
pub struct SharedHnsw {
    state: Arc<SharedState>,
}

/// Single-writer handle. Not `Clone`.
pub struct Writer {
    state: Arc<SharedState>,
}

/// Counts pending removals, new published revocations, and index residency.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct EraseReport {
    in_pending: usize,
    in_published: usize,
    absent: usize,
    hidden: usize,
}

impl EraseReport {
    /// Counts IDs removed from the pending tier.
    #[must_use]
    pub fn in_pending(&self) -> usize {
        self.in_pending
    }

    /// Counts IDs whose published revocation bit this call set.
    #[must_use]
    pub fn in_published(&self) -> usize {
        self.in_published
    }

    /// Counts IDs absent from both tiers.
    #[must_use]
    pub fn absent(&self) -> usize {
        self.absent
    }

    /// Requests found in either tier, including previously revoked published IDs.
    #[must_use]
    pub fn hidden(&self) -> usize {
        self.hidden
    }
}

impl SharedHnsw {
    /// Wrap an existing [`HnswIndex`], returning the reader/writer pair.
    #[must_use]
    pub fn from_index(idx: HnswIndex) -> (Self, Writer) {
        Self::from_index_with_capacity(idx, PendingCapacity::default())
    }

    fn from_index_with_capacity(idx: HnswIndex, capacity: PendingCapacity) -> (Self, Writer) {
        let (pending_count_tx, pending_count_rx) = flume::bounded(1);
        let state = Arc::new(SharedState {
            view: ArcSwap::from_pointee(ReadView {
                epoch: Arc::new(MainEpoch::new(idx, 0)),
                pending: PendingView::default(),
            }),
            capacity,
            mutations: Mutex::new(MutationState::default()),
            pending_count_tx,
            pending_count_rx,
        });
        let reader = Self {
            state: Arc::clone(&state),
        };
        (reader, Writer { state })
    }

    /// Subscribe the shard publisher to coalesced pending-count demand.
    #[must_use]
    pub fn pending_count_receiver(&self) -> flume::Receiver<()> {
        self.state.pending_count_rx.clone()
    }

    // ----- Reader methods --------------------------------------------------

    /// Top-`k` nearest neighbours of `query`. Returns
    /// `(MemoryId, cosine_similarity)` pairs sorted descending by
    /// similarity. The main graph scores exact cosine directly; the
    /// pending buffer is brute-forced at exact cosine. Tombstoned
    /// candidates (in either tier) are dropped; `filter` runs as an
    /// extra predicate alongside the always-on tombstone filter.
    #[must_use]
    pub fn search<F>(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
        filter: F,
    ) -> Vec<(MemoryId, f32)>
    where
        F: Fn(MemoryId) -> bool,
    {
        if k == 0 {
            return Vec::new();
        }

        let view = self.state.view.load_full();
        let main_hits = view
            .epoch
            .index
            .search(query, k, ef, |id| !view.shadows_published(id) && filter(id));
        let pending_hits = Self::pending_search(&view.pending, query, k, &|id| {
            !view.epoch.is_revoked(id) && filter(id)
        });
        merge_dedupe_descending(main_hits, pending_hits, k)
    }

    /// Search with bounded candidate storage and admission calls.
    /// Exact pending scoring scans the pinned overlay. Admission may return
    /// fewer than `k` hits on exhaustion.
    #[must_use]
    pub fn search_scoped<F>(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
        filter: F,
    ) -> Vec<(MemoryId, f32)>
    where
        F: Fn(MemoryId) -> bool,
    {
        if k == 0 {
            return Vec::new();
        }

        let view = self.state.view.load_full();
        let ceiling = view.epoch.index.params().ef_search_max;
        let mut candidates = BinaryHeap::with_capacity(ceiling.min(view.pending.entries.len()));
        let mut pending_live = 0;
        for (id, vector) in view.pending.live_vectors() {
            pending_live += 1;
            #[cfg(test)]
            pending_measurement::record_pending_score();
            let candidate = RankedHit((id, dot(query, vector)));
            if candidates.len() < ceiling {
                candidates.push(candidate);
            } else if let Some(mut worst) = candidates.peek_mut() {
                if candidate < *worst {
                    *worst = candidate;
                }
            }
        }

        let published_admission_checks = Cell::new(0_usize);
        let main_hits = view.epoch.index.search_scoped(query, k, ef, |id| {
            if view.shadows_published(id) {
                return false;
            }
            published_admission_checks.set(published_admission_checks.get() + 1);
            filter(id)
        });
        let published_admission_checks = published_admission_checks.get();
        let pending_budget = ceiling.min(
            ceiling
                .saturating_mul(2)
                .saturating_sub(published_admission_checks),
        );
        let pending_window = candidates.len();
        let mut pending_hits = Vec::with_capacity(k.min(pending_window).min(pending_budget));
        let mut pending_admission_checks = 0;
        let ranked = candidates.into_sorted_vec();
        for RankedHit((id, score)) in ranked.into_iter().take(pending_budget) {
            pending_admission_checks += 1;
            if !view.epoch.is_revoked(id) && filter(id) {
                pending_hits.push((id, score));
                if pending_hits.len() == k {
                    break;
                }
            }
        }
        if pending_hits.len() < k
            && pending_live > pending_admission_checks
            && pending_admission_checks == pending_budget
        {
            tracing::debug!(
                pending_live,
                pending_window,
                pending_admission_checks,
                published_admission_checks,
                "hnsw scoped search exhausted its pending admission budget"
            );
        }
        merge_dedupe_descending(main_hits, pending_hits, k)
    }

    /// Top-`k` nearest neighbours, excluding tombstoned memories.
    /// Convenience for the common case.
    #[must_use]
    pub fn search_active(
        &self,
        query: &[f32; VECTOR_DIM],
        k: usize,
        ef: Option<usize>,
    ) -> Vec<(MemoryId, f32)> {
        self.search(query, k, ef, |_| true)
    }

    /// Is `memory_id` present (and not tombstoned) in either tier?
    #[must_use]
    pub fn contains(&self, memory_id: MemoryId) -> bool {
        let view = self.state.view.load();
        if view.epoch.is_revoked(memory_id) {
            return false;
        }
        match view.pending.entries.get(&memory_id) {
            Some(entry) => matches!(&entry.value, PendingValue::Vector(_)),
            None => {
                view.epoch.index.contains(memory_id) && !view.epoch.index.is_tombstoned(memory_id)
            }
        }
    }

    /// Is `memory_id` tombstoned in the current view?
    #[must_use]
    pub fn is_tombstoned(&self, memory_id: MemoryId) -> bool {
        let view = self.state.view.load();
        if view.epoch.is_revoked(memory_id) {
            return true;
        }
        match view.pending.entries.get(&memory_id) {
            Some(entry) => matches!(&entry.value, PendingValue::Tombstone),
            None => view.epoch.index.is_tombstoned(memory_id),
        }
    }

    /// Approximate combined size: published main plus live pending entries.
    #[must_use]
    pub fn len(&self) -> usize {
        let view = self.state.view.load();
        view.epoch.index.len() + view.pending.live_vectors().count()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        let view = self.state.view.load();
        view.epoch.index.is_empty() && view.pending.live_vectors().next().is_none()
    }

    /// Combined tombstone count: main's bitmap plus pending tombstones
    /// that are absent from the bitmap.
    #[must_use]
    pub fn tombstone_count(&self) -> usize {
        let view = self.state.view.load();
        let index = &view.epoch.index;
        index.tombstone_count()
            + view.epoch.revoked_count.load(AtomicOrdering::Relaxed)
            + view
                .pending
                .entries
                .iter()
                .filter(|(id, entry)| {
                    matches!(&entry.value, PendingValue::Tombstone)
                        && !view.epoch.is_tombstoned(**id)
                })
                .count()
    }

    /// Index params of the published main.
    #[must_use]
    pub fn params(&self) -> IndexParams {
        self.state.view.load().epoch.index.params()
    }

    #[must_use]
    pub fn epoch(&self) -> u64 {
        self.state.view.load().epoch.epoch_id
    }

    /// Install a bootstrap graph before live overlay mutations and reservations.
    pub fn swap(&self, new_index: HnswIndex) {
        let mut epoch = MainEpoch::new(new_index, 0);
        self.state.update(|view, mutations| {
            assert!(
                view.pending.entries.is_empty() && mutations.reserved == 0,
                "bootstrap installation requires an empty overlay and no reservations"
            );
            epoch.epoch_id = view.epoch.epoch_id.wrapping_add(1);
            view.epoch = Arc::new(epoch);
            mutations.pending_refused = false;
        });
    }

    /// Reclaim the retired epoch on the blocking pool.
    /// Returns false while the epoch is pinned or reclamation is in progress.
    pub fn reclaim_retired_epoch(&self) -> bool {
        let retired = {
            let mut mutations = self.state.mutations.lock();
            match &mutations.retired_epoch {
                RetiredEpoch::Empty => return true,
                RetiredEpoch::Held(epoch) if Arc::strong_count(epoch) == 1 => {
                    std::mem::replace(&mut mutations.retired_epoch, RetiredEpoch::Reclaiming)
                }
                RetiredEpoch::Held(_) | RetiredEpoch::Reclaiming => return false,
            }
        };
        drop(retired);
        self.state.mutations.lock().retired_epoch = RetiredEpoch::Empty;
        true
    }

    /// Capture the build input, returning `None` while another build holds the lease.
    pub fn try_begin_publication(&self) -> Option<PendingPublication> {
        let mut mutations = self.state.mutations.lock();
        self.claim_publication(&mut mutations, self.state.view.load_full())
            .ok()
    }

    /// Claim a publication only while committed pending entries warrant one.
    pub fn try_begin_count_publication(
        &self,
    ) -> Result<Option<PendingPublication>, PublicationBusy> {
        let mut mutations = self.state.mutations.lock();
        let captured = self.state.view.load_full();
        if !self
            .state
            .has_count_demand(&mutations, captured.pending.entries.len())
        {
            return Ok(None);
        }
        self.claim_publication(&mut mutations, captured).map(Some)
    }

    fn claim_publication(
        &self,
        mutations: &mut MutationState,
        captured: Arc<ReadView>,
    ) -> Result<PendingPublication, PublicationBusy> {
        if mutations.publication_active {
            return Err(PublicationBusy);
        }
        mutations.publication_active = true;
        Ok(PendingPublication {
            state: Arc::clone(&self.state),
            captured,
            erasure_generation: mutations.erasure_generation,
        })
    }

    /// Number of pending mutations awaiting publication, including tombstones.
    #[must_use]
    pub fn pending_mutation_count(&self) -> usize {
        self.state.view.load().pending.entries.len()
    }

    /// Count of live pending entries.
    #[must_use]
    pub fn pending_len(&self) -> usize {
        self.state.view.load().pending.live_vectors().count()
    }

    // ----- Private helpers -------------------------------------------------

    /// Brute-force exact-cosine over the pending buffer. Pending holds
    /// full-precision vectors, so the score matches main's scale.
    fn pending_search<F>(
        pending: &PendingView,
        query: &[f32; VECTOR_DIM],
        k: usize,
        filter: &F,
    ) -> Vec<(MemoryId, f32)>
    where
        F: Fn(MemoryId) -> bool,
    {
        let mut scored: Vec<_> = pending
            .live_vectors()
            .filter(|(id, _)| filter(*id))
            .map(|(id, vector)| (id, dot(query, vector)))
            .collect();
        sort_and_truncate(&mut scored, k);
        scored
    }
}

impl Writer {
    /// Reserve one slot per mutation before applying a live write batch.
    pub fn try_reserve(
        &self,
        requested: usize,
    ) -> Result<PendingReservation, PendingAdmissionError> {
        let capacity = self.state.capacity.get();
        if requested > capacity {
            return Err(PendingAdmissionError::BatchTooLarge {
                requested,
                capacity,
            });
        }
        if requested != 0 {
            let mut mutations = self.state.mutations.lock();
            let occupied = self.state.view.load().pending.entries.len();
            let available = capacity
                .saturating_sub(occupied)
                .saturating_sub(mutations.reserved);
            if requested > available {
                mutations.pending_refused = true;
                drop(mutations);
                if occupied != 0 {
                    self.state.signal_pending_count();
                }
                return Err(PendingAdmissionError::Full {
                    requested,
                    available,
                });
            }
            mutations.reserved += requested;
        }
        Ok(PendingReservation {
            state: Arc::clone(&self.state),
            credits: requested,
        })
    }

    fn apply_one(&self, mutation: PendingMutation<'_>) -> Result<(), PendingAdmissionError> {
        let reservation = self.try_reserve(1)?;
        reservation.commit(&[mutation]);
        Ok(())
    }

    /// Insert a full-precision vector into the visible pending overlay.
    pub fn insert(
        &mut self,
        memory_id: MemoryId,
        vector: &[f32; VECTOR_DIM],
    ) -> Result<(), PendingAdmissionError> {
        self.apply_one(PendingMutation::Upsert(memory_id, vector))
    }

    /// Mark a memory tombstoned. Visible immediately via
    /// [`SharedHnsw::is_tombstoned`].
    pub fn mark_tombstoned(&mut self, memory_id: MemoryId) -> Result<(), PendingAdmissionError> {
        self.apply_one(PendingMutation::Tombstone(memory_id))
    }

    /// Hide a subject-erased memory without reserving pending capacity.
    /// Returns whether either tier held the ID and fences any captured build.
    pub fn erase(&mut self, memory_id: MemoryId) -> bool {
        self.erase_batch(&[memory_id]).hidden() == 1
    }

    /// Revokes every resident published ID in the batch and removes all
    /// matching pending entries in one view swap if any are present.
    /// A non-empty batch advances the erasure generation once to fence
    /// captured builds. An empty batch changes nothing.
    pub fn erase_batch(&mut self, ids: &[MemoryId]) -> EraseReport {
        let mut report = EraseReport::default();
        if ids.is_empty() {
            return report;
        }

        let retired = {
            let mut mutations = self.state.mutations.lock();
            mutations.erasure_generation = mutations
                .erasure_generation
                .checked_add(1)
                .expect("erasure generation exhausted");
            let current = self.state.view.load_full();
            let mut next: Option<ReadView> = None;
            for &id in ids {
                let published = current.epoch.revoke(id);
                let pending = match &mut next {
                    Some(view) => view.pending.entries.remove(&id).is_some(),
                    None if current.pending.entries.contains_key(&id) => {
                        let mut view = current.as_ref().clone();
                        view.pending.entries.remove(&id);
                        next = Some(view);
                        true
                    }
                    None => false,
                };
                report.in_pending += pending as usize;
                report.in_published += (published == Some(true)) as usize;
                if pending || published.is_some() {
                    report.hidden += 1;
                } else {
                    report.absent += 1;
                }
            }
            next.map(|view| self.state.view.swap(Arc::new(view)))
        };
        drop(retired);
        report
    }
}

// ===== Helpers =============================================================

/// Dot product of two equal-length `f32` vectors. With L2-normalised
/// inputs (the embedder's outputs) this equals cosine similarity.
fn dot(a: &[f32; VECTOR_DIM], b: &[f32; VECTOR_DIM]) -> f32 {
    let mut sum = 0.0_f32;
    for i in 0..VECTOR_DIM {
        sum += a[i] * b[i];
    }
    sum
}

/// Merge main and pending hit lists, dedupe by `MemoryId` (pending
/// wins on collision), sort descending by similarity, truncate to `k`.
///
/// The ordering is a *total* order: score descending, then `MemoryId`
/// ascending. The id tie-break is load-bearing, not cosmetic. The
/// dedupe runs through a `HashMap`, so `into_iter` hands back an
/// arbitrary order; a score-only comparator leaves equal-scoring
/// entries in that arbitrary relative order, and `truncate(k)` then
/// keeps an arbitrary subset of any tie group straddling the cut. Two
/// identical searches over one unchanged index could disagree. Same
/// convention as `HypeHnswIndex::search_with_ef`.
fn merge_dedupe_descending(
    main: Vec<(MemoryId, f32)>,
    pending: Vec<(MemoryId, f32)>,
    k: usize,
) -> Vec<(MemoryId, f32)> {
    use std::collections::HashMap;
    let mut by_id: HashMap<MemoryId, f32> = HashMap::with_capacity(main.len() + pending.len());
    for (id, score) in main {
        by_id.insert(id, score);
    }
    for (id, score) in pending {
        // Pending overrides main if both present.
        by_id.insert(id, score);
    }
    let mut merged: Vec<(MemoryId, f32)> = by_id.into_iter().collect();
    sort_and_truncate(&mut merged, k);
    merged
}

fn sort_and_truncate(scored: &mut Vec<(MemoryId, f32)>, k: usize) {
    scored.sort_by(compare_hits);
    scored.truncate(k);
}

fn compare_hits(a: &(MemoryId, f32), b: &(MemoryId, f32)) -> Ordering {
    b.1.partial_cmp(&a.1)
        .unwrap_or_else(|| b.1.total_cmp(&a.1))
        .then_with(|| a.0.raw().cmp(&b.0.raw()))
}

struct RankedHit((MemoryId, f32));

impl Ord for RankedHit {
    fn cmp(&self, other: &Self) -> Ordering {
        compare_hits(&self.0, &other.0)
    }
}

impl PartialOrd for RankedHit {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for RankedHit {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for RankedHit {}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    fn mid(slot: u8) -> MemoryId {
        MemoryId::pack(1, slot as u64, 1)
    }

    fn unit_at_angle(angle_radians: f32) -> [f32; VECTOR_DIM] {
        let mut v = [0.0_f32; VECTOR_DIM];
        v[0] = angle_radians.cos();
        v[1] = angle_radians.sin();
        v
    }

    fn build_shared() -> (SharedHnsw, Writer) {
        let idx = HnswIndex::new(IndexParams::default_v1()).unwrap();
        SharedHnsw::from_index(idx)
    }

    fn with_test_capacity(slots: usize) -> (SharedHnsw, Writer) {
        SharedHnsw::new_with_pending_capacity(
            IndexParams::default_v1(),
            PendingCapacity::new(slots).unwrap(),
        )
        .unwrap()
    }

    #[test]
    fn pending_capacity_rejects_oversized_batch() {
        let (_, writer) = with_test_capacity(2);
        assert!(matches!(
            writer.try_reserve(3),
            Err(PendingAdmissionError::BatchTooLarge {
                requested: 3,
                capacity: 2
            })
        ));
        assert!(writer.try_reserve(2).is_ok());
    }

    #[test]
    fn pending_capacity_counts_unapplied_reservations_and_refunds_on_drop() {
        let (reader, writer) = with_test_capacity(2);
        let first = writer.try_reserve(1).unwrap();
        let second = writer.try_reserve(1).unwrap();
        assert_eq!(reader.pending_len(), 0);
        assert!(matches!(
            writer.try_reserve(1),
            Err(PendingAdmissionError::Full {
                requested: 1,
                available: 0
            })
        ));
        writer.try_reserve(0).unwrap().commit(&[]);
        drop(first);
        assert!(writer.try_reserve(1).is_ok());
        drop(second);
        assert!(writer.try_reserve(2).is_ok());
    }

    #[test]
    fn pending_capacity_repeated_ids_release_unused_credits() {
        let (reader, writer) = with_test_capacity(3);
        let vector = unit_at_angle(0.0);
        let id = mid(1);
        writer.try_reserve(3).unwrap().commit(&[
            PendingMutation::Upsert(id, &vector),
            PendingMutation::Tombstone(id),
            PendingMutation::Upsert(id, &vector),
        ]);
        assert_eq!(reader.pending_len(), 1);
        assert!(reader.contains(id));
        assert!(!reader.is_tombstoned(id));
        assert!(writer.try_reserve(2).is_ok());
    }

    #[test]
    fn pending_capacity_one_counts_tombstone_only_ids() {
        assert!(PendingCapacity::new(0).is_none());
        let (reader, mut writer) = with_test_capacity(1);
        writer.mark_tombstoned(mid(1)).unwrap();
        assert_eq!(reader.pending_mutation_count(), 1);
        assert_eq!(reader.pending_len(), 0);
        assert!(reader.is_tombstoned(mid(1)));
        assert!(matches!(
            writer.try_reserve(1),
            Err(PendingAdmissionError::Full {
                requested: 1,
                available: 0
            })
        ));
        assert!(writer.insert(mid(2), &unit_at_angle(0.0)).is_err());
        assert!(writer.mark_tombstoned(mid(2)).is_err());
        assert!(!reader.contains(mid(2)));
        assert!(!reader.is_tombstoned(mid(2)));
    }

    #[test]
    fn bounded_published_search_limits_sparse_admission() {
        use std::cell::Cell;

        const CEILING: usize = 18;
        const K: usize = 2;
        let query = unit_at_angle(0.0);
        let allowed = mid(5);
        let mut absent_checks = Vec::new();
        for size in [32_u8, 64] {
            let params = IndexParams {
                m: 64,
                ef_search: 10,
                ef_search_max: CEILING,
                ..IndexParams::default_v1()
            };
            let mut index = HnswIndex::with_capacity_hint(params, usize::from(size)).unwrap();
            for slot in 1..=size {
                let angle = match slot {
                    1..=4 => 0.05 * f32::from(slot),
                    5 => 0.3,
                    _ => 0.5 + 0.01 * f32::from(slot),
                };
                index.insert(mid(slot), &unit_at_angle(angle)).unwrap();
            }
            let (reader, _writer) = SharedHnsw::from_index(index);
            let unscoped = reader.search_active(&query, K, None);
            assert_eq!(unscoped.len(), K);
            let stronger = [mid(1), mid(2), mid(3), mid(4)];
            assert!(unscoped.iter().all(|(id, _)| stronger.contains(id)));

            for (k, eligible) in [(K, Some(allowed)), (K, None), (usize::MAX, None)] {
                let checks = Cell::new(0);
                let hits = reader.search_scoped(&query, k, Some(usize::MAX), |id| {
                    checks.set(checks.get() + 1);
                    Some(id) == eligible
                });
                assert!(checks.get() <= 2 * CEILING);
                if let Some(id) = eligible {
                    assert_eq!(hits.len(), 1);
                    assert_eq!(hits[0].0, id);
                } else {
                    assert!(hits.is_empty());
                    if k == K {
                        absent_checks.push(checks.get());
                    } else {
                        assert!(checks.get() <= CEILING);
                    }
                }
            }
        }
        assert_eq!(absent_checks, [4 + 8 + CEILING; 2]);
    }

    #[test]
    fn bounded_pending_search_admits_outside_read_guard() {
        const CEILING: usize = 18;
        const K: usize = 2;
        let query = unit_at_angle(0.0);
        let allowed = mid(4);
        let tombstoned = mid(3);
        let params = IndexParams {
            m: 64,
            ef_search: 10,
            ef_search_max: CEILING,
            ..IndexParams::default_v1()
        };
        for size in [32_u8, 64] {
            let (reader, mut writer) = SharedHnsw::new(params).unwrap();
            for slot in (1..=size).rev() {
                let angle = match slot {
                    1..=4 => 0.1 * f32::from(slot),
                    _ => 0.5,
                };
                writer.insert(mid(slot), &unit_at_angle(angle)).unwrap();
            }
            writer.mark_tombstoned(tombstoned).unwrap();

            let unscoped = reader.search_active(&query, K, None);
            assert_eq!(unscoped[0].0, mid(1));
            assert_eq!(unscoped[1].0, mid(2));

            let writer = RefCell::new(writer);
            let checks = Cell::new(0);
            let hits = reader.search_scoped(&query, 1, None, |id| {
                drop(writer.borrow().try_reserve(1).unwrap());
                writer.borrow_mut().mark_tombstoned(tombstoned).unwrap();
                checks.set(checks.get() + 1);
                id == allowed || id == tombstoned
            });
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].0, allowed);
            assert_eq!(checks.get(), 3);

            for (k, expected_checks) in [(0, 0), (K, CEILING), (usize::MAX, CEILING)] {
                checks.set(0);
                let hits = reader.search_scoped(&query, k, None, |_| {
                    checks.set(checks.get() + 1);
                    false
                });
                assert!(hits.is_empty());
                assert_eq!(checks.get(), expected_checks);
            }

            let hits = reader.search_scoped(&query, usize::MAX, None, |_| true);
            let expected: Vec<_> = (1..=19).filter(|&slot| slot != 3).map(mid).collect();
            assert_eq!(hits.iter().map(|&(id, _)| id).collect::<Vec<_>>(), expected);
        }

        let mut index = HnswIndex::with_capacity_hint(params, 32).unwrap();
        for slot in 1..=32 {
            index
                .insert(mid(slot), &unit_at_angle(0.01 * f32::from(slot)))
                .unwrap();
        }
        let (reader, mut writer) = SharedHnsw::from_index(index);
        for slot in 33..=64 {
            writer.insert(mid(slot), &unit_at_angle(0.5)).unwrap();
        }
        let published_checks = Cell::new(0);
        let pending_checks = Cell::new(0);
        let hits = reader.search_scoped(&query, K, Some(usize::MAX), |id| {
            if id.raw() <= mid(32).raw() {
                assert_eq!(pending_checks.get(), 0);
                published_checks.set(published_checks.get() + 1);
            } else {
                pending_checks.set(pending_checks.get() + 1);
            }
            false
        });
        assert!(hits.is_empty());
        assert_eq!(published_checks.get(), 4 + 8 + CEILING);
        assert_eq!(pending_checks.get(), 6);
        assert_eq!(published_checks.get() + pending_checks.get(), 2 * CEILING);

        let replacement_id = mid(1);
        writer.insert(replacement_id, &unit_at_angle(1.0)).unwrap();
        let only_replacement = |id| id == replacement_id;
        assert!(reader
            .search_scoped(&query, 1, None, only_replacement)
            .is_empty());
        let hits = reader.search(&query, 1, None, only_replacement);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, replacement_id);
        assert!((hits[0].1 - 1.0_f32.cos()).abs() < 1e-5);
    }

    #[test]
    fn unbounded_pending_search_admits_outside_read_guard() {
        let query = unit_at_angle(0.0);
        let published = mid(1);
        let pending = mid(2);
        let mut index = HnswIndex::new(IndexParams::default_v1()).unwrap();
        index.insert(published, &query).unwrap();
        let (reader, mut writer) = SharedHnsw::from_index(index);
        writer.insert(pending, &query).unwrap();
        let writer = RefCell::new(writer);

        let hits = reader.search(&query, 1, None, |id| {
            assert!(reader.state.mutations.try_lock().is_some());
            if id == published {
                writer.borrow_mut().mark_tombstoned(pending).unwrap();
                false
            } else {
                writer.borrow_mut().mark_tombstoned(published).unwrap();
                true
            }
        });

        assert_eq!(hits, vec![(pending, 1.0)]);
        assert!(reader.search_active(&query, 1, None).is_empty());
    }

    #[test]
    fn empty_search_returns_empty() {
        let (reader, _writer) = build_shared();
        let results = reader.search_active(&unit_at_angle(0.0), 5, None);
        assert!(results.is_empty());
    }

    #[test]
    fn pending_insert_visible_to_reader_before_flush() {
        let (reader, mut writer) = build_shared();
        let v = unit_at_angle(0.0);
        writer.insert(mid(1), &v).unwrap();
        assert!(reader.contains(mid(1)));
        assert_eq!(reader.pending_len(), 1);

        // Pending hit ranks via exact cosine (1.0 against itself).
        let results = reader.search_active(&v, 1, None);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].0, mid(1));
        assert!((results[0].1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn pending_tombstone_hides_from_reader() {
        let (reader, mut writer) = build_shared();
        let v = unit_at_angle(0.0);
        writer.insert(mid(2), &v).unwrap();
        writer.mark_tombstoned(mid(2)).unwrap();
        assert!(!reader.contains(mid(2)));
        assert!(reader.is_tombstoned(mid(2)));

        let results = reader.search_active(&v, 5, None);
        assert!(results.iter().all(|(id, _)| *id != mid(2)));
    }

    #[test]
    fn swap_installs_bootstrap_graph_and_bumps_epoch() {
        let (reader, _writer) = build_shared();
        let before = reader.epoch();
        let mut replacement = HnswIndex::new(reader.params()).unwrap();
        replacement.insert(mid(1), &unit_at_angle(0.0)).unwrap();

        reader.swap(replacement);

        assert_eq!(reader.epoch(), before.wrapping_add(1));
        assert_eq!(reader.pending_len(), 0);
        assert!(reader.contains(mid(1)));
    }

    #[test]
    fn pending_publication_preserves_newer_revisions() {
        let (reader, mut writer) = build_shared();
        let vector = unit_at_angle(0.0);
        let durable_vector = unit_at_angle(1.0);
        writer.insert(mid(1), &vector).unwrap();
        writer.insert(mid(2), &vector).unwrap();

        let publication = reader.try_begin_publication().unwrap();
        assert!(reader.try_begin_publication().is_none());
        let mut vectors = vec![(mid(1), durable_vector), (mid(3), durable_vector)];
        publication.fold_pending_into(&mut vectors);
        assert_eq!(
            vectors,
            vec![(mid(1), vector), (mid(3), durable_vector), (mid(2), vector)]
        );
        let (index, _) = crate::rebuild::rebuild_impl(reader.params(), vectors).unwrap();
        writer.insert(mid(1), &vector).unwrap();

        let report = publication.prepare(index).publish().ok().unwrap();
        assert_eq!(report.entries_flushed, 1);
        assert_eq!(report.main_len_after, 3);
        assert_eq!(reader.pending_len(), 1);
        assert!(reader.contains(mid(1)));
        assert!(reader.contains(mid(2)));
        assert!(reader.contains(mid(3)));
        assert!(reader.try_begin_publication().is_some());
    }

    #[test]
    fn pending_publication_retired_epoch_freed_off_reactor() {
        let (reader, mut writer) = build_shared();
        let vector = unit_at_angle(0.0);
        let mut initial = HnswIndex::new(reader.params()).unwrap();
        initial.insert(mid(1), &vector).unwrap();
        reader.swap(initial);
        let pinned = reader.state.view.load_full();
        let old_epoch = Arc::downgrade(&pinned.epoch);
        writer.insert(mid(2), &vector).unwrap();

        let publication = reader.try_begin_publication().unwrap();
        let params = reader.params();
        let prepared = std::thread::spawn(move || {
            let mut vectors = vec![(mid(1), vector)];
            publication.fold_pending_into(&mut vectors);
            let (index, _) = crate::rebuild::rebuild_impl(params, vectors).unwrap();
            publication.prepare(index)
        })
        .join()
        .unwrap();
        prepared.publish().ok().unwrap();

        let reclaim = || {
            let reader = reader.clone();
            std::thread::spawn(move || reader.reclaim_retired_epoch())
                .join()
                .unwrap()
        };
        assert!(!reclaim());
        assert!(writer.try_reserve(1).is_ok());
        drop(pinned);
        assert_eq!(old_epoch.strong_count(), 1);
        assert!(reclaim());
        assert_eq!(old_epoch.strong_count(), 0);
    }

    #[test]
    fn pending_publication_failure_keeps_capacity_charged() {
        let (reader, mut writer) = SharedHnsw::new_with_pending_capacity(
            IndexParams::default_v1(),
            PendingCapacity::new(1).unwrap(),
        )
        .unwrap();
        let vector = unit_at_angle(0.0);
        writer.insert(mid(1), &vector).unwrap();
        let before = reader.epoch();

        let publication = reader.try_begin_publication().unwrap();
        assert!(reader.try_begin_publication().is_none());
        drop(publication);

        assert_eq!(reader.epoch(), before);
        assert!(reader.contains(mid(1)));
        assert!(matches!(
            writer.try_reserve(1),
            Err(PendingAdmissionError::Full { available: 0, .. })
        ));
        assert!(reader.try_begin_publication().is_some());
    }

    #[test]
    fn pending_publication_stale_returns_prepared_epoch() {
        let (reader, mut writer) = build_shared();
        let publication = reader.try_begin_publication().unwrap();
        reader.swap(HnswIndex::new(reader.params()).unwrap());
        let epoch = reader.epoch();
        writer.insert(mid(1), &unit_at_angle(0.0)).unwrap();

        let stale = HnswIndex::new(reader.params()).unwrap();
        let prepared = publication.prepare(stale);
        let epoch_ptr = Arc::as_ptr(&prepared.epoch);
        let returned = prepared.publish().err().unwrap();
        assert_eq!(Arc::as_ptr(&returned.epoch), epoch_ptr);
        std::thread::spawn(move || drop(returned)).join().unwrap();
        assert_eq!(reader.epoch(), epoch);
        assert_eq!(reader.pending_len(), 1);
        assert!(reader.try_begin_publication().is_some());
    }

    #[test]
    fn pending_erasure_at_capacity_invalidates_stale_publication() {
        let published = mid(1);
        let pending = mid(2);
        let missing = mid(3);
        let vector = unit_at_angle(0.0);
        let mut index = HnswIndex::new(IndexParams::default_v1()).unwrap();
        index.insert(published, &vector).unwrap();
        let (reader, mut writer) =
            SharedHnsw::from_index_with_capacity(index, PendingCapacity::new(1).unwrap());
        writer.insert(pending, &vector).unwrap();
        assert!(writer.try_reserve(1).is_err());

        let publication = reader.try_begin_publication().unwrap();
        let mut vectors = vec![(published, vector)];
        publication.fold_pending_into(&mut vectors);
        let (stale, _) = crate::rebuild::rebuild_impl(reader.params(), vectors).unwrap();
        assert!(stale.contains(published) && stale.contains(pending));

        assert!(writer.erase(published));
        assert!(writer.try_reserve(1).is_err());
        assert!(writer.erase(pending));
        assert!(writer.try_reserve(1).is_ok());
        assert!(publication.prepare(stale).publish().is_err());
        assert_eq!(reader.epoch(), 0);
        assert_eq!(reader.pending_len(), 0);
        assert_eq!(reader.tombstone_count(), 1);
        assert!(reader.is_tombstoned(published));
        assert!(!reader.contains(published));
        assert!(!reader.contains(pending));
        assert!(reader.search_active(&vector, 2, None).is_empty());
        assert!(reader.search_scoped(&vector, 2, None, |_| true).is_empty());

        let dir = tempfile::tempdir().unwrap();
        reader
            .save_snapshot(dir.path(), "erasure", 1, [0; 16])
            .unwrap();
        let (restored, _) = SharedHnsw::load_snapshot(dir.path(), "erasure", [0; 16]).unwrap();
        assert!(restored.is_tombstoned(published));

        let publication = reader.try_begin_publication().unwrap();
        let mut vectors = vec![(published, vector), (missing, vector)];
        publication.fold_pending_into(&mut vectors);
        assert_eq!(vectors, vec![(missing, vector)]);
        let (stale, _) = crate::rebuild::rebuild_impl(reader.params(), vectors).unwrap();
        assert!(!writer.erase(missing));
        assert!(publication.prepare(stale).publish().is_err());
        assert!(!reader.is_tombstoned(missing));
        assert_eq!(reader.pending_len(), 0);
    }

    #[test]
    fn erase_batch_hides_both_tiers_and_fences_captured_publication() {
        let (published, pending, both, absent) = (mid(1), mid(2), mid(3), mid(4));
        let vector = unit_at_angle(0.0);
        let mut index = HnswIndex::new(IndexParams::default_v1()).unwrap();
        index.insert(published, &vector).unwrap();
        index.insert(both, &vector).unwrap();
        let (reader, mut writer) = SharedHnsw::from_index(index);
        writer.insert(pending, &vector).unwrap();
        writer.insert(both, &vector).unwrap();
        let hidden = [published, pending, both];
        assert!(hidden.iter().all(|&id| reader.contains(id)));
        assert_eq!(
            reader.search_active(&vector, hidden.len(), None).len(),
            hidden.len()
        );

        let publication = reader.try_begin_publication().unwrap();
        let generation = publication.erasure_generation;
        let mut vectors = vec![(published, vector), (both, vector)];
        publication.fold_pending_into(&mut vectors);
        let (stale, _) = crate::rebuild::rebuild_impl(reader.params(), vectors).unwrap();

        let report = writer.erase_batch(&[published, pending, both, absent]);
        assert_eq!(report.in_pending(), 2);
        assert_eq!(report.in_published(), 2);
        assert_eq!(report.absent(), 1);
        assert_eq!(report.hidden(), 3);
        assert!(hidden.iter().all(|&id| !reader.contains(id)));
        assert!(reader.search_active(&vector, hidden.len(), None).is_empty());
        assert_eq!(
            reader.state.mutations.lock().erasure_generation,
            generation + 1
        );
        assert!(publication.prepare(stale).publish().is_err());

        let before = reader.state.view.load_full();
        let repeated = writer.erase_batch(&[published, both]);
        assert_eq!(repeated.in_pending(), 0);
        assert_eq!(repeated.in_published(), 0);
        assert_eq!(repeated.absent(), 0);
        assert_eq!(repeated.hidden(), 2);
        assert!(Arc::ptr_eq(&before, &reader.state.view.load_full()));
    }

    #[test]
    fn empty_erase_batch_preserves_captured_publication() {
        let (reader, mut writer) = build_shared();
        let id = mid(1);
        let vector = unit_at_angle(0.0);
        writer.insert(id, &vector).unwrap();
        let before = reader.state.view.load_full();
        let publication = reader.try_begin_publication().unwrap();
        let generation = publication.erasure_generation;
        let mut index = HnswIndex::new(reader.params()).unwrap();
        index.insert(id, &vector).unwrap();

        assert_eq!(writer.erase_batch(&[]), EraseReport::default());
        assert_eq!(reader.state.mutations.lock().erasure_generation, generation);
        assert!(Arc::ptr_eq(&before, &reader.state.view.load_full()));
        assert!(publication.prepare(index).publish().is_ok());
        assert!(reader.contains(id));
        assert_eq!(reader.pending_len(), 0);
    }

    #[test]
    fn erase_batch_replaces_full_pending_view() {
        const CAPACITY: usize = 1024;
        let (reader, mut writer) = SharedHnsw::new_with_pending_capacity(
            IndexParams::default_v1(),
            PendingCapacity::new(CAPACITY).unwrap(),
        )
        .unwrap();
        let ids: Vec<_> = (1..=CAPACITY)
            .map(|slot| MemoryId::pack(1, slot as u64, 1))
            .collect();
        let vector = unit_at_angle(0.0);
        let batch: Vec<_> = ids
            .iter()
            .map(|&id| PendingMutation::Upsert(id, &vector))
            .collect();
        writer.try_reserve(CAPACITY).unwrap().commit(&batch);
        let before = reader.state.view.load_full();
        assert_eq!(before.pending.entries.len(), CAPACITY);
        assert!(writer.try_reserve(1).is_err());

        let report = writer.erase_batch(&ids);
        let after = reader.state.view.load_full();
        assert!(!Arc::ptr_eq(&before, &after));
        assert_eq!(before.pending.entries.len(), CAPACITY);
        assert!(after.pending.entries.is_empty());
        assert_eq!(report.in_pending(), CAPACITY);
        assert_eq!(report.hidden(), CAPACITY);
        assert!(writer.try_reserve(CAPACITY).is_ok());
        assert!(ids.iter().all(|&id| !reader.contains(id)));
        assert!(reader.search_active(&vector, 1, None).is_empty());
    }

    #[test]
    fn pending_publication_drains_tombstone_only_entries() {
        let (reader, mut writer) = SharedHnsw::new_with_pending_capacity(
            IndexParams::default_v1(),
            PendingCapacity::new(1).unwrap(),
        )
        .unwrap();
        let vector = unit_at_angle(0.0);
        let mut index = HnswIndex::new(reader.params()).unwrap();
        index.insert(mid(1), &vector).unwrap();
        reader.swap(index);
        writer.mark_tombstoned(mid(1)).unwrap();
        assert_eq!(reader.pending_len(), 0);
        assert!(reader.is_tombstoned(mid(1)));
        assert!(matches!(
            writer.try_reserve(1),
            Err(PendingAdmissionError::Full { available: 0, .. })
        ));

        let publication = reader.try_begin_publication().unwrap();
        let mut vectors = vec![(mid(1), vector)];
        publication.fold_pending_into(&mut vectors);
        assert!(vectors.is_empty());
        let (index, _) = crate::rebuild::rebuild_impl(reader.params(), vectors).unwrap();

        let report = publication.prepare(index).publish().ok().unwrap();
        assert_eq!(report.entries_flushed, 1);
        assert_eq!(report.main_len_after, 0);
        assert!(!reader.contains(mid(1)));
        assert!(!reader.is_tombstoned(mid(1)));
        assert!(writer.try_reserve(1).is_ok());
    }

    #[test]
    fn merge_dedupe_prefers_pending_on_collision() {
        let main = vec![(mid(1), 0.5), (mid(2), 0.7)];
        let pending = vec![(mid(1), 0.95), (mid(3), 0.6)];
        let merged = merge_dedupe_descending(main, pending, 5);

        // mid(1) appears once with pending's 0.95, not main's 0.5.
        let m1 = merged.iter().find(|(id, _)| *id == mid(1)).unwrap();
        assert!((m1.1 - 0.95).abs() < 1e-6);
        // Sorted descending.
        for w in merged.windows(2) {
            assert!(w[0].1 >= w[1].1);
        }
    }

    /// Equal scores must not leave the kept set or its order up to
    /// `HashMap` iteration order. The dedupe round-trips through a
    /// `HashMap`, so without an id tie-break the relative order of a
    /// tie group is whatever `into_iter` yields, and `truncate(k)`
    /// keeps an arbitrary subset of a tie group that straddles `k`.
    /// Rust reseeds each `HashMap`'s hasher, so repeating the call in
    /// one process is enough to expose it.
    #[test]
    fn merge_dedupe_ties_break_on_id_not_hash_order() {
        // One tie group of six, all at the same score, cut at k = 3.
        let main: Vec<(MemoryId, f32)> = (1..=3).map(|i| (mid(i), 0.75)).collect();
        let pending: Vec<(MemoryId, f32)> = (4..=6).map(|i| (mid(i), 0.75)).collect();
        let expected = merge_dedupe_descending(main.clone(), pending.clone(), 3);

        // The total order is score descending, then id ascending.
        assert_eq!(
            expected.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![mid(1), mid(2), mid(3)]
        );

        for i in 0..1000 {
            let got = merge_dedupe_descending(main.clone(), pending.clone(), 3);
            assert_eq!(got, expected, "merge order diverged on iteration {i}");
        }
    }

    /// The same guarantee as seen by a caller: identical reads over an
    /// unchanged index return the identical list, ties included. Covers
    /// the whole `search` path (main HNSW + pending brute force + merge),
    /// not just the merge helper.
    #[test]
    fn repeated_search_over_fixed_index_is_byte_identical() {
        // Six memories on one vector, so every hit scores cosine 1.0 and
        // the entire result is one tie group. Three live in main, three in
        // pending, so the tie group straddles the merge as well as `k`.
        let v = unit_at_angle(0.0);
        let mut idx = HnswIndex::new(IndexParams::default_v1()).unwrap();
        for i in 1..=3 {
            idx.insert(mid(i), &v).unwrap();
        }
        let (reader, mut writer) = SharedHnsw::from_index(idx);
        for i in 4..=6 {
            writer.insert(mid(i), &v).unwrap();
        }

        let expected = reader.search_active(&v, 3, None);
        assert_eq!(
            expected.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            vec![mid(1), mid(2), mid(3)],
            "a tie must resolve to the lowest ids, ascending"
        );

        for i in 0..1000 {
            let got = reader.search_active(&v, 3, None);
            assert_eq!(got, expected, "search diverged on iteration {i}");
        }
    }

    // ----- Snapshot persistence ------------------------------------------

    fn unit_vec(seed: u64) -> [f32; crate::params::VECTOR_DIM] {
        // Build a deterministic non-zero vector so the HNSW has actual
        // structure to dump. L2-normalise so cosine distances behave.
        use crate::params::VECTOR_DIM;
        let mut v = [0.0_f32; VECTOR_DIM];
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let mut norm_sq = 0.0_f32;
        for slot in &mut v {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let f = (((x >> 33) as u32) as f32 / u32::MAX as f32) - 0.5;
            *slot = f;
            norm_sq += f * f;
        }
        let inv = 1.0 / norm_sq.sqrt();
        for slot in &mut v {
            *slot *= inv;
        }
        v
    }

    #[test]
    fn recall_at_10_survives_count_publication() {
        const CAPACITY: usize = 96;
        const QUERY_COUNT: usize = 100;
        const K: usize = 10;
        const SEARCH_WIDTH: usize = 64;
        const RECALL_FLOOR: f64 = 0.95;
        const MAX_RECALL_DROP: f64 = 0.05;

        let (reader, mut writer) = with_test_capacity(CAPACITY);
        let count_demand = reader.pending_count_receiver();
        assert_eq!(count_demand.try_recv(), Err(flume::TryRecvError::Empty));
        let epoch_before = reader.epoch();

        let corpus: Vec<_> = (1..=CAPACITY + 1)
            .map(|seed| (mid(seed as u8), unit_vec(seed as u64)))
            .collect();
        for (position, (_, vector)) in corpus.iter().enumerate() {
            assert!(
                corpus[..position].iter().all(|(_, other)| vector != other),
                "duplicate corpus vector at position {position}"
            );
        }
        let (overflow, published_corpus) = corpus.split_last().unwrap();
        for (id, vector) in published_corpus {
            writer.insert(*id, vector).unwrap();
        }
        assert_eq!(reader.pending_len(), CAPACITY);
        assert_eq!(reader.epoch(), epoch_before);

        let queries: Vec<_> = (10_000..10_000 + QUERY_COUNT as u64)
            .map(unit_vec)
            .collect();
        let cosine = |a: &[f32; VECTOR_DIM], b: &[f32; VECTOR_DIM]| {
            let (mut dot_product, mut norm_a, mut norm_b) = (0.0, 0.0, 0.0);
            for (&a, &b) in a.iter().zip(b) {
                let (a, b) = (f64::from(a), f64::from(b));
                dot_product += a * b;
                norm_a += a * a;
                norm_b += b * b;
            }
            dot_product / (norm_a * norm_b).sqrt()
        };
        let exact_top_k: Vec<Vec<MemoryId>> = queries
            .iter()
            .map(|query| {
                let mut ranked: Vec<_> = published_corpus
                    .iter()
                    .map(|(id, vector)| (*id, cosine(query, vector)))
                    .collect();
                ranked.sort_unstable_by(|(id_a, score_a), (id_b, score_b)| {
                    score_b
                        .total_cmp(score_a)
                        .then_with(|| id_a.raw().cmp(&id_b.raw()))
                });
                ranked.into_iter().take(K).map(|(id, _)| id).collect()
            })
            .collect();

        let recall = || {
            let matches: usize = queries
                .iter()
                .zip(&exact_top_k)
                .map(|(query, exact_ids)| {
                    let hits = reader.search_active(query, K, Some(SEARCH_WIDTH));
                    exact_ids
                        .iter()
                        .filter(|expected| hits.iter().any(|(id, _)| id == *expected))
                        .count()
                })
                .sum();
            matches as f64 / (QUERY_COUNT * K) as f64
        };
        let before = recall();

        count_demand
            .try_recv()
            .expect("committed inserts must signal count publication");
        let publication = reader
            .try_begin_count_publication()
            .expect("count publication lease must be available")
            .expect("committed entries must warrant count publication");
        let mut vectors = Vec::new();
        publication.fold_pending_into(&mut vectors);
        vectors.sort_unstable_by_key(|(id, _)| id.raw());
        let (index, _) = crate::rebuild::rebuild_impl(reader.params(), vectors).unwrap();
        let report = publication
            .prepare(index)
            .publish()
            .ok()
            .expect("count publication must install the replacement graph");
        assert_eq!(report.entries_flushed, CAPACITY);
        assert_eq!(report.main_len_after, CAPACITY);
        assert_eq!(report.new_epoch, epoch_before + 1);
        assert_eq!(reader.epoch(), report.new_epoch);
        assert_eq!(reader.pending_len(), 0);

        let after = recall();
        println!(
            "recall@{K} over {QUERY_COUNT} queries: before={before:.3}, after={after:.3}, \
             floor={RECALL_FLOOR:.2}, max_drop={MAX_RECALL_DROP:.2}"
        );
        writer.insert(overflow.0, &overflow.1).unwrap();
        assert_eq!(reader.pending_len(), 1);
        assert!(reader.contains(overflow.0));

        assert_eq!(before, 1.0, "pending recall@{K}: before={before:.3}");
        assert!(
            after >= RECALL_FLOOR && after + MAX_RECALL_DROP >= before,
            "recall@{K}: before={before:.3}, after={after:.3}, \
             floor={RECALL_FLOOR:.2}, max_drop={MAX_RECALL_DROP:.2}"
        );
    }

    fn fixture_with_writes(n: usize) -> (SharedHnsw, Writer, Vec<MemoryId>) {
        let (shared, mut writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let mut ids = Vec::with_capacity(n);
        for i in 0..n {
            let id = MemoryId::pack(0, (i + 1) as u64, 1);
            writer.insert(id, &unit_vec(i as u64 + 1)).unwrap();
            ids.push(id);
        }
        let publication = shared.try_begin_publication().unwrap();
        let mut vectors = Vec::new();
        publication.fold_pending_into(&mut vectors);
        let (index, _) = crate::rebuild::rebuild_impl(shared.params(), vectors).unwrap();
        publication.prepare(index).publish().ok().unwrap();
        (shared, writer, ids)
    }

    #[test]
    fn save_snapshot_requires_a_published_graph() {
        let dir = tempfile::tempdir().unwrap();
        let (shared, mut writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let id = MemoryId::pack(0, 1, 1);
        let vector = unit_vec(1);
        writer.insert(id, &vector).unwrap();
        assert_eq!(shared.pending_len(), 1);
        assert!(!shared
            .save_snapshot(dir.path(), "hnsw", 0, [0; 16])
            .unwrap());
        assert!(dir.path().read_dir().unwrap().next().is_none());

        let (published, _, _) = fixture_with_writes(1);
        assert!(published
            .save_snapshot(dir.path(), "hnsw", 0, [0; 16])
            .unwrap());
        assert!(dir.path().join("hnsw.brain").is_file());
    }

    #[test]
    fn save_load_round_trips_epoch_and_lsn() {
        let dir = tempfile::tempdir().unwrap();
        let basename = "hnsw";
        let shard_uuid: [u8; 16] = [0xAA; 16];
        let taken_at_lsn = 12345_u64;

        let (shared, _writer, ids) = fixture_with_writes(5);
        let len_before = shared.len();

        // Pre-snapshot search baseline. Query against one of the inserted
        // vectors so the expected top-1 is deterministic: the inserted
        // memory itself. We compare against this baseline post-load to
        // prove the graph round-tripped semantically, not just that
        // node_count matches.
        let query = unit_vec(1);
        let pre_results = shared.search_active(&query, 5, None);
        let pre_top1 = *pre_results
            .first()
            .expect("pre-snapshot search returned no results");

        shared
            .save_snapshot(dir.path(), basename, taken_at_lsn, shard_uuid)
            .expect("save_snapshot");

        let (loaded_idx, lsn) =
            SharedHnsw::load_snapshot(dir.path(), basename, shard_uuid).expect("load_snapshot");
        assert_eq!(lsn, taken_at_lsn);
        assert_eq!(loaded_idx.len(), len_before);
        // Every inserted id is in the rehydrated index.
        for id in &ids {
            assert!(
                loaded_idx.contains(*id),
                "memory {:?} missing after reload",
                id
            );
        }

        let (loaded_shared, _loaded_writer) = SharedHnsw::from_index(loaded_idx);
        let post_results = loaded_shared.search_active(&query, 5, None);
        let post_top1 = *post_results
            .first()
            .expect("post-load search returned no results");

        // The top-1 memory id and its exact-cosine score must match
        // across the round-trip: full-precision vectors round-trip
        // losslessly through the graph dump.
        assert_eq!(
            pre_top1.0, post_top1.0,
            "top-1 id changed across snapshot round-trip: pre={:?} post={:?}",
            pre_top1.0, post_top1.0
        );
        assert!(
            (pre_top1.1 - post_top1.1).abs() < 1e-4,
            "top-1 score drifted: pre={} post={}",
            pre_top1.1,
            post_top1.1
        );
    }

    #[test]
    fn load_rejects_shard_uuid_mismatch() {
        let dir = tempfile::tempdir().unwrap();
        let (shared, _w, _) = fixture_with_writes(2);
        shared
            .save_snapshot(dir.path(), "hnsw", 1, [0xAA; 16])
            .unwrap();
        match SharedHnsw::load_snapshot(dir.path(), "hnsw", [0xBB; 16]) {
            Err(HnswError::SnapshotCorrupt(msg)) => assert!(msg.contains("shard_uuid")),
            Err(other) => panic!("expected SnapshotCorrupt(shard_uuid), got {other:?}"),
            Ok(_) => panic!("expected error on uuid mismatch"),
        }
    }

    #[test]
    fn load_rejects_corrupted_graph_file() {
        let dir = tempfile::tempdir().unwrap();
        let (shared, _w, _) = fixture_with_writes(2);
        shared
            .save_snapshot(dir.path(), "hnsw", 1, [0xAA; 16])
            .unwrap();

        // Flip a byte in the graph file. The wrapper's BLAKE3 over the
        // graph won't match → SnapshotCorrupt.
        let graph_path = dir.path().join("hnsw.hnsw.graph");
        let mut bytes = std::fs::read(&graph_path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&graph_path, bytes).unwrap();

        match SharedHnsw::load_snapshot(dir.path(), "hnsw", [0xAA; 16]) {
            Err(HnswError::SnapshotCorrupt(msg)) => {
                assert!(
                    msg.contains("graph") || msg.contains("BLAKE3"),
                    "msg: {msg}"
                );
            }
            Err(other) => panic!("expected SnapshotCorrupt(graph), got {other:?}"),
            Ok(_) => panic!("expected error on graph corruption"),
        }
    }

    #[test]
    fn load_rejects_missing_wrapper() {
        let dir = tempfile::tempdir().unwrap();
        match SharedHnsw::load_snapshot(dir.path(), "hnsw", [0xAA; 16]) {
            Err(HnswError::SnapshotIo(_)) => {}
            Err(other) => panic!("expected SnapshotIo(missing), got {other:?}"),
            Ok(_) => panic!("expected error on missing wrapper"),
        }
    }

    // ----- Chaos: partial-write / corruption scenarios -------------------
    //
    // Simulates each plausible kill-during-snapshot state by manually
    // mutating the on-disk snapshot. The invariant we're protecting
    // ("no silent corruption") is: any load failure
    // surfaces as `Err(_)` — never a panic, never a silently-wrong load.
    // Recovery's contract is that a bad snapshot triggers the arena-
    // rebuild fallback; these tests check the "bad snapshot" detection
    // side of that contract.

    #[test]
    fn load_rejects_truncated_brain_wrapper() {
        // Crash mid-write of the .brain wrapper: bytes are present but
        // the footer or trailing body fields are missing.
        let dir = tempfile::tempdir().unwrap();
        let (shared, _w, _) = fixture_with_writes(2);
        shared
            .save_snapshot(dir.path(), "hnsw", 1, [0xAA; 16])
            .unwrap();
        let wrapper_path = dir.path().join("hnsw.brain");
        let mut bytes = std::fs::read(&wrapper_path).unwrap();
        // Chop the last 16 bytes — strips the footer and bites into the
        // trailing data_hash field.
        bytes.truncate(bytes.len() - 16);
        std::fs::write(&wrapper_path, bytes).unwrap();
        match SharedHnsw::load_snapshot(dir.path(), "hnsw", [0xAA; 16]) {
            Err(HnswError::SnapshotCorrupt(_)) => {}
            Err(other) => panic!("expected SnapshotCorrupt(truncated), got {other:?}"),
            Ok(_) => panic!("truncated wrapper must not load"),
        }
    }

    #[test]
    fn load_rejects_missing_data_file() {
        // Crash between graph-dump and wrapper write leaves a sibling
        // file missing; .brain present (we simulate by writing then
        // removing the data file). The I/O error fires when the missing
        // sibling is hashed.
        let dir = tempfile::tempdir().unwrap();
        let (shared, _w, _) = fixture_with_writes(2);
        shared
            .save_snapshot(dir.path(), "hnsw", 1, [0xAA; 16])
            .unwrap();
        std::fs::remove_file(dir.path().join("hnsw.hnsw.data")).unwrap();
        match SharedHnsw::load_snapshot(dir.path(), "hnsw", [0xAA; 16]) {
            Err(HnswError::SnapshotIo(_)) => {}
            Err(HnswError::SnapshotCorrupt(_)) => {} // also acceptable
            Err(other) => panic!("expected SnapshotIo|SnapshotCorrupt, got {other:?}"),
            Ok(_) => panic!("missing data file must not load"),
        }
    }

    #[test]
    fn load_rejects_corrupted_data_file() {
        // The .hnsw.data file's BLAKE3 must match the wrapper body. Flip
        // a byte well past hnsw_rs's own magic prefix.
        let dir = tempfile::tempdir().unwrap();
        let (shared, _w, _) = fixture_with_writes(2);
        shared
            .save_snapshot(dir.path(), "hnsw", 1, [0xAA; 16])
            .unwrap();
        let data_path = dir.path().join("hnsw.hnsw.data");
        let mut bytes = std::fs::read(&data_path).unwrap();
        let mid = bytes.len() / 2;
        bytes[mid] ^= 0xFF;
        std::fs::write(&data_path, bytes).unwrap();
        match SharedHnsw::load_snapshot(dir.path(), "hnsw", [0xAA; 16]) {
            Err(HnswError::SnapshotCorrupt(msg)) => {
                assert!(msg.contains("data") || msg.contains("BLAKE3"), "msg: {msg}");
            }
            Err(other) => panic!("expected SnapshotCorrupt(data), got {other:?}"),
            Ok(_) => panic!("corrupted data file must not load"),
        }
    }
}
