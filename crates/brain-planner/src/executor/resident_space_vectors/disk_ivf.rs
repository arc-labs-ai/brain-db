//! Resident directory and publication state of one generation's disk IVF index.

use std::collections::HashMap;
use std::mem::{size_of, size_of_val};
use std::num::NonZeroU64;
use std::sync::{Arc, Weak};

use brain_core::VECTOR_DIM;
use brain_storage::vector_index::{
    ChunkPointer, IndexBinding, Manifest, ManifestChain, ManifestError,
};
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;

use brain_index::rabitq::CodeBits;
use brain_metadata::tables::memory_ivf_pending::{
    PendingIndexError, PendingPosition, PendingReader,
};
use brain_metadata::SubjectDataKeys;

use super::disk_ivf_build::DISK_IVF_CODE_BITS;
use super::disk_ivf_tail::{BacklogBound, DiskIvfTails, TailError};
use super::{with_vector_snapshot_on, SnapshotPendingError, SpaceVectorsError};
use crate::executor::{RecordsPhaseSnapshot, ResidentSpaceRead, VectorBudget};
use crate::query::{lists_for_target, IvfAccess, IvfReady, RecallTarget};

/// The code width the base build encodes, which tails share with their view.
fn view_code_bits() -> CodeBits {
    CodeBits::new(DISK_IVF_CODE_BITS).expect("the build's code width is a valid RaBitQ width")
}

mod payload;

use payload::{base_chunks_at, DELTA_UPDATES_AT};
pub use payload::{
    Calibration, ChunkEntry, ChunkLevel, KeyDomain, L0Range, ListRow, ListUpdate, ManifestPayload,
    PayloadError, PayloadRefusal,
};

/// Opens the payload under the space payload key, authenticating the manifest's associated bytes.
pub trait ManifestOpener {
    fn open(&self, manifest: &Manifest) -> Result<Vec<u8>, ManifestOpenRefused>;
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ManifestOpenRefused {
    #[error("space payload key unavailable")]
    NoKey,
    #[error("manifest payload seal unreadable")]
    Unreadable,
}

#[derive(Debug, thiserror::Error)]
pub enum ViewLoadError {
    #[error(transparent)]
    Manifest(#[from] ManifestError),
    #[error("cannot open manifest {sequence}: {refused}")]
    Open {
        sequence: u64,
        #[source]
        refused: ManifestOpenRefused,
    },
    #[error("cannot apply manifest {sequence}: {source}")]
    Payload {
        sequence: u64,
        #[source]
        source: PayloadError,
    },
    #[error("manifest {sequence} regresses the erasure epoch from {previous} to {found}")]
    EpochRegressed {
        sequence: u64,
        previous: u64,
        found: u64,
    },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DiskIvfList {
    radius: f32,
    codes: u64,
    dead: u64,
    removed: bool,
}

impl DiskIvfList {
    pub fn radius(&self) -> f32 {
        self.radius
    }

    pub fn codes(&self) -> u64 {
        self.codes
    }

    pub fn dead(&self) -> u64 {
        self.dead
    }

    pub fn removed(&self) -> bool {
        self.removed
    }
}

/// Immutable decoded metadata for the effective manifest chain.
pub struct DiskIvfView {
    binding: IndexBinding,
    seq: u64,
    erasure_epoch: u64,
    rotation_seed: u64,
    centroids: Box<[[f32; VECTOR_DIM]]>,
    lists: Box<[DiskIvfList]>,
    directory: Box<[(ChunkPointer, ChunkEntry)]>,
    l1: Box<[Box<[ChunkPointer]>]>,
    l0: Box<[ChunkPointer]>,
    calibration: Calibration,
    live_lists: u64,
    codes: u64,
    dead: u64,
    l1_cost: ChunkTotals,
    l0_cost: ChunkTotals,
    l0_codes: u64,
    resident_bytes: u64,
    // A retired view keeps its reservation until its last probe releases it.
    reservation: Option<PinnedBytes>,
    retired: (flume::Sender<()>, flume::Receiver<()>),
}

impl DiskIvfView {
    /// Decode the driver's single batch of manifest reads in a blocking step.
    pub fn load(
        reads: Vec<(u64, Vec<u8>)>,
        binding: &IndexBinding,
        opener: &dyn ManifestOpener,
    ) -> Result<Self, ViewLoadError> {
        let chain = ManifestChain::decode(reads, binding)?;
        let mut view = ViewBuilder::default();
        for manifest in chain.manifests() {
            let sequence = manifest.sequence();
            let plaintext = opener
                .open(manifest)
                .map_err(|refused| ViewLoadError::Open { sequence, refused })?;
            let payload =
                ManifestPayload::decode(manifest.kind(), &plaintext, manifest.added().len());
            drop(plaintext);
            let payload = payload.map_err(|source| ViewLoadError::Payload { sequence, source })?;
            view.apply(manifest, payload)?;
        }
        view.finish(&chain, *binding)
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.binding.identity()
    }

    pub fn binding(&self) -> &IndexBinding {
        &self.binding
    }

    /// Disconnects when the final pin to this publication drops.
    pub fn retirement(&self) -> flume::Receiver<()> {
        self.retired.1.clone()
    }

    pub fn sequence(&self) -> u64 {
        self.seq
    }

    pub fn erasure_epoch(&self) -> u64 {
        self.erasure_epoch
    }

    pub fn rotation_seed(&self) -> u64 {
        self.rotation_seed
    }

    /// Rows are indexed by stable list id. Consult the list metadata before probing a row.
    pub fn centroids(&self) -> &[[f32; VECTOR_DIM]] {
        &self.centroids
    }

    pub fn list_metadata(&self) -> &[DiskIvfList] {
        &self.lists
    }

    /// Effective directory in pointer order.
    pub fn directory(&self) -> &[(ChunkPointer, ChunkEntry)] {
        &self.directory
    }

    pub fn chunk(&self, pointer: ChunkPointer) -> Option<&ChunkEntry> {
        let index = self
            .directory
            .binary_search_by_key(&pointer, |(key, _)| *key)
            .ok()?;
        Some(&self.directory[index].1)
    }

    pub fn l0_chunks(&self) -> &[ChunkPointer] {
        &self.l0
    }

    pub fn l1_chunks(&self, list: u32) -> &[ChunkPointer] {
        self.l1.get(list as usize).map_or(&[], AsRef::as_ref)
    }

    pub fn calibration(&self) -> &Calibration {
        &self.calibration
    }

    pub fn lists(&self) -> u64 {
        self.live_lists
    }

    pub fn codes(&self) -> u64 {
        self.codes
    }

    pub fn dead(&self) -> u64 {
        self.dead
    }

    pub fn resident_bytes(&self) -> u64 {
        self.resident_bytes
    }

    /// The planner's offer from this view: its calibrated depth for `target`
    /// and its chunk totals, with `backlog_rows` pending rows past its tails.
    pub fn plan_access(&self, target: RecallTarget, backlog_rows: u64) -> IvfAccess {
        let Some(lists) = NonZeroU64::new(self.lists()) else {
            return IvfAccess::Unavailable;
        };
        let Some(depth) = lists_for_target(self.calibration().points(), target, lists) else {
            return IvfAccess::Unavailable;
        };
        IvfReady::new(
            lists,
            self.codes(),
            self.l1_cost.bytes,
            self.l1_cost.seals,
            self.l0_cost.bytes,
            self.l0_cost.seals,
            self.l0_codes,
            depth,
            backlog_rows,
            None,
            None,
        )
        .map_or(IvfAccess::Unavailable, |ready| {
            IvfAccess::Ready(ready.with_target(target))
        })
    }
}

#[derive(Default)]
struct ChunkTotals {
    bytes: u64,
    seals: u64,
}

impl ChunkTotals {
    fn add(&mut self, pointer: ChunkPointer) {
        self.bytes = self.bytes.saturating_add(u64::from(pointer.sealed_len()));
        // Each directory pointer names one seal.
        self.seals = self.seals.saturating_add(1);
    }
}

#[derive(Default)]
struct ViewBuilder {
    erasure_epoch: u64,
    rotation_seed: u64,
    centroids: Vec<[f32; VECTOR_DIM]>,
    lists: Vec<DiskIvfList>,
    directory: HashMap<ChunkPointer, ChunkEntry>,
    calibration: Calibration,
}

impl ViewBuilder {
    fn apply(
        &mut self,
        manifest: &Manifest,
        payload: ManifestPayload,
    ) -> Result<(), ViewLoadError> {
        let sequence = manifest.sequence();
        let (chunks, mut offset) = match payload {
            ManifestPayload::Base {
                erasure_epoch,
                rotation_seed,
                lists,
                calibration,
                chunks,
            } => {
                let offset = base_chunks_at(lists.len(), &calibration);
                self.erasure_epoch = erasure_epoch;
                self.rotation_seed = rotation_seed;
                self.calibration = calibration;
                self.centroids.reserve_exact(lists.len());
                self.lists.reserve_exact(lists.len());
                for row in lists {
                    self.set_list(self.lists.len(), row);
                }
                (chunks, offset)
            }
            ManifestPayload::Delta {
                erasure_epoch,
                updates,
                chunks,
                calibration,
            } => {
                if erasure_epoch < self.erasure_epoch {
                    return Err(ViewLoadError::EpochRegressed {
                        sequence,
                        previous: self.erasure_epoch,
                        found: erasure_epoch,
                    });
                }
                let mut offset = DELTA_UPDATES_AT;
                for update in updates {
                    let next = offset + update.wire_len();
                    self.apply_update(update, offset)
                        .map_err(|source| ViewLoadError::Payload { sequence, source })?;
                    offset = next;
                }
                for pointer in manifest.retired() {
                    self.directory.remove(pointer);
                }
                if let Some(curve) = calibration {
                    self.calibration = curve;
                }
                self.erasure_epoch = erasure_epoch;
                (chunks, offset)
            }
        };
        for (&pointer, entry) in manifest.added().iter().zip(chunks) {
            if let ChunkLevel::L1 { list } = *entry.level() {
                if !self.is_live(list) {
                    let source = PayloadError::new(
                        offset + entry.wire_len() - 2 * size_of::<u32>(),
                        PayloadRefusal::List { list },
                    );
                    return Err(ViewLoadError::Payload { sequence, source });
                }
            }
            offset += entry.wire_len();
            self.directory.insert(pointer, entry);
        }
        Ok(())
    }

    fn apply_update(&mut self, update: ListUpdate, offset: usize) -> Result<(), PayloadError> {
        match update {
            ListUpdate::Set { list, row }
                if list as usize == self.lists.len() || self.is_live(list) =>
            {
                self.set_list(list as usize, *row);
            }
            ListUpdate::Removed { list } if self.is_live(list) => {
                let list = list as usize;
                self.centroids[list].fill(0.0);
                self.lists[list] = DiskIvfList {
                    radius: 0.0,
                    codes: 0,
                    dead: 0,
                    removed: true,
                };
            }
            ListUpdate::Set { list, .. } | ListUpdate::Removed { list } => {
                return Err(PayloadError::new(
                    offset + size_of::<u8>(),
                    PayloadRefusal::List { list },
                ));
            }
        }
        Ok(())
    }

    fn is_live(&self, list: u32) -> bool {
        self.lists
            .get(list as usize)
            .is_some_and(|stats| !stats.removed())
    }

    fn set_list(&mut self, list: usize, row: ListRow) {
        let (centroid, radius, codes, dead) = row.into_parts();
        let stats = DiskIvfList {
            radius,
            codes,
            dead,
            removed: false,
        };
        if list == self.lists.len() {
            self.centroids.push(centroid);
            self.lists.push(stats);
        } else {
            self.centroids[list] = centroid;
            self.lists[list] = stats;
        }
    }

    fn finish(
        mut self,
        chain: &ManifestChain,
        binding: IndexBinding,
    ) -> Result<DiskIvfView, ViewLoadError> {
        let seq = chain.sequence();
        let (mut live_lists, mut codes, mut dead) = (0, 0_u64, 0);
        for list in self.lists.iter().filter(|list| !list.removed()) {
            live_lists += 1;
            codes = codes
                .checked_add(list.codes())
                .ok_or_else(|| ViewLoadError::Payload {
                    sequence: seq,
                    source: PayloadError::new(0, PayloadRefusal::CounterOverflow),
                })?;
            // Per-list dead counts are bounded by code counts.
            dead += list.dead();
        }

        let mut l1 = vec![Vec::new(); self.lists.len()];
        let mut l0 = Vec::new();
        let mut directory = Vec::with_capacity(chain.chunks().len());
        let mut range_bytes = 0;
        let mut l1_cost = ChunkTotals::default();
        let mut l0_cost = ChunkTotals::default();
        // An empty L0 directory has no codes to score.
        let mut l0_codes = 0_u64;
        for &pointer in chain.chunks() {
            let entry = self
                .directory
                .remove(&pointer)
                .expect("every added pointer has an entry");
            match entry.level() {
                ChunkLevel::L0(ranges) => {
                    range_bytes += size_of_val(ranges.as_ref());
                    l0.push(pointer);
                    l0_cost.add(pointer);
                    l0_codes = l0_codes.saturating_add(u64::from(entry.codes()));
                }
                ChunkLevel::L1 { list } if self.is_live(*list) => {
                    l1[*list as usize].push(pointer);
                    l1_cost.add(pointer);
                }
                ChunkLevel::L1 { .. } => {}
            }
            directory.push((pointer, entry));
        }
        let l1: Box<[Box<[ChunkPointer]>]> = l1.into_iter().map(Vec::into_boxed_slice).collect();
        let centroids = self.centroids.into_boxed_slice();
        let lists = self.lists.into_boxed_slice();
        let directory = directory.into_boxed_slice();
        let l0 = l0.into_boxed_slice();
        // Charge flat f32 rows (rows × VECTOR_DIM × sizeof(f32)), list fields,
        // exact-size directory entries and ranges, probe pointers, calibration points, and
        // the per-view chunk totals used for planning.
        let resident_bytes = size_of_val(centroids.as_ref())
            + size_of_val(lists.as_ref())
            + size_of_val(directory.as_ref())
            + range_bytes
            + size_of_val(l0.as_ref())
            + size_of_val(l1.as_ref())
            + l1.iter()
                .map(|pointers| size_of_val(pointers.as_ref()))
                .sum::<usize>()
            + size_of_val(self.calibration.points())
            + size_of_val(&l1_cost)
            + size_of_val(&l0_cost)
            + size_of_val(&l0_codes)
            + size_of_val(&binding);
        Ok(DiskIvfView {
            binding,
            seq,
            erasure_epoch: self.erasure_epoch,
            rotation_seed: self.rotation_seed,
            centroids,
            lists,
            directory,
            l1,
            l0,
            calibration: self.calibration,
            live_lists,
            codes,
            dead,
            l1_cost,
            l0_cost,
            l0_codes,
            resident_bytes: resident_bytes as u64,
            reservation: None,
            retired: flume::bounded(0),
        })
    }
}

/// The shard budget that accounts for the view's lifetime.
pub trait ViewBudget: Send + Sync {
    /// Reserve bytes as pinned. A refusal reserves nothing.
    fn pin(&self, bytes: u64) -> Option<PinnedBytes>;
}

/// Pinned bytes of a budget. Dropping the guard releases them.
pub struct PinnedBytes {
    bytes: u64,
    _guard: Box<dyn Send + Sync>,
}

impl PinnedBytes {
    pub fn new(bytes: u64, guard: impl Send + Sync + 'static) -> Self {
        Self {
            bytes,
            _guard: Box::new(guard),
        }
    }

    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

/// Executor-side snapshot. The planner reads `applied_seq` from its records snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DiskIvfState {
    Absent,
    Building,
    Loading,
    Ready {
        lists: u64,
        codes: u64,
        dead: u64,
        seq: u64,
    },
    OverBudget {
        bytes: u64,
    },
}

enum State {
    Absent,
    Building,
    Loading { seq: u64 },
    Ready(PinnedIvf),
    OverBudget { seq: u64, bytes: u64 },
}

/// One loaded view and the tail codes kept beside it. A probe holds a pin for
/// its whole run, so the view, its tails and their budget reservations stay
/// while it reads.
#[derive(Clone)]
pub struct PinnedIvf {
    view: Arc<DiskIvfView>,
    tails: Arc<DiskIvfTails>,
    tail_erasure: u64,
}

impl PinnedIvf {
    pub fn view(&self) -> &Arc<DiskIvfView> {
        &self.view
    }

    pub fn tails(&self) -> &DiskIvfTails {
        &self.tails
    }

    /// Pending rows of this view's generation past its tails, counted on
    /// `txn` without opening vector frames. Pending rows removed since the
    /// tails were built no longer count toward the prefix.
    ///
    /// # Errors
    /// The pending index cannot be read.
    pub fn backlog_rows(&self, txn: &redb::ReadTransaction) -> Result<u64, PendingIndexError> {
        let after = self
            .tails
            .watermark()
            .position()
            .map(|position| PendingPosition::from(position.components()));
        let pending = PendingReader::open(txn)?;
        match after {
            Some(after) => Ok(pending
                .pending(self.sequence(), Some(after), 0)?
                .rows_left()),
            None => pending.count(self.sequence()),
        }
    }

    pub fn rebuild_tails<E>(
        &self,
        read: &ResidentSpaceRead,
        phase: &RecordsPhaseSnapshot<'_>,
        keys: &dyn SubjectDataKeys,
        budget: &VectorBudget,
        bound: Option<BacklogBound>,
        pending_count: u64,
    ) -> Result<DiskIvfTails, E>
    where
        E: From<SpaceVectorsError> + From<TailError<SnapshotPendingError>>,
    {
        let bits = self.tails.bits();
        let Some((bound, _workspace)) = DiskIvfTails::reserve_rebuild::<SnapshotPendingError>(
            budget,
            bound,
            pending_count,
            bits,
        )?
        else {
            return Ok(DiskIvfTails::empty(&self.view, bits));
        };
        let encoding = with_vector_snapshot_on(read, phase, keys, |rows| {
            DiskIvfTails::read_rebuild(&self.view, &rows.pending_rows(), budget, Some(bound), bits)
                .map_err(E::from)
        })?;
        Ok(encoding.encode::<SnapshotPendingError>()?)
    }

    fn same_pin(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.view, &other.view)
            && Arc::ptr_eq(&self.tails, &other.tails)
            && self.tail_erasure == other.tail_erasure
    }
}

impl std::ops::Deref for PinnedIvf {
    type Target = DiskIvfView;

    fn deref(&self) -> &DiskIvfView {
        &self.view
    }
}

impl State {
    fn snapshot(&self) -> DiskIvfState {
        match self {
            Self::Absent => DiskIvfState::Absent,
            Self::Building => DiskIvfState::Building,
            Self::Loading { .. } => DiskIvfState::Loading,
            Self::Ready(PinnedIvf { view, .. }) => DiskIvfState::Ready {
                lists: view.lists(),
                codes: view.codes(),
                dead: view.dead(),
                seq: view.sequence(),
            },
            Self::OverBudget { bytes, .. } => DiskIvfState::OverBudget { bytes: *bytes },
        }
    }
}

/// Exclusive right to finish one load. Dropping it allows the next caller to retry.
#[must_use]
pub struct LoadTicket {
    seq: u64,
    token: Arc<()>,
}

impl LoadTicket {
    pub fn sequence(&self) -> u64 {
        self.seq
    }
}

struct Attempt {
    target: Option<u64>,
    token: Weak<()>,
}

#[derive(Clone, Copy)]
enum TailRefresh {
    Idle,
    Queued,
    Running,
    Changed,
}

struct TailLagSignal {
    sender: flume::Sender<()>,
    receiver: flume::Receiver<()>,
}

impl TailLagSignal {
    fn new() -> Self {
        let (sender, receiver) = flume::bounded(0);
        Self { sender, receiver }
    }
}

struct Slot {
    state: State,
    attempt: Option<Attempt>,
    refresh: TailRefresh,
    tail_lag: u64,
    lag_drained: Option<TailLagSignal>,
    publications: Vec<(u64, flume::Receiver<()>)>,
}

impl Slot {
    fn record_publication(&mut self, pin: &PinnedIvf) {
        self.publications
            .retain(|(_, watch)| !watch.is_disconnected());
        self.publications.push((pin.sequence(), pin.retirement()));
    }

    fn accepts(&self, ticket: &LoadTicket, loaded_seq: u64) -> bool {
        let Some(attempt) = &self.attempt else {
            return false;
        };
        let seq = match self.state {
            State::Loading { seq } | State::OverBudget { seq, .. } => seq,
            _ => return false,
        };
        attempt.target == Some(ticket.seq)
            && attempt.token.as_ptr() == Arc::as_ptr(&ticket.token)
            && loaded_seq >= seq
    }

    fn reset(&mut self) -> (State, Option<flume::Sender<()>>) {
        if let Some(attempt) = &mut self.attempt {
            attempt.target = None;
        }
        self.withdraw_view(State::Absent)
    }

    fn withdraw_view(&mut self, next: State) -> (State, Option<flume::Sender<()>>) {
        self.tail_lag = 0;
        let drained = self.lag_drained.take().map(|signal| signal.sender);
        (std::mem::replace(&mut self.state, next), drained)
    }
}

/// Load and residency state for one space generation.
pub struct DiskIvf {
    slot: Mutex<Slot>,
}

impl Default for DiskIvf {
    fn default() -> Self {
        Self::new()
    }
}

impl DiskIvf {
    pub fn new() -> Self {
        Self {
            slot: Mutex::new(Slot {
                state: State::Absent,
                attempt: None,
                refresh: TailRefresh::Idle,
                tail_lag: 0,
                lag_drained: None,
                publications: Vec::new(),
            }),
        }
    }

    pub fn begin_build(&self) -> bool {
        let mut slot = self.slot.lock();
        if matches!(slot.state, State::Absent) {
            slot.state = State::Building;
            true
        } else {
            false
        }
    }

    pub fn build_abandoned(&self) {
        let mut slot = self.slot.lock();
        if matches!(slot.state, State::Building) {
            slot.state = State::Absent;
        }
    }

    pub fn published(&self, seq: u64) {
        let previous = {
            let mut slot = self.slot.lock();
            let seq = match &slot.state {
                State::Ready(pin) if pin.view.sequence() >= seq => return,
                State::Loading { seq: published } | State::OverBudget { seq: published, .. } => {
                    seq.max(*published)
                }
                _ => seq,
            };
            slot.withdraw_view(State::Loading { seq })
        };
        drop(previous);
    }

    pub fn begin_load(&self) -> Option<LoadTicket> {
        let mut slot = self.slot.lock();
        let seq = match slot.state {
            State::Loading { seq } | State::OverBudget { seq, .. } => seq,
            _ => return None,
        };
        if slot
            .attempt
            .as_ref()
            .is_some_and(|attempt| attempt.token.strong_count() != 0)
        {
            return None;
        }
        let token = Arc::new(());
        slot.attempt = Some(Attempt {
            target: Some(seq),
            token: Arc::downgrade(&token),
        });
        Some(LoadTicket { seq, token })
    }

    pub fn finish_load(
        &self,
        ticket: LoadTicket,
        result: Result<DiskIvfView, ViewLoadError>,
        budget: &dyn ViewBudget,
    ) -> DiskIvfState {
        let mut view = match result {
            Ok(view) => view,
            Err(error) => {
                {
                    let mut slot = self.slot.lock();
                    if !slot.accepts(&ticket, ticket.seq) {
                        return slot.state.snapshot();
                    }
                    slot.state = State::Absent;
                }
                tracing::warn!(sequence = ticket.seq, error = %error, "disk IVF view load failed");
                return DiskIvfState::Absent;
            }
        };
        let seq = view.sequence();
        {
            let slot = self.slot.lock();
            if !slot.accepts(&ticket, seq) {
                return slot.state.snapshot();
            }
        }

        let bytes = view.resident_bytes();
        // Tails start empty: their bound comes from a recall's measured share, which a
        // load does not have, so every pending row is scanned exactly as backlog.
        let tails = Arc::new(DiskIvfTails::empty(&view, view_code_bits()));
        // The budget may evict another view, including one owned by this generation.
        let next = match budget.pin(bytes) {
            Some(reservation) => {
                view.reservation = Some(reservation);
                State::Ready(PinnedIvf {
                    view: Arc::new(view),
                    tails,
                    tail_erasure: 0,
                })
            }
            None => State::OverBudget { seq, bytes },
        };
        // Publication or invalidation can race with the budget grant.
        let mut slot = self.slot.lock();
        if slot.accepts(&ticket, seq) {
            if let State::Ready(pin) = &next {
                slot.record_publication(pin);
            }
            slot.state = next;
        }
        slot.state.snapshot()
    }

    /// Replace the live view in one slot operation. The new geometry starts
    /// with an empty tail watermark; pending rows remain eligible for recall.
    pub fn install_recentered(
        &self,
        source: &PinnedIvf,
        mut view: DiskIvfView,
        budget: &dyn ViewBudget,
    ) -> bool {
        if view.identity() != source.identity() || view.sequence() <= source.sequence() {
            return false;
        }
        let Some(reservation) = budget.pin(view.resident_bytes()) else {
            return false;
        };
        let tails = Arc::new(DiskIvfTails::empty(&view, view_code_bits()));
        view.reservation = Some(reservation);
        let previous = {
            let mut slot = self.slot.lock();
            if !matches!(&slot.state, State::Ready(pin) if Arc::ptr_eq(pin.view(), source.view())) {
                return false;
            }
            let next = PinnedIvf {
                view: Arc::new(view),
                tails,
                tail_erasure: 0,
            };
            slot.record_publication(&next);
            slot.withdraw_view(State::Ready(next))
        };
        drop(previous);
        true
    }

    /// Pins that can still use publications older than the replacement.
    pub fn older_publications(&self, sequence: u64) -> Vec<(u64, flume::Receiver<()>)> {
        self.slot
            .lock()
            .publications
            .iter()
            .filter(|(seq, _)| *seq < sequence)
            .cloned()
            .collect()
    }

    pub fn acknowledge_retired_publications(&self, sequence: u64) {
        self.slot
            .lock()
            .publications
            .retain(|(seq, _)| *seq >= sequence);
    }

    pub fn pin(&self) -> Option<PinnedIvf> {
        match &self.slot.lock().state {
            State::Ready(pin) => Some(pin.clone()),
            _ => None,
        }
    }

    /// Remove the subject's codes from the live pin and fence refreshes that
    /// could have read them, even if the current prefix had none.
    pub fn forget_tail_domain(&self, domain: KeyDomain) {
        let retired = {
            let mut slot = self.slot.lock();
            let State::Ready(pin) = &mut slot.state else {
                return;
            };
            pin.tail_erasure = pin
                .tail_erasure
                .checked_add(1)
                .expect("tail erasure fence exhausted");
            pin.tails
                .without_domain(domain)
                .map(|tails| std::mem::replace(&mut pin.tails, Arc::new(tails)))
        };
        drop(retired);
    }

    /// Record an applied change. Only the caller transitioning from idle
    /// schedules a worker. Writes before it takes its snapshot share one job.
    pub fn request_tail_refresh(&self) -> bool {
        let mut slot = self.slot.lock();
        if !matches!(slot.state, State::Ready(_)) {
            return false;
        }
        match slot.refresh {
            TailRefresh::Idle => {
                slot.refresh = TailRefresh::Queued;
                true
            }
            TailRefresh::Running => {
                slot.refresh = TailRefresh::Changed;
                false
            }
            TailRefresh::Queued | TailRefresh::Changed => false,
        }
    }

    pub fn begin_tail_refresh(&self) -> Option<PinnedIvf> {
        let mut slot = self.slot.lock();
        slot.refresh = TailRefresh::Running;
        match &slot.state {
            State::Ready(pin) => Some(pin.clone()),
            _ => None,
        }
    }

    /// Only the current source pin can publish. Old readers retain the
    /// complete old pair until they finish.
    pub fn publish_tail_refresh(
        &self,
        source: &PinnedIvf,
        rebuilt: Option<DiskIvfTails>,
        pending: u64,
        bound: Option<BacklogBound>,
    ) {
        let mut slot = self.slot.lock();
        let State::Ready(pin) = &mut slot.state else {
            return;
        };
        if !pin.same_pin(source) {
            return;
        }
        let retired = rebuilt.map(|tails| std::mem::replace(&mut pin.tails, Arc::new(tails)));
        slot.tail_lag = bound.map_or(0, |limit| pending.saturating_sub(limit.rows() as u64));
        let drained = if slot.tail_lag == 0 {
            slot.lag_drained.take()
        } else {
            None
        };
        drop(slot);
        drop((retired, drained));
    }

    /// Close this attempt and retain a single queued follow-up if writes
    /// arrived while the records snapshot was being rebuilt.
    pub fn finish_tail_refresh(&self) -> bool {
        let mut slot = self.slot.lock();
        let again =
            matches!(slot.refresh, TailRefresh::Changed) && matches!(slot.state, State::Ready(_));
        slot.refresh = if again {
            TailRefresh::Queued
        } else {
            TailRefresh::Idle
        };
        again
    }

    /// Subscribe to this generation's drain or withdrawal while its exact
    /// suffix exceeds the measured recall bound.
    pub fn wait_for_tail_lag(&self) -> Option<flume::Receiver<()>> {
        let mut slot = self.slot.lock();
        if slot.tail_lag == 0 {
            return None;
        }
        Some(
            slot.lag_drained
                .get_or_insert_with(TailLagSignal::new)
                .receiver
                .clone(),
        )
    }

    /// The planning offer from one residency snapshot. The view stays pinned while its
    /// calibration determines the depth for this target. The backlog count covers
    /// the pending suffix after this view's tail watermark on the planning snapshot.
    #[must_use]
    pub fn plan_access(&self, target: RecallTarget, backlog_rows: u64) -> IvfAccess {
        let view = match &self.slot.lock().state {
            State::Ready(pin) => Arc::clone(&pin.view),
            State::OverBudget { .. } => return IvfAccess::OverBudget,
            State::Absent | State::Building | State::Loading { .. } => {
                return IvfAccess::Unavailable;
            }
        };
        view.plan_access(target, backlog_rows)
    }

    pub fn evict_if_idle(&self) -> bool {
        let previous = {
            let mut slot = self.slot.lock();
            let State::Ready(PinnedIvf { view, .. }) = &slot.state else {
                return false;
            };
            if Arc::strong_count(view) != 1 {
                return false;
            }
            let seq = view.sequence();
            slot.withdraw_view(State::Loading { seq })
        };
        drop(previous);
        true
    }

    pub fn report_corrupt(&self, corrupt: &IndexCorrupt) {
        self.invalidate();
        tracing::warn!(
            segment = corrupt.segment,
            offset = corrupt.offset,
            cause = %corrupt.cause,
            "disk IVF chunk corrupt"
        );
    }

    pub fn invalidate(&self) {
        let previous = self.slot.lock().reset();
        drop(previous);
    }

    pub fn state(&self) -> DiskIvfState {
        self.slot.lock().state.snapshot()
    }
}

pub use chunk_open::{
    open_chunk, ChunkKeys, ChunkOpen, ChunkOpenRefused, CorruptCause, IndexCorrupt,
};

mod chunk_open {
    use brain_index::ivf::chunk::{ChunkError as LayoutError, DecodedChunk};
    use brain_metadata::SubjectKeyState;
    use brain_storage::vector_index::{ChunkError, ChunkPointer, SealedChunk};

    use super::{ChunkEntry, KeyDomain};

    /// Key state and sealed chunk opening for the directory's key domains.
    pub trait ChunkKeys {
        /// A space domain is live while its payload key is held, otherwise unknown.
        fn state(&self, domain: KeyDomain) -> SubjectKeyState;

        /// Open the chunk `pointer` names, whose framing was accepted as `chunk`.
        fn open(
            &self,
            domain: KeyDomain,
            pointer: ChunkPointer,
            chunk: SealedChunk<'_>,
        ) -> Result<Vec<u8>, ChunkOpenRefused>;
    }

    #[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
    pub enum ChunkOpenRefused {
        #[error("chunk key unavailable")]
        NoKey,
        #[error("chunk seal unreadable")]
        Unreadable,
    }

    #[derive(Debug)]
    pub enum ChunkOpen {
        Codes(DecodedChunk),
        Erased,
    }

    #[derive(Debug, thiserror::Error)]
    #[error("corrupt chunk at segment {segment}, offset {offset}: {cause}")]
    pub struct IndexCorrupt {
        pub segment: u64,
        pub offset: u64,
        #[source]
        pub cause: CorruptCause,
    }

    #[derive(Debug, thiserror::Error)]
    pub enum CorruptCause {
        #[error("chunk framing refused: {0}")]
        Checksum(#[source] ChunkError),
        #[error("chunk seal unreadable under a live key")]
        UnreadableUnderLiveKey,
        #[error("unknown key state")]
        UnknownKeyState,
        #[error("chunk layout refused: {0}")]
        Layout(#[source] LayoutError),
    }

    pub fn open_chunk(
        keys: &dyn ChunkKeys,
        pointer: ChunkPointer,
        entry: &ChunkEntry,
        framed: &[u8],
    ) -> Result<ChunkOpen, IndexCorrupt> {
        let corrupt = |cause| IndexCorrupt {
            segment: pointer.segment(),
            offset: pointer.offset(),
            cause,
        };
        let domain = entry.domain();
        match keys.state(domain) {
            SubjectKeyState::Erased => return Ok(ChunkOpen::Erased),
            SubjectKeyState::Unknown => return Err(corrupt(CorruptCause::UnknownKeyState)),
            SubjectKeyState::Live => {}
        }
        let accepted = pointer
            .accept(framed)
            .map_err(|error| corrupt(CorruptCause::Checksum(error)))?;
        let plaintext = match keys.open(domain, pointer, accepted) {
            Ok(plaintext) => plaintext,
            Err(ChunkOpenRefused::NoKey) if keys.state(domain) == SubjectKeyState::Erased => {
                return Ok(ChunkOpen::Erased);
            }
            Err(_) => return Err(corrupt(CorruptCause::UnreadableUnderLiveKey)),
        };
        DecodedChunk::from_plaintext(plaintext)
            .map(ChunkOpen::Codes)
            .map_err(|error| corrupt(CorruptCause::Layout(error)))
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::time::Duration;

    use brain_core::{SpaceId, SubjectId};
    use brain_index::{ivf::chunk, rabitq::CodeBits};
    use brain_metadata::SubjectKeyState;
    use brain_storage::frames::FRAME_NONCE_BYTES;
    use brain_storage::layout::SpacePaths;
    use brain_storage::namespace_catalog::NamespaceUuid;
    use brain_storage::vector_index::{ChunkSegmentWriter, ManifestDraft, SealedChunk};
    use brain_storage::{GenerationFileIdentity, SpaceIdentity};
    use proptest::prelude::*;

    use super::*;
    use crate::query::{
        AnnState, IvfCosts, VectorAccess, VectorAccessStats, VectorCosts, VectorPath,
    };

    struct Plaintext;

    impl ManifestOpener for Plaintext {
        fn open(&self, manifest: &Manifest) -> Result<Vec<u8>, ManifestOpenRefused> {
            Ok(manifest.sealed_payload().to_vec())
        }
    }

    struct FixedBudget {
        limit: u64,
        used: Arc<AtomicU64>,
    }

    impl FixedBudget {
        fn new(limit: u64) -> Self {
            Self {
                limit,
                used: Arc::default(),
            }
        }

        fn used(&self) -> u64 {
            self.used.load(Ordering::Relaxed)
        }
    }

    struct Reservation {
        bytes: u64,
        used: Arc<AtomicU64>,
    }

    impl Drop for Reservation {
        fn drop(&mut self) {
            self.used.fetch_sub(self.bytes, Ordering::Relaxed);
        }
    }

    impl ViewBudget for FixedBudget {
        fn pin(&self, bytes: u64) -> Option<PinnedBytes> {
            self.used
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                    used.checked_add(bytes).filter(|total| *total <= self.limit)
                })
                .ok()?;
            Some(PinnedBytes::new(
                bytes,
                Reservation {
                    bytes,
                    used: Arc::clone(&self.used),
                },
            ))
        }
    }

    struct Keys {
        states: HashMap<KeyDomain, SubjectKeyState>,
        refusal: Option<ChunkOpenRefused>,
        opens: AtomicUsize,
    }

    impl Keys {
        fn new(
            domain: KeyDomain,
            state: SubjectKeyState,
            refusal: Option<ChunkOpenRefused>,
        ) -> Self {
            Self {
                states: HashMap::from([(domain, state)]),
                refusal,
                opens: AtomicUsize::new(0),
            }
        }
    }

    impl ChunkKeys for Keys {
        fn state(&self, domain: KeyDomain) -> SubjectKeyState {
            self.states
                .get(&domain)
                .copied()
                .unwrap_or(SubjectKeyState::Unknown)
        }

        fn open(
            &self,
            _: KeyDomain,
            _: ChunkPointer,
            chunk: SealedChunk<'_>,
        ) -> Result<Vec<u8>, ChunkOpenRefused> {
            self.opens.fetch_add(1, Ordering::Relaxed);
            match self.refusal {
                Some(refusal) => Err(refusal),
                None => Ok(chunk.sealed().to_vec()),
            }
        }
    }

    fn binding() -> IndexBinding {
        let identity = SpaceIdentity::new(
            NamespaceUuid::allocate(),
            SpaceId(uuid::Uuid::new_v4()),
            uuid::Uuid::new_v4(),
        )
        .unwrap();
        IndexBinding::new(identity, GenerationFileIdentity::mint(), [0; 16])
    }

    fn l1(domain: KeyDomain, list: u32, codes: u32) -> ChunkEntry {
        ChunkEntry::new(domain, ChunkLevel::L1 { list }, codes).unwrap()
    }

    fn subject() -> KeyDomain {
        KeyDomain::Subject(SubjectId::from_bytes([1; 16]))
    }

    fn list(codes: u64, dead: u64) -> ListRow {
        ListRow::new([1.0; VECTOR_DIM], 1.0, codes, dead).unwrap()
    }

    fn read(draft: ManifestDraft, payload: ManifestPayload) -> (u64, Vec<u8>) {
        let manifest = draft
            .finish(&[0; FRAME_NONCE_BYTES], &payload.encode().unwrap())
            .unwrap();
        (manifest.sequence(), manifest.as_bytes().to_vec())
    }

    fn base(
        binding: IndexBinding,
        seq: u64,
        chunks: Vec<(ChunkPointer, ChunkEntry)>,
    ) -> (u64, Vec<u8>) {
        let (pointers, chunks) = chunks.into_iter().unzip();
        read(
            ManifestDraft::base(seq, binding, pointers).unwrap(),
            ManifestPayload::Base {
                erasure_epoch: 1,
                rotation_seed: 31,
                lists: vec![list(4, 1)],
                calibration: Calibration::default(),
                chunks,
            },
        )
    }

    fn view(seq: u64) -> DiskIvfView {
        let binding = binding();
        DiskIvfView::load(vec![base(binding, seq, vec![])], &binding, &Plaintext).unwrap()
    }

    fn load(state: &DiskIvf, view: DiskIvfView, budget: &dyn ViewBudget) -> DiskIvfState {
        let ticket = state.begin_load().unwrap();
        state.finish_load(ticket, Ok(view), budget)
    }

    fn chunks(binding: &IndexBinding, plaintexts: &[&[u8]]) -> Vec<(ChunkPointer, Vec<u8>)> {
        let dir = tempfile::tempdir().unwrap();
        let space = binding.identity().space();
        let paths = SpacePaths::at(dir.path(), space);
        paths.ensure_dirs().unwrap();
        std::fs::create_dir_all(paths.memory_ivf_chunks()).unwrap();
        let mut writer = ChunkSegmentWriter::create(&paths, space, 2).unwrap();
        let pointers: Vec<_> = plaintexts
            .iter()
            .map(|bytes| writer.append(&[0; FRAME_NONCE_BYTES], bytes).unwrap())
            .collect();
        writer.sync().unwrap();
        let segment = std::fs::read(paths.memory_ivf_chunk_segment(writer.sequence())).unwrap();
        pointers
            .into_iter()
            .map(|pointer| {
                (
                    pointer,
                    segment[pointer.offset() as usize..pointer.end().unwrap() as usize].to_vec(),
                )
            })
            .collect()
    }

    #[test]
    fn a_view_load_refused_by_the_budget_reads_over_budget() {
        let disk = DiskIvf::new();
        // Full recall still requires a calibrated view before the planner can offer IVF.
        let target = RecallTarget::new(1.0).unwrap();
        let decoded = view(1);
        let bytes = decoded.resident_bytes();
        disk.published(1);
        assert_eq!(disk.plan_access(target, 0), IvfAccess::Unavailable);
        let insufficient = FixedBudget::new(bytes - 1);
        assert_eq!(
            load(&disk, decoded, &insufficient),
            DiskIvfState::OverBudget { bytes }
        );
        assert_eq!(disk.state(), DiskIvfState::OverBudget { bytes });
        assert_eq!(disk.plan_access(target, 0), IvfAccess::OverBudget);
        assert!(disk.pin().is_none());
        assert_eq!(insufficient.used(), 0);

        let sufficient = FixedBudget::new(bytes);
        assert_eq!(
            load(&disk, view(1), &sufficient),
            DiskIvfState::Ready {
                lists: 1,
                codes: 4,
                dead: 1,
                seq: 1
            }
        );
        assert_eq!(sufficient.used(), bytes);
        assert_eq!(disk.plan_access(target, 0), IvfAccess::Unavailable);
    }

    #[test]
    fn a_chunk_failing_authentication_under_a_live_key_is_reported_corrupt() {
        let binding = binding();
        let domain = subject();
        let entry = l1(domain, 0, 0);
        let plaintext = chunk::encode(CodeBits::new(1).unwrap(), &[]).unwrap();
        let (pointer, framed) = chunks(&binding, &[&plaintext]).pop().unwrap();
        let disk = DiskIvf::new();
        let decoded = DiskIvfView::load(
            vec![base(binding, 1, vec![(pointer, entry)])],
            &binding,
            &Plaintext,
        )
        .unwrap();
        let budget = FixedBudget::new(decoded.resident_bytes());
        disk.published(1);
        load(&disk, decoded, &budget);

        let pin = disk.pin().unwrap();
        for refusal in [ChunkOpenRefused::Unreadable, ChunkOpenRefused::NoKey] {
            let keys = Keys::new(domain, SubjectKeyState::Live, Some(refusal));
            let error =
                open_chunk(&keys, pointer, pin.chunk(pointer).unwrap(), &framed).unwrap_err();
            assert_eq!(
                (error.segment, error.offset),
                (pointer.segment(), pointer.offset())
            );
            assert!(matches!(error.cause, CorruptCause::UnreadableUnderLiveKey));
            assert_eq!(keys.opens.load(Ordering::Relaxed), 1);
            disk.report_corrupt(&error);
            assert_eq!(disk.state(), DiskIvfState::Absent);
        }
        assert_eq!(budget.used(), pin.resident_bytes());
        drop(pin);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn a_chunk_whose_key_is_destroyed_during_open_reads_as_erased() {
        use std::cell::Cell;

        struct ErasingKeys {
            state: Cell<SubjectKeyState>,
            refusal: ChunkOpenRefused,
        }

        impl ChunkKeys for ErasingKeys {
            fn state(&self, _: KeyDomain) -> SubjectKeyState {
                self.state.get()
            }

            fn open(
                &self,
                _: KeyDomain,
                _: ChunkPointer,
                _: SealedChunk<'_>,
            ) -> Result<Vec<u8>, ChunkOpenRefused> {
                self.state.set(SubjectKeyState::Erased);
                Err(self.refusal)
            }
        }

        let (pointer, framed) = chunks(&binding(), &[b"sealed"]).pop().unwrap();
        let entry = l1(subject(), 0, 0);
        let erasing_keys = |refusal| ErasingKeys {
            state: Cell::new(SubjectKeyState::Live),
            refusal,
        };
        assert!(matches!(
            open_chunk(
                &erasing_keys(ChunkOpenRefused::NoKey),
                pointer,
                &entry,
                &framed
            ),
            Ok(ChunkOpen::Erased)
        ));
        assert!(matches!(
            open_chunk(
                &erasing_keys(ChunkOpenRefused::Unreadable),
                pointer,
                &entry,
                &framed
            ),
            Err(IndexCorrupt {
                cause: CorruptCause::UnreadableUnderLiveKey,
                ..
            })
        ));
    }

    #[test]
    fn an_erased_key_domain_skips_its_chunk_without_opening_it() {
        let (pointer, _) = chunks(&binding(), &[b"sealed"]).pop().unwrap();
        let entry = l1(subject(), 0, 0);
        let keys = Keys::new(subject(), SubjectKeyState::Erased, None);
        assert!(matches!(
            open_chunk(&keys, pointer, &entry, &[]).unwrap(),
            ChunkOpen::Erased
        ));
        assert_eq!(keys.opens.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn an_unknown_key_state_is_reported_corrupt() {
        let (pointer, _) = chunks(&binding(), &[b"sealed"]).pop().unwrap();
        let entry = l1(subject(), 0, 0);
        let keys = Keys::new(KeyDomain::Space, SubjectKeyState::Live, None);
        let error = open_chunk(&keys, pointer, &entry, &[]).unwrap_err();
        assert!(matches!(error.cause, CorruptCause::UnknownKeyState));
        assert_eq!(keys.opens.load(Ordering::Relaxed), 0);
    }

    #[test]
    fn a_live_key_checks_chunk_framing_before_opening_and_layout_afterward() {
        let plaintext = chunk::encode(CodeBits::new(1).unwrap(), &[]).unwrap();
        let frames = chunks(&binding(), &[&plaintext, b"bad"]);
        let (good_ptr, good_frame) = &frames[0];
        let (bad_ptr, bad_frame) = &frames[1];
        let keys = Keys::new(KeyDomain::Space, SubjectKeyState::Live, None);
        let entry = l1(KeyDomain::Space, 0, 0);
        let mut damaged = good_frame.clone();
        *damaged.last_mut().unwrap() ^= 1;
        assert!(matches!(
            open_chunk(&keys, *good_ptr, &entry, &damaged)
                .unwrap_err()
                .cause,
            CorruptCause::Checksum(_)
        ));
        assert_eq!(keys.opens.load(Ordering::Relaxed), 0);
        assert!(matches!(
            open_chunk(&keys, *bad_ptr, &entry, bad_frame)
                .unwrap_err()
                .cause,
            CorruptCause::Layout(_)
        ));
        let ChunkOpen::Codes(chunk) = open_chunk(&keys, *good_ptr, &entry, good_frame).unwrap()
        else {
            panic!("a live key must open a valid chunk");
        };
        assert_eq!(chunk.rows(), 0);
        assert_eq!(keys.opens.load(Ordering::Relaxed), 2);
    }

    #[test]
    fn a_view_loads_a_base_and_its_deltas_into_one_directory() {
        let binding = binding();
        let pointers: Vec<_> = chunks(&binding, &[b"base", b"split", b"replacement"])
            .into_iter()
            .map(|(pointer, _)| pointer)
            .collect();
        let (original, split, replacement) = (pointers[0], pointers[1], pointers[2]);
        let base = base(binding, 1, vec![(original, l1(KeyDomain::Space, 0, 4))]);
        let added = read(
            ManifestDraft::delta(2, 1, binding, vec![split], vec![]).unwrap(),
            ManifestPayload::Delta {
                erasure_epoch: 1,
                updates: vec![ListUpdate::Set {
                    list: 1,
                    row: Box::new(list(3, 0)),
                }],
                chunks: vec![l1(subject(), 1, 3)],
                calibration: None,
            },
        );
        let l0_entry = ChunkEntry::new(
            KeyDomain::Space,
            ChunkLevel::L0(
                vec![L0Range {
                    list: 1,
                    first_code: 0,
                    codes: 2,
                }]
                .into(),
            ),
            2,
        )
        .unwrap();
        let curve = Calibration::new(vec![(1, 0.5), (2, 1.0)].into()).unwrap();
        let retired = read(
            ManifestDraft::delta(3, 1, binding, vec![replacement], vec![original]).unwrap(),
            ManifestPayload::Delta {
                erasure_epoch: 2,
                updates: vec![
                    ListUpdate::Removed { list: 0 },
                    ListUpdate::Set {
                        list: 1,
                        row: Box::new(list(5, 2)),
                    },
                ],
                chunks: vec![l0_entry.clone()],
                calibration: Some(curve.clone()),
            },
        );
        let batch = vec![retired, base, added];
        let chain = ManifestChain::decode(batch.clone(), &binding).unwrap();
        let view = DiskIvfView::load(batch, &binding, &Plaintext).unwrap();

        assert_eq!(
            view.directory()
                .iter()
                .map(|(pointer, _)| *pointer)
                .collect::<Vec<_>>(),
            chain.chunks()
        );
        assert!(view.chunk(original).is_none());
        assert_eq!(view.chunk(split).unwrap().domain(), subject());
        assert_eq!(view.chunk(replacement), Some(&l0_entry));
        assert_eq!(view.l1_chunks(1), &[split]);
        assert!(view.l1_chunks(0).is_empty());
        assert_eq!(view.l0_chunks(), &[replacement]);
        assert_eq!(view.calibration(), &curve);
        assert_eq!(view.sequence(), 3);
        assert_eq!(view.erasure_epoch(), 2);
        assert_eq!(view.rotation_seed(), 31);
        assert_eq!((view.lists(), view.codes(), view.dead()), (1, 5, 2));
        assert!(view.list_metadata()[0].removed());
        assert_eq!(view.centroids()[0], [0.0; VECTOR_DIM]);

        // The plan reads the surviving L1 seal, the replacement L0 seal and its two codes.
        // The full-recall calibration depth is capped at the one surviving list.
        let disk = DiskIvf::new();
        let budget = FixedBudget::new(view.resident_bytes());
        disk.published(view.sequence());
        load(&disk, view, &budget);
        let target = RecallTarget::new(1.0).unwrap();
        let ready = IvfReady::new(
            NonZeroU64::MIN,
            5,
            u64::from(split.sealed_len()),
            1,
            u64::from(replacement.sealed_len()),
            1,
            2,
            NonZeroU64::MIN,
            0,
            None,
            None,
        )
        .unwrap()
        .with_target(target);
        assert_eq!(disk.plan_access(target, 0), IvfAccess::Ready(ready));
    }

    proptest! {
        #[test]
        fn the_ivf_estimate_grows_with_the_backlog(backlog_rows in any::<u32>()) {
            let binding = binding();
            let sequence = 1;
            let manifest = read(
                ManifestDraft::base(sequence, binding, Vec::new()).unwrap(),
                ManifestPayload::Base {
                    erasure_epoch: 1,
                    rotation_seed: 31,
                    lists: vec![list(4, 1)],
                    calibration: Calibration::new(vec![(1, 1.0)].into()).unwrap(),
                    chunks: Vec::new(),
                },
            );
            let view = DiskIvfView::load(vec![manifest], &binding, &Plaintext).unwrap();
            let disk = DiskIvf::new();
            disk.published(sequence);
            let budget = FixedBudget::new(view.resident_bytes());
            load(&disk, view, &budget);

            let target = RecallTarget::new(1.0).unwrap();
            let exact_row = Duration::from_nanos(7);
            let hop = exact_row;
            let costs = VectorCosts::new(Some(exact_row), None, None)
                .with_ivf(IvfCosts::new(Some(hop), None, None, None, None, None, None));
            // The corpus and time budget keep the one-list probe cheaper than exact
            // and affordable for every generated backlog.
            let rows = u64::from(u32::MAX) + 4;
            let time_left = 2 * exact_row * u32::MAX + Duration::from_secs(1);
            let stats = VectorAccessStats::new(AnnState::Absent, costs, time_left, NonZeroUsize::MIN);
            let plan = |count| {
                let stats = stats.with_ivf(disk.plan_access(target, count));
                VectorAccess::plan(rows, &stats, NonZeroUsize::MIN)
            };
            let baseline = plan(0);
            let with_backlog = plan(u64::from(backlog_rows));
            let ivf = VectorPath::Ivf { lists: NonZeroUsize::MIN };
            prop_assert_eq!(baseline.path(), ivf);
            prop_assert_eq!(with_backlog.path(), ivf);
            prop_assert_eq!(
                with_backlog.estimate().unwrap() - baseline.estimate().unwrap(),
                exact_row * backlog_rows
            );
        }
    }

    #[test]
    fn a_pinned_view_is_never_evicted() {
        let disk = DiskIvf::new();
        let view = view(1);
        let bytes = view.resident_bytes();
        let budget = FixedBudget::new(bytes);
        disk.published(1);
        load(&disk, view, &budget);
        let pin = disk.pin().unwrap();
        assert_eq!(budget.used(), bytes);
        assert!(!disk.evict_if_idle());
        drop(pin);
        assert!(disk.evict_if_idle());
        assert_eq!(disk.state(), DiskIvfState::Loading);
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn a_view_loaded_for_an_older_sequence_is_discarded() {
        let disk = DiskIvf::new();
        let old = view(1);
        let budget = FixedBudget::new(old.resident_bytes());
        disk.published(1);
        let ticket = disk.begin_load().unwrap();
        assert_eq!(ticket.sequence(), 1);
        assert!(disk.begin_load().is_none());
        disk.published(2);
        disk.published(1);
        assert!(disk.begin_load().is_none());
        assert_eq!(
            disk.finish_load(ticket, Ok(old), &budget),
            DiskIvfState::Loading
        );
        assert_eq!(budget.used(), 0);
        assert_eq!(disk.begin_load().unwrap().sequence(), 2);
    }

    #[test]
    fn invalidation_during_budget_admission_releases_the_discarded_view() {
        struct InvalidatingBudget<'a> {
            disk: &'a DiskIvf,
            budget: FixedBudget,
        }

        impl ViewBudget for InvalidatingBudget<'_> {
            fn pin(&self, bytes: u64) -> Option<PinnedBytes> {
                self.disk.invalidate();
                self.disk.published(1);
                self.budget.pin(bytes)
            }
        }

        let disk = DiskIvf::new();
        let view = view(1);
        let budget = InvalidatingBudget {
            disk: &disk,
            budget: FixedBudget::new(view.resident_bytes()),
        };
        disk.published(1);
        assert_eq!(load(&disk, view, &budget), DiskIvfState::Loading);
        assert_eq!(budget.budget.used(), 0);
        assert_eq!(disk.begin_load().unwrap().sequence(), 1);
    }

    #[test]
    fn a_regressed_erasure_epoch_refuses_the_chain_and_drops_the_index() {
        let binding = binding();
        let delta = read(
            ManifestDraft::delta(2, 1, binding, vec![], vec![]).unwrap(),
            ManifestPayload::Delta {
                erasure_epoch: 0,
                updates: vec![],
                chunks: vec![],
                calibration: None,
            },
        );
        let result = DiskIvfView::load(vec![base(binding, 1, vec![]), delta], &binding, &Plaintext);
        assert!(matches!(
            &result,
            Err(ViewLoadError::EpochRegressed {
                sequence: 2,
                previous: 1,
                found: 0
            })
        ));
        let disk = DiskIvf::new();
        assert!(disk.begin_build());
        assert!(!disk.begin_build());
        disk.build_abandoned();
        assert_eq!(disk.state(), DiskIvfState::Absent);
        disk.published(2);
        let budget = FixedBudget::new(u64::MAX);
        assert_eq!(
            disk.finish_load(disk.begin_load().unwrap(), result, &budget),
            DiskIvfState::Absent
        );
        assert_eq!(budget.used(), 0);
    }

    #[test]
    fn a_removed_list_id_cannot_be_reused() {
        let binding = binding();
        let delta = read(
            ManifestDraft::delta(2, 1, binding, vec![], vec![]).unwrap(),
            ManifestPayload::Delta {
                erasure_epoch: 1,
                updates: vec![
                    ListUpdate::Removed { list: 0 },
                    ListUpdate::Set {
                        list: 0,
                        row: Box::new(list(1, 0)),
                    },
                ],
                chunks: vec![],
                calibration: None,
            },
        );
        assert!(matches!(
            DiskIvfView::load(vec![base(binding, 1, vec![]), delta], &binding, &Plaintext),
            Err(ViewLoadError::Payload {
                sequence: 2,
                source: PayloadError {
                    refusal: PayloadRefusal::List { list: 0 },
                    ..
                }
            })
        ));
    }
}
