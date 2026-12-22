//! Resident statement vectors for one generation.
//!
//! Mutations run on the shard's blocking pool or the recovery thread. Scoring
//! runs on the blocking pool. The executor only calls admission and
//! readiness. A reader that needs the vectors waits for the warm in progress
//! through a `VectorWarmWait`, which resolves the moment the set leaves
//! warming.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::mem::size_of;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering as AtomicOrdering};

use brain_core::{bounds::statement_vector_index_bytes, StatementId};
use parking_lot::RwLock;

use super::super::statement_vector_codec::{score, QuantizedVector, StatementVectorWidth};
use super::warm_readiness::{VectorSetReadiness, WarmSettle};

pub struct StatementVectorRow {
    id: StatementId,
    model: [u8; 16],
    vector: QuantizedVector,
}

impl StatementVectorRow {
    pub fn new(id: StatementId, model: [u8; 16], vector: QuantizedVector) -> Self {
        Self { id, model, vector }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatementSetState {
    Cold,
    Warming,
    Warm,
    OverCapacity,
    Invalidated,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatementVectorAdmission {
    Admitted,
    NotWarm { warm_wanted: bool },
    NoCue,
    ModelMismatch,
    Busy,
}

/// When a stored statement vector becomes visible to recall, as the
/// generation's resident set decides it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StatementVisibility {
    /// The warm set holds every stored vector of its model up to `revision`:
    /// a stored vector is visible once the set holds it, and one of another
    /// model, which the set refuses, the moment it is stored.
    Resident { revision: u64 },
    /// The set is over capacity and recall ranks without it: every stored
    /// vector is visible the moment it is stored.
    OnStore,
    /// The set is cold, warming or invalidated: a stored vector becomes
    /// visible when a warm makes it resident.
    Deferred,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StatementWarmStep {
    Continue,
    Published { rows: usize },
    OverCapacity,
    Lost,
}

pub struct StatementVectorHits {
    hits: Vec<(StatementId, f32)>,
    scanned: u64,
}

impl StatementVectorHits {
    pub fn hits(&self) -> &[(StatementId, f32)] {
        &self.hits
    }

    pub fn scanned(&self) -> u64 {
        self.scanned
    }
}

pub struct ResidentStatementVectors {
    set: RwLock<StatementSet>,
    scanned_rows: AtomicU64,
}

enum StatementSet {
    Cold,
    Warming {
        rows: StatementRows,
        revision: u64,
        settle: WarmSettle,
    },
    Warm {
        rows: StatementRows,
        revision: u64,
    },
    OverCapacity,
    Invalidated,
}

impl StatementSet {
    fn rows(&self) -> Option<&StatementRows> {
        match self {
            Self::Warming { rows, .. } | Self::Warm { rows, .. } => Some(rows),
            _ => None,
        }
    }
}

struct StatementRows {
    width: StatementVectorWidth,
    cap: NonZeroUsize,
    model: Option<[u8; 16]>,
    values: Vec<i8>,
    scales: Vec<f32>,
    ids: Vec<StatementId>,
    index: HashMap<StatementId, u32>,
    index_buckets: usize,
    skipped_models: u64,
}

impl StatementRows {
    fn new(width: StatementVectorWidth, cap: NonZeroUsize, reserved: usize) -> Self {
        let index = HashMap::with_capacity(reserved);
        let index_buckets = index_buckets(index.capacity());
        Self {
            width,
            cap,
            model: None,
            values: Vec::with_capacity(reserved * usize::from(width.get())),
            scales: Vec::with_capacity(reserved),
            ids: Vec::with_capacity(reserved),
            index,
            index_buckets,
            skipped_models: 0,
        }
    }

    fn upsert(&mut self, rows: Vec<StatementVectorRow>) -> bool {
        let width = usize::from(self.width.get());
        for row in rows {
            if self.model.is_some_and(|model| model != row.model) {
                self.skipped_models += 1;
                continue;
            }
            assert_eq!(row.vector.values().len(), width);
            if let Some(&slot) = self.index.get(&row.id) {
                let slot = slot as usize;
                let start = slot * width;
                self.values[start..start + width].copy_from_slice(row.vector.values());
                self.scales[slot] = row.vector.scale();
                continue;
            }
            if self.ids.len() == self.cap.get() {
                return false;
            }
            if self.ids.len() == self.ids.capacity() {
                let target = (self.ids.len() * 2).clamp(1, self.cap.get());
                self.ids.reserve_exact(target - self.ids.len());
                self.scales.reserve_exact(target - self.scales.len());
                self.values
                    .reserve_exact(target * width - self.values.len());
            }
            let slot = u32::try_from(self.ids.len()).expect("statement row index fits in u32");
            if self.index.len() == self.index.capacity() {
                let target = (self.index.len() * 2).clamp(1, self.cap.get());
                let mut index = HashMap::with_capacity(target.max(self.index.len() + 1));
                index.extend(self.index.drain());
                self.index_buckets = index_buckets(index.capacity());
                self.index = index;
            }
            self.index.insert(row.id, slot);
            self.ids.push(row.id);
            self.scales.push(row.vector.scale());
            self.values.extend_from_slice(row.vector.values());
            self.model = Some(row.model);
        }
        true
    }

    fn remove(&mut self, id: StatementId) {
        let Some(slot) = self.index.remove(&id) else {
            return;
        };
        let slot = slot as usize;
        let width = usize::from(self.width.get());
        let last = self.ids.len() - 1;
        self.ids.swap_remove(slot);
        self.scales.swap_remove(slot);
        if slot != last {
            let end = last * width;
            self.values.copy_within(end..end + width, slot * width);
            *self
                .index
                .get_mut(&self.ids[slot])
                .expect("moved statement is indexed") = slot as u32;
        }
        self.values.truncate(last * width);
    }

    fn bytes(&self) -> usize {
        self.values.capacity()
            + self.scales.capacity() * size_of::<f32>()
            + self.ids.capacity() * size_of::<StatementId>()
            + statement_vector_index_bytes(self.index_buckets)
    }
}

fn index_buckets(capacity: usize) -> usize {
    if capacity == 0 {
        0
    } else {
        (capacity + 1).next_power_of_two()
    }
}

impl ResidentStatementVectors {
    pub fn cold() -> Self {
        Self {
            set: RwLock::new(StatementSet::Cold),
            scanned_rows: AtomicU64::new(0),
        }
    }

    pub fn state(&self) -> StatementSetState {
        match &*self.set.read() {
            StatementSet::Cold => StatementSetState::Cold,
            StatementSet::Warming { .. } => StatementSetState::Warming,
            StatementSet::Warm { .. } => StatementSetState::Warm,
            StatementSet::OverCapacity => StatementSetState::OverCapacity,
            StatementSet::Invalidated => StatementSetState::Invalidated,
        }
    }

    /// Whether nothing is resident and no warm is in progress: the set was
    /// never warmed or was invalidated.
    pub fn is_cold(&self) -> bool {
        matches!(
            *self.set.read(),
            StatementSet::Cold | StatementSet::Invalidated
        )
    }

    /// Waits for the set's lock while a change holds it; on an executor
    /// thread use [`Self::try_readiness`].
    pub fn readiness(&self) -> VectorSetReadiness {
        Self::readiness_of(&self.set.read())
    }

    /// `None` while a change holds the set.
    pub fn try_readiness(&self) -> Option<VectorSetReadiness> {
        self.set.try_read().map(|set| Self::readiness_of(&set))
    }

    fn readiness_of(set: &StatementSet) -> VectorSetReadiness {
        match set {
            StatementSet::Cold | StatementSet::Invalidated => VectorSetReadiness::Cold,
            StatementSet::Warming { settle, .. } => VectorSetReadiness::Warming(settle.wait()),
            StatementSet::Warm { .. } | StatementSet::OverCapacity => VectorSetReadiness::Settled,
        }
    }

    /// The stored revision a warm set holds every vector of; `None` while
    /// the set is not warm.
    pub fn warm_revision(&self) -> Option<u64> {
        match &*self.set.read() {
            StatementSet::Warm { revision, .. } => Some(*revision),
            _ => None,
        }
    }

    /// When a stored vector becomes visible to recall in the set's state.
    pub fn visibility(&self) -> StatementVisibility {
        match &*self.set.read() {
            StatementSet::Warm { revision, .. } => StatementVisibility::Resident {
                revision: *revision,
            },
            StatementSet::OverCapacity => StatementVisibility::OnStore,
            StatementSet::Cold | StatementSet::Warming { .. } | StatementSet::Invalidated => {
                StatementVisibility::Deferred
            }
        }
    }

    /// Whether `id`'s vector is resident in the warm set.
    pub fn holds(&self, id: StatementId) -> bool {
        match &*self.set.read() {
            StatementSet::Warm { rows, .. } => rows.index.contains_key(&id),
            _ => false,
        }
    }

    /// Whether the warm set leaves the stored vector `id` of `model` visible
    /// to recall: the set holds it, or the set holds another model's vectors
    /// and refuses every vector of `model`, so recall never ranks it in this
    /// set and it is visible the moment it is stored. `false` while the set
    /// is not warm.
    pub fn shows(&self, id: StatementId, model: [u8; 16]) -> bool {
        match &*self.set.read() {
            StatementSet::Warm { rows, .. } => {
                rows.index.contains_key(&id) || rows.model.is_some_and(|held| held != model)
            }
            _ => false,
        }
    }

    pub fn begin_warm(
        &self,
        cap: NonZeroUsize,
        width: StatementVectorWidth,
        pointer_count: u64,
    ) -> StatementWarmStep {
        let mut set = self.set.write();
        if !matches!(*set, StatementSet::Cold | StatementSet::Invalidated) {
            return StatementWarmStep::Lost;
        }
        if pointer_count > cap.get() as u64 {
            *set = StatementSet::OverCapacity;
            return StatementWarmStep::OverCapacity;
        }
        *set = StatementSet::Warming {
            rows: StatementRows::new(width, cap, pointer_count as usize),
            revision: 0,
            settle: WarmSettle::new(),
        };
        StatementWarmStep::Continue
    }

    pub fn absorb_page(
        &self,
        rows: Vec<StatementVectorRow>,
        done: bool,
        revision: u64,
    ) -> StatementWarmStep {
        let mut set = self.set.write();
        let StatementSet::Warming { rows: resident, .. } = &mut *set else {
            return StatementWarmStep::Lost;
        };
        let fits = resident.upsert(rows);
        let rows = resident.ids.len();
        tracing::debug!(
            rows,
            skipped_models = resident.skipped_models,
            "statement vector warm page"
        );
        if !fits {
            *set = StatementSet::OverCapacity;
            return StatementWarmStep::OverCapacity;
        }
        if !done {
            return StatementWarmStep::Continue;
        }
        let StatementSet::Warming { rows: resident, .. } =
            std::mem::replace(&mut *set, StatementSet::Cold)
        else {
            unreachable!("statement set is warming under its write lock");
        };
        *set = StatementSet::Warm {
            rows: resident,
            revision,
        };
        StatementWarmStep::Published { rows }
    }

    pub fn admit(&self, before_revision: u64, rows: Vec<StatementVectorRow>) {
        let mut set = self.set.write();
        let (resident, revision, next_revision) = match &mut *set {
            StatementSet::Warm { rows, revision } if *revision == before_revision => {
                (rows, revision, before_revision + 1)
            }
            StatementSet::Warm { .. } => {
                *set = StatementSet::Invalidated;
                return;
            }
            StatementSet::Warming { rows, revision, .. } => {
                let next_revision = (*revision).max(before_revision + 1);
                (rows, revision, next_revision)
            }
            _ => return,
        };
        if resident.upsert(rows) {
            *revision = next_revision;
        } else {
            *set = StatementSet::OverCapacity;
        }
    }

    pub fn remove(&self, ids: &[StatementId]) {
        let mut set = self.set.write();
        if let StatementSet::Warm { rows, .. } | StatementSet::Warming { rows, .. } = &mut *set {
            for &id in ids {
                rows.remove(id);
            }
        }
    }

    pub fn invalidate(&self) {
        *self.set.write() = StatementSet::Invalidated;
    }

    pub fn admission(&self, cue_model: Option<[u8; 16]>) -> StatementVectorAdmission {
        let Some(cue_model) = cue_model else {
            return StatementVectorAdmission::NoCue;
        };
        let Some(set) = self.set.try_read() else {
            return StatementVectorAdmission::Busy;
        };
        match &*set {
            StatementSet::Cold | StatementSet::Invalidated => {
                StatementVectorAdmission::NotWarm { warm_wanted: true }
            }
            StatementSet::Warm { rows, .. } if !rows.ids.is_empty() => {
                if rows.model == Some(cue_model) {
                    StatementVectorAdmission::Admitted
                } else {
                    StatementVectorAdmission::ModelMismatch
                }
            }
            _ => StatementVectorAdmission::NotWarm { warm_wanted: false },
        }
    }

    pub fn top_k(
        &self,
        cue: &QuantizedVector,
        cue_model: [u8; 16],
        k: usize,
    ) -> StatementVectorHits {
        let empty = StatementVectorHits {
            hits: Vec::new(),
            scanned: 0,
        };
        let set = self.set.read();
        let StatementSet::Warm { rows, .. } = &*set else {
            return empty;
        };
        let width = usize::from(rows.width.get());
        if rows.model != Some(cue_model) || cue.values().len() != width {
            return empty;
        }
        let mut best = BinaryHeap::with_capacity(k.min(rows.ids.len()));
        for ((&id, &scale), values) in rows
            .ids
            .iter()
            .zip(&rows.scales)
            .zip(rows.values.chunks_exact(width))
        {
            let candidate = ScoredStatement {
                id,
                score: score(values, scale, cue),
            };
            if best.len() < k {
                best.push(candidate);
            } else if let Some(mut worst) = best.peek_mut() {
                if candidate < *worst {
                    *worst = candidate;
                }
            }
        }
        let scanned = rows.ids.len() as u64;
        self.scanned_rows
            .fetch_add(scanned, AtomicOrdering::Relaxed);
        drop(set);
        let hits = best
            .into_sorted_vec()
            .into_iter()
            .map(|hit| (hit.id, hit.score))
            .collect();
        StatementVectorHits { hits, scanned }
    }

    /// The cue's score against each statement in `ids`, in order; `None` for
    /// a statement without a resident vector, and for every statement while
    /// the set is not warm for the cue's model.
    pub fn similarities(
        &self,
        cue: &QuantizedVector,
        cue_model: [u8; 16],
        ids: &[StatementId],
    ) -> Vec<Option<f32>> {
        let set = self.set.read();
        let StatementSet::Warm { rows, .. } = &*set else {
            return vec![None; ids.len()];
        };
        let width = usize::from(rows.width.get());
        if rows.model != Some(cue_model) || cue.values().len() != width {
            return vec![None; ids.len()];
        }
        ids.iter()
            .map(|id| {
                let slot = *rows.index.get(id)? as usize;
                let values = &rows.values[slot * width..(slot + 1) * width];
                Some(score(values, rows.scales[slot], cue))
            })
            .collect()
    }

    /// The resident vector of each statement in `ids` the set holds, in
    /// order, skipping the ones it does not hold; none while the set is not
    /// warm for `cue_model`.
    pub fn vectors(&self, cue_model: [u8; 16], ids: &[StatementId]) -> Vec<QuantizedVector> {
        let set = self.set.read();
        let StatementSet::Warm { rows, .. } = &*set else {
            return Vec::new();
        };
        if rows.model != Some(cue_model) {
            return Vec::new();
        }
        let width = usize::from(rows.width.get());
        ids.iter()
            .filter_map(|id| {
                let slot = *rows.index.get(id)? as usize;
                QuantizedVector::from_parts(
                    rows.values[slot * width..(slot + 1) * width].to_vec(),
                    rows.scales[slot],
                )
            })
            .collect()
    }

    pub fn scanned_rows(&self) -> u64 {
        self.scanned_rows.load(AtomicOrdering::Relaxed)
    }

    #[allow(clippy::len_without_is_empty)]
    pub fn len(&self) -> usize {
        self.set.read().rows().map_or(0, |rows| rows.ids.len())
    }

    pub fn bytes(&self) -> usize {
        self.set.read().rows().map_or(0, StatementRows::bytes)
    }
}

struct ScoredStatement {
    id: StatementId,
    score: f32,
}

impl Ord for ScoredStatement {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .score
            .total_cmp(&self.score)
            .then_with(|| self.id.cmp(&other.id))
    }
}

impl PartialOrd for ScoredStatement {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for ScoredStatement {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for ScoredStatement {}

#[cfg(test)]
mod tests {
    use super::super::warm_readiness::VectorWarmWait;
    use super::*;
    use crate::executor::statement_vector_codec::{quantize, reduce};
    use brain_core::bounds::{resolve, Overrides, Probe, SlotStoreBounds};
    use brain_core::VECTOR_DIM;
    use std::sync::mpsc;
    use std::time::Duration;

    const WIDTH: StatementVectorWidth = StatementVectorWidth::DEFAULT;
    const MODEL: [u8; 16] = [1; 16];

    fn vector() -> QuantizedVector {
        quantize(&reduce(&[1.0; VECTOR_DIM], WIDTH).unwrap())
    }

    fn row(id: usize, vector: &QuantizedVector) -> StatementVectorRow {
        StatementVectorRow::new(
            StatementId::from_bytes((id as u128).to_be_bytes()),
            MODEL,
            vector.clone(),
        )
    }

    fn warm(cap: NonZeroUsize) -> ResidentStatementVectors {
        let set = ResidentStatementVectors::cold();
        assert_eq!(set.begin_warm(cap, WIDTH, 1), StatementWarmStep::Continue);
        assert_eq!(
            set.absorb_page(vec![row(1, &vector())], true, 7),
            StatementWarmStep::Published { rows: 1 }
        );
        set
    }

    #[test]
    fn similarity_is_read_by_statement_id_and_absent_without_a_resident_vector() {
        let set = warm(NonZeroUsize::new(3).unwrap());
        let resident = StatementId::from_bytes(1_u128.to_be_bytes());
        let missing = StatementId::from_bytes(2_u128.to_be_bytes());
        let found = set.similarities(&vector(), MODEL, &[resident, missing]);
        let expected = set.top_k(&vector(), MODEL, 1).hits()[0].1;
        assert_eq!(found, [Some(expected), None]);
        assert_eq!(set.similarities(&vector(), [2; 16], &[resident]), [None]);
    }

    #[test]
    fn a_warm_set_refuses_another_models_vector_which_recall_never_ranks_and_shows_it_stored() {
        const OTHER: [u8; 16] = [2; 16];
        let set = warm(NonZeroUsize::new(4).unwrap());
        let foreign = StatementId::from_bytes(2_u128.to_be_bytes());
        set.admit(7, vec![StatementVectorRow::new(foreign, OTHER, vector())]);
        assert_eq!(set.state(), StatementSetState::Warm);
        assert_eq!(set.warm_revision(), Some(8));
        assert!(!set.holds(foreign));
        assert!(set.shows(foreign, OTHER));

        let unheld = StatementId::from_bytes(3_u128.to_be_bytes());
        assert!(
            !set.shows(unheld, MODEL),
            "a vector of the set's model is visible only once held"
        );
        assert!(set.shows(StatementId::from_bytes(1_u128.to_be_bytes()), MODEL));

        assert_eq!(
            set.admission(Some(OTHER)),
            StatementVectorAdmission::ModelMismatch
        );
        assert!(set.top_k(&vector(), OTHER, 4).hits().is_empty());
        let ranked: Vec<_> = set
            .top_k(&vector(), MODEL, 4)
            .hits()
            .iter()
            .map(|&(id, _)| id)
            .collect();
        assert_eq!(ranked, [StatementId::from_bytes(1_u128.to_be_bytes())]);
        assert_eq!(set.similarities(&vector(), MODEL, &[foreign]), [None]);
    }

    #[test]
    fn a_set_that_is_not_warm_shows_no_stored_vector() {
        let foreign = StatementId::from_bytes(2_u128.to_be_bytes());
        let cold = ResidentStatementVectors::cold();
        assert!(!cold.shows(foreign, [2; 16]));
        let warming = ResidentStatementVectors::cold();
        assert_eq!(
            warming.begin_warm(NonZeroUsize::MIN, WIDTH, 1),
            StatementWarmStep::Continue
        );
        assert!(!warming.shows(foreign, [2; 16]));
    }

    #[test]
    fn revision_gap_invalidates_the_set() {
        let set = warm(NonZeroUsize::new(3).unwrap());
        set.admit(7, vec![row(2, &vector())]);
        assert_eq!(set.state(), StatementSetState::Warm);
        set.admit(9, vec![row(3, &vector())]);
        assert_eq!(set.state(), StatementSetState::Invalidated);
    }

    #[test]
    fn insert_past_cap_marks_over_capacity() {
        let set = warm(NonZeroUsize::MIN);
        set.admit(7, vec![row(1, &vector())]);
        assert_eq!(set.state(), StatementSetState::Warm);
        set.admit(8, vec![row(2, &vector())]);
        assert_eq!(set.state(), StatementSetState::OverCapacity);
        let hits = set.top_k(&vector(), MODEL, 1);
        assert!(hits.hits().is_empty());
        assert_eq!(hits.scanned(), 0);
    }

    #[test]
    fn warm_step_after_invalidation_is_lost() {
        let set = ResidentStatementVectors::cold();
        assert_eq!(
            set.begin_warm(NonZeroUsize::MIN, WIDTH, 1),
            StatementWarmStep::Continue
        );
        set.invalidate();
        assert_eq!(
            set.absorb_page(vec![row(1, &vector())], true, 7),
            StatementWarmStep::Lost
        );
        assert_eq!(set.state(), StatementSetState::Invalidated);
    }

    #[test]
    fn admission_under_write_lock_is_busy() {
        let set = warm(NonZeroUsize::MIN);
        std::thread::scope(|scope| {
            let (locked, wait_for_lock) = mpsc::channel();
            let (release, wait_for_release) = mpsc::channel();
            let (result, wait_for_result) = mpsc::channel();
            let set = &set;
            scope.spawn(move || {
                let guard = set.set.write();
                locked.send(()).unwrap();
                assert_eq!(wait_for_release.recv(), Ok(()));
                drop(guard);
            });
            wait_for_lock.recv().unwrap();
            scope.spawn(move || result.send(set.admission(Some(MODEL))).unwrap());
            let admission = wait_for_result.recv_timeout(Duration::from_secs(2));
            release.send(()).unwrap();
            assert_eq!(admission, Ok(StatementVectorAdmission::Busy));
        });
    }

    #[test]
    fn zero_prefix_is_not_reduced() {
        let mut full = [0.0; VECTOR_DIM];
        full[usize::from(WIDTH.get())] = 1.0;
        assert!(reduce(&full, WIDTH).is_none());
        full[0] = 1.0;
        assert!(reduce(&full, WIDTH).is_some());
        full[1] = f32::NAN;
        assert!(reduce(&full, WIDTH).is_none());
    }

    #[test]
    fn bytes_at_cap_match_real_capacities() {
        let vector = vector();
        let mut over_budget = Vec::new();
        for share in [1, 2, 4, 8] {
            let mut probe = Probe::unconfigured();
            probe.space_records_cache_share_bytes = Some(share << 30);
            probe.shards = 1;
            let bounds = SlotStoreBounds::for_machine(&resolve(&probe, &Overrides::default()));
            let cap = bounds.statement_vector_rows(WIDTH.get());
            let set = ResidentStatementVectors::cold();
            assert_eq!(
                set.begin_warm(cap, WIDTH, cap.get() as u64),
                StatementWarmStep::Continue
            );
            for start in (0..cap.get()).step_by(1024) {
                let end = (start + 1024).min(cap.get());
                let page = (start..end).map(|id| row(id, &vector)).collect();
                let expected = if end == cap.get() {
                    StatementWarmStep::Published { rows: cap.get() }
                } else {
                    StatementWarmStep::Continue
                };
                assert_eq!(set.absorb_page(page, end == cap.get(), 7), expected);
            }
            let actual = {
                let guard = set.set.read();
                let rows = guard.rows().unwrap();
                let buckets = (rows.index.capacity() + 1).next_power_of_two();
                rows.values.capacity() * size_of::<i8>()
                    + rows.scales.capacity() * size_of::<f32>()
                    + rows.ids.capacity() * size_of::<StatementId>()
                    + buckets * (size_of::<(StatementId, u32)>() + 1)
                    + 16
            };
            assert_eq!(set.bytes(), actual, "{share} GiB share");
            if actual as u64 > bounds.statement_vector_bytes() {
                over_budget.push((share, actual, bounds.statement_vector_bytes()));
            }
        }
        assert!(
            over_budget.is_empty(),
            "(share GiB, actual bytes, budget bytes): {over_budget:?}"
        );
    }

    #[test]
    fn warm_reserves_pointer_count_within_cap() {
        let cap = NonZeroUsize::new(8).unwrap();
        for count in [3, 8] {
            let set = ResidentStatementVectors::cold();
            let step = set.begin_warm(cap, WIDTH, count);
            assert_eq!(step, StatementWarmStep::Continue, "pointer count {count}");
            let guard = set.set.read();
            let rows = guard.rows().unwrap();
            let reserved = count as usize;
            assert_eq!(rows.ids.capacity(), reserved);
            assert_eq!(rows.scales.capacity(), reserved);
            assert_eq!(rows.values.capacity(), reserved * usize::from(WIDTH.get()));
            assert_eq!(
                rows.index.capacity(),
                HashMap::<StatementId, u32>::with_capacity(reserved).capacity()
            );
        }

        let set = ResidentStatementVectors::cold();
        assert_eq!(
            set.begin_warm(cap, WIDTH, cap.get() as u64 + 1),
            StatementWarmStep::OverCapacity
        );
        assert_eq!(set.bytes(), 0);
    }

    fn warm_wait(set: &ResidentStatementVectors) -> VectorWarmWait {
        match set.readiness() {
            VectorSetReadiness::Warming(wait) => wait,
            VectorSetReadiness::Cold => panic!("the set is cold"),
            VectorSetReadiness::Settled => panic!("the set is settled"),
        }
    }

    fn pending(wait: &mut std::pin::Pin<Box<impl std::future::Future<Output = ()>>>) -> bool {
        futures_lite::future::block_on(futures_lite::future::poll_once(wait)).is_none()
    }

    #[test]
    fn a_reader_waiting_for_the_statement_vector_warm_proceeds_when_it_publishes_and_not_before() {
        let set = ResidentStatementVectors::cold();
        assert!(matches!(set.readiness(), VectorSetReadiness::Cold));
        assert_eq!(
            set.begin_warm(NonZeroUsize::new(4).unwrap(), WIDTH, 2),
            StatementWarmStep::Continue
        );
        let mut first = Box::pin(warm_wait(&set).settled());
        let mut second = Box::pin(warm_wait(&set).settled());
        assert!(pending(&mut first));
        assert_eq!(
            set.absorb_page(vec![row(1, &vector())], false, 7),
            StatementWarmStep::Continue
        );
        set.admit(7, vec![row(3, &vector())]);
        assert!(
            pending(&mut first),
            "a page or an admitted row is not the end of the warm"
        );
        assert_eq!(
            set.absorb_page(vec![row(2, &vector())], true, 8),
            StatementWarmStep::Published { rows: 3 }
        );
        futures_lite::future::block_on(first);
        futures_lite::future::block_on(second.as_mut());
        assert!(matches!(
            set.try_readiness(),
            Some(VectorSetReadiness::Settled)
        ));
        assert_eq!(
            set.admission(Some(MODEL)),
            StatementVectorAdmission::Admitted
        );
        assert_eq!(set.warm_revision(), Some(8));
        assert!(set.holds(StatementId::from_bytes(3_u128.to_be_bytes())));
    }

    #[test]
    fn a_statement_vector_warm_that_ends_without_publishing_releases_its_readers() {
        let invalidated = ResidentStatementVectors::cold();
        assert_eq!(
            invalidated.begin_warm(NonZeroUsize::MIN, WIDTH, 1),
            StatementWarmStep::Continue
        );
        let wait = warm_wait(&invalidated);
        invalidated.invalidate();
        futures_lite::future::block_on(wait.settled());
        assert!(matches!(invalidated.readiness(), VectorSetReadiness::Cold));
        assert!(invalidated.is_cold());

        let over = ResidentStatementVectors::cold();
        assert_eq!(
            over.begin_warm(NonZeroUsize::MIN, WIDTH, 1),
            StatementWarmStep::Continue
        );
        let wait = warm_wait(&over);
        assert_eq!(
            over.absorb_page(vec![row(1, &vector()), row(2, &vector())], true, 7),
            StatementWarmStep::OverCapacity
        );
        futures_lite::future::block_on(wait.settled());
        assert!(matches!(over.readiness(), VectorSetReadiness::Settled));
        assert!(!over.is_cold());

        let admitted_over = ResidentStatementVectors::cold();
        assert_eq!(
            admitted_over.begin_warm(NonZeroUsize::MIN, WIDTH, 1),
            StatementWarmStep::Continue
        );
        let wait = warm_wait(&admitted_over);
        admitted_over.admit(0, vec![row(1, &vector()), row(2, &vector())]);
        futures_lite::future::block_on(wait.settled());
        assert_eq!(admitted_over.state(), StatementSetState::OverCapacity);
    }
}
