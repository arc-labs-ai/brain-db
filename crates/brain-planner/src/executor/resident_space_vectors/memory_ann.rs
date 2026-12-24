//! The approximate nearest-neighbour index over the memory vectors of one
//! resident space generation.
//!
//! The index exists on demand: a plan that wants it moves it from `Absent` to
//! `Wanted` with the space's row count, one builder admits it against the
//! shard's budget and moves it to `Building`, inserting the generation's active
//! vectors in steps of [`WARM_ROWS_PER_STEP`] rows, and the last step leaves it
//! `Ready`. Committed writes admit their vectors into a building or ready
//! index; retired memories are tombstoned and a probe never returns a
//! tombstoned node. An invalidation (a restore or a subject erase) drops the
//! index, so no plaintext of an erased subject stays resident.
//!
//! The graph keeps each node's eight-bit RaBitQ code, not its vector
//! ([`CompactHnsw`]), and every node reserves [`ann_bytes_per_node`] bytes of
//! the shard's [`VectorBudget`]. Before any build work, rows × bytes per node
//! is compared with the bytes the budget can ever give the index, its capacity
//! less what other structures hold pinned: an index that cannot fit is
//! `Refused` with that reason and builds nothing. A later want admits it once
//! its rows fit the bytes then available.
//!
//! A step that runs out of room requests eviction once for its remaining
//! nodes. Finished indexes last probed before the index began can be evicted
//! in cache priority order and read as `Absent` afterwards. If the step cannot
//! finish, the index moves to `OverBudget` and is dropped. A later want
//! rebuilds it once other indexes release bytes. A dropped graph releases every
//! byte it reserved. Plaintext vectors live only in memory and are never
//! persisted; after a restart the generation starts `Absent`.
//!
//! The index can only miss a memory, never vouch for one: callers re-read and
//! re-score every probed id from their own snapshot. Each graph counts the
//! candidates its probes were asked for and the rows they returned, so plans
//! expect the rows a probe re-scores ([`MemoryAnn::rescore_depth`]).

use std::collections::{BTreeSet, HashSet};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{MemoryId, VECTOR_DIM};
use brain_index::{CompactHnsw, CompactHnswError, IndexParams, IndexParamsError};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_storage::SpaceIdentity;
use parking_lot::{Mutex, RwLock};
use redb::ReadableTable;

use super::{SpaceVectorSnapshot, SpaceVectorsError, WARM_ROWS_PER_STEP};
use crate::executor::vector_cache::{GraphEviction, Reservation, VectorBudget};
use crate::query::{AnnRefusal, AnnState, RescoreDepth};

/// Bytes one index node keeps resident: its eight-bit code record, its interval
/// half-width and its layer-0 neighbour list
/// ([`brain_index::compact_hnsw::bytes_per_node`]), 1,556 bytes at `VECTOR_DIM`
/// 1024 and `m` 16.
#[must_use]
pub fn ann_bytes_per_node(params: IndexParams) -> u64 {
    brain_index::compact_hnsw::bytes_per_node(params)
}

/// Bytes one withheld id costs: a B-tree node keeps at least half its key
/// slots filled, so each key costs at most twice its size.
const WITHHELD_ID_BYTES: u64 = 2 * std::mem::size_of::<MemoryId>() as u64;

/// The budget refused an insert; the index must be dropped.
#[derive(Debug)]
struct OverBudget;

struct GraphState {
    index: CompactHnsw,
    /// While the index builds: ids retired before the build inserted them,
    /// which no build step may insert. `None` once the build finished.
    withheld: Option<BTreeSet<MemoryId>>,
}

impl GraphState {
    fn can_insert(&self, id: MemoryId, vector: &[f32; VECTOR_DIM]) -> bool {
        !self.index.contains(id)
            && !self.withheld.as_ref().is_some_and(|ids| ids.contains(&id))
            && brain_index::cosine(vector, vector).is_some()
    }
}

/// One HNSW graph over the codes of a generation's memory vectors and the
/// budget bytes its nodes hold.
pub struct AnnGraph {
    state: RwLock<Option<GraphState>>,
    pin_gate: Mutex<()>,
    reservation: Reservation,
    build_nanos: AtomicU64,
    bytes_per_node: u64,
    nodes: AtomicU64,
    tombstoned: AtomicU64,
    /// Candidates the graph's probes were asked for, and the rows they returned.
    probe_asked: AtomicU64,
    probe_returned: AtomicU64,
    /// Budget clock at creation and at the last probe.
    created: u64,
    last_used: AtomicU64,
    /// The budget evicted the graph: it holds no node and no byte.
    evicted: AtomicBool,
}

impl AnnGraph {
    fn new(
        params: IndexParams,
        seed: u64,
        budget: &Arc<VectorBudget>,
    ) -> Result<Self, CompactHnswError> {
        let index = CompactHnsw::new(params, seed)?;
        let reservation = Reservation::new(budget);
        let created = reservation.now();
        Ok(Self {
            state: RwLock::new(Some(GraphState {
                index,
                withheld: Some(BTreeSet::new()),
            })),
            pin_gate: Mutex::new(()),
            reservation,
            build_nanos: AtomicU64::default(),
            bytes_per_node: ann_bytes_per_node(params),
            nodes: AtomicU64::new(0),
            tombstoned: AtomicU64::new(0),
            probe_asked: AtomicU64::new(0),
            probe_returned: AtomicU64::new(0),
            created,
            last_used: AtomicU64::new(created),
            evicted: AtomicBool::new(false),
        })
    }

    fn evicted(&self) -> bool {
        self.evicted.load(Ordering::Acquire)
    }

    fn pin(graph: &Arc<Self>) -> Option<Arc<Self>> {
        let _gate = graph.pin_gate.lock();
        (!graph.evicted()).then(|| Arc::clone(graph))
    }

    /// The candidates for the `ef` nodes nearest to `query`, nearest estimate
    /// first, under the graph's rescore-depth rule ([`CompactHnsw::probe`]);
    /// tombstoned nodes are never returned.
    pub fn probe(&self, query: &[f32; VECTOR_DIM], ef: NonZeroUsize) -> Vec<MemoryId> {
        let now = self.reservation.now();
        self.last_used.fetch_max(now, Ordering::AcqRel);
        self.reservation.touch(now);
        let state = self.state.read();
        let Some(state) = state.as_ref() else {
            return Vec::new();
        };
        let probed = state.index.probe(query, ef);
        self.probe_asked
            .fetch_add(ef.get() as u64, Ordering::Relaxed);
        self.probe_returned
            .fetch_add(probed.len() as u64, Ordering::Relaxed);
        probed
    }

    /// The rows the graph's probes returned per candidate they were asked for.
    pub fn rescore_depth(&self) -> RescoreDepth {
        RescoreDepth::measured(
            self.probe_asked.load(Ordering::Relaxed),
            self.probe_returned.load(Ordering::Relaxed),
        )
    }

    /// Vectors inserted, tombstoned or not.
    pub fn nodes(&self) -> u64 {
        self.nodes.load(Ordering::Acquire)
    }

    /// Inserted vectors retired since.
    pub fn tombstoned(&self) -> u64 {
        self.tombstoned.load(Ordering::Acquire)
    }

    /// Budget bytes this graph holds.
    pub fn bytes(&self) -> u64 {
        self.reservation.bytes()
    }

    /// Insert scorable vectors the graph neither holds nor withholds, coded and
    /// linked on at most `workers` threads ([`CompactHnsw::insert_batch`]). Each
    /// inserted node is reserved before any is inserted; a step requests
    /// eviction at most once for its remaining insert candidates.
    fn insert<'v>(
        &self,
        rows: impl IntoIterator<Item = (MemoryId, &'v [f32; VECTOR_DIM]), IntoIter: Clone>,
        workers: NonZeroUsize,
    ) -> Result<(), OverBudget> {
        let mut state = self.state.write();
        let Some(state) = state.as_mut() else {
            return Ok(());
        };
        let before = self.bytes();
        let mut rows = rows.into_iter();
        let mut requested_eviction = false;
        let mut admitted: Vec<(MemoryId, &[f32; VECTOR_DIM])> = Vec::new();
        let mut taken = HashSet::new();
        while let Some((id, vector)) = rows.next() {
            if !state.can_insert(id, vector) || !taken.insert(id) {
                continue;
            }
            if !self.reservation.grow(self.bytes_per_node) {
                if !requested_eviction {
                    requested_eviction = true;
                    let remaining = rows.clone().filter(|&(id, vector)| {
                        state.can_insert(id, vector) && !taken.contains(&id)
                    });
                    // Include the candidate that discovered the shortage.
                    let nodes = 1_u64.saturating_add(remaining.count() as u64);
                    self.reservation
                        .make_room(self.bytes_per_node.saturating_mul(nodes), self.created);
                }
                if !self.reservation.grow(self.bytes_per_node) {
                    return Err(OverBudget);
                }
            }
            admitted.push((id, vector));
        }
        let inserted = state
            .index
            .insert_batch(&admitted, workers)
            .into_iter()
            .filter(Result::is_ok)
            .count();
        self.nodes.fetch_add(inserted as u64, Ordering::AcqRel);
        if inserted < admitted.len() {
            // A scorable vector always has a code and a new id, so only an
            // exhausted internal id space refuses a row: the graph cannot grow
            // further.
            let refused = (admitted.len() - inserted) as u64;
            self.reservation
                .shrink(self.bytes_per_node.saturating_mul(refused));
            return Err(OverBudget);
        }
        if state.withheld.is_none() && self.bytes() != before {
            self.reservation.resize(None);
        }
        Ok(())
    }

    /// Tombstone each held id; while building, withhold the others.
    fn retire(&self, ids: &[MemoryId]) -> Result<(), OverBudget> {
        let mut state = self.state.write();
        let Some(GraphState { index, withheld }) = state.as_mut() else {
            return Ok(());
        };
        for &id in ids {
            if index.contains(id) {
                if !index.is_tombstoned(id) && index.mark_tombstoned(id).is_ok() {
                    self.tombstoned.fetch_add(1, Ordering::AcqRel);
                }
            } else if let Some(withheld) = withheld.as_mut() {
                if !withheld.contains(&id) {
                    if !self.reservation.grow(WITHHELD_ID_BYTES) {
                        return Err(OverBudget);
                    }
                    withheld.insert(id);
                }
            }
        }
        Ok(())
    }

    /// Insert one build step's rows, read after `after` through `last`, and
    /// forget withheld ids the build has passed; `done` ends the build.
    fn absorb_step(
        &self,
        rows: &[(MemoryId, [f32; VECTOR_DIM])],
        last: Option<MemoryId>,
        done: bool,
        workers: NonZeroUsize,
    ) -> Result<(), OverBudget> {
        let started = Instant::now();
        self.insert(rows.iter().map(|(id, vector)| (*id, vector)), workers)?;
        let mut state = self.state.write();
        let Some(state) = state.as_mut() else {
            return Ok(());
        };
        let Some(withheld) = state.withheld.as_mut() else {
            return Ok(());
        };
        let before = withheld.len();
        if done {
            withheld.clear();
            state.withheld = None;
        } else if let Some(last) = last {
            withheld.retain(|id| *id > last);
        }
        let passed = before - state.withheld.as_ref().map_or(0, BTreeSet::len);
        self.reservation.shrink(passed as u64 * WITHHELD_ID_BYTES);
        let nanos = u64::try_from(started.elapsed().as_nanos()).unwrap_or(u64::MAX);
        let total = self
            .build_nanos
            .load(Ordering::Relaxed)
            .saturating_add(nanos);
        self.build_nanos.store(total, Ordering::Relaxed);
        if done {
            let cost = Duration::from_nanos(total);
            self.reservation.resize(Some(cost));
        }
        Ok(())
    }

    #[cfg(test)]
    fn holds_live(&self, id: MemoryId) -> bool {
        let state = self.state.read();
        state
            .as_ref()
            .is_some_and(|state| state.index.contains(id) && !state.index.is_tombstoned(id))
    }
}

impl GraphEviction for AnnGraph {
    fn evict(graph: &Arc<Self>, before: Option<u64>) -> Option<CompactHnsw> {
        let _gate = graph.pin_gate.try_lock()?;
        // Only the slot and this attempt may hold an unpinned graph.
        if Arc::strong_count(graph) > 2
            || before.is_some_and(|before| graph.last_used.load(Ordering::Acquire) >= before)
        {
            return None;
        }
        let mut state = graph.state.try_write()?;
        if state.as_ref()?.withheld.is_some() {
            return None;
        }
        let state = state.take().expect("the finished graph is present");
        graph.evicted.store(true, Ordering::Release);
        graph.nodes.store(0, Ordering::Release);
        graph.tombstoned.store(0, Ordering::Release);
        Some(state.index)
    }

    fn release_evicted(&self) {
        self.reservation.release_all();
    }
}

impl std::fmt::Debug for AnnGraph {
    /// Prints shape only; a vector reconstructs the text it embeds.
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnnGraph")
            .field("nodes", &self.nodes())
            .field("tombstoned", &self.tombstoned())
            .field("bytes", &self.bytes())
            .finish_non_exhaustive()
    }
}

/// One read of the index's state; `graph` is `Some` exactly when the state is
/// `Ready`, and stays usable for the pin's life whatever happens to the index.
#[derive(Clone, Debug)]
pub struct PinnedAnn {
    state: AnnState,
    graph: Option<Arc<AnnGraph>>,
}

impl PinnedAnn {
    pub fn state(&self) -> AnnState {
        self.state
    }

    pub fn graph(&self) -> Option<&Arc<AnnGraph>> {
        self.graph.as_ref()
    }
}

/// One build step's rows, read from a vector snapshot and not yet in the index. Inserting
/// them ([`MemoryAnn::absorb`]) needs no snapshot, so the generation's frame reader is free
/// for recalls while the graph grows.
pub struct AnnStepRows {
    graph: Arc<AnnGraph>,
    rows: Vec<(MemoryId, [f32; VECTOR_DIM])>,
    last: Option<MemoryId>,
    done: bool,
    visited: usize,
}

/// What reading one build step found: rows to insert, or the step's outcome when the index
/// is not building.
pub enum AnnStepRead {
    Rows(AnnStepRows),
    Finished(AnnBuildStep),
}

/// What one build step left.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnnBuildStep {
    /// More rows remain; this step visited `rows` stored rows.
    Building { rows: u32 },
    /// Every stored row was visited; the index answers probes.
    Ready,
    /// The budget refused a node; the index was dropped.
    OverBudget,
    /// The index is not building: never wanted, invalidated, or the step
    /// raced an invalidation.
    Idle,
}

/// What asking to start a build found.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnnBuildStart {
    /// The caller runs the build.
    Started,
    /// The budget can never hold the index's rows; nothing was built.
    Refused(AnnRefusal),
    /// No build is wanted, or another caller already started it.
    NotWanted,
}

/// The rotation of a generation's codes: drawn from its incarnation id, so two
/// generations never share one. Every seed gives a uniformly random rotation.
fn rotation_seed(identity: SpaceIdentity) -> u64 {
    let (high, low) = identity.generation().as_u64_pair();
    high ^ low
}

enum Slot {
    Absent,
    /// A plan asked for the index over `rows` rows; the builder admits it.
    Wanted {
        rows: u64,
    },
    Building {
        graph: Arc<AnnGraph>,
        after: Option<MemoryId>,
    },
    Ready(Arc<AnnGraph>),
    /// The budget refused the index while other indexes held `others` bytes; it is built
    /// again once they hold fewer.
    OverBudget {
        budget: Arc<VectorBudget>,
        others: u64,
    },
    /// The budget refused the index before its build: its rows cannot fit the
    /// bytes `budget` can give it. It is wanted again once they fit.
    Refused {
        budget: Arc<VectorBudget>,
        refusal: AnnRefusal,
    },
}

impl Slot {
    /// The slot for `graph` refused by its budget.
    fn over_budget(graph: &AnnGraph) -> Self {
        let budget = Arc::clone(graph.reservation.budget());
        let others = budget.reserved().saturating_sub(graph.bytes());
        Self::OverBudget { budget, others }
    }

    fn graph(&self) -> Option<&Arc<AnnGraph>> {
        match self {
            Self::Building { graph, .. } | Self::Ready(graph) => Some(graph),
            Self::Absent | Self::Wanted { .. } | Self::OverBudget { .. } | Self::Refused { .. } => {
                None
            }
        }
    }

    /// Whether `graph` is still the one this slot holds.
    fn holds(&self, graph: &Arc<AnnGraph>) -> bool {
        self.graph().is_some_and(|held| Arc::ptr_eq(held, graph))
    }
}

/// The ANN index of one space generation. The slot lock is held only to read
/// or move the state; graph inserts and probes take the graph's own lock, and
/// no code holds the graph lock while taking the slot lock.
pub struct MemoryAnn {
    identity: SpaceIdentity,
    params: IndexParams,
    slot: Mutex<Slot>,
}

impl MemoryAnn {
    /// An absent index of generation `identity` built with `params`.
    ///
    /// # Errors
    /// `params` out of the accepted ranges.
    pub fn new(identity: SpaceIdentity, params: IndexParams) -> Result<Self, IndexParamsError> {
        params.validate()?;
        Ok(Self {
            identity,
            params,
            slot: Mutex::new(Slot::Absent),
        })
    }

    pub fn params(&self) -> IndexParams {
        self.params
    }

    /// The graph's rows re-scored per asked candidate; unmeasured before its first probe or
    /// while no graph exists.
    pub fn rescore_depth(&self) -> RescoreDepth {
        self.slot
            .lock()
            .graph()
            .map_or_else(RescoreDepth::default, |graph| graph.rescore_depth())
    }

    /// The index's state now, with the graph when it answers probes.
    pub fn pin(&self) -> PinnedAnn {
        let mut slot = self.slot.lock();
        match &*slot {
            Slot::Absent => PinnedAnn {
                state: AnnState::Absent,
                graph: None,
            },
            Slot::Wanted { .. } | Slot::Building { .. } => PinnedAnn {
                state: AnnState::Building,
                graph: None,
            },
            Slot::Ready(graph) => {
                if let Some(graph) = AnnGraph::pin(graph) {
                    PinnedAnn {
                        state: AnnState::Ready {
                            nodes: graph.nodes(),
                            tombstoned: graph.tombstoned(),
                        },
                        graph: Some(graph),
                    }
                } else {
                    *slot = Slot::Absent;
                    PinnedAnn {
                        state: AnnState::Absent,
                        graph: None,
                    }
                }
            }
            Slot::OverBudget { .. } => PinnedAnn {
                state: AnnState::OverBudget,
                graph: None,
            },
            Slot::Refused { budget, refusal } => PinnedAnn {
                state: AnnState::Refused(refusal.with_available(budget.unpinned())),
                graph: None,
            },
        }
    }

    /// Ask for a build over the space's `rows` rows: an absent or evicted index
    /// moves, one dropped by its build once the other indexes hold fewer bytes
    /// than when it was dropped, and one refused before its build once `rows`
    /// fit the bytes its budget can give it now.
    pub fn want(&self, rows: u64) {
        let mut slot = self.slot.lock();
        let retry = match &*slot {
            Slot::Absent | Slot::Wanted { .. } => true,
            Slot::Ready(graph) => graph.evicted(),
            Slot::OverBudget { budget, others } => budget.reserved() < *others,
            Slot::Refused { budget, .. } => {
                AnnRefusal::check(rows, self.bytes_per_node(), budget.unpinned()).is_ok()
            }
            Slot::Building { .. } => false,
        };
        if retry {
            *slot = Slot::Wanted { rows };
        }
    }

    /// Admit the wanted build against `budget` and start it, charging the
    /// budget per node. Exactly one caller per wanted build gets
    /// [`AnnBuildStart::Started`]; rows that cannot fit the bytes the budget can
    /// give the index are refused here, before any build work.
    pub fn begin_build(&self, budget: &Arc<VectorBudget>) -> AnnBuildStart {
        let mut slot = self.slot.lock();
        let Slot::Wanted { rows } = *slot else {
            return AnnBuildStart::NotWanted;
        };
        if let Err(refusal) = AnnRefusal::check(rows, self.bytes_per_node(), budget.unpinned()) {
            *slot = Slot::Refused {
                budget: Arc::clone(budget),
                refusal,
            };
            return AnnBuildStart::Refused(refusal);
        }
        let graph = Arc::new(
            AnnGraph::new(self.params, rotation_seed(self.identity), budget)
                .expect("parameters were validated when the index was created"),
        );
        graph.reservation.register_graph(&graph, graph.created);
        *slot = Slot::Building { graph, after: None };
        AnnBuildStart::Started
    }

    fn bytes_per_node(&self) -> u64 {
        ann_bytes_per_node(self.params)
    }

    /// [`Self::read_step`] then [`Self::absorb`] in one call, inserting on the
    /// calling thread.
    ///
    /// # Errors
    /// As [`Self::read_step`].
    pub fn build_step(
        &self,
        snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
    ) -> Result<AnnBuildStep, SpaceVectorsError> {
        Ok(match self.read_step(snapshot)? {
            AnnStepRead::Rows(rows) => self.absorb(rows, NonZeroUsize::MIN),
            AnnStepRead::Finished(step) => step,
        })
    }

    /// Read the next [`WARM_ROWS_PER_STEP`] memory rows after the build's cursor and keep
    /// the active ones with a usable vector, outside the slot lock. The rows enter the index
    /// only through [`Self::absorb`], which the caller runs after releasing the snapshot.
    ///
    /// # Errors
    /// A foreign snapshot, or a row or frame that cannot be read.
    pub fn read_step(
        &self,
        snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
    ) -> Result<AnnStepRead, SpaceVectorsError> {
        snapshot.require(self.identity)?;
        let (graph, from) = match &*self.slot.lock() {
            Slot::Building { graph, after } => (Arc::clone(graph), *after),
            Slot::Ready(_) => return Ok(AnnStepRead::Finished(AnnBuildStep::Ready)),
            Slot::OverBudget { .. } => return Ok(AnnStepRead::Finished(AnnBuildStep::OverBudget)),
            Slot::Absent | Slot::Wanted { .. } | Slot::Refused { .. } => {
                return Ok(AnnStepRead::Finished(AnnBuildStep::Idle))
            }
        };
        let table = snapshot.txn.open_table(MEMORIES_TABLE)?;
        let lower = from.map_or(std::ops::Bound::Unbounded, |id| {
            std::ops::Bound::Excluded(id.to_be_bytes())
        });
        let upper: std::ops::Bound<[u8; 16]> = std::ops::Bound::Unbounded;
        let mut rows = Vec::new();
        let mut last = from;
        let mut visited = 0;
        let mut done = true;
        for entry in table.range((lower, upper))? {
            if visited == WARM_ROWS_PER_STEP {
                done = false;
                break;
            }
            let (key, row) = entry?;
            let id = MemoryId::from_be_bytes(key.value());
            let row = row.value();
            snapshot.check_owner(id, &row)?;
            visited += 1;
            last = Some(id);
            if !row.is_active() {
                continue;
            }
            if let Some(vector) = snapshot.memory_vector(&row)? {
                rows.push((id, vector));
            }
        }
        Ok(AnnStepRead::Rows(AnnStepRows {
            graph,
            rows,
            last,
            done,
            visited,
        }))
    }

    /// Insert one step's rows into the graph they were read for, outside the slot lock, on at
    /// most `workers` threads, and advance the build; a graph the slot no longer holds
    /// (invalidated meanwhile) is left alone and the step reports `Idle`.
    pub fn absorb(&self, step: AnnStepRows, workers: NonZeroUsize) -> AnnBuildStep {
        let AnnStepRows {
            graph,
            rows,
            last,
            done,
            visited,
        } = step;
        let absorbed = graph.absorb_step(&rows, last, done, workers);
        drop(rows);
        let mut slot = self.slot.lock();
        if !slot.holds(&graph) {
            return AnnBuildStep::Idle;
        }
        if absorbed.is_err() {
            *slot = Slot::over_budget(&graph);
            return AnnBuildStep::OverBudget;
        }
        if done {
            *slot = Slot::Ready(graph);
            return AnnBuildStep::Ready;
        }
        if let Slot::Building { after, .. } = &mut *slot {
            *after = (*after).max(last);
        }
        AnnBuildStep::Building {
            rows: u32::try_from(visited).unwrap_or(u32::MAX),
        }
    }

    /// Insert vectors a committed write produced into a building or ready
    /// index on the calling thread, skipping ids it holds.
    pub fn admit<'v>(
        &self,
        rows: impl IntoIterator<Item = (MemoryId, &'v [f32; VECTOR_DIM]), IntoIter: Clone>,
    ) {
        let Some(graph) = self.slot.lock().graph().cloned() else {
            return;
        };
        if graph.insert(rows, NonZeroUsize::MIN).is_err() {
            self.drop_over_budget(&graph);
        }
    }

    /// Tombstone retired memories the index holds; a building index also
    /// refuses to insert them later.
    pub fn retire(&self, ids: &[MemoryId]) {
        if ids.is_empty() {
            return;
        }
        let Some(graph) = self.slot.lock().graph().cloned() else {
            return;
        };
        if graph.retire(ids).is_err() {
            self.drop_over_budget(&graph);
        }
    }

    /// Drop the index; a later plan asks for a new one.
    pub fn invalidate(&self) {
        let discarded = std::mem::replace(&mut *self.slot.lock(), Slot::Absent);
        drop(discarded);
    }

    /// Budget bytes the index holds now.
    pub fn bytes(&self) -> u64 {
        self.slot.lock().graph().map_or(0, |graph| graph.bytes())
    }

    fn drop_over_budget(&self, graph: &Arc<AnnGraph>) {
        let discarded = {
            let mut slot = self.slot.lock();
            if !slot.holds(graph) {
                return;
            }
            std::mem::replace(&mut *slot, Slot::over_budget(graph))
        };
        drop(discarded);
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;
    use std::sync::Arc;

    use brain_core::bounds::SlotStoreBounds;
    use brain_core::{MemoryId, VECTOR_DIM};
    use brain_index::IndexParams;
    use proptest::prelude::*;

    use super::super::fixture::*;
    use super::super::{ResidentSpaceVectors, ViewBudget};
    use super::*;
    use crate::query::{IndexRequest, VectorAccess, VectorAccessStats, VectorCosts, VectorPath};

    /// The narrowest accepted graph, so debug builds insert quickly.
    fn narrow() -> IndexParams {
        IndexParams {
            m: 4,
            ef_construction: 50,
            ..IndexParams::default()
        }
    }

    fn node_bytes() -> u64 {
        ann_bytes_per_node(narrow())
    }

    fn ann_of(g: &Generation) -> MemoryAnn {
        MemoryAnn::new(g.identity, narrow()).unwrap()
    }

    /// A budget no test generation fills.
    fn ample() -> Arc<VectorBudget> {
        VectorBudget::new(u64::MAX)
    }

    /// Run build steps until the build leaves `Building`.
    fn build(g: &Generation, ann: &MemoryAnn) -> Vec<AnnBuildStep> {
        let mut steps = Vec::new();
        loop {
            let step = g.snapshot(|s| ann.build_step(s)).unwrap();
            steps.push(step);
            if !matches!(step, AnnBuildStep::Building { .. }) {
                return steps;
            }
        }
    }

    /// Want the index over `rows` rows and start its build.
    fn start(ann: &MemoryAnn, budget: &Arc<VectorBudget>, rows: u64) {
        ann.want(rows);
        assert_eq!(ann.begin_build(budget), AnnBuildStart::Started);
    }

    fn graph(ann: &MemoryAnn) -> Arc<AnnGraph> {
        ann.pin().graph().cloned().expect("index is ready")
    }

    fn ef(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n.max(1)).unwrap()
    }

    #[test]
    fn a_built_index_holds_every_active_vector_of_the_generation() {
        let g = Generation::new(1);
        let rows = WARM_ROWS_PER_STEP as u64 + 8;
        let memories: Vec<_> = (1..=rows)
            .map(|slot| {
                let mut m = Memory::new(slot, random(slot));
                if slot % 11 == 0 {
                    m.vector = None;
                }
                m
            })
            .collect();
        g.add(&memories);
        for slot in (1..=rows).filter(|slot| slot % 7 == 0) {
            g.forget(slot);
        }
        let ann = ann_of(&g);
        let budget = ample();
        assert_eq!(ann.pin().state(), AnnState::Absent);
        start(&ann, &budget, rows);
        assert_eq!(ann.pin().state(), AnnState::Building);

        assert_eq!(
            build(&g, &ann),
            [
                AnnBuildStep::Building {
                    rows: WARM_ROWS_PER_STEP as u32
                },
                AnnBuildStep::Ready
            ]
        );
        let live: Vec<_> = (1..=rows)
            .filter(|slot| slot % 7 != 0 && slot % 11 != 0)
            .collect();
        let graph = graph(&ann);
        for slot in 1..=rows {
            assert_eq!(graph.holds_live(id(slot)), live.contains(&slot), "{slot}");
        }
        assert_eq!(
            ann.pin().state(),
            AnnState::Ready {
                nodes: live.len() as u64,
                tombstoned: 0
            }
        );
        assert_eq!(budget.reserved(), live.len() as u64 * node_bytes());
        assert_eq!(ann.bytes(), budget.reserved());
    }

    #[test]
    fn retired_memories_are_tombstoned_in_the_index() {
        let g = Generation::new(1);
        g.add(
            &(1..=6)
                .map(|lane| Memory::new(lane, axis(lane as usize)))
                .collect::<Vec<_>>(),
        );
        let v = ResidentSpaceVectors::new(g.identity, SlotStoreBounds::default());
        let budget = ample();
        start(v.memory_ann(), &budget, 6);
        assert_eq!(build(&g, v.memory_ann()), [AnnBuildStep::Ready]);

        let change = v.begin_memory_change();
        g.forget(2);
        change.finish(std::iter::once(id(2)), false);

        assert_eq!(
            v.memory_ann().pin().state(),
            AnnState::Ready {
                nodes: 6,
                tombstoned: 1
            }
        );
        let probed = graph(v.memory_ann()).probe(&axis(2), ef(6));
        assert!(!probed.contains(&id(2)));
        assert_eq!(probed.len(), 5);
        assert_eq!(v.footprint().memory_ann_bytes() as u64, budget.reserved());
    }

    #[test]
    fn an_invalidated_index_is_dropped_and_rebuilt_on_demand() {
        let g = Generation::new(1);
        g.add(
            &(1..=4)
                .map(|lane| Memory::new(lane, axis(lane as usize)))
                .collect::<Vec<_>>(),
        );
        let v = ResidentSpaceVectors::new(g.identity, SlotStoreBounds::default());
        let budget = ample();
        start(v.memory_ann(), &budget, 4);
        assert_eq!(build(&g, v.memory_ann()), [AnnBuildStep::Ready]);
        assert!(budget.reserved() > 0);

        let change = v.begin_memory_change();
        change.finish(std::iter::empty(), true);

        assert_eq!(v.memory_ann().pin().state(), AnnState::Absent);
        assert_eq!(budget.reserved(), 0);
        assert_eq!(build(&g, v.memory_ann()), [AnnBuildStep::Idle]);
        assert_eq!(
            v.memory_ann().begin_build(&budget),
            AnnBuildStart::NotWanted
        );

        start(v.memory_ann(), &budget, 4);
        assert_eq!(build(&g, v.memory_ann()), [AnnBuildStep::Ready]);
        assert_eq!(
            v.memory_ann().pin().state(),
            AnnState::Ready {
                nodes: 4,
                tombstoned: 0
            }
        );
    }

    #[test]
    fn an_abandoned_memory_change_drops_the_index() {
        let g = Generation::new(1);
        g.add(&[Memory::new(1, axis(1))]);
        let v = ResidentSpaceVectors::new(g.identity, SlotStoreBounds::default());
        let budget = ample();
        start(v.memory_ann(), &budget, 1);
        assert_eq!(build(&g, v.memory_ann()), [AnnBuildStep::Ready]);

        drop(v.begin_memory_change());

        assert_eq!(v.memory_ann().pin().state(), AnnState::Absent);
        assert_eq!(budget.reserved(), 0);
    }

    /// The plan saw three rows; two more committed before the build read them.
    #[test]
    fn an_index_that_outgrows_the_rows_it_was_admitted_for_is_dropped_and_releases_its_bytes() {
        let g = Generation::new(1);
        g.add(
            &(1..=5)
                .map(|lane| Memory::new(lane, axis(lane as usize)))
                .collect::<Vec<_>>(),
        );
        let ann = ann_of(&g);
        let budget = VectorBudget::new(3 * node_bytes());
        start(&ann, &budget, 3);

        assert_eq!(build(&g, &ann), [AnnBuildStep::OverBudget]);
        assert_eq!(ann.pin().state(), AnnState::OverBudget);
        assert!(ann.pin().graph().is_none());
        assert_eq!(budget.reserved(), 0);
        ann.want(3);
        assert_eq!(ann.begin_build(&budget), AnnBuildStart::NotWanted);
        assert_eq!(ann.pin().state(), AnnState::OverBudget);
    }

    #[test]
    fn an_index_whose_rows_cannot_fit_is_refused_before_any_build_work() {
        // A finished index of two nodes sits in a budget of three; the space wants five.
        let other = Generation::new(1);
        other.add(&[Memory::new(1, axis(1)), Memory::new(2, axis(2))]);
        let g = Generation::new(2);
        g.add(
            &(1..=5)
                .map(|lane| Memory::new(lane, axis(lane as usize)))
                .collect::<Vec<_>>(),
        );
        let budget = VectorBudget::new(3 * node_bytes());
        let other_ann = ann_of(&other);
        start(&other_ann, &budget, 2);
        assert_eq!(build(&other, &other_ann), [AnnBuildStep::Ready]);
        let ann = ann_of(&g);

        ann.want(5);
        let AnnBuildStart::Refused(refusal) = ann.begin_build(&budget) else {
            panic!("five nodes cannot fit a budget of three");
        };
        assert_eq!(refusal.rows(), 5);
        assert_eq!(refusal.needed(), 5 * node_bytes());
        assert_eq!(refusal.available(), 3 * node_bytes());
        assert_eq!(ann.pin().state(), AnnState::Refused(refusal));
        // No graph was made, no node reserved and nothing evicted for it.
        assert!(ann.pin().graph().is_none());
        assert_eq!(budget.eviction_attempts.load(Ordering::Relaxed), 0);
        assert_eq!(budget.reserved(), 2 * node_bytes());
        assert!(matches!(
            other_ann.pin().state(),
            AnnState::Ready { nodes: 2, .. }
        ));
        assert_eq!(build(&g, &ann), [AnnBuildStep::Idle]);
        ann.want(5);
        assert_eq!(ann.begin_build(&budget), AnnBuildStart::NotWanted);

        // The plan over the refused index stays exact and carries the refusal.
        let plan = VectorAccess::plan(
            5,
            &VectorAccessStats::new(
                ann.pin().state(),
                VectorCosts::new(
                    Some(Duration::from_secs(1)),
                    None,
                    Some(Duration::from_millis(1)),
                ),
                Duration::from_secs(1),
                NonZeroUsize::new(narrow().ef_search).unwrap(),
            ),
            NonZeroUsize::MIN,
        );
        assert!(!plan.ann_wanted());
        assert_eq!(plan.index_request(), IndexRequest::Refused(refusal));
    }

    #[test]
    fn a_refused_index_is_built_once_its_rows_fit() {
        let g = Generation::new(1);
        g.add(
            &(1..=5)
                .map(|lane| Memory::new(lane, axis(lane as usize)))
                .collect::<Vec<_>>(),
        );
        let budget = VectorBudget::new(3 * node_bytes());
        let ann = ann_of(&g);
        ann.want(5);
        assert!(matches!(
            ann.begin_build(&budget),
            AnnBuildStart::Refused(_)
        ));

        // Two memories are forgotten: the three left fit.
        g.forget(4);
        g.forget(5);
        ann.want(3);
        assert_eq!(ann.begin_build(&budget), AnnBuildStart::Started);
        assert_eq!(build(&g, &ann), [AnnBuildStep::Ready]);
        assert_eq!(ann.pin().state().live_nodes(), 3);
    }

    #[test]
    fn a_refused_index_is_built_once_pinned_bytes_release_room() {
        let g = Generation::new(1);
        g.add(
            &(1..=3)
                .map(|lane| Memory::new(lane, axis(lane as usize)))
                .collect::<Vec<_>>(),
        );
        let budget = VectorBudget::new(4 * node_bytes());
        let pinned = budget.pin(2 * node_bytes()).unwrap();
        let ann = ann_of(&g);
        ann.want(3);
        let AnnBuildStart::Refused(refusal) = ann.begin_build(&budget) else {
            panic!("three nodes cannot fit the two left unpinned");
        };
        assert!(!refusal.fits(3));

        drop(pinned);
        let AnnState::Refused(now) = ann.pin().state() else {
            panic!("the index stays refused until it is wanted again");
        };
        assert!(now.fits(3));
        ann.want(3);
        assert_eq!(ann.begin_build(&budget), AnnBuildStart::Started);
        assert_eq!(build(&g, &ann), [AnnBuildStep::Ready]);
    }

    /// A shard's index memory goes to the index in use: a build past the budget evicts a
    /// finished index last probed before it began, and the evicted one is built again on its
    /// next want once bytes free.
    #[test]
    fn a_build_past_the_budget_evicts_the_coldest_finished_index() {
        let cold = Generation::new(1);
        cold.add(
            &(1..=3)
                .map(|lane| Memory::new(lane, axis(lane as usize)))
                .collect::<Vec<_>>(),
        );
        let hot = Generation::new(2);
        hot.add(
            &(1..=3)
                .map(|lane| Memory::new(lane, axis(lane as usize)))
                .collect::<Vec<_>>(),
        );
        let budget = VectorBudget::new(4 * node_bytes());
        let cold_ann = ann_of(&cold);
        start(&cold_ann, &budget, 3);
        assert_eq!(build(&cold, &cold_ann), [AnnBuildStep::Ready]);
        assert_eq!(budget.reserved(), 3 * node_bytes());

        let hot_ann = ann_of(&hot);
        start(&hot_ann, &budget, 3);
        assert_eq!(build(&hot, &hot_ann), [AnnBuildStep::Ready]);

        assert_eq!(budget.reserved(), 3 * node_bytes());
        assert_eq!(cold_ann.pin().state(), AnnState::Absent);
        assert!(matches!(
            hot_ann.pin().state(),
            AnnState::Ready { nodes: 3, .. }
        ));
        cold_ann.want(3);
        assert_eq!(cold_ann.pin().state(), AnnState::Building);
    }

    #[test]
    fn an_overfull_step_requests_eviction_once_and_keeps_the_warmer_graph_when_it_fits() {
        // A single step can demand one node more than both finished graphs hold.
        let rows = (WARM_ROWS_PER_STEP as u64 - 1) / 2;
        for incoming in [rows, 2 * rows + 1] {
            let budget = VectorBudget::new(2 * rows * node_bytes());
            // Register the warmer graph first so registration order cannot choose eviction.
            let warm = MemoryAnn::new(identity(1), narrow()).unwrap();
            let cold = MemoryAnn::new(identity(2), narrow()).unwrap();
            let target = MemoryAnn::new(identity(3), narrow()).unwrap();
            let batch: Vec<_> = (1..=incoming.max(rows))
                .map(|slot| (id(slot), axis(1)))
                .collect();
            let step = |ann: &MemoryAnn, count: u64| {
                let graph = ann.slot.lock().graph().cloned().unwrap();
                let result = ann.absorb(
                    AnnStepRows {
                        graph: Arc::clone(&graph),
                        rows: batch[..count as usize].to_vec(),
                        last: Some(id(count)),
                        done: true,
                        visited: count as usize,
                    },
                    NonZeroUsize::MIN,
                );
                (result, graph.nodes())
            };
            start(&warm, &budget, rows);
            assert_eq!(step(&warm, rows), (AnnBuildStep::Ready, rows));
            start(&cold, &budget, rows);
            assert_eq!(step(&cold, rows), (AnnBuildStep::Ready, rows));
            graph(&warm).probe(&axis(1), ef(1));
            assert_eq!(budget.reserved(), budget.capacity());

            // The plan admitted the rows it saw; the step brings more.
            start(&target, &budget, rows);
            assert_eq!(budget.eviction_attempts.load(Ordering::Relaxed), 0);
            let (result, inserted) = step(&target, incoming);
            assert_eq!(budget.eviction_attempts.load(Ordering::Relaxed), 1);
            assert_eq!(cold.pin().state(), AnnState::Absent);
            if incoming == rows {
                assert_eq!(result, AnnBuildStep::Ready);
                assert_eq!(inserted, incoming);
                assert_eq!(warm.pin().state().live_nodes(), rows);
                assert_eq!(target.pin().state().live_nodes(), rows);
                assert_eq!(budget.reserved(), budget.capacity());
            } else {
                assert_eq!(result, AnnBuildStep::OverBudget);
                // Every node of a step is reserved before any is inserted, so a step the
                // budget cannot hold inserts none.
                assert_eq!(inserted, 0);
                assert_eq!(warm.pin().state(), AnnState::Absent);
                assert_eq!(target.pin().state(), AnnState::OverBudget);
                assert_eq!(budget.reserved(), 0);
            }
        }
    }

    /// An index refused for budget is wanted again once other indexes release bytes.
    #[test]
    fn an_index_refused_for_budget_is_rebuilt_once_bytes_free() {
        let other = Generation::new(1);
        other.add(
            &(1..=2)
                .map(|lane| Memory::new(lane, axis(lane as usize)))
                .collect::<Vec<_>>(),
        );
        let g = Generation::new(2);
        g.add(
            &(1..=3)
                .map(|lane| Memory::new(lane, axis(lane as usize)))
                .collect::<Vec<_>>(),
        );
        let budget = VectorBudget::new(4 * node_bytes());
        let other_ann = ann_of(&other);
        start(&other_ann, &budget, 2);
        assert_eq!(build(&other, &other_ann), [AnnBuildStep::Ready]);
        // The finished index is probed after the refused build began, so it is not evicted.
        let ann = ann_of(&g);
        start(&ann, &budget, 3);
        let _probed = graph(&other_ann).probe(&axis(1), ef(1));
        assert_eq!(build(&g, &ann), [AnnBuildStep::OverBudget]);
        ann.want(3);
        assert_eq!(ann.pin().state(), AnnState::OverBudget);

        other_ann.invalidate();
        assert_eq!(budget.reserved(), 0);
        ann.want(3);
        assert_eq!(ann.begin_build(&budget), AnnBuildStart::Started);
        assert_eq!(build(&g, &ann), [AnnBuildStep::Ready]);
    }

    #[test]
    fn an_admission_past_the_budget_drops_a_ready_index() {
        let g = Generation::new(1);
        g.add(&[Memory::new(1, axis(1))]);
        let ann = ann_of(&g);
        let budget = VectorBudget::new(2 * node_bytes());
        start(&ann, &budget, 1);
        assert_eq!(build(&g, &ann), [AnnBuildStep::Ready]);

        ann.admit([(id(2), &axis(2))]);
        assert_eq!(budget.reserved(), 2 * node_bytes());
        ann.admit([(id(3), &axis(3))]);

        assert_eq!(ann.pin().state(), AnnState::OverBudget);
        assert_eq!(budget.reserved(), 0);
    }

    /// A node holds its eight-bit code (`VECTOR_DIM` level bytes, the grid length, the
    /// estimator scale and the record tag, padded to the record's 8-byte alignment), its
    /// interval half-width and its `2·m` neighbour entries, never its `f32` vector: 1,556 bytes
    /// at the default `m` 16, against 4,608 bytes when it held the vector.
    #[test]
    fn a_memory_index_node_charges_its_code_and_neighbour_list_not_its_vector() {
        let params = IndexParams::default();
        let code = (VECTOR_DIM as u64 + 4 + 4 + 8).next_multiple_of(8) + 4;
        assert_eq!(ann_bytes_per_node(params), code + 2 * params.m as u64 * 16);
        assert_eq!(ann_bytes_per_node(params), 1_556);
        assert!(ann_bytes_per_node(params) * 2 < (VECTOR_DIM * 4) as u64 + 2 * 16 * 16);
    }

    /// The plan expects the rows a probe re-scores: the beam before the index's first probe,
    /// the beam scaled by the rows its probes re-scored per asked candidate after. On a set whose
    /// clusters of near-duplicates hold more than twice the beam, either expectation is within a
    /// factor of two of every probe's measured rows.
    #[test]
    fn the_planned_probe_expects_within_a_factor_of_two_the_rows_its_probes_rescore() {
        let unit = |v: [f32; VECTOR_DIM]| {
            let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
            v.map(|x| x / norm)
        };
        let centers: Vec<_> = (0..5).map(|c| unit(random(0xC0FF_EE00 + c))).collect();
        // A unit centre plus noise of length 0.5.
        let near = |center: usize, seed: u64| {
            let mut v = centers[center];
            v.iter_mut()
                .zip(unit(random(seed)))
                .for_each(|(x, noise)| *x += 0.5 * noise);
            v
        };
        // Half the rows crowd five clusters of 180.
        let rows = 1_800_u64;
        let g = Generation::new(1);
        g.add(
            &(1..=rows)
                .map(|slot| {
                    let vector = if slot % 2 == 0 {
                        near((slot / 2 % 5) as usize, slot)
                    } else {
                        random(slot)
                    };
                    Memory::new(slot, vector)
                })
                .collect::<Vec<_>>(),
        );
        let ann = ann_of(&g);
        start(&ann, &ample(), rows);
        assert_eq!(build(&g, &ann).last(), Some(&AnnBuildStep::Ready));

        let beam = NonZeroUsize::new(narrow().ef_search).unwrap();
        let planned = |ann: &MemoryAnn| {
            let stats = VectorAccessStats::new(
                ann.pin().state(),
                VectorCosts::new(Some(Duration::from_micros(1)), None, None),
                Duration::from_secs(10),
                beam,
            )
            .with_rescore_depth(ann.rescore_depth());
            let plan = VectorAccess::plan(rows, &stats, NonZeroUsize::MIN);
            assert_eq!(plan.path(), VectorPath::Ann { ef: beam });
            plan.rescore_rows().unwrap()
        };
        let before = planned(&ann);
        assert_eq!(before, beam.get() as u64);

        let graph = graph(&ann);
        let measured: Vec<u64> = (0..12_u64)
            .map(|q| graph.probe(&near((q % 5) as usize, 0xFEED + q), beam).len() as u64)
            .collect();
        let after = planned(&ann);
        for rows in measured {
            for expected in [before, after] {
                assert!(
                    rows <= 2 * expected && expected <= 2 * rows,
                    "planned {expected} rows, a probe re-scored {rows}"
                );
            }
        }
    }

    /// When a generated memory is retired relative to the index's build.
    #[derive(Clone, Copy, Debug)]
    enum Retire {
        Never,
        /// Before the build starts: the build reads the row inactive.
        BeforeBuild,
        /// While a build step holds a snapshot that still shows it active.
        DuringBuild,
        /// After the index is ready.
        AfterReady,
    }

    fn retire_strategy() -> impl Strategy<Value = Retire> {
        prop_oneof![
            Just(Retire::Never),
            Just(Retire::BeforeBuild),
            Just(Retire::DuringBuild),
            Just(Retire::AfterReady),
        ]
    }

    fn forget_through(v: &ResidentSpaceVectors, g: &Generation, slots: &[u64]) {
        if slots.is_empty() {
            return;
        }
        let change = v.begin_memory_change();
        for slot in slots {
            g.forget(*slot);
        }
        change.finish(slots.iter().map(|slot| id(*slot)), false);
    }

    fn slots_of(plan: &[(u64, Retire)], when: fn(Retire) -> bool) -> Vec<u64> {
        plan.iter()
            .filter(|(_, retire)| when(*retire))
            .map(|(slot, _)| *slot)
            .collect()
    }

    proptest! {
        // Each case opens a store on disk and builds a graph; this many
        // generated generations cover every retirement order.
        #![proptest_config(ProptestConfig::with_cases(32))]

        #[test]
        fn a_retired_memory_is_never_probed(
            plan in prop::collection::vec(retire_strategy(), 1..24),
            seed in any::<u64>(),
        ) {
            let plan: Vec<(u64, Retire)> =
                plan.into_iter().enumerate().map(|(i, r)| (i as u64 + 1, r)).collect();
            let vector = |slot: u64| random(seed ^ slot.wrapping_mul(0x9E37_79B9));
            let g = Generation::new(1);
            g.add(&plan.iter().map(|(slot, _)| Memory::new(*slot, vector(*slot))).collect::<Vec<_>>());
            let v = ResidentSpaceVectors::new(g.identity, SlotStoreBounds::default());
            let budget = ample();

            v.memory_ann().want(plan.len() as u64);
            forget_through(&v, &g, &slots_of(&plan, |r| matches!(r, Retire::BeforeBuild)));
            prop_assert_eq!(v.memory_ann().begin_build(&budget), AnnBuildStart::Started);
            let during = slots_of(&plan, |r| matches!(r, Retire::DuringBuild));
            let step = g.snapshot(|stale| {
                forget_through(&v, &g, &during);
                v.memory_ann().build_step(stale).unwrap()
            });
            prop_assert_eq!(step, AnnBuildStep::Ready);
            forget_through(&v, &g, &slots_of(&plan, |r| matches!(r, Retire::AfterReady)));

            let graph = graph(v.memory_ann());
            for (slot, _) in &plan {
                let probed = graph.probe(&vector(*slot), ef(plan.len()));
                for (retired, retire) in &plan {
                    if !matches!(retire, Retire::Never) {
                        prop_assert!(!probed.contains(&id(*retired)), "{retired} probed");
                    }
                }
            }
            let state = v.memory_ann().pin().state();
            let never = slots_of(&plan, |r| matches!(r, Retire::Never)).len() as u64;
            prop_assert_eq!(state.live_nodes(), never);
        }

        #[test]
        fn the_index_stays_within_its_budget_and_releases_it_when_dropped(
            rows in 1u64..16,
            fit in 0u64..20,
            spare in 0u64..4096,
        ) {
            let g = Generation::new(1);
            g.add(&(1..=rows).map(|slot| Memory::new(slot, random(slot))).collect::<Vec<_>>());
            let budget = VectorBudget::new(fit * node_bytes() + spare % node_bytes());
            let ann = ann_of(&g);
            ann.want(rows);
            let started = ann.begin_build(&budget);
            let steps = build(&g, &ann);
            prop_assert!(budget.reserved() <= budget.capacity());
            prop_assert_eq!(budget.reserved(), ann.bytes());
            if rows <= fit {
                prop_assert_eq!(started, AnnBuildStart::Started);
                prop_assert_eq!(steps, vec![AnnBuildStep::Ready]);
                prop_assert_eq!(budget.reserved(), rows * node_bytes());
                let pinned = ann.pin();
                ann.invalidate();
                prop_assert_eq!(budget.reserved(), rows * node_bytes());
                drop(pinned);
            } else {
                prop_assert!(matches!(started, AnnBuildStart::Refused(refusal) if refusal.rows() == rows));
                prop_assert_eq!(steps, vec![AnnBuildStep::Idle]);
                prop_assert!(matches!(ann.pin().state(), AnnState::Refused(_)));
            }
            prop_assert_eq!(budget.reserved(), 0);

            let again = ann_of(&g);
            again.want(rows);
            again.begin_build(&budget);
            build(&g, &again);
            drop(again);
            prop_assert_eq!(budget.reserved(), 0);
        }

        #[test]
        fn adds_and_removes_keep_the_index_to_the_live_rows(
            initial in 0u64..12,
            ops in prop::collection::vec((any::<bool>(), any::<u8>()), 0..24),
        ) {
            let g = Generation::new(1);
            g.add(&(1..=initial).map(|slot| Memory::new(slot, random(slot))).collect::<Vec<_>>());
            let v = ResidentSpaceVectors::new(g.identity, SlotStoreBounds::default());
            let budget = ample();
            start(v.memory_ann(), &budget, initial);
            prop_assert_eq!(build(&g, v.memory_ann()), vec![AnnBuildStep::Ready]);

            let mut live: std::collections::BTreeSet<u64> = (1..=initial).collect();
            let mut next = initial + 1;
            for (add, pick) in ops {
                if add || live.is_empty() {
                    let memory = Memory::new(next, random(next));
                    g.add(&[memory]);
                    v.memory_ann().admit([(id(next), &memory.vector.unwrap())]);
                    live.insert(next);
                    next += 1;
                } else {
                    let slot = *live.iter().nth(usize::from(pick) % live.len()).unwrap();
                    forget_through(&v, &g, &[slot]);
                    live.remove(&slot);
                }
            }

            let graph = graph(v.memory_ann());
            for slot in 1..next {
                prop_assert_eq!(graph.holds_live(id(slot)), live.contains(&slot));
            }
            prop_assert_eq!(v.memory_ann().pin().state().live_nodes(), live.len() as u64);
            let probed: std::collections::BTreeSet<MemoryId> = (1..next)
                .flat_map(|slot| graph.probe(&random(slot), ef(next as usize)))
                .collect();
            prop_assert!(probed.iter().all(|probed| live.iter().any(|slot| id(*slot) == *probed)));
        }
    }
}
