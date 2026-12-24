//! The approximate nearest-neighbour index over the memory vectors of one
//! resident space generation.
//!
//! The index exists on demand: a plan that wants it moves it from `Absent` to
//! `Wanted`, one builder moves it to `Building` and inserts the generation's
//! active vectors in steps of [`WARM_ROWS_PER_STEP`] rows, and the last step
//! leaves it `Ready`. Committed writes admit their vectors into a building or
//! ready index; retired memories are tombstoned and a probe never returns a
//! tombstoned node. An invalidation (a restore or a subject erase) drops the
//! index, so no plaintext of an erased subject stays resident.
//!
//! Every node reserves [`ann_bytes_per_node`] bytes of the shard's
//! [`AnnBudget`]. A step that runs out of room requests eviction once for
//! its remaining nodes. Finished indexes last probed before the index began
//! are evicted least recently probed first and read as `Absent` afterwards.
//! If the step cannot finish, the index moves to `OverBudget` and is dropped.
//! A later want rebuilds it once other indexes release bytes. A dropped graph releases every
//! byte it reserved. Plaintext
//! vectors live only in memory and are never persisted; after a restart the
//! generation starts `Absent`.
//!
//! The index can only miss a memory, never vouch for one: callers re-read and
//! re-score every probed id from their own snapshot.

use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap};
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Weak};
use std::time::Instant;

use brain_core::{MemoryId, VECTOR_DIM};
use brain_index::{HnswError, HnswIndex, IndexParams, IndexParamsError};
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_storage::SpaceIdentity;
use parking_lot::{Mutex, RwLock};
use redb::ReadableTable;

use super::{SpaceVectorSnapshot, SpaceVectorsError, WARM_ROWS_PER_STEP};
use crate::query::AnnState;

/// Bytes one index node keeps resident: its full-precision vector
/// (`VECTOR_DIM` `f32` lanes) plus its layer-0 neighbour list of `2·m`
/// entries, each an id, a distance and the pointer that holds them, rounded
/// to 16 bytes. Upper layers hold a geometrically shrinking share of nodes
/// and are covered by that rounding.
#[must_use]
pub fn ann_bytes_per_node(params: IndexParams) -> u64 {
    let vector = (VECTOR_DIM * std::mem::size_of::<f32>()) as u64;
    let neighbours = 2 * params.m as u64 * NEIGHBOUR_ENTRY_BYTES;
    vector + neighbours
}

/// One layer-0 neighbour entry: a 4-byte internal id, a 4-byte distance and
/// an 8-byte pointer to the shared neighbour record.
const NEIGHBOUR_ENTRY_BYTES: u64 = 16;

/// Bytes one withheld id costs: a B-tree node keeps at least half its key
/// slots filled, so each key costs at most twice its size.
const WITHHELD_ID_BYTES: u64 = 2 * std::mem::size_of::<MemoryId>() as u64;

/// The bytes a shard's memory indexes may keep resident, shared by every
/// generation the shard holds.
#[derive(Debug)]
pub struct AnnBudget {
    capacity: u64,
    reserved: AtomicU64,
    /// The clock graphs stamp their creation and last probe against.
    epoch: Instant,
    /// Every graph built against this budget that may still hold bytes.
    graphs: Mutex<Vec<Weak<AnnGraph>>>,
    #[cfg(test)]
    eviction_attempts: AtomicU64,
}

impl AnnBudget {
    /// A budget of `bytes`, the shard's share of the machine's index memory.
    #[must_use]
    pub fn new(bytes: u64) -> Arc<Self> {
        Arc::new(Self {
            capacity: bytes,
            reserved: AtomicU64::new(0),
            epoch: Instant::now(),
            graphs: Mutex::new(Vec::new()),
            #[cfg(test)]
            eviction_attempts: AtomicU64::new(0),
        })
    }

    fn now(&self) -> u64 {
        u64::try_from(self.epoch.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    fn register(&self, graph: &Arc<AnnGraph>) {
        let mut graphs = self.graphs.lock();
        graphs.retain(|held| held.strong_count() > 0);
        graphs.push(Arc::downgrade(graph));
    }

    fn fits(&self, bytes: u64) -> bool {
        self.reserved()
            .checked_add(bytes)
            .is_some_and(|next| next <= self.capacity)
    }

    /// Free room for `bytes` by evicting eligible finished graphs least recently probed
    /// first. Pinned graphs and graphs with a held lock are passed over. Work is
    /// O(k + e·log k) for k registered graphs and e eviction candidates examined.
    fn make_room(&self, bytes: u64, before: u64) {
        #[cfg(test)]
        self.eviction_attempts.fetch_add(1, Ordering::Relaxed);
        if self.fits(bytes) {
            return;
        }
        let mut cold: Vec<_> = {
            let mut graphs = self.graphs.lock();
            graphs.retain(|held| held.strong_count() > 0);
            graphs
                .iter()
                .filter_map(Weak::upgrade)
                .filter_map(|graph| {
                    let last_used = graph.last_used();
                    (!graph.evicted() && last_used < before).then_some((last_used, Some(graph)))
                })
                .collect()
        };
        let mut oldest = BinaryHeap::from(
            cold.iter()
                .enumerate()
                .map(|(idx, (last_used, _))| Reverse((*last_used, idx)))
                .collect::<Vec<_>>(),
        );
        while !self.fits(bytes) {
            let Some(Reverse((_, idx))) = oldest.pop() else {
                break;
            };
            let graph = cold[idx].1.take().expect("each candidate is popped once");
            // Only the slot and this attempt hold an unpinned graph.
            if Arc::strong_count(&graph) <= 2 {
                graph.evict();
            }
        }
    }

    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    /// Bytes the live indexes hold reserved now.
    pub fn reserved(&self) -> u64 {
        self.reserved.load(Ordering::Acquire)
    }

    /// Reserve `bytes`; `false`, reserving nothing, when they do not fit.
    fn try_reserve(&self, bytes: u64) -> bool {
        self.reserved
            .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                held.checked_add(bytes)
                    .filter(|&next| next <= self.capacity)
            })
            .is_ok()
    }

    fn release(&self, bytes: u64) {
        self.reserved.fetch_sub(bytes, Ordering::AcqRel);
    }
}

/// The bytes one graph holds of a budget; released when the graph drops.
#[derive(Debug)]
struct Reservation {
    budget: Arc<AnnBudget>,
    bytes: AtomicU64,
}

impl Reservation {
    fn new(budget: &Arc<AnnBudget>) -> Self {
        Self {
            budget: Arc::clone(budget),
            bytes: AtomicU64::new(0),
        }
    }

    fn grow(&self, bytes: u64) -> bool {
        if !self.budget.try_reserve(bytes) {
            return false;
        }
        self.bytes.fetch_add(bytes, Ordering::AcqRel);
        true
    }

    fn shrink(&self, bytes: u64) {
        self.bytes.fetch_sub(bytes, Ordering::AcqRel);
        self.budget.release(bytes);
    }

    fn release_all(&self) {
        let bytes = self.bytes.swap(0, Ordering::AcqRel);
        self.budget.release(bytes);
    }

    fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Acquire)
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        self.budget.release(*self.bytes.get_mut());
    }
}

/// The budget refused an insert; the index must be dropped.
#[derive(Debug)]
struct OverBudget;

struct GraphState {
    index: HnswIndex,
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

/// One HNSW graph over a generation's memory vectors and the budget bytes its
/// nodes hold.
pub struct AnnGraph {
    state: RwLock<GraphState>,
    reservation: Reservation,
    params: IndexParams,
    bytes_per_node: u64,
    nodes: AtomicU64,
    tombstoned: AtomicU64,
    /// Budget clock at creation and at the last probe.
    created: u64,
    last_used: AtomicU64,
    /// The budget evicted the graph: it holds no node and no byte.
    evicted: AtomicBool,
}

impl AnnGraph {
    fn new(params: IndexParams, budget: &Arc<AnnBudget>) -> Result<Self, HnswError> {
        let index = HnswIndex::new(params)?;
        let created = budget.now();
        Ok(Self {
            state: RwLock::new(GraphState {
                index,
                withheld: Some(BTreeSet::new()),
            }),
            reservation: Reservation::new(budget),
            params,
            bytes_per_node: ann_bytes_per_node(params),
            nodes: AtomicU64::new(0),
            tombstoned: AtomicU64::new(0),
            created,
            last_used: AtomicU64::new(created),
            evicted: AtomicBool::new(false),
        })
    }

    fn last_used(&self) -> u64 {
        self.last_used.load(Ordering::Acquire)
    }

    fn evicted(&self) -> bool {
        self.evicted.load(Ordering::Acquire)
    }

    /// Free a finished graph's nodes and bytes now; a building graph, or one whose lock is
    /// held, is left alone.
    fn evict(&self) {
        let Some(mut state) = self.state.try_write() else {
            return;
        };
        if state.withheld.is_some() || self.evicted() {
            return;
        }
        state.index = HnswIndex::new(self.params).expect("parameters were validated");
        self.evicted.store(true, Ordering::Release);
        self.nodes.store(0, Ordering::Release);
        self.tombstoned.store(0, Ordering::Release);
        drop(state);
        self.reservation.release_all();
    }

    /// The ids of up to `ef` nodes nearest to `query`, nearest first;
    /// tombstoned nodes are never returned.
    pub fn probe(&self, query: &[f32; VECTOR_DIM], ef: NonZeroUsize) -> Vec<MemoryId> {
        self.last_used
            .fetch_max(self.reservation.budget.now(), Ordering::AcqRel);
        let state = self.state.read();
        state
            .index
            .search(query, ef.get(), Some(ef.get()), |_| true)
            .into_iter()
            .map(|(id, _)| id)
            .collect()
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

    /// Insert scorable vectors the graph neither holds nor withholds. A step
    /// requests eviction at most once for its remaining insert candidates.
    fn insert<'v>(
        &self,
        rows: impl IntoIterator<Item = (MemoryId, &'v [f32; VECTOR_DIM]), IntoIter: Clone>,
    ) -> Result<(), OverBudget> {
        let mut state = self.state.write();
        if self.evicted() {
            return Ok(());
        }
        let mut rows = rows.into_iter();
        let mut requested_eviction = false;
        while let Some((id, vector)) = rows.next() {
            if !state.can_insert(id, vector) {
                continue;
            }
            if !self.reservation.grow(self.bytes_per_node) {
                if !requested_eviction {
                    requested_eviction = true;
                    let remaining = rows
                        .clone()
                        .filter(|&(id, vector)| state.can_insert(id, vector));
                    let nodes = 1_u64.saturating_add(remaining.count() as u64);
                    self.reservation
                        .budget
                        .make_room(self.bytes_per_node.saturating_mul(nodes), self.created);
                }
                if !self.reservation.grow(self.bytes_per_node) {
                    return Err(OverBudget);
                }
            }
            if state.index.insert(id, vector).is_err() {
                // Only an exhausted internal id space refuses a new id: the
                // graph cannot grow further.
                self.reservation.shrink(self.bytes_per_node);
                return Err(OverBudget);
            }
            self.nodes.fetch_add(1, Ordering::AcqRel);
        }
        Ok(())
    }

    /// Tombstone each held id; while building, withhold the others.
    fn retire(&self, ids: &[MemoryId]) -> Result<(), OverBudget> {
        let mut state = self.state.write();
        let GraphState { index, withheld } = &mut *state;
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
    ) -> Result<(), OverBudget> {
        self.insert(rows.iter().map(|(id, vector)| (*id, vector)))?;
        let mut state = self.state.write();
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
        Ok(())
    }

    #[cfg(test)]
    fn holds_live(&self, id: MemoryId) -> bool {
        let state = self.state.read();
        state.index.contains(id) && !state.index.is_tombstoned(id)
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

enum Slot {
    Absent,
    Wanted,
    Building {
        graph: Arc<AnnGraph>,
        after: Option<MemoryId>,
    },
    Ready(Arc<AnnGraph>),
    /// The budget refused the index while other indexes held `others` bytes; it is built
    /// again once they hold fewer.
    OverBudget {
        budget: Arc<AnnBudget>,
        others: u64,
    },
}

impl Slot {
    /// The slot for `graph` refused by its budget.
    fn over_budget(graph: &AnnGraph) -> Self {
        let budget = Arc::clone(&graph.reservation.budget);
        let others = budget.reserved().saturating_sub(graph.bytes());
        Self::OverBudget { budget, others }
    }

    fn graph(&self) -> Option<&Arc<AnnGraph>> {
        match self {
            Self::Building { graph, .. } | Self::Ready(graph) => Some(graph),
            Self::Absent | Self::Wanted | Self::OverBudget { .. } => None,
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

    /// The index's state now, with the graph when it answers probes.
    pub fn pin(&self) -> PinnedAnn {
        let mut slot = self.slot.lock();
        if matches!(&*slot, Slot::Ready(graph) if graph.evicted()) {
            *slot = Slot::Absent;
        }
        match &*slot {
            Slot::Absent => PinnedAnn {
                state: AnnState::Absent,
                graph: None,
            },
            Slot::Wanted | Slot::Building { .. } => PinnedAnn {
                state: AnnState::Building,
                graph: None,
            },
            Slot::Ready(graph) => PinnedAnn {
                state: AnnState::Ready {
                    nodes: graph.nodes(),
                    tombstoned: graph.tombstoned(),
                },
                graph: Some(Arc::clone(graph)),
            },
            Slot::OverBudget { .. } => PinnedAnn {
                state: AnnState::OverBudget,
                graph: None,
            },
        }
    }

    /// Ask for a build: an absent index moves, and so does one refused for budget once the
    /// other indexes hold fewer bytes than when it was refused.
    pub fn want(&self) {
        let mut slot = self.slot.lock();
        let retry = match &*slot {
            Slot::Absent => true,
            Slot::Ready(graph) => graph.evicted(),
            Slot::OverBudget { budget, others } => budget.reserved() < *others,
            Slot::Wanted | Slot::Building { .. } => false,
        };
        if retry {
            *slot = Slot::Wanted;
        }
    }

    /// Start the wanted build, charging `budget`; `true` for exactly one
    /// caller per wanted build.
    pub fn begin_build(&self, budget: &Arc<AnnBudget>) -> bool {
        let mut slot = self.slot.lock();
        if !matches!(*slot, Slot::Wanted) {
            return false;
        }
        let graph = Arc::new(
            AnnGraph::new(self.params, budget)
                .expect("parameters were validated when the index was created"),
        );
        budget.register(&graph);
        *slot = Slot::Building { graph, after: None };
        true
    }

    /// [`Self::read_step`] then [`Self::absorb`] in one call.
    ///
    /// # Errors
    /// As [`Self::read_step`].
    pub fn build_step(
        &self,
        snapshot: &mut SpaceVectorSnapshot<'_, '_, '_>,
    ) -> Result<AnnBuildStep, SpaceVectorsError> {
        Ok(match self.read_step(snapshot)? {
            AnnStepRead::Rows(rows) => self.absorb(rows),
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
            Slot::Absent | Slot::Wanted => return Ok(AnnStepRead::Finished(AnnBuildStep::Idle)),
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

    /// Insert one step's rows into the graph they were read for, outside the slot lock, and
    /// advance the build; a graph the slot no longer holds (invalidated meanwhile) is left
    /// alone and the step reports `Idle`.
    pub fn absorb(&self, step: AnnStepRows) -> AnnBuildStep {
        let AnnStepRows {
            graph,
            rows,
            last,
            done,
            visited,
        } = step;
        let absorbed = graph.absorb_step(&rows, last, done);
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
    /// index, skipping ids it holds.
    pub fn admit<'v>(
        &self,
        rows: impl IntoIterator<Item = (MemoryId, &'v [f32; VECTOR_DIM]), IntoIter: Clone>,
    ) {
        let Some(graph) = self.slot.lock().graph().cloned() else {
            return;
        };
        if graph.insert(rows).is_err() {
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
    use super::super::ResidentSpaceVectors;
    use super::*;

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
    fn ample() -> Arc<AnnBudget> {
        AnnBudget::new(u64::MAX)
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

    fn start(ann: &MemoryAnn, budget: &Arc<AnnBudget>) {
        ann.want();
        assert!(ann.begin_build(budget));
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
        start(&ann, &budget);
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
        start(v.memory_ann(), &budget);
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
        start(v.memory_ann(), &budget);
        assert_eq!(build(&g, v.memory_ann()), [AnnBuildStep::Ready]);
        assert!(budget.reserved() > 0);

        let change = v.begin_memory_change();
        change.finish(std::iter::empty(), true);

        assert_eq!(v.memory_ann().pin().state(), AnnState::Absent);
        assert_eq!(budget.reserved(), 0);
        assert_eq!(build(&g, v.memory_ann()), [AnnBuildStep::Idle]);
        assert!(!v.memory_ann().begin_build(&budget));

        start(v.memory_ann(), &budget);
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
        start(v.memory_ann(), &budget);
        assert_eq!(build(&g, v.memory_ann()), [AnnBuildStep::Ready]);

        drop(v.begin_memory_change());

        assert_eq!(v.memory_ann().pin().state(), AnnState::Absent);
        assert_eq!(budget.reserved(), 0);
    }

    #[test]
    fn an_index_past_its_budget_is_dropped_and_releases_its_bytes() {
        let g = Generation::new(1);
        g.add(
            &(1..=5)
                .map(|lane| Memory::new(lane, axis(lane as usize)))
                .collect::<Vec<_>>(),
        );
        let ann = ann_of(&g);
        let budget = AnnBudget::new(3 * node_bytes());
        start(&ann, &budget);

        assert_eq!(build(&g, &ann), [AnnBuildStep::OverBudget]);
        assert_eq!(ann.pin().state(), AnnState::OverBudget);
        assert!(ann.pin().graph().is_none());
        assert_eq!(budget.reserved(), 0);
        ann.want();
        assert!(!ann.begin_build(&budget));
        assert_eq!(ann.pin().state(), AnnState::OverBudget);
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
        let budget = AnnBudget::new(4 * node_bytes());
        let cold_ann = ann_of(&cold);
        start(&cold_ann, &budget);
        assert_eq!(build(&cold, &cold_ann), [AnnBuildStep::Ready]);
        assert_eq!(budget.reserved(), 3 * node_bytes());

        let hot_ann = ann_of(&hot);
        start(&hot_ann, &budget);
        assert_eq!(build(&hot, &hot_ann), [AnnBuildStep::Ready]);

        assert_eq!(budget.reserved(), 3 * node_bytes());
        assert_eq!(cold_ann.pin().state(), AnnState::Absent);
        assert!(matches!(
            hot_ann.pin().state(),
            AnnState::Ready { nodes: 3, .. }
        ));
        cold_ann.want();
        assert_eq!(cold_ann.pin().state(), AnnState::Building);
    }

    #[test]
    fn an_overfull_step_requests_eviction_once_and_keeps_the_warmer_graph_when_it_fits() {
        // A single step can demand one node more than both finished graphs hold.
        let rows = (WARM_ROWS_PER_STEP as u64 - 1) / 2;
        for incoming in [rows, 2 * rows + 1] {
            let budget = AnnBudget::new(2 * rows * node_bytes());
            // Register the warmer graph first so registration order cannot choose eviction.
            let warm = MemoryAnn::new(identity(1), narrow()).unwrap();
            let cold = MemoryAnn::new(identity(2), narrow()).unwrap();
            let target = MemoryAnn::new(identity(3), narrow()).unwrap();
            let batch: Vec<_> = (1..=incoming.max(rows))
                .map(|slot| (id(slot), axis(1)))
                .collect();
            let step = |ann: &MemoryAnn, count: u64| {
                let graph = ann.slot.lock().graph().cloned().unwrap();
                let result = ann.absorb(AnnStepRows {
                    graph: Arc::clone(&graph),
                    rows: batch[..count as usize].to_vec(),
                    last: Some(id(count)),
                    done: true,
                    visited: count as usize,
                });
                (result, graph.nodes())
            };
            start(&warm, &budget);
            assert_eq!(step(&warm, rows), (AnnBuildStep::Ready, rows));
            start(&cold, &budget);
            assert_eq!(step(&cold, rows), (AnnBuildStep::Ready, rows));
            graph(&warm).probe(&axis(1), ef(1));
            assert_eq!(budget.reserved(), budget.capacity());

            start(&target, &budget);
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
                assert_eq!(inserted, 2 * rows);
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
        let budget = AnnBudget::new(4 * node_bytes());
        let other_ann = ann_of(&other);
        start(&other_ann, &budget);
        assert_eq!(build(&other, &other_ann), [AnnBuildStep::Ready]);
        // The finished index is probed after the refused build began, so it is not evicted.
        let ann = ann_of(&g);
        start(&ann, &budget);
        let _probed = graph(&other_ann).probe(&axis(1), ef(1));
        assert_eq!(build(&g, &ann), [AnnBuildStep::OverBudget]);
        ann.want();
        assert_eq!(ann.pin().state(), AnnState::OverBudget);

        other_ann.invalidate();
        assert_eq!(budget.reserved(), 0);
        ann.want();
        assert!(ann.begin_build(&budget));
        assert_eq!(build(&g, &ann), [AnnBuildStep::Ready]);
    }

    #[test]
    fn an_admission_past_the_budget_drops_a_ready_index() {
        let g = Generation::new(1);
        g.add(&[Memory::new(1, axis(1))]);
        let ann = ann_of(&g);
        let budget = AnnBudget::new(2 * node_bytes());
        start(&ann, &budget);
        assert_eq!(build(&g, &ann), [AnnBuildStep::Ready]);

        ann.admit([(id(2), &axis(2))]);
        assert_eq!(budget.reserved(), 2 * node_bytes());
        ann.admit([(id(3), &axis(3))]);

        assert_eq!(ann.pin().state(), AnnState::OverBudget);
        assert_eq!(budget.reserved(), 0);
    }

    #[test]
    fn ann_bytes_per_node_counts_the_vector_and_its_neighbour_list() {
        let params = IndexParams::default();
        assert_eq!(
            ann_bytes_per_node(params),
            (VECTOR_DIM * 4) as u64 + 2 * params.m as u64 * 16
        );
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

            v.memory_ann().want();
            forget_through(&v, &g, &slots_of(&plan, |r| matches!(r, Retire::BeforeBuild)));
            prop_assert!(v.memory_ann().begin_build(&budget));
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
            let budget = AnnBudget::new(fit * node_bytes() + spare % node_bytes());
            let ann = ann_of(&g);
            start(&ann, &budget);
            let steps = build(&g, &ann);
            prop_assert!(budget.reserved() <= budget.capacity());
            prop_assert_eq!(budget.reserved(), ann.bytes());
            if rows <= fit {
                prop_assert_eq!(steps, vec![AnnBuildStep::Ready]);
                prop_assert_eq!(budget.reserved(), rows * node_bytes());
                let pinned = ann.pin();
                ann.invalidate();
                prop_assert_eq!(budget.reserved(), rows * node_bytes());
                drop(pinned);
            } else {
                prop_assert_eq!(steps, vec![AnnBuildStep::OverBudget]);
            }
            prop_assert_eq!(budget.reserved(), 0);

            let again = ann_of(&g);
            start(&again, &budget);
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
            start(v.memory_ann(), &budget);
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
