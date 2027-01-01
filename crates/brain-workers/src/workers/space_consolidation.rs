//! The exact-space consolidation worker: groups the memories queued for
//! consolidation in each space whose `SpaceWork::Consolidation` hint is set
//! into clusters of near-duplicates, and commits each cluster as one
//! `Consolidated` memory derived from its sources.
//!
//! The space owner is reached only through [`SpaceConsolidationPort`]. Per
//! space the worker loads at most [`MAX_CONSOLIDATION_LOAD`] queued memories
//! with their similarity neighbourhood, read from one snapshot of the
//! published generation as a [`ConsolidationGraph`], plans clusters on it and
//! commits the plan; it repeats until the queue is found empty, the pass
//! budget or deadline is spent, or the owner refuses.
//!
//! # Clusters
//!
//! A candidate is an active `Episodic` memory of the space that is not yet
//! consolidated: no active `Consolidated` memory of the space holds a
//! `DerivedFrom` edge to it. Two candidates of the same subject are linked
//! when each is among the other's [`MUTUAL_NEIGHBOURS`] strongest related
//! `SimilarTo` peers: peers whose edge weight the generation's memory-text
//! calibration of the memory's embedding model judges related. While that
//! calibration is cold a memory has no related peer and forms no cluster.
//! Links join clusters strongest first; a link that would grow a cluster past
//! [`MAX_CLUSTER_SOURCES`] is skipped. A cluster of at least
//! [`MIN_CLUSTER_SOURCES`] that holds a loaded memory is consolidated.
//!
//! # Settling the queue
//!
//! Every memory a plan loaded leaves the queue through the plan's commits:
//! - a cluster's consolidation removes its sources from the queue in the
//!   transaction that writes the `Consolidated` memory;
//! - every loaded memory in no cluster is settled by the plan's first commit:
//!   the first cluster's consolidation, or a settle-only commit when the plan
//!   formed no cluster.
//!
//! A cluster past the pass budget is not committed, and its loaded members
//! stay queued for a later pass. A memory that leaves the queue unconsolidated
//! is queued again by the next strong `SimilarTo` edge written to it.
//!
//! A failed commit leaves the queue rows and the hint in place, and the space
//! is retried after its backoff. A namespace with no LLM credential is not a
//! fault: its space is retried after `NO_CREDENTIAL_RETRY_MS`. The hint is
//! cleared only when a load finds the queue empty.
//!
//! # Failures
//!
//! Every failed attempt is counted by its [`ConsolidationFailure`] reason in
//! [`ConsolidationMetrics`]. A space entering failure, or failing for a new
//! reason, logs one WARN with the reason; a repeat of the same reason logs at
//! DEBUG. A cluster whose summary fails [`MAX_CLUSTER_ATTEMPTS`] times for a
//! persistent reason is given up: its memories and the commit's `also_settles`
//! leave the queue unconsolidated in one settle-only commit, with one WARN.

use std::cell::RefCell;
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, HashMap};
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use brain_core::derivation_timing::{
    Cycle as StageCycle, Outcome as TimingOutcome, Sample as StageSample, Stage as TimingStage,
};
use brain_core::similarity_calibration::{SimilarityCalibration, SimilarityPopulation};
use brain_core::{EdgeKind, EdgeKindRef, MemoryId, MemoryKind, NodeRef, RequestId, SubjectId};
use brain_metadata::tables::edge::{
    range_bounds, EdgeData, EdgeKey, EdgeOpError, EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::scope::RowScope;
use brain_metadata::{read_calibration, SimilarityCalibrationError, MAX_SIMILAR_TO_DEGREE};
use brain_storage::SpaceIdentity;
use redb::{ReadOnlyTable, ReadTransaction, ReadableTable};
use tracing::{debug, info, warn, Level};

use super::cycle_deadline::CycleDeadline;
use super::space_backoff::{SpaceBackoff, NO_CREDENTIAL_RETRY_MS, SPACE_BACKOFF_CAPACITY};
use super::space_derivation::{PortFuture, SpaceDerivationPortError, SpaceDerivationTarget};
use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

mod failure;

pub use failure::{
    ClusterAttempts, ConsolidationFailure, ConsolidationMetrics, ConsolidationMetricsSnapshot,
    CLUSTER_ATTEMPTS_CAPACITY, MAX_CLUSTER_ATTEMPTS,
};

/// Spaces listed per pass; the owner lists resident spaces first.
pub const SPACE_CONSOLIDATION_TARGETS_PER_CYCLE: usize = 2;

/// The most queued memories one load reads.
pub const MAX_CONSOLIDATION_LOAD: usize = 32;

/// The fewest sources a consolidated memory derives from.
pub const MIN_CLUSTER_SOURCES: usize = 2;

/// The most sources a consolidated memory derives from.
pub const MAX_CLUSTER_SOURCES: usize = 8;

/// How many of a memory's strongest `SimilarTo` peers count as its nearest
/// neighbours.
pub const MUTUAL_NEIGHBOURS: usize = 3;

/// The most clusters one pass consolidates across all its spaces.
pub const CONSOLIDATIONS_PER_CYCLE: usize = 4;

/// The most incoming `DerivedFrom` edges a snapshot read visits per memory.
const INCOMING_READ_CAP: usize = 32;

const REQUEST_DOMAIN: &[u8] = b"space-consolidate";

/// One `SimilarTo` peer of a memory and the edge's weight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SimilarPeer {
    peer: MemoryId,
    weight: f32,
}

impl SimilarPeer {
    pub fn new(peer: MemoryId, weight: f32) -> Self {
        Self { peer, weight }
    }

    pub fn peer(&self) -> MemoryId {
        self.peer
    }

    pub fn weight(&self) -> f32 {
        self.weight
    }
}

/// A memory that can be consolidated: its subject and its related `SimilarTo`
/// peers, strongest first, ties in memory-id order.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    subject: Option<SubjectId>,
    similar: Vec<SimilarPeer>,
}

impl Candidate {
    /// A candidate with `similar` put strongest first, each peer once with
    /// its strongest weight.
    pub fn new(subject: Option<SubjectId>, similar: Vec<SimilarPeer>) -> Self {
        let mut strongest: BTreeMap<MemoryId, f32> = BTreeMap::new();
        for link in similar {
            let weight = strongest.entry(link.peer).or_insert(link.weight);
            if link.weight > *weight {
                *weight = link.weight;
            }
        }
        let mut similar: Vec<SimilarPeer> = strongest
            .into_iter()
            .map(|(peer, weight)| SimilarPeer { peer, weight })
            .collect();
        similar.sort_by(|a, b| b.weight.total_cmp(&a.weight).then(a.peer.cmp(&b.peer)));
        Self { subject, similar }
    }

    /// The [`MUTUAL_NEIGHBOURS`] strongest peers.
    fn nearest(&self) -> impl Iterator<Item = &SimilarPeer> {
        self.similar.iter().take(MUTUAL_NEIGHBOURS)
    }

    fn is_nearest(&self, peer: MemoryId) -> bool {
        self.nearest().any(|link| link.peer == peer)
    }
}

/// One memory of a space as consolidation planning reads it.
#[derive(Clone, Debug, PartialEq)]
pub enum ConsolidationFacts {
    /// Not an active `Episodic` memory of the space, already consolidated, or
    /// not decidable within the read bounds.
    Ineligible,
    Candidate(Candidate),
}

/// Reads [`ConsolidationFacts`] from one snapshot of a space generation.
///
/// Each memory's read is bounded: its `SimilarTo` edges up to the degree cap
/// (the edge is symmetric, so every peer is an outgoing row), and at most
/// `INCOMING_READ_CAP` incoming `DerivedFrom` edges. A memory with more
/// incoming `DerivedFrom` edges than that is read as ineligible.
pub struct ConsolidationReader<'t> {
    txn: &'t ReadTransaction,
    scope: RowScope,
    memories: ReadOnlyTable<[u8; 16], MemoryMetadata>,
    edges: ReadOnlyTable<&'static [u8], EdgeData>,
    reverse: ReadOnlyTable<&'static [u8], EdgeData>,
    /// Each embedding model's memory-text calibration once read.
    calibrations: std::cell::RefCell<BTreeMap<[u8; 16], SimilarityCalibration>>,
}

/// A consolidation snapshot read that failed.
#[derive(Debug, thiserror::Error)]
pub enum ConsolidationReadError {
    #[error(transparent)]
    Edge(#[from] EdgeOpError),
    #[error(transparent)]
    Calibration(#[from] SimilarityCalibrationError),
}

impl<'t> ConsolidationReader<'t> {
    /// # Errors
    /// The snapshot's memory or edge tables cannot be opened.
    pub fn open(txn: &'t ReadTransaction, scope: RowScope) -> Result<Self, EdgeOpError> {
        Ok(Self {
            txn,
            calibrations: std::cell::RefCell::new(BTreeMap::new()),
            scope,
            memories: txn.open_table(MEMORIES_TABLE)?,
            edges: txn.open_table(EDGES_TABLE)?,
            reverse: txn.open_table(EDGES_REVERSE_TABLE)?,
        })
    }

    /// # Errors
    /// A table read fails or an edge key is corrupt.
    pub fn facts(&self, memory: MemoryId) -> Result<ConsolidationFacts, ConsolidationReadError> {
        let Some(row) = self.active(memory)? else {
            return Ok(ConsolidationFacts::Ineligible);
        };
        if row.kind() != Ok(MemoryKind::Episodic) || self.consolidated(memory)? != Some(false) {
            return Ok(ConsolidationFacts::Ineligible);
        }
        let calibration = self.calibration(row.embedding_model_fp)?;
        let similar = self
            .similar(memory)?
            .into_iter()
            .filter(|peer| calibration.related(peer.weight))
            .collect();
        Ok(ConsolidationFacts::Candidate(Candidate::new(
            row.subject(),
            similar,
        )))
    }

    fn calibration(
        &self,
        model: [u8; 16],
    ) -> Result<SimilarityCalibration, SimilarityCalibrationError> {
        if let Some(calibration) = self.calibrations.borrow().get(&model) {
            return Ok(calibration.clone());
        }
        let calibration = read_calibration(self.txn, model, SimilarityPopulation::MemoryText)?;
        self.calibrations
            .borrow_mut()
            .insert(model, calibration.clone());
        Ok(calibration)
    }

    /// The memory's row when it is an active memory of the scope.
    fn active(&self, memory: MemoryId) -> Result<Option<MemoryMetadata>, EdgeOpError> {
        let row = self
            .memories
            .get(&memory.to_be_bytes())?
            .map(|row| row.value());
        Ok(row.filter(|row| {
            row.namespace_id == self.scope.namespace_id
                && row.space_id_bytes == self.scope.space_id_bytes
                && row.is_active()
        }))
    }

    /// Whether an active `Consolidated` memory of the scope derives from
    /// `memory`; `None` when more incoming `DerivedFrom` edges exist than one
    /// read visits.
    fn consolidated(&self, memory: MemoryId) -> Result<Option<bool>, EdgeOpError> {
        let incoming = self.anchored(
            &self.reverse,
            memory,
            EdgeKind::DerivedFrom,
            INCOMING_READ_CAP + 1,
        )?;
        if incoming.len() > INCOMING_READ_CAP {
            return Ok(None);
        }
        for (canonical, _) in incoming {
            let consolidated = self
                .active(canonical)?
                .is_some_and(|row| row.kind() == Ok(MemoryKind::Consolidated));
            if consolidated {
                return Ok(Some(true));
            }
        }
        Ok(Some(false))
    }

    fn similar(&self, memory: MemoryId) -> Result<Vec<SimilarPeer>, EdgeOpError> {
        let peers = self.anchored(
            &self.edges,
            memory,
            EdgeKind::SimilarTo,
            MAX_SIMILAR_TO_DEGREE,
        )?;
        Ok(peers
            .into_iter()
            .filter(|(peer, _)| *peer != memory)
            .map(|(peer, weight)| SimilarPeer::new(peer, weight))
            .collect())
    }

    /// At most `cap` memory endpoints of `kind` edges anchored at `memory` in
    /// `table`, with their weights.
    fn anchored(
        &self,
        table: &ReadOnlyTable<&'static [u8], EdgeData>,
        memory: MemoryId,
        kind: EdgeKind,
        cap: usize,
    ) -> Result<Vec<(MemoryId, f32)>, EdgeOpError> {
        let anchor = NodeRef::Memory(memory);
        let (lo, hi) = range_bounds(anchor, Some(EdgeKindRef::Builtin(kind)));
        let mut out = Vec::new();
        for entry in table.range(lo.as_slice()..=hi.as_slice())?.take(cap) {
            let (key, data) = entry?;
            let key = EdgeKey::decode(key.value())?;
            if let (true, NodeRef::Memory(other)) = (key.from == anchor, key.to) {
                out.push((other, data.value().weight));
            }
        }
        Ok(out)
    }
}

/// The queued memories one load read and the facts of each, with the facts
/// of every nearest neighbour of a loaded candidate, all from one snapshot of
/// one generation.
#[derive(Clone, Debug)]
pub struct ConsolidationGraph {
    identity: SpaceIdentity,
    loaded: Vec<MemoryId>,
    nodes: BTreeMap<MemoryId, ConsolidationFacts>,
}

impl ConsolidationGraph {
    /// Reads the facts of the `loaded` memories, then of each nearest
    /// neighbour of a loaded candidate, through `facts`.
    ///
    /// # Errors
    /// As `facts`.
    pub fn read<E>(
        identity: SpaceIdentity,
        loaded: Vec<MemoryId>,
        mut facts: impl FnMut(MemoryId) -> Result<ConsolidationFacts, E>,
    ) -> Result<Self, E> {
        let mut nodes = BTreeMap::new();
        for memory in &loaded {
            if let Entry::Vacant(node) = nodes.entry(*memory) {
                node.insert(facts(*memory)?);
            }
        }
        let neighbours: Vec<MemoryId> = loaded
            .iter()
            .filter_map(|memory| match nodes.get(memory) {
                Some(ConsolidationFacts::Candidate(candidate)) => Some(candidate),
                _ => None,
            })
            .flat_map(|candidate| candidate.nearest().map(SimilarPeer::peer))
            .collect();
        for peer in neighbours {
            if let Entry::Vacant(node) = nodes.entry(peer) {
                node.insert(facts(peer)?);
            }
        }
        Ok(Self {
            identity,
            loaded,
            nodes,
        })
    }

    /// The generation the graph was read from.
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    /// The queued memories the load read, in queue order.
    pub fn loaded(&self) -> &[MemoryId] {
        &self.loaded
    }

    /// The clusters of this graph and the loaded memories in none of them.
    pub fn plan(&self) -> ConsolidationPlan {
        let mut links = Vec::new();
        for (memory, facts) in &self.nodes {
            let ConsolidationFacts::Candidate(candidate) = facts else {
                continue;
            };
            for link in candidate.nearest() {
                if link.peer <= *memory {
                    continue;
                }
                let Some(ConsolidationFacts::Candidate(peer)) = self.nodes.get(&link.peer) else {
                    continue;
                };
                if peer.subject == candidate.subject && peer.is_nearest(*memory) {
                    links.push((link.weight, *memory, link.peer));
                }
            }
        }
        links.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)).then(a.2.cmp(&b.2)));

        let mut clusters = Clusters::default();
        for (_, a, b) in links {
            clusters.join(a, b);
        }
        let mut sources: Vec<Vec<MemoryId>> = clusters
            .members()
            .into_iter()
            .filter(|members| {
                members.len() >= MIN_CLUSTER_SOURCES
                    && members.iter().any(|member| self.loaded.contains(member))
            })
            .collect();
        sources.sort();
        let clusters: Vec<ConsolidationCluster> = sources
            .into_iter()
            .map(|sources| ConsolidationCluster::new(self.identity, sources))
            .collect();
        let unclustered = self
            .loaded
            .iter()
            .copied()
            .filter(|memory| {
                !clusters
                    .iter()
                    .any(|cluster| cluster.sources.contains(memory))
            })
            .collect();
        ConsolidationPlan {
            clusters,
            unclustered,
        }
    }
}

/// Union-find over memory ids, each set capped at [`MAX_CLUSTER_SOURCES`].
#[derive(Default)]
struct Clusters {
    parent: BTreeMap<MemoryId, MemoryId>,
    size: BTreeMap<MemoryId, usize>,
}

impl Clusters {
    fn root(&mut self, memory: MemoryId) -> MemoryId {
        let mut root = memory;
        while let Some(parent) = self.parent.get(&root).copied().filter(|p| *p != root) {
            root = parent;
        }
        let mut node = memory;
        while node != root {
            let next = self.parent.insert(node, root).unwrap_or(root);
            node = next;
        }
        self.parent.entry(root).or_insert(root);
        root
    }

    /// Joins the sets of `a` and `b` unless the union would exceed
    /// [`MAX_CLUSTER_SOURCES`].
    fn join(&mut self, a: MemoryId, b: MemoryId) {
        let (a, b) = (self.root(a), self.root(b));
        if a == b {
            return;
        }
        let (size_a, size_b) = (self.set_size(a), self.set_size(b));
        if size_a + size_b > MAX_CLUSTER_SOURCES {
            return;
        }
        let (keep, merged) = if a < b { (a, b) } else { (b, a) };
        self.parent.insert(merged, keep);
        self.size.remove(&merged);
        self.size.insert(keep, size_a + size_b);
    }

    fn set_size(&self, root: MemoryId) -> usize {
        self.size.get(&root).copied().unwrap_or(1)
    }

    /// Every set, its members in memory-id order.
    fn members(mut self) -> Vec<Vec<MemoryId>> {
        let memories: Vec<MemoryId> = self.parent.keys().copied().collect();
        let mut sets: BTreeMap<MemoryId, Vec<MemoryId>> = BTreeMap::new();
        for memory in memories {
            let root = self.root(memory);
            sets.entry(root).or_default().push(memory);
        }
        sets.into_values().collect()
    }
}

/// The deterministic request id of consolidating `sources` in the generation
/// `identity`: a retry of the same cluster is the same request.
pub fn consolidation_request_id(identity: SpaceIdentity, sources: &[MemoryId]) -> RequestId {
    let mut sorted = sources.to_vec();
    sorted.sort();
    sorted.dedup();
    let mut hasher = blake3::Hasher::new();
    hasher.update(REQUEST_DOMAIN);
    hasher.update(identity.namespace().as_bytes());
    hasher.update(identity.space().0.as_bytes());
    hasher.update(identity.generation().as_bytes());
    for source in &sorted {
        hasher.update(&source.to_be_bytes());
    }
    let mut id = [0; 16];
    id.copy_from_slice(&hasher.finalize().as_bytes()[..16]);
    RequestId::from(id)
}

/// The sources of one consolidated memory, in memory-id order, and the
/// request that writes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConsolidationCluster {
    request_id: RequestId,
    sources: Vec<MemoryId>,
}

impl ConsolidationCluster {
    fn new(identity: SpaceIdentity, sources: Vec<MemoryId>) -> Self {
        Self {
            request_id: consolidation_request_id(identity, &sources),
            sources,
        }
    }

    pub fn request_id(&self) -> RequestId {
        self.request_id
    }

    pub fn sources(&self) -> &[MemoryId] {
        &self.sources
    }
}

/// The clusters planned on one graph and the loaded memories in none of them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConsolidationPlan {
    clusters: Vec<ConsolidationCluster>,
    unclustered: Vec<MemoryId>,
}

impl ConsolidationPlan {
    /// The clusters, ordered by their first source.
    pub fn clusters(&self) -> &[ConsolidationCluster] {
        &self.clusters
    }

    /// The loaded memories in no cluster, in queue order.
    pub fn unclustered(&self) -> &[MemoryId] {
        &self.unclustered
    }

    /// The commits of at most `consolidations` clusters, in cluster order.
    /// The first commit also settles every unclustered memory; with no
    /// cluster to carry them they settle in one settle-only commit.
    pub fn into_commits(self, consolidations: usize) -> Vec<ConsolidationCommit> {
        let mut clusters = self.clusters.into_iter().take(consolidations);
        let mut commits = Vec::new();
        match clusters.next() {
            Some(cluster) => commits.push(ConsolidationCommit::Consolidate {
                cluster,
                also_settles: self.unclustered,
            }),
            None if self.unclustered.is_empty() => {}
            None => commits.push(ConsolidationCommit::Settle {
                memories: self.unclustered,
            }),
        }
        commits.extend(clusters.map(|cluster| ConsolidationCommit::Consolidate {
            cluster,
            also_settles: Vec::new(),
        }));
        commits
    }
}

/// One write of a plan on the space's write lane.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConsolidationCommit {
    /// Write one `Consolidated` memory summarising the cluster's sources,
    /// with a `DerivedFrom` edge to each, and remove the sources and
    /// `also_settles` from the queue in the same transaction. When a source
    /// is no longer an active, unconsolidated memory at apply, no memory is
    /// written and the same memories still leave the queue.
    Consolidate {
        cluster: ConsolidationCluster,
        also_settles: Vec<MemoryId>,
    },
    /// Remove `memories` from the queue; no memory is written.
    Settle { memories: Vec<MemoryId> },
}

impl ConsolidationCommit {
    fn consolidates(&self) -> bool {
        matches!(self, Self::Consolidate { .. })
    }
}

/// What the owner did with one commit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConsolidationApplied {
    /// The consolidated memory, written now or by an earlier commit of the
    /// same request.
    Consolidated(MemoryId),
    /// A source was no longer an active, unconsolidated memory; nothing was
    /// written and the commit's memories left the queue.
    Stale,
    /// A settle-only commit removed its memories from the queue.
    Settled,
}

/// Why a commit wrote nothing.
#[derive(Debug, thiserror::Error)]
pub enum ConsolidationCommitError {
    /// The owner's answer, with the meaning it has for every port call.
    #[error(transparent)]
    Owner(#[from] SpaceDerivationPortError),
    /// The cluster's summary or its embedding could not be made.
    #[error("cluster summary failed: {0}")]
    Summary(ConsolidationFailure),
}

/// The future of one [`SpaceConsolidationPort::commit`].
pub type CommitFuture<'a> =
    Pin<Box<dyn Future<Output = Result<ConsolidationApplied, ConsolidationCommitError>> + 'a>>;

/// The exact-space owner as the consolidation worker sees it.
///
/// - `pending_spaces` lists spaces whose `SpaceWork::Consolidation` hint is
///   set.
/// - `load` reads at most `limit` queued memories, in memory-id order, and
///   their [`ConsolidationGraph`] from one snapshot of the space's published
///   generation; no loaded memory means the queue was empty at the read.
/// - `commit` applies one [`ConsolidationCommit`] as one record on the
///   space's write lane, summarising and embedding a cluster off the lane
///   first. An error commits nothing; a summary or embedding that cannot be
///   made answers [`ConsolidationCommitError::Summary`] with its reason.
/// - `clear_pending` clears the space's `Consolidation` hint only when its
///   queue is still empty at the clear, and answers whether it cleared.
/// - `QueueFull` from any call means the space's write queue is full; the
///   worker does not reach that space again before `retry_after_ms`.
/// - `SpaceGone` means the space no longer exists; its hint goes with it.
pub trait SpaceConsolidationPort {
    fn observe_consolidation(
        &self,
        _target: SpaceDerivationTarget,
        _memory: MemoryId,
        _sample: StageSample,
    ) {
    }

    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>>;
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, ConsolidationGraph>;
    fn commit(
        &self,
        target: SpaceDerivationTarget,
        commit: ConsolidationCommit,
    ) -> CommitFuture<'_>;
    fn clear_pending(&self, target: SpaceDerivationTarget) -> PortFuture<'_, bool>;
}

/// Changes in the health of individual spaces reached by a pass.
#[derive(Debug, PartialEq, Eq)]
enum SpaceHealth {
    Fault {
        retry_after_ms: u32,
        cause: FaultCause,
    },
    /// A cluster was given up after its last persistent failure.
    Abandoned {
        failure: ConsolidationFailure,
        attempts: u32,
        sources: usize,
    },
    Recovered,
    Removed,
}

/// What failed in a space's turn.
#[derive(Debug, PartialEq, Eq)]
enum FaultCause {
    /// A cluster's summary or embedding, and the cluster's failed attempts
    /// for persistent reasons so far.
    Summary {
        failure: ConsolidationFailure,
        attempts: u32,
    },
    /// The owner, with its answer.
    Owner(String),
}

impl FaultCause {
    fn reason(&self) -> ConsolidationFailure {
        match self {
            Self::Summary { failure, .. } => *failure,
            Self::Owner(_) => ConsolidationFailure::Owner,
        }
    }
}

/// A repeat of the known reason logs at DEBUG, a first transient provider failure at INFO, and any other first failure at WARN.
fn fault_level(reason: ConsolidationFailure, known: Option<ConsolidationFailure>) -> Level {
    if known == Some(reason) {
        Level::DEBUG
    } else if reason.is_transient_provider() {
        Level::INFO
    } else {
        Level::WARN
    }
}

/// The spaces whose consolidation is failing, and the reason each last
/// failed with.
#[derive(Default)]
struct FailingSpaces {
    targets: HashMap<SpaceDerivationTarget, ConsolidationFailure>,
}

impl FailingSpaces {
    fn observe(&mut self, target: SpaceDerivationTarget, health: SpaceHealth) {
        match health {
            SpaceHealth::Fault {
                retry_after_ms,
                cause,
            } => {
                let reason = cause.reason();
                let known = self.targets.get(&target).copied();
                if known.is_none() && self.targets.len() >= SPACE_BACKOFF_CAPACITY {
                    return;
                }
                self.targets.insert(target, reason);
                let (attempts, owner) = match &cause {
                    FaultCause::Summary { attempts, .. } => (*attempts, None),
                    FaultCause::Owner(error) => (0, Some(error.as_str())),
                };
                match fault_level(reason, known) {
                    Level::DEBUG => debug!(
                        target: "brain_workers::space_consolidation",
                        namespace = target.namespace().raw(),
                        space = %target.space().0,
                        reason = reason.as_str(),
                        attempts,
                        owner_error = owner,
                        retry_after_ms,
                        "space consolidation step failed again",
                    ),
                    Level::INFO => info!(
                        target: "brain_workers::space_consolidation",
                        namespace = target.namespace().raw(),
                        space = %target.space().0,
                        reason = reason.as_str(),
                        attempts,
                        owner_error = owner,
                        retry_after_ms,
                        "space consolidation step failed; the queue and its hint are kept",
                    ),
                    _ => warn!(
                        target: "brain_workers::space_consolidation",
                        namespace = target.namespace().raw(),
                        space = %target.space().0,
                        reason = reason.as_str(),
                        attempts,
                        owner_error = owner,
                        retry_after_ms,
                        "space consolidation step failed; the queue and its hint are kept",
                    ),
                }
            }
            SpaceHealth::Abandoned {
                failure,
                attempts,
                sources,
            } => {
                warn!(
                    target: "brain_workers::space_consolidation",
                    namespace = target.namespace().raw(),
                    space = %target.space().0,
                    reason = failure.as_str(),
                    attempts,
                    sources,
                    "space consolidation gave up a cluster; its memories left the queue unconsolidated",
                );
            }
            SpaceHealth::Recovered => {
                if self.targets.remove(&target).is_some() {
                    info!(
                        target: "brain_workers::space_consolidation",
                        namespace = target.namespace().raw(),
                        space = %target.space().0,
                        "space consolidation recovered",
                    );
                }
            }
            SpaceHealth::Removed => {
                self.targets.remove(&target);
            }
        }
    }
}

/// What one pass did.
#[derive(Debug, Default, PartialEq, Eq)]
struct ConsolidationPassReport {
    /// Spaces the pass reached.
    spaces: usize,
    /// Queued memories loaded and settled by committed plans.
    examined: usize,
    /// Consolidated memories written or repeated.
    consolidated: usize,
    /// Consolidations that found a source gone or already consolidated.
    stale: usize,
    /// Settle-only commits.
    settled: usize,
    /// Clusters given up after their last persistent failure.
    abandoned: usize,
    /// Spaces whose hint the owner cleared.
    cleared: usize,
    /// Listed spaces skipped because their retry instant had not come.
    backing_off: usize,
    /// Spaces whose write queue was full, and the longest retry hint.
    queue_full: usize,
    max_retry_after_ms: u32,
    /// Spaces that answered `Refused` or `Unavailable`.
    faults: usize,
    /// Spaces whose namespace has no LLM credential.
    no_credential: usize,
    health: Vec<(SpaceDerivationTarget, SpaceHealth)>,
    consolidation_p50_ms: Option<u64>,
    consolidation_p95_ms: Option<u64>,
}

impl ConsolidationPassReport {
    fn log(&self, pass_ms: u64) {
        if self.spaces == 0
            && self.backing_off == 0
            && self.queue_full == 0
            && self.faults == 0
            && self.no_credential == 0
        {
            return;
        }
        debug!(
            target: "brain_workers::space_consolidation",
            spaces = self.spaces,
            examined = self.examined,
            consolidated = self.consolidated,
            stale = self.stale,
            settled = self.settled,
            abandoned = self.abandoned,
            cleared = self.cleared,
            backing_off = self.backing_off,
            queue_full = self.queue_full,
            max_retry_after_ms = self.max_retry_after_ms,
            faults = self.faults,
            no_credential = self.no_credential,
            pass_ms,
            consolidation_p50_ms = self.consolidation_p50_ms,
            consolidation_p95_ms = self.consolidation_p95_ms,
            "space consolidation pass",
        );
    }
}

/// How one space's turn in a pass ended.
enum SpaceEnd {
    /// The queue was found empty and the owner answered the hint clear.
    Drained,
    /// The pass budgets, deadline or shutdown ended the turn; the rest of
    /// the queue waits for a later pass.
    Paused,
    Failed(SpaceDerivationPortError),
    /// A cluster's summary failed and the cluster was not given up.
    SummaryFailed {
        failure: ConsolidationFailure,
        attempts: u32,
    },
}

/// The bounds one pass shares across its spaces.
struct PassBudget<'s> {
    examined: usize,
    consolidations: usize,
    stop: &'s dyn Fn() -> bool,
    timing: StageCycle,
}

/// What the worker remembers across passes about failing clusters, and the
/// counters it reports them to.
struct FailureLedger<'a> {
    clusters: &'a RefCell<ClusterAttempts>,
    metrics: &'a ConsolidationMetrics,
}

/// Consolidate the queues of at most [`SPACE_CONSOLIDATION_TARGETS_PER_CYCLE`]
/// hinted spaces, loading at most `budget` queued memories and committing at
/// most [`CONSOLIDATIONS_PER_CYCLE`] clusters in all.
///
/// A space whose retry instant has not come at `now` is skipped. A full write
/// queue, an owner fault or a failed summary defers that space only; the pass
/// goes on with the next space. A refused pending-space listing with
/// `QueueFull` holds back the whole pass until its retry hint.
async fn run_consolidation_pass(
    port: &dyn SpaceConsolidationPort,
    retry: &RefCell<SpaceBackoff>,
    ledger: &FailureLedger<'_>,
    budget: usize,
    now: u64,
    stop: &dyn Fn() -> bool,
) -> ConsolidationPassReport {
    let mut report = ConsolidationPassReport::default();
    let Some(targets_limit) = NonZeroUsize::new(SPACE_CONSOLIDATION_TARGETS_PER_CYCLE) else {
        return report;
    };
    if budget == 0 || stop() || !retry.borrow().phase_due(now) {
        return report;
    }
    let targets = match port.pending_spaces(targets_limit).await {
        Ok(targets) => targets,
        Err(SpaceDerivationPortError::QueueFull { retry_after_ms }) => {
            retry.borrow_mut().defer_phase(now, retry_after_ms);
            report.queue_full += 1;
            report.max_retry_after_ms = retry_after_ms;
            return report;
        }
        Err(error) => {
            warn!(
                target: "brain_workers::space_consolidation",
                %error,
                "listing spaces with pending consolidation failed; retried next cycle",
            );
            ledger
                .metrics
                .record_failure(ConsolidationFailure::Owner, unix_secs(now));
            report.faults += 1;
            return report;
        }
    };
    let mut pass = PassBudget {
        examined: budget,
        consolidations: CONSOLIDATIONS_PER_CYCLE,
        stop,
        timing: StageCycle::new(),
    };
    for target in targets.into_iter().take(targets_limit.get()) {
        if stop() || pass.examined == 0 || pass.consolidations == 0 {
            break;
        }
        if !retry.borrow().space_due(target, now) {
            report.backing_off += 1;
            continue;
        }
        report.spaces += 1;
        let examined = report.examined;
        match drain_space(port, target, ledger, now, &mut pass, &mut report).await {
            SpaceEnd::Drained => {
                retry.borrow_mut().forget(target);
                report.health.push((target, SpaceHealth::Recovered));
            }
            SpaceEnd::Paused => {
                if report.examined > examined {
                    retry.borrow_mut().forget(target);
                    report.health.push((target, SpaceHealth::Recovered));
                }
            }
            SpaceEnd::Failed(SpaceDerivationPortError::SpaceGone) => {
                retry.borrow_mut().forget(target);
                report.health.push((target, SpaceHealth::Removed));
            }
            // The owner is shutting down: the queue and its hint stay for the
            // next start, and nothing counts as a fault.
            SpaceEnd::Failed(SpaceDerivationPortError::OwnerClosing) => {}
            SpaceEnd::Failed(SpaceDerivationPortError::QueueFull { retry_after_ms }) => {
                retry.borrow_mut().queue_full(target, now, retry_after_ms);
                report.queue_full += 1;
                report.max_retry_after_ms = report.max_retry_after_ms.max(retry_after_ms);
            }
            SpaceEnd::Failed(SpaceDerivationPortError::NoCredential(reason)) => {
                let delay_ms = retry.borrow_mut().hold(target, now, NO_CREDENTIAL_RETRY_MS);
                report.no_credential += 1;
                debug!(
                    target: "brain_workers::space_consolidation",
                    namespace = target.namespace().raw(),
                    space = %target.space().0,
                    %reason,
                    retry_after_ms = delay_ms,
                    "space consolidation waits for an LLM credential; the queue and its hint are kept",
                );
            }
            SpaceEnd::Failed(
                error @ (SpaceDerivationPortError::Refused(_)
                | SpaceDerivationPortError::Unavailable(_)
                | SpaceDerivationPortError::StepStopped { .. }
                | SpaceDerivationPortError::MissingContributor { .. }),
            ) => {
                let delay_ms = retry.borrow_mut().fault(target, now);
                ledger
                    .metrics
                    .record_failure(ConsolidationFailure::Owner, unix_secs(now));
                report.faults += 1;
                report.health.push((
                    target,
                    SpaceHealth::Fault {
                        retry_after_ms: delay_ms,
                        cause: FaultCause::Owner(error.to_string()),
                    },
                ));
            }
            SpaceEnd::SummaryFailed { failure, attempts } => {
                let delay_ms = retry.borrow_mut().fault(target, now);
                report.faults += 1;
                report.health.push((
                    target,
                    SpaceHealth::Fault {
                        retry_after_ms: delay_ms,
                        cause: FaultCause::Summary { failure, attempts },
                    },
                ));
            }
        }
    }
    report.consolidation_p50_ms = pass.timing.percentile(TimingStage::Consolidation, 50);
    report.consolidation_p95_ms = pass.timing.percentile(TimingStage::Consolidation, 95);
    report
}

/// Load, plan and commit one space's queued memories until the queue is
/// found empty or the pass bounds end the turn.
async fn drain_space(
    port: &dyn SpaceConsolidationPort,
    target: SpaceDerivationTarget,
    ledger: &FailureLedger<'_>,
    now: u64,
    pass: &mut PassBudget<'_>,
    report: &mut ConsolidationPassReport,
) -> SpaceEnd {
    loop {
        if (pass.stop)() || pass.consolidations == 0 {
            return SpaceEnd::Paused;
        }
        let Some(limit) = NonZeroUsize::new(pass.examined.min(MAX_CONSOLIDATION_LOAD)) else {
            return SpaceEnd::Paused;
        };
        let started = Instant::now();
        let graph = match port.load(target, limit).await {
            Ok(graph) => graph,
            Err(error) => return SpaceEnd::Failed(error),
        };
        if graph.loaded().is_empty() {
            return match port.clear_pending(target).await {
                Ok(cleared) => {
                    report.cleared += usize::from(cleared);
                    SpaceEnd::Drained
                }
                Err(error) => SpaceEnd::Failed(error),
            };
        }
        if graph.identity().space() != target.space() || graph.loaded().len() > limit.get() {
            return SpaceEnd::Failed(SpaceDerivationPortError::Refused(
                "the loaded graph names another space or exceeds its limit".into(),
            ));
        }
        let loaded = graph.loaded().len();
        let plan = graph.plan();
        for commit in plan.into_commits(pass.consolidations) {
            let consolidates = commit.consolidates();
            let (members, additional): (&[MemoryId], &[MemoryId]) = match &commit {
                ConsolidationCommit::Settle { memories } => (memories, &[]),
                ConsolidationCommit::Consolidate {
                    cluster,
                    also_settles,
                } => (cluster.sources(), also_settles),
            };
            let observed: Vec<MemoryId> = members.iter().chain(additional).copied().collect();
            let cluster = match &commit {
                ConsolidationCommit::Consolidate {
                    cluster,
                    also_settles,
                } => Some(FailedCluster {
                    sources: cluster.sources().to_vec(),
                    also_settles: also_settles.clone(),
                }),
                ConsolidationCommit::Settle { .. } => None,
            };
            let result = port.commit(target, commit).await;
            let outcome = match result.as_ref() {
                Ok(_) => TimingOutcome::Success,
                Err(ConsolidationCommitError::Owner(
                    SpaceDerivationPortError::QueueFull { .. }
                    | SpaceDerivationPortError::NoCredential(_),
                )) => TimingOutcome::Deferred,
                Err(_) => TimingOutcome::Failed,
            };
            let sample = StageSample {
                elapsed: started.elapsed(),
                outcome,
            };
            for &memory in &observed {
                crate::derivation_probe::memory_stage(
                    &pass.timing,
                    memory,
                    TimingStage::Consolidation,
                    sample,
                );
                port.observe_consolidation(target, memory, sample);
            }
            if let (Ok(_), Some(cluster)) = (&result, &cluster) {
                ledger
                    .clusters
                    .borrow_mut()
                    .forget(target, &cluster.sources);
            }
            match result {
                Ok(ConsolidationApplied::Consolidated(_)) => report.consolidated += 1,
                Ok(ConsolidationApplied::Stale) => report.stale += 1,
                Ok(ConsolidationApplied::Settled) => report.settled += 1,
                Err(ConsolidationCommitError::Owner(error)) => return SpaceEnd::Failed(error),
                Err(ConsolidationCommitError::Summary(failure)) => {
                    match summary_failed(port, target, ledger, now, cluster, failure).await {
                        Ok(given_up) => {
                            report.abandoned += 1;
                            report.health.push((target, given_up));
                        }
                        Err(end) => return end,
                    }
                }
            }
            if consolidates {
                pass.consolidations = pass.consolidations.saturating_sub(1);
            }
        }
        pass.examined = pass.examined.saturating_sub(loaded);
        report.examined += loaded;
    }
}

/// The memories of a consolidating commit.
struct FailedCluster {
    sources: Vec<MemoryId>,
    also_settles: Vec<MemoryId>,
}

/// Counts a failed cluster summary. A cluster whose persistent failures
/// reach [`MAX_CLUSTER_ATTEMPTS`] is given up: its sources and `also_settles`
/// leave the queue in one settle-only commit, answered as
/// `Ok(SpaceHealth::Abandoned)`. Otherwise the space's turn ends as answered.
async fn summary_failed(
    port: &dyn SpaceConsolidationPort,
    target: SpaceDerivationTarget,
    ledger: &FailureLedger<'_>,
    now: u64,
    cluster: Option<FailedCluster>,
    failure: ConsolidationFailure,
) -> Result<SpaceHealth, SpaceEnd> {
    ledger.metrics.record_failure(failure, unix_secs(now));
    let transient = SpaceEnd::SummaryFailed {
        failure,
        attempts: 0,
    };
    let Some(cluster) = cluster.filter(|_| failure.is_persistent()) else {
        return Err(transient);
    };
    let attempts = ledger.clusters.borrow_mut().fail(target, &cluster.sources);
    if attempts < MAX_CLUSTER_ATTEMPTS {
        return Err(SpaceEnd::SummaryFailed { failure, attempts });
    }
    let sources = cluster.sources.len();
    let mut memories = cluster.sources.clone();
    memories.extend(cluster.also_settles);
    match port
        .commit(target, ConsolidationCommit::Settle { memories })
        .await
    {
        Ok(_) => {}
        Err(ConsolidationCommitError::Owner(error)) => return Err(SpaceEnd::Failed(error)),
        Err(ConsolidationCommitError::Summary(failure)) => {
            return Err(SpaceEnd::SummaryFailed { failure, attempts })
        }
    }
    ledger
        .clusters
        .borrow_mut()
        .forget(target, &cluster.sources);
    ledger.metrics.record_abandoned(failure);
    Ok(SpaceHealth::Abandoned {
        failure,
        attempts,
        sources,
    })
}

fn unix_secs(unix_nanos: u64) -> u64 {
    unix_nanos / 1_000_000_000
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
}

/// Consolidates the queued near-duplicates of exact spaces through their
/// owner.
pub struct SpaceConsolidationWorker {
    config: WorkerConfig,
    port: Rc<dyn SpaceConsolidationPort>,
    retry: RefCell<SpaceBackoff>,
    clusters: RefCell<ClusterAttempts>,
    failing: RefCell<FailingSpaces>,
    metrics: Arc<ConsolidationMetrics>,
}

impl SpaceConsolidationWorker {
    pub fn new(port: Rc<dyn SpaceConsolidationPort>) -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::SpaceConsolidation),
            port,
            retry: RefCell::new(SpaceBackoff::default()),
            clusters: RefCell::new(ClusterAttempts::default()),
            failing: RefCell::new(FailingSpaces::default()),
            metrics: Arc::new(ConsolidationMetrics::new()),
        }
    }

    /// Reports failures to `metrics`, shared with the shard's metrics and
    /// admin snapshot.
    #[must_use]
    pub fn with_metrics(mut self, metrics: Arc<ConsolidationMetrics>) -> Self {
        self.metrics = metrics;
        self
    }

    #[must_use]
    pub fn with_config(mut self, config: WorkerConfig) -> Self {
        self.config = config;
        self
    }
}

impl Worker for SpaceConsolidationWorker {
    fn name(&self) -> &'static str {
        WorkerKind::SpaceConsolidation.name()
    }

    fn kind(&self) -> WorkerKind {
        WorkerKind::SpaceConsolidation
    }

    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }

    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(async move {
            let started = Instant::now();
            let deadline = CycleDeadline::new(started, self.config.max_runtime);
            let stop = || ctx.is_shutdown() || deadline.expired();
            let ledger = FailureLedger {
                clusters: &self.clusters,
                metrics: &self.metrics,
            };
            let report = run_consolidation_pass(
                self.port.as_ref(),
                &self.retry,
                &ledger,
                self.config.batch_size,
                now_unix_nanos(),
                &stop,
            )
            .await;
            report.log(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
            let mut failing = self.failing.borrow_mut();
            for (target, health) in report.health {
                failing.observe(target, health);
            }
            Ok(report.examined)
        })
    }
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod fault_level_tests {
    use super::*;

    #[test]
    fn a_transient_provider_failure_logs_info_and_any_other_first_failure_warns() {
        for reason in ConsolidationFailure::ALL {
            let first_level = match reason {
                ConsolidationFailure::ProviderThrottled
                | ConsolidationFailure::ProviderUnavailable => Level::INFO,
                _ => Level::WARN,
            };
            assert_eq!(fault_level(reason, None), first_level, "{reason}");
            for known in ConsolidationFailure::ALL {
                let expected = if reason == known {
                    Level::DEBUG
                } else {
                    first_level
                };
                assert_eq!(
                    fault_level(reason, Some(known)),
                    expected,
                    "{reason} after {known}"
                );
            }
        }
    }
}
