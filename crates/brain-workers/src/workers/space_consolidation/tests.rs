use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use brain_core::{
    EdgeKind, EdgeKindRef, MemoryId, MemoryKind, NamespaceId, NodeRef, SessionId, SpaceId,
    SubjectId, TrustTier,
};
use brain_metadata::tables::edge::{
    link, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use brain_metadata::tables::memory::{flags, MemoryMetadata, MemorySubject, MEMORIES_TABLE};
use brain_metadata::tables::scope::RowScope;
use brain_metadata::MetadataDb;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use futures_lite::future::block_on;

use super::*;
use crate::workers::space_backoff::FAULT_BACKOFF_BASE_MS;

const NS: u32 = 7;
const NOW: u64 = 1_700_000_000_000_000_000;
const MS: u64 = 1_000_000;

fn mem(slot: u64) -> MemoryId {
    MemoryId::pack(NS, slot, 1)
}

fn subject(byte: u8) -> Option<SubjectId> {
    Some(SubjectId::from_bytes([byte; 16]))
}

fn identity(generation: u8) -> SpaceIdentity {
    SpaceIdentity::new(
        NamespaceUuid::from_bytes([1; 16]),
        SpaceId::from([0x5A; 16]),
        uuid::Uuid::from_bytes([generation; 16]),
    )
    .unwrap()
}

fn target() -> SpaceDerivationTarget {
    SpaceDerivationTarget::new(NamespaceId::from(NS), SpaceId::from([0x5A; 16]))
}

/// A candidate of subject 1 whose peers are `(slot, weight)`.
fn candidate(peers: &[(u64, f32)]) -> ConsolidationFacts {
    candidate_of(subject(1), peers)
}

fn candidate_of(subject: Option<SubjectId>, peers: &[(u64, f32)]) -> ConsolidationFacts {
    ConsolidationFacts::Candidate(Candidate::new(
        subject,
        peers
            .iter()
            .map(|(slot, weight)| SimilarPeer::new(mem(*slot), *weight))
            .collect(),
    ))
}

fn graph(loaded: &[u64], nodes: Vec<(u64, ConsolidationFacts)>) -> ConsolidationGraph {
    let nodes: BTreeMap<MemoryId, ConsolidationFacts> = nodes
        .into_iter()
        .map(|(slot, facts)| (mem(slot), facts))
        .collect();
    ConsolidationGraph::read(
        identity(1),
        loaded.iter().copied().map(mem).collect(),
        |memory| {
            Ok::<_, ()>(
                nodes
                    .get(&memory)
                    .cloned()
                    .unwrap_or(ConsolidationFacts::Ineligible),
            )
        },
    )
    .unwrap()
}

fn sources(plan: &ConsolidationPlan) -> Vec<Vec<u64>> {
    plan.clusters()
        .iter()
        .map(|cluster| cluster.sources().iter().map(|m| m.slot()).collect())
        .collect()
}

/// A ring of `n` memories, each the strongest peer of its two ring
/// neighbours.
fn ring(n: u64) -> Vec<(u64, ConsolidationFacts)> {
    (0..n)
        .map(|i| {
            let (prev, next) = ((i + n - 1) % n, (i + 1) % n);
            (i, candidate(&[(prev, 0.95), (next, 0.95)]))
        })
        .collect()
}

#[test]
fn components_bounded_and_same_subject() {
    let all: Vec<u64> = (0..10).collect();
    let plan = graph(&all, ring(10)).plan();
    let clusters = sources(&plan);
    assert!(!clusters.is_empty());
    for cluster in &clusters {
        assert!((MIN_CLUSTER_SOURCES..=MAX_CLUSTER_SOURCES).contains(&cluster.len()));
    }
    let members: BTreeSet<u64> = clusters.iter().flatten().copied().collect();
    assert_eq!(
        members.len(),
        clusters.iter().map(Vec::len).sum::<usize>(),
        "a memory is in at most one cluster"
    );
    assert_eq!(clusters[0].len(), MAX_CLUSTER_SOURCES);

    // Mutual nearest neighbours of different subjects never cluster.
    let plan = graph(
        &[1, 2],
        vec![
            (1, candidate_of(subject(1), &[(2, 0.97)])),
            (2, candidate_of(subject(2), &[(1, 0.97)])),
        ],
    )
    .plan();
    assert!(plan.clusters().is_empty());
    assert_eq!(plan.unclustered(), &[mem(1), mem(2)]);
}

#[test]
fn clusters_need_mutual_strong_neighbours() {
    // 1 names 2 as nearest, but 2's three nearest are stronger others.
    let plan = graph(
        &[1],
        vec![
            (1, candidate(&[(2, 0.9)])),
            (2, candidate(&[(3, 0.99), (4, 0.98), (5, 0.97), (1, 0.9)])),
        ],
    )
    .plan();
    assert!(plan.clusters().is_empty());

    // A mutual strong pair clusters even when only one end was loaded.
    let plan = graph(
        &[1],
        vec![(1, candidate(&[(2, 0.9)])), (2, candidate(&[(1, 0.9)]))],
    )
    .plan();
    assert_eq!(sources(&plan), vec![vec![1, 2]]);
    assert!(plan.unclustered().is_empty());
}

#[test]
fn ineligible_memories_never_cluster() {
    let plan = graph(
        &[1, 3],
        vec![
            (1, candidate(&[(2, 0.95), (3, 0.94)])),
            (2, ConsolidationFacts::Ineligible),
            (3, candidate(&[(1, 0.94)])),
        ],
    )
    .plan();
    assert_eq!(sources(&plan), vec![vec![1, 3]]);
}

#[test]
fn graph_reads_loaded_memories_and_their_nearest_neighbours_once() {
    let reads = RefCell::new(Vec::new());
    let nodes: BTreeMap<MemoryId, ConsolidationFacts> = [
        (mem(1), candidate(&[(2, 0.95)])),
        (mem(2), candidate(&[(1, 0.95)])),
        (mem(4), ConsolidationFacts::Ineligible),
    ]
    .into_iter()
    .collect();
    let graph = ConsolidationGraph::read(identity(1), vec![mem(1), mem(2), mem(4)], |memory| {
        reads.borrow_mut().push(memory.slot());
        Ok::<_, ()>(
            nodes
                .get(&memory)
                .cloned()
                .unwrap_or(ConsolidationFacts::Ineligible),
        )
    })
    .unwrap();
    // Only related peers are candidates' neighbours; 2 is read once.
    assert_eq!(*reads.borrow(), vec![1, 2, 4]);
    assert_eq!(graph.loaded(), &[mem(1), mem(2), mem(4)]);
}

#[test]
fn deterministic_request_id_repeat() {
    let a = consolidation_request_id(identity(1), &[mem(3), mem(1), mem(2)]);
    let b = consolidation_request_id(identity(1), &[mem(1), mem(2), mem(3)]);
    assert_eq!(a, b);
    assert_ne!(
        a,
        consolidation_request_id(identity(2), &[mem(1), mem(2), mem(3)])
    );
    assert_ne!(a, consolidation_request_id(identity(1), &[mem(1), mem(2)]));

    let nodes = || vec![(1, candidate(&[(2, 0.9)])), (2, candidate(&[(1, 0.9)]))];
    let first = graph(&[1, 2], nodes()).plan();
    let again = graph(&[2, 1], nodes()).plan();
    assert_eq!(first.clusters(), again.clusters());
    assert_eq!(first.clusters()[0].request_id(), b_of(&[1, 2]));
}

fn b_of(slots: &[u64]) -> RequestId {
    consolidation_request_id(
        identity(1),
        &slots.iter().copied().map(mem).collect::<Vec<_>>(),
    )
}

#[test]
fn first_commit_settles_every_unclustered_loaded_memory() {
    let nodes = vec![
        (1, candidate(&[(2, 0.9)])),
        (2, candidate(&[(1, 0.9)])),
        (3, candidate(&[(4, 0.92)])),
        (4, candidate(&[(3, 0.92)])),
        (5, ConsolidationFacts::Ineligible),
        (6, candidate(&[])),
    ];
    let plan = graph(&[1, 3, 5, 6], nodes).plan();
    let commits = plan.into_commits(2);
    let cluster = |slots: &[u64]| {
        ConsolidationCluster::new(identity(1), slots.iter().copied().map(mem).collect())
    };
    assert_eq!(
        commits,
        vec![
            ConsolidationCommit::Consolidate {
                cluster: cluster(&[1, 2]),
                also_settles: vec![mem(5), mem(6)],
            },
            ConsolidationCommit::Consolidate {
                cluster: cluster(&[3, 4]),
                also_settles: Vec::new(),
            },
        ]
    );
}

#[test]
fn clusters_past_the_budget_stay_queued() {
    let nodes = vec![
        (1, candidate(&[(2, 0.9)])),
        (2, candidate(&[(1, 0.9)])),
        (3, candidate(&[(4, 0.92)])),
        (4, candidate(&[(3, 0.92)])),
        (5, ConsolidationFacts::Ineligible),
    ];
    let commits = graph(&[1, 3, 5], nodes).plan().into_commits(1);
    let settled: BTreeSet<u64> = commits
        .iter()
        .flat_map(|commit| match commit {
            ConsolidationCommit::Consolidate {
                cluster,
                also_settles,
            } => cluster
                .sources()
                .iter()
                .chain(also_settles)
                .copied()
                .collect::<Vec<_>>(),
            ConsolidationCommit::Settle { memories } => memories.clone(),
        })
        .map(|m| m.slot())
        .collect();
    assert_eq!(commits.len(), 1);
    assert_eq!(settled, BTreeSet::from([1, 2, 5]));
}

#[test]
fn a_plan_without_clusters_settles_in_one_settle_commit() {
    let plan = graph(
        &[1, 2],
        vec![(1, candidate(&[])), (2, ConsolidationFacts::Ineligible)],
    )
    .plan();
    assert_eq!(
        plan.into_commits(4),
        vec![ConsolidationCommit::Settle {
            memories: vec![mem(1), mem(2)]
        }]
    );
    assert!(graph(&[], Vec::new()).plan().into_commits(4).is_empty());
}

// ---------------------------------------------------------------------------
// Snapshot reads.
// ---------------------------------------------------------------------------

fn space() -> SpaceId {
    SpaceId::from([0x5A; 16])
}

fn row(memory: MemoryId, kind: MemoryKind, subject: u8) -> MemoryMetadata {
    MemoryMetadata::new_active(
        memory,
        NamespaceId::from(NS),
        space(),
        SessionId::NONE,
        memory.slot(),
        memory.version(),
        Some(MemorySubject::new(SubjectId::from_bytes([subject; 16])).unwrap()),
        TrustTier::Observed,
        kind,
        [0; 16],
        0.5,
        16,
        NOW,
    )
}

fn put(db: &MetadataDb, rows: &[MemoryMetadata], edges: &[(u64, EdgeKind, u64, f32)]) {
    let wtxn = db.write_txn().unwrap();
    {
        let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
        for row in rows {
            memories.insert(row.memory_id_bytes, row.clone()).unwrap();
        }
        let mut forward = wtxn.open_table(EDGES_TABLE).unwrap();
        let mut reverse = wtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
        for (from, kind, to, weight) in edges {
            link(
                &mut forward,
                &mut reverse,
                NodeRef::Memory(mem(*from)),
                EdgeKindRef::Builtin(*kind),
                NodeRef::Memory(mem(*to)),
                zero_disambiguator(),
                &EdgeData::new(*weight, 1, 2, NOW),
            )
            .unwrap();
        }
    }
    wtxn.commit().unwrap();
}

/// A full calibration of the rows' model whose bar lies just below
/// `least_related`.
fn calibrate(db: &MetadataDb, least_related: f32) {
    use brain_core::similarity_calibration::{SimilarityPopulation, SAMPLE};
    let bar = f32::from_bits(least_related.to_bits() - 1);
    let samples: Vec<_> = (0..SAMPLE as u64)
        .map(|draw| brain_metadata::PairSample::new(bar, draw))
        .collect();
    let wtxn = db.write_txn().unwrap();
    brain_metadata::observe_calibration(&wtxn, [0; 16], SimilarityPopulation::MemoryText, &samples)
        .unwrap();
    wtxn.commit().unwrap();
}

#[test]
fn reader_relates_only_peers_above_the_calibrated_bar() {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    put(
        &db,
        &[
            row(mem(1), MemoryKind::Episodic, 1),
            row(mem(2), MemoryKind::Episodic, 1),
            row(mem(3), MemoryKind::Episodic, 1),
        ],
        &[
            (1, EdgeKind::SimilarTo, 2, 0.85),
            (1, EdgeKind::SimilarTo, 3, 0.95),
        ],
    );
    calibrate(&db, 0.9);
    assert_eq!(read_facts(&db, 1), candidate(&[(3, 0.95)]));
}

fn read_facts(db: &MetadataDb, slot: u64) -> ConsolidationFacts {
    let rtxn = db.read_txn().unwrap();
    let reader =
        ConsolidationReader::open(&rtxn, RowScope::new(NamespaceId::from(NS), space())).unwrap();
    reader.facts(mem(slot)).unwrap()
}

#[test]
fn reader_finds_candidates_and_skips_consolidated_sources() {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("records.redb")).unwrap();
    let mut forgotten = row(mem(9), MemoryKind::Consolidated, 1);
    forgotten.flags &= !flags::ACTIVE;
    put(
        &db,
        &[
            row(mem(1), MemoryKind::Episodic, 1),
            row(mem(2), MemoryKind::Episodic, 1),
            row(mem(3), MemoryKind::Episodic, 1),
            row(mem(4), MemoryKind::Semantic, 1),
            row(mem(5), MemoryKind::Episodic, 1),
            row(mem(8), MemoryKind::Consolidated, 1),
            forgotten,
        ],
        &[
            (1, EdgeKind::SimilarTo, 2, 0.9),
            (3, EdgeKind::SimilarTo, 1, 0.95),
            (8, EdgeKind::DerivedFrom, 2, 1.0),
            (9, EdgeKind::DerivedFrom, 5, 1.0),
            (1, EdgeKind::DerivedFrom, 3, 1.0),
        ],
    );
    // While the calibration is cold no peer is related.
    assert_eq!(read_facts(&db, 1), candidate(&[]));
    calibrate(&db, 0.9);
    // Both related SimilarTo edges of 1 are read, strongest first.
    assert_eq!(read_facts(&db, 1), candidate(&[(3, 0.95), (2, 0.9)]));
    // 2 derives into an active Consolidated memory.
    assert_eq!(read_facts(&db, 2), ConsolidationFacts::Ineligible);
    // 3 derives only into an Episodic memory.
    assert_eq!(read_facts(&db, 3), candidate(&[(1, 0.95)]));
    // Semantic memories and absent memories are not candidates.
    assert_eq!(read_facts(&db, 4), ConsolidationFacts::Ineligible);
    assert_eq!(read_facts(&db, 6), ConsolidationFacts::Ineligible);
    // A forgotten Consolidated memory releases its sources.
    assert_eq!(read_facts(&db, 5), candidate(&[]));
}

// ---------------------------------------------------------------------------
// The pass.
// ---------------------------------------------------------------------------

/// An owner holding one space's queue and the graph each load answers.
#[derive(Default)]
struct FakeOwner {
    pending: RefCell<Vec<SpaceDerivationTarget>>,
    queue: RefCell<BTreeSet<u64>>,
    nodes: RefCell<BTreeMap<MemoryId, ConsolidationFacts>>,
    commits: RefCell<Vec<ConsolidationCommit>>,
    fail_commit: Cell<Option<ConsolidationCommitError>>,
    /// Every consolidating commit fails its summary with this reason.
    fail_summaries: Cell<Option<ConsolidationFailure>>,
    cleared: Cell<usize>,
    loads: Cell<usize>,
    /// Every memory a commit's outcome was observed for, in order.
    observed: RefCell<Vec<MemoryId>>,
}

impl FakeOwner {
    fn with(queue: &[u64], nodes: Vec<(u64, ConsolidationFacts)>) -> Self {
        let owner = Self::default();
        owner.pending.borrow_mut().push(target());
        owner.queue.borrow_mut().extend(queue.iter().copied());
        owner
            .nodes
            .borrow_mut()
            .extend(nodes.into_iter().map(|(slot, facts)| (mem(slot), facts)));
        owner
    }
}

impl SpaceConsolidationPort for FakeOwner {
    fn observe_consolidation(&self, _: SpaceDerivationTarget, memory: MemoryId, _: StageSample) {
        self.observed.borrow_mut().push(memory);
    }

    fn pending_spaces(&self, _: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
        Box::pin(async move { Ok(self.pending.borrow().clone()) })
    }

    fn load(
        &self,
        _: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, ConsolidationGraph> {
        Box::pin(async move {
            self.loads.set(self.loads.get() + 1);
            let loaded: Vec<MemoryId> = self
                .queue
                .borrow()
                .iter()
                .take(limit.get())
                .copied()
                .map(mem)
                .collect();
            let nodes = self.nodes.borrow();
            ConsolidationGraph::read(identity(1), loaded, |memory| {
                Ok(nodes
                    .get(&memory)
                    .cloned()
                    .unwrap_or(ConsolidationFacts::Ineligible))
            })
        })
    }

    fn commit(&self, _: SpaceDerivationTarget, commit: ConsolidationCommit) -> CommitFuture<'_> {
        Box::pin(async move {
            if let Some(error) = self.fail_commit.take() {
                return Err(error);
            }
            if let (Some(failure), true) = (self.fail_summaries.get(), commit.consolidates()) {
                return Err(ConsolidationCommitError::Summary(failure));
            }
            let (settles, applied) = match &commit {
                ConsolidationCommit::Consolidate {
                    cluster,
                    also_settles,
                } => (
                    cluster
                        .sources()
                        .iter()
                        .chain(also_settles)
                        .copied()
                        .collect::<Vec<_>>(),
                    ConsolidationApplied::Consolidated(mem(1_000 + cluster.sources()[0].slot())),
                ),
                ConsolidationCommit::Settle { memories } => {
                    (memories.clone(), ConsolidationApplied::Settled)
                }
            };
            for memory in settles {
                self.queue.borrow_mut().remove(&memory.slot());
            }
            self.commits.borrow_mut().push(commit);
            Ok(applied)
        })
    }

    fn clear_pending(&self, _: SpaceDerivationTarget) -> PortFuture<'_, bool> {
        Box::pin(async move {
            let empty = self.queue.borrow().is_empty();
            if empty {
                self.pending.borrow_mut().clear();
                self.cleared.set(self.cleared.get() + 1);
            }
            Ok(empty)
        })
    }
}

/// The failure state a worker keeps across passes.
#[derive(Default)]
struct Ledger {
    clusters: RefCell<ClusterAttempts>,
    metrics: ConsolidationMetrics,
}

impl Ledger {
    fn view(&self) -> FailureLedger<'_> {
        FailureLedger {
            clusters: &self.clusters,
            metrics: &self.metrics,
        }
    }
}

fn pass_at(
    owner: &dyn SpaceConsolidationPort,
    retry: &RefCell<SpaceBackoff>,
    ledger: &Ledger,
    now: u64,
) -> ConsolidationPassReport {
    block_on(run_consolidation_pass(
        owner,
        retry,
        &ledger.view(),
        64,
        now,
        &|| false,
    ))
}

fn pass(
    owner: &FakeOwner,
    retry: &RefCell<SpaceBackoff>,
    budget: usize,
) -> ConsolidationPassReport {
    let ledger = Ledger::default();
    block_on(run_consolidation_pass(
        owner,
        retry,
        &ledger.view(),
        budget,
        NOW,
        &|| false,
    ))
}

fn unavailable(reason: &str) -> Option<ConsolidationCommitError> {
    Some(ConsolidationCommitError::Owner(
        SpaceDerivationPortError::Unavailable(reason.into()),
    ))
}

fn pairs() -> Vec<(u64, ConsolidationFacts)> {
    vec![
        (1, candidate(&[(2, 0.9)])),
        (2, candidate(&[(1, 0.9)])),
        (3, candidate(&[(4, 0.92)])),
        (4, candidate(&[(3, 0.92)])),
    ]
}

#[test]
fn pass_consolidates_settles_and_clears_the_hint() {
    let owner = FakeOwner::with(&[1, 2, 3, 4, 7], pairs());
    let retry = RefCell::new(SpaceBackoff::default());
    let report = pass(&owner, &retry, 64);
    assert_eq!(report.consolidated, 2);
    assert_eq!(report.examined, 5);
    assert_eq!(report.cleared, 1);
    assert!(owner.queue.borrow().is_empty());
    assert!(owner.pending.borrow().is_empty());
    assert_eq!(owner.commits.borrow().len(), 2);
}

/// A full load whose cluster also holds neighbours outside the loaded set
/// commits more memories than one load reads: every one of them is settled and
/// observed.
#[test]
fn a_cluster_with_unloaded_neighbours_and_a_full_load_settles_and_observes_every_memory() {
    let clique = MUTUAL_NEIGHBOURS as u64 + 1;
    let mut nodes: Vec<(u64, ConsolidationFacts)> = (0..clique)
        .map(|slot| {
            let peers: Vec<(u64, f32)> = (0..clique)
                .filter(|peer| *peer != slot)
                .map(|peer| (peer, 0.95))
                .collect();
            (slot, candidate(&peers))
        })
        .collect();
    let unclustered: Vec<u64> = (0..MAX_CONSOLIDATION_LOAD as u64 - 1)
        .map(|i| 1_000 + i)
        .collect();
    nodes.extend(unclustered.iter().map(|&slot| (slot, candidate(&[]))));
    let mut queue = vec![0];
    queue.extend(&unclustered);
    let owner = FakeOwner::with(&queue, nodes);
    let retry = RefCell::new(SpaceBackoff::default());

    let report = pass(&owner, &retry, 64);

    assert_eq!(report.consolidated, 1);
    assert!(owner.queue.borrow().is_empty());
    let commits = owner.commits.borrow();
    let ConsolidationCommit::Consolidate {
        cluster,
        also_settles,
    } = &commits[0]
    else {
        panic!("the first commit consolidates the cluster");
    };
    assert_eq!(cluster.sources(), (0..clique).map(mem).collect::<Vec<_>>());
    assert_eq!(
        *also_settles,
        unclustered.iter().copied().map(mem).collect::<Vec<_>>()
    );
    assert!(cluster.sources().len() + also_settles.len() > MAX_CONSOLIDATION_LOAD);
    let expected: Vec<MemoryId> = cluster
        .sources()
        .iter()
        .chain(also_settles)
        .copied()
        .collect();
    assert_eq!(*owner.observed.borrow(), expected);
}

#[test]
fn pass_stops_at_the_consolidation_budget_and_keeps_the_rest_queued() {
    let mut nodes = pairs();
    for base in [5u64, 7, 9] {
        nodes.push((base, candidate(&[(base + 1, 0.9)])));
        nodes.push((base + 1, candidate(&[(base, 0.9)])));
    }
    let owner = FakeOwner::with(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], nodes);
    let retry = RefCell::new(SpaceBackoff::default());
    let report = pass(&owner, &retry, 64);
    assert_eq!(report.consolidated, CONSOLIDATIONS_PER_CYCLE);
    assert_eq!(report.cleared, 0);
    assert_eq!(*owner.queue.borrow(), BTreeSet::from([9, 10]));
    assert_eq!(owner.pending.borrow().len(), 1, "the hint stays");
}

#[test]
fn failed_commit_keeps_the_queue_and_defers_the_space() {
    let owner = FakeOwner::with(&[1, 2], pairs());
    owner.fail_commit.set(unavailable("commit lane"));
    let retry = RefCell::new(SpaceBackoff::default());
    let report = pass(&owner, &retry, 64);
    assert_eq!(report.faults, 1);
    assert_eq!(report.cleared, 0);
    assert_eq!(*owner.queue.borrow(), BTreeSet::from([1, 2]));
    assert!(!retry.borrow().space_due(target(), NOW));
    assert!(retry
        .borrow()
        .space_due(target(), NOW + u64::from(FAULT_BACKOFF_BASE_MS) * MS));

    // A pass before the retry instant does not reach the space.
    let loads = owner.loads.get();
    let report = pass(&owner, &retry, 64);
    assert_eq!(report.backing_off, 1);
    assert_eq!(owner.loads.get(), loads);
}

#[test]
fn missing_credential_is_no_fault_and_waits_its_long_delay() {
    let owner = FakeOwner::with(&[1, 2], pairs());
    owner.fail_commit.set(Some(ConsolidationCommitError::Owner(
        SpaceDerivationPortError::NoCredential(
            "namespace `acme` has no LLM provider credential".into(),
        ),
    )));
    let retry = RefCell::new(SpaceBackoff::default());
    let report = pass(&owner, &retry, 64);
    assert_eq!((report.no_credential, report.faults), (1, 0));
    assert_eq!(*owner.queue.borrow(), BTreeSet::from([1, 2]));
    assert_eq!(owner.pending.borrow().len(), 1, "the hint stays");
    let wait = u64::from(NO_CREDENTIAL_RETRY_MS) * MS;
    assert!(wait >= 15 * 60_000 * MS);
    assert!(!retry.borrow().space_due(target(), NOW + wait - 1));
    assert!(retry.borrow().space_due(target(), NOW + wait));

    // A fault after the credential arrives starts at the first fault delay.
    owner.fail_commit.set(unavailable("commit lane"));
    let later = NOW + wait;
    let report = pass_at(&owner, &retry, &Ledger::default(), later);
    assert_eq!(report.faults, 1);
    assert!(retry
        .borrow()
        .space_due(target(), later + u64::from(FAULT_BACKOFF_BASE_MS) * MS));
}

#[test]
fn full_write_queue_defers_until_its_retry_hint() {
    let owner = FakeOwner::with(&[1, 2], pairs());
    owner.fail_commit.set(Some(ConsolidationCommitError::Owner(
        SpaceDerivationPortError::QueueFull {
            retry_after_ms: 250,
        },
    )));
    let retry = RefCell::new(SpaceBackoff::default());
    let report = pass(&owner, &retry, 64);
    assert_eq!(report.queue_full, 1);
    assert_eq!(report.max_retry_after_ms, 250);
    assert!(!retry.borrow().space_due(target(), NOW + 249 * MS));
    assert!(retry.borrow().space_due(target(), NOW + 250 * MS));
}

#[test]
fn load_answering_another_space_is_refused() {
    struct Elsewhere(FakeOwner);
    impl SpaceConsolidationPort for Elsewhere {
        fn pending_spaces(&self, l: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
            self.0.pending_spaces(l)
        }
        fn load(
            &self,
            _: SpaceDerivationTarget,
            _: NonZeroUsize,
        ) -> PortFuture<'_, ConsolidationGraph> {
            Box::pin(async move {
                let other = SpaceIdentity::new(
                    NamespaceUuid::from_bytes([1; 16]),
                    SpaceId::from([0x6B; 16]),
                    uuid::Uuid::from_bytes([1; 16]),
                )
                .unwrap();
                ConsolidationGraph::read(other, vec![mem(1)], |_| {
                    Ok(ConsolidationFacts::Ineligible)
                })
            })
        }
        fn commit(&self, t: SpaceDerivationTarget, c: ConsolidationCommit) -> CommitFuture<'_> {
            self.0.commit(t, c)
        }
        fn clear_pending(&self, t: SpaceDerivationTarget) -> PortFuture<'_, bool> {
            self.0.clear_pending(t)
        }
    }
    let owner = Elsewhere(FakeOwner::with(&[1], Vec::new()));
    let retry = RefCell::new(SpaceBackoff::default());
    let report = pass_at(&owner, &retry, &Ledger::default(), NOW);
    assert_eq!(report.faults, 1);
    assert!(owner.0.commits.borrow().is_empty());
}

#[test]
fn consolidation_faults_back_off_and_log_only_transitions() {
    use std::sync::{Arc, Mutex};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Level, Metadata, Subscriber};

    struct HealthEvents(Arc<Mutex<Vec<Level>>>);

    impl Subscriber for HealthEvents {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.is_event()
                && metadata.target() == "brain_workers::space_consolidation"
                && *metadata.level() <= Level::INFO
        }

        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }

        fn record(&self, _: &Id, _: &Record<'_>) {}
        fn record_follows_from(&self, _: &Id, _: &Id) {}
        fn enter(&self, _: &Id) {}
        fn exit(&self, _: &Id) {}

        fn event(&self, event: &Event<'_>) {
            self.0.lock().unwrap().push(*event.metadata().level());
        }
    }

    let owner = FakeOwner::with(&[1, 2], pairs());
    let fail_next_commit = || owner.fail_commit.set(unavailable("commit lane"));
    let retry = RefCell::new(SpaceBackoff::default());
    let events = Arc::new(Mutex::new(Vec::new()));
    let _subscriber = tracing::subscriber::set_default(HealthEvents(events.clone()));
    let mut failing = FailingSpaces::default();
    let ledger = Ledger::default();
    let mut run_at = |now| {
        let report = pass_at(&owner, &retry, &ledger, now);
        for (target, health) in report.health {
            failing.observe(target, health);
        }
        (report.faults, report.backing_off)
    };
    let base = u64::from(FAULT_BACKOFF_BASE_MS) * MS;

    fail_next_commit();
    assert_eq!(run_at(NOW), (1, 0));
    assert_eq!(run_at(NOW + base - 1), (0, 1));
    fail_next_commit();
    assert_eq!(run_at(NOW + base), (1, 0));
    assert_eq!(run_at(NOW + 3 * base - 1), (0, 1));
    assert_eq!(*events.lock().unwrap(), [Level::WARN]);

    assert_eq!(run_at(NOW + 3 * base), (0, 0));
    failing.observe(target(), SpaceHealth::Recovered);
    assert_eq!(*events.lock().unwrap(), [Level::WARN, Level::INFO]);
    assert!(owner.pending.borrow().is_empty());
}

#[test]
fn a_persistent_summary_failure_is_counted_and_gives_the_cluster_up_after_bounded_attempts() {
    let owner = FakeOwner::with(&[1, 2, 7], pairs());
    owner
        .fail_summaries
        .set(Some(ConsolidationFailure::Truncated));
    let retry = RefCell::new(SpaceBackoff::default());
    let ledger = Ledger::default();
    let base = u64::from(FAULT_BACKOFF_BASE_MS) * MS;

    // Each attempt before the last fails, keeps the queue and defers the space.
    for (attempt, at) in [(1, NOW), (2, NOW + base)] {
        let report = pass_at(&owner, &retry, &ledger, at);
        assert_eq!((report.faults, report.abandoned), (1, 0));
        assert_eq!(*owner.queue.borrow(), BTreeSet::from([1, 2, 7]));
        assert_eq!(
            report.health,
            [(
                target(),
                SpaceHealth::Fault {
                    retry_after_ms: FAULT_BACKOFF_BASE_MS << (attempt - 1),
                    cause: FaultCause::Summary {
                        failure: ConsolidationFailure::Truncated,
                        attempts: attempt,
                    },
                },
            )]
        );
    }

    // The last attempt gives the cluster up: its memories and the commit's
    // other loaded memories leave the queue, and the hint clears.
    let report = pass_at(&owner, &retry, &ledger, NOW + 3 * base);
    assert_eq!((report.faults, report.abandoned), (0, 1));
    assert_eq!(
        report.health[0],
        (
            target(),
            SpaceHealth::Abandoned {
                failure: ConsolidationFailure::Truncated,
                attempts: MAX_CLUSTER_ATTEMPTS,
                sources: 2,
            },
        )
    );
    assert!(owner.queue.borrow().is_empty());
    assert!(owner.pending.borrow().is_empty(), "the hint clears");
    assert_eq!(
        owner.commits.borrow().as_slice(),
        [ConsolidationCommit::Settle {
            memories: vec![mem(1), mem(2), mem(7)],
        }]
    );

    let metrics = ledger.metrics.snapshot();
    assert_eq!(
        metrics.failures(ConsolidationFailure::Truncated),
        u64::from(MAX_CLUSTER_ATTEMPTS)
    );
    assert_eq!(metrics.total_failures(), u64::from(MAX_CLUSTER_ATTEMPTS));
    assert_eq!(metrics.abandoned(ConsolidationFailure::Truncated), 1);
    assert_eq!(
        metrics.last_failure(),
        Some((
            ConsolidationFailure::Truncated,
            (NOW + 3 * base) / 1_000_000_000
        ))
    );

    // Nothing is retried after the cluster was given up.
    let loads = owner.loads.get();
    let report = pass_at(&owner, &retry, &ledger, NOW + 3_600 * 1_000 * MS);
    assert_eq!(report.spaces, 0);
    assert_eq!(owner.loads.get(), loads);
}

#[test]
fn a_transient_summary_failure_defers_the_space_and_never_gives_the_cluster_up() {
    let owner = FakeOwner::with(&[1, 2], pairs());
    owner
        .fail_summaries
        .set(Some(ConsolidationFailure::ProviderUnavailable));
    let retry = RefCell::new(SpaceBackoff::default());
    let ledger = Ledger::default();
    let minute = 60_000 * MS;
    for step in 0..2 * u64::from(MAX_CLUSTER_ATTEMPTS) {
        let report = pass_at(&owner, &retry, &ledger, NOW + step * minute);
        assert_eq!((report.faults, report.abandoned), (1, 0));
    }
    assert_eq!(*owner.queue.borrow(), BTreeSet::from([1, 2]));
    assert!(owner.commits.borrow().is_empty());
    let metrics = ledger.metrics.snapshot();
    assert_eq!(
        metrics.failures(ConsolidationFailure::ProviderUnavailable),
        2 * u64::from(MAX_CLUSTER_ATTEMPTS)
    );
    assert_eq!(
        metrics.abandoned(ConsolidationFailure::ProviderUnavailable),
        0
    );
}

#[test]
fn a_cluster_that_consolidates_forgets_its_failed_attempts() {
    let owner = FakeOwner::with(&[1, 2], pairs());
    owner
        .fail_summaries
        .set(Some(ConsolidationFailure::EmptyReply));
    let retry = RefCell::new(SpaceBackoff::default());
    let ledger = Ledger::default();
    let base = u64::from(FAULT_BACKOFF_BASE_MS) * MS;
    pass_at(&owner, &retry, &ledger, NOW);
    pass_at(&owner, &retry, &ledger, NOW + base);

    owner.fail_summaries.set(None);
    let report = pass_at(&owner, &retry, &ledger, NOW + 3 * base);
    assert_eq!(report.consolidated, 1);
    let attempts = ledger
        .clusters
        .borrow_mut()
        .fail(target(), &[mem(1), mem(2)]);
    assert_eq!(attempts, 1, "a fresh count after the cluster consolidated");
}

#[test]
fn an_owner_fault_is_counted_under_the_owner_reason() {
    let owner = FakeOwner::with(&[1, 2], pairs());
    owner.fail_commit.set(unavailable("commit lane"));
    let ledger = Ledger::default();
    let report = pass_at(&owner, &RefCell::default(), &ledger, NOW);
    assert_eq!(
        report.health,
        [(
            target(),
            SpaceHealth::Fault {
                retry_after_ms: FAULT_BACKOFF_BASE_MS,
                cause: FaultCause::Owner("space derivation unavailable: commit lane".into()),
            },
        )]
    );
    assert_eq!(
        ledger
            .metrics
            .snapshot()
            .failures(ConsolidationFailure::Owner),
        1
    );
}

#[test]
fn cluster_attempts_forget_the_oldest_cluster_past_capacity() {
    let mut attempts = ClusterAttempts::default();
    for slot in 0..=CLUSTER_ATTEMPTS_CAPACITY as u64 {
        attempts.fail(target(), &[mem(slot)]);
    }
    assert_eq!(
        attempts.fail(target(), &[mem(0)]),
        1,
        "the oldest was forgotten"
    );
    assert_eq!(
        attempts.fail(target(), &[mem(CLUSTER_ATTEMPTS_CAPACITY as u64)]),
        2
    );
}
