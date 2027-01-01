//! Exact-space derivation through the extractor's public seams: what the
//! owner is asked, in what order, and what the owner settles for each memory.
//!
//! The worker runs whole cycles (`Worker::run_cycle`) against a recording
//! owner ([`support::Owner`]) and scripted detection and composition. Every
//! test reads its oracle back from the owner's call log, queue and
//! settlement log, and the composer's request log, never from the cycle's
//! return value alone. The owner's settlement is a write's durable progress
//! record; the worker publishes no per-stage event.
//!
//! Guarantees proved here:
//! - **Forgotten while queued:** a `Stale` row settles through `commit_stale`
//!   in record-sized chunks, before any active row of its space commits, is
//!   never composed, and settles exactly once across a partial answer, an
//!   over-long answer and a shutdown between chunks.
//! - **Forgotten during composition:** a member the owner answers stale is
//!   not composed a second time and settles once, through `commit_stale`.
//! - **Settlement:** exactly one settlement per memory, in its owning space;
//!   an abandoned member settles abandoned, naming the stage that failed; a
//!   deferred member and a full owner queue settle nothing until the member
//!   commits.
//! - **Tenant credentials:** without an operator composer override, every
//!   memory is composed under its own namespace's credential and no other.
//! - **Retry budget and lost answers:** the attempt budget holds across a
//!   worker restart, and a batch the owner committed but whose answer was
//!   lost is never committed again.
//! - **No revision-0 row:** an attempt context refuses source revision 0, so
//!   every row that reaches a lane carries a write origin.
//!
//! Suspected bugs are asserted as the correct behaviour and marked
//! `#[ignore = "bug: …"]`; each is listed in
//! `.work/findings/367-brain-db-deep-tests-bugs.md`.

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use brain_core::commit_counts::HeldBack;
use brain_core::conflict_key::ConflictKeys;
use brain_core::nodes::assertion_derivation::{
    AssertionSchema, CandidateOutcome, ComposeFailure, ComposeReason, ComposeRefusal,
    ComposedAssertions, ComposedCandidate, DerivationAttemptContext, DerivationError,
    DerivationGeneration, DerivationKey, DetectFailure, DetectedMatch, DetectedSpans,
    DetectionLabel, DetectionLabelGroup, DetectionLabelId, FactFieldPath, LabelGroupKind,
    SchemaGenerationId, SchemaViewLimits, StageState,
};
use brain_core::time::Span;
use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_extractors::framework::assertion_stages::{
    ComposeInput, ComposePort, DetectInput, DetectPort, StageFuture, StageOutput,
};
use brain_metadata::{DerivedCounts, SubjectId, MAX_DERIVATIONS_PER_RECORD};
use brain_workers::extractor::ExtractorRetryPolicy;
use brain_workers::workers::{
    CommitFuture, CommitGate, DerivationMemberOutcome, PortFuture, SpaceDerivationCommitted,
    SpaceDerivationInput, SpaceDerivationMember, SpaceDerivationPort, SpaceDerivationPortError,
    SpaceDerivationStages, SpaceDerivationTarget,
};
use brain_workers::{ExtractorWorker, Worker, WorkerContext};

mod support {
    use super::*;

    pub const ACME: u32 = 7;
    pub const BETA: u32 = 8;

    pub fn target(namespace: u32) -> SpaceDerivationTarget {
        SpaceDerivationTarget::new(
            NamespaceId::from(namespace),
            SpaceId::from([namespace as u8; 16]),
        )
    }

    pub fn id(namespace: u32, slot: u64) -> MemoryId {
        MemoryId::pack(namespace, slot, 1)
    }

    pub fn namespace_name(namespace: u32) -> &'static str {
        match namespace {
            ACME => "acme",
            BETA => "beta",
            _ => "other",
        }
    }

    pub fn text(namespace: u32, slot: u64) -> String {
        format!(
            "{} memory number {slot} met Bob Smith",
            namespace_name(namespace)
        )
    }

    /// The attempt context of `namespace`'s memory `slot` written at
    /// `write_lsn`.
    pub fn attempt_at(
        namespace: u32,
        slot: u64,
        write_lsn: u64,
    ) -> Result<DerivationAttemptContext, DerivationError> {
        let memory_id = id(namespace, slot);
        let generation = DerivationGeneration::new(1).unwrap();
        let key = DerivationKey::new(memory_id, generation).unwrap();
        let schema = AssertionSchema::new(
            SchemaGenerationId::from_bytes([1; 32]),
            vec![DetectionLabelGroup {
                key: "fixture_group".into(),
                kind: LabelGroupKind::ActionState,
                labels: vec![DetectionLabel {
                    id: DetectionLabelId(0),
                    key: "fixture_label".into(),
                    prompt: "fixture label".into(),
                    entity_type: None,
                }]
                .into_boxed_slice(),
            }]
            .into_boxed_slice(),
            Box::default(),
            SchemaViewLimits {
                max_entries: 8,
                max_text_bytes: 64,
            },
        )
        .unwrap();
        DerivationAttemptContext::new(
            key,
            write_lsn,
            None,
            brain_core::nodes::IngestedAt::from_commit_clock(0),
            Arc::new(schema),
        )
    }

    /// An active queued memory of `namespace` written at `write_lsn`.
    pub fn active_at(namespace: u32, slot: u64, write_lsn: u64) -> SpaceDerivationInput {
        SpaceDerivationInput::new(
            attempt_at(namespace, slot, write_lsn).unwrap(),
            text(namespace, slot).into(),
            namespace_name(namespace).into(),
            SessionId::from(3),
            MemoryKind::Episodic,
            Some(SubjectId::from_bytes([0x5B; 16])),
        )
    }

    pub fn active(namespace: u32, slot: u64) -> SpaceDerivationInput {
        active_at(namespace, slot, slot)
    }

    pub fn stale(namespace: u32, slot: u64) -> SpaceDerivationInput {
        SpaceDerivationInput::stale(id(namespace, slot))
    }

    /// What the owner was asked, in order.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Call {
        Load(SpaceDerivationTarget),
        CommitBatch(SpaceDerivationTarget, Vec<(MemoryId, Option<String>)>),
        CommitStale(SpaceDerivationTarget, Vec<MemoryId>),
    }

    /// How the owner settled a memory that left its queue.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub enum Settled {
        /// Committed through `commit_batch` with its derived results.
        Derived,
        /// Committed through `commit_batch` as abandoned; names the stage
        /// whose failure abandoned it.
        Abandoned(&'static str),
        /// Committed through `commit_stale`: forgotten, never derived.
        Stale,
    }

    /// One durable settlement, in the order the owner applied it.
    #[derive(Clone, Debug, PartialEq, Eq)]
    pub struct Settlement {
        pub target: SpaceDerivationTarget,
        pub memory: MemoryId,
        pub settled: Settled,
    }

    /// The stage whose failure a failed attempt's receipt records.
    pub fn failed_stage(member: &SpaceDerivationMember) -> Option<&'static str> {
        match member.stages() {
            SpaceDerivationStages::Completed { .. } => None,
            SpaceDerivationStages::DetectionCatchUp(_) => {
                unreachable!("fixture detector returns a successful result")
            }
            SpaceDerivationStages::Failed(receipt) => {
                Some(if matches!(receipt.compose(), StageState::Failed(_)) {
                    "composition"
                } else if matches!(receipt.detect(), StageState::Failed(_)) {
                    "detection"
                } else {
                    "admission"
                })
            }
        }
    }

    /// How the owner answers the next `commit_stale` call.
    #[derive(Clone, Copy, Debug)]
    pub enum StaleAnswer {
        /// Settle every id.
        All,
        /// Settle the first `n` ids and answer only those.
        Prefix(usize),
        /// Settle every id and answer `n` extra outcomes past them.
        Extra(usize),
        /// Refuse every id; nothing leaves the queue.
        Refuse,
    }

    /// An owner holding one queue per target. A committed memory leaves its
    /// queue. Scripted answers shape the next calls.
    pub struct Owner {
        queues: RefCell<BTreeMap<SpaceDerivationTarget, Vec<SpaceDerivationInput>>>,
        calls: RefCell<Vec<Call>>,
        settlements: RefCell<Vec<Settlement>>,
        /// Members the owner answers `Stale` once, replacing the queued row
        /// with a forgotten one: the memory was forgotten while composing.
        pub forgotten_on_commit: RefCell<HashSet<MemoryId>>,
        /// Members the owner holds back once and hands back.
        pub held_once: RefCell<HashSet<MemoryId>>,
        /// Errors answered by the next `commit_batch` calls, before any
        /// member is applied.
        pub commit_errors: RefCell<VecDeque<SpaceDerivationPortError>>,
        /// Errors answered by the next `load` calls.
        pub load_errors: RefCell<VecDeque<SpaceDerivationPortError>>,
        /// The next `commit_batch` applies every member and then answers this
        /// error: the commit is durable, its answer is lost.
        pub lost_answer: RefCell<Option<SpaceDerivationPortError>>,
        pub stale_answers: RefCell<VecDeque<StaleAnswer>>,
        /// Raised after the first `commit_stale` call returns.
        pub shutdown_after_stale: RefCell<Option<Arc<AtomicBool>>>,
    }

    impl Owner {
        pub fn new(
            queues: impl IntoIterator<Item = (SpaceDerivationTarget, Vec<SpaceDerivationInput>)>,
        ) -> Rc<Self> {
            Rc::new(Self {
                queues: RefCell::new(queues.into_iter().collect()),
                calls: RefCell::default(),
                settlements: RefCell::default(),
                forgotten_on_commit: RefCell::default(),
                held_once: RefCell::default(),
                commit_errors: RefCell::default(),
                load_errors: RefCell::default(),
                lost_answer: RefCell::default(),
                stale_answers: RefCell::default(),
                shutdown_after_stale: RefCell::default(),
            })
        }

        pub fn calls(&self) -> Vec<Call> {
            self.calls.borrow().clone()
        }

        pub fn queued(&self, target: SpaceDerivationTarget) -> Vec<MemoryId> {
            self.queues
                .borrow()
                .get(&target)
                .map(|queue| queue.iter().map(SpaceDerivationInput::memory_id).collect())
                .unwrap_or_default()
        }

        /// Every settlement the owner applied, in order.
        pub fn settlements(&self) -> Vec<Settlement> {
            self.settlements.borrow().clone()
        }

        /// How many times each memory was settled.
        pub fn settled_by_memory(&self) -> HashMap<MemoryId, usize> {
            let mut counts = HashMap::new();
            for settlement in self.settlements.borrow().iter() {
                *counts.entry(settlement.memory).or_default() += 1;
            }
            counts
        }

        fn settle(&self, target: SpaceDerivationTarget, memory: MemoryId, settled: Settled) {
            self.settlements.borrow_mut().push(Settlement {
                target,
                memory,
                settled,
            });
        }

        /// Every `commit_stale` call's ids, in call order.
        pub fn stale_calls(&self) -> Vec<Vec<MemoryId>> {
            self.calls()
                .into_iter()
                .filter_map(|call| match call {
                    Call::CommitStale(_, ids) => Some(ids),
                    _ => None,
                })
                .collect()
        }

        /// Every `commit_batch` call's members with their abandon reasons.
        pub fn batches(&self) -> Vec<Vec<(MemoryId, Option<String>)>> {
            self.calls()
                .into_iter()
                .filter_map(|call| match call {
                    Call::CommitBatch(_, members) => Some(members),
                    _ => None,
                })
                .collect()
        }

        fn dequeue(&self, target: SpaceDerivationTarget, memory: MemoryId) -> bool {
            let mut queues = self.queues.borrow_mut();
            let Some(queue) = queues.get_mut(&target) else {
                return false;
            };
            match queue.iter().position(|row| row.memory_id() == memory) {
                Some(index) => {
                    queue.remove(index);
                    true
                }
                None => false,
            }
        }

        fn committed() -> DerivationMemberOutcome {
            DerivationMemberOutcome::Committed(SpaceDerivationCommitted::new(
                DerivedCounts::default(),
                Vec::new(),
                false,
            ))
        }
    }

    impl SpaceDerivationPort for Owner {
        fn pending_spaces<'a>(
            &'a self,
            limit: NonZeroUsize,
            _cursor: &'a mut Option<(NamespaceId, Option<SpaceId>)>,
        ) -> PortFuture<'a, Vec<SpaceDerivationTarget>> {
            Box::pin(async move {
                Ok(self
                    .queues
                    .borrow()
                    .iter()
                    .filter(|(_, queue)| !queue.is_empty())
                    .map(|(target, _)| *target)
                    .take(limit.get())
                    .collect())
            })
        }

        fn load(
            &self,
            target: SpaceDerivationTarget,
            limit: NonZeroUsize,
        ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
            Box::pin(async move {
                self.calls.borrow_mut().push(Call::Load(target));
                if let Some(error) = self.load_errors.borrow_mut().pop_front() {
                    return Err(error);
                }
                Ok(self
                    .queues
                    .borrow()
                    .get(&target)
                    .map(|queue| queue.iter().take(limit.get()).cloned().collect())
                    .unwrap_or_default())
            })
        }

        fn load_tracked(
            &self,
            target: SpaceDerivationTarget,
            ids: Vec<MemoryId>,
        ) -> PortFuture<'_, Vec<SpaceDerivationInput>> {
            Box::pin(async move {
                let queues = self.queues.borrow();
                let Some(queue) = queues.get(&target) else {
                    return Ok(Vec::new());
                };
                Ok(ids
                    .into_iter()
                    .filter_map(|id| queue.iter().find(|row| row.memory_id() == id).cloned())
                    .collect())
            })
        }

        fn commit_batch(
            &self,
            target: SpaceDerivationTarget,
            members: Vec<SpaceDerivationMember>,
            _gate: CommitGate,
        ) -> CommitFuture<'_> {
            Box::pin(async move {
                let seen = members
                    .iter()
                    .map(|member| (member.memory_id(), failed_stage(member).map(str::to_owned)))
                    .collect();
                self.calls
                    .borrow_mut()
                    .push(Call::CommitBatch(target, seen));
                if let Some(error) = self.commit_errors.borrow_mut().pop_front() {
                    return Err(error.into());
                }
                let mut outcomes = Vec::with_capacity(members.len());
                for member in members {
                    let memory = member.memory_id();
                    if self.forgotten_on_commit.borrow_mut().remove(&memory) {
                        let mut queues = self.queues.borrow_mut();
                        let queue = queues.get_mut(&target).expect("queued target");
                        let row = queue
                            .iter_mut()
                            .find(|row| row.memory_id() == memory)
                            .expect("a committed member is queued");
                        *row = SpaceDerivationInput::stale(memory);
                        outcomes.push(DerivationMemberOutcome::Stale);
                        continue;
                    }
                    if self.held_once.borrow_mut().remove(&memory) {
                        outcomes.push(DerivationMemberOutcome::HeldBack {
                            cause: HeldBack::Order,
                            keys: ConflictKeys::Space,
                            member: Box::new(member),
                        });
                        continue;
                    }
                    let settled = match failed_stage(&member) {
                        Some(stage) => Settled::Abandoned(stage),
                        None => Settled::Derived,
                    };
                    assert!(
                        self.dequeue(target, memory),
                        "the owner settles a queued memory once: {memory:?}"
                    );
                    self.settle(target, memory, settled);
                    outcomes.push(Self::committed());
                }
                if let Some(error) = self.lost_answer.borrow_mut().take() {
                    return Err(error.into());
                }
                Ok(outcomes)
            })
        }

        fn commit_stale(
            &self,
            target: SpaceDerivationTarget,
            ids: Vec<MemoryId>,
        ) -> PortFuture<'_, Vec<DerivationMemberOutcome>> {
            Box::pin(async move {
                assert!(
                    (1..=MAX_DERIVATIONS_PER_RECORD).contains(&ids.len()),
                    "a stale batch holds 1..=MAX_DERIVATIONS_PER_RECORD ids, got {}",
                    ids.len()
                );
                self.calls
                    .borrow_mut()
                    .push(Call::CommitStale(target, ids.clone()));
                let answer = self
                    .stale_answers
                    .borrow_mut()
                    .pop_front()
                    .unwrap_or(StaleAnswer::All);
                let (settle, extra) = match answer {
                    StaleAnswer::All => (ids.len(), 0),
                    StaleAnswer::Prefix(n) => (n.min(ids.len()), 0),
                    StaleAnswer::Extra(n) => (ids.len(), n),
                    StaleAnswer::Refuse => (0, 0),
                };
                let mut outcomes = Vec::new();
                if matches!(answer, StaleAnswer::Refuse) {
                    outcomes.extend(
                        ids.iter()
                            .map(|_| DerivationMemberOutcome::Refused("owner refused".into())),
                    );
                }
                for &memory in ids.iter().take(settle) {
                    assert!(
                        self.dequeue(target, memory),
                        "a stale memory settles once: {memory:?}"
                    );
                    self.settle(target, memory, Settled::Stale);
                    outcomes.push(Self::committed());
                }
                outcomes.extend((0..extra).map(|_| Self::committed()));
                if let Some(flag) = self.shutdown_after_stale.borrow_mut().take() {
                    flag.store(true, Ordering::SeqCst);
                }
                Ok(outcomes)
            })
        }
    }

    /// Detection that finds two spans in every memory.
    pub struct Detector;

    impl DetectPort for Detector {
        fn detect<'a>(
            &'a self,
            input: DetectInput<'a>,
        ) -> StageFuture<'a, Result<StageOutput<DetectedSpans>, DetectFailure>> {
            Box::pin(async move {
                let label = input.labels().groups()[0].labels[0].id;
                input.complete(vec![
                    DetectedMatch {
                        label,
                        span: Span::new(0, 1).unwrap(),
                        score: 0.9,
                    },
                    DetectedMatch {
                        label,
                        span: Span::new(1, 2).unwrap(),
                        score: 0.9,
                    },
                ])
            })
        }
    }

    pub fn rejected_row() -> ComposedCandidate {
        ComposedCandidate {
            ordinal: 0,
            outcome: CandidateOutcome::Rejected(ComposeRefusal::new(
                ComposeReason::MalformedTime,
                FactFieldPath::new(0, &[]).unwrap(),
            )),
        }
    }

    /// Composition that records every memory text it is asked for and
    /// answers from a script: the next scripted result per call, then
    /// `otherwise` (success when `None`).
    #[derive(Default)]
    pub struct Composer {
        pub texts: RefCell<Vec<String>>,
        pub script: RefCell<VecDeque<Option<ComposeFailure>>>,
        pub otherwise: Cell<Option<ComposeFailure>>,
    }

    impl Composer {
        pub fn failing(failure: ComposeFailure) -> Rc<Self> {
            let composer = Rc::new(Self::default());
            composer.otherwise.set(Some(failure));
            composer
        }

        pub fn runs_for(&self, memory_text: &str) -> usize {
            self.texts
                .borrow()
                .iter()
                .filter(|text| text.as_str() == memory_text)
                .count()
        }
    }

    impl ComposePort for Composer {
        fn compose<'a>(
            &'a self,
            input: ComposeInput<'a>,
        ) -> StageFuture<'a, Result<StageOutput<ComposedAssertions>, ComposeFailure>> {
            Box::pin(async move {
                if input.followup().is_some() {
                    return input.complete(0, Vec::new());
                }
                self.texts.borrow_mut().push(input.memory_text().to_owned());
                futures_lite::future::yield_now().await;
                let scripted = self.script.borrow_mut().pop_front();
                match scripted.unwrap_or(self.otherwise.get()) {
                    Some(failure) => Err(failure),
                    None => input.complete(1, vec![rejected_row()]),
                }
            })
        }
    }

    struct ZeroEmbedder;

    impl Dispatcher for ZeroEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    /// One shard's worker context.
    pub struct Shard {
        pub ctx: WorkerContext,
        _root: tempfile::TempDir,
    }

    impl Shard {
        pub fn new() -> Self {
            let root = tempfile::tempdir().unwrap();
            let fixture = brain_workers::test_support::shard_fixture(
                root.path(),
                Arc::new(ZeroEmbedder) as Arc<dyn Dispatcher>,
            );
            let ops = Rc::new(
                brain_ops::test_support::ops_context_for_tests_owning_tempdir(fixture.executor),
            );
            Self {
                ctx: WorkerContext {
                    ops,
                    shutdown: Arc::new(AtomicBool::new(false)),
                },
                _root: root,
            }
        }

        pub async fn cycle(&self, worker: &ExtractorWorker) -> usize {
            worker.run_cycle(&self.ctx).await.unwrap()
        }
    }

    /// A worker over `owner` with scripted detection and `composer`.
    pub fn worker(owner: &Rc<Owner>, composer: &Rc<Composer>) -> ExtractorWorker {
        let (_tx, rx) = flume::unbounded();
        ExtractorWorker::new(rx)
            .with_space_stages(
                Rc::new(Detector) as Rc<dyn DetectPort>,
                Rc::clone(composer) as Rc<dyn ComposePort>,
            )
            .with_space_derivation(Rc::clone(owner) as Rc<dyn SpaceDerivationPort>)
    }

    pub fn run<T>(future: impl std::future::Future<Output = T>) -> T {
        glommio::LocalExecutor::default().run(future)
    }

    pub async fn pause(ms: u64) {
        glommio::timer::sleep(Duration::from_millis(ms)).await;
    }
}

use support::*;

// ---------------------------------------------------------------------------
// A memory forgotten while it was queued.
// ---------------------------------------------------------------------------
mod forgotten_while_queued {
    use super::*;

    /// Rows 1: a stale backlog of MAX + 3 interleaved with active rows
    /// settles in two record-sized `commit_stale` calls, both before the
    /// space's first `commit_batch`, and no stale row is ever composed.
    #[test]
    fn a_stale_backlog_settles_in_record_sized_chunks_before_any_active_row_commits() {
        let stale_count = MAX_DERIVATIONS_PER_RECORD as u64 + 3;
        let mut queue = Vec::new();
        for slot in 1..=stale_count {
            queue.push(stale(ACME, slot));
            if slot % 8 == 0 {
                queue.push(active(ACME, 100 + slot));
            }
        }
        let actives: Vec<_> = (1..=stale_count)
            .filter(|slot| slot % 8 == 0)
            .map(|slot| id(ACME, 100 + slot))
            .collect();
        assert_eq!(actives.len(), 2);
        let owner = Owner::new([(target(ACME), queue)]);
        let composer = Rc::new(Composer::default());
        let shard = Shard::new();
        let worker = worker(&owner, &composer);

        let drained = run(shard.cycle(&worker));

        let stale_ids: Vec<_> = (1..=stale_count).map(|slot| id(ACME, slot)).collect();
        let chunks = owner.stale_calls();
        assert_eq!(
            chunks.iter().map(Vec::len).collect::<Vec<_>>(),
            vec![MAX_DERIVATIONS_PER_RECORD, 3]
        );
        assert_eq!(chunks.concat(), stale_ids);
        let calls = owner.calls();
        let last_stale = calls
            .iter()
            .rposition(|call| matches!(call, Call::CommitStale(..)))
            .unwrap();
        let first_batch = calls
            .iter()
            .position(|call| matches!(call, Call::CommitBatch(..)))
            .expect("the active rows commit");
        assert!(last_stale < first_batch, "{calls:?}");
        let committed: Vec<_> = owner.batches().concat().into_iter().map(|m| m.0).collect();
        assert_eq!(committed, actives);
        assert_eq!(composer.texts.borrow().len(), actives.len());
        assert!(owner.queued(target(ACME)).is_empty());
        assert_eq!(drained, stale_ids.len() + actives.len());
        let settlements = owner.settlements();
        assert_eq!(settlements.len(), stale_ids.len() + actives.len());
        for settlement in &settlements {
            let expected = if stale_ids.contains(&settlement.memory) {
                Settled::Stale
            } else {
                Settled::Derived
            };
            assert_eq!(settlement.settled, expected, "{settlement:?}");
        }
        let settled = owner.settled_by_memory();
        for memory in stale_ids.iter().chain(&actives) {
            assert_eq!(settled.get(memory), Some(&1), "{memory:?}");
        }
    }

    /// Row 11: an answer covering only a prefix leaves the suffix queued; it
    /// settles exactly once on the next cycle.
    #[test]
    fn a_partial_stale_answer_leaves_the_suffix_queued_and_settles_it_once_next_cycle() {
        let owner = Owner::new([(target(ACME), (1..=5).map(|s| stale(ACME, s)).collect())]);
        owner
            .stale_answers
            .borrow_mut()
            .push_back(StaleAnswer::Prefix(3));
        let composer = Rc::new(Composer::default());
        let shard = Shard::new();
        let worker = worker(&owner, &composer);

        run(async {
            assert_eq!(shard.cycle(&worker).await, 3);
            assert_eq!(owner.queued(target(ACME)), vec![id(ACME, 4), id(ACME, 5)]);
            assert_eq!(shard.cycle(&worker).await, 2);
        });

        assert_eq!(
            owner.stale_calls(),
            vec![
                (1..=5).map(|s| id(ACME, s)).collect::<Vec<_>>(),
                vec![id(ACME, 4), id(ACME, 5)],
            ]
        );
        assert!(owner.queued(target(ACME)).is_empty());
        let settled = owner.settled_by_memory();
        assert_eq!(settled.len(), 5);
        assert!(settled.values().all(|&count| count == 1), "{settled:?}");
        assert!(composer.texts.borrow().is_empty());
    }

    /// Row 11: an answer longer than the ids is cut at the ids; the cycle
    /// counts each id settled once and no outcome past the ids.
    #[test]
    fn an_overlong_stale_answer_settles_each_id_once() {
        let owner = Owner::new([(target(ACME), (1..=3).map(|s| stale(ACME, s)).collect())]);
        owner
            .stale_answers
            .borrow_mut()
            .push_back(StaleAnswer::Extra(4));
        let composer = Rc::new(Composer::default());
        let shard = Shard::new();
        let worker = worker(&owner, &composer);

        let (first, second) = run(async {
            let first = shard.cycle(&worker).await;
            (first, shard.cycle(&worker).await)
        });

        assert_eq!(first, 3);
        assert_eq!(second, 0, "nothing is left to settle");
        assert_eq!(owner.stale_calls().len(), 1, "{:?}", owner.calls());
        let memories: HashSet<_> = owner.settlements().iter().map(|s| s.memory).collect();
        assert_eq!(
            memories,
            (1..=3).map(|s| id(ACME, s)).collect::<HashSet<_>>()
        );
        assert!(owner.queued(target(ACME)).is_empty());
    }

    /// Row 19: shutdown raised after the first stale chunk leaves the second
    /// chunk queued and commits no active row; after a restart every stale
    /// row settles exactly once, still ahead of the active rows.
    #[test]
    fn shutdown_between_stale_chunks_loses_none_and_a_restart_settles_each_once() {
        let stale_count = MAX_DERIVATIONS_PER_RECORD as u64 + 4;
        let mut queue: Vec<_> = (1..=stale_count).map(|s| stale(ACME, s)).collect();
        queue.push(active(ACME, 100));
        queue.push(active(ACME, 101));
        let owner = Owner::new([(target(ACME), queue)]);
        let composer = Rc::new(Composer::default());
        let shard = Shard::new();
        *owner.shutdown_after_stale.borrow_mut() = Some(Arc::clone(&shard.ctx.shutdown));
        let first = worker(&owner, &composer);

        run(async {
            shard.cycle(&first).await;
        });

        assert_eq!(owner.stale_calls().len(), 1);
        assert!(owner.batches().is_empty(), "{:?}", owner.calls());
        let left = owner.queued(target(ACME));
        assert_eq!(left.len(), 4 + 2);

        shard.ctx.shutdown.store(false, Ordering::SeqCst);
        let restarted = worker(&owner, &composer);
        run(async {
            for _ in 0..3 {
                if owner.queued(target(ACME)).is_empty() {
                    break;
                }
                shard.cycle(&restarted).await;
            }
        });

        assert!(owner.queued(target(ACME)).is_empty());
        let mut settled: Vec<_> = owner.stale_calls().concat();
        settled.sort_unstable();
        assert_eq!(
            settled,
            (1..=stale_count).map(|s| id(ACME, s)).collect::<Vec<_>>()
        );
        let committed: Vec<_> = owner.batches().concat().into_iter().map(|m| m.0).collect();
        assert_eq!(committed, vec![id(ACME, 100), id(ACME, 101)]);
        let calls = owner.calls();
        let last_stale = calls
            .iter()
            .rposition(|call| matches!(call, Call::CommitStale(..)))
            .unwrap();
        let first_batch = calls
            .iter()
            .position(|call| matches!(call, Call::CommitBatch(..)))
            .unwrap();
        assert!(last_stale < first_batch, "{calls:?}");
        let settled = owner.settled_by_memory();
        assert_eq!(settled.len(), stale_count as usize + 2);
        assert!(settled.values().all(|&count| count == 1), "{settled:?}");
    }

    /// Row 10: an owner refusing a stale settlement is backed off like any
    /// other owner refusal, not asked again on the very next cycle.
    #[test]
    fn a_refused_stale_settlement_backs_off_before_the_next_attempt() {
        let owner = Owner::new([(target(ACME), vec![stale(ACME, 1)])]);
        owner
            .stale_answers
            .borrow_mut()
            .push_back(StaleAnswer::Refuse);
        let composer = Rc::new(Composer::default());
        let shard = Shard::new();
        let worker = worker(&owner, &composer);

        run(async {
            assert_eq!(shard.cycle(&worker).await, 0);
            shard.cycle(&worker).await;
        });

        assert_eq!(owner.stale_calls().len(), 1, "{:?}", owner.calls());
        assert_eq!(owner.queued(target(ACME)), vec![id(ACME, 1)]);
    }
}

// ---------------------------------------------------------------------------
// A memory forgotten while it was being composed.
// ---------------------------------------------------------------------------
mod forgotten_during_composition {
    use super::*;

    /// Row 2: the owner answers the composed member stale because it was
    /// forgotten meanwhile. It is never composed again and settles once
    /// through `commit_stale`, as a stale settlement.
    #[test]
    fn a_member_forgotten_during_composition_is_settled_stale_and_never_recomposed() {
        let owner = Owner::new([(target(ACME), vec![active(ACME, 1), active(ACME, 2)])]);
        owner.forgotten_on_commit.borrow_mut().insert(id(ACME, 1));
        let composer = Rc::new(Composer::default());
        let shard = Shard::new();
        let worker = worker(&owner, &composer);

        run(async {
            for _ in 0..3 {
                if owner.queued(target(ACME)).is_empty() {
                    break;
                }
                shard.cycle(&worker).await;
            }
        });

        assert!(owner.queued(target(ACME)).is_empty());
        assert_eq!(composer.runs_for(&text(ACME, 1)), 1);
        assert_eq!(owner.stale_calls(), vec![vec![id(ACME, 1)]]);
        let committed: Vec<_> = owner.batches().concat().into_iter().map(|m| m.0).collect();
        assert_eq!(
            committed.iter().filter(|m| **m == id(ACME, 1)).count(),
            1,
            "only the first composition reached the owner: {committed:?}"
        );
        let mut settlements = owner.settlements();
        settlements.sort_by_key(|s| s.memory);
        assert_eq!(
            settlements
                .iter()
                .map(|s| (s.memory, s.settled.clone()))
                .collect::<Vec<_>>(),
            vec![
                (id(ACME, 1), Settled::Stale),
                (id(ACME, 2), Settled::Derived)
            ]
        );
    }
}

// ---------------------------------------------------------------------------
// Settlement of the exact-space path.
// ---------------------------------------------------------------------------
mod settlement {
    use super::*;

    /// Row 4: every committed memory settles exactly once, derived, in its
    /// owning space.
    #[test]
    fn each_committed_memory_settles_once_derived_in_its_own_space() {
        let owner = Owner::new([
            (target(ACME), (1..=3).map(|s| active(ACME, s)).collect()),
            (target(BETA), (1..=2).map(|s| active(BETA, s)).collect()),
        ]);
        let composer = Rc::new(Composer::default());
        let shard = Shard::new();
        let worker = worker(&owner, &composer);

        assert_eq!(run(shard.cycle(&worker)), 5);

        let settlements = owner.settlements();
        assert_eq!(settlements.len(), 5);
        for settlement in &settlements {
            let namespace = settlement.memory.namespace().raw();
            assert_eq!(settlement.target, target(namespace), "{settlement:?}");
            assert_eq!(settlement.settled, Settled::Derived, "{settlement:?}");
        }
        assert_eq!(owner.settled_by_memory().len(), 5);
    }

    /// Row 4: a member whose composition fails terminally settles once as
    /// abandoned, and its settlement names composition as the failed stage.
    #[test]
    fn an_abandoned_member_settles_once_naming_its_failed_stage() {
        let owner = Owner::new([(target(ACME), vec![active(ACME, 1)])]);
        let composer = Composer::failing(ComposeFailure::ProviderRefused);
        let shard = Shard::new();
        let worker = worker(&owner, &composer);

        assert_eq!(run(shard.cycle(&worker)), 1);

        let batches = owner.batches();
        assert_eq!(batches.len(), 1);
        assert!(batches[0][0].1.is_some(), "the member commits abandoned");
        assert_eq!(
            owner.settlements(),
            vec![Settlement {
                target: target(ACME),
                memory: id(ACME, 1),
                settled: Settled::Abandoned("composition"),
            }]
        );
        assert!(owner.queued(target(ACME)).is_empty());
    }

    /// Row 4: a deferred composition settles nothing; the member settles
    /// once on a later cycle.
    #[test]
    fn a_deferred_member_settles_nothing_until_it_commits() {
        let owner = Owner::new([(target(ACME), vec![active(ACME, 1)])]);
        let composer = Rc::new(Composer::default());
        composer
            .script
            .borrow_mut()
            .push_back(Some(ComposeFailure::Deferred));
        let shard = Shard::new();
        let worker = worker(&owner, &composer);

        run(async {
            assert_eq!(shard.cycle(&worker).await, 0);
            assert!(owner.batches().is_empty(), "{:?}", owner.calls());
            assert!(owner.settlements().is_empty());
            assert_eq!(owner.queued(target(ACME)), vec![id(ACME, 1)]);
            pause(5).await;
            assert_eq!(shard.cycle(&worker).await, 1);
        });

        assert_eq!(
            owner.settlements(),
            vec![Settlement {
                target: target(ACME),
                memory: id(ACME, 1),
                settled: Settled::Derived,
            }]
        );
    }

    /// Row 4: a full owner queue on commit settles nothing; after its retry
    /// hint each member commits and settles once.
    #[test]
    fn a_full_owner_queue_settles_nothing_and_the_later_commit_settles_once() {
        let owner = Owner::new([(target(ACME), vec![active(ACME, 1), active(ACME, 2)])]);
        owner
            .commit_errors
            .borrow_mut()
            .push_back(SpaceDerivationPortError::QueueFull { retry_after_ms: 5 });
        let composer = Rc::new(Composer::default());
        let shard = Shard::new();
        let worker = worker(&owner, &composer);

        run(async {
            assert_eq!(shard.cycle(&worker).await, 0);
            assert!(owner.settlements().is_empty());
            assert_eq!(owner.queued(target(ACME)).len(), 2);
            pause(20).await;
            assert_eq!(shard.cycle(&worker).await, 2);
        });

        assert!(owner.queued(target(ACME)).is_empty());
        let settled = owner.settled_by_memory();
        assert_eq!(settled.get(&id(ACME, 1)), Some(&1));
        assert_eq!(settled.get(&id(ACME, 2)), Some(&1));
    }

    /// Row 4: a member the owner holds back settles nothing when held and
    /// exactly once when it commits, without a second composition.
    #[test]
    fn a_held_back_member_settles_once_when_it_finally_commits() {
        let owner = Owner::new([(target(ACME), vec![active(ACME, 1), active(ACME, 2)])]);
        owner.held_once.borrow_mut().insert(id(ACME, 2));
        let composer = Rc::new(Composer::default());
        let shard = Shard::new();
        let worker = worker(&owner, &composer);

        run(async {
            for _ in 0..3 {
                if owner.queued(target(ACME)).is_empty() {
                    break;
                }
                shard.cycle(&worker).await;
            }
        });

        assert!(owner.queued(target(ACME)).is_empty());
        let settled = owner.settled_by_memory();
        assert_eq!(settled.get(&id(ACME, 1)), Some(&1));
        assert_eq!(settled.get(&id(ACME, 2)), Some(&1));
        assert_eq!(composer.runs_for(&text(ACME, 2)), 1);
    }
}

// ---------------------------------------------------------------------------
// Composition resolves each namespace's own credential.
// ---------------------------------------------------------------------------
mod tenant_credentials {
    use super::*;
    use brain_llm::{
        CredentialFuture, CredentialOutcome, CredentialScope, LlmClient, LlmCredentialResolver,
        LlmError, LlmRequest, ResolvedCredential,
    };
    use parking_lot::Mutex;

    /// A provider client that records the text of every request and fails
    /// it transiently, so nothing is composed or billed.
    struct RecordingClient {
        requests: Mutex<Vec<String>>,
    }

    impl LlmClient for RecordingClient {
        fn complete<'a>(&'a self, request: LlmRequest) -> brain_llm::client::LlmFuture<'a> {
            let body = request
                .messages
                .iter()
                .map(|message| message.content.as_str())
                .collect::<Vec<_>>()
                .join("\n");
            self.requests.lock().push(body);
            Box::pin(async move { Err(LlmError::Timeout) })
        }

        fn model(&self) -> &str {
            "openai/fixture-model"
        }

        fn model_id_hash(&self) -> u64 {
            brain_llm::client::model_id_hash(self.model())
        }
    }

    /// Serves `acme` its own client and has no credential for anyone else;
    /// records every namespace it is asked for.
    struct OneTenantResolver {
        acme: Arc<RecordingClient>,
        asked: Mutex<Vec<String>>,
    }

    impl LlmCredentialResolver for OneTenantResolver {
        fn client_for<'a>(
            &'a self,
            namespace: &'a str,
            _preferred_model: Option<&'a str>,
        ) -> CredentialFuture<'a> {
            self.asked.lock().push(namespace.to_owned());
            Box::pin(async move {
                if namespace == "acme" {
                    CredentialOutcome::Ready(ResolvedCredential {
                        client: Arc::clone(&self.acme) as Arc<dyn LlmClient>,
                        scope: CredentialScope::from_identifier("acme"),
                    })
                } else {
                    CredentialOutcome::Missing
                }
            })
        }

        fn can_serve(&self, namespace: &str, _preferred_model: Option<&str>) -> Option<bool> {
            Some(namespace == "acme")
        }
    }

    /// Row 5: two tenants' memories in one cycle, no operator composer: each
    /// memory's credential is resolved for its own namespace, tenant A's
    /// provider sees only tenant A's text, and tenant B, which has no
    /// credential, never borrows A's.
    #[test]
    fn each_memory_is_composed_only_under_its_own_namespaces_credential() {
        let owner = Owner::new([
            (target(ACME), (1..=3).map(|s| active(ACME, s)).collect()),
            (target(BETA), (1..=3).map(|s| active(BETA, s)).collect()),
        ]);
        let acme = Arc::new(RecordingClient {
            requests: Mutex::new(Vec::new()),
        });
        let resolver = Arc::new(OneTenantResolver {
            acme: Arc::clone(&acme),
            asked: Mutex::new(Vec::new()),
        });
        let deps = brain_extractors::MaterializeDeps {
            credential_resolver: Some(Arc::clone(&resolver) as Arc<dyn LlmCredentialResolver>),
            ..Default::default()
        };
        let (_tx, rx) = flume::unbounded();
        let worker = ExtractorWorker::new(rx)
            .with_registry_rebuild_deps(deps)
            .with_space_derivation(Rc::clone(&owner) as Rc<dyn SpaceDerivationPort>);
        let shard = Shard::new();

        run(shard.cycle(&worker));

        let asked = resolver.asked.lock().clone();
        assert_eq!(
            asked.iter().filter(|n| *n == "acme").count(),
            3,
            "{asked:?}"
        );
        assert_eq!(
            asked.iter().filter(|n| *n == "beta").count(),
            3,
            "{asked:?}"
        );
        assert_eq!(asked.len(), 6, "{asked:?}");
        let requests = acme.requests.lock().clone();
        for slot in 1..=3 {
            let own = text(ACME, slot);
            assert!(
                requests.iter().any(|body| body.contains(&own)),
                "acme memory {slot} reached acme's provider"
            );
            let foreign = text(BETA, slot);
            assert!(
                requests.iter().all(|body| !body.contains(&foreign)),
                "beta memory {slot} was sent on acme's credential"
            );
        }
        let committed_beta = owner
            .batches()
            .concat()
            .into_iter()
            .filter(|(memory, abandoned)| memory.namespace().raw() == BETA && abandoned.is_none())
            .count();
        assert_eq!(
            committed_beta, 0,
            "beta composed nothing without a credential"
        );
    }
}

// ---------------------------------------------------------------------------
// Retry budget across restarts, and a commit whose answer was lost.
// ---------------------------------------------------------------------------
mod retry_budget {
    use super::*;

    /// Row 12: a memory failing transiently on every attempt is composed at
    /// most `max_apply_attempts_per_memory` times in total, however many
    /// times the worker restarts, and is then abandoned.
    #[test]
    fn the_attempt_budget_holds_across_a_worker_restart() {
        let budget = 2;
        let policy = ExtractorRetryPolicy {
            max_apply_attempts_per_memory: budget,
            ..ExtractorRetryPolicy::default()
        };
        let owner = Owner::new([(target(ACME), vec![active(ACME, 1)])]);
        let composer = Composer::failing(ComposeFailure::Unavailable);
        let shard = Shard::new();

        run(async {
            for _ in 0..=budget {
                let restarted = worker(&owner, &composer).with_retry_policy(policy);
                shard.cycle(&restarted).await;
            }
        });

        assert!(
            composer.runs_for(&text(ACME, 1)) <= budget as usize,
            "composed {} times with a budget of {budget}",
            composer.runs_for(&text(ACME, 1))
        );
        let abandoned: Vec<_> = owner
            .batches()
            .concat()
            .into_iter()
            .filter(|(_, abandoned)| abandoned.is_some())
            .collect();
        assert_eq!(abandoned.len(), 1, "{:?}", owner.calls());
        assert!(owner.queued(target(ACME)).is_empty());
    }

    /// Row 13: the owner applies a batch durably and the answer is lost. The
    /// members are not committed again on a later cycle, so each stays
    /// settled exactly once. A result commits as soon as it is prepared, so
    /// the lost batch holds the members prepared before its commit; any
    /// member prepared after it commits on a later cycle.
    #[test]
    fn a_batch_committed_with_a_lost_answer_is_never_committed_again() {
        let owner = Owner::new([(target(ACME), vec![active(ACME, 1), active(ACME, 2)])]);
        *owner.lost_answer.borrow_mut() =
            Some(SpaceDerivationPortError::Unavailable("reply lost".into()));
        let composer = Rc::new(Composer::default());
        let shard = Shard::new();
        let worker = worker(&owner, &composer);

        run(async {
            assert_eq!(shard.cycle(&worker).await, 0);
            let batches = owner.batches();
            assert_eq!(batches.len(), 1, "{:?}", owner.calls());
            let unsent = 2 - batches[0].len();
            // Past the owner-fault backoff of the space.
            pause(1_200).await;
            assert_eq!(shard.cycle(&worker).await, unsent, "{:?}", owner.calls());
            assert!(owner.queued(target(ACME)).is_empty(), "{:?}", owner.calls());
        });

        let committed: Vec<_> = owner.batches().concat().into_iter().map(|m| m.0).collect();
        assert_eq!(committed, vec![id(ACME, 1), id(ACME, 2)]);
        assert_eq!(composer.texts.borrow().len(), 2);
        let settled = owner.settled_by_memory();
        assert_eq!(settled.get(&id(ACME, 1)), Some(&1), "{settled:?}");
        assert_eq!(settled.get(&id(ACME, 2)), Some(&1), "{settled:?}");
    }
}

// ---------------------------------------------------------------------------
// Source revision 0 names no write.
// ---------------------------------------------------------------------------
mod revision_zero {
    use super::*;

    /// Row 23: a derivation attempt names the write it derives from, so
    /// source revision 0 is refused when the attempt is built and no row
    /// without an origin can reach a lane; revision 1 is the first accepted.
    #[test]
    fn an_attempt_at_source_revision_zero_is_refused_before_it_reaches_a_lane() {
        assert_eq!(
            attempt_at(ACME, 1, 0).err(),
            Some(DerivationError::ZeroSourceRevision)
        );
        let first = attempt_at(ACME, 1, 1).unwrap();
        assert_eq!(first.source_revision(), 1);
    }
}
