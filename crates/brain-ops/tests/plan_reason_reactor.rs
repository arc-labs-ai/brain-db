//! Resident RECALL stays responsive while a PLAN or REASON cue waits for its
//! provider. Cancellation and deadlines release the provider wait.

use std::{
    cell::Cell,
    future::{poll_fn, Future},
    pin::Pin,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use brain_embed::{Dispatcher, EmbedError, VECTOR_DIM};
use brain_index::SemanticError;
use brain_ops::{
    embed_credential::{TenantEmbedderResolutionError, TenantEmbedderResolver},
    handlers::{plan::handle_plan, reason::handle_reason},
    test_support::run_in_glommio,
    OpError,
};
use brain_planner::ExecError;
use brain_protocol::envelope::request::{
    ObservationInput, PlanBudget, PlanRequest, PlanState, ReasonRequest,
};
use brain_protocol::envelope::response::{
    PlanResponseFrame, PlanStatus as WirePlanStatus, ReasonResponseFrame,
    ReasonStatus as WireReasonStatus,
};

use tracing::Instrument;

mod published_space {
    include!("support/published_space.rs");

    struct AlignmentRetriever {
        generation: Arc<GenerationRetriever>,
        base: [MemoryId; 2],
    }

    impl SemanticRetriever for AlignmentRetriever {
        fn retrieve(
            &self,
            query: &SemanticQuery,
            scope: SemanticScope,
            config: &SemanticRetrieverConfig,
            vectors: Option<&dyn SpaceVectorSource>,
        ) -> Result<Vec<RankedItem>, SemanticError> {
            self.generation.retrieve(query, scope, config, vectors)?;
            Ok(self
                .base
                .into_iter()
                .map(|id| RankedItem {
                    id: brain_index::RankedItemId::Memory(id),
                    rank: 1,
                    score: 1.0,
                    snippet: None,
                })
                .collect())
        }

        fn vector_for(&self, id: MemoryId) -> Result<Option<[f32; VECTOR_DIM]>, SemanticError> {
            self.generation.vector_for(id)
        }
    }

    pub fn alignment_executor(
        published: &PublishedSpace,
        space: SpaceId,
        evidence: MemoryId,
        cue: &str,
        vector: &[f32; VECTOR_DIM],
    ) -> brain_planner::executor::ExecutorContext {
        let seed = MemorySeed {
            text: cue,
            kind: MemoryKind::Episodic,
            session: SessionId(1),
            vector: Some(vector),
            subject_keyed: false,
            file_text: true,
        };
        let base = std::array::from_fn(|_| published.seed_record(space, MemorySeed { ..seed }));
        let executor = &published.context_for(space).executor;
        // REASON reads stance and graph data from the planner metadata store.
        // Alignment vectors come from the published generation.
        let tenant = executor.tenant_store().unwrap();
        let txn = tenant.write_txn().unwrap();
        let scope = RowScope::new(published.namespace(), space);
        let model = executor.embedder.fingerprint();
        for id in [base[0], base[1], evidence] {
            let memory = row(id, published.namespace(), space, None, model, &seed);
            txn.open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(id.to_be_bytes(), &memory)
                .unwrap();
            file_cue(&txn, scope, &memory, tenant.subject_keys().unwrap(), cue);
        }
        link(
            &mut txn.open_table(EDGES_TABLE).unwrap(),
            &mut txn.open_table(EDGES_REVERSE_TABLE).unwrap(),
            NodeRef::Memory(base[0]),
            EdgeKindRef::Builtin(EdgeKind::Supports),
            NodeRef::Memory(evidence),
            zero_disambiguator(),
            &client_edge_data(1.0, 0, 1),
        )
        .unwrap();
        txn.commit().unwrap();

        executor
            .clone()
            .with_semantic_retriever(Arc::new(AlignmentRetriever {
                generation: published.semantic(space),
                base,
            }))
    }
}

mod plan_reason_space {
    use super::FixtureCredential;

    include!("support/plan_reason_space.rs");

    impl PlanReasonSpace {
        pub fn context_with_provider(&self, provider: Option<Arc<dyn Dispatcher>>) -> OpsContext {
            let space = self.semantic.read.identity().space().into();
            self.context()
                .clone()
                .with_named_caller_namespace(self.semantic.namespace, NAMESPACE_NAME)
                .with_tenant_embedder_resolver(Some(Arc::new(FixtureCredential {
                    namespace: NAMESPACE_NAME,
                    space,
                    provider,
                })))
        }

        pub async fn assert_resident_recall(&self) {
            use brain_ops::{handlers::recall::ResidentRecall, RequestCaller};
            use brain_planner::executor::QueryDeadline;
            use brain_protocol::RecallRequest;
            use std::time::{Duration, Instant};
            use tracing::Span;

            let resident = self.semantic.read.clone();
            let caller = RequestCaller::from_scope(
                resident.identity().space(),
                [0; 16],
                [1; 16],
                NAMESPACE_NAME.into(),
                0,
            );
            let request = RecallRequest {
                scope: Default::default(),
                trace: false,
                cue_text: CUE.into(),
                subject_name: String::new(),
                max_results: 4,
                confidence_threshold: 0.0,
                session_filter: None,
                age_bound_unix_nanos: None,
                as_of_record_time_unix_nanos: None,
                kind_filter: None,
                salience_floor: 0.0,
                include_edges: false,
                include_graph: false,
                include_text: true,
                request_id: None,
                txn_id: None,
                act_as: None,
                want: None,
                resolved_cell: None,
                claims_cursor: Vec::new(),
            };
            let recall = ResidentRecall::prepare(request, &caller, self.context())
                .await
                .unwrap();
            let deadline =
                QueryDeadline::new(Instant::now() + Duration::from_secs(2), Arc::default());
            let span = Span::current();
            let result = glommio::executor()
                .spawn_blocking(move || {
                    span.in_scope(|| {
                        recall.execute(&resident, deadline, None, |_| {
                            Ok(InMemoryEntityKeys::new([8; 32]))
                        })
                    })
                })
                .await
                .unwrap();
            assert!(
                result
                    .memories
                    .iter()
                    .any(|hit| hit.memory_id == self.anchor().raw() && hit.text == CUE),
                "resident RECALL did not read the generation anchor"
            );
        }
    }
}
use plan_reason_space::{PlanReasonSpace, CUE, VECTOR};

const FALLBACK: Duration = Duration::from_millis(500);
const RECALL_LIMIT: Duration = Duration::from_millis(100);
const TICK: Duration = Duration::from_millis(5);
const PATIENCE: Duration = Duration::from_secs(2);
const REASON_CUE: &str = "the release is blocked";
/// A wall budget the gated embed never exhausts.
const ROOMY_WALL_MS: u32 = 5_000;

// ---------------------------------------------------------------------------
// The gate a network-style embed parks on.
// ---------------------------------------------------------------------------

#[derive(Default)]
struct GateState {
    open: bool,
    waker: Option<Waker>,
}

/// A provider wait that can be released even when the reactor is blocked.
#[derive(Default)]
struct Gate {
    state: Mutex<GateState>,
    polled: AtomicBool,
    finished: AtomicBool,
}

impl Gate {
    fn open(&self) {
        let waker = {
            let mut state = self.state.lock().unwrap();
            state.open = true;
            state.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    fn is_open(&self) -> bool {
        self.state.lock().unwrap().open
    }

    fn has_waiter(&self) -> bool {
        self.state.lock().unwrap().waker.is_some()
    }

    fn was_polled(&self) -> bool {
        self.polled.load(Ordering::SeqCst)
    }

    fn has_finished(&self) -> bool {
        self.finished.load(Ordering::SeqCst)
    }

    /// An embed has been polled and has not returned.
    fn is_parked(&self) -> bool {
        self.was_polled() && !self.is_open() && self.has_waiter()
    }

    fn wait(self: &Arc<Self>) -> GateWait {
        GateWait {
            gate: Arc::clone(self),
        }
    }

    /// Opens the gate from a std thread after `FALLBACK`.
    fn open_after_fallback(self: &Arc<Self>) {
        let gate = Arc::clone(self);
        std::thread::spawn(move || {
            std::thread::sleep(FALLBACK);
            gate.open();
        });
    }
}

struct GateWait {
    gate: Arc<Gate>,
}

impl Future for GateWait {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        self.gate.polled.store(true, Ordering::SeqCst);
        let mut state = self.gate.state.lock().unwrap();
        if state.open {
            Poll::Ready(())
        } else {
            state.waker = Some(cx.waker().clone());
            Poll::Pending
        }
    }
}

impl Drop for GateWait {
    /// A dropped wait leaves no waker behind for a later opener to wake.
    fn drop(&mut self) {
        self.gate.state.lock().unwrap().waker = None;
    }
}

/// A network-style embedder: a pass is a wait on the gate, not work on the
/// calling thread.
struct GatedDispatcher(Arc<Gate>);

impl GatedDispatcher {
    async fn wait_for_cue(&self) -> Result<[f32; VECTOR_DIM], EmbedError> {
        self.0.wait().await;
        self.0.finished.store(true, Ordering::SeqCst);
        Ok([0.0; VECTOR_DIM])
    }
}

impl Dispatcher for GatedDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            if text == REASON_CUE {
                self.wait_for_cue().await
            } else {
                assert_eq!(text, CUE);
                // The resident read uses the lexical lane for this cue.
                Err(EmbedError::ProviderAuth {
                    provider: "recall-fixture",
                })
            }
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![self.wait_for_cue().await?; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn occupies_calling_thread(&self) -> bool {
        false
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0x5A; 16]
    }
}

/// A CPU-style embedder: a pass sleeps `CPU_PASS` on the thread polling it.
struct SleepingDispatcher(Arc<AtomicBool>);

const CPU_PASS: Duration = Duration::from_millis(150);

impl SleepingDispatcher {
    fn pass(&self) {
        self.0.store(true, Ordering::SeqCst);
        std::thread::sleep(CPU_PASS);
        self.0.store(false, Ordering::SeqCst);
    }
}

impl Dispatcher for SleepingDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            self.pass();
            Ok([0.0; VECTOR_DIM])
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            self.pass();
            Ok(vec![[0.0; VECTOR_DIM]; texts.len()])
        })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xC0; 16]
    }
}

// ---------------------------------------------------------------------------
// Sibling tasks on the same executor.
// ---------------------------------------------------------------------------

async fn assert_recall_while_parked(
    fixture: Rc<PlanReasonSpace>,
    gate: Arc<Gate>,
    started: Instant,
) {
    while !gate.was_polled() && started.elapsed() < PATIENCE {
        glommio::timer::sleep(TICK).await;
    }
    assert!(gate.is_parked(), "provider was not parked before RECALL");
    let recall_started = Instant::now();
    fixture.assert_resident_recall().await;
    let elapsed = recall_started.elapsed();
    assert!(elapsed < RECALL_LIMIT, "parked RECALL took {elapsed:?}");
    assert!(gate.is_parked(), "provider resumed before RECALL completed");
}

fn start_recall_sibling(fixture: &Rc<PlanReasonSpace>, gate: &Arc<Gate>) -> glommio::Task<()> {
    glommio::spawn_local(
        assert_recall_while_parked(Rc::clone(fixture), Arc::clone(gate), Instant::now())
            .in_current_span(),
    )
}

async fn calibrate_recall(fixture: &PlanReasonSpace) {
    let started = Instant::now();
    fixture.assert_resident_recall().await;
    let elapsed = started.elapsed();
    assert!(elapsed < RECALL_LIMIT, "unparked RECALL took {elapsed:?}");
}

/// Counts the glommio timer ticks that land while `parked()` holds, until
/// `stop` is set.
async fn count_ticks_while(parked: impl Fn() -> bool, stop: Rc<Cell<bool>>) -> u32 {
    let mut ticks = 0;
    while !stop.get() {
        glommio::timer::sleep(TICK).await;
        if parked() {
            ticks += 1;
        }
    }
    ticks
}

// ---------------------------------------------------------------------------
// Requests and outcomes.
// ---------------------------------------------------------------------------

fn text_plan(wall_ms: u32) -> PlanRequest {
    PlanRequest {
        start: PlanState::ByText(CUE.into()),
        goal: PlanState::ByText("customer handoff".into()),
        budget: PlanBudget {
            max_steps: 4,
            max_wall_time_ms: wall_ms,
            max_branches_explored: 32,
        },
        strategy_hint: None,
        session_filter: None,
        request_id: None,
        txn_id: None,
        trace: false,
        act_as: None,
    }
}

fn text_reason(wall_ms: u32) -> ReasonRequest {
    ReasonRequest {
        observation: ObservationInput::ByText(REASON_CUE.into()),
        depth: 2,
        confidence_threshold: 0.0,
        session_filter: None,
        max_inferences: 5,
        budget_wall_time_ms: wall_ms,
        request_id: None,
        txn_id: None,
        trace: false,
        act_as: None,
    }
}

fn plan_status(frames: Vec<PlanResponseFrame>) -> Option<WirePlanStatus> {
    match frames.last() {
        Some(terminal) if terminal.is_final => terminal.plan_status,
        other => panic!("expected the PLAN terminal frame, got {other:?}"),
    }
}

fn reason_status(frames: Vec<ReasonResponseFrame>) -> Option<WireReasonStatus> {
    match frames.last() {
        Some(terminal) if terminal.is_final => terminal.reason_status,
        other => panic!("expected the REASON terminal frame, got {other:?}"),
    }
}

#[test]
fn published_space_seeds_stay_in_their_space() {
    use brain_core::{EdgeKind, MemoryKind, SessionId};

    let fixture = PlanReasonSpace::new(Arc::new(SleepingDispatcher(Arc::default())));
    let published = fixture.space();
    let reasoning = published.space("reasoning");
    let sibling = published.space("sibling");
    let memory = published.seed_memory(reasoning, CUE, MemoryKind::Episodic, SessionId(2), &VECTOR);
    published.seed_link(reasoning, fixture.anchor(), memory, EdgeKind::Caused);

    let caller = published.caller(reasoning, 0);
    assert_eq!(caller.space_id, reasoning);
    let home = published.context_for(reasoning);
    assert_eq!(home.executor.caller_namespace, published.namespace());
    assert_eq!(home.executor.caller_space, reasoning);
    assert!(published
        .read(reasoning)
        .memory_get(memory)
        .unwrap()
        .is_some());
    assert!(published
        .read(reasoning)
        .memory_edge_exists(fixture.anchor(), EdgeKind::Caused, memory)
        .unwrap());
    assert_eq!(
        home.executor
            .semantic_retriever()
            .unwrap()
            .vector_for(memory)
            .unwrap(),
        Some(VECTOR)
    );

    let other = published.context_for(sibling);
    assert_eq!(other.executor.caller_space, sibling);
    assert!(published
        .read(sibling)
        .memory_get(memory)
        .unwrap()
        .is_none());
    assert_eq!(
        other
            .executor
            .semantic_retriever()
            .unwrap()
            .vector_for(memory)
            .unwrap(),
        None
    );
}

#[test]
fn fixture_generation_binding_distinguishes_absent_and_unreadable_frames() {
    run_in_glommio(|| async {
        let fixture = PlanReasonSpace::new(Arc::new(SleepingDispatcher(Arc::default())));
        let retriever = fixture.context().executor.semantic_retriever().unwrap();
        assert_eq!(
            retriever.vector_for(fixture.anchor()).unwrap(),
            Some(VECTOR)
        );
        assert_eq!(
            retriever.vector_for(fixture.evidence()).unwrap(),
            Some(VECTOR)
        );
        fixture.erase_evidence_key();
        assert_eq!(retriever.vector_for(fixture.missing_frame()).unwrap(), None);
        assert!(matches!(
            retriever.vector_for(fixture.evidence()),
            Err(SemanticError::PayloadUnreadable)
        ));
        assert_eq!(
            retriever.vector_for(fixture.anchor()).unwrap(),
            Some(VECTOR)
        );
    });
}

#[test]
fn fixture_generation_binding_isolates_sibling_space() {
    run_in_glommio(|| async {
        let fixture = PlanReasonSpace::new(Arc::new(SleepingDispatcher(Arc::default())));
        let ctx = fixture.context();
        let retriever = ctx.executor.semantic_retriever().unwrap();
        assert_eq!(retriever.vector_for(fixture.sibling()).unwrap(), None);
        let control = fixture.control();
        let tenant = ctx.executor.tenant_store().unwrap();
        let txn = tenant.read_txn().unwrap();
        assert_eq!(
            brain_metadata::memory_frames::read_memory_frame(&tenant, &txn, control).unwrap(),
            Some(VECTOR)
        );
        assert_eq!(retriever.vector_for(control).unwrap(), None);
        let plan = handle_plan(text_plan(ROOMY_WALL_MS), ctx).await.unwrap();
        assert_eq!(plan_status(plan), Some(WirePlanStatus::NoPathFound));
        let plan_searches = fixture.searches();
        assert!(plan_searches > 0);
        let reason = handle_reason(text_reason(ROOMY_WALL_MS), ctx)
            .await
            .unwrap();
        assert!(reason
            .iter()
            .flat_map(|frame| &frame.inferences)
            .all(|inference| {
                inference.supporting_memories.is_empty()
                    && inference.contradicting_memories.is_empty()
            }));
        assert_eq!(reason_status(reason), Some(WireReasonStatus::Complete));
        assert!(fixture.searches() > plan_searches);
    });
}

// ---------------------------------------------------------------------------
// 1. A parked network-style embed lets a sibling task run.
// ---------------------------------------------------------------------------

#[test]
fn text_plan_parked_embed_lets_a_sibling_task_run() {
    run_in_glommio(|| async {
        let gate = Arc::new(Gate::default());
        let fixture = Rc::new(PlanReasonSpace::new(Arc::new(GatedDispatcher(Arc::clone(
            &gate,
        )))));
        calibrate_recall(&fixture).await;
        let sibling = start_recall_sibling(&fixture, &gate);
        gate.open_after_fallback();

        let outcome = handle_plan(text_plan(ROOMY_WALL_MS), fixture.context())
            .await
            .unwrap();
        sibling.await;
        assert!(gate.has_finished());
        assert_eq!(plan_status(outcome), Some(WirePlanStatus::NoPathFound));
    })
}

#[test]
fn text_reason_parked_embed_lets_a_sibling_task_run() {
    run_in_glommio(|| async {
        let gate = Arc::new(Gate::default());
        let fixture = Rc::new(PlanReasonSpace::new(Arc::new(GatedDispatcher(Arc::clone(
            &gate,
        )))));
        calibrate_recall(&fixture).await;
        let sibling = start_recall_sibling(&fixture, &gate);
        gate.open_after_fallback();

        let outcome = handle_reason(text_reason(ROOMY_WALL_MS), fixture.context())
            .await
            .unwrap();
        sibling.await;
        assert!(gate.has_finished());
        assert_eq!(reason_status(outcome), Some(WireReasonStatus::Complete));
    })
}

async fn cancel_parked_handler(handler: impl Future, gate: &Arc<Gate>) {
    gate.open_after_fallback();
    let mut handler = Box::pin(handler);
    poll_fn(|cx| {
        assert!(
            handler.as_mut().poll(cx).is_pending(),
            "handler completed before cancellation"
        );
        if gate.is_parked() {
            Poll::Ready(())
        } else {
            Poll::Pending
        }
    })
    .await;
    drop(handler);
    assert!(
        !gate.has_waiter(),
        "cancelled handler retained the provider wait"
    );
    assert!(!gate.is_open(), "fallback opened before cancellation");
    assert!(!gate.has_finished(), "cancelled provider returned a result");
}

#[test]
fn cue_termination_dropping_plan_releases_provider() {
    run_in_glommio(|| async {
        let gate = Arc::new(Gate::default());
        let fixture = PlanReasonSpace::new(Arc::new(GatedDispatcher(Arc::clone(&gate))));
        cancel_parked_handler(
            handle_plan(text_plan(ROOMY_WALL_MS), fixture.context()),
            &gate,
        )
        .await;
    });
}

#[test]
fn cue_termination_dropping_reason_releases_provider() {
    run_in_glommio(|| async {
        let gate = Arc::new(Gate::default());
        let fixture = PlanReasonSpace::new(Arc::new(GatedDispatcher(Arc::clone(&gate))));
        cancel_parked_handler(
            handle_reason(text_reason(ROOMY_WALL_MS), fixture.context()),
            &gate,
        )
        .await;
    });
}

async fn assert_cue_deadline<T>(
    handler: impl Future<Output = Result<T, OpError>>,
    gate: &Arc<Gate>,
) -> T {
    gate.open_after_fallback();
    let started = Instant::now();
    let outcome = handler.await.unwrap();
    let elapsed = started.elapsed();
    assert!(
        elapsed >= Duration::from_millis(50) && elapsed < Duration::from_millis(250),
        "the 50 ms wall budget must end the embed before the fallback: {elapsed:?}"
    );
    assert!(gate.was_polled(), "provider was never parked");
    assert!(!gate.is_open(), "fallback opened before the deadline");
    assert!(!gate.has_waiter(), "deadline retained the provider wait");
    assert!(
        !gate.has_finished(),
        "provider returned before the deadline"
    );
    outcome
}

#[test]
fn cue_termination_plan_deadline() {
    run_in_glommio(|| async {
        let gate = Arc::new(Gate::default());
        let fixture = PlanReasonSpace::new(Arc::new(GatedDispatcher(Arc::clone(&gate))));
        let outcome =
            assert_cue_deadline(handle_plan(text_plan(50), fixture.context()), &gate).await;
        assert_eq!(plan_status(outcome), Some(WirePlanStatus::BudgetExhausted));
    });
}

#[test]
fn cue_termination_reason_deadline() {
    run_in_glommio(|| async {
        let gate = Arc::new(Gate::default());
        let fixture = PlanReasonSpace::new(Arc::new(GatedDispatcher(Arc::clone(&gate))));
        let outcome =
            assert_cue_deadline(handle_reason(text_reason(50), fixture.context()), &gate).await;
        assert_eq!(
            reason_status(outcome),
            Some(WireReasonStatus::BudgetExhausted)
        );
    });
}

struct RefusingDispatcher;

impl Dispatcher for RefusingDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async {
            Err(EmbedError::ProviderAuth {
                provider: "fixture",
            })
        })
    }

    fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async {
            Err(EmbedError::ProviderAuth {
                provider: "fixture",
            })
        })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn occupies_calling_thread(&self) -> bool {
        false
    }

    fn fingerprint(&self) -> [u8; 16] {
        [0xFA; 16]
    }
}

fn assert_provider_refusal<T: std::fmt::Debug>(outcome: Result<T, OpError>) {
    assert!(
        matches!(
            outcome,
            Err(OpError::ExecError(ExecError::EmbedFailed(
                EmbedError::ProviderAuth {
                    provider: "fixture"
                }
            )))
        ),
        "expected terminal provider refusal, got {outcome:?}"
    );
}

#[test]
fn cue_termination_provider_error() {
    run_in_glommio(|| async {
        let fixture = PlanReasonSpace::new(Arc::new(RefusingDispatcher));
        assert_provider_refusal(handle_plan(text_plan(ROOMY_WALL_MS), fixture.context()).await);
        assert_provider_refusal(handle_reason(text_reason(ROOMY_WALL_MS), fixture.context()).await);
    });
}

#[test]
fn production_path_and_reason_have_no_block_on() {
    for (file, source) in [
        (
            "path.rs",
            include_str!("../../brain-planner/src/executor/path.rs"),
        ),
        (
            "reason.rs",
            include_str!("../../brain-planner/src/executor/reason.rs"),
        ),
    ] {
        for (line, text) in source
            .lines()
            .take_while(|line| *line != "#[cfg(test)]")
            .enumerate()
        {
            assert!(!text.contains("block_on"), "{file}:{}: {text}", line + 1);
        }
    }
}

// ---------------------------------------------------------------------------
// 3. A CPU-style embed runs off the reactor.
// ---------------------------------------------------------------------------

#[test]
fn text_plan_cpu_embed_runs_off_the_reactor() {
    run_in_glommio(|| async {
        let in_pass = Arc::new(AtomicBool::new(false));
        let fixture = PlanReasonSpace::new(Arc::new(SleepingDispatcher(Arc::clone(&in_pass))));

        let stop = Rc::new(Cell::new(false));
        let watched = Arc::clone(&in_pass);
        let ticker = glommio::spawn_local(
            count_ticks_while(move || watched.load(Ordering::SeqCst), Rc::clone(&stop))
                .in_current_span(),
        );
        let outcome = handle_plan(text_plan(ROOMY_WALL_MS), fixture.context())
            .await
            .unwrap();
        stop.set(true);
        let ticks_during_pass = ticker.await;

        assert!(
            ticks_during_pass >= 5,
            "a {CPU_PASS:?} pass left the reactor {ticks_during_pass} ticks of {TICK:?}"
        );
        assert_eq!(plan_status(outcome), Some(WirePlanStatus::NoPathFound));
    })
}

struct FixtureCredential {
    namespace: &'static str,
    space: [u8; 16],
    provider: Option<Arc<dyn Dispatcher>>,
}

impl std::fmt::Debug for FixtureCredential {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FixtureCredential")
            .finish_non_exhaustive()
    }
}

impl TenantEmbedderResolver for FixtureCredential {
    fn embedder_for(
        &self,
        namespace: &str,
        space: [u8; 16],
    ) -> Result<Option<Arc<dyn Dispatcher>>, TenantEmbedderResolutionError> {
        assert_eq!(namespace, self.namespace);
        assert_eq!(space, self.space);
        Ok(self.provider.clone())
    }
}

struct CountingDispatcher {
    identity: u8,
    cues: AtomicUsize,
}

impl CountingDispatcher {
    fn new(identity: u8) -> Self {
        Self {
            identity,
            cues: AtomicUsize::new(0),
        }
    }

    fn cues(&self) -> usize {
        self.cues.load(Ordering::Relaxed)
    }
}

impl Dispatcher for CountingDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async {
            self.cues.fetch_add(1, Ordering::Relaxed);
            Ok(VECTOR)
        })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            self.cues.fetch_add(texts.len(), Ordering::Relaxed);
            Ok(vec![VECTOR; texts.len()])
        })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn occupies_calling_thread(&self) -> bool {
        false
    }

    fn fingerprint(&self) -> [u8; 16] {
        [self.identity; 16]
    }
}

#[test]
fn path_and_reason_use_namespace_credentials() {
    run_in_glommio(|| async {
        for registered in [true, false] {
            let operator = Arc::new(CountingDispatcher::new(1));
            let tenant = Arc::new(CountingDispatcher::new(2));
            let fixture = PlanReasonSpace::new(operator.clone());
            let provider = registered.then(|| tenant.clone() as Arc<dyn Dispatcher>);
            let ctx = fixture.context_with_provider(provider);
            let counts = || (tenant.cues(), operator.cues());

            let plan = handle_plan(text_plan(ROOMY_WALL_MS), &ctx).await.unwrap();
            assert_eq!(plan_status(plan), Some(WirePlanStatus::NoPathFound));
            assert_eq!(counts(), if registered { (2, 0) } else { (0, 2) });
            let path_searches = fixture.searches();
            assert!(path_searches > 0);

            let reason = handle_reason(text_reason(ROOMY_WALL_MS), &ctx)
                .await
                .unwrap();
            assert!(reason
                .iter()
                .flat_map(|frame| &frame.inferences)
                .all(|inference| {
                    inference.supporting_memories.is_empty()
                        && inference.contradicting_memories.is_empty()
                }));
            assert_eq!(reason_status(reason), Some(WireReasonStatus::Complete));
            assert_eq!(counts(), if registered { (3, 0) } else { (0, 3) });
            assert!(fixture.searches() > path_searches);
            assert_eq!(
                ctx.executor
                    .semantic_retriever()
                    .unwrap()
                    .vector_for(fixture.control())
                    .unwrap(),
                None
            );
        }
    });
}

#[test]
fn reason_refuses_erased_alignment_evidence() {
    run_in_glommio(|| async {
        let fixture = PlanReasonSpace::new(Arc::new(CountingDispatcher::new(1)));
        let published = fixture.space();
        let evidence = fixture.evidence();
        let executor = published_space::alignment_executor(
            published,
            published.space("reasoning"),
            evidence,
            REASON_CUE,
            &VECTOR,
        );
        let mut ctx = fixture.context().clone();
        ctx.executor = executor;
        let request = || text_reason(ROOMY_WALL_MS);

        let frames = handle_reason(request(), &ctx).await.unwrap();
        assert!(frames
            .iter()
            .flat_map(|frame| &frame.inferences)
            .any(|inference| inference.supporting_memories.contains(&evidence.raw())));
        assert_eq!(reason_status(frames), Some(WireReasonStatus::Complete));

        fixture.erase_evidence_key();
        let error = handle_reason(request(), &ctx)
            .await
            .expect_err("REASON must refuse erased alignment evidence without returning frames");
        assert!(
            matches!(
                &error,
                OpError::ExecError(ExecError::MetadataReadFailed(cause))
                    if cause == &SemanticError::PayloadUnreadable.to_string()
            ),
            "{error:?}"
        );
        assert_eq!(error.error_code(), brain_ops::ErrorCode::InternalError);
    });
}
