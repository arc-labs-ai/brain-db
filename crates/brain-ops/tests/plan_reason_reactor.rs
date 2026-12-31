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
    handlers::plan::handle_plan,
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

#[allow(dead_code)]
#[path = "support/published_space.rs"]
mod published_space;

mod plan_reason_space {
    use super::{published_space::NAMESPACE_NAME, FixtureCredential};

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
                brain_metadata::api_keys::bits::RECALL,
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
                kinds: Vec::new(),
                speaker: None,
                entity: None,
                state: Default::default(),
                salience_floor: 0.0,
                include_edges: false,
                include_graph: false,
                include_text: true,
                txn_id: None,
                act_as: None,
                want: None,
                resolved_cell: None,
                claims_cursor: Vec::new(),
                event_operator: None,
                time_window: None,
            };
            let recall = ResidentRecall::prepare(request, &caller, self.context())
                .await
                .unwrap();
            let deadline =
                QueryDeadline::new(Instant::now() + Duration::from_secs(2), Arc::default());
            let load_keys = self.space().payload_key_loader(resident.identity().space());
            let span = Span::current();
            let result = brain_blocking::spawn(move || {
                span.in_scope(|| recall.execute(&resident, deadline, None, load_keys))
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
/// When a std thread opens a gate no sibling task opened, so a reactor the
/// embed blocked still finishes the test, as a failure.
const HANG_GUARD: Duration = Duration::from_secs(30);
const TICK: Duration = Duration::from_millis(5);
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
        self.open_after(FALLBACK);
    }

    /// Opens the gate from a std thread after `delay`.
    fn open_after(self: &Arc<Self>, delay: Duration) {
        let gate = Arc::clone(self);
        std::thread::spawn(move || {
            std::thread::sleep(delay);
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

/// The sibling RECALL runs to completion while the handler's embed stays
/// parked, and only then releases the embed. The gate opens before RECALL
/// completes only when the hang guard opened it, which is the failure: the
/// sibling could not run while the embed waited.
async fn assert_recall_while_parked(fixture: Rc<PlanReasonSpace>, gate: Arc<Gate>) {
    while !gate.was_polled() && !gate.is_open() {
        glommio::timer::sleep(TICK).await;
    }
    assert!(gate.is_parked(), "provider was not parked before RECALL");
    fixture.assert_resident_recall().await;
    assert!(gate.is_parked(), "provider resumed before RECALL completed");
    gate.open();
}

/// Starts the sibling RECALL. The gate opens once that RECALL completes, or
/// at the hang guard if the sibling never runs.
fn start_recall_sibling(fixture: &Rc<PlanReasonSpace>, gate: &Arc<Gate>) -> glommio::Task<()> {
    gate.open_after(HANG_GUARD);
    glommio::spawn_local(
        assert_recall_while_parked(Rc::clone(fixture), Arc::clone(gate)).in_current_span(),
    )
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
        txn_id: None,
        trace: true,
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
        let reason = fixture
            .reason(text_reason(ROOMY_WALL_MS), ctx)
            .await
            .unwrap();
        assert!(reason
            .iter()
            .flat_map(|frame| &frame.inferences)
            .all(|inference| {
                inference.supporting_memories.is_empty()
                    && inference.contradicting_memories.is_empty()
            }));
        let trace = reason.last().unwrap().trace.as_ref().unwrap();
        assert!(trace.base.candidates.iter().all(|candidate| {
            candidate.memory_id != fixture.sibling().raw() && candidate.memory_id != control.raw()
        }));
        assert_eq!(reason_status(reason), Some(WireReasonStatus::Complete));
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
        // The fixture's resident read answers before any embed parks.
        fixture.assert_resident_recall().await;
        let sibling = start_recall_sibling(&fixture, &gate);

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
        // The fixture's resident read answers before any embed parks.
        fixture.assert_resident_recall().await;
        let sibling = start_recall_sibling(&fixture, &gate);

        let outcome = fixture
            .reason(text_reason(ROOMY_WALL_MS), fixture.context())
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
            fixture.reason(text_reason(ROOMY_WALL_MS), fixture.context()),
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
            assert_cue_deadline(fixture.reason(text_reason(50), fixture.context()), &gate).await;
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
        assert_provider_refusal(
            fixture
                .reason(text_reason(ROOMY_WALL_MS), fixture.context())
                .await,
        );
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

            let reason = fixture
                .reason(text_reason(ROOMY_WALL_MS), &ctx)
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
            assert_eq!(fixture.searches(), path_searches);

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

/// A REASON that reaches evidence whose subject key was erased refuses rather
/// than answer over a payload it can no longer open. The observation is a
/// stored record, so the walk from it along `Supports` reaches the evidence.
#[test]
fn reason_refuses_walk_evidence_whose_subject_key_is_erased() {
    use brain_core::{EdgeKind, MemoryKind, SessionId};
    use published_space::MemorySeed;

    run_in_glommio(|| async {
        let fixture = PlanReasonSpace::new(Arc::new(CountingDispatcher::new(1)));
        let published = fixture.space();
        let space = published.space("reasoning");
        let evidence = fixture.evidence();
        let base = published.seed_record(
            space,
            MemorySeed {
                text: REASON_CUE,
                kind: MemoryKind::Episodic,
                session: SessionId(1),
                vector: Some(&VECTOR),
                subject_keyed: false,
                file_text: true,
            },
        );
        published.seed_link(space, base, evidence, EdgeKind::Supports);
        let request = || ReasonRequest {
            observation: ObservationInput::ByMemoryId(base.raw()),
            ..text_reason(ROOMY_WALL_MS)
        };

        let frames = fixture.reason(request(), fixture.context()).await.unwrap();
        assert!(frames
            .iter()
            .flat_map(|frame| &frame.inferences)
            .any(|inference| inference.supporting_memories.contains(&evidence.raw())));
        assert_eq!(reason_status(frames), Some(WireReasonStatus::Complete));

        fixture.erase_evidence_key();
        let error = fixture
            .reason(request(), fixture.context())
            .await
            .unwrap_err();
        assert!(matches!(
            error,
            OpError::ExecError(ExecError::MetadataReadFailed(_))
        ));
    });
}
