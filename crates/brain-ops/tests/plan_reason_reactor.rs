//! A text PLAN or REASON whose cue embed is parked leaves the shard reactor
//! free: a sibling task on the same executor keeps running, glommio timers keep
//! firing, and the wall budget bounds the embed.
//!
//! The network-style embedder parks on a gate. The sibling task opens it once
//! it has seen the embed polled and unfinished. A std thread opens it after
//! `FALLBACK` whatever happens, so an embed that parks the whole thread ends
//! in a failed assertion rather than a hung test.

use std::{
    cell::Cell,
    future::Future,
    pin::Pin,
    rc::Rc,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    task::{Context, Poll, Waker},
    time::{Duration, Instant},
};

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::SemanticError;
use brain_ops::{
    handlers::{plan::handle_plan, reason::handle_reason},
    test_support::run_in_glommio,
};
use brain_protocol::envelope::request::{
    ObservationInput, PlanBudget, PlanRequest, PlanState, ReasonRequest,
};
use brain_protocol::envelope::response::{
    PlanResponseFrame, PlanStatus as WirePlanStatus, ReasonResponseFrame,
    ReasonStatus as WireReasonStatus,
};

#[path = "support/plan_reason_space.rs"]
mod plan_reason_space;
use plan_reason_space::{PlanReasonSpace, CUE, VECTOR};

/// When the std thread opens a gate nobody else opened.
const FALLBACK: Duration = Duration::from_millis(300);
/// How often a sibling task wakes on its glommio timer.
const TICK: Duration = Duration::from_millis(5);
/// How long the opening sibling waits to see the embed polled.
const PATIENCE: Duration = Duration::from_secs(2);
/// A wall budget the gated embed never exhausts.
const ROOMY_WALL_MS: u32 = 5_000;

// ---------------------------------------------------------------------------
// The gate a network-style embed parks on.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Opener {
    Sibling,
    Fallback,
}

#[derive(Default)]
struct GateState {
    opened_by: Option<Opener>,
    waker: Option<Waker>,
}

/// Parks every embed until opened; records whether an embed was polled and
/// whether one finished.
#[derive(Default)]
struct Gate {
    state: Mutex<GateState>,
    polled: AtomicBool,
    finished: AtomicBool,
}

impl Gate {
    /// Opens the gate once; the first opener is the one recorded.
    fn open(&self, by: Opener) {
        let waker = {
            let mut state = self.state.lock().unwrap();
            if state.opened_by.is_some() {
                return;
            }
            state.opened_by = Some(by);
            state.waker.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    fn opened_by(&self) -> Option<Opener> {
        self.state.lock().unwrap().opened_by
    }

    fn was_polled(&self) -> bool {
        self.polled.load(Ordering::SeqCst)
    }

    fn has_finished(&self) -> bool {
        self.finished.load(Ordering::SeqCst)
    }

    /// An embed has been polled and has not returned.
    fn is_parked(&self) -> bool {
        self.was_polled() && !self.has_finished()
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
            gate.open(Opener::Fallback);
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
        if state.opened_by.is_some() {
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
        if let Ok(mut state) = self.gate.state.lock() {
            state.waker = None;
        }
    }
}

/// A network-style embedder: a pass is a wait on the gate, not work on the
/// calling thread.
struct GatedDispatcher(Arc<Gate>);

impl Dispatcher for GatedDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        let gate = Arc::clone(&self.0);
        Box::pin(async move {
            gate.wait().await;
            gate.finished.store(true, Ordering::SeqCst);
            Ok([0.0; VECTOR_DIM])
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        let gate = Arc::clone(&self.0);
        let rows = texts.len();
        Box::pin(async move {
            gate.wait().await;
            gate.finished.store(true, Ordering::SeqCst);
            Ok(vec![[0.0; VECTOR_DIM]; rows])
        })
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

/// Waits on glommio timers until the embed is polled, reports whether it was
/// still unfinished at that moment, then opens the gate.
async fn open_gate_once_parked(gate: Arc<Gate>) -> bool {
    let started = Instant::now();
    while !gate.was_polled() && started.elapsed() < PATIENCE {
        glommio::timer::sleep(TICK).await;
    }
    let progressed_while_parked = gate.is_parked();
    gate.open(Opener::Sibling);
    progressed_while_parked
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
        observation: ObservationInput::ByText("the release is blocked".into()),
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
        let fixture = PlanReasonSpace::new(Arc::new(GatedDispatcher(Arc::clone(&gate))));
        gate.open_after_fallback();

        let sibling = glommio::spawn_local(open_gate_once_parked(Arc::clone(&gate)));
        let started = Instant::now();
        let outcome = handle_plan(text_plan(ROOMY_WALL_MS), fixture.context())
            .await
            .unwrap();
        let elapsed = started.elapsed();
        let progressed_while_parked = sibling.await;

        assert!(
            progressed_while_parked,
            "the sibling task never ran while the PLAN embed was parked"
        );
        assert_eq!(gate.opened_by(), Some(Opener::Sibling));
        assert!(
            elapsed < FALLBACK,
            "PLAN waited for the fallback: {elapsed:?}"
        );
        assert!(
            gate.has_finished(),
            "the embed resumed once the gate opened"
        );
        assert_eq!(plan_status(outcome), Some(WirePlanStatus::NoPathFound));
    })
}

#[test]
fn text_reason_parked_embed_lets_a_sibling_task_run() {
    run_in_glommio(|| async {
        let gate = Arc::new(Gate::default());
        let fixture = PlanReasonSpace::new(Arc::new(GatedDispatcher(Arc::clone(&gate))));
        gate.open_after_fallback();

        let sibling = glommio::spawn_local(open_gate_once_parked(Arc::clone(&gate)));
        let started = Instant::now();
        let outcome = handle_reason(text_reason(ROOMY_WALL_MS), fixture.context())
            .await
            .unwrap();
        let elapsed = started.elapsed();
        let progressed_while_parked = sibling.await;

        assert!(
            progressed_while_parked,
            "the sibling task never ran while the REASON embed was parked"
        );
        assert_eq!(gate.opened_by(), Some(Opener::Sibling));
        assert!(
            elapsed < FALLBACK,
            "REASON waited for the fallback: {elapsed:?}"
        );
        assert!(
            gate.has_finished(),
            "the embed resumed once the gate opened"
        );
        assert_eq!(reason_status(outcome), Some(WireReasonStatus::Complete));
    })
}

// ---------------------------------------------------------------------------
// 2. The wall budget fires on a glommio timer while the embed is parked.
// ---------------------------------------------------------------------------

#[test]
fn text_plan_deadline_fires_while_embed_is_parked() {
    run_in_glommio(|| async {
        let gate = Arc::new(Gate::default());
        let fixture = PlanReasonSpace::new(Arc::new(GatedDispatcher(Arc::clone(&gate))));
        gate.open_after_fallback();

        let stop = Rc::new(Cell::new(false));
        let watched = Arc::clone(&gate);
        let ticker = glommio::spawn_local(count_ticks_while(
            move || watched.is_parked(),
            Rc::clone(&stop),
        ));
        let started = Instant::now();
        let outcome = handle_plan(text_plan(50), fixture.context()).await.unwrap();
        let elapsed = started.elapsed();
        stop.set(true);
        let ticks_while_parked = ticker.await;

        assert!(
            elapsed >= Duration::from_millis(50) && elapsed < Duration::from_millis(250),
            "the 50 ms wall budget must end the parked embed well before the {FALLBACK:?} fallback: {elapsed:?}"
        );
        assert_eq!(gate.opened_by(), None, "nobody opened the gate");
        assert!(!gate.has_finished(), "the embed never returned");
        assert!(
            ticks_while_parked > 0,
            "no sibling timer fired while the embed was parked"
        );
        assert_eq!(plan_status(outcome), Some(WirePlanStatus::BudgetExhausted));
    })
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
        let ticker = glommio::spawn_local(count_ticks_while(
            move || watched.load(Ordering::SeqCst),
            Rc::clone(&stop),
        ));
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
