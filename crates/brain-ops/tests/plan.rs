//! Integration tests for `handle_plan`. Edges are inserted through the
//! wire LINK path.
//!
//! Drives the full pipeline:
//!   dispatcher → handle_plan → plan_path_inner → execute_path
//!   → wire PlanResponseFrame
//!
//! Memory rows are inserted directly via `MemoryMetadata::new_active`
//! so we can pin specific MemoryIds for the test scenarios; edges are
//! then created through `dispatch(RequestBody::Link(...))` so we
//! exercise the real LINK code path end-to-end.

use std::{
    rc::Rc,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

use brain_core::{EdgeKind, MemoryId, MemoryKind, SessionId, SpaceId};
use brain_embed::{Dispatcher, EmbedError, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw, SpaceVectorSource};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::MetadataDb;
use brain_ops::handlers::limits::REASONING_TEXT_MAX_BYTES;
use brain_ops::query_cues::{prepare_query_cues, CuePreparation};
use brain_ops::test_support::run_in_glommio;
use brain_ops::{dispatch, DispatchOutcome, ErrorCode, OpError, OpsContext};
use brain_planner::{ExecError, SharedMetadataDb};
use brain_protocol::envelope::request::{
    EdgeKindWire, LinkRequest, ObservationInput, PlanBudget, PlanRequest, PlanState, ReasonRequest,
    RequestBody,
};
use brain_protocol::envelope::response::{
    PlanResponseFrame, PlanStatus as WirePlanStatus, PlanTraceDirection, ReasonStatus,
    ResponseBody, TransitionKind,
};
use uuid::Uuid;

// ---------------------------------------------------------------------------
// Mock dispatcher.
// ---------------------------------------------------------------------------

struct NopDispatcher;

impl Dispatcher for NopDispatcher {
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

struct CountingDispatcher(Arc<AtomicUsize>);

impl Dispatcher for CountingDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        self.0.fetch_add(texts.len(), Ordering::SeqCst);
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

// ---------------------------------------------------------------------------
// Fixture: pre-populated memories + edges. Wires a RealWriterHandle so
// the OpsContext satisfies the executor's requirements even though
// PLAN doesn't write.
// ---------------------------------------------------------------------------

struct Fixture {
    ctx: OpsContext,
    ids: Vec<MemoryId>,
    _tempdir: tempfile::TempDir,
}

fn make_id(i: u64) -> MemoryId {
    let mut b = [0u8; 16];
    b[0..8].copy_from_slice(&i.to_be_bytes());
    MemoryId::from_be_bytes(b)
}

struct FrameReadPath;

impl SpaceVectorSource for FrameReadPath {
    fn vector_at(&self, _: u64, _: u32) -> Option<[f32; VECTOR_DIM]> {
        None
    }
}

async fn build_fixture(n_memories: usize, edges: &[(usize, EdgeKind, usize)]) -> Fixture {
    build_fixture_with_dispatcher(n_memories, edges, Arc::new(NopDispatcher)).await
}

async fn build_fixture_with_dispatcher(
    n_memories: usize,
    edges: &[(usize, EdgeKind, usize)],
    dispatcher: Arc<dyn Dispatcher>,
) -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let db_path = tempdir.path().join("metadata.redb");
    let metadata = MetadataDb::open(&db_path).unwrap();

    let space = SpaceId(Uuid::nil());
    let mut ids = Vec::with_capacity(n_memories);

    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    let metadata: SharedMetadataDb = Arc::new(metadata);
    let executor = brain_ops::test_support::keyed_executor_for_tests(
        dispatcher,
        shared,
        hnsw_writer,
        metadata.clone(),
        tempdir.path(),
    )
    .with_space_vectors(Rc::new(FrameReadPath));
    let ctx = brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor);
    // Seed the memory rows the caller actually owns, into the store its
    // writes land in. A row stamped with another namespace is walled out of
    // its own caller's reads (`memory_in_caller_scope`), and a row in the
    // shard store is in a file the read path never opens.
    let (caller_ns, tenant) = brain_ops::test_support::default_tenant(&ctx);
    let wtxn = tenant.write_txn().unwrap();
    {
        for i in 0..n_memories {
            let id = make_id((i as u64) + 1);
            ids.push(id);
            let meta = MemoryMetadata::new_active(
                id,
                caller_ns,
                space,
                SessionId(42),
                (i + 1) as u64,
                1,
                None,
                brain_core::TrustTier::Observed,
                MemoryKind::Episodic,
                [0x11; 16],
                0.5,
                16,
                1_000_000 + i as u64,
            );
            {
                let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
                table.insert(id.to_be_bytes(), meta).unwrap();
            }
            // Sealed against the row just written: these fixture memories
            // name no subject, so the text goes under the space-level
            // payload key (§3c) rather than in the clear.
            let text = format!("plan fixture memory {i}");
            brain_metadata::tables::memory_payload::put_text_self_scoped(
                &wtxn,
                tenant.subject_keys(),
                id,
                text.as_bytes(),
            )
            .unwrap();
        }
    }
    wtxn.commit().unwrap();

    // Create edges via the wire LINK path so we exercise the real
    // code (idempotency + count maintenance + redb writes).
    for (i, (src, kind, tgt)) in edges.iter().enumerate() {
        let mut request_id = [0u8; 16];
        request_id[..2].copy_from_slice(&(i as u16).to_be_bytes());
        request_id[2] = 0xEE;
        let req = LinkRequest {
            source: ids[*src].raw(),
            target: ids[*tgt].raw(),
            kind: EdgeKindWire::from(*kind),
            weight: 1.0,
            request_id,
            txn_id: None,
            act_as: None,
        };
        let _ = dispatch(
            RequestBody::Link(req),
            brain_ops::RequestCaller::for_tests(),
            &ctx,
        )
        .await
        .unwrap();
    }

    Fixture {
        ctx,
        ids,
        _tempdir: tempdir,
    }
}

fn plan_request(start: MemoryId, goal: MemoryId, max_depth: u32) -> PlanRequest {
    plan_request_traced(start, goal, max_depth, false)
}

fn plan_request_traced(
    start: MemoryId,
    goal: MemoryId,
    max_depth: u32,
    trace: bool,
) -> PlanRequest {
    PlanRequest {
        start: PlanState::ByMemoryId(start.into()),
        goal: PlanState::ByMemoryId(goal.into()),
        budget: PlanBudget {
            max_steps: max_depth,
            max_wall_time_ms: 1000,
            max_branches_explored: 32,
        },
        strategy_hint: None,
        session_filter: None,
        request_id: None,
        txn_id: None,
        trace,
        act_as: None,
    }
}

/// Collapse the streamed PLAN frames into a single observation:
/// concatenated steps from every mid-stream frame and the terminal
/// frame's `plan_status` + `is_final`. Mirrors the v1 single-frame
/// shape so the existing assertions read unchanged.
fn collect_plan_outcome(outcome: DispatchOutcome) -> PlanResponseFrame {
    let frames = unwrap_plan_stream(outcome);
    let mut steps = Vec::new();
    let mut terminal = None;
    for f in frames {
        if f.is_final {
            terminal = Some(f);
        } else {
            steps.extend(f.steps);
        }
    }
    let terminal = terminal.expect("PLAN stream must end with a terminal frame");
    PlanResponseFrame {
        steps,
        is_final: terminal.is_final,
        plan_status: terminal.plan_status,
        trace: terminal.trace,
    }
}

fn unwrap_plan_stream(outcome: DispatchOutcome) -> Vec<PlanResponseFrame> {
    match outcome {
        DispatchOutcome::Stream(bodies) => bodies
            .into_iter()
            .map(|b| match b {
                ResponseBody::Plan(p) => p,
                other => panic!("expected ResponseBody::Plan in stream, got {other:?}"),
            })
            .collect(),
        DispatchOutcome::Single(other) => {
            panic!("expected DispatchOutcome::Stream of Plan frames, got Single({other:?})")
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Full pipeline: 3 memories, A→B→C, PLAN returns 3 steps.
// ---------------------------------------------------------------------------

#[test]
fn plan_full_pipeline_returns_path() {
    run_in_glommio(|| async {
        let fix = build_fixture(3, &[(0, EdgeKind::Caused, 1), (1, EdgeKind::FollowedBy, 2)]).await;
        let req = plan_request(fix.ids[0], fix.ids[2], 4);
        let frame = collect_plan_outcome(
            dispatch(
                RequestBody::Plan(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        assert!(frame.is_final);
        assert_eq!(frame.plan_status, Some(WirePlanStatus::GoalReached));
        assert_eq!(frame.steps.len(), 3);
        assert_eq!(frame.steps[0].step_index, 0);
        assert_eq!(frame.steps[0].transition_kind, TransitionKind::Initial);
        assert_eq!(frame.steps[1].transition_kind, TransitionKind::Causal);
        assert_eq!(frame.steps[2].transition_kind, TransitionKind::Temporal);
        assert_eq!(frame.steps[0].estimated_distance_to_goal, 2.0);
        assert_eq!(frame.steps[2].estimated_distance_to_goal, 0.0);
    })
}

// ---------------------------------------------------------------------------
// 2. No path → empty steps + NoPathFound status.
// ---------------------------------------------------------------------------

#[test]
fn plan_no_path_returns_no_path_status() {
    run_in_glommio(|| async {
        let fix = build_fixture(3, &[(0, EdgeKind::Caused, 1)]).await;
        let req = plan_request(fix.ids[0], fix.ids[2], 4);
        let frame = collect_plan_outcome(
            dispatch(
                RequestBody::Plan(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(frame.steps.is_empty());
        assert_eq!(frame.plan_status, Some(WirePlanStatus::NoPathFound));
    })
}

#[test]
fn plan_by_vector_is_refused_on_both_endpoints() {
    run_in_glommio(|| async {
        let fix = build_fixture(2, &[(0, EdgeKind::Caused, 1)]).await;
        let request = plan_request(fix.ids[0], fix.ids[1], 2);
        let vector = PlanState::ByVector {
            offset: 0,
            dim: 384,
        };
        let mut vector_start = request.clone();
        vector_start.start = vector.clone();
        let mut vector_goal = request;
        vector_goal.goal = vector;

        for (endpoint, request) in [("start", vector_start), ("goal", vector_goal)] {
            let err = dispatch(
                RequestBody::Plan(request),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap_err();
            assert_eq!(err.error_code(), ErrorCode::InvalidRequest, "{endpoint}");
            assert!(
                matches!(
                    err,
                    OpError::PlanError(brain_planner::PlanError::Unsupported(
                        "PLAN endpoint ByVector is not supported"
                    ))
                ),
                "expected planner refusal for {endpoint}, got {err:?}"
            );
        }
    })
}

#[test]
fn plan_by_text_enforces_byte_cap_on_both_endpoints() {
    run_in_glommio(|| async {
        let fix = build_fixture(0, &[]).await;
        let at_cap = "é".repeat(REASONING_TEXT_MAX_BYTES / "é".len());
        let mut req = plan_request(MemoryId::from_raw(1), MemoryId::from_raw(2), 4);
        req.start = PlanState::ByText(at_cap.clone());
        req.goal = PlanState::ByText(at_cap.clone());
        dispatch(
            RequestBody::Plan(req.clone()),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();

        let over_cap = PlanState::ByText(at_cap + "a");
        let mut oversized_start = req.clone();
        oversized_start.start = over_cap.clone();
        req.goal = over_cap;
        for (field, mut oversized) in [("start", oversized_start), ("goal", req)] {
            oversized.budget.max_steps = 0;
            let err = dispatch(
                RequestBody::Plan(oversized),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap_err();
            assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
            assert!(
                matches!(&err, OpError::InvalidField { field: actual, .. } if actual == field),
                "expected InvalidField for {field}, got {err:?}"
            );
        }
    })
}

#[test]
fn plan_session_filter_limit_accepts_1024_and_rejects_1025_before_planning() {
    run_in_glommio(|| async {
        let calls = Arc::new(AtomicUsize::new(0));
        let fix =
            build_fixture_with_dispatcher(1, &[], Arc::new(CountingDispatcher(calls.clone())))
                .await;
        let mut at_limit = plan_request(fix.ids[0], fix.ids[0], 2);
        at_limit.session_filter = Some((0..1024).collect());
        assert!(dispatch(
            RequestBody::Plan(at_limit),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .is_ok());
        let calls_before_oversized = calls.load(Ordering::SeqCst);

        let mut oversized = plan_request(fix.ids[0], fix.ids[0], 2);
        oversized.start = PlanState::ByText("start".into());
        oversized.goal = PlanState::ByText("goal".into());
        oversized.session_filter = Some((0..1025).collect());
        let err = dispatch(
            RequestBody::Plan(oversized),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
        assert!(matches!(&err, OpError::InvalidField { field, .. } if field == "session_filter"));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            calls_before_oversized,
            "oversized filter reached embedding/provider work"
        );
    })
}

#[test]
fn unknown_session_returns_no_plan_path_and_an_empty_reason_base() {
    run_in_glommio(|| async {
        let fixture = build_fixture(0, &[]).await;
        let mut plan = plan_request(MemoryId::from_raw(1), MemoryId::from_raw(2), 4);
        plan.start = PlanState::ByText("release".into());
        plan.goal = PlanState::ByText("customer handoff".into());
        plan.session_filter = Some(vec![99]);
        let caller = brain_ops::RequestCaller::for_tests();
        let plan_frame = collect_plan_outcome(
            dispatch(RequestBody::Plan(plan), caller, &fixture.ctx)
                .await
                .unwrap(),
        );
        assert_eq!(plan_frame.plan_status, Some(WirePlanStatus::NoPathFound));
        assert!(plan_frame.steps.is_empty());

        let reason = ReasonRequest {
            observation: ObservationInput::ByText("release".into()),
            depth: 2,
            confidence_threshold: 0.0,
            session_filter: Some(vec![99]),
            max_inferences: 5,
            budget_wall_time_ms: 1_000,
            request_id: None,
            txn_id: None,
            trace: true,
            act_as: None,
        };
        let outcome = dispatch(
            RequestBody::Reason(reason),
            brain_ops::RequestCaller::for_tests(),
            &fixture.ctx,
        )
        .await
        .unwrap();
        let DispatchOutcome::Stream(frames) = outcome else {
            panic!("expected a REASON stream");
        };
        let Some(ResponseBody::Reason(terminal)) = frames.last() else {
            panic!("expected the REASON terminal frame");
        };
        assert!(terminal.is_final);
        assert_eq!(terminal.reason_status, Some(ReasonStatus::Complete));
        assert!(terminal.inferences.is_empty());
        assert!(terminal.trace.as_ref().unwrap().base.candidates.is_empty());
    });
}

// ---------------------------------------------------------------------------
// 3. Transition mapping: ensure CAUSED → Causal and FollowedBy → Temporal.
// ---------------------------------------------------------------------------

#[test]
fn plan_step_transitions_map_correctly() {
    run_in_glommio(|| async {
        let fix = build_fixture(2, &[(0, EdgeKind::Caused, 1)]).await;
        let req = plan_request(fix.ids[0], fix.ids[1], 2);
        let frame = collect_plan_outcome(
            dispatch(
                RequestBody::Plan(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(frame.steps[0].transition_kind, TransitionKind::Initial);
        assert_eq!(frame.steps[1].transition_kind, TransitionKind::Causal);
    })
}

// ---------------------------------------------------------------------------
// 4. Validation: max_steps=0 → planner rejects.
// ---------------------------------------------------------------------------

#[test]
fn plan_invalid_budget_returns_plan_error() {
    run_in_glommio(|| async {
        let fix = build_fixture(2, &[(0, EdgeKind::Caused, 1)]).await;
        let mut req = plan_request(fix.ids[0], fix.ids[1], 0);
        req.budget.max_steps = 0;
        let err = dispatch(
            RequestBody::Plan(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(err, OpError::PlanError(_)),
            "max_steps=0 must be a planner validation failure, got {err:?}"
        );
        assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
    })
}

// ---------------------------------------------------------------------------
// 5. ByMemoryId endpoints work (no embed required).
// ---------------------------------------------------------------------------

#[test]
fn plan_by_memory_id_skips_recall() {
    run_in_glommio(|| async {
        let fix = build_fixture(2, &[(0, EdgeKind::Caused, 1)]).await;
        // Plan with ByMemoryId on both endpoints; even though the
        // dispatcher is a no-op, the executor should not need to embed.
        let req = plan_request(fix.ids[0], fix.ids[1], 2);
        let frame = collect_plan_outcome(
            dispatch(
                RequestBody::Plan(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(frame.plan_status, Some(WirePlanStatus::GoalReached));
        assert_eq!(frame.steps.len(), 2);
        let id0: u128 = fix.ids[0].into();
        let id1: u128 = fix.ids[1].into();
        assert_eq!(frame.steps[0].memory_id, id0);
        assert_eq!(frame.steps[1].memory_id, id1);
    })
}

// ---------------------------------------------------------------------------
// 6. trace = false (default): terminal frame carries no trace payload.
// ---------------------------------------------------------------------------

#[test]
fn plan_trace_false_omits_trace_payload() {
    run_in_glommio(|| async {
        let fix = build_fixture(3, &[(0, EdgeKind::Caused, 1), (1, EdgeKind::FollowedBy, 2)]).await;
        let req = plan_request(fix.ids[0], fix.ids[2], 4);
        let frame = collect_plan_outcome(
            dispatch(
                RequestBody::Plan(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(frame.trace.is_none());
    })
}

// ---------------------------------------------------------------------------
// 7. trace = true: terminal frame carries the full bidirectional-BFS trace,
//    with real (non-empty) text on every explored node and meeting point.
// ---------------------------------------------------------------------------

#[test]
fn plan_trace_true_populates_explored_and_meeting_points() {
    run_in_glommio(|| async {
        let fix = build_fixture(3, &[(0, EdgeKind::Caused, 1), (1, EdgeKind::FollowedBy, 2)]).await;
        let req = plan_request_traced(fix.ids[0], fix.ids[2], 4, true);
        let frame = collect_plan_outcome(
            dispatch(
                RequestBody::Plan(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(frame.plan_status, Some(WirePlanStatus::GoalReached));

        let trace = frame
            .trace
            .expect("trace = true must populate the trace payload");
        assert!(!trace.explored.is_empty());
        assert!(!trace.meeting_points.is_empty());

        let id0: u128 = fix.ids[0].raw();
        let id2: u128 = fix.ids[2].raw();

        // The forward seed (start) is explored at depth 0 with no parent.
        let seed = trace
            .explored
            .iter()
            .find(|n| n.memory_id == id0 && n.direction == PlanTraceDirection::Forward)
            .expect("forward seed must be in the explored set");
        assert_eq!(seed.depth, 0);
        assert!(seed.parent_edge.is_none());
        assert!(!seed.text.is_empty());

        // Every explored node carries real text.
        for n in &trace.explored {
            assert!(!n.text.is_empty(), "explored node missing text");
        }

        // The goal node is a meeting point that made it into the result.
        let meet = trace
            .meeting_points
            .iter()
            .find(|m| m.memory_id == id2)
            .expect("goal node must be a meeting point");
        assert!(meet.included_in_result);
        assert!(!meet.text.is_empty());
    })
}

// ---------------------------------------------------------------------------
// 8. Regression: ByText endpoints whose ANN neighbourhoods overlap.
//
// Live repro: a space holding just two memories, PLAN start "Priya is based
// in Bangalore" → goal "Priya leads the EU office in Lisbon". Both memories
// sit in the top-K of BOTH cues, so seeding both BFS sides from the unsplit
// top-K makes the executor report each as a trivial start == goal "path" —
// two frames of one step each (step_index 0, Initial, distance 0), goal
// memory first.
// With the endpoints split by anchor the plan is the single real path
// start → goal, numbered from the start.
// ---------------------------------------------------------------------------

/// Keyword-driven embedder: each city gets its own axis plus a small shared
/// component, so the two memories are mildly similar (both land in each
/// cue's top-K) but each cue's nearest memory is its own.
struct CityDispatcher;

impl Dispatcher for CityDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let mut v = [0.0f32; VECTOR_DIM];
            if text.contains("Bangalore") {
                v[0] = 1.0;
            } else if text.contains("Lisbon") {
                v[1] = 1.0;
            } else {
                v[3] = 1.0;
            }
            v[2] = 0.3;
            Ok(v)
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(texts.len());
            for t in texts {
                out.push(self.embed(t).await?);
            }
            Ok(out)
        })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xC1; 16]
    }
}

#[test]
fn plan_by_text_overlapping_endpoints_returns_start_to_goal_path() {
    use brain_protocol::envelope::response::EncodeResponse;
    use brain_protocol::EncodeRequest;

    run_in_glommio(|| async {
        let tempdir = tempfile::tempdir().unwrap();
        let metadata: SharedMetadataDb =
            Arc::new(MetadataDb::open(tempdir.path().join("metadata.redb")).unwrap());
        let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let executor = brain_ops::test_support::keyed_executor_for_tests(
            Arc::new(CityDispatcher) as Arc<dyn Dispatcher>,
            shared,
            hnsw_writer,
            metadata.clone(),
            tempdir.path(),
        );
        let ctx = brain_ops::test_support::ops_context_for_tests(executor, tempdir.path());

        let mut ids = Vec::new();
        for (i, text) in [
            "Priya is based in Bangalore",
            "Priya leads the EU office in Lisbon",
        ]
        .iter()
        .enumerate()
        {
            let out = dispatch(
                RequestBody::Encode(EncodeRequest {
                    text: (*text).into(),
                    session_id: 1,
                    request_id: [0x40 + i as u8; 16],
                    txn_id: None,
                    occurred_at_unix_nanos: None,
                    act_as: None,
                    wait: brain_protocol::WaitMode::Ack,
                    allow_duplicates: true,
                }),
                brain_ops::RequestCaller::for_tests(),
                &ctx,
            )
            .await
            .unwrap();
            match out {
                DispatchOutcome::Single(ResponseBody::Encode(EncodeResponse {
                    memory_id, ..
                })) => ids.push(memory_id),
                other => panic!("expected Encode, got {other:?}"),
            }
        }
        let (bangalore, lisbon) = (ids[0], ids[1]);
        assert_ne!(bangalore, lisbon);

        // The causal hop the plan should find: Bangalore → Lisbon.
        dispatch(
            RequestBody::Link(LinkRequest {
                source: bangalore,
                target: lisbon,
                kind: EdgeKindWire::from(EdgeKind::Caused),
                weight: 1.0,
                request_id: [0x5E; 16],
                txn_id: None,
                act_as: None,
            }),
            brain_ops::RequestCaller::for_tests(),
            &ctx,
        )
        .await
        .unwrap();

        let req = PlanRequest {
            start: PlanState::ByText("Priya is based in Bangalore".into()),
            goal: PlanState::ByText("Priya leads the EU office in Lisbon".into()),
            budget: PlanBudget {
                max_steps: 4,
                max_wall_time_ms: 1000,
                max_branches_explored: 32,
            },
            strategy_hint: None,
            session_filter: None,
            request_id: None,
            txn_id: None,
            trace: false,
            act_as: None,
        };
        let frames = unwrap_plan_stream(
            dispatch(
                RequestBody::Plan(req),
                brain_ops::RequestCaller::for_tests(),
                &ctx,
            )
            .await
            .unwrap(),
        );
        let paths: Vec<_> = frames.iter().filter(|f| !f.is_final).collect();
        let terminal = frames.last().expect("terminal frame");
        assert!(terminal.is_final);
        assert_eq!(terminal.plan_status, Some(WirePlanStatus::GoalReached));

        // No degenerate one-node "paths": the endpoints resolved to
        // different memories, so every path must span start → goal.
        for p in &paths {
            assert!(
                p.steps.len() >= 2,
                "one-node path means start/goal collapsed: {:?}",
                p.steps
            );
        }
        let best = &paths.first().expect("at least one path").steps;
        assert_eq!(best.len(), 2);
        assert_eq!(best[0].memory_id, bangalore, "path starts at the start");
        assert_eq!(best[1].memory_id, lisbon, "path ends at the goal");
        assert_eq!(best[0].step_index, 0);
        assert_eq!(best[1].step_index, 1);
        assert_eq!(best[0].transition_kind, TransitionKind::Initial);
        assert_ne!(best[1].transition_kind, TransitionKind::Initial);
        assert_eq!(best[0].estimated_distance_to_goal, 1.0);
        assert_eq!(best[1].estimated_distance_to_goal, 0.0);
    })
}

// ---------------------------------------------------------------------------
// 9. Text cues are embedded before execution, under the wall budget.
// ---------------------------------------------------------------------------

/// A network-style embedder whose answer never arrives.
struct NeverDispatcher;

impl Dispatcher for NeverDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(std::future::pending())
    }
    fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(std::future::pending())
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn occupies_calling_thread(&self) -> bool {
        false
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

/// A provider that rejects every call.
struct RejectingDispatcher;

impl Dispatcher for RejectingDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async { Err(EmbedError::ProviderAuth { provider: "test" }) })
    }
    fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async { Err(EmbedError::ProviderAuth { provider: "test" }) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn occupies_calling_thread(&self) -> bool {
        false
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

/// A CPU-style embedder that takes `EMBED_MS` per pass.
struct SlowDispatcher(Arc<AtomicUsize>);

const EMBED_MS: u64 = 80;

impl Dispatcher for SlowDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async {
            std::thread::sleep(Duration::from_millis(EMBED_MS));
            Ok([0.0; VECTOR_DIM])
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        self.0.fetch_add(1, Ordering::SeqCst);
        Box::pin(async move {
            std::thread::sleep(Duration::from_millis(EMBED_MS));
            Ok(vec![[0.0; VECTOR_DIM]; texts.len()])
        })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

fn text_plan_request(wall_ms: u32) -> PlanRequest {
    let mut req = plan_request(MemoryId::from_raw(1), MemoryId::from_raw(2), 4);
    req.start = PlanState::ByText("release".into());
    req.goal = PlanState::ByText("customer handoff".into());
    req.budget.max_wall_time_ms = wall_ms;
    req
}

#[test]
fn plan_text_cue_timeout_is_budget_exhausted() {
    run_in_glommio(|| async {
        let fix = build_fixture_with_dispatcher(2, &[], Arc::new(NeverDispatcher)).await;
        let started = Instant::now();
        let frames = unwrap_plan_stream(
            dispatch(
                RequestBody::Plan(text_plan_request(50)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        let elapsed = started.elapsed();
        assert!(
            elapsed >= Duration::from_millis(50) && elapsed < Duration::from_secs(5),
            "the wall budget bounds the embed: {elapsed:?}"
        );
        assert_eq!(frames.len(), 1, "only the terminal frame: nothing executed");
        assert!(frames[0].is_final);
        assert!(frames[0].steps.is_empty());
        assert!(frames[0].trace.is_none());
        assert_eq!(frames[0].plan_status, Some(WirePlanStatus::BudgetExhausted));
    })
}

#[test]
fn plan_text_cue_embed_error_maps_as_before() {
    run_in_glommio(|| async {
        let fix = build_fixture_with_dispatcher(2, &[], Arc::new(RejectingDispatcher)).await;
        let err = dispatch(
            RequestBody::Plan(text_plan_request(1_000)),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert!(
            matches!(
                err,
                OpError::ExecError(ExecError::EmbedFailed(EmbedError::ProviderAuth {
                    provider: "test"
                }))
            ),
            "expected the executor's embed failure, got {err:?}"
        );
        assert_eq!(err.error_code(), ErrorCode::InternalError);
    })
}

#[test]
fn text_cue_embed_time_is_charged_to_the_wall_budget() {
    run_in_glommio(|| async {
        let calls = Arc::new(AtomicUsize::new(0));
        let fix =
            build_fixture_with_dispatcher(0, &[], Arc::new(SlowDispatcher(calls.clone()))).await;

        let mut wall_ms = 1_000;
        let prepared = prepare_query_cues(
            &fix.ctx,
            &["release", "customer handoff", "release"],
            &mut wall_ms,
        )
        .await
        .unwrap();
        let CuePreparation::Ready(cues) = prepared else {
            panic!("an 80 ms embed fits a 1000 ms budget");
        };
        assert_eq!(calls.load(Ordering::SeqCst), 1, "one batch pass");
        assert_eq!(cues.len(), 2, "one cue per distinct text");
        assert!(cues.get("release").is_some());
        assert!(cues.get("customer handoff").is_some());
        assert!(
            wall_ms <= 1_000 - EMBED_MS as u32,
            "embed time not charged: {wall_ms} ms left"
        );

        let mut wall_ms = 1_000;
        let prepared = prepare_query_cues(&fix.ctx, &[], &mut wall_ms)
            .await
            .unwrap();
        let CuePreparation::Ready(cues) = prepared else {
            panic!("no text needs no embed");
        };
        assert!(cues.is_empty());
        assert_eq!(wall_ms, 1_000, "nothing embedded, nothing charged");
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    })
}

#[test]
fn a_timed_out_cue_embed_leaves_no_wall_budget() {
    run_in_glommio(|| async {
        let fix = build_fixture_with_dispatcher(0, &[], Arc::new(NeverDispatcher)).await;
        let mut wall_ms = 30;
        let prepared = prepare_query_cues(&fix.ctx, &["release"], &mut wall_ms)
            .await
            .unwrap();
        assert!(matches!(prepared, CuePreparation::BudgetExhausted));
        assert_eq!(wall_ms, 0);
    })
}

// ---------------------------------------------------------------------------
// 10. The handler hands the executor only the budget the embed left.
// ---------------------------------------------------------------------------

/// The wall budget of the handler-level charge test, the CPU embed that spends
/// most of it, and the per-neighbour stored-vector read that makes the first
/// forward expansion outlast what is left.
const CHARGED_WALL_MS: u32 = 600;
const CHARGED_EMBED: Duration = Duration::from_millis(400);
const NEIGHBOUR_READ: Duration = Duration::from_millis(150);

/// A CPU-style embedder: every pass sleeps `CHARGED_EMBED` on the blocking
/// lane. "start" embeds on lane 0 and every other text on lane 1.
struct ChargedEmbedder;

fn lane(text: &str) -> [f32; VECTOR_DIM] {
    let mut v = [0.0; VECTOR_DIM];
    v[usize::from(text != "start")] = 1.0;
    v
}

impl Dispatcher for ChargedEmbedder {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            std::thread::sleep(CHARGED_EMBED);
            Ok(lane(text))
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            std::thread::sleep(CHARGED_EMBED);
            Ok(texts.iter().map(|text| lane(text)).collect())
        })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xCE; 16]
    }
}

/// Resolves the lane-0 cue to `start` and any other cue to `goal`, and reads
/// each stored vector in `NEIGHBOUR_READ`.
struct SlowVectors {
    start: MemoryId,
    goal: MemoryId,
}

impl brain_index::SemanticRetriever for SlowVectors {
    fn retrieve(
        &self,
        query: &brain_index::SemanticQuery,
        _: brain_index::SemanticScope,
        _: &brain_index::SemanticRetrieverConfig,
        _: Option<&dyn SpaceVectorSource>,
    ) -> Result<Vec<brain_index::RankedItem>, brain_index::SemanticError> {
        let brain_index::SemanticQuery::Vector(vector) = query else {
            panic!("PLAN searches by its prepared vector");
        };
        let id = if vector[0] > 0.5 {
            self.start
        } else {
            self.goal
        };
        Ok(vec![brain_index::RankedItem {
            id: brain_index::RankedItemId::Memory(id),
            rank: 1,
            score: 1.0,
            snippet: None,
        }])
    }

    fn vector_for(
        &self,
        _: MemoryId,
    ) -> Result<Option<[f32; VECTOR_DIM]>, brain_index::SemanticError> {
        std::thread::sleep(NEIGHBOUR_READ);
        Ok(Some(lane("goal")))
    }
}

/// start → a, start → b, a → goal. The forward side expands `start` first and
/// reads two stored vectors to order `a` and `b`; only then can the backward
/// side meet it at `a`.
async fn charged_fixture() -> Fixture {
    let mut fix = build_fixture_with_dispatcher(
        4,
        &[
            (0, EdgeKind::Caused, 1),
            (0, EdgeKind::Caused, 2),
            (1, EdgeKind::Caused, 3),
        ],
        Arc::new(ChargedEmbedder),
    )
    .await;
    fix.ctx.executor = fix
        .ctx
        .executor
        .clone()
        .with_semantic_retriever(Arc::new(SlowVectors {
            start: fix.ids[0],
            goal: fix.ids[3],
        }));
    fix
}

fn charged_plan_request() -> PlanRequest {
    let mut req = plan_request(MemoryId::from_raw(1), MemoryId::from_raw(2), 4);
    req.start = PlanState::ByText("start".into());
    req.goal = PlanState::ByText("goal".into());
    req.budget.max_wall_time_ms = CHARGED_WALL_MS;
    req
}

/// With the whole budget the search outlasts its first forward expansion and
/// reaches the goal; after a 400 ms embed of a 600 ms budget, the 300 ms that
/// expansion takes exceeds the 200 ms left, and the plan stops on its wall
/// budget. A handler that gave the executor the full budget again would answer
/// `GoalReached` here, in about 1.5× the caller's budget.
#[test]
fn text_plan_executes_on_the_budget_its_embed_left() {
    run_in_glommio(|| async {
        let fix = charged_fixture().await;
        let mut by_id = plan_request(fix.ids[0], fix.ids[3], 4);
        by_id.budget.max_wall_time_ms = CHARGED_WALL_MS;
        let unembedded = collect_plan_outcome(
            dispatch(
                RequestBody::Plan(by_id),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(
            unembedded.plan_status,
            Some(WirePlanStatus::GoalReached),
            "the full budget covers the search"
        );

        let started = Instant::now();
        let frames = unwrap_plan_stream(
            dispatch(
                RequestBody::Plan(charged_plan_request()),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        let elapsed = started.elapsed();
        let terminal = frames.last().expect("terminal frame");
        assert_eq!(
            terminal.plan_status,
            Some(WirePlanStatus::BudgetExhausted),
            "the executor ran on the full budget after a {CHARGED_EMBED:?} embed: {elapsed:?}"
        );
        assert!(
            frames.iter().all(|frame| frame.is_final),
            "no path is emitted"
        );
    })
}

// ---------------------------------------------------------------------------
// 11. A transaction id is checked before any cue is embedded.
// ---------------------------------------------------------------------------

#[test]
fn text_plan_with_unknown_txn_is_refused_before_its_cues_embed() {
    run_in_glommio(|| async {
        let fix = build_fixture_with_dispatcher(2, &[], Arc::new(NeverDispatcher)).await;
        let mut req = text_plan_request(50);
        req.txn_id = Some([0x7A; 16]);
        let started = Instant::now();
        let err = dispatch(
            RequestBody::Plan(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, OpError::TxnNotFound), "{err:?}");
        assert_eq!(err.error_code(), ErrorCode::TxnNotFound);
        assert!(
            started.elapsed() < Duration::from_millis(50),
            "the refusal waited on the embed"
        );

        let calls = Arc::new(AtomicUsize::new(0));
        let fix =
            build_fixture_with_dispatcher(2, &[], Arc::new(CountingDispatcher(calls.clone())))
                .await;
        let before = calls.load(Ordering::SeqCst);
        let mut req = text_plan_request(1_000);
        req.txn_id = Some([0x7A; 16]);
        let err = dispatch(
            RequestBody::Plan(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap_err();
        assert!(matches!(err, OpError::TxnNotFound), "{err:?}");
        assert_eq!(calls.load(Ordering::SeqCst), before, "no cue was embedded");
    })
}
