//! REASON handler output tests for a published space.

#[path = "support/plan_reason_space.rs"]
#[allow(dead_code)]
mod plan_reason_space;
#[path = "support/published_space.rs"]
#[allow(dead_code)]
mod published_space;

use std::sync::{
    atomic::{AtomicUsize, Ordering},
    Arc,
};

use brain_core::{
    EdgeKind, Entity, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId,
    MemoryKind, SessionId, Statement, StatementKind, StatementObject, StatementValue, SubjectRef,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_ops::handlers::limits::REASONING_TEXT_MAX_BYTES;
use brain_ops::test_support::run_in_glommio;
use brain_ops::{ErrorCode, OpError, OpsContext, RequestCaller};
use brain_protocol::envelope::request::{ObservationInput, ReasonRequest};
use brain_protocol::envelope::response::{
    InferenceKind, ReasonResponseFrame, ReasonStatus as WireReasonStatus,
};

use plan_reason_space::{PlanReasonSpace, VECTOR};

// ---------------------------------------------------------------------------
// Dispatcher.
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
// Fixture.
// ---------------------------------------------------------------------------

struct Fixture {
    space: PlanReasonSpace,
    caller: RequestCaller,
    ids: Vec<MemoryId>,
}

impl Fixture {
    fn context(&self) -> &OpsContext {
        self.space.space().context_for(self.caller.space_id)
    }
}

fn build_fixture(n_memories: usize, edges: &[(usize, EdgeKind, usize)]) -> Fixture {
    build_fixture_with_dispatcher(n_memories, edges, Arc::new(NopDispatcher))
}

fn build_fixture_with_dispatcher(
    n_memories: usize,
    edges: &[(usize, EdgeKind, usize)],
    dispatcher: Arc<dyn Dispatcher>,
) -> Fixture {
    let space = PlanReasonSpace::new(dispatcher);
    let published = space.space();
    let space_id = published.space("reasoning");
    let caller = published.caller(space_id, u32::MAX);
    let session = SessionId(42);
    let ids: Vec<_> = (0..n_memories)
        .map(|i| {
            let text = format!("reason fixture memory {i}");
            published.seed_memory(space_id, &text, MemoryKind::Episodic, session, &VECTOR)
        })
        .collect();
    for &(source, kind, target) in edges {
        published.seed_link(space_id, ids[source], ids[target], kind);
    }

    Fixture { space, caller, ids }
}

fn reason_req(observation: ObservationInput, depth: u32, max_inferences: u32) -> ReasonRequest {
    reason_req_traced(observation, depth, max_inferences, false)
}

fn reason_req_traced(
    observation: ObservationInput,
    depth: u32,
    max_inferences: u32,
    trace: bool,
) -> ReasonRequest {
    ReasonRequest {
        observation,
        depth,
        confidence_threshold: 0.0,
        session_filter: None,
        max_inferences,
        budget_wall_time_ms: 1000,
        txn_id: None,
        trace,
        act_as: None,
    }
}

/// Collapse the streamed REASON frames into a single observation:
/// concatenated inference steps from every mid-stream frame and the
/// terminal frame's `reason_status` + `is_final`. Mirrors the v1
/// single-frame shape so existing assertions read unchanged.
fn collect_reason_frames(frames: Vec<ReasonResponseFrame>) -> ReasonResponseFrame {
    let mut inferences = Vec::new();
    let mut terminal = None;
    for f in frames {
        if f.is_final {
            terminal = Some(f);
        } else {
            inferences.extend(f.inferences);
        }
    }
    let terminal = terminal.expect("REASON stream must end with a terminal frame");
    ReasonResponseFrame {
        inferences,
        is_final: terminal.is_final,
        reason_status: terminal.reason_status,
        trace: terminal.trace,
    }
}

// ---------------------------------------------------------------------------
// 1. Full pipeline: supports + contradicts → one InferenceStep.
// ---------------------------------------------------------------------------

#[test]
fn reason_full_pipeline_emits_one_inference() {
    run_in_glommio(|| async {
        let fix = build_fixture(
            4,
            &[
                (0, EdgeKind::Supports, 1),
                (0, EdgeKind::Supports, 2),
                (0, EdgeKind::Contradicts, 3),
            ],
        );
        let req = reason_req(ObservationInput::ByMemoryId(fix.ids[0].into()), 2, 10);
        let frame = collect_reason_frames(fix.space.reason(req, fix.context()).await.unwrap());

        assert!(frame.is_final);
        assert_eq!(frame.reason_status, Some(WireReasonStatus::Complete));
        assert_eq!(frame.inferences.len(), 1);
        let inf = &frame.inferences[0];
        assert_eq!(inf.step_index, 0);
        assert_eq!(inf.inference_kind, InferenceKind::EvidenceAccumulation);
        // base + 2 traversed supports = 3 supporting; 1 contradicting.
        assert_eq!(inf.supporting_memories.len(), 3);
        assert_eq!(inf.contradicting_memories.len(), 1);
        assert!(inf.confidence > 0.0);
        // ByMemoryId observation → claim is empty (documented v1 gap).
        assert_eq!(inf.claim, "");
    })
}

// ---------------------------------------------------------------------------
// 2. No evidence → confidence reflects only the direct-similarity base.
// ---------------------------------------------------------------------------

#[test]
fn reason_isolated_base_returns_only_self() {
    run_in_glommio(|| async {
        let fix = build_fixture(1, &[]);
        let req = reason_req(ObservationInput::ByMemoryId(fix.ids[0].into()), 2, 10);
        let frame = collect_reason_frames(fix.space.reason(req, fix.context()).await.unwrap());
        let inf = &frame.inferences[0];
        assert_eq!(inf.supporting_memories.len(), 1);
        assert!(inf.contradicting_memories.is_empty());
        // sum_s = 1.0, sum_c = 0 → confidence = 1.0.
        assert_eq!(inf.confidence, 1.0);
        assert_eq!(frame.reason_status, Some(WireReasonStatus::Complete));
    })
}

// ---------------------------------------------------------------------------
// 3. Invalid depth → planner validation error.
// ---------------------------------------------------------------------------

#[test]
fn reason_invalid_depth_returns_plan_error() {
    run_in_glommio(|| async {
        let fix = build_fixture(1, &[]);
        let req = reason_req(ObservationInput::ByMemoryId(fix.ids[0].into()), 0, 5);
        let err = fix.space.reason(req, fix.context()).await.unwrap_err();
        assert!(
            matches!(err, OpError::PlanError(_)),
            "depth=0 must be a planner validation failure, got {err:?}"
        );
        assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
    })
}

// ---------------------------------------------------------------------------
// 4. Inference kind is EvidenceAccumulation for v1.
// ---------------------------------------------------------------------------

#[test]
fn reason_kind_categorisation_uses_evidence_accumulation() {
    run_in_glommio(|| async {
        let fix = build_fixture(2, &[(0, EdgeKind::Supports, 1)]);
        let req = reason_req(ObservationInput::ByMemoryId(fix.ids[0].into()), 2, 10);
        let frame = collect_reason_frames(fix.space.reason(req, fix.context()).await.unwrap());
        assert_eq!(
            frame.inferences[0].inference_kind,
            InferenceKind::EvidenceAccumulation
        );
    })
}

// ---------------------------------------------------------------------------
// 5. ByText observation: claim is preserved on the wire.
// ---------------------------------------------------------------------------

#[test]
fn reason_by_text_preserves_claim() {
    run_in_glommio(|| async {
        let fix = build_fixture(1, &[]);
        let req = reason_req(ObservationInput::ByText("is the sky blue?".into()), 2, 5);
        let frame = collect_reason_frames(fix.space.reason(req, fix.context()).await.unwrap());
        let inf = &frame.inferences[0];
        assert_eq!(inf.claim, "is the sky blue?");
        // Empty index + NopDispatcher → no base, no evidence.
        assert!(inf.supporting_memories.is_empty());
        assert!(inf.contradicting_memories.is_empty());
        assert_eq!(inf.confidence, 0.0);
    })
}

// ---------------------------------------------------------------------------
// 6. ByText observation: byte cap refused before planning.
// ---------------------------------------------------------------------------

#[test]
fn reason_by_text_enforces_observation_byte_cap() {
    run_in_glommio(|| async {
        let fix = build_fixture(0, &[]);
        let at_cap = "é".repeat(REASONING_TEXT_MAX_BYTES / "é".len());
        let req = reason_req(ObservationInput::ByText(at_cap.clone()), 2, 5);
        fix.space.reason(req, fix.context()).await.unwrap();

        let req = reason_req(ObservationInput::ByText(at_cap + "a"), 0, 5);
        let err = fix.space.reason(req, fix.context()).await.unwrap_err();
        assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
        assert!(
            matches!(&err, OpError::InvalidField { field, .. } if field == "observation"),
            "expected InvalidField for observation, got {err:?}"
        );
    })
}

#[test]
fn reason_session_filter_limit_accepts_1024_and_rejects_1025_before_planning() {
    run_in_glommio(|| async {
        let calls = Arc::new(AtomicUsize::new(0));
        let fix =
            build_fixture_with_dispatcher(1, &[], Arc::new(CountingDispatcher(calls.clone())));
        let mut at_limit = reason_req(ObservationInput::ByMemoryId(fix.ids[0].into()), 2, 5);
        at_limit.session_filter = Some((0..1024).collect());
        assert!(fix.space.reason(at_limit, fix.context()).await.is_ok());
        let calls_before_oversized = calls.load(Ordering::SeqCst);

        let mut oversized = reason_req(ObservationInput::ByText("claim".into()), 2, 5);
        oversized.session_filter = Some((0..1025).collect());
        let err = fix
            .space
            .reason(oversized, fix.context())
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

// ---------------------------------------------------------------------------
// 7. trace = false (default): terminal frame carries no trace payload.
// ---------------------------------------------------------------------------

#[test]
fn reason_trace_false_omits_trace_payload() {
    run_in_glommio(|| async {
        let fix = build_fixture(
            4,
            &[
                (0, EdgeKind::Supports, 1),
                (0, EdgeKind::Supports, 2),
                (0, EdgeKind::Contradicts, 3),
            ],
        );
        let req = reason_req(ObservationInput::ByMemoryId(fix.ids[0].into()), 2, 10);
        let frame = collect_reason_frames(fix.space.reason(req, fix.context()).await.unwrap());
        assert!(frame.trace.is_none());
    })
}

// ---------------------------------------------------------------------------
// 8. trace = true: terminal frame carries the full per-stage trace, with
//    real (non-empty) text on every id-bearing entry.
// ---------------------------------------------------------------------------

#[test]
fn reason_trace_true_populates_walk_and_scoring() {
    run_in_glommio(|| async {
        let fix = build_fixture(
            4,
            &[
                (0, EdgeKind::Supports, 1),
                (0, EdgeKind::Supports, 2),
                (0, EdgeKind::Contradicts, 3),
            ],
        );
        let req = reason_req_traced(ObservationInput::ByMemoryId(fix.ids[0].into()), 2, 10, true);
        let frame = collect_reason_frames(fix.space.reason(req, fix.context()).await.unwrap());

        let trace = frame
            .trace
            .expect("trace = true must populate the trace payload");

        // Base: the single ByMemoryId seed, with real text.
        assert_eq!(trace.base.candidates.len(), 1);
        assert_eq!(trace.base.candidates[0].memory_id, fix.ids[0].raw());
        assert!(!trace.base.candidates[0].text.is_empty());

        // Walk: every out-edge from node 0 is considered twice (once per
        // supports/contradicts pass); the cross-kind edges get pruned by
        // the edge-kind filter on the pass they don't belong to.
        assert!(
            !trace.walk.considered.is_empty(),
            "expected considered edges, got none"
        );
        assert!(
            !trace.walk.dropped_by_edge_kind.is_empty(),
            "expected edge-kind drops (Contradicts edge on the supports pass, Supports edges \
             on the contradicts pass), got none"
        );
        for c in &trace.walk.considered {
            assert!(!c.text.is_empty(), "considered edge candidate missing text");
        }
        for d in &trace.walk.dropped_by_edge_kind {
            assert!(
                !d.text.is_empty(),
                "dropped_by_edge_kind entry missing text"
            );
        }

        // Scoring: every surviving evidence item (direct-similarity base +
        // walked supports/contradicts) got its score components un-collapsed.
        assert!(!trace.scoring.is_empty());
        for s in &trace.scoring {
            assert!(!s.text.is_empty(), "score breakdown entry missing text");
        }

        // Centroid: singleton base (well, the walk grows it, but
        // `build_base_centroid` runs against the *initial* base set, which
        // here is a singleton) — so centroid computation is skipped, and
        // the trace says why.
        assert!(!trace.centroid.computed);
        assert!(trace.centroid.skipped_reason.is_some());
    })
}

// ---------------------------------------------------------------------------
// 9. VSA analogical inference: `analogical_fit` is a real, non-hardcoded
//    trace field, and `InferenceKind::AnalogicalInference` can genuinely
//    tag a step (not just `EvidenceAccumulation` forever).
//
// Fixture: the observation memory (ids[0]) and a Supports-reached memory
// (ids[1]) each carry a statement of the SAME predicate ("test:works_at")
// — the "X works_at Acme" / "Y works_at Stripe" analogy shape
// `executor::analogical`'s own smoke test exercises — so the supporting
// item's structural fit is nudged away from neutral. A Contradicts-reached
// memory (ids[2]) carries no statement at all, so its fit stays the
// documented neutral default. With zero contradicting evidence the
// aggregate confidence is scale-invariant (any positive nudge cancels out
// of the ratio), so a Contradicts edge is required to make the nudge move
// the aggregate enough to flip the step's tagged kind.
// ---------------------------------------------------------------------------

fn seed_entity(
    wtxn: &redb::WriteTransaction,
    keys: &dyn brain_metadata::EntityKeys,
    scope: brain_metadata::RowScope,
    name: &str,
    memory_id: MemoryId,
) -> EntityId {
    brain_metadata::test_support::fixture_entity_types(wtxn, scope.namespace_id);
    let id = EntityId::new();
    let normalized = brain_metadata::entity::ops::normalize_name(name);
    let e = Entity::new_active(
        id,
        EntityType::PERSON_ID,
        name.to_string(),
        normalized,
        1_700_000_000_000_000_000,
    );
    brain_metadata::entity::ops::entity_put_named(
        wtxn,
        keys,
        scope,
        &e,
        Some(brain_core::SubjectId::from_bytes([0x51; 16])),
        brain_core::SessionId::DEFAULT,
        memory_id,
        1,
    )
    .expect("seed entity");
    id
}

#[test]
fn reason_analogical_fit_populates_trace_and_can_tag_inference_kind() {
    run_in_glommio(|| async {
        let fix = build_fixture(
            3,
            &[(0, EdgeKind::Supports, 1), (0, EdgeKind::Contradicts, 2)],
        );

        let scope = fix.context().executor.caller_scope();
        let published = fix.space.space();
        let db = published.reasoning_db(fix.caller.space_id);
        let keys = published.read_keys(fix.caller.space_id);
        let wtxn = db.statement_write_txn().expect("write txn");
        let alice = seed_entity(&wtxn, keys.as_ref(), scope, "Alice", fix.ids[0]);
        let bob = seed_entity(&wtxn, keys.as_ref(), scope, "Bob", fix.ids[1]);
        let predicate_id = brain_metadata::schema::predicate::predicate_intern(
            &wtxn,
            brain_metadata::DeclScope::base("test"),
            "works_at",
            Some(StatementKind::Fact),
            /* object: Value */ 2,
            /* schema_version */ 1,
            "",
            /* is_stateful */ false,
            1_700_000_000_000_000_000,
        )
        .expect("intern predicate");

        let evidence = |mid: MemoryId| {
            EvidenceRef::inline_from_slice(&[EvidenceEntry {
                memory_id: mid,
                source_group: brain_core::SourceGroup::from_group_id(1),
                confidence_milli: 0,
                timestamp_unix_nanos: 1_700_000_000_000_000_000,
                extractor_id: ExtractorId::from(0),
            }])
        };

        // Observation triple: Alice works_at Acme, evidenced by ids[0].
        let obs_stmt = Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(alice),
            predicate_id,
            StatementObject::Value(StatementValue::Text("Acme".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            evidence(fix.ids[0]),
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        );
        brain_metadata::statement::statement_create(
            &wtxn,
            scope,
            brain_core::SessionId::DEFAULT,
            &obs_stmt,
            0,
        )
        .expect("create observation statement");

        // Candidate triple, SAME predicate: Bob works_at Stripe, evidenced
        // by ids[1] (the Supports-reached memory).
        let cand_stmt = Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(bob),
            predicate_id,
            StatementObject::Value(StatementValue::Text("Stripe".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            evidence(fix.ids[1]),
            ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        );
        brain_metadata::statement::statement_create(
            &wtxn,
            scope,
            brain_core::SessionId::DEFAULT,
            &cand_stmt,
            0,
        )
        .expect("create candidate statement");
        wtxn.commit().expect("commit seed txn");
        drop(db);

        // ids[2] (the Contradicts-reached memory) deliberately carries no
        // statement at all — `resolve_statement_triple` returns `None` for
        // it, so its `analogical_fit` must stay the documented neutral
        // default regardless of the nudge applied to ids[1].

        let req = reason_req_traced(ObservationInput::ByMemoryId(fix.ids[0].into()), 2, 10, true);
        let frame = collect_reason_frames(fix.space.reason(req, fix.context()).await.unwrap());

        let trace = frame
            .trace
            .expect("trace = true must populate the trace payload");
        assert!(
            !trace.scoring.is_empty(),
            "expected score-breakdown entries"
        );

        let no_triple_entry = trace
            .scoring
            .iter()
            .find(|s| s.memory_id == fix.ids[2].raw())
            .expect("ids[2] must appear in the score breakdown");
        assert_eq!(
            no_triple_entry.analogical_fit, 1.0,
            "an item with no resolvable statement triple must keep the neutral default"
        );

        let matched_entry = trace
            .scoring
            .iter()
            .find(|s| s.memory_id == fix.ids[1].raw())
            .expect("ids[1] must appear in the score breakdown");
        assert!(
            (matched_entry.analogical_fit - 1.0).abs() > 1e-6,
            "a same-predicate resolvable triple must nudge analogical_fit away from neutral, \
             got {}",
            matched_entry.analogical_fit,
        );
        assert!(
            (0.8..=1.2).contains(&matched_entry.analogical_fit),
            "analogical_fit must stay within the documented bounded re-rank range, got {}",
            matched_entry.analogical_fit,
        );

        // The real regression: this must be able to come back as
        // `AnalogicalInference`, not the old hardcoded
        // `EvidenceAccumulation` constant.
        assert_eq!(
            frame.inferences[0].inference_kind,
            InferenceKind::AnalogicalInference,
            "a same-predicate analogical match that measurably shifts the aggregate confidence \
             must tag the step AnalogicalInference",
        );
    })
}

// ---------------------------------------------------------------------------
// Text observation cue embedded before execution, under the wall budget.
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

#[test]
fn reason_text_cue_timeout_is_budget_exhausted() {
    run_in_glommio(|| async {
        let fix = build_fixture_with_dispatcher(2, &[], Arc::new(NeverDispatcher));
        let mut req = reason_req_traced(
            ObservationInput::ByText("the release is blocked".into()),
            2,
            5,
            true,
        );
        req.budget_wall_time_ms = 50;
        let started = std::time::Instant::now();
        let frames = fix.space.reason(req, fix.context()).await.unwrap();
        let elapsed = started.elapsed();
        assert!(
            elapsed >= std::time::Duration::from_millis(50)
                && elapsed < std::time::Duration::from_secs(5),
            "the wall budget bounds the embed: {elapsed:?}"
        );
        let terminal = frames.last().expect("terminal frame");
        assert!(terminal.is_final);
        assert_eq!(
            terminal.reason_status,
            Some(WireReasonStatus::BudgetExhausted)
        );
        assert!(terminal.trace.is_none(), "nothing executed, nothing traced");
        let inferences: Vec<_> = frames
            .iter()
            .filter(|f| !f.is_final)
            .flat_map(|f| &f.inferences)
            .collect();
        assert_eq!(inferences.len(), 1, "the claim is echoed without evidence");
        assert_eq!(inferences[0].claim, "the release is blocked");
        assert!(inferences[0].supporting_memories.is_empty());
        assert!(inferences[0].contradicting_memories.is_empty());
        assert_eq!(inferences[0].confidence, 0.0);
    })
}

/// A provider that rejects every call.
struct RejectingDispatcher;

impl Dispatcher for RejectingDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async { Err(brain_embed::EmbedError::ProviderAuth { provider: "test" }) })
    }
    fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async { Err(brain_embed::EmbedError::ProviderAuth { provider: "test" }) })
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

#[test]
fn reason_text_cue_embed_error_maps_as_before() {
    run_in_glommio(|| async {
        let fix = build_fixture_with_dispatcher(2, &[], Arc::new(RejectingDispatcher));
        let req = reason_req(
            ObservationInput::ByText("the release is blocked".into()),
            2,
            5,
        );
        let err = fix.space.reason(req, fix.context()).await.unwrap_err();
        assert!(
            matches!(
                err,
                OpError::ExecError(brain_planner::ExecError::EmbedFailed(
                    brain_embed::EmbedError::ProviderAuth { provider: "test" }
                ))
            ),
            "expected the executor's embed failure, got {err:?}"
        );
        assert_eq!(err.error_code(), ErrorCode::InternalError);
    })
}

#[test]
fn text_reason_with_unknown_txn_is_refused_before_its_cue_embeds() {
    run_in_glommio(|| async {
        let fix = build_fixture_with_dispatcher(2, &[], Arc::new(NeverDispatcher));
        let mut req = reason_req(
            ObservationInput::ByText("the release is blocked".into()),
            2,
            5,
        );
        req.budget_wall_time_ms = 50;
        req.txn_id = Some([0x7A; 16]);
        let started = std::time::Instant::now();
        let err = fix.space.reason(req, fix.context()).await.unwrap_err();
        assert!(matches!(err, OpError::TxnNotFound), "{err:?}");
        assert_eq!(err.error_code(), ErrorCode::TxnNotFound);
        assert!(
            started.elapsed() < std::time::Duration::from_millis(50),
            "the refusal waited on the embed"
        );

        let calls = Arc::new(AtomicUsize::new(0));
        let fix =
            build_fixture_with_dispatcher(2, &[], Arc::new(CountingDispatcher(calls.clone())));
        let before = calls.load(Ordering::SeqCst);
        let mut req = reason_req(
            ObservationInput::ByText("the release is blocked".into()),
            2,
            5,
        );
        req.txn_id = Some([0x7A; 16]);
        let err = fix.space.reason(req, fix.context()).await.unwrap_err();
        assert!(matches!(err, OpError::TxnNotFound), "{err:?}");
        assert_eq!(calls.load(Ordering::SeqCst), before, "no cue was embedded");
    })
}

// ---------------------------------------------------------------------------
// Derived claims judged against write-time assertions.
// ---------------------------------------------------------------------------

/// Seeds memories, typed facts and write-time assertions in the reasoning
/// space, the way the write path leaves them for REASON to read.
struct ClaimSpace {
    space: PlanReasonSpace,
    caller: RequestCaller,
}

impl ClaimSpace {
    const SESSION: u64 = 42;

    fn new() -> Self {
        let space = PlanReasonSpace::new(Arc::new(NopDispatcher));
        let id = space.space().space("reasoning");
        let caller = space.space().caller(id, u32::MAX);
        Self { space, caller }
    }

    fn context(&self) -> &OpsContext {
        self.space.space().context_for(self.caller.space_id)
    }

    fn memory(&self, text: &str, session: u64, vector: Option<&[f32; VECTOR_DIM]>) -> MemoryId {
        self.space.space().seed_record(
            self.caller.space_id,
            published_space::MemorySeed {
                text,
                kind: MemoryKind::Episodic,
                session: SessionId(session),
                vector,
                subject_keyed: true,
                file_text: true,
            },
        )
    }

    fn link(&self, from: MemoryId, to: MemoryId, kind: EdgeKind) {
        self.space
            .space()
            .seed_link(self.caller.space_id, from, to, kind);
    }

    /// `subject predicate object`, evidenced by `memory`, written in
    /// `session`; a new subject entity is named from `memory`.
    fn fact(
        &self,
        memory: MemoryId,
        session: u64,
        subject: &str,
        predicate: &str,
        object: &str,
    ) -> (EntityId, brain_core::PredicateId, brain_core::StatementId) {
        self.fact_about(memory, session, Err(subject), predicate, object)
    }

    /// [`Self::fact`] about an existing entity (`Ok`) or a new one named
    /// from `memory` (`Err`).
    fn fact_about(
        &self,
        memory: MemoryId,
        session: u64,
        subject: Result<EntityId, &str>,
        predicate: &str,
        object: &str,
    ) -> (EntityId, brain_core::PredicateId, brain_core::StatementId) {
        let published = self.space.space();
        let scope = self.context().executor.caller_scope();
        let db = published.reasoning_db(self.caller.space_id);
        let keys = published.read_keys(self.caller.space_id);
        let wtxn = db.statement_write_txn().expect("write txn");
        let entity =
            subject.unwrap_or_else(|name| seed_entity(&wtxn, keys.as_ref(), scope, name, memory));
        let predicate = brain_metadata::schema::predicate::predicate_intern_or_get(
            &wtxn,
            brain_metadata::DeclScope::base("test"),
            predicate,
            0,
            1,
        )
        .expect("intern predicate");
        let statement = Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(entity),
            predicate,
            StatementObject::Value(StatementValue::Text(object.into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                memory,
                brain_core::SourceGroup::from_group_id(1),
                0.9,
                1,
                ExtractorId::from(0),
            )]),
            ExtractorId::from(0),
            1,
            1,
        );
        let id = brain_metadata::statement::statement_create(
            &wtxn,
            scope,
            SessionId(session),
            &statement,
            1,
        )
        .expect("create fact");
        wtxn.commit().expect("commit fact");
        (entity, predicate, id)
    }

    /// `memory` asserts its whole `text` as a `block` state of `polarity`,
    /// optionally as the assertion `projects` was written from.
    fn assert_state(
        &self,
        memory: MemoryId,
        text: &str,
        polarity: brain_core::nodes::Polarity,
        projects: Option<brain_core::StatementId>,
    ) {
        self.space.space().seed_assertion(
            self.caller.space_id,
            memory,
            text,
            &brain_metadata::test_support::FixtureAssertion {
                predicate: "block",
                kind: brain_core::nodes::AssertionKind::State,
                polarity,
                projects,
            },
        );
    }

    async fn reason(
        &self,
        observation: MemoryId,
        sessions: Option<Vec<u64>>,
    ) -> ReasonResponseFrame {
        let mut req = reason_req(ObservationInput::ByMemoryId(observation.into()), 2, 10);
        req.session_filter = sessions;
        collect_reason_frames(self.space.reason(req, self.context()).await.unwrap())
    }
}

/// A derived claim written from a memory's admitted assertion is contradicted
/// by an evidence memory whose own admitted assertion states the opposite.
#[test]
fn a_derived_claim_is_contradicted_by_an_opposite_write_time_assertion() {
    run_in_glommio(|| async {
        const OBSERVED: &str = "the release is blocked";
        const CLAIM: &str = "the release blocks the deploy pipeline";
        const LIFTED: &str = "the release is not blocked anymore";
        let fix = ClaimSpace::new();
        let session = ClaimSpace::SESSION;
        let observation = fix.memory(OBSERVED, session, Some(&VECTOR));
        let claimed = fix.memory(CLAIM, session, None);
        let lifted = fix.memory(LIFTED, session, None);
        fix.link(observation, claimed, EdgeKind::Supports);
        fix.link(observation, lifted, EdgeKind::Supports);
        let (_, _, fact) = fix.fact(claimed, session, "release", "blocks", "deploy pipeline");
        use brain_core::nodes::Polarity;
        fix.assert_state(observation, OBSERVED, Polarity::Positive, None);
        fix.assert_state(claimed, CLAIM, Polarity::Positive, Some(fact));
        fix.assert_state(lifted, LIFTED, Polarity::Negative, None);

        let frame = fix.reason(observation, None).await;
        let derived = frame
            .inferences
            .iter()
            .skip(1)
            .find(|step| step.claim == CLAIM)
            .unwrap_or_else(|| panic!("the asserted fact is drawn as a claim: {frame:?}"));
        assert_eq!(derived.supporting_memories, vec![claimed.raw()]);
        assert_eq!(derived.contradicting_memories, vec![lifted.raw()]);
    })
}

/// A rival claim on a derived claim's own fact counts against it only when
/// both the rival statement's session and its evidence memory's session are
/// inside the session filter.
#[test]
fn stance_rivals_require_both_statement_and_memory_session_membership() {
    use brain_metadata::tables::contradiction::{
        contest_index_key, contradiction_outcome, ContradictionAudit,
        STATEMENT_CONTRADICTION_AUDIT_TABLE,
    };

    const OBSERVED: &str = "status of the OAuth login flow today";
    const OTHER: u64 = ClaimSpace::SESSION + 1;
    for (rival_memory_session, rival_statement_session) in
        [(ClaimSpace::SESSION, OTHER), (OTHER, ClaimSpace::SESSION)]
    {
        run_in_glommio(move || async move {
            let fix = ClaimSpace::new();
            let session = ClaimSpace::SESSION;
            let observation = fix.memory(OBSERVED, session, Some(&VECTOR));
            fix.assert_state(
                observation,
                OBSERVED,
                brain_core::nodes::Polarity::Positive,
                None,
            );
            // Reachable only as a rival's evidence: no vector, no edge.
            let rival_memory = fix.memory(
                "the OAuth login flow works at Stripe",
                rival_memory_session,
                None,
            );
            let (entity, predicate, seed) =
                fix.fact(observation, session, "OAuth login flow", "works_at", "Acme");
            let (_, _, rival) = fix.fact_about(
                rival_memory,
                rival_statement_session,
                Ok(entity),
                "works_at",
                "Stripe",
            );
            {
                let published = fix.space.space();
                let db = published.reasoning_db(fix.caller.space_id);
                let wtxn = db.statement_write_txn().expect("write txn");
                wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
                    .unwrap()
                    .insert(
                        contest_index_key(fix.context().executor.caller_scope(), entity, predicate),
                        ContradictionAudit {
                            audit_id_bytes: [1; 16],
                            subject_bytes: entity.to_bytes(),
                            predicate_id: predicate.raw(),
                            contradicting_statement_ids: vec![seed.to_bytes(), rival.to_bytes()],
                            detected_at_unix_nanos: 1,
                            resolved_at_unix_nanos: None,
                            outcome: contradiction_outcome::PENDING,
                        },
                    )
                    .unwrap();
                wtxn.commit().expect("commit contest");
            }

            // The observation's own claim, and what counts against it.
            let seed_claim_contradicting = |frame: &ReasonResponseFrame| {
                frame
                    .inferences
                    .iter()
                    .skip(1)
                    .find(|step| step.claim == "OAuth login flow works at Acme")
                    .map(|step| step.contradicting_memories.clone())
                    .unwrap_or_default()
            };
            let unscoped = fix.reason(observation, None).await;
            assert_eq!(
                seed_claim_contradicting(&unscoped),
                vec![rival_memory.raw()],
                "unscoped, the rival claim's memory counts against the seed claim: {unscoped:?}"
            );
            let scoped = fix.reason(observation, Some(vec![session])).await;
            assert!(
                seed_claim_contradicting(&scoped).is_empty(),
                "a rival outside the session filter on either side does not count: {scoped:?}"
            );
        });
    }
}

/// REASON draws claims outward from the typed graph around its evidence
/// instead of restating the observation, and judges each against the
/// write-time assertions of the memories around it.
#[test]
fn reason_draws_claims_outward_instead_of_echoing_the_observation() {
    run_in_glommio(|| async {
        // The observation reads as its own typed fact renders, so drawing
        // that fact back would restate it.
        const OBSERVED: &str = "linear-sandbox blocked by OAuth login flow";
        const FIXED: &str = "OAuth blocker fixed linear-sandbox";
        let fix = ClaimSpace::new();
        let session = ClaimSpace::SESSION;
        use brain_core::nodes::Polarity;
        let observation = fix.memory(OBSERVED, session, Some(&VECTOR));
        let resolution = fix.memory(FIXED, session, None);
        fix.link(observation, resolution, EdgeKind::Contradicts);
        // The observation's own fact, and the newer resolution's fact.
        fix.fact(
            observation,
            session,
            "linear-sandbox",
            "blocked_by",
            "OAuth login flow",
        );
        let (_, _, fixed) = fix.fact(
            resolution,
            session,
            "OAuth blocker",
            "fixed",
            "linear-sandbox",
        );
        fix.assert_state(observation, OBSERVED, Polarity::Positive, None);
        fix.assert_state(resolution, FIXED, Polarity::Negative, Some(fixed));

        let frame = fix.reason(observation, None).await;
        let steps = &frame.inferences;
        assert!(
            steps.len() >= 2,
            "the observation must not be the only inference: {steps:?}"
        );
        // Step 0 is the verdict on the observation, and not a certain one.
        assert!(steps[0].confidence < 1.0);
        for (i, step) in steps.iter().enumerate().skip(1) {
            assert_eq!(step.step_index as usize, i);
            assert_ne!(step.claim, OBSERVED);
            assert_ne!(
                step.claim, "linear-sandbox blocked by OAuth login flow",
                "restating the observation's own statement is not an inference"
            );
        }
        let drawn = steps
            .iter()
            .skip(1)
            .find(|step| step.claim == FIXED)
            .expect("the resolution statement is drawn as a claim");
        assert_eq!(drawn.supporting_memories, vec![resolution.raw()]);
        // The older "still blocked" report disagrees with the fix claim.
        assert_eq!(drawn.contradicting_memories, vec![observation.raw()]);
    })
}
