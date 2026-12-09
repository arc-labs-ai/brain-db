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
    EdgeKind, EdgeKindRef, Entity, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId,
    MemoryId, MemoryKind, NodeRef, SessionId, Statement, StatementKind, StatementObject,
    StatementValue, SubjectRef, TrustTier,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::tables::edge::{
    client_edge_data, link, zero_disambiguator, EDGES_REVERSE_TABLE, EDGES_TABLE,
};
use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use brain_ops::handlers::{limits::REASONING_TEXT_MAX_BYTES, reason::handle_reason};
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
    let ctx = published.context_for(caller.space_id);
    let session = SessionId(42);

    // REASON's semantic vectors come from the published generation. The
    // pre-M2 handler still reads evidence rows, text and edges from tenant metadata.
    let tenant = ctx.executor.tenant_store().unwrap();
    let txn = tenant.write_txn().unwrap();
    let mut ids = Vec::with_capacity(n_memories);
    for i in 0..n_memories {
        let text = format!("reason fixture memory {i}");
        let id = published.seed_memory(space_id, &text, MemoryKind::Episodic, session, &VECTOR);
        ids.push(id);
        let meta = MemoryMetadata::new_active(
            id,
            published.namespace(),
            space_id,
            session,
            id.slot(),
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            ctx.executor.embedder.fingerprint(),
            0.5,
            text.len() as u32,
            1_000_000 + i as u64,
        );
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(id.to_be_bytes(), meta)
            .unwrap();
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &txn,
            tenant.subject_keys(),
            id,
            text.as_bytes(),
        )
        .unwrap();
    }
    {
        let mut forward = txn.open_table(EDGES_TABLE).unwrap();
        let mut reverse = txn.open_table(EDGES_REVERSE_TABLE).unwrap();
        for &(src, kind, tgt) in edges {
            published.seed_link(space_id, ids[src], ids[tgt], kind);
            link(
                &mut forward,
                &mut reverse,
                NodeRef::Memory(ids[src]),
                EdgeKindRef::Builtin(kind),
                NodeRef::Memory(ids[tgt]),
                zero_disambiguator(),
                &client_edge_data(1.0, 0, 1),
            )
            .unwrap();
        }
    }
    txn.commit().unwrap();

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
        request_id: None,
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
        let frame = collect_reason_frames(handle_reason(req, fix.context()).await.unwrap());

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
        let frame = collect_reason_frames(handle_reason(req, fix.context()).await.unwrap());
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
        let err = handle_reason(req, fix.context()).await.unwrap_err();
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
        let frame = collect_reason_frames(handle_reason(req, fix.context()).await.unwrap());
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
        let frame = collect_reason_frames(handle_reason(req, fix.context()).await.unwrap());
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
        handle_reason(req, fix.context()).await.unwrap();

        let req = reason_req(ObservationInput::ByText(at_cap + "a"), 0, 5);
        let err = handle_reason(req, fix.context()).await.unwrap_err();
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
        assert!(handle_reason(at_limit, fix.context()).await.is_ok());
        let calls_before_oversized = calls.load(Ordering::SeqCst);

        let mut oversized = reason_req(ObservationInput::ByText("claim".into()), 2, 5);
        oversized.session_filter = Some((0..1025).collect());
        let err = handle_reason(oversized, fix.context()).await.unwrap_err();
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
        let frame = collect_reason_frames(handle_reason(req, fix.context()).await.unwrap());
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
        let frame = collect_reason_frames(handle_reason(req, fix.context()).await.unwrap());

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
    scope: brain_metadata::RowScope,
    name: &str,
    memory_id: MemoryId,
) -> EntityId {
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
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope,
        &e,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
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
        let wtxn = fix
            .context()
            .executor
            .tenant_store()
            .unwrap()
            .write_txn()
            .expect("write txn");
        let alice = seed_entity(&wtxn, scope, "Alice", fix.ids[0]);
        let bob = seed_entity(&wtxn, scope, "Bob", fix.ids[1]);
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

        // ids[2] (the Contradicts-reached memory) deliberately carries no
        // statement at all — `resolve_statement_triple` returns `None` for
        // it, so its `analogical_fit` must stay the documented neutral
        // default regardless of the nudge applied to ids[1].

        let req = reason_req_traced(ObservationInput::ByMemoryId(fix.ids[0].into()), 2, 10, true);
        let frame = collect_reason_frames(handle_reason(req, fix.context()).await.unwrap());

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
        let frames = handle_reason(req, fix.context()).await.unwrap();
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
        let err = handle_reason(req, fix.context()).await.unwrap_err();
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
        let err = handle_reason(req, fix.context()).await.unwrap_err();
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
        let err = handle_reason(req, fix.context()).await.unwrap_err();
        assert!(matches!(err, OpError::TxnNotFound), "{err:?}");
        assert_eq!(calls.load(Ordering::SeqCst), before, "no cue was embedded");
    })
}
