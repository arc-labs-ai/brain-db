//! Integration tests for `handle_recall`.
//!
//! Drives the full pipeline:
//!   dispatcher → `handle_recall` → wire `RecallResponseFrame`
//!
//! Pre-populates the index by calling ENCODE through the dispatcher
//! first, then runs RECALL against it.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::MetadataDb;
use brain_ops::handlers::limits::RECALL_CUE_MAX_BYTES;
use brain_ops::recall::handle_recall;
use brain_ops::test_support::{run_in_glommio, single_body};
use brain_ops::{dispatch, DispatchOutcome, OpError, OpsContext};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::request::{
    EncodeRequest, MemoryKindWire, RecallRequest, RecallScopeWire, RequestBody,
};
use brain_protocol::envelope::response::{
    EncodeResponse, RankedItemKindWire, RecallResponseFrame, RecallTraceDropReason,
    RecallTraceResolutionOutcome, ResponseBody,
};
use brain_protocol::{
    EntityCreateRequest, EntityCreateResponse, EvidenceRefWire, StatementCreateRequest,
    StatementCreateResponse, StatementKindWire, StatementObjectWire, StatementValueWire,
};

// ---------------------------------------------------------------------------
// Mock dispatcher: text-driven deterministic vectors.
// ---------------------------------------------------------------------------

struct MockDispatcher;

impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let mut v = [0.0f32; VECTOR_DIM];
            for (i, byte) in text.as_bytes().iter().enumerate() {
                v[i % VECTOR_DIM] += f32::from(*byte) / 255.0;
            }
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
        [0xAB; 16]
    }
}

#[derive(Default)]
struct CountingDispatcher {
    calls: AtomicUsize,
}

impl Dispatcher for CountingDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        MockDispatcher.embed(text)
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        MockDispatcher.embed_batch(texts)
    }

    fn query_prefix(&self) -> &str {
        MockDispatcher.query_prefix()
    }

    fn fingerprint(&self) -> [u8; 16] {
        MockDispatcher.fingerprint()
    }
}

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

struct Fixture {
    ctx: OpsContext,
    _tempdir: tempfile::TempDir,
}

impl Fixture {
    /// Rebuild the lexical lane from redb so recall sees a fully-indexed
    /// corpus, the way a production shard does. The write path populates
    /// redb + HNSW but no text-indexer worker runs in a unit test, so the
    /// lexical lane is empty until this is called. Invoke it after the
    /// last encode and before recall; the read path's structural
    /// abstention needs a stored memory's own words to confirm it.
    fn reindex_lexical(&mut self) {
        self.ctx.lexical_retriever =
            brain_ops::test_support::reindex_memory_lexical_for_tests(&self.ctx);
    }
}

fn build_fixture() -> Fixture {
    build_fixture_with_embedder(Arc::new(MockDispatcher) as Arc<dyn Dispatcher>)
}

fn build_fixture_with_embedder(embedder: Arc<dyn Dispatcher>) -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let db_path = tempdir.path().join("metadata.redb");
    let metadata: SharedMetadataDb = Arc::new(MetadataDb::open(&db_path).unwrap());

    let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    let executor = brain_ops::test_support::keyed_executor_for_tests(
        embedder,
        shared,
        hnsw_writer,
        metadata.clone(),
        tempdir.path(),
    );

    let ctx = brain_ops::test_support::ops_context_for_tests(executor, tempdir.path());
    Fixture {
        ctx,
        _tempdir: tempdir,
    }
}

// `_kind` is accepted for call-site compatibility but ignored: the
// write router decides the memory kind now (always Episodic), so the
// client can no longer steer it.
fn encode_req(request_id: [u8; 16], text: &str, _kind: MemoryKindWire) -> EncodeRequest {
    EncodeRequest {
        text: text.into(),
        session_id: 42,
        request_id,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    }
}

fn recall_req(cue: &str, max_results: u32) -> RecallRequest {
    RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kind_filter: None,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: false,
        request_id: None,
        txn_id: None,
        act_as: None,
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
    }
}

async fn encode(fix: &Fixture, request_id: [u8; 16], text: &str, kind: MemoryKindWire) -> u128 {
    let req = encode_req(request_id, text, kind);
    let outcome = dispatch(
        RequestBody::Encode(req),
        brain_ops::RequestCaller::for_tests(),
        &fix.ctx,
    )
    .await
    .unwrap();
    match single_body(outcome) {
        ResponseBody::Encode(EncodeResponse { memory_id, .. }) => memory_id,
        other => panic!("expected Encode response, got {other:?}"),
    }
}

fn unwrap_recall_resp(outcome: DispatchOutcome) -> RecallResponseFrame {
    match single_body(outcome) {
        ResponseBody::Recall(r) => r,
        other => panic!("expected ResponseBody::Recall, got {other:?}"),
    }
}

#[test]
fn recall_cue_byte_cap_is_enforced_before_embedding() {
    run_in_glommio(|| async {
        let embedder = Arc::new(CountingDispatcher::default());
        let fix = build_fixture_with_embedder(embedder.clone());
        let at_cap = "é".repeat(RECALL_CUE_MAX_BYTES / 2);

        for cue in [format!("{at_cap} "), " ".repeat(1024 * 1024)] {
            let result = handle_recall(recall_req(&cue, 5), &fix.ctx).await;
            assert!(
                matches!(&result, Err(OpError::InvalidField { field, expected: Some(_), .. })
                    if field == "cue_text"),
                "expected a cue_text size refusal, got {result:?}"
            );
            assert_eq!(embedder.calls.load(Ordering::Relaxed), 0);
        }

        handle_recall(recall_req(&at_cap, 5), &fix.ctx)
            .await
            .expect("cue at the byte cap must be accepted");
        assert!(embedder.calls.load(Ordering::Relaxed) > 0);
    });
}

#[test]
fn blank_recall_cue_without_anchor_or_filter_is_refused() {
    run_in_glommio(|| async {
        let embedder = Arc::new(CountingDispatcher::default());
        let fix = build_fixture_with_embedder(embedder.clone());
        for cue in ["", " \t\n"] {
            let result = handle_recall(recall_req(cue, 5), &fix.ctx).await;
            assert!(
                matches!(&result, Err(OpError::InvalidField { field, reason, .. })
                    if field == "cue_text" && reason == "an empty cue needs an anchor or a filter"),
                "expected a blank cue refusal, got {result:?}"
            );
            assert_eq!(embedder.calls.load(Ordering::Relaxed), 0);
        }
    });
}

#[test]
fn empty_recall_cue_with_kind_filter_is_served() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = recall_req("", 5);
        req.kind_filter = Some(vec![MemoryKindWire::Episodic]);
        handle_recall(req, &fix.ctx)
            .await
            .expect("kind-filtered recall may omit the cue");
    });
}

// ---------------------------------------------------------------------------
// 0. Namespace-wide scope gate (Phase A — fan-out not yet wired).
// ---------------------------------------------------------------------------

#[test]
fn namespace_scope_recall_is_refused_until_fanout_lands() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = recall_req("anything", 5);
        req.scope = RecallScopeWire::Namespace;
        // A single shard can't serve namespace-wide recall; the handler refuses
        // it until the cross-shard fan-out + global merge path is wired.
        let result = dispatch(
            RequestBody::Recall(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await;
        assert!(
            result.is_err(),
            "scope=Namespace must be refused until fan-out lands, got {result:?}"
        );
    });
}

// ---------------------------------------------------------------------------
// 1. Full pipeline.
// ---------------------------------------------------------------------------

#[test]
fn recall_cue_hit_returns_member_with_fields_plumbed() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        let alpha = encode(&fix, [1; 16], "alpha", MemoryKindWire::Episodic).await;
        encode(&fix, [2; 16], "beta", MemoryKindWire::Episodic).await;
        encode(&fix, [3; 16], "gamma", MemoryKindWire::Episodic).await;
        fix.reindex_lexical();

        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(recall_req("alpha", 2)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(frame.is_final);
        // CHANGED ASSERTION. This used to require exactly ONE memory back —
        // "the cross-lane consensus collapses to a crisp Single". That
        // collapse was the old shaping path, and it is gone: a cue that
        // declares no cell resolves to `PASSAGES`, which is the one shape
        // with a bound, so what the read owes a caller here is the bound,
        // the order and the shape — not a membership verdict. Asserting a
        // count of one again would mean reviving the machinery.
        assert_eq!(
            frame.shape,
            brain_protocol::envelope::response::AnswerShapeWire::Passages,
            "a cue declaring no cell has no claim shape to take"
        );
        assert_eq!(
            frame.shape_disposition,
            brain_protocol::envelope::response::ShapeDispositionWire::NotDeclared,
            "the shape is the omission rule's, never something inferred from the cue"
        );
        assert!(
            frame.memories.len() <= 2,
            "PASSAGES is bounded by max_results, got {}",
            frame.memories.len()
        );
        assert_eq!(frame.cumulative_count as usize, frame.memories.len());
        assert_eq!(
            frame.memories[0].memory_id, alpha,
            "the cue's own memory must rank first"
        );
        // Fields plumbed through.
        let top = &frame.memories[0];
        assert_ne!(top.memory_id, 0);
        assert_eq!(top.session_id, 42);
        assert_eq!(top.kind, MemoryKindWire::Episodic);
        assert!((top.salience - 0.5).abs() < 1e-6);
        // The retrieval pipeline carries two distinct scores per hit:
        // `similarity_score` is the semantic retriever's raw cosine and
        // `confidence` mirrors it — both bounded in [0, 1]. The unbounded
        // RRF rank-fusion sum is a separate diagnostic (`fused_score`),
        // never surfaced as confidence.
        assert!(top.similarity_score > 0.0, "similarity_score populated");
        assert!(
            top.confidence > 0.0 && top.confidence <= 1.0,
            "confidence is a bounded [0,1] similarity, got {}",
            top.confidence
        );
        assert!(
            (top.confidence - top.similarity_score).abs() < 1e-6,
            "confidence mirrors similarity_score on the retrieval path"
        );
        assert_eq!(
            top.last_accessed_at_unix_nanos, top.created_at_unix_nanos,
            "v1: last_accessed mirrors created_at"
        );
        assert!(top.edges.is_none());
        // A plain ENCODE supplies no event time, so the echoed field is
        // absent — distinct from `created_at`, which is always stamped.
        assert_eq!(top.occurred_at_unix_nanos, None);
    })
}

// ---------------------------------------------------------------------------
// 1b. Client-supplied event time round-trips through to RECALL.
// ---------------------------------------------------------------------------

#[test]
fn recall_echoes_client_supplied_occurred_at() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();

        // A real-world event time well in the past — distinct from the
        // server's write time so we can prove the two don't get conflated.
        let event_time: u64 = 1_577_836_800_000_000_000; // 2020-01-01T00:00:00Z

        let req = EncodeRequest {
            text: "moved to berlin".into(),
            session_id: 42,
            request_id: [9; 16],
            txn_id: None,
            occurred_at_unix_nanos: Some(event_time),
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        };
        dispatch(
            RequestBody::Encode(req),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();
        fix.reindex_lexical();

        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(recall_req("moved to berlin", 1)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(frame.memories.len(), 1);
        let hit = &frame.memories[0];
        assert_eq!(
            hit.occurred_at_unix_nanos,
            Some(event_time),
            "client event time must survive the write→read round trip"
        );
        assert_ne!(
            hit.created_at_unix_nanos, event_time,
            "occurred_at is the client's timeline, not the server write time"
        );
    })
}

// ---------------------------------------------------------------------------
// 1c. Recency ranking: with a temporal signal (`as_of`), the more-recent
//     memory wins a relevance tie.
// ---------------------------------------------------------------------------

#[test]
fn recency_breaks_relevance_ties_toward_recent_event_time() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();

        // Reference point for the recency decay. `as_of` on the request
        // both supplies the temporal signal that gates the boost and sets
        // this reference.
        let reference: u64 = 1_900_000_000 * 1_000_000_000;
        let day = 86_400 * 1_000_000_000_u64;

        // Identical text ⇒ identical mock vectors ⇒ identical cosine, so
        // the two hits tie on pure relevance and only event-time recency
        // separates them.
        let text = "team offsite in lisbon";
        let recent = EncodeRequest {
            text: text.into(),
            session_id: 42,
            request_id: [21; 16],
            txn_id: None,
            occurred_at_unix_nanos: Some(reference - day), // yesterday
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            // Byte-identical text is the whole point of this test: two
            // memories that tie on cosine so only event-time recency can
            // separate them. Content dedup (the default) would collapse
            // the pair into one row, so duplicates must be allowed here.
            allow_duplicates: true,
        };
        let old = EncodeRequest {
            occurred_at_unix_nanos: Some(reference - 400 * day), // >1 year ago
            request_id: [22; 16],
            ..recent.clone()
        };
        let recent_id = match single_body(
            dispatch(
                RequestBody::Encode(recent),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        ) {
            ResponseBody::Encode(EncodeResponse { memory_id, .. }) => memory_id,
            other => panic!("expected Encode, got {other:?}"),
        };
        dispatch(
            RequestBody::Encode(old),
            brain_ops::RequestCaller::for_tests(),
            &fix.ctx,
        )
        .await
        .unwrap();

        fix.reindex_lexical();

        let mut recall = recall_req(text, 2);
        recall.as_of_record_time_unix_nanos = Some(reference);

        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(recall),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert_eq!(frame.memories.len(), 2);
        assert_eq!(
            frame.memories[0].memory_id, recent_id,
            "on a relevance tie, the more recent event time ranks first when a temporal signal is present",
        );
    })
}

// ---------------------------------------------------------------------------
// 1d. List-intent recall drives the merge/diversity path end-to-end.
//     The cue carries enumerative intent ("list all ..."), so the router
//     flags list_intent and the executor runs the MMR stage over real
//     redb text. This is a smoke test that the path (text fetch →
//     tokenize → MMR reorder) executes on live data without panicking
//     and still returns the requested results.
// ---------------------------------------------------------------------------

#[test]
fn list_intent_recall_runs_merge_path_and_returns_results() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        encode(
            &fix,
            [1; 16],
            "she enjoys hiking in the mountains",
            MemoryKindWire::Episodic,
        )
        .await;
        encode(
            &fix,
            [2; 16],
            "she enjoys hiking up steep trails",
            MemoryKindWire::Episodic,
        )
        .await;
        encode(
            &fix,
            [3; 16],
            "she enjoys painting watercolors",
            MemoryKindWire::Episodic,
        )
        .await;
        fix.reindex_lexical();

        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(recall_req("list all the things she enjoys", 3)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(
            !frame.memories.is_empty(),
            "list-intent recall must still return results after the merge stage",
        );
        assert!(
            frame.memories.len() <= 3,
            "max_results is a safety ceiling on the membership set",
        );
    })
}

// ---------------------------------------------------------------------------
// 2. Empty index → empty frame.
// ---------------------------------------------------------------------------

#[test]
fn recall_empty_index_returns_empty_frame() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(recall_req("nothing", 10)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(frame.memories.is_empty());
        assert!(frame.is_final);
        assert_eq!(frame.cumulative_count, 0);
        assert!(frame.estimated_remaining.is_none());
    })
}

// ---------------------------------------------------------------------------
// 3. max_results bounds the membership set (a safety ceiling, not a target).
// ---------------------------------------------------------------------------

#[test]
fn recall_membership_set_bounded_by_max_results() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        for i in 0..5u8 {
            let mut req_id = [0u8; 16];
            req_id[0] = 0x10 + i;
            let text = format!("doc-{i}");
            encode(&fix, req_id, &text, MemoryKindWire::Episodic).await;
        }
        fix.reindex_lexical();
        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(recall_req("doc-2", 3)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        // Five near-identical docs all share the "doc" token, so several
        // belong to the cue — but the returned set never exceeds the
        // requested ceiling. max_results caps, it does not pad.
        assert!(!frame.memories.is_empty(), "the doc-2 cue has members");
        assert!(
            frame.memories.len() <= 3,
            "membership set must not exceed max_results, got {}",
            frame.memories.len(),
        );
    })
}

// ---------------------------------------------------------------------------
// 4. Kind filter.
// ---------------------------------------------------------------------------
//
// The client can no longer choose a memory's kind via ENCODE — the
// write router files every text encode as Episodic. The old
// "recall kind filter rejects off-kind hits" test relied on encoding
// Semantic memories from the client, which is no longer possible, so it
// has been removed. The kind-filter retrieval mechanism itself is still
// exercised by the planner/retriever unit tests.

// ---------------------------------------------------------------------------
// 5. Confidence floor.
// ---------------------------------------------------------------------------

#[test]
fn recall_confidence_floor_drops_low_score_hits() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        encode(&fix, [30; 16], "alpha", MemoryKindWire::Episodic).await;
        encode(
            &fix,
            [31; 16],
            "completely-different-cue",
            MemoryKindWire::Episodic,
        )
        .await;

        let mut req = recall_req("totally-unrelated-query-xyz", 10);
        // 0.999 is so strict that the unrelated cue should drop everything.
        req.confidence_threshold = 0.999;
        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        for r in &frame.memories {
            assert!(
                r.similarity_score >= 0.999,
                "every result must clear the floor; got {}",
                r.similarity_score
            );
        }
    })
}

// ---------------------------------------------------------------------------
// 6. max_results=0 → server default (the cap is a safety bound, not a
//    "give me zero" request).
// ---------------------------------------------------------------------------

#[test]
fn recall_zero_max_results_defaults_not_rejected() {
    // `max_results` is a safety cap on the returned set, not a ranking
    // knob: `0` means "server default", never "give me zero results".
    // The handler normalises it and proceeds instead of erroring.
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        encode(&fix, [60; 16], "zero-cap-alpha", MemoryKindWire::Episodic).await;
        fix.reindex_lexical();
        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(recall_req("zero-cap-alpha", 0)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .expect("max_results=0 must default, not error"),
        );
        // The encoded memory is returned — the cap defaulted to a
        // generous bound rather than zero.
        assert!(
            !frame.memories.is_empty(),
            "max_results=0 should default and still return hits"
        );
    })
}

// ---------------------------------------------------------------------------
// 7. include_text — substrate path round-trip.
// ---------------------------------------------------------------------------

#[test]
fn recall_returns_text_even_when_include_text_false() {
    // `include_text` is intentionally forced on in the read path: a recalled
    // memory without its text is useless to the caller, so `handle_recall`
    // returns the remembered text regardless of the (legacy) wire flag. This
    // guards that deliberate behavior — `recall_req` defaults the flag to false,
    // yet every recalled memory must still carry its text.
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        encode(&fix, [40; 16], "alpha-text-rev0", MemoryKindWire::Episodic).await;
        encode(&fix, [41; 16], "beta-text-rev0", MemoryKindWire::Episodic).await;
        fix.reindex_lexical();

        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(recall_req("alpha-text-rev0", 2)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(
            frame.memories.iter().any(|r| r.text == "alpha-text-rev0"),
            "recall must return the remembered text even with include_text=false, got {:?}",
            frame.memories.iter().map(|r| &r.text).collect::<Vec<_>>()
        );
        for r in &frame.memories {
            assert!(
                !r.text.is_empty(),
                "every recalled memory must carry its text"
            );
        }
    })
}

#[test]
fn recall_include_text_true_returns_stored_text() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        let ids = [
            (
                encode(&fix, [50; 16], "alpha-text-rev1", MemoryKindWire::Episodic).await,
                "alpha-text-rev1",
            ),
            (
                encode(&fix, [51; 16], "beta-text-rev1", MemoryKindWire::Episodic).await,
                "beta-text-rev1",
            ),
            (
                encode(&fix, [52; 16], "gamma-text-rev1", MemoryKindWire::Episodic).await,
                "gamma-text-rev1",
            ),
        ];
        let by_id: std::collections::HashMap<u128, &'static str> = ids.iter().copied().collect();
        fix.reindex_lexical();

        let mut req = recall_req("alpha-text-rev1", 3);
        req.include_text = true;
        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        // Whatever the membership set's size, every returned member must
        // carry the exact UTF-8 stored for its id.
        assert!(
            !frame.memories.is_empty(),
            "the cue has at least one member"
        );
        for r in &frame.memories {
            let want = by_id.get(&r.memory_id).copied().expect("known id");
            assert_eq!(
                r.text, want,
                "include_text=true must return the exact UTF-8 we encoded",
            );
        }
    })
}

// ---------------------------------------------------------------------------
// 9. handle_recall routing — no txn fuses through the retrieval lanes.
//
// RECALL is one verb with one server-side rule: a txn forces the substrate
// path (read-your-writes), everything else fuses through the retrieval
// lanes. With a real semantic lane (HNSW) and a populated lexical lane, a
// cue that matches a stored memory surfaces a fused hit carrying multiple
// contributors and a non-zero fused score. A regression that re-routed to
// substrate would zero `fused_score` and clear `contributing_retrievers`.
// ---------------------------------------------------------------------------

#[test]
fn handle_recall_no_txn_fuses_retrieval_lanes() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        let _mid = encode(&fix, [0xA0; 16], "beta", MemoryKindWire::Episodic).await;
        fix.reindex_lexical();

        let frame = brain_ops::recall::handle_recall(recall_req("beta", 5), &fix.ctx)
            .await
            .expect("retrieval recall");

        assert!(frame.is_final);
        assert!(
            !frame.memories.is_empty(),
            "retrieval recall returned no hits",
        );
        // The cue "beta" is the stored memory's own text, so both the
        // semantic and lexical lanes surface it — fusion records the
        // contributing lanes and a non-zero fused score.
        let any_with_retrievers = frame
            .memories
            .iter()
            .any(|r| !r.contributing_retrievers.is_empty());
        let any_nonzero_fused = frame.memories.iter().any(|r| r.fused_score > 0.0);
        assert!(
            any_with_retrievers,
            "retrieval path must populate contributing_retrievers on at least one hit",
        );
        assert!(
            any_nonzero_fused,
            "retrieval path must produce a non-zero fused_score on at least one hit",
        );
    })
}

// ---------------------------------------------------------------------------
// A served recall advances the retriever_* / query_* metric families. The
// executor already measured the per-lane stats + effective fusion k + rerank
// flag; the handler records them post-hoc from the returned metadata plus the
// final answer shape. This confirms the recording fires on the normal (no
// txn, no trace) path — the v1 acceptance gate requires these emitted.
// ---------------------------------------------------------------------------

#[test]
fn recall_records_retriever_and_query_metrics() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        let _mid = encode(&fix, [0xC1; 16], "beta", MemoryKindWire::Episodic).await;
        fix.reindex_lexical();

        // Baseline: fresh fixture, nothing recorded yet.
        let q0 = fix.ctx.query_metrics.snapshot();
        assert_eq!(q0.total, 0, "no recall served yet");

        let frame = brain_ops::recall::handle_recall(recall_req("beta", 5), &fix.ctx)
            .await
            .expect("retrieval recall");
        assert!(
            !frame.memories.is_empty(),
            "expected a hit for the recording"
        );

        let q1 = fix.ctx.query_metrics.snapshot();
        assert_eq!(q1.total, 1, "one recall must advance brain_query_total");
        assert_eq!(q1.latency_ms.count, 1, "end-to-end latency observed once");
        assert_eq!(q1.fusion_k.count, 1, "effective fusion-k observed once");
        // The hit returns Single or Many depending on membership; either way
        // exactly one outcome slot advanced and it is not `none`.
        let outcomes_total: u64 = q1.outcome_total.iter().sum();
        assert_eq!(outcomes_total, 1, "exactly one outcome recorded");
        // QueryOutcome::None is index 2.
        assert_eq!(q1.outcome_total[2], 0, "a hit is never the none outcome");

        // The semantic + lexical lanes both run on this cue (real HNSW +
        // reindexed lexical), so their invocation counters advance.
        let r1 = fix.ctx.retriever_metrics.snapshot();
        // RetrieverKind: semantic=0, lexical=1, graph=2.
        assert_eq!(
            r1.invocations_total[0], 1,
            "semantic lane invoked once; got {r1:?}"
        );
        assert_eq!(r1.invocations_total[1], 1, "lexical lane invoked once");
        assert_eq!(
            r1.latency_ms[0].count, 1,
            "semantic latency observed once per invocation"
        );
    })
}

// ---------------------------------------------------------------------------
// Opt-in per-stage trace. `trace = false` leaves the frame's `trace` field
// `None` (zero-cost, unchanged payload); `trace = true` populates a
// `RecallTrace` from the pipeline's already-computed metadata: one entry per
// retriever lane, filter-chain survivor counts, and total wall-time.
// ---------------------------------------------------------------------------

#[test]
fn recall_trace_absent_when_not_requested() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        encode(&fix, [0xB0; 16], "delta", MemoryKindWire::Episodic).await;
        fix.reindex_lexical();

        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(recall_req("delta", 5)),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );
        assert!(
            frame.trace.is_none(),
            "trace=false must leave the frame trace unpopulated",
        );
    })
}

#[test]
fn recall_trace_populated_when_requested() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        encode(&fix, [0xC0; 16], "delta", MemoryKindWire::Episodic).await;
        encode(&fix, [0xC1; 16], "epsilon", MemoryKindWire::Episodic).await;
        encode(&fix, [0xC2; 16], "zeta", MemoryKindWire::Episodic).await;
        fix.reindex_lexical();

        let mut req = recall_req("delta", 5);
        req.trace = true;
        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        let trace = frame
            .trace
            .expect("trace=true must populate the frame trace");
        assert!(
            !trace.retrievers.is_empty(),
            "trace must record at least one retriever lane",
        );
        assert!(
            trace.filter_chain.before >= trace.filter_chain.after_limit,
            "filter chain survivors never exceed the pre-filter count",
        );
        assert!(
            trace.total_latency_ms >= 0.0,
            "total latency is a non-negative wall-time",
        );

        // `trace = true` is the one full-detail knob (no separate
        // `trace_detail` field on the wire) — at least one retriever lane
        // must carry its raw per-item candidates (id + text + score), not
        // just a count, and every carried candidate must have its text
        // fetched.
        let any_candidates = trace.retrievers.iter().any(|r| !r.candidates.is_empty());
        assert!(
            any_candidates,
            "full-detail trace must carry per-lane candidates, not just counts",
        );
        for r in &trace.retrievers {
            for c in &r.candidates {
                assert!(
                    !c.text.is_empty(),
                    "full-detail candidate must carry its fetched text",
                );
            }
        }

        // Fusion breakdown: every fused item's per-lane score contribution.
        let fusion = trace
            .fusion
            .expect("full-detail trace must carry a fusion breakdown");
        assert!(
            !fusion.items.is_empty(),
            "fusion breakdown must carry at least one fused item",
        );
        assert!(
            fusion.items.iter().any(|i| !i.lane_scores.is_empty()),
            "at least one fused item must carry a per-lane score breakdown",
        );

        // The cue is vectorised before any lane runs. This provider marks its
        // query side, so two embeds were issued and the trace times both.
        assert!(
            !trace.embed.query_reused_cue,
            "a provider that marks its query side issues a second embed",
        );
        assert!(
            trace.embed.cue_latency_ms > 0.0,
            "the cue embed is timed; got {}",
            trace.embed.cue_latency_ms,
        );
        assert!(
            trace.embed.query_latency_ms > 0.0,
            "the query embed is timed; got {}",
            trace.embed.query_latency_ms,
        );

        // The rows handed to resolution are the rows the answer is drawn from.
        assert!(
            !trace.assembly.order_into_resolution.is_empty(),
            "a recall that answered must report the order resolution received",
        );
        assert_eq!(
            trace.assembly.order_into_resolution.len(),
            frame.memories.len(),
            "every returned row comes out of the order resolution received",
        );
    })
}

/// The post-fusion reorder report reaches a client on a shard that loads no
/// cross-encoder, which is the shipping default. The block is the only place
/// `before_order` / `after_order` surface, and those two vectors are the only
/// account of a reorder that happens after fusion — recency, rerank, diversity
/// — so dropping the block whenever the cross-encoder is absent left every such
/// reorder invisible to the caller.
///
/// This fixture carries neither a temporal cue nor list intent and loads no
/// cross-encoder, so nothing after fusion reorders it: the pair agreeing is the
/// correct reading, and the claim under test is that the pair is THERE.
#[test]
fn recall_trace_rerank_block_survives_a_shard_with_no_cross_encoder() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        encode(&fix, [0xD0; 16], "delta", MemoryKindWire::Episodic).await;
        encode(&fix, [0xD1; 16], "delta epsilon", MemoryKindWire::Episodic).await;
        fix.reindex_lexical();

        let mut req = recall_req("delta", 5);
        req.trace = true;
        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        let trace = frame
            .trace
            .expect("trace=true must populate the frame trace");
        let rerank = trace
            .rerank
            .expect("the post-fusion reorder block is emitted with or without a cross-encoder");

        // No cross-encoder is loaded here, so it re-sorted nothing and cost
        // nothing. `applied` is its verdict alone and says nothing about
        // whether one is loaded.
        assert!(!rerank.applied, "no cross-encoder re-sorted this list");
        assert_eq!(rerank.candidates, 0);
        assert_eq!(rerank.latency_ms, 0.0);

        // The bracket itself: both ends reach the client.
        assert!(
            !rerank.before_order.is_empty(),
            "the order entering the post-fusion region must reach the client",
        );
        assert_eq!(
            rerank.before_order, rerank.after_order,
            "nothing after fusion reorders this fixture, so the pair must agree",
        );
    })
}

// ---------------------------------------------------------------------------
// 10. RECALL trace kind-tags dropped Statement/Relation ids (regression for
//    the bug where `dropped_by_supersession`/`dropped_by_as_of`/
//    `dropped_by_limit` silently discarded non-Memory drops instead of
//    surfacing them with their real kind).
// ---------------------------------------------------------------------------

async fn create_entity(fix: &Fixture, request_id: [u8; 16], canonical: &str) -> [u8; 16] {
    let req = EntityCreateRequest {
        // brain:Person is seeded by the system schema at id = 1.
        entity_type_id: 1,
        canonical_name: canonical.to_string(),
        aliases: Vec::new(),
        attributes_blob: Vec::new(),
        session_id: 0,
        request_id,
        act_as: None,
    };
    let outcome = dispatch(
        RequestBody::EntityCreate(req),
        brain_ops::RequestCaller::for_tests(),
        &fix.ctx,
    )
    .await
    .expect("entity_create dispatch");
    match single_body(outcome) {
        ResponseBody::EntityCreate(EntityCreateResponse { entity_id }) => entity_id,
        other => panic!("expected EntityCreate response, got {other:?}"),
    }
}

async fn create_statement(
    fix: &Fixture,
    request_id: [u8; 16],
    subject: [u8; 16],
    predicate: &str,
    value: &str,
    evidence: Vec<[u8; 16]>,
) -> [u8; 16] {
    let req = StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject,
        predicate: predicate.to_string(),
        object: StatementObjectWire::Value(StatementValueWire::Text(value.to_string())),
        confidence: 0.95,
        evidence: EvidenceRefWire::Inline(evidence),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        request_id,
        act_as: None,
    };
    let outcome = dispatch(
        RequestBody::StatementCreate(req),
        brain_ops::RequestCaller::for_tests(),
        &fix.ctx,
    )
    .await
    .expect("statement_create dispatch");
    match single_body(outcome) {
        ResponseBody::StatementCreate(StatementCreateResponse { statement_id, .. }) => statement_id,
        other => panic!("expected StatementCreate response, got {other:?}"),
    }
}

#[test]
fn recall_trace_dropped_by_as_of_kind_tags_statement_drop() {
    run_in_glommio(|| async {
        let fix = build_fixture();

        // A reference point strictly BEFORE the statement is extracted:
        // `filter_as_of` drops any statement whose `extracted_at_unix_nanos`
        // is later than the request's `as_of_record_time_unix_nanos`. The
        // graph lane's `push_statements` only filters by supersession
        // (`current_only`), not by extraction time, so this current,
        // never-superseded statement still reaches the fused pool and gets
        // cut by `filter_as_of` specifically — the real drop this test
        // targets, not a supersession or type-filter side effect.
        let before_creation = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock")
            .as_nanos() as u64;

        let acme = create_entity(&fix, [0xD0; 16], "Acme Corp").await;
        let stmt_id = create_statement(
            &fix,
            [0xD1; 16],
            acme,
            "app:worksAt",
            "engineering",
            Vec::new(),
        )
        .await;

        // Anchor the graph lane directly on the entity via `subject_name`
        // (bypassing cue-text surface mining) so the walk is deterministic.
        let mut req = recall_req("engineering department", 5);
        req.subject_name = "Acme Corp".to_string();
        req.trace = true;
        req.as_of_record_time_unix_nanos = Some(before_creation);

        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        let trace = frame
            .trace
            .expect("trace=true must populate the frame trace");
        let want_id = u128::from_be_bytes(stmt_id);
        let hit = trace
            .filter_chain
            .dropped_by_as_of
            .iter()
            .find(|d| d.id == want_id);
        let hit = hit.unwrap_or_else(|| {
            panic!(
                "expected the statement to be dropped by as_of, got dropped_by_as_of={:?}",
                trace.filter_chain.dropped_by_as_of
            )
        });
        assert_eq!(
            hit.kind,
            RankedItemKindWire::Statement,
            "the dropped id must be kind-tagged Statement, not silently discarded or \
             mistagged as Memory",
        );
    })
}

// ---------------------------------------------------------------------------
// 11. The read-assembly stages between the post-fusion capture and the
//     returned rows. Three of them reorder or remove rows — the cue-relevance
//     guard, the projector's statement→evidence mapping, and resolution's gap
//     ledger — and `rerank.before_order` / `after_order` bracket none of them.
// ---------------------------------------------------------------------------

/// A provider that embeds a passage and refuses a query, so the semantic lane
/// has no probe vector and declines while the cue-relevance guard still has a
/// cue vector to judge with. That is the one shape in which a candidate can be
/// reached by the entity-graph walk and by nothing else.
struct PassageOnlyDispatcher;

impl Dispatcher for PassageOnlyDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        MockDispatcher.embed(text)
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        MockDispatcher.embed_batch(texts)
    }

    fn embed_query<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            Err(brain_embed::EmbedError::NumericFailure(
                "this provider serves no query side".into(),
            ))
        })
    }

    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xAB; 16]
    }
}

/// A graph lane that surfaces exactly one memory, whatever the walk asks for.
struct OneMemoryGraphLane(u128);

impl brain_index::GraphRetriever for OneMemoryGraphLane {
    fn retrieve(
        &self,
        _query: &brain_index::GraphQuery,
        _config: &brain_index::GraphRetrieverConfig,
    ) -> Result<Vec<brain_index::RankedItem>, brain_index::GraphError> {
        Ok(vec![brain_index::RankedItem {
            id: brain_index::RankedItemId::Memory(brain_core::MemoryId::from_raw(self.0)),
            rank: 1,
            score: 1.0,
            snippet: None,
        }])
    }
}

async fn encode_occurring_at(
    fix: &Fixture,
    request_id: [u8; 16],
    text: &str,
    occurred_at_unix_nanos: u64,
) -> u128 {
    let mut req = encode_req(request_id, text, MemoryKindWire::Episodic);
    req.occurred_at_unix_nanos = Some(occurred_at_unix_nanos);
    let outcome = dispatch(
        RequestBody::Encode(req),
        brain_ops::RequestCaller::for_tests(),
        &fix.ctx,
    )
    .await
    .unwrap();
    match single_body(outcome) {
        ResponseBody::Encode(EncodeResponse { memory_id, .. }) => memory_id,
        other => panic!("expected Encode response, got {other:?}"),
    }
}

/// A fixture in which exactly one candidate is reachable only by the
/// entity-graph walk: the semantic lane declines for want of a query vector,
/// the lexical lane does not match the graph-only memory's words, and the
/// graph lane surfaces it alone.
///
/// Returns the graph-only memory and the memory a cue-driven lane surfaced.
async fn graph_only_fixture(fix: &mut Fixture) -> (u128, u128) {
    let graph_only = encode(
        fix,
        [0xE0; 16],
        "pottery kiln neighbour",
        MemoryKindWire::Episodic,
    )
    .await;
    let lexical_hit = encode(fix, [0xE1; 16], "beta cue words", MemoryKindWire::Episodic).await;
    fix.reindex_lexical();
    create_entity(fix, [0xE2; 16], "Acme Corp").await;
    fix.ctx.graph_retriever = Arc::new(OneMemoryGraphLane(graph_only));
    (graph_only, lexical_hit)
}

/// A recall the entity-graph walk alone reaches a candidate in reports that
/// candidate as demoted, and nothing else in the trace accounts for it: the
/// guard runs past the post-fusion capture, so `before_order` / `after_order`
/// both carry the candidate in the slot its fused score earned, and only
/// `assembly.graph_only_demoted` says the slot was taken away.
#[test]
fn recall_trace_reports_the_graph_only_candidates_the_guard_demoted() {
    run_in_glommio(|| async {
        let mut fix = build_fixture_with_embedder(Arc::new(PassageOnlyDispatcher));
        let (graph_only, lexical_hit) = graph_only_fixture(&mut fix).await;

        let mut req = recall_req("beta", 5);
        req.subject_name = "Acme Corp".to_string();
        req.trace = true;
        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        let trace = frame
            .trace
            .expect("trace=true must populate the frame trace");
        assert_eq!(
            trace.assembly.graph_only_demoted,
            vec![graph_only],
            "the candidate only the graph walk surfaced must be named as demoted",
        );
        let returned: Vec<u128> = frame.memories.iter().map(|m| m.memory_id).collect();
        assert_eq!(
            returned.first(),
            Some(&lexical_hit),
            "a demoted candidate never holds the head; got {returned:?}",
        );
        assert_ne!(
            returned.first(),
            Some(&graph_only),
            "the demoted candidate must not be returned first",
        );
    })
}

/// The same fixture with `trace = false` carries no trace at all, so none of
/// the assembly or resolution reporting is on the wire and none of it was
/// collected.
#[test]
fn recall_trace_assembly_is_absent_when_not_requested() {
    run_in_glommio(|| async {
        let mut fix = build_fixture_with_embedder(Arc::new(PassageOnlyDispatcher));
        let (_graph_only, lexical_hit) = graph_only_fixture(&mut fix).await;

        let mut req = recall_req("beta", 5);
        req.subject_name = "Acme Corp".to_string();
        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        assert!(
            frame.memories.iter().any(|m| m.memory_id == lexical_hit),
            "the untraced recall must still answer",
        );
        assert!(
            frame.trace.is_none(),
            "trace=false must leave the frame trace unpopulated, assembly and \
             resolution included",
        );
    })
}

/// A memory reached ONLY through a statement hit is returned carrying the
/// STATEMENT's fused position, and is absent from the post-fusion order
/// entirely — the order brackets the fused items, and the item that carried
/// this row was a statement.
///
/// `confidence_threshold` is what makes the path exclusive here: the
/// confidence step cuts a memory by its salience and a statement by its own
/// confidence, so a floor above the write router's default salience removes
/// every memory-lane hit while the statement survives to be projected.
#[test]
fn recall_trace_reports_a_memory_a_statement_hit_surfaced() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        let evidence = encode(
            &fix,
            [0xF0; 16],
            "the engineering rota for the quarter",
            MemoryKindWire::Episodic,
        )
        .await;
        fix.reindex_lexical();

        let acme = create_entity(&fix, [0xF1; 16], "Acme Corp").await;
        let stmt = create_statement(
            &fix,
            [0xF2; 16],
            acme,
            "app:worksAt",
            "engineering",
            vec![evidence.to_be_bytes()],
        )
        .await;

        let mut req = recall_req("engineering", 5);
        req.subject_name = "Acme Corp".to_string();
        req.trace = true;
        // Above the write router's default memory salience (0.5) and below the
        // statement's own confidence (0.95).
        req.confidence_threshold = 0.9;
        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        let trace = frame
            .trace
            .expect("trace=true must populate the frame trace");
        let sourced = trace
            .assembly
            .statement_sourced
            .iter()
            .find(|s| s.memory_id == evidence)
            .unwrap_or_else(|| {
                panic!(
                    "the statement-sourced row must be reported; got {:?}",
                    trace.assembly.statement_sourced
                )
            });
        assert_eq!(
            sourced.statement_id, stmt,
            "the reported source must be the statement that surfaced the row",
        );

        let returned = frame
            .memories
            .iter()
            .find(|m| m.memory_id == evidence)
            .expect("the statement's evidence memory must be returned");
        assert_eq!(
            sourced.fused_score, returned.fused_score,
            "the returned row carries the statement's fused score as its own",
        );
        assert!(
            sourced.fused_score > 0.0,
            "a fused statement hit scores above zero; got {}",
            sourced.fused_score,
        );

        // The claim this pins: the row the caller received is in no
        // post-fusion order, because the fused item that carried it was a
        // statement and the order lists memories.
        let rerank = trace
            .rerank
            .expect("the post-fusion reorder block is emitted on every traced recall");
        assert!(
            !rerank.after_order.contains(&evidence),
            "a statement-sourced row is absent from the post-fusion order; got {:?}",
            rerank.after_order,
        );
        assert!(
            trace.assembly.order_into_resolution.contains(&evidence),
            "the order handed to resolution must carry the row that was returned",
        );
    })
}

/// A short answer now says WHY on the wire. The frame has always carried
/// `evidence_complete`; the per-stage ledger that explains it reaches a traced
/// caller as `resolution.gaps`, naming the row and the stage that took it.
#[test]
fn recall_trace_reports_the_gap_ledger_behind_a_short_answer() {
    run_in_glommio(|| async {
        let mut fix = build_fixture();
        // An event time far below any age bound a caller would set.
        let ancient = encode_occurring_at(&fix, [0xA8; 16], "delta one", 1_000_000_000).await;
        let current = encode(&fix, [0xA9; 16], "delta two", MemoryKindWire::Episodic).await;
        fix.reindex_lexical();

        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock")
            .as_nanos() as u64;

        let mut req = recall_req("delta", 5);
        req.trace = true;
        // One hour back: the ancient row's event time fails it, the current
        // row's does not.
        req.age_bound_unix_nanos = Some(now - 3_600_000_000_000);
        let frame = unwrap_recall_resp(
            dispatch(
                RequestBody::Recall(req),
                brain_ops::RequestCaller::for_tests(),
                &fix.ctx,
            )
            .await
            .unwrap(),
        );

        assert!(
            frame.memories.iter().any(|m| m.memory_id == current),
            "the row inside the age bound must be returned",
        );
        assert!(
            !frame.evidence_complete,
            "a filtered row makes the evidence short of what the answer cites",
        );

        let trace = frame
            .trace
            .expect("trace=true must populate the frame trace");
        assert!(
            !trace.resolution.gaps.is_empty(),
            "a short answer must now carry the ledger that explains it",
        );
        let gap = trace
            .resolution
            .gaps
            .iter()
            .find(|g| g.item.id == ancient)
            .unwrap_or_else(|| {
                panic!(
                    "the filtered row must be named in the ledger; got {:?}",
                    trace.resolution.gaps
                )
            });
        assert_eq!(gap.item.kind, RankedItemKindWire::Memory);
        assert_eq!(
            gap.reason,
            Some(RecallTraceDropReason::Filter),
            "the ledger must name the stage that took the row",
        );
        assert_eq!(
            trace.resolution.outcome,
            RecallTraceResolutionOutcome::NotDeclared,
            "a RECALL declares no cell, so its shape is the omission rule's",
        );
    })
}
