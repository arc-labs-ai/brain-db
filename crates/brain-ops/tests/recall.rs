//! Integration tests for recall against a published exact-space generation.

#[allow(dead_code)]
#[path = "support/published_space.rs"]
mod published_space;

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_core::{MemoryKind, SessionId, SpaceId, TrustTier};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::{
    tables::memory::{MemoryMetadata, MEMORIES_TABLE},
    InMemoryEntityKeys, SpacePlacements,
};
use brain_ops::handlers::limits::RECALL_CUE_MAX_BYTES;
use brain_ops::handlers::recall::ResidentRecall;
use brain_ops::test_support::run_in_glommio;
use brain_ops::OpError;
use brain_planner::executor::QueryDeadline;
use brain_protocol::envelope::request::{MemoryKindWire, RecallRequest};
use brain_protocol::envelope::response::RecallResponseFrame;
use brain_storage::SpaceGenerationPaths;
use published_space::{MemorySeed, PublishedSpace};
use redb::ReadableTable;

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

struct Fixture {
    published: PublishedSpace,
    space: SpaceId,
    paths: SpaceGenerationPaths,
    created_at: u64,
}

impl Fixture {
    fn new(embedder: Arc<dyn Dispatcher>) -> Self {
        let published = PublishedSpace::new(embedder, &["recall"]);
        let space = published.space("recall");
        let namespace = published.namespace();
        let stores = &published.context_for(space).executor.stores;
        let catalog = stores.catalog();
        let locator = catalog.lookup(namespace).unwrap();
        let tenant = stores.get(namespace).unwrap();
        let placement = SpacePlacements::new(tenant.db(), locator.uuid(), NonZeroU64::MIN)
            .unwrap()
            .lookup(space)
            .unwrap()
            .unwrap();
        let paths = SpaceGenerationPaths::new(
            catalog.shard_root(),
            &locator,
            placement.intent().identity(),
        )
        .unwrap();
        let created_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
            .try_into()
            .unwrap();
        Self {
            published,
            space,
            paths,
            created_at,
        }
    }

    async fn seed(&self, text: &str) -> u128 {
        self.seed_with_event_time(text, None).await
    }

    async fn seed_with_event_time(&self, text: &str, occurred_at: Option<u64>) -> u128 {
        let vector = MockDispatcher.embed(text).await.unwrap();
        let id = self.published.seed_record(
            self.space,
            MemorySeed {
                text,
                kind: MemoryKind::Episodic,
                session: SessionId::from(42),
                vector: Some(&vector),
                subject_keyed: false,
                file_text: true,
            },
        );
        // The fixture gives seeded rows a fixed historical creation time.
        // Stamp the recall corpus at fixture creation to test fresh salience.
        let db = redb::Database::open(self.paths.records()).unwrap();
        let txn = db.begin_write().unwrap();
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            let row = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
            let row = MemoryMetadata::new_active(
                id,
                self.published.namespace(),
                self.space,
                SessionId::from(row.session_id),
                row.slot_id,
                row.slot_version,
                None,
                TrustTier::Observed,
                MemoryKind::Episodic,
                row.embedding_model_fp,
                row.salience_initial,
                row.text_size,
                self.created_at,
            )
            .with_occurred_at(occurred_at);
            memories.insert(id.to_be_bytes(), row).unwrap();
        }
        txn.commit().unwrap();
        id.raw()
    }

    async fn recall(&self, request: RecallRequest) -> Result<RecallResponseFrame, OpError> {
        let caller = self.published.caller(self.space, u32::MAX);
        let ctx = self.published.context_for(self.space);
        let query = ResidentRecall::prepare(request, &caller, ctx).await?;
        query.execute(
            self.published.read(self.space),
            QueryDeadline::new(Instant::now() + Duration::from_secs(5), Arc::default()),
            None,
            |subject| {
                assert!(
                    subject.is_none(),
                    "fixture only seeds generation-keyed rows"
                );
                Ok(InMemoryEntityKeys::new([8; 32]))
            },
        )
    }
}

fn build_fixture() -> Fixture {
    Fixture::new(Arc::new(MockDispatcher))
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
        txn_id: None,
        act_as: None,
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
    }
}

#[test]
fn recall_cue_byte_cap_is_enforced_before_embedding() {
    run_in_glommio(|| async {
        let embedder = Arc::new(CountingDispatcher::default());
        let fix = Fixture::new(embedder.clone());
        let at_cap = "é".repeat(RECALL_CUE_MAX_BYTES / 2);

        for cue in [format!("{at_cap} "), " ".repeat(1024 * 1024)] {
            let result = fix.recall(recall_req(&cue, 5)).await;
            assert!(
                matches!(&result, Err(OpError::InvalidField { field, expected: Some(_), .. })
                    if field == "cue_text"),
                "expected a cue_text size refusal, got {:?}",
                result.as_ref().err()
            );
            assert_eq!(embedder.calls.load(Ordering::Relaxed), 0);
        }

        fix.recall(recall_req(&at_cap, 5))
            .await
            .expect("cue at the byte cap must be accepted");
        assert!(embedder.calls.load(Ordering::Relaxed) > 0);
    });
}

#[test]
fn blank_recall_cue_without_anchor_or_filter_is_refused() {
    run_in_glommio(|| async {
        let embedder = Arc::new(CountingDispatcher::default());
        let fix = Fixture::new(embedder.clone());
        for cue in ["", " \t\n"] {
            let result = fix.recall(recall_req(cue, 5)).await;
            assert!(
                matches!(&result, Err(OpError::InvalidField { field, reason, .. })
                    if field == "cue_text" && reason == "an empty cue needs an anchor or a filter"),
                "expected a blank cue refusal, got {:?}",
                result.as_ref().err()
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
        fix.recall(req)
            .await
            .expect("kind-filtered recall may omit the cue");
    });
}

#[test]
fn recall_cue_hit_returns_member_with_fields_plumbed() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let alpha = fix.seed("alpha").await;
        fix.seed("beta").await;
        fix.seed("gamma").await;

        let frame = fix.recall(recall_req("alpha", 2)).await.unwrap();
        assert!(frame.is_final);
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

#[test]
fn recall_echoes_stored_occurred_at() {
    run_in_glommio(|| async {
        let fix = build_fixture();

        // A real-world event time well in the past — distinct from the
        // server's write time so we can prove the two don't get conflated.
        let event_time: u64 = 1_577_836_800_000_000_000; // 2020-01-01T00:00:00Z

        fix.seed_with_event_time("moved to berlin", Some(event_time))
            .await;

        let frame = fix.recall(recall_req("moved to berlin", 1)).await.unwrap();
        assert_eq!(frame.memories.len(), 1);
        let hit = &frame.memories[0];
        assert_eq!(
            hit.occurred_at_unix_nanos,
            Some(event_time),
            "stored event time must survive the RECALL read"
        );
        assert_ne!(
            hit.created_at_unix_nanos, event_time,
            "occurred_at is the client's timeline, not the server write time"
        );
    })
}

#[test]
fn list_cue_recall_returns_bounded_results() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        fix.seed("she enjoys hiking in the mountains").await;
        fix.seed("she enjoys hiking up steep trails").await;
        fix.seed("she enjoys painting watercolors").await;

        let frame = fix
            .recall(recall_req("list all the things she enjoys", 3))
            .await
            .unwrap();
        assert!(
            !frame.memories.is_empty(),
            "list-intent recall must still return results for a list cue",
        );
        assert!(
            frame.memories.len() <= 3,
            "max_results is a safety ceiling on the membership set",
        );
    })
}

#[test]
fn recall_empty_index_returns_empty_frame() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let frame = fix.recall(recall_req("nothing", 10)).await.unwrap();
        assert!(frame.memories.is_empty());
        assert!(frame.is_final);
        assert_eq!(frame.cumulative_count, 0);
        assert!(frame.estimated_remaining.is_none());
    })
}

#[test]
fn recall_membership_set_bounded_by_max_results() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        for i in 0..5 {
            let text = format!("doc-{i}");
            fix.seed(&text).await;
        }
        let frame = fix.recall(recall_req("doc-2", 3)).await.unwrap();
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

#[test]
fn recall_confidence_floor_drops_low_score_hits() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        fix.seed("alpha").await;
        fix.seed("completely-different-cue").await;

        let mut req = recall_req("totally-unrelated-query-xyz", 10);
        // 0.999 is so strict that the unrelated cue should drop everything.
        req.confidence_threshold = 0.999;
        let frame = fix.recall(req).await.unwrap();
        for r in &frame.memories {
            assert!(
                r.similarity_score >= 0.999,
                "every result must clear the floor; got {}",
                r.similarity_score
            );
        }
    })
}

#[test]
fn recall_zero_max_results_defaults_not_rejected() {
    // `max_results` is a safety cap on the returned set, not a ranking
    // knob: `0` means "server default", never "give me zero results".
    // The handler normalises it and proceeds instead of erroring.
    run_in_glommio(|| async {
        let fix = build_fixture();
        fix.seed("zero-cap-alpha").await;
        let frame = fix
            .recall(recall_req("zero-cap-alpha", 0))
            .await
            .expect("max_results=0 must default, not error");
        // The encoded memory is returned — the cap defaulted to a
        // generous bound rather than zero.
        assert!(
            !frame.memories.is_empty(),
            "max_results=0 should default and still return hits"
        );
    })
}

#[test]
fn recall_returns_text_even_when_include_text_false() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        fix.seed("alpha-text-rev0").await;
        fix.seed("beta-text-rev0").await;

        let frame = fix.recall(recall_req("alpha-text-rev0", 2)).await.unwrap();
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
        let fix = build_fixture();
        let ids = [
            (fix.seed("alpha-text-rev1").await, "alpha-text-rev1"),
            (fix.seed("beta-text-rev1").await, "beta-text-rev1"),
            (fix.seed("gamma-text-rev1").await, "gamma-text-rev1"),
        ];
        let by_id: std::collections::HashMap<u128, &'static str> = ids.iter().copied().collect();

        let mut req = recall_req("alpha-text-rev1", 3);
        req.include_text = true;
        let frame = fix.recall(req).await.unwrap();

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

#[test]
fn resident_recall_no_txn_fuses_retrieval_lanes() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let _mid = fix.seed("beta").await;

        let frame = fix
            .recall(recall_req("beta", 5))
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

#[test]
fn recall_trace_absent_when_not_requested() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        fix.seed("delta").await;

        let frame = fix.recall(recall_req("delta", 5)).await.unwrap();
        assert!(
            frame.trace.is_none(),
            "trace=false must leave the frame trace unpopulated",
        );
    })
}

#[test]
fn recall_trace_populated_when_requested() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        fix.seed("delta").await;
        fix.seed("epsilon").await;
        fix.seed("zeta").await;

        let mut req = recall_req("delta", 5);
        req.trace = true;
        let frame = fix.recall(req).await.unwrap();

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
        // must carry its individual candidates.
        let any_candidates = trace.retrievers.iter().any(|r| !r.candidates.is_empty());
        assert!(
            any_candidates,
            "full-detail trace must carry per-lane candidates, not just counts",
        );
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

        assert!(!trace.embed.query_reused_cue);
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

#[test]
fn recall_trace_reports_no_cross_encoder_rerank() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        fix.seed("delta").await;
        fix.seed("delta epsilon").await;

        let mut req = recall_req("delta", 5);
        req.trace = true;
        let frame = fix.recall(req).await.unwrap();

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
    })
}

struct LexicalOnlyDispatcher;

impl Dispatcher for LexicalOnlyDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        MockDispatcher.embed(text)
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        MockDispatcher.embed_batch(texts)
    }

    fn embed_query<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async {
            Err(brain_embed::EmbedError::NumericFailure(
                "fixture serves passage embeddings only".into(),
            ))
        })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn fingerprint(&self) -> [u8; 16] {
        MockDispatcher.fingerprint()
    }
}

async fn graph_fixture() -> (Fixture, u128, u128) {
    use brain_core::{EdgeKind, MemoryId};

    let fix = Fixture::new(Arc::new(LexicalOnlyDispatcher));
    let graph_only = fix.seed("pottery kiln neighbour").await;
    let lexical_hit = fix.seed("beta cue words").await;
    fix.published.seed_link(
        fix.space,
        MemoryId::from_raw(lexical_hit),
        MemoryId::from_raw(graph_only),
        EdgeKind::References,
    );
    (fix, graph_only, lexical_hit)
}

#[test]
fn recall_trace_reports_the_graph_only_candidates_the_guard_demoted() {
    run_in_glommio(|| async {
        let (fix, graph_only, lexical_hit) = graph_fixture().await;
        let mut req = recall_req("beta", 5);
        req.include_graph = true;
        req.trace = true;
        let frame = fix.recall(req).await.unwrap();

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

#[test]
fn recall_trace_assembly_is_absent_when_not_requested() {
    run_in_glommio(|| async {
        let (fix, _, lexical_hit) = graph_fixture().await;
        let mut req = recall_req("beta", 5);
        req.include_graph = true;
        let frame = fix.recall(req).await.unwrap();

        assert!(
            frame.memories.iter().any(|m| m.memory_id == lexical_hit),
            "the untraced recall must still answer",
        );
        assert!(
            frame.trace.is_none(),
            "trace=false omits assembly and resolution reporting",
        );
    })
}

#[test]
fn statement_lane_filters_withdrawn_claims_and_bounds_executor_work() {
    statement_lane_recall(false);
}

#[test]
fn a_second_statement_lane_plugs_in_without_planner_changes() {
    statement_lane_recall(true);
}

fn statement_lane_recall(second_lane: bool) {
    use brain_core::{
        EntityId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, NamespaceId, Polarity,
        SourceGroup, Statement, StatementId, StatementKind, StatementObject, StatementValue,
        SubjectRef, WriterChannel,
    };
    use brain_index::{
        LexicalError, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope,
        RankedItem, RankedItemId,
    };
    use brain_metadata::schema::predicate::predicate_intern_or_get;
    use brain_metadata::statement::resolve::currency_byte;
    use brain_metadata::tables::entity_mention::{
        put_mention_and_citation, EntityMentionRow, MentionAad, MentionCitation,
        MentionCitationRow, MentionIdentity, MentionPayload, MentionSequence, SubjectDataKeys,
    };
    use brain_metadata::tables::scope::RowScope;
    use brain_metadata::tables::statement::metadata_from_statement;
    use brain_metadata::DeclScope;
    use brain_planner::executor::statement_lanes::{
        StatementLane, StatementScoreQuery, StatementScorer,
    };
    use brain_planner::executor::{ExactRecallInputs, QueryExecutionError};
    use brain_planner::query::{
        BoundQuery, Fuse, Hydrate, LexicalTopK, Limit, LogicalPlan, PhysicalPlan, QueryScope,
        RowPredicateSummary, SpacePlanContext, EXACT_RECALL_BUDGET,
    };
    use brain_planner::PlannerConfig;

    struct Index {
        candidates: Vec<RankedItem>,
        calls: AtomicUsize,
        expected_top_k: usize,
    }

    impl LexicalRetriever for Index {
        fn retrieve(
            &self,
            _: NamespaceId,
            _: &[SpaceId],
            query: &LexicalQuery,
            scope: LexicalScope,
            config: &LexicalRetrieverConfig,
        ) -> Result<Vec<RankedItem>, LexicalError> {
            assert_eq!(query.terms, ["planetarium"]);
            assert_eq!(scope, LexicalScope::StatementText);
            assert_eq!(config.top_k, self.expected_top_k);
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.candidates.clone())
        }
    }

    struct SecondLane(RankedItem, AtomicUsize);

    impl StatementScorer for SecondLane {
        fn score(
            &self,
            query: &mut StatementScoreQuery<'_, '_>,
        ) -> Result<Vec<RankedItem>, QueryExecutionError> {
            assert_eq!(query.budget().candidates(), 1);
            self.1.fetch_add(1, Ordering::Relaxed);
            Ok(vec![self.0.clone()])
        }
    }

    run_in_glommio(move || async move {
        for count in [3, 300] {
            let fixture = build_fixture();
            let source = MemoryId::from_raw(fixture.seed("He enjoyed the outing.").await);
            let withdrawn = MemoryId::from_raw(fixture.seed("She read a book.").await);
            let beyond_bound = MemoryId::from_raw(fixture.seed("They played a game.").await);
            let scope = RowScope::new(source.namespace(), fixture.space);
            let db = redb::Database::open(fixture.paths.records()).unwrap();
            let entity = EntityId::new();
            let keys = InMemoryEntityKeys::new([8; 32]);
            let mut candidates = Vec::new();
            let txn = brain_metadata::StatementWriteTransaction::begin(&db, None).unwrap();
            let predicate = predicate_intern_or_get(
                &txn,
                DeclScope::space("brain", scope.space_id_bytes),
                "traveled_to",
                1,
                1,
            )
            .unwrap();
            for index in 0..count {
                let (memory, currency) = match index {
                    0 => (withdrawn, currency_byte::RETRACTED),
                    1 => (source, currency_byte::CURRENT),
                    _ => (beyond_bound, currency_byte::CURRENT),
                };
                let id = StatementId::new();
                let s = Statement::new_root(
                    id,
                    StatementKind::Fact,
                    SubjectRef::Entity(entity),
                    predicate,
                    StatementObject::Value(StatementValue::Text("planetarium".into())),
                    Polarity::Affirmed,
                    TrustTier::Asserted,
                    WriterChannel::first_party(1),
                    0.99,
                    EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                        memory,
                        SourceGroup::from_group_id(1),
                        0.99,
                        1,
                        ExtractorId::from(1),
                    )]),
                    ExtractorId::from(1),
                    1,
                    1,
                );
                let mut row = metadata_from_statement(&s, scope);
                row.currency = currency;
                txn.open_statement_rows_mut()
                    .unwrap()
                    .put_graph_row(&id.to_bytes(), &row)
                    .unwrap();
                if index < 3 {
                    let identity =
                        MentionIdentity::new(scope, entity, 1, MentionSequence::FIRST, None);
                    let aad = MentionAad::stable(scope, entity, None, 1, MentionSequence::FIRST);
                    let sealed = keys
                        .seal_mention(None, &aad, &MentionPayload::named("Frank Brown").encode())
                        .unwrap();
                    let spelling = EntityMentionRow::new(identity, sealed);
                    let citation = MentionCitation::new(memory, SessionId::from(42), 1);
                    let seal = keys
                        .seal_mention(None, &citation_aad(scope, entity, memory), &[])
                        .unwrap();
                    let citation = MentionCitationRow::new(&spelling, citation, seal);
                    put_mention_and_citation(&txn, scope, &spelling, &citation).unwrap();
                }
                candidates.push(RankedItem {
                    id: RankedItemId::Statement(id),
                    rank: index + 1,
                    score: 1.0,
                    snippet: None,
                });
            }
            txn.commit().unwrap();
            drop(db);
            let scorer = SecondLane(candidates[1].clone(), AtomicUsize::new(0));
            let index = Index {
                candidates,
                calls: AtomicUsize::new(0),
                expected_top_k: if second_lane { 1 } else { 2 },
            };
            let resident = fixture.published.read(fixture.space);
            let deadline = Instant::now() + Duration::from_secs(5);
            let bound = BoundQuery::new(
                QueryScope::from_authorized(resident.identity()),
                Some("planetarium"),
                None,
                RowPredicateSummary::Unfiltered,
                2,
                deadline,
            )
            .unwrap();
            let access = LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, 2).unwrap());
            let fused = LogicalPlan::Fuse(Fuse::new(vec![access]).unwrap());
            let limit = LogicalPlan::Limit(Limit::new(fused, 2).unwrap());
            let plan = LogicalPlan::Hydrate(Hydrate::new(limit, false).unwrap());
            let stats = resident
                .stats_for("planetarium", |_| Ok(InMemoryEntityKeys::new([8; 32])))
                .unwrap();
            let config = PlannerConfig::default();
            let context = SpacePlanContext::new(&config, stats, EXACT_RECALL_BUDGET);
            let plan =
                PhysicalPlan::lower_exact_recall_planned(&bound, &plan, None, &context).unwrap();
            let mut inputs = ExactRecallInputs::new("planetarium", None, 0.0)
                .with_statement_search(&index, &[], None);
            if second_lane {
                inputs = inputs
                    .with_statement_lane(StatementLane::new(&scorer, "test", None))
                    .unwrap();
            }
            let (mut hits, metrics) = resident
                .execute_exact_recall(
                    plan.plan(),
                    QueryDeadline::new(deadline, Arc::default()),
                    inputs,
                    |_| true,
                    |_| Ok(InMemoryEntityKeys::new([8; 32])),
                    true,
                )
                .unwrap()
                .into_parts();
            assert_eq!(index.calls.load(Ordering::Relaxed), 1);
            let metrics = metrics.unwrap();
            let (_, lane) = metrics
                .lanes()
                .find(|(kind, _)| *kind == brain_planner::retrieval::router::Retriever::Statement)
                .unwrap();
            assert_eq!(lane.rows_visited(), if second_lane { 1 } else { 2 });
            if second_lane {
                assert_eq!(scorer.1.load(Ordering::Relaxed), 1);
                let mut lanes = metrics.statement_lanes();
                for tag in ["lexical", "test"] {
                    let (actual, lane) = lanes.next().unwrap();
                    assert_eq!(actual, tag);
                    assert_eq!(lane.rows_visited(), 1);
                }
                assert!(lanes.next().is_none());
            }
            assert_eq!(hits.len(), 1);
            let mut hit = hits.pop().unwrap();
            assert_eq!(hit.take_matched_statements()[0].subject, "Frank Brown");
            let (row, text, _, _) = hit.into_parts();
            assert_eq!(row.memory_id(), source);
            assert_eq!(text, "He enjoyed the outing.");
        }
    });

    fn citation_aad(scope: RowScope, entity: EntityId, memory: MemoryId) -> MentionAad {
        MentionAad::citation(
            MentionIdentity::new(scope, entity, 1, MentionSequence::FIRST, None),
            MentionCitation::new(memory, SessionId::from(42), 1),
        )
    }
}

#[test]
fn live_statement_rule_is_shared() {
    use brain_core::{
        EntityId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, NamespaceId, Polarity,
        SourceGroup, Statement, StatementId, StatementKind, StatementObject, StatementValue,
        SubjectRef, WriterChannel,
    };
    use brain_index::{
        LexicalError, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope,
        RankedItem, RankedItemId,
    };
    use brain_metadata::schema::predicate::predicate_intern_or_get;
    use brain_metadata::statement::resolve::currency_byte;
    use brain_metadata::tables::entity_mention::{
        put_mention_and_citation, EntityMentionRow, MentionAad, MentionCitation,
        MentionCitationRow, MentionIdentity, MentionPayload, MentionSequence, SubjectDataKeys,
    };
    use brain_metadata::tables::scope::RowScope;
    use brain_metadata::tables::statement::metadata_from_statement;
    use brain_metadata::DeclScope;
    use brain_planner::executor::ExactRecallInputs;
    use brain_planner::query::{
        BoundQuery, Fuse, Hydrate, LexicalTopK, Limit, LogicalPlan, PhysicalPlan, QueryScope,
        RowPredicateSummary, SpacePlanContext, EXACT_RECALL_BUDGET,
    };
    use brain_planner::PlannerConfig;

    struct Index {
        candidates: Vec<RankedItem>,
        calls: AtomicUsize,
    }

    impl LexicalRetriever for Index {
        fn retrieve(
            &self,
            _: NamespaceId,
            _: &[SpaceId],
            query: &LexicalQuery,
            scope: LexicalScope,
            config: &LexicalRetrieverConfig,
        ) -> Result<Vec<RankedItem>, LexicalError> {
            assert_eq!(query.terms, ["planetarium"]);
            assert_eq!(scope, LexicalScope::StatementText);
            assert_eq!(config.top_k, 2);
            self.calls.fetch_add(1, Ordering::Relaxed);
            Ok(self.candidates.clone())
        }
    }

    run_in_glommio(|| async {
        for case in [
            "withdrawn",
            "superseded",
            "inactive source",
            "foreign scope",
            "tombstoned",
        ] {
            let fixture = build_fixture();
            let source = MemoryId::from_raw(fixture.seed("He enjoyed the outing.").await);
            let rejected = MemoryId::from_raw(fixture.seed("She read a book.").await);
            let scope = RowScope::new(source.namespace(), fixture.space);
            let db = redb::Database::open(fixture.paths.records()).unwrap();
            let entity = EntityId::new();
            let keys = InMemoryEntityKeys::new([8; 32]);
            let mut candidates = Vec::new();
            let txn = brain_metadata::StatementWriteTransaction::begin(&db, None).unwrap();
            let predicate = predicate_intern_or_get(
                &txn,
                DeclScope::space("brain", scope.space_id_bytes),
                "traveled_to",
                1,
                1,
            )
            .unwrap();
            for (index, memory) in [rejected, source].into_iter().enumerate() {
                let id = StatementId::new();
                let s = Statement::new_root(
                    id,
                    StatementKind::Fact,
                    SubjectRef::Entity(entity),
                    predicate,
                    StatementObject::Value(StatementValue::Text("planetarium".into())),
                    Polarity::Affirmed,
                    TrustTier::Asserted,
                    WriterChannel::first_party(1),
                    0.99,
                    EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                        memory,
                        SourceGroup::from_group_id(1),
                        0.99,
                        1,
                        ExtractorId::from(1),
                    )]),
                    ExtractorId::from(1),
                    1,
                    1,
                );
                let mut row = metadata_from_statement(&s, scope);
                use brain_metadata::statement::{LiveStatement, StatementEligibility};
                use brain_metadata::tables::memory::{flags, MEMORIES_TABLE};
                let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
                let mut source_row = memories.get(memory.to_be_bytes()).unwrap().unwrap().value();
                if index == 0 {
                    match case {
                        "withdrawn" => row.currency = currency_byte::RETRACTED,
                        "superseded" => {
                            row.superseded_by_bytes = Some(StatementId::new().to_bytes())
                        }
                        "inactive source" => {
                            source_row.set_flag(flags::ACTIVE, false);
                            memories.insert(memory.to_be_bytes(), &source_row).unwrap();
                            assert!(StatementEligibility::of(&row, scope).is_some());
                        }
                        "foreign scope" => row.space_id_bytes = *SpaceId::new().0.as_bytes(),
                        "tombstoned" => row.tombstoned = 1,
                        _ => unreachable!(),
                    }
                }
                assert_eq!(
                    LiveStatement::resolve(&row, scope, |_| Ok::<_, ()>(Some(source_row)))
                        .unwrap()
                        .is_some(),
                    index == 1,
                    "{case}",
                );
                txn.open_statement_rows_mut()
                    .unwrap()
                    .put_graph_row(&id.to_bytes(), &row)
                    .unwrap();
                {
                    let identity =
                        MentionIdentity::new(scope, entity, 1, MentionSequence::FIRST, None);
                    let aad = MentionAad::stable(scope, entity, None, 1, MentionSequence::FIRST);
                    let sealed = keys
                        .seal_mention(None, &aad, &MentionPayload::named("Frank Brown").encode())
                        .unwrap();
                    let spelling = EntityMentionRow::new(identity, sealed);
                    let citation = MentionCitation::new(memory, SessionId::from(42), 1);
                    let seal = keys
                        .seal_mention(None, &citation_aad(scope, entity, memory), &[])
                        .unwrap();
                    let citation = MentionCitationRow::new(&spelling, citation, seal);
                    put_mention_and_citation(&txn, scope, &spelling, &citation).unwrap();
                }
                candidates.push(RankedItem {
                    id: RankedItemId::Statement(id),
                    rank: index as u32 + 1,
                    score: 1.0,
                    snippet: None,
                });
            }
            txn.commit().unwrap();
            drop(db);
            let index = Index {
                candidates,
                calls: AtomicUsize::new(0),
            };
            let resident = fixture.published.read(fixture.space);
            let deadline = Instant::now() + Duration::from_secs(5);
            let bound = BoundQuery::new(
                QueryScope::from_authorized(resident.identity()),
                Some("planetarium"),
                None,
                RowPredicateSummary::Unfiltered,
                2,
                deadline,
            )
            .unwrap();
            let access = LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, 2).unwrap());
            let fused = LogicalPlan::Fuse(Fuse::new(vec![access]).unwrap());
            let limit = LogicalPlan::Limit(Limit::new(fused, 2).unwrap());
            let plan = LogicalPlan::Hydrate(Hydrate::new(limit, false).unwrap());
            let stats = resident
                .stats_for("planetarium", |_| Ok(InMemoryEntityKeys::new([8; 32])))
                .unwrap();
            let config = PlannerConfig::default();
            let context = SpacePlanContext::new(&config, stats, EXACT_RECALL_BUDGET);
            let plan =
                PhysicalPlan::lower_exact_recall_planned(&bound, &plan, None, &context).unwrap();
            let (mut hits, metrics) = resident
                .execute_exact_recall(
                    plan.plan(),
                    QueryDeadline::new(deadline, Arc::default()),
                    ExactRecallInputs::new("planetarium", None, 0.0).with_statement_search(
                        &index,
                        &[],
                        None,
                    ),
                    |_| true,
                    |_| Ok(InMemoryEntityKeys::new([8; 32])),
                    true,
                )
                .unwrap()
                .into_parts();
            assert_eq!(index.calls.load(Ordering::Relaxed), 1);
            let metrics = metrics.unwrap();
            let (_, lane) = metrics
                .lanes()
                .find(|(kind, _)| *kind == brain_planner::retrieval::router::Retriever::Statement)
                .unwrap();
            assert_eq!(lane.rows_visited(), 2);
            assert_eq!(hits.len(), 1, "{case}");
            let mut hit = hits.pop().unwrap();
            assert_eq!(hit.take_matched_statements()[0].subject, "Frank Brown");
            let (row, text, _, _) = hit.into_parts();
            assert_eq!(row.memory_id(), source);
            assert_eq!(text, "He enjoyed the outing.");
        }
    });

    fn citation_aad(scope: RowScope, entity: EntityId, memory: MemoryId) -> MentionAad {
        MentionAad::citation(
            MentionIdentity::new(scope, entity, 1, MentionSequence::FIRST, None),
            MentionCitation::new(memory, SessionId::from(42), 1),
        )
    }
}
