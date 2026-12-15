//! Integration tests for recall against a published exact-space generation.

#[allow(dead_code)]
mod published_space {
    include!("support/published_space.rs");

    impl PublishedSpace {
        pub fn pin_for_fixture_write(
            &self,
            space: SpaceId,
        ) -> (PublishedSpaceRecords, brain_metadata::SpacePlacement) {
            let entry = self.entry(space);
            let stores = &entry.ctx.executor.stores;
            let locator = stores.catalog().lookup(self.namespace).unwrap();
            let tenant = stores.get(self.namespace).unwrap();
            let placement = SpacePlacements::new(tenant.db(), locator.uuid(), NonZeroU64::MIN)
                .unwrap()
                .lookup(space)
                .unwrap()
                .unwrap();
            let mut custody = self.custody.0.write().unwrap();
            let GenerationKeyState::Live(snapshot) =
                GenerationRootKeys::new(entry.paths.identity(), &mut custody, &self.ring)
                    .unwrap()
                    .lookup_existing()
                    .unwrap()
            else {
                panic!("fixture generation must have a live root key");
            };
            let pin = PublishedSpaceRecords::pin(&entry.paths, placement, snapshot).unwrap();
            (pin, placement)
        }
    }
}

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
        Self::for_spaces(embedder, &["recall"])
    }

    fn for_spaces(embedder: Arc<dyn Dispatcher>, spaces: &[&str]) -> Self {
        let published = PublishedSpace::new(embedder, spaces);
        let space = published.space(spaces[0]);
        let paths = Self::paths_for(&published, space);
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

    fn paths_for(published: &PublishedSpace, space: SpaceId) -> SpaceGenerationPaths {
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
        SpaceGenerationPaths::new(
            catalog.shard_root(),
            &locator,
            placement.intent().identity(),
        )
        .unwrap()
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
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: Default::default(),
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
fn empty_recall_cue_with_session_filter_is_served() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = recall_req("", 5);
        req.session_filter = Some(vec![42]);
        fix.recall(req)
            .await
            .expect("session-filtered recall may omit the cue");
    });
}

#[test]
fn empty_recall_cue_with_kind_filter_is_served() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let mut req = recall_req("", 5);
        req.kinds = vec![MemoryKindWire::Episodic];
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
        assert!((top.salience_now - 0.5).abs() < 1e-6);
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
fn recall_omits_hit_and_exchange_text_when_include_text_is_false() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        let id = fix.seed("alpha-text-rev0").await;
        let frame = fix.recall(recall_req("alpha-text-rev0", 2)).await.unwrap();
        assert!(frame.memories.iter().any(|hit| hit.memory_id == id));
        for hit in &frame.memories {
            assert!(hit.text.is_empty());
            assert_eq!(hit.exchange.len(), 1);
            assert!(hit.exchange[0].matched);
            assert_eq!(hit.exchange[0].memory_id, hit.memory_id);
            assert!(hit.exchange[0].text.is_empty());
        }
    })
}

#[test]
fn memories_recall_neighbour_filters() {
    use std::num::NonZeroUsize;

    use brain_core::{MemoryId, RequestId};
    use brain_metadata::recovery::memory::{seal_encode_payloads, seal_encode_speaker};
    use brain_metadata::{LexicalIndexing, RowScope};
    use brain_planner::executor::ProcessLexicalAnalyzer;
    use brain_storage::wal::{EncodePayload, Lsn, SpaceEncodePayload};

    run_in_glommio(|| async {
        let embedder = Arc::new(CountingDispatcher::default());
        let fix = Fixture::new(embedder.clone());
        let namespace = fix.published.namespace();
        let scope = RowScope::new(namespace, fix.space);
        let anchor = MemoryId::pack(namespace.raw(), 1, 1);
        let neighbour = MemoryId::pack(namespace.raw(), 2, 1);
        let keys = InMemoryEntityKeys::new([8; 32]);
        let (pin, placement) = fix.published.pin_for_fixture_write(fix.space);
        let (db, pin) = pin
            .open_clean_pinned(NonZeroUsize::new(1024 * 1024).unwrap())
            .unwrap();
        let lexical = LexicalIndexing::new(&ProcessLexicalAnalyzer, &keys);
        for slot in 1_u64..=10 {
            let (text, speaker, session) = match slot {
                1 => ("exchange anchor", Some("ada"), SessionId::from(42)),
                2 => ("exchange reply", Some("grace"), SessionId::from(42)),
                _ => ("background memory", None, SessionId::default()),
            };
            let id = MemoryId::pack(namespace.raw(), slot, 1);
            let request_id = RequestId::from(u128::from(slot).to_be_bytes());
            let vector = MockDispatcher.embed(text).await.unwrap();
            let sealed = seal_encode_payloads(Some(&keys), scope, id, None, text, &vector).unwrap();
            let record = SpaceEncodePayload::new(
                pin.identity(),
                request_id,
                EncodePayload {
                    sealed_speaker: seal_encode_speaker(Some(&keys), scope, id, None, speaker)
                        .unwrap(),
                    memory_id: id,
                    request_id,
                    space_id: fix.space,
                    namespace_id: namespace,
                    session_id: session,
                    kind: MemoryKind::Episodic,
                    salience_initial: 0.5,
                    embedding_model_fp: MockDispatcher.fingerprint(),
                    sealed_text: sealed.sealed_text,
                    text_len: sealed.text_len,
                    sealed_vector: sealed.sealed_vector,
                    vector_dims: sealed.vector_dims,
                    edges: Vec::new(),
                    request_hash: [slot as u8; 32],
                    response_payload: Vec::new(),
                    deduplicate: false,
                    content_hash: None,
                    occurred_at_unix_nanos: None,
                    created_at_unix_nanos: fix.created_at + slot,
                    subject: None,
                    tier: TrustTier::Observed as u8,
                },
            )
            .unwrap();
            pin.commit_space_encode_indexed(
                &db,
                namespace,
                placement,
                Lsn(20 + slot),
                &record,
                &keys,
                Some(&lexical),
            )
            .unwrap();
        }
        drop(db);

        let mut req = recall_req("exchange anchor", 10);
        let frame = fix.recall(req.clone()).await.unwrap();
        let hit = frame
            .memories
            .iter()
            .find(|hit| hit.memory_id == anchor.raw())
            .unwrap();
        assert!(hit.exchange.iter().any(|member| {
            member.memory_id == neighbour.raw() && member.speaker.as_deref() == Some("grace")
        }));

        req.speaker = Some("ada".into());
        let frame = fix.recall(req.clone()).await.unwrap();
        assert_eq!(frame.memories.len(), 1);
        let hit = &frame.memories[0];
        assert_eq!(hit.memory_id, anchor.raw());
        assert_eq!(hit.exchange.len(), 1);
        assert!(hit.exchange[0].matched);
        assert_eq!(hit.exchange[0].memory_id, anchor.raw());

        req.speaker = None;
        req.entity = Some([0; 16]);
        let before = embedder.calls.load(Ordering::Relaxed);
        assert!(matches!(
            fix.recall(req).await,
            Err(OpError::InvalidField { field, .. }) if field == "entity"
        ));
        assert_eq!(embedder.calls.load(Ordering::Relaxed), before);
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
fn recall_trace_reports_graph_only_candidates() {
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
            trace.assembly.graph_only,
            vec![graph_only],
            "the candidate only the graph walk surfaced must be named in the assembly",
        );
        let returned: Vec<u128> = frame.memories.iter().map(|m| m.memory_id).collect();
        assert_eq!(
            returned.first(),
            Some(&lexical_hit),
            "the seed scores above its single graph contribution; got {returned:?}",
        );
        assert_ne!(
            returned.first(),
            Some(&graph_only),
            "the graph-only candidate scores below its seed",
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
                    put_mention_and_citation(&txn, scope, None, &spelling, &citation).unwrap();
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
                .read_at(1)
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
                use brain_metadata::statement::StatementEligibility;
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
                            assert!(StatementEligibility::at(&row, scope, 1).is_some());
                        }
                        "foreign scope" => row.space_id_bytes = *SpaceId::new().0.as_bytes(),
                        "tombstoned" => row.tombstoned = 1,
                        _ => unreachable!(),
                    }
                }
                let mut invalidated = row.clone();
                invalidated.space_id_bytes = scope.space_id_bytes;
                invalidated.record_invalidated_at_unix_nanos = Some(2);
                assert!(StatementEligibility::at(&invalidated, scope, 0).is_none());
                assert!(StatementEligibility::at(&invalidated, scope, 1).is_some());
                assert!(StatementEligibility::at(&invalidated, scope, 2).is_none());
                assert_eq!(
                    StatementEligibility::at(&row, scope, 1).is_some_and(
                        |eligible| eligible.accepts_source(&source_row, memory, scope)
                    ),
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
                    put_mention_and_citation(&txn, scope, None, &spelling, &citation).unwrap();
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
                    ExactRecallInputs::new("planetarium", None, 0.0)
                        .read_at(1)
                        .with_statement_search(&index, &[], None),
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

use brain_core::{
    EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, NamespaceId, Polarity,
    PredicateId, SourceGroup, Statement, StatementId, StatementKind, StatementObject,
    StatementValue, SubjectRef, TombstoneReason, WriterChannel,
};
use brain_index::{
    LexicalError, LexicalQuery, LexicalRetriever, LexicalRetrieverConfig, LexicalScope, RankedItem,
};
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::{statement_create, statement_retract, SubjectPostingsMaintainer};
use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
use brain_metadata::{
    entity_mention_record, entity_put, DeclScope, MentionWrite, RowScope, StatementMaintainers,
    StatementWriteTransaction,
};
use brain_ops::handlers::recall::{RecallTxnContext, ResidentRecallStages};
use brain_ops::handlers::txn::{BufferedForget, TxnAuthority};
use brain_ops::subject_recall::SubjectRecallLimits;
use brain_ops::TxnStore;
use brain_protocol::envelope::request::ForgetMode;
use brain_protocol::{AnswerShapeWire, ResolvedCell, RetrieverNameWire, WantWire};
use std::collections::BTreeSet;

const NAME: &str = "Avery North";
const QUESTION: &str = "Which activities does Avery North enjoy?";
const CONCEPTS: [&str; 5] = ["support", "activities", "hobbies", "events", "outings"];

struct LexicalControl(Option<StatementId>);

impl LexicalRetriever for LexicalControl {
    fn retrieve(
        &self,
        _: NamespaceId,
        _: &[SpaceId],
        _: &LexicalQuery,
        scope: LexicalScope,
        _: &LexicalRetrieverConfig,
    ) -> Result<Vec<RankedItem>, LexicalError> {
        assert_eq!(scope, LexicalScope::StatementText);
        Ok(self
            .0
            .into_iter()
            .map(|id| RankedItem {
                id: brain_index::RankedItemId::Statement(id),
                rank: 1,
                score: 1.0,
                snippet: None,
            })
            .collect())
    }
}

fn limits(subjects: usize, window: usize) -> SubjectRecallLimits {
    SubjectRecallLimits::new(subjects, 32, 256, window, 128).unwrap()
}

fn keys() -> InMemoryEntityKeys {
    let mut keys = InMemoryEntityKeys::new([8; 32]);
    keys.admit_subject(FIXTURE_SUBJECT, [4; 32]);
    keys
}

struct Corpus {
    fixture: Fixture,
    maintainers: Arc<StatementMaintainers>,
    lexical_candidate: Option<StatementId>,
}

impl Corpus {
    fn new() -> Self {
        Self {
            fixture: Fixture::for_spaces(Arc::new(MockDispatcher), &["recall", "sibling"]),
            lexical_candidate: None,
            maintainers: Arc::new(StatementMaintainers::new(
                vec![Arc::new(SubjectPostingsMaintainer)],
                Vec::new(),
                0,
            )),
        }
    }

    fn seed(&self, text: &str, session: u64) -> MemoryId {
        self.seed_in(self.fixture.space, text, session)
    }

    fn seed_in(&self, space: SpaceId, text: &str, session: u64) -> MemoryId {
        self.fixture.published.seed_record(
            space,
            MemorySeed {
                text,
                kind: MemoryKind::Episodic,
                session: SessionId::from(session),
                vector: None,
                subject_keyed: false,
                file_text: true,
            },
        )
    }

    fn entity(
        &self,
        txn: &StatementWriteTransaction,
        scope: RowScope,
        name: &str,
        source: MemoryId,
    ) -> EntityId {
        let id = EntityId::new();
        entity_put(
            txn,
            &keys(),
            scope,
            id,
            EntityType::PERSON_ID,
            &MentionWrite::named(FIXTURE_SUBJECT, SessionId::from(42), source, 1, name),
        )
        .unwrap();
        id
    }

    fn scope(&self) -> RowScope {
        RowScope::new(self.fixture.published.namespace(), self.fixture.space)
    }

    fn predicate(txn: &StatementWriteTransaction, scope: RowScope) -> PredicateId {
        predicate_intern_or_get(
            txn,
            DeclScope::space("facts", scope.space_id_bytes),
            "interest",
            1,
            1,
        )
        .unwrap()
    }

    fn fact(
        &self,
        txn: &StatementWriteTransaction,
        subject: EntityId,
        predicate: PredicateId,
        source: MemoryId,
        object: &str,
    ) -> StatementId {
        let row = txn
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(source.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        let session = SessionId::from(row.session_id);
        let extracted_at = source.slot() + 1;
        let mut statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text(object.into())),
            Polarity::Affirmed,
            TrustTier::Asserted,
            WriterChannel::first_party(1),
            0.99,
            EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
                source,
                SourceGroup::from_group_id(1),
                0.99,
                extracted_at,
                ExtractorId::from(1),
            )]),
            ExtractorId::from(1),
            extracted_at,
            1,
        );
        statement.asserted_by = Some(FIXTURE_SUBJECT);
        let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
        statement_create(txn, scope, session, &statement, extracted_at).unwrap()
    }

    fn mention(
        &self,
        txn: &StatementWriteTransaction,
        subject: EntityId,
        source: MemoryId,
        session: u64,
        spelling: &str,
    ) {
        entity_mention_record(
            txn,
            &keys(),
            subject,
            &MentionWrite::named(
                FIXTURE_SUBJECT,
                SessionId::from(session),
                source,
                source.slot() + 1,
                spelling,
            ),
        )
        .unwrap();
    }

    async fn recall(
        &self,
        req: RecallRequest,
        limits: SubjectRecallLimits,
        txn: Option<RecallTxnContext>,
    ) -> Result<RecallResponseFrame, OpError> {
        self.recall_in(self.fixture.space, req, limits, txn).await
    }

    async fn recall_in(
        &self,
        space: SpaceId,
        mut req: RecallRequest,
        limits: SubjectRecallLimits,
        txn: Option<RecallTxnContext>,
    ) -> Result<RecallResponseFrame, OpError> {
        req.trace = true;
        let published = &self.fixture.published;
        let reader = published.read(space);
        let caller = published.caller(space, u32::MAX);
        let deadline = QueryDeadline::new(Instant::now() + Duration::from_secs(5), Arc::default());
        ResidentRecall::prepare(req, &caller, published.context_for(space))
            .await?
            .with_statement_search(Arc::new(LexicalControl(self.lexical_candidate)))
            .with_subject_recall(reader, Arc::new(keys()), limits, &deadline)?
            .execute_recorded(
                reader,
                deadline,
                txn,
                |_| Ok(keys()),
                &mut ResidentRecallStages::default(),
            )
    }
}

fn request(cue: &str, hint: &str) -> RecallRequest {
    RecallRequest {
        subject_name: hint.into(),
        ..recall_req(cue, 6)
    }
}

fn statement_sources(frame: &RecallResponseFrame) -> Vec<u128> {
    frame
        .memories
        .iter()
        .filter(|memory| {
            memory
                .contributing_retrievers
                .contains(&RetrieverNameWire::Statement)
                && !memory.matched_statements.is_empty()
        })
        .map(|memory| memory.memory_id)
        .collect()
}

fn statement_lanes(
    frame: &RecallResponseFrame,
) -> impl Iterator<Item = &brain_protocol::ops::memory::RecallTraceRetriever> {
    frame
        .trace
        .as_ref()
        .unwrap()
        .retrievers
        .iter()
        .filter(|lane| lane.name == RetrieverNameWire::Statement)
}

fn lane_sources(frame: &RecallResponseFrame) -> Vec<Vec<u128>> {
    statement_lanes(frame)
        .map(|lane| lane.candidates.iter().map(|hit| hit.item_id).collect())
        .collect()
}

async fn assert_lexical_only(corpus: &Corpus, cue: &str, hint: &str) {
    let actual = corpus
        .recall(request(cue, hint), limits(4, 64), None)
        .await
        .unwrap();
    let disabled = corpus
        .recall(request(cue, hint), limits(0, 64), None)
        .await
        .unwrap();
    let lanes: Vec<_> = statement_lanes(&actual).collect();
    assert_eq!(lanes.len(), 1, "only the lexical statement lane should run");
    let lexical = lanes[0];
    assert_eq!(lexical.status_detail, "limit=6");
    assert_eq!(lexical.candidate_count, 1);
    assert_eq!(lane_sources(&actual), lane_sources(&disabled));
}

#[test]
fn subject_lane_record_time_filters_before_source_dedup() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let source = corpus.seed("A quiet day.", 42);
        let db = redb::Database::open(corpus.fixture.paths.records()).unwrap();
        let txn = StatementWriteTransaction::begin(&db, Some(&corpus.maintainers)).unwrap();
        let predicate = Corpus::predicate(&txn, corpus.scope());
        let entity = corpus.entity(&txn, corpus.scope(), NAME, source);
        let earlier = corpus.fact(&txn, entity, predicate, source, "enjoy activities kayaking");
        corpus.fact(&txn, entity, predicate, source, "pottery");
        txn.commit().unwrap();

        let cutoff = corpus.fixture.created_at;
        let txn = StatementWriteTransaction::begin(&db, Some(&corpus.maintainers)).unwrap();
        statement_retract(&txn, earlier, TombstoneReason::Retract, cutoff + 1).unwrap();
        txn.commit().unwrap();
        drop(db);

        for (as_of, expected) in [
            (None, "pottery"),
            (Some(cutoff), "enjoy activities kayaking"),
        ] {
            let mut req = request(QUESTION, NAME);
            req.as_of_record_time_unix_nanos = as_of;
            let frame = corpus.recall(req, limits(4, 64), None).await.unwrap();
            assert_eq!(statement_sources(&frame), [source.raw()], "as of {as_of:?}");
            let hit = frame
                .memories
                .iter()
                .find(|hit| hit.memory_id == source.raw())
                .unwrap();
            assert_eq!(hit.matched_statements.len(), 1);
            assert!(hit.matched_statements[0].text.ends_with(expected));
        }
    });
}

#[test]
fn subject_recall_resolves_names() {
    run_in_glommio(|| async {
        let mut corpus = Corpus::new();
        let mut lexical_candidate = None;
        let sources: Vec<_> = (0..3).map(|_| corpus.seed("A day out.", 42)).collect();
        let db = redb::Database::open(corpus.fixture.paths.records()).unwrap();
        let txn = StatementWriteTransaction::begin(&db, Some(&corpus.maintainers)).unwrap();
        let predicate = Corpus::predicate(&txn, corpus.scope());
        for (name, source) in [NAME, "Blair Frost", "Casey Lane"]
            .into_iter()
            .zip(&sources)
        {
            let entity = corpus.entity(&txn, corpus.scope(), name, *source);
            corpus.mention(&txn, entity, *source, 42, "Pal");
            if name == NAME {
                corpus.mention(&txn, entity, *source, 42, "Northstar");
            }
            lexical_candidate = Some(corpus.fact(&txn, entity, predicate, *source, "activities"));
        }
        let unrelated = corpus.entity(&txn, corpus.scope(), "Robin Lake", sources[0]);
        for object in ["granite", "oak", "basalt"] {
            corpus.fact(&txn, unrelated, predicate, sources[0], object);
        }
        txn.commit().unwrap();
        drop(db);

        for hint in [NAME, "aVeRy nOrTh", "NORTHSTAR"] {
            let frame = corpus
                .recall(request(QUESTION, hint), limits(4, 64), None)
                .await
                .unwrap();
            assert_eq!(statement_sources(&frame), [sources[0].raw()]);
        }
        let full = corpus
            .recall(request(QUESTION, "pAL"), limits(3, 64), None)
            .await
            .unwrap();
        assert_eq!(
            statement_sources(&full)
                .into_iter()
                .collect::<BTreeSet<_>>(),
            sources.iter().map(|id| id.raw()).collect(),
        );
        let capped = corpus
            .recall(request(QUESTION, "Pal"), limits(2, 64), None)
            .await
            .unwrap();
        let capped = statement_sources(&capped);
        assert_eq!(capped.len(), 2);
        assert!(capped
            .iter()
            .all(|id| statement_sources(&full).contains(id)));
        let dedup = corpus
            .recall(
                request("Which activities does Avery North Pal enjoy?", ""),
                limits(4, 64),
                None,
            )
            .await
            .unwrap();
        assert_eq!(
            statement_sources(&dedup)
                .into_iter()
                .collect::<BTreeSet<_>>(),
            sources.iter().map(|id| id.raw()).collect(),
        );
        corpus.lexical_candidate = lexical_candidate;
        assert_lexical_only(&corpus, QUESTION, "Unindexed Person").await;
    });
}

fn activity_corpus() -> (Corpus, [u128; 2], u128, StatementId) {
    let corpus = Corpus::new();
    let targets = [
        corpus.seed("Blue skies.", 42),
        corpus.seed("Quiet afternoon.", 43),
    ];
    let newer: Vec<_> = (0..4)
        .map(|_| corpus.seed("A journal entry.", 42))
        .collect();
    let concepts: Vec<_> = CONCEPTS
        .iter()
        .map(|_| corpus.seed("A filing.", 42))
        .collect();
    let one_token = corpus.seed("A day away.", 42);
    for _ in 0..6 {
        corpus.seed(QUESTION, 42);
    }
    let db = redb::Database::open(corpus.fixture.paths.records()).unwrap();
    let txn = StatementWriteTransaction::begin(&db, Some(&corpus.maintainers)).unwrap();
    let predicate = Corpus::predicate(&txn, corpus.scope());
    let subject = corpus.entity(&txn, corpus.scope(), NAME, targets[0]);
    corpus.mention(&txn, subject, targets[1], 43, NAME);
    for (source, object) in targets
        .into_iter()
        .zip(["enjoy activities kayaking", "enjoy activities pottery"])
    {
        corpus.fact(&txn, subject, predicate, source, object);
    }
    for (source, object) in newer.into_iter().zip(["granite", "oak", "basalt", "cedar"]) {
        corpus.mention(&txn, subject, source, 42, NAME);
        corpus.fact(&txn, subject, predicate, source, object);
    }
    for (name, source) in CONCEPTS.into_iter().zip(concepts) {
        let entity = corpus.entity(&txn, corpus.scope(), name, source);
        corpus.fact(
            &txn,
            entity,
            predicate,
            source,
            "support activities hobbies events outings enjoy",
        );
    }
    let entity = corpus.entity(&txn, corpus.scope(), "Avery", one_token);
    let lexical_candidate = corpus.fact(
        &txn,
        entity,
        predicate,
        one_token,
        "support activities hobbies events outings enjoy",
    );
    txn.commit().unwrap();
    drop(db);
    (
        corpus,
        targets.map(MemoryId::raw),
        one_token.raw(),
        lexical_candidate,
    )
}

#[test]
fn subject_recall_explicit_cross_session() {
    run_in_glommio(|| async {
        let (corpus, targets, _, _) = activity_corpus();
        let frame = corpus
            .recall(request(QUESTION, NAME), limits(4, 64), None)
            .await
            .unwrap();
        for (target, session) in targets.into_iter().zip([42, 43]) {
            assert!(
                statement_sources(&frame).contains(&target),
                "missing relevant target {target}"
            );
            let hit = frame
                .memories
                .iter()
                .find(|hit| hit.memory_id == target)
                .unwrap();
            assert_eq!(hit.session_id, session);
            assert_eq!(hit.matched_statements[0].subject, NAME);
        }
        let passages = corpus
            .recall(request(QUESTION, NAME), limits(0, 64), None)
            .await
            .unwrap();
        assert_eq!(passages.memories.len(), 6);
        assert!(passages
            .memories
            .iter()
            .all(|hit| !targets.contains(&hit.memory_id)));
        let newest = corpus
            .recall(request(QUESTION, NAME), limits(4, 3), None)
            .await
            .unwrap();
        let newest = lane_sources(&newest).pop().unwrap();
        assert_eq!(newest.len(), 3);
        assert!(newest.iter().all(|id| !targets.contains(id)));
    });
}

fn long_cue(prefix: &str, name: &str) -> String {
    let filler = 32 - prefix.split_whitespace().count() - name.split_whitespace().count();
    let cue = format!("{prefix} {}{name}", "extra ".repeat(filler));
    assert_eq!(cue.split_whitespace().count(), 32);
    cue
}

#[test]
fn subject_recall_implicit_matches_explicit() {
    run_in_glommio(|| async {
        let (mut corpus, targets, one_token, lexical_candidate) = activity_corpus();
        let explicit = corpus
            .recall(request(QUESTION, NAME), limits(1, 64), None)
            .await
            .unwrap();
        let implicit = corpus
            .recall(request(QUESTION, ""), limits(1, 64), None)
            .await
            .unwrap();
        assert_eq!(lane_sources(&explicit), lane_sources(&implicit));
        assert!(targets
            .iter()
            .all(|id| statement_sources(&implicit).contains(id)));

        let late = long_cue("Which pastimes", "Avery");
        let frame = corpus
            .recall(request(&late, ""), limits(1, 64), None)
            .await
            .unwrap();
        assert_eq!(statement_sources(&frame), [one_token]);
        let early = CONCEPTS.join(" ");
        let late_full = long_cue(&format!("{early} enjoy"), NAME);
        let frame = corpus
            .recall(request(&late_full, ""), limits(1, 64), None)
            .await
            .unwrap();
        assert!(targets
            .iter()
            .all(|id| statement_sources(&frame).contains(id)));

        let proper = long_cue(&early, "Avery");
        let frame = corpus
            .recall(request(&proper, ""), limits(1, 64), None)
            .await
            .unwrap();
        assert_eq!(statement_sources(&frame), [one_token]);
        let tied = long_cue("Which Support Activities Hobbies Events Outings", "Avery");
        let frame = corpus
            .recall(request(&tied, ""), limits(1, 64), None)
            .await
            .unwrap();
        let support = corpus
            .recall(request(&tied, "support"), limits(1, 64), None)
            .await
            .unwrap();
        assert_eq!(statement_sources(&frame).len(), 1);
        assert_eq!(statement_sources(&frame), statement_sources(&support));
        assert_ne!(statement_sources(&frame), [one_token]);
        corpus.lexical_candidate = Some(lexical_candidate);
        assert_lexical_only(&corpus, "Which pastimes are common?", "").await;
    });
}

#[test]
fn subject_recall_preserves_scope_and_claim_addressing() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let survivor = corpus.seed("A private note.", 42);
        let rejected = corpus.seed("A different private note.", 43);
        let unrelated = corpus.seed("An unrelated private note.", 42);
        let published = &corpus.fixture.published;
        let sibling = published.space("sibling");
        let sibling_source = corpus.seed_in(sibling, "A sibling note.", 42);
        let sibling_paths = Fixture::paths_for(published, sibling);
        let db = redb::Database::open(sibling_paths.records()).unwrap();
        let txn = StatementWriteTransaction::begin(&db, Some(&corpus.maintainers)).unwrap();
        let sibling_scope = RowScope::new(published.namespace(), sibling);
        let sibling_subject = corpus.entity(&txn, sibling_scope, NAME, sibling_source);
        let sibling_predicate = Corpus::predicate(&txn, sibling_scope);
        for object in ["activities enjoy sailing", "fishing"] {
            corpus.fact(
                &txn,
                sibling_subject,
                sibling_predicate,
                sibling_source,
                object,
            );
        }
        txn.commit().unwrap();
        drop(db);

        let db = redb::Database::open(corpus.fixture.paths.records()).unwrap();
        let txn = StatementWriteTransaction::begin(&db, Some(&corpus.maintainers)).unwrap();
        let predicate = Corpus::predicate(&txn, corpus.scope());
        let subject = corpus.entity(&txn, corpus.scope(), NAME, survivor);
        corpus.mention(&txn, subject, rejected, 43, NAME);
        corpus.fact(&txn, subject, predicate, survivor, "activities gardening");
        corpus.fact(&txn, subject, predicate, survivor, "ceramics");
        corpus.fact(
            &txn,
            subject,
            predicate,
            rejected,
            "activities enjoy cycling",
        );
        let other = corpus.entity(&txn, corpus.scope(), "Blair Frost", unrelated);
        for object in ["activities painting", "crafts", "music"] {
            corpus.fact(&txn, other, predicate, unrelated, object);
        }

        let created = corpus.fixture.created_at;
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            for (id, session, kind, salience, record_time, event_time) in [
                (
                    survivor,
                    42,
                    MemoryKind::Episodic,
                    0.9,
                    created - 2,
                    created,
                ),
                (
                    rejected,
                    43,
                    MemoryKind::Semantic,
                    0.1,
                    created,
                    created - 3,
                ),
            ] {
                let key = id.to_be_bytes();
                let original = memories.get(key).unwrap().unwrap().value();
                let row = MemoryMetadata::new_active(
                    id,
                    published.namespace(),
                    corpus.fixture.space,
                    SessionId::from(session),
                    original.slot_id,
                    original.slot_version,
                    None,
                    TrustTier::Observed,
                    kind,
                    original.embedding_model_fp,
                    salience,
                    original.text_size,
                    record_time,
                )
                .with_occurred_at(Some(event_time));
                memories.insert(key, &row).unwrap();
            }
        }
        txn.commit().unwrap();
        drop(db);

        let frame = corpus
            .recall(request(QUESTION, NAME), limits(4, 64), None)
            .await
            .unwrap();
        assert_eq!(lane_sources(&frame)[1], [rejected.raw(), survivor.raw()]);
        let sibling_frame = corpus
            .recall_in(sibling, request(QUESTION, NAME), limits(4, 64), None)
            .await
            .unwrap();
        assert_eq!(statement_sources(&sibling_frame), [sibling_source.raw()]);
        for (filter, req) in [
            (
                "session",
                RecallRequest {
                    session_filter: Some(vec![42]),
                    ..request(QUESTION, NAME)
                },
            ),
            (
                "kind",
                RecallRequest {
                    kinds: vec![MemoryKindWire::Episodic],
                    ..request(QUESTION, NAME)
                },
            ),
            (
                "age",
                RecallRequest {
                    age_bound_unix_nanos: Some(created - 1),
                    ..request(QUESTION, NAME)
                },
            ),
            (
                "salience",
                RecallRequest {
                    salience_floor: 0.5,
                    ..request(QUESTION, NAME)
                },
            ),
            (
                "as-of",
                RecallRequest {
                    as_of_record_time_unix_nanos: Some(created - 1),
                    ..request(QUESTION, NAME)
                },
            ),
        ] {
            let frame = corpus.recall(req, limits(4, 64), None).await.unwrap();
            assert_eq!(statement_sources(&frame), [survivor.raw()], "{filter}");
            assert!(
                frame.memories.iter().all(|hit| {
                    hit.memory_id != rejected.raw() && hit.memory_id != sibling_source.raw()
                }),
                "{filter}"
            );
        }

        let space = corpus.fixture.space;
        let authority = TxnAuthority::new(
            published.read(space).identity(),
            published.namespace(),
            space,
            "recall".into(),
            None,
            TrustTier::Asserted,
            [7; 16],
        )
        .unwrap();
        let store = Arc::new(TxnStore::new());
        let txn_id = [4; 16];
        store.begin_scoped(txn_id, 30, authority.clone()).unwrap();
        store
            .with_scoped_buffer(txn_id, &authority, |buffer| {
                let forget = BufferedForget {
                    memory_id: rejected,
                    mode: ForgetMode::Soft,
                    request_id: [5; 16],
                    request_hash: [6; 32],
                    created_at_unix_nanos: created,
                    space_id: space,
                };
                let response = buffer.record_forget(
                    forget,
                    brain_planner::ForgetOutcome::Tombstoned,
                    0,
                    None,
                    brain_metadata::cascade::ForgetGrace::DEFAULT,
                );
                assert!(!response.was_already_forgotten);
                Ok(())
            })
            .unwrap();
        let frame = corpus
            .recall(
                RecallRequest {
                    txn_id: Some(txn_id),
                    ..request(QUESTION, NAME)
                },
                limits(4, 64),
                Some(RecallTxnContext::new(txn_id, authority, store)),
            )
            .await
            .unwrap();
        assert_eq!(statement_sources(&frame), [survivor.raw()]);
        assert!(frame
            .memories
            .iter()
            .all(|hit| hit.memory_id != rejected.raw()));

        let result = corpus
            .recall(
                RecallRequest {
                    want: Some(WantWire::Set),
                    ..request(QUESTION, NAME)
                },
                limits(4, 64),
                None,
            )
            .await;
        assert!(
            matches!(&result, Err(OpError::InvalidRequest(message)) if message.contains("resolved_cell")),
            "{result:?}"
        );

        let address = |hint| RecallRequest {
            max_results: 2,
            want: Some(WantWire::Set),
            resolved_cell: Some(ResolvedCell {
                subject: subject.to_bytes(),
                predicate: "facts:interest".into(),
            }),
            ..request("activities", hint)
        };
        let control = corpus
            .recall(address(""), limits(4, 64), None)
            .await
            .unwrap();
        let hinted = corpus
            .recall(address("Blair Frost"), limits(4, 64), None)
            .await
            .unwrap();
        assert_eq!(control.shape, AnswerShapeWire::Set);
        assert_eq!(control.cell, address("").resolved_cell);
        assert_eq!(control.claims.len(), 2);
        assert!(!control.claims_next_cursor.is_empty());
        assert_eq!(lane_sources(&hinted).len(), 2);
        assert_eq!(hinted.cell, control.cell);
        assert_eq!(hinted.shape, control.shape);
        assert_eq!(hinted.shape_disposition, control.shape_disposition);
        assert_eq!(hinted.claims, control.claims);
        assert_eq!(hinted.claims_next_cursor, control.claims_next_cursor);
    });
}

#[test]
fn memories_recall_row_snapshot_through_recall() {
    use brain_planner::executor::{ExactRecallInputs, HitRowSource};
    use brain_planner::query::{
        AnnTopK, BoundQuery, Fuse, Hydrate, Limit, LogicalPlan, PhysicalPlan, QueryScope,
        RowPredicateSummary, SpacePlanContext, TxnOverlay, EXACT_RECALL_BUDGET,
    };
    use brain_planner::PlannerConfig;
    use std::cell::RefCell;

    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let published = &corpus.fixture.published;
        let space = corpus.fixture.space;
        let namespace = published.namespace();
        let model = MockDispatcher.fingerprint();
        let cue = "planetarium telescope";
        let mut vector = [0.0; VECTOR_DIM];
        vector[0] = 1.0;
        let committed = published.seed_record_with_model(
            space,
            MemorySeed {
                text: cue,
                kind: MemoryKind::Episodic,
                session: SessionId::from(42),
                vector: Some(&vector),
                subject_keyed: false,
                file_text: true,
            },
            model,
        );
        let pending = MemoryId::pack(namespace.raw(), 1000, 1);
        let row = MemoryMetadata::new_active(
            pending,
            namespace,
            space,
            SessionId::from(42),
            1000,
            1,
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            model,
            0.5,
            0,
            1,
        );
        let resident = published.read(space);
        let deadline = Instant::now() + Duration::from_secs(5);
        let bound = BoundQuery::new(
            QueryScope::from_authorized(resident.identity()),
            Some(cue),
            Some(VECTOR_DIM),
            RowPredicateSummary::Unfiltered,
            2,
            deadline,
        )
        .unwrap();
        let ann = LogicalPlan::AnnTopK(AnnTopK::new(&bound, VECTOR_DIM, 2).unwrap());
        let fused = LogicalPlan::Fuse(Fuse::new(vec![ann]).unwrap());
        let ranked = LogicalPlan::TxnOverlay(TxnOverlay::new(fused).unwrap());
        let limited = LogicalPlan::Limit(Limit::new(ranked, 2).unwrap());
        let logical = LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap());
        let stats = resident.stats_for(cue, |_| Ok(keys())).unwrap();
        let config = PlannerConfig::default();
        let context = SpacePlanContext::new(&config, stats, EXACT_RECALL_BUDGET);
        let plan =
            PhysicalPlan::lower_exact_recall_planned(&bound, &logical, None, &context).unwrap();

        let calls = RefCell::new(Vec::new());
        let project = |_: &redb::ReadTransaction, row: &MemoryMetadata, _: Option<&str>, source| {
            calls.borrow_mut().push((row.memory_id(), source));
            Ok(())
        };
        let mut inputs = ExactRecallInputs::new(cue, Some((model, &vector)), 0.0)
            .read_at(100)
            .with_hit_row_projector(&project);
        inputs
            .overlay_encode(row, cue.to_owned(), vector, Vec::new(), None)
            .unwrap();
        let (hits, _) = resident
            .execute_exact_recall(
                plan.plan(),
                QueryDeadline::new(deadline, Arc::default()),
                inputs,
                |_| true,
                |_| Ok(keys()),
                false,
            )
            .unwrap()
            .into_parts();

        let ids: Vec<_> = hits
            .into_iter()
            .map(|hit| hit.into_parts().0.memory_id())
            .collect();
        assert_eq!(ids.len(), 2);
        assert_eq!(
            ids.iter().copied().collect::<BTreeSet<_>>(),
            BTreeSet::from([committed, pending])
        );
        let sources = [
            (committed, HitRowSource::Committed),
            (pending, HitRowSource::Pending),
        ];
        let expected: Vec<_> = ids
            .into_iter()
            .map(|id| {
                sources
                    .into_iter()
                    .find(|(source_id, _)| *source_id == id)
                    .unwrap()
            })
            .collect();
        assert_eq!(calls.into_inner(), expected);
    });
}

#[test]
fn memories_recall_eligibility_precedes_top_k_pipeline() {
    use brain_index::RankedItemId;
    use brain_planner::executor::{ExactRecallInputs, QueryExecutionError, QueryInterrupted};
    use brain_planner::query::{
        AnnTopK, BoundQuery, Fuse, Hydrate, LexicalTopK, Limit, LogicalPlan, PhysicalPlan,
        QueryScope, RowPredicateSummary, SpacePlanContext, TxnOverlay, EXACT_RECALL_BUDGET,
    };
    use brain_planner::retrieval::router::Retriever;
    use brain_planner::PlannerConfig;
    use brain_storage::SpaceIdentity;
    use std::sync::atomic::AtomicBool;

    run_in_glommio(|| async {
        for size in [10, 15] {
            let corpus = Corpus::new();
            let published = &corpus.fixture.published;
            let space = corpus.fixture.space;
            let namespace = published.namespace();
            let model = MockDispatcher.fingerprint();
            let cue = "planetarium telescope";
            let mut nearest = [0.0; VECTOR_DIM];
            nearest[0] = 1.0;
            let mut farther = nearest;
            farther[1] = 1.0;

            let seed = |text, vector, model| {
                published.seed_record_with_model(
                    space,
                    MemorySeed {
                        text,
                        kind: MemoryKind::Episodic,
                        session: SessionId::from(42),
                        vector: Some(vector),
                        subject_keyed: false,
                        file_text: true,
                    },
                    model,
                )
            };
            let rejected = seed(cue, &nearest, model);
            let committed = seed("planetarium", &farther, model);
            let vector_only = seed("unrelated", &nearest, model);
            seed("unrelated", &nearest, model);
            // Four committed and four overlay rows share the query's model.
            for _ in 8..size {
                seed("unrelated", &nearest, [0xCD; 16]);
            }

            let db = redb::Database::open(corpus.fixture.paths.records()).unwrap();
            let txn = StatementWriteTransaction::begin(&db, Some(&corpus.maintainers)).unwrap();
            let scope = corpus.scope();
            let subject = corpus.entity(&txn, scope, NAME, committed);
            let statement = corpus.fact(
                &txn,
                subject,
                Corpus::predicate(&txn, scope),
                rejected,
                "visiting the planetarium",
            );
            txn.commit().unwrap();
            drop(db);

            let index = LexicalControl(Some(statement));
            let resident = published.read(space);
            let generation = resident.identity();
            let foreign = SpaceIdentity::new(
                generation.namespace(),
                space,
                published
                    .read(published.space("sibling"))
                    .identity()
                    .generation(),
            )
            .unwrap();
            assert_ne!(generation, foreign);
            let deadline = Instant::now() + Duration::from_secs(5);
            let bound = BoundQuery::new(
                QueryScope::from_authorized(generation),
                Some(cue),
                Some(VECTOR_DIM),
                RowPredicateSummary::Unfiltered,
                1,
                deadline,
            )
            .unwrap();
            let fused = LogicalPlan::Fuse(
                Fuse::new(vec![
                    LogicalPlan::AnnTopK(AnnTopK::new(&bound, VECTOR_DIM, 1).unwrap()),
                    LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, 1).unwrap()),
                ])
                .unwrap(),
            );
            let ranked = LogicalPlan::TxnOverlay(TxnOverlay::new(fused).unwrap());
            let limited = LogicalPlan::Limit(Limit::new(ranked, 1).unwrap());
            let logical = LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap());
            let stats = resident.stats_for(cue, |_| Ok(keys())).unwrap();
            let config = PlannerConfig::default();
            let context = SpacePlanContext::new(&config, stats, EXACT_RECALL_BUDGET);
            let plan =
                PhysicalPlan::lower_exact_recall_planned(&bound, &logical, None, &context).unwrap();

            let overlay = MemoryId::pack(namespace.raw(), 1000, 1);
            let inputs = || {
                let mut inputs = ExactRecallInputs::new(cue, Some((model, &nearest)), 0.0)
                    .read_at(100)
                    .with_statement_search(&index, &[], None);
                for slot in 1000..1004 {
                    let id = MemoryId::pack(namespace.raw(), slot, 1);
                    let row = MemoryMetadata::new_active(
                        id,
                        namespace,
                        space,
                        SessionId::from(42),
                        slot,
                        1,
                        None,
                        TrustTier::Observed,
                        MemoryKind::Episodic,
                        model,
                        0.5,
                        0,
                        1,
                    );
                    let vector = if id == overlay { farther } else { nearest };
                    inputs
                        .overlay_encode(row, String::new(), vector, Vec::new(), None)
                        .unwrap();
                }
                inputs
            };
            let execute = |inputs, cancelled| {
                resident.execute_exact_recall(
                    plan.plan(),
                    QueryDeadline::new(deadline, Arc::new(AtomicBool::new(cancelled))),
                    inputs,
                    |_| true,
                    |_| Ok(keys()),
                    true,
                )
            };

            let (hits, control) = execute(inputs(), false).unwrap().into_parts();
            assert_eq!(hits.len(), 1);
            assert_eq!(
                hits.into_iter().next().unwrap().into_parts().0.memory_id(),
                rejected
            );
            let control = control.unwrap();
            let (_, statement_lane) = control.statement_lanes().next().unwrap();
            assert_eq!(statement_lane.rows_visited(), 1);
            assert!(!statement_lane.candidates().is_empty());

            let visits = AtomicUsize::new(0);
            let eligible = |txn: &redb::ReadTransaction, row: &MemoryMetadata| {
                visits.fetch_add(1, Ordering::Relaxed);
                let rows = txn.open_table(MEMORIES_TABLE).unwrap();
                let id = row.memory_id();
                assert_eq!(
                    rows.get(id.to_be_bytes()).unwrap().is_some(),
                    id.slot() < 1000
                );
                Ok(id == committed || id == overlay)
            };
            let (hits, metrics) = execute(inputs().with_eligibility(generation, &eligible), false)
                .unwrap()
                .into_parts();
            assert_eq!(hits.len(), 1);
            assert_eq!(
                hits.into_iter().next().unwrap().into_parts().0.memory_id(),
                committed
            );
            let metrics = metrics.unwrap();
            assert_eq!(metrics.lanes().count(), 3);
            for (retriever, lane) in metrics.lanes() {
                let candidates: BTreeSet<_> = lane
                    .candidates()
                    .iter()
                    .map(|item| {
                        let RankedItemId::Memory(id) = item.id else {
                            panic!("unexpected {retriever:?} candidate {:?}", item.id);
                        };
                        id
                    })
                    .collect();
                match retriever {
                    Retriever::Semantic => {
                        assert_eq!(candidates, BTreeSet::from([committed, overlay]));
                        assert_eq!(lane.rows_visited(), size);
                        assert_eq!(lane.predicate_evaluations(), 8);
                        assert_eq!(lane.predicate_rejections(), 6);
                        assert_eq!(lane.rows_scored(), 2);
                        assert_eq!(lane.frame_decodes(), 1);
                    }
                    Retriever::Lexical => {
                        assert_eq!(candidates, BTreeSet::from([committed]));
                        assert_eq!(lane.posting_entries(), 3);
                        assert_eq!(lane.predicate_evaluations(), 3);
                        assert_eq!(lane.predicate_rejections(), 2);
                    }
                    Retriever::Statement => {
                        assert!(candidates.is_empty());
                        assert_eq!(lane.rows_visited(), 1);
                    }
                    other => panic!("unexpected {other:?} lane"),
                }
            }

            let before_refusals = visits.load(Ordering::Relaxed);
            assert!(matches!(
                execute(inputs().with_eligibility(foreign, &eligible), false),
                Err(QueryExecutionError::ScopeMismatch)
            ));
            assert!(matches!(
                execute(inputs().with_eligibility(generation, &eligible), true),
                Err(QueryExecutionError::Interrupted(
                    QueryInterrupted::Cancelled
                ))
            ));
            assert_eq!(visits.load(Ordering::Relaxed), before_refusals);
            let refuse = |_: &redb::ReadTransaction, row: &MemoryMetadata| {
                let id = row.memory_id();
                if id == vector_only {
                    return Err(QueryExecutionError::InvalidRecallPlan);
                }
                Ok(id == committed || id == overlay)
            };
            assert!(matches!(
                execute(inputs().with_eligibility(generation, &refuse), false),
                Err(QueryExecutionError::InvalidRecallPlan)
            ));
        }
    });
}
