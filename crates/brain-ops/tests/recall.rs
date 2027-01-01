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

use std::collections::BTreeSet;
use std::num::NonZeroU64;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_core::bounds::SlotStoreBounds;
use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts, SourceIdentity};
use brain_core::time::{TimePoint, TimePrecision};
use brain_core::{
    ClaimModality, EntityId, EntityType, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId,
    MemoryKind, NamespaceId, Polarity, PredicateId, SessionId, SourceGroup, SpaceId, Statement,
    StatementId, StatementKind, StatementObject, StatementValue, SubjectRef, TombstoneReason,
    TrustTier, WriterChannel,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{
    LexicalError, LexicalGenerationIdentity, LexicalQuery, LexicalRetriever,
    LexicalRetrieverConfig, LexicalScope, PinnedStatementTail, RankedItem, RankedItemId,
    SpaceAddress,
};
use brain_metadata::recovery::memory::seal_encode_source_context;
use brain_metadata::schema::predicate::{
    predicate_intern, predicate_intern_open, ObjectConstraint,
};
use brain_metadata::statement::{resolve::currency_byte, statement_retract, statement_supersede};
use brain_metadata::tables::entity_class::ClassTagWriter;
use brain_metadata::tables::entity_type::{intern_open_class_type, OpenClassName};
use brain_metadata::{
    entity_mention_record, entity_put, predicate_lookup_by_qname,
    tables::memory::{flags, MemoryMetadata, MemorySubject, MemoryVersion, MEMORIES_TABLE},
    DeclScope, MentionWrite, RowScope, SpacePlacements, StatementWriteTransaction,
};
use brain_ops::handlers::limits::RECALL_CUE_MAX_BYTES;
use brain_ops::handlers::recall::{RecallTxnContext, ResidentRecall};
use brain_ops::handlers::txn::{BufferedForget, TxnAuthority};
use brain_ops::test_support::run_in_glommio;
use brain_ops::{OpError, TxnStore};
use brain_planner::executor::statement_lanes::{
    StatementLane, StatementScoreQuery, StatementScorer,
};
use brain_planner::executor::{
    QueryDeadline, QueryExecutionError, ResidentSpaceVectors, VectorAccessCosts,
};
use brain_protocol::envelope::request::{ForgetMode, MemoryKindWire, RecallRequest};
use brain_protocol::envelope::response::RecallResponseFrame;
use brain_protocol::ops::memory::{
    CheckedAnswerWire, CheckedStopWire, ClaimCurrencyWire, ClaimKindWire, ClaimSourceWire,
    ClaimValueWire, MemberEvidenceWire, MemberRoleWire, RankedItemKindWire, RecallTraceDropReason,
    RecallTraceDroppedId, RecallTraceGap, RelationClassWire, SetReadingKindWire, SetTruncationWire,
};
use brain_protocol::ops::memory::{
    MultihopRecallTrace, RecallDegradedWire, RecallTraceAdmission, RecallTraceLane,
    RecallTraceRefusal, RecallTraceSlot, RecallTraceSlotResolution, RecallTraceStatementBucket,
    RecallTraceStop, RecallTraceWork, TraceEvidenceId,
};
use brain_protocol::{AnswerShapeWire, ResolvedCell, RetrieverNameWire, WantWire};
use brain_storage::SpaceGenerationPaths;
use published_space::{MemorySeed, PublishedSpace};
use redb::ReadableTable;

struct MockDispatcher;

impl MockDispatcher {
    fn vector(text: &str) -> [f32; VECTOR_DIM] {
        let mut vector = [0.0f32; VECTOR_DIM];
        for (index, byte) in text.as_bytes().iter().enumerate() {
            vector[index % VECTOR_DIM] += f32::from(*byte) / 255.0;
        }
        vector
    }
}

impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok(Self::vector(text)) })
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
    ingested_at: u64,
}

fn source_instant(nanos: u64) -> CreatedAt {
    CreatedAt::new(
        TimePoint::Instant(i128::from(nanos)),
        TimePrecision::Nanos,
        None,
    )
    .unwrap()
}

impl Fixture {
    fn new(embedder: Arc<dyn Dispatcher>) -> Self {
        Self::for_spaces(embedder, &["recall"])
    }

    fn for_spaces(embedder: Arc<dyn Dispatcher>, spaces: &[&str]) -> Self {
        let published = PublishedSpace::for_reasoning(embedder, spaces);
        let space = published.space(spaces[0]);
        let paths = Self::paths_for(&published, space);
        let ingested_at = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos()
            .try_into()
            .unwrap();
        Self {
            published,
            space,
            paths,
            ingested_at,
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
        self.seed_with_created_at(text, None).await
    }

    async fn seed_with_created_at(&self, text: &str, created_at: Option<CreatedAt>) -> u128 {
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
        // Freshly ingested rows start at their initial salience.
        let db = redb::Database::open(self.paths.records()).unwrap();
        let txn = self.graph_txn(&db, self.space);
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
                self.ingested_at,
            );
            let row = self.with_created_at(row, created_at);
            if let Some(said_at) = brain_metadata::tables::memory::SaidAtKey::of(&row) {
                said_at.put(&txn).unwrap();
            }
            MemoryVersion::write_head(&txn, &mut memories, &row).unwrap();
        }
        self.publish(txn, self.space);
        id.raw()
    }

    /// A records transaction whose graph and memory edits publish together
    /// as one WAL member of `space` at the next WAL position; reads see only
    /// published versions.
    fn graph_txn(&self, db: &redb::Database, space: SpaceId) -> StatementWriteTransaction {
        let txn = StatementWriteTransaction::begin(db, None).unwrap();
        txn.begin_fixture_graph(RowScope::new(self.published.namespace(), space));
        txn
    }

    /// Publish `txn`'s edits under the generation's keys, recorded at the
    /// fixture's ingest time.
    fn publish(&self, txn: StatementWriteTransaction, space: SpaceId) {
        self.publish_at(txn, space, self.ingested_at);
    }

    /// Publish `txn`'s edits under the generation's keys, recorded at `at`.
    fn publish_at(&self, txn: StatementWriteTransaction, space: SpaceId, at: u64) {
        txn.commit_fixture_graph(
            RowScope::new(self.published.namespace(), space),
            at,
            self.published.read_keys(space).as_ref(),
        );
    }

    fn with_created_at(
        &self,
        row: MemoryMetadata,
        created_at: Option<CreatedAt>,
    ) -> MemoryMetadata {
        let source_context = created_at.map(|time| {
            SourceContext::new(
                SourceContextParts {
                    created_at: Some(time),
                    creator: None,
                    submitter: None,
                    audience: Vec::new(),
                    source: None,
                    attachments: Vec::new(),
                    lang: None,
                    region: None,
                    segments: Vec::new(),
                },
                "",
            )
            .unwrap()
        });
        let sealed = seal_encode_source_context(
            Some(self.published.read_keys(self.space).as_ref()),
            RowScope::new(self.published.namespace(), self.space),
            row.memory_id(),
            row.subject()
                .map(|subject| MemorySubject::new(subject).unwrap()),
            source_context.as_ref(),
        )
        .unwrap();
        row.with_sealed_source_context(sealed)
            .with_said_at(source_context.as_ref())
    }

    async fn recall(&self, request: RecallRequest) -> Result<RecallResponseFrame, OpError> {
        let caller = self.published.caller(self.space, u32::MAX);
        let ctx = self.published.context_for(self.space);
        let query = ResidentRecall::prepare(request, &caller, ctx)
            .await?
            .with_occurrence_names(self.published.read_keys(self.space).clone());
        let frame = query.execute(
            self.published.read(self.space),
            QueryDeadline::new(Instant::now() + Duration::from_secs(5), Arc::default()),
            None,
            self.published.payload_key_loader(self.space),
        );
        if let Ok(frame) = &frame {
            assert_evidence_rule(frame);
        }
        frame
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
        event_operator: None,
        time_window: None,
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
        assert_eq!(
            embedder.calls.load(Ordering::Relaxed),
            1,
            "an accepted text cue is embedded once for the semantic lane"
        );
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
fn a_served_recall_counts_once_with_its_outcome_and_latency() {
    run_in_glommio(|| async {
        let fix = build_fixture();
        fix.seed("alpha").await;
        fix.seed("beta").await;
        let metrics = &fix.published.context_for(fix.space).query_metrics;
        let before = metrics.snapshot();

        let frame = fix.recall(recall_req("alpha", 2)).await.unwrap();
        let outcome = match frame.memories.len() {
            0 => brain_ops::QueryOutcome::None,
            1 => brain_ops::QueryOutcome::Single,
            _ => brain_ops::QueryOutcome::Many,
        };

        let after = metrics.snapshot();
        assert_eq!(after.total, before.total + 1);
        assert_eq!(after.latency_ms.count, before.latency_ms.count + 1);
        assert_eq!(after.fusion_k.count, before.fusion_k.count + 1);
        for (index, (was, is)) in before
            .outcome_total
            .iter()
            .zip(&after.outcome_total)
            .enumerate()
        {
            let expected = was + u64::from(index == outcome as usize);
            assert_eq!(*is, expected, "outcome {index}");
        }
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
        // `similarity_score` is the semantic retriever's raw cosine.
        // `confidence` is the hit's relevance judged against the space's own
        // statistics; a space with no answered questions measured nothing,
        // so the hit is returned as ranked with confidence 0. The unbounded
        // RRF rank-fusion sum is a separate diagnostic (`fused_score`).
        assert!(top.similarity_score > 0.0, "similarity_score populated");
        assert_eq!(top.confidence, 0.0, "an unjudged hit has confidence 0");
        assert!(top.edges.is_none());
        assert_eq!(top.created_at, None);
        assert_eq!(top.promoted_assertion, None);
    })
}

#[test]
fn recall_echoes_stored_created_at() {
    run_in_glommio(|| async {
        let fix = build_fixture();

        let source_nanos = 1_577_836_800_000_000_000;
        let created_at = source_instant(source_nanos);
        let expected_created_at = (&created_at).into();

        fix.seed_with_created_at("moved to berlin", Some(created_at))
            .await;

        let frame = fix.recall(recall_req("moved to berlin", 1)).await.unwrap();
        assert_eq!(frame.memories.len(), 1);
        let hit = &frame.memories[0];
        assert_eq!(
            hit.created_at,
            Some(expected_created_at),
            "stored source time must survive the RECALL read"
        );
        assert_eq!(hit.promoted_assertion, None);
        assert_ne!(
            hit.ingested_at, source_nanos,
            "ingestion time is independent of the source timestamp"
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
    use brain_metadata::recovery::memory::seal_encode_payloads;
    use brain_metadata::{LexicalIndexing, RowScope, SubjectDataKeys};
    use brain_planner::executor::ProcessLexicalAnalyzer;
    use brain_storage::wal::{EncodePayload, SpaceEncodePayload};

    run_in_glommio(|| async {
        let embedder = Arc::new(CountingDispatcher::default());
        let fix = Fixture::new(embedder.clone());
        let namespace = fix.published.namespace();
        let scope = RowScope::new(namespace, fix.space);
        let anchor = MemoryId::pack(namespace.raw(), 1, 1);
        let neighbour = MemoryId::pack(namespace.raw(), 2, 1);
        let keys: &dyn SubjectDataKeys = fix.published.read_keys(fix.space).as_ref();
        let (pin, placement) = fix.published.pin_for_fixture_write(fix.space);
        let (db, pin) = pin
            .open_clean_pinned(NonZeroUsize::new(1024 * 1024).unwrap())
            .unwrap();
        let lexical = LexicalIndexing::new(&ProcessLexicalAnalyzer, keys);
        for slot in 1_u64..=10 {
            let (text, speaker, session) = match slot {
                1 => ("exchange anchor", Some("ada"), SessionId::from(42)),
                2 => ("exchange reply", Some("grace"), SessionId::from(42)),
                _ => ("background memory", None, SessionId::default()),
            };
            let id = MemoryId::pack(namespace.raw(), slot, 1);
            let request_id = RequestId::from(u128::from(slot).to_be_bytes());
            let vector = MockDispatcher.embed(text).await.unwrap();
            let sealed = seal_encode_payloads(Some(keys), scope, id, None, text, &vector).unwrap();
            let record = SpaceEncodePayload::new(
                pin.identity(),
                request_id,
                EncodePayload {
                    sealed_source_context: seal_encode_source_context(
                        Some(keys),
                        scope,
                        id,
                        None,
                        speaker
                            .map(|name| {
                                SourceContext::new(
                                    SourceContextParts {
                                        created_at: None,
                                        creator: Some(SourceIdentity::new(name.into()).unwrap()),
                                        submitter: None,
                                        audience: Vec::new(),
                                        source: None,
                                        attachments: Vec::new(),
                                        lang: None,
                                        region: None,
                                        segments: Vec::new(),
                                    },
                                    text,
                                )
                                .unwrap()
                            })
                            .as_ref(),
                    )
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
                    content_hash: None,
                    created_at_unix_nanos: fix.ingested_at + slot,
                    subject: None,
                    tier: TrustTier::Observed as u8,
                },
            )
            .unwrap();
            pin.commit_space_encode_indexed(
                &db,
                namespace,
                placement,
                brain_metadata::test_support::next_wal_position(&db, scope),
                &record,
                keys,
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
        let rows = [
            (fix.seed("delta").await, "delta"),
            (fix.seed("epsilon").await, "epsilon"),
            (fix.seed("zeta").await, "zeta"),
        ];
        let records = redb::Database::open(fix.paths.records()).unwrap();
        let txn = records.begin_write().unwrap();
        let indexer = brain_metadata::LexicalIndexing::new(
            &brain_planner::executor::ProcessLexicalAnalyzer,
            fix.published.read_keys(fix.space).as_ref(),
        );
        for (id, text) in rows {
            let id = MemoryId::from_raw(id);
            indexer
                .file(
                    &txn,
                    fix.published.namespace().raw(),
                    fix.space,
                    id,
                    text,
                    None,
                )
                .unwrap();
        }
        txn.commit().unwrap();
        drop(records);

        let mut req = recall_req("delta", 5);
        req.trace = true;
        let frame = fix.recall(req).await.unwrap();

        let trace = frame
            .trace
            .expect("trace=true must populate the frame trace");
        assert!(!trace.embed.semantic_unavailable, "{:?}", trace.embed);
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
            "full-detail trace must carry per-lane candidates: {:?}",
            trace.retrievers,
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
    let graph_only = fix.seed("weaving kiln neighbour").await;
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
fn recall_trace_refuses_untyped_graph_candidates() {
    run_in_glommio(|| async {
        let (fix, graph_only, lexical_hit) = graph_fixture().await;
        let mut req = recall_req("beta", 5);
        req.include_graph = true;
        req.trace = true;
        let frame = fix.recall(req).await.unwrap();

        let trace = frame
            .trace
            .expect("trace=true must populate the frame trace");
        // Graph reach walks occurrence postings and witnessed entity hops; an
        // untyped memory-to-memory edge is never a path, so it admits nothing.
        assert!(trace.assembly.graph_only.is_empty());
        assert!(!trace
            .diagnostics
            .multihop
            .as_ref()
            .unwrap()
            .dispositions
            .iter()
            .flat_map(|section| &section.rows)
            .any(|decision| decision.lane == RecallTraceLane::OccurrenceWalk
                && decision.admission == RecallTraceAdmission::Admitted));
        let returned: Vec<u128> = frame.memories.iter().map(|m| m.memory_id).collect();
        assert!(returned.contains(&lexical_hit));
        assert!(!returned.contains(&graph_only));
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

const NAME: &str = "Avery North";
const RELATION: &str = "interest";
const QUESTION: &str = "Avery North interest";
const PASSAGE: &str = "An interest appears in the journal.";

struct Corpus(Fixture);

impl Corpus {
    fn new() -> Self {
        Self(Fixture::for_spaces(
            Arc::new(LexicalOnlyDispatcher),
            &["recall", "sibling"],
        ))
    }

    fn seed(&self, text: &str, session: u64) -> MemoryId {
        self.seed_in(self.0.space, text, session)
    }

    fn seed_in(&self, space: SpaceId, text: &str, session: u64) -> MemoryId {
        self.0.published.seed_record(
            space,
            MemorySeed {
                text,
                kind: MemoryKind::Episodic,
                session: SessionId::from(session),
                vector: None,
                subject_keyed: true,
                file_text: true,
            },
        )
    }

    fn scope(&self, space: SpaceId) -> RowScope {
        RowScope::new(self.0.published.namespace(), space)
    }

    fn entity(
        &self,
        txn: &StatementWriteTransaction,
        space: SpaceId,
        name: &str,
        source: MemoryId,
    ) -> EntityId {
        brain_metadata::test_support::fixture_entity_types(txn, self.0.published.namespace().raw());
        let id = EntityId::new();
        let mention = Self::mention_of(txn, source, name);
        entity_put(
            txn,
            self.0.published.read_keys(space).as_ref(),
            self.scope(space),
            id,
            EntityType::PERSON_ID,
            &mention,
        )
        .unwrap();
        id
    }

    fn mention(
        &self,
        txn: &StatementWriteTransaction,
        entity: EntityId,
        source: MemoryId,
        name: &str,
    ) {
        let mention = Self::mention_of(txn, source, name);
        entity_mention_record(
            txn,
            self.0.published.read_keys(self.0.space).as_ref(),
            entity,
            &mention,
        )
        .unwrap();
    }

    fn mention_of(txn: &StatementWriteTransaction, source: MemoryId, name: &str) -> MentionWrite {
        let row = Self::source(txn, source);
        MentionWrite::named(
            row.subject().unwrap(),
            SessionId::from(row.session_id),
            source,
            1,
            name,
        )
    }

    /// The record time of the published `source` memory.
    fn source_recorded_at(db: &redb::Database, source: MemoryId) -> u64 {
        redb::ReadableDatabase::begin_read(db)
            .unwrap()
            .open_table(MEMORIES_TABLE)
            .unwrap()
            .get(source.to_be_bytes())
            .unwrap()
            .unwrap()
            .value()
            .ingested_at
    }

    fn source(txn: &StatementWriteTransaction, source: MemoryId) -> MemoryMetadata {
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .get(source.to_be_bytes())
            .unwrap()
            .unwrap()
            .value()
    }

    fn predicate(txn: &StatementWriteTransaction, scope: RowScope, name: &str) -> PredicateId {
        predicate_intern(
            txn,
            DeclScope::space("facts", scope.space_id_bytes),
            name,
            None,
            ObjectConstraint::ANY,
            1,
            "",
            false,
            1,
        )
        .unwrap()
    }

    fn statement(
        subject: EntityId,
        predicate: PredicateId,
        source: MemoryId,
        object: &str,
        recorded_at: u64,
        event_at: Option<u64>,
    ) -> Statement {
        let kind = if event_at.is_some() {
            StatementKind::Event
        } else {
            StatementKind::Fact
        };
        let mut statement = Statement::new_root(
            StatementId::new(),
            kind,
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
                recorded_at,
                ExtractorId::from(1),
            )]),
            ExtractorId::from(1),
            recorded_at,
            1,
        );
        statement.event_at_unix_nanos = event_at;
        statement
    }

    fn insert(
        &self,
        txn: &StatementWriteTransaction,
        statement: &Statement,
        source: MemoryId,
    ) -> StatementId {
        let row = Self::source(txn, source);
        let scope = RowScope::from_bytes(row.namespace_id, row.space_id_bytes);
        txn.create_authored_fact(
            scope,
            SessionId::from(row.session_id),
            statement,
            self.0.published.read_keys(scope.space()).as_ref(),
            statement.extracted_at_unix_nanos,
        )
        .unwrap()
        .stored_id(statement.id)
    }

    fn fact(
        &self,
        txn: &StatementWriteTransaction,
        subject: EntityId,
        predicate: PredicateId,
        source: MemoryId,
        object: &str,
    ) -> StatementId {
        let recorded_at = Self::source(txn, source).ingested_at;
        let statement = Self::statement(subject, predicate, source, object, recorded_at, None);
        self.insert(txn, &statement, source)
    }

    async fn prepare(&self, space: SpaceId, req: RecallRequest) -> Result<ResidentRecall, OpError> {
        let published = &self.0.published;
        let caller = published.caller(space, u32::MAX);
        ResidentRecall::prepare(req, &caller, published.context_for(space))
            .await
            .map(|query| query.with_occurrence_names(published.read_keys(space).clone()))
    }

    fn execute(
        &self,
        space: SpaceId,
        query: ResidentRecall,
        txn: Option<RecallTxnContext>,
    ) -> Result<RecallResponseFrame, OpError> {
        self.execute_within(space, query, txn, Duration::from_secs(5))
    }

    fn execute_within(
        &self,
        space: SpaceId,
        query: ResidentRecall,
        txn: Option<RecallTxnContext>,
        within: Duration,
    ) -> Result<RecallResponseFrame, OpError> {
        let frame = query.execute(
            self.0.published.read(space),
            QueryDeadline::new(Instant::now() + within, Arc::default()),
            txn,
            self.0.published.payload_key_loader(space),
        );
        if let Ok(frame) = &frame {
            assert_evidence_rule(frame);
        }
        frame
    }

    async fn recall(
        &self,
        req: RecallRequest,
        txn: Option<RecallTxnContext>,
    ) -> Result<RecallResponseFrame, OpError> {
        self.recall_in(self.0.space, req, txn).await
    }

    async fn recall_in(
        &self,
        space: SpaceId,
        req: RecallRequest,
        txn: Option<RecallTxnContext>,
    ) -> Result<RecallResponseFrame, OpError> {
        let query = self.prepare(space, req).await?;
        self.execute(space, query, txn)
    }
}

/// The evidence rule on a traced frame: evidence is complete exactly when
/// the required read finished, the checked answer was not stopped and no gap
/// names missing evidence. The required read's part has no field of its own,
/// so a frame is checked against the two parts it shows: a gap or a stopped
/// checked answer means incomplete evidence, and complete evidence has
/// neither. Every recall these tests run is checked.
fn assert_evidence_rule(frame: &RecallResponseFrame) {
    let Some(trace) = &frame.trace else {
        return;
    };
    let gaps = &trace.resolution.gaps;
    let stopped = matches!(
        frame.checked_answer.as_deref(),
        Some(CheckedAnswerWire::Incomplete {
            reason: CheckedStopWire::SourceUnavailable | CheckedStopWire::PageBudget
        })
    );
    if !gaps.is_empty() || stopped {
        assert!(
            !frame.evidence_complete,
            "complete evidence beside gaps {gaps:?} or a stopped answer"
        );
    }
}

fn request(cue: &str, hint: &str) -> RecallRequest {
    RecallRequest {
        subject_name: hint.into(),
        include_text: true,
        trace: true,
        ..recall_req(cue, 6)
    }
}

fn multihop(frame: &RecallResponseFrame) -> &MultihopRecallTrace {
    frame
        .trace
        .as_ref()
        .unwrap()
        .diagnostics
        .multihop
        .as_ref()
        .unwrap()
}

fn lane_sources(frame: &RecallResponseFrame, lane: RecallTraceLane) -> Vec<u128> {
    multihop(frame)
        .ranks
        .iter()
        .flat_map(|section| &section.rows)
        .filter(|rank| rank.lane == Some(lane) && rank.raw_rank.is_some())
        .map(|rank| rank.memory_id)
        .collect()
}

fn was_refused(
    trace: &MultihopRecallTrace,
    lane: RecallTraceLane,
    reason: RecallTraceRefusal,
) -> bool {
    trace
        .dispositions
        .iter()
        .flat_map(|section| &section.rows)
        .any(|decision| {
            decision.lane == lane && decision.admission == RecallTraceAdmission::Refused { reason }
        })
}

fn assert_reverse_sources(frame: &RecallResponseFrame, expected: &[MemoryId]) {
    let mut sources = lane_sources(frame, RecallTraceLane::ReverseIndex);
    sources.sort_unstable();
    let mut expected = expected
        .iter()
        .map(|memory| memory.raw())
        .collect::<Vec<_>>();
    expected.sort_unstable();
    assert_eq!(sources, expected);
    assert_eq!(returned_statement_sources(frame), expected);
}

fn returned_statement_sources(frame: &RecallResponseFrame) -> Vec<u128> {
    let mut returned = frame
        .memories
        .iter()
        .filter(|hit| {
            hit.contributing_retrievers
                .contains(&RetrieverNameWire::Statement)
        })
        .map(|hit| {
            assert!(!hit.claims.is_empty());
            hit.memory_id
        })
        .collect::<Vec<_>>();
    returned.sort_unstable();
    returned
}

fn reverse_witness(frame: &RecallResponseFrame, source: MemoryId, fact: StatementId) -> bool {
    multihop(frame)
        .dispositions
        .iter()
        .flat_map(|section| &section.rows)
        .any(|decision| {
            decision.lane == RecallTraceLane::ReverseIndex
                && decision.admission == RecallTraceAdmission::Admitted
                && decision.source_memory_id == Some(source.raw())
                && decision.evidence == Some(TraceEvidenceId::Fact(fact.to_bytes()))
        })
}

struct StatementCandidates {
    ranked: Vec<RankedItem>,
    allowance: AtomicUsize,
}

impl StatementCandidates {
    fn new(ids: impl IntoIterator<Item = StatementId>) -> Self {
        let ranked = ids
            .into_iter()
            .enumerate()
            .map(|(index, id)| RankedItem {
                id: RankedItemId::Statement(id),
                rank: (index + 1) as u32,
                score: 1.0,
                snippet: None,
            })
            .collect();
        Self {
            ranked,
            allowance: AtomicUsize::new(0),
        }
    }
}

impl LexicalRetriever for StatementCandidates {
    fn retrieve(
        &self,
        _: NamespaceId,
        _: &[SpaceId],
        _: &LexicalQuery,
        scope: LexicalScope,
        config: &LexicalRetrieverConfig,
    ) -> Result<Vec<RankedItem>, LexicalError> {
        assert_eq!(scope, LexicalScope::StatementText);
        self.allowance.store(config.top_k, Ordering::Relaxed);
        Ok(self.ranked.clone())
    }

    fn retrieve_facts(
        &self,
        space: SpaceAddress,
        _: LexicalGenerationIdentity,
        query: &LexicalQuery,
        tail: &PinnedStatementTail,
        config: &LexicalRetrieverConfig,
    ) -> Result<Vec<RankedItem>, LexicalError> {
        let tail = tail.tail();
        let mut ranked = self.retrieve(
            space.namespace(),
            &[space.space()],
            query,
            LexicalScope::StatementText,
            config,
        )?;
        if !tail.is_empty() {
            ranked.retain(
                |item| !matches!(item.id, RankedItemId::Statement(id) if tail.shadows_fact(id)),
            );
            for (item, rank) in ranked.iter_mut().zip(1u32..) {
                item.rank = rank;
            }
        }
        Ok(ranked)
    }
}

impl StatementScorer for StatementCandidates {
    fn score(
        &self,
        query: &mut StatementScoreQuery<'_, '_>,
    ) -> Result<Vec<RankedItem>, QueryExecutionError> {
        self.allowance
            .store(query.budget().candidates() as usize, Ordering::Relaxed);
        Ok(self.ranked.clone())
    }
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
    run_in_glommio(move || async move {
        let mut previous_allowance = None;
        for count in [3, 300] {
            let corpus = Corpus::new();
            let space = corpus.0.space;
            let source = corpus.seed("He enjoyed the outing.", 42);
            let rejected = corpus.seed("She read a book.", 42);
            let db = redb::Database::open(corpus.0.paths.records()).unwrap();
            let txn = corpus.0.graph_txn(&db, corpus.0.space);
            let scope = corpus.scope(space);
            let predicate = Corpus::predicate(&txn, scope, RELATION);
            let other_predicate = Corpus::predicate(&txn, scope, "preference");
            let entity = corpus.entity(&txn, space, NAME, source);
            let withdrawn = corpus.fact(&txn, entity, predicate, rejected, "reading");
            let valid = corpus.fact(&txn, entity, predicate, source, "walking");
            statement_retract(&txn, withdrawn, TombstoneReason::Retract, 100).unwrap();
            let distractors = (2..count)
                .map(|index| {
                    corpus.fact(
                        &txn,
                        entity,
                        other_predicate,
                        rejected,
                        &format!("topic {index}"),
                    )
                })
                .collect::<Vec<_>>();
            corpus.0.publish(txn, corpus.0.space);
            drop(db);

            let lexical = Arc::new(StatementCandidates::new(
                [withdrawn, valid]
                    .into_iter()
                    .chain(distractors.into_iter().cycle().take(1_000)),
            ));
            let vector = Arc::new(StatementCandidates::new([valid]));
            let mut query = corpus
                .prepare(space, request(QUESTION, ""))
                .await
                .unwrap()
                .with_statement_search(lexical.clone());
            if second_lane {
                query = query
                    .with_statement_lane(StatementLane::owned(
                        vector.clone(),
                        "statement_vector",
                        None,
                    ))
                    .unwrap();
            }
            let frame = corpus.execute(space, query, None).unwrap();
            assert_reverse_sources(&frame, &[source]);
            let allowance = lexical.allowance.load(Ordering::Relaxed);
            assert!(allowance > 0 && allowance < lexical.ranked.len());
            if let Some(previous) = previous_allowance.replace(allowance) {
                assert_eq!(allowance, previous);
            }
            let budgets = &multihop(&frame).lanes.as_ref().unwrap().rows;
            assert!(budgets.iter().any(|budget| {
                budget.lane == RecallTraceLane::StatementLexical
                    && budget.statement_bucket == Some(RecallTraceStatementBucket::Facts)
                    && budget.work == RecallTraceWork::Candidates
                    && budget.ceiling == allowance as u64
                    && budget.consumed == budget.ceiling
                    && budget.first_stop == Some(RecallTraceStop::CandidateLimit)
            }));
            for lane in [
                RecallTraceLane::StatementLexical,
                RecallTraceLane::StatementVector,
            ] {
                assert!(!lane_sources(&frame, lane).contains(&rejected.raw()));
            }
            assert!(was_refused(
                multihop(&frame),
                RecallTraceLane::StatementLexical,
                RecallTraceRefusal::NotLive,
            ));
            if second_lane {
                assert!(vector.allowance.load(Ordering::Relaxed) > 0);
                assert!(budgets.iter().any(|budget| {
                    budget.lane == RecallTraceLane::StatementVector
                        && budget.statement_bucket == Some(RecallTraceStatementBucket::Facts)
                        && budget.work == RecallTraceWork::Candidates
                        && budget.consumed == 1
                }));
            } else {
                assert_eq!(
                    lane_sources(&frame, RecallTraceLane::StatementLexical),
                    [source.raw()]
                );
            }
        }
    });
}

#[test]
fn live_statement_rule_is_shared() {
    run_in_glommio(|| async {
        for case in [
            "withdrawn",
            "superseded",
            "inactive source",
            "foreign scope",
            "tombstoned",
        ] {
            let corpus = Corpus::new();
            let space = corpus.0.space;
            let source = corpus.seed("He enjoyed the outing.", 42);
            let rejected = corpus.seed("She read a book.", 42);
            let scope = corpus.scope(space);
            let db = redb::Database::open(corpus.0.paths.records()).unwrap();
            let txn = corpus.0.graph_txn(&db, corpus.0.space);
            let predicate = Corpus::predicate(&txn, scope, RELATION);
            let entity = corpus.entity(&txn, space, NAME, source);
            let invalid = corpus.fact(&txn, entity, predicate, rejected, "reading");
            let valid = corpus.fact(&txn, entity, predicate, source, "walking");
            {
                let mut rows = txn.open_statement_rows_mut().unwrap();
                let mut row = rows.get(invalid.to_bytes()).unwrap().unwrap().value();
                let mut evidence = Corpus::source(&txn, rejected);
                match case {
                    "withdrawn" => row.currency = currency_byte::RETRACTED,
                    "superseded" => {
                        row.currency = currency_byte::SUPERSEDED;
                        row.superseded_by_bytes = Some(StatementId::new().to_bytes());
                    }
                    "inactive source" => {
                        evidence.set_flag(flags::ACTIVE, false);
                        MemoryVersion::write_head(
                            &txn,
                            &mut txn.open_table(MEMORIES_TABLE).unwrap(),
                            &evidence,
                        )
                        .unwrap();
                    }
                    "foreign scope" => row.space_id_bytes = *SpaceId::new().0.as_bytes(),
                    "tombstoned" => row.tombstoned = 1,
                    _ => unreachable!(),
                }
                if case == "foreign scope" {
                    // A claim never moves to another scope: the store refuses
                    // the write, so no lane can meet it there.
                    let refused = rows.put_graph_row(&invalid.to_bytes(), &row).unwrap_err();
                    assert!(
                        refused.to_string().contains("spans more than one space"),
                        "{refused}"
                    );
                    continue;
                }
                rows.put_graph_row(&invalid.to_bytes(), &row).unwrap();
            }
            corpus.0.publish(txn, corpus.0.space);
            drop(db);

            let query = corpus
                .prepare(space, request(QUESTION, ""))
                .await
                .unwrap()
                .with_statement_search(Arc::new(StatementCandidates::new([invalid, valid])));
            let frame = corpus.execute(space, query, None).unwrap();
            assert_reverse_sources(&frame, &[source]);
            assert_eq!(
                lane_sources(&frame, RecallTraceLane::StatementLexical),
                [source.raw()],
                "{case}"
            );
        }
    });
}

#[test]
fn subject_lane_record_time_filters_before_source_dedup() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let source = corpus.seed("A quiet day.", 42);
        let space = corpus.0.space;
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let txn = corpus.0.graph_txn(&db, corpus.0.space);
        let scope = corpus.scope(space);
        let predicate = predicate_intern(
            &txn,
            DeclScope::space("facts", scope.space_id_bytes),
            "assignment",
            Some(StatementKind::Fact),
            ObjectConstraint::ANY,
            1,
            "",
            true,
            1,
        )
        .unwrap();
        let entity = corpus.entity(&txn, space, NAME, source);
        let mut earlier = Corpus::statement(entity, predicate, source, "receiving", 2, None);
        earlier.valid_from_unix_nanos = Some(2);
        let earlier = corpus.insert(&txn, &earlier, source);
        corpus.0.publish_at(txn, space, 2);
        let txn = corpus.0.graph_txn(&db, space);
        let mut later = Corpus::statement(entity, predicate, source, "shipping", 4, None);
        later.valid_from_unix_nanos = Some(4);
        let later = corpus.insert(&txn, &later, source);
        corpus.0.publish_at(txn, space, 4);
        drop(db);

        for (as_of, fact, expected) in [(None, later, "shipping"), (Some(3), earlier, "receiving")]
        {
            let mut req = request("assignment", NAME);
            req.as_of_record_time_unix_nanos = as_of;
            let frame = corpus.recall(req, None).await.unwrap();
            assert_reverse_sources(&frame, &[source]);
            assert!(reverse_witness(&frame, source, fact));
            let hit = frame
                .memories
                .iter()
                .find(|hit| hit.memory_id == source.raw())
                .unwrap();
            assert_eq!(hit.claims.len(), 1);
            assert!(matches!(
                &hit.claims[0].value,
                brain_protocol::ClaimValueWire::Literal { text } if text.ends_with(expected)
            ));
        }
    });
}

#[test]
fn subject_recall_resolves_names() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let space = corpus.0.space;
        let source = corpus.seed("Blue skies.", 42);
        let other = corpus.seed("Afternoon rain.", 42);
        let wrong_relation = corpus.seed("Cold morning.", 42);
        let passage = corpus.seed(PASSAGE, 42);
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let txn = corpus.0.graph_txn(&db, corpus.0.space);
        let scope = corpus.scope(space);
        let predicate = Corpus::predicate(&txn, scope, RELATION);
        let preference = Corpus::predicate(&txn, scope, "preference");
        let entity = corpus.entity(&txn, space, NAME, source);
        let other_entity = corpus.entity(&txn, space, "Blair Frost", other);
        corpus.mention(&txn, entity, source, "Northstar");
        corpus.mention(&txn, entity, source, "Pal");
        corpus.mention(&txn, other_entity, other, "Pal");
        corpus.mention(&txn, entity, wrong_relation, NAME);
        let fact = corpus.fact(&txn, entity, predicate, source, "kayaking");
        let wrong_subject = corpus.fact(&txn, other_entity, predicate, other, "painting");
        let wrong_predicate = corpus.fact(&txn, entity, preference, wrong_relation, "cycling");
        corpus.0.publish(txn, corpus.0.space);
        drop(db);

        let query = corpus
            .prepare(space, request(RELATION, NAME))
            .await
            .unwrap()
            .with_statement_search(Arc::new(StatementCandidates::new([
                wrong_subject,
                wrong_predicate,
                fact,
            ])));
        let frame = corpus.execute(space, query, None).unwrap();
        assert_reverse_sources(&frame, &[source]);
        assert!(reverse_witness(&frame, source, fact));
        assert_eq!(
            lane_sources(&frame, RecallTraceLane::StatementLexical),
            [source.raw()]
        );
        for reason in [
            RecallTraceRefusal::SubjectMismatch,
            RecallTraceRefusal::RelationMismatch,
        ] {
            assert!(was_refused(
                multihop(&frame),
                RecallTraceLane::StatementLexical,
                reason
            ));
        }
        for hint in ["aVeRy nOrTh", "NORTHSTAR"] {
            let frame = corpus.recall(request(RELATION, hint), None).await.unwrap();
            assert_reverse_sources(&frame, &[source]);
        }
        for (cue, hint, expected) in [
            (
                RELATION,
                "pAL",
                Some(RecallTraceSlotResolution::Ambiguous { matches: 2 }),
            ),
            (
                RELATION,
                "Unindexed Person",
                Some(RecallTraceSlotResolution::Unknown),
            ),
            ("journal", NAME, None),
        ] {
            let frame = corpus.recall(request(cue, hint), None).await.unwrap();
            assert_reverse_sources(&frame, &[]);
            assert!(frame.memories.iter().any(|hit| {
                hit.memory_id == passage.raw()
                    && hit
                        .contributing_retrievers
                        .contains(&RetrieverNameWire::Lexical)
            }));
            let trace = multihop(&frame);
            assert!(was_refused(
                trace,
                RecallTraceLane::ReverseIndex,
                RecallTraceRefusal::UnresolvedSlot
            ));
            let slots = &trace.slots.as_ref().unwrap().rows;
            if let Some(expected) = expected {
                assert!(slots.iter().any(|slot| matches!(slot,
                    RecallTraceSlot::Subject { resolution, .. } if *resolution == expected
                )));
            } else {
                assert!(slots.contains(&RecallTraceSlot::Relation {
                    resolution: RecallTraceSlotResolution::Unknown,
                }));
            }
        }
    });
}

/// A space naming Avery North and Blair Frost, with `coined` open predicates
/// no question word spells and the sense `sign up for`, which Avery is stated
/// to have done.
fn coined_vocabulary_corpus(coined: usize) -> (Corpus, [EntityId; 2], PredicateId) {
    let corpus = Corpus::new();
    let space = corpus.0.space;
    let sources = [
        corpus.seed("Blue skies.", 42),
        corpus.seed("Afternoon rain.", 42),
    ];
    let db = redb::Database::open(corpus.0.paths.records()).unwrap();
    let txn = corpus.0.graph_txn(&db, corpus.0.space);
    let people = [
        corpus.entity(&txn, space, NAME, sources[0]),
        corpus.entity(&txn, space, "Blair Frost", sources[1]),
    ];
    let space_bytes = corpus.scope(space).space_id_bytes;
    for n in 0..coined {
        predicate_intern_open(
            &txn,
            space_bytes,
            &format!("relate{n} to"),
            &format!("sense {n}"),
            7,
            1,
        )
        .unwrap();
    }
    let sign_up_for = predicate_intern_open(
        &txn,
        space_bytes,
        "sign up for",
        "enroll in a course or activity",
        7,
        1,
    )
    .unwrap();
    corpus.fact(&txn, people[0], sign_up_for, sources[0], "weaving");
    corpus.0.publish(txn, corpus.0.space);
    drop(db);
    (corpus, people, sign_up_for)
}

fn binds_subject(trace: &MultihopRecallTrace, entity: EntityId) -> bool {
    trace
        .slots
        .iter()
        .flat_map(|section| &section.rows)
        .any(|slot| {
            matches!(slot, RecallTraceSlot::Subject {
            resolution: RecallTraceSlotResolution::Resolved { value },
            ..
        } if value.0 == entity.to_bytes())
        })
}

/// A corpus whose cue is embedded, so the semantic lane runs and the frame's degraded
/// marker reports the bind stage.
fn seeded_binding_corpus() -> (Corpus, EntityId) {
    let corpus = Corpus(Fixture::for_spaces(
        Arc::new(MockDispatcher),
        &["recall", "sibling"],
    ));
    let space = corpus.0.space;
    let source = corpus.seed(PASSAGE, 42);
    let db = redb::Database::open(corpus.0.paths.records()).unwrap();
    let txn = corpus.0.graph_txn(&db, corpus.0.space);
    let subject = corpus.entity(&txn, space, NAME, source);
    let predicate = Corpus::predicate(&txn, corpus.scope(space), RELATION);
    corpus.fact(&txn, subject, predicate, source, "weaving");
    corpus.0.publish(txn, corpus.0.space);
    (corpus, subject)
}

fn binding_access(corpus: &Corpus) -> (Arc<ResidentSpaceVectors>, Arc<VectorAccessCosts>) {
    let identity = corpus.0.published.read(corpus.0.space).identity();
    (
        ResidentSpaceVectors::new(identity, SlotStoreBounds::default()),
        Arc::new(VectorAccessCosts::default()),
    )
}

async fn recall_with_binding_costs(
    corpus: &Corpus,
    request: RecallRequest,
    vectors: &Arc<ResidentSpaceVectors>,
    costs: &Arc<VectorAccessCosts>,
) -> Result<RecallResponseFrame, OpError> {
    let space = corpus.0.space;
    let prepared = corpus.prepare(space, request).await?;
    corpus.execute(space, prepared.with_memory_access(vectors, costs), None)
}

#[test]
fn the_bind_stage_records_its_time_outside_planning() {
    run_in_glommio(|| async {
        let (corpus, subject) = seeded_binding_corpus();
        let (vectors, costs) = binding_access(&corpus);
        let frame = recall_with_binding_costs(&corpus, request(QUESTION, NAME), &vectors, &costs)
            .await
            .unwrap();

        assert!(costs.bind_estimate().is_some());
        assert!(binds_subject(multihop(&frame), subject));
        assert!(frame.trace.as_ref().unwrap().bind_micros.is_some());
    });
}

#[test]
fn slot_binding_past_its_share_answers_with_partial_slots_marked_slots_partial() {
    run_in_glommio(|| async {
        let (corpus, subject) = seeded_binding_corpus();
        let (vectors, costs) = binding_access(&corpus);
        let control = recall_with_binding_costs(&corpus, request(QUESTION, NAME), &vectors, &costs)
            .await
            .unwrap();
        assert!(binds_subject(multihop(&control), subject));
        assert_ne!(control.degraded, Some(RecallDegradedWire::SlotsPartial));

        let (vectors, costs) = binding_access(&corpus);
        // The measured vector lane claims nearly all of the request's time, so binding's share
        // ends before its first probe while the lane still reads every row.
        costs.record_bind(Duration::from_nanos(1));
        costs.record_exact(Duration::from_secs(3600), 1);
        for _ in 0..2 {
            vectors.recall_costs().record_rest(Duration::from_nanos(1));
        }
        let before = costs.bind_estimate();
        let frame = recall_with_binding_costs(&corpus, request(QUESTION, NAME), &vectors, &costs)
            .await
            .unwrap();

        assert!(!binds_subject(multihop(&frame), subject));
        assert_eq!(frame.degraded, Some(RecallDegradedWire::SlotsPartial));
        assert_ne!(costs.bind_estimate(), before);
    });
}

#[test]
fn a_recall_without_a_cue_charges_no_binding() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let (vectors, costs) = binding_access(&corpus);
        let mut req = request("", "");
        req.session_filter = Some(vec![42]);
        let frame = recall_with_binding_costs(&corpus, req, &vectors, &costs)
            .await
            .unwrap();

        assert_eq!(costs.bind_estimate(), None);
        assert_eq!(frame.trace.as_ref().unwrap().bind_micros, None);
    });
}

#[test]
fn a_long_question_in_a_space_of_many_coined_predicates_binds_every_person_it_names() {
    run_in_glommio(|| async {
        let (corpus, people, _) = coined_vocabulary_corpus(300);
        let cue = "Considering everything Avery North told Blair Frost over those months, \
                   what kind of class did they finally agree on last spring?";
        assert!(cue.split_whitespace().count() >= 20);
        let frame = corpus.recall(request(cue, ""), None).await.unwrap();
        let trace = multihop(&frame);
        for person in people {
            assert!(binds_subject(trace, person), "{:?}", trace.slots);
        }
    });
}

#[test]
fn a_question_spelling_a_coined_predicate_binds_it_as_the_relation() {
    run_in_glommio(|| async {
        let (corpus, [avery, _], sign_up_for) = coined_vocabulary_corpus(20);
        let frame = corpus
            .recall(request("What class did Avery North sign up for?", ""), None)
            .await
            .unwrap();
        let trace = multihop(&frame);
        assert!(binds_subject(trace, avery));
        assert!(trace
            .slots
            .as_ref()
            .unwrap()
            .rows
            .contains(&RecallTraceSlot::Relation {
                resolution: RecallTraceSlotResolution::Resolved {
                    value: sign_up_for.raw(),
                },
            }));
    });
}

/// A coined predicate names no relation type: its relationships are labelled
/// `related_to` edges. A question binding one reads the space's facts and its
/// graph and answers from them instead of failing the read.
#[test]
fn a_question_binding_a_coined_predicate_answers_from_its_facts_and_graph() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let space = corpus.0.space;
        let source = corpus.seed("Avery North lives in Lisbon.", 42);
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let txn = corpus.0.graph_txn(&db, corpus.0.space);
        let avery = corpus.entity(&txn, space, NAME, source);
        let live = predicate_intern_open(
            &txn,
            corpus.scope(space).space_id_bytes,
            "live",
            "reside in a place",
            7,
            1,
        )
        .unwrap();
        corpus.fact(&txn, avery, live, source, "Lisbon");
        corpus.0.publish(txn, corpus.0.space);
        drop(db);

        let bound_live = |frame: &RecallResponseFrame| {
            multihop(frame)
                .slots
                .as_ref()
                .unwrap()
                .rows
                .contains(&RecallTraceSlot::Relation {
                    resolution: RecallTraceSlotResolution::Resolved { value: live.raw() },
                })
        };
        let mut req = request("Where does Avery North live?", "");
        req.include_graph = true;
        let frame = corpus.recall(req, None).await.unwrap();
        assert!(bound_live(&frame));
        assert_reverse_sources(&frame, &[source]);

        // A possessed relative of the named person reaches no fact of its own.
        let mut req = request("Where does Avery North's colleague live?", "");
        req.include_graph = true;
        let frame = corpus.recall(req, None).await.unwrap();
        assert!(bound_live(&frame));
    });
}

fn activity_corpus() -> (Corpus, [MemoryId; 2], MemoryId) {
    let corpus = Corpus::new();
    let space = corpus.0.space;
    let targets = [
        corpus.seed("Blue skies.", 42),
        corpus.seed("Quiet afternoon.", 43),
    ];
    let passage = corpus.seed(PASSAGE, 42);
    let db = redb::Database::open(corpus.0.paths.records()).unwrap();
    let txn = corpus.0.graph_txn(&db, corpus.0.space);
    let predicate = Corpus::predicate(&txn, corpus.scope(space), RELATION);
    let subject = corpus.entity(&txn, space, NAME, targets[0]);
    corpus.mention(&txn, subject, targets[1], NAME);
    corpus.fact(&txn, subject, predicate, targets[0], "kayaking");
    corpus.fact(&txn, subject, predicate, targets[1], "weaving");
    corpus.0.publish(txn, corpus.0.space);
    drop(db);
    (corpus, targets, passage)
}

#[test]
fn subject_recall_explicit_cross_session() {
    run_in_glommio(|| async {
        let (corpus, targets, passage) = activity_corpus();
        let frame = corpus.recall(request(RELATION, NAME), None).await.unwrap();
        assert_reverse_sources(&frame, &targets);
        for (target, session) in targets.into_iter().zip([42, 43]) {
            let hit = frame
                .memories
                .iter()
                .find(|hit| hit.memory_id == target.raw())
                .unwrap();
            assert_eq!(hit.session_id, session);
            assert_eq!(hit.claims[0].subject_text, NAME);
        }
        assert_eq!(
            lane_sources(&frame, RecallTraceLane::MemoryLexical),
            [passage.raw()]
        );
        assert!(lane_sources(&frame, RecallTraceLane::Semantic).is_empty());
        for (session, target) in [42, 43].into_iter().zip(targets) {
            let req = RecallRequest {
                session_filter: Some(vec![session]),
                ..request(RELATION, NAME)
            };
            let frame = corpus.recall(req, None).await.unwrap();
            assert_reverse_sources(&frame, &[target]);
            assert!(frame.memories.iter().all(|hit| hit.session_id == session));
        }
    });
}

#[test]
fn subject_recall_implicit_matches_explicit() {
    run_in_glommio(|| async {
        let (corpus, targets, passage) = activity_corpus();
        for req in [request(QUESTION, ""), request(RELATION, NAME)] {
            let frame = corpus.recall(req, None).await.unwrap();
            assert_reverse_sources(&frame, &targets);
            assert_eq!(
                lane_sources(&frame, RecallTraceLane::MemoryLexical),
                [passage.raw()]
            );
        }
    });
}

#[test]
fn subject_recall_preserves_scope_and_claim_addressing() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let space = corpus.0.space;
        let survivor = corpus.seed("A private note.", 42);
        let rejected = corpus.seed("A different private note.", 43);
        let published = &corpus.0.published;
        let sibling = published.space("sibling");
        let sibling_source = corpus.seed_in(sibling, "A sibling note.", 42);
        let sibling_paths = Fixture::paths_for(published, sibling);
        let db = redb::Database::open(sibling_paths.records()).unwrap();
        let txn = corpus.0.graph_txn(&db, sibling);
        let sibling_subject = corpus.entity(&txn, sibling, NAME, sibling_source);
        let sibling_predicate = Corpus::predicate(&txn, corpus.scope(sibling), RELATION);
        corpus.fact(
            &txn,
            sibling_subject,
            sibling_predicate,
            sibling_source,
            "sailing",
        );
        corpus.0.publish(txn, sibling);
        drop(db);

        // The survivor and its claims are recorded before the rejected memory
        // and its claim: each publication is recorded at its own time.
        let ingest_nanos = corpus.0.ingested_at;
        let restate = |txn: &StatementWriteTransaction,
                       id: MemoryId,
                       kind: MemoryKind,
                       salience: f32,
                       ingested_at: u64,
                       source_nanos: u64| {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            let original = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
            let row = MemoryMetadata::new_active(
                id,
                published.namespace(),
                space,
                SessionId::from(original.session_id),
                original.slot_id,
                original.slot_version,
                original
                    .subject()
                    .map(|subject| MemorySubject::new(subject).unwrap()),
                TrustTier::Observed,
                kind,
                original.embedding_model_fp,
                salience,
                original.text_size,
                ingested_at,
            );
            let row = corpus
                .0
                .with_created_at(row, Some(source_instant(source_nanos)));
            MemoryVersion::write_head(txn, &mut memories, &row).unwrap();
        };
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let txn = corpus.0.graph_txn(&db, space);
        let predicate = Corpus::predicate(&txn, corpus.scope(space), RELATION);
        let subject = corpus.entity(&txn, space, NAME, survivor);
        restate(
            &txn,
            survivor,
            MemoryKind::Episodic,
            0.9,
            ingest_nanos - 2,
            ingest_nanos,
        );
        corpus.fact(&txn, subject, predicate, survivor, "gardening");
        corpus.fact(&txn, subject, predicate, survivor, "ceramics");
        let hiking = Corpus::statement(
            subject,
            predicate,
            survivor,
            "hiking",
            ingest_nanos - 2,
            Some(ingest_nanos),
        );
        corpus.insert(&txn, &hiking, survivor);
        corpus.0.publish_at(txn, space, ingest_nanos - 2);
        let txn = corpus.0.graph_txn(&db, space);
        corpus.mention(&txn, subject, rejected, NAME);
        restate(
            &txn,
            rejected,
            MemoryKind::Semantic,
            0.1,
            ingest_nanos,
            ingest_nanos - 3,
        );
        let cycling = Corpus::statement(
            subject,
            predicate,
            rejected,
            "cycling",
            ingest_nanos,
            Some(ingest_nanos - 3),
        );
        corpus.insert(&txn, &cycling, rejected);
        corpus.0.publish_at(txn, space, ingest_nanos);
        drop(db);

        let frame = corpus.recall(request(RELATION, NAME), None).await.unwrap();
        assert_reverse_sources(&frame, &[survivor, rejected]);
        let sibling_frame = corpus
            .recall_in(sibling, request(RELATION, NAME), None)
            .await
            .unwrap();
        assert_reverse_sources(&sibling_frame, &[sibling_source]);

        for (filter, req) in [
            (
                "session",
                RecallRequest {
                    session_filter: Some(vec![42]),
                    ..request(RELATION, NAME)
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
                    age_bound_unix_nanos: Some(ingest_nanos - 1),
                    ..request(RELATION, NAME)
                },
            ),
            (
                "as-of",
                RecallRequest {
                    as_of_record_time_unix_nanos: Some(ingest_nanos - 1),
                    ..request(RELATION, NAME)
                },
            ),
        ] {
            let frame = corpus.recall(req, None).await.unwrap();
            assert_reverse_sources(&frame, &[survivor]);
            assert!(
                frame.memories.iter().all(|hit| {
                    hit.memory_id != rejected.raw() && hit.memory_id != sibling_source.raw()
                }),
                "{filter}"
            );
        }
        let frame = corpus
            .recall(
                RecallRequest {
                    salience_floor: 0.5,
                    ..request(RELATION, NAME)
                },
                None,
            )
            .await
            .unwrap();
        assert!(lane_sources(&frame, RecallTraceLane::ReverseIndex).contains(&rejected.raw()));
        assert_eq!(returned_statement_sources(&frame), [survivor.raw()]);
        assert!(frame
            .memories
            .iter()
            .all(|hit| hit.memory_id != rejected.raw()));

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
                    created_at_unix_nanos: ingest_nanos,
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
                    ..request(RELATION, NAME)
                },
                Some(RecallTxnContext::new(txn_id, authority, store)),
            )
            .await
            .unwrap();
        assert_reverse_sources(&frame, &[survivor]);
        assert!(frame
            .memories
            .iter()
            .all(|hit| hit.memory_id != rejected.raw()));

        let result = corpus
            .recall(
                RecallRequest {
                    want: Some(WantWire::Set),
                    ..request(RELATION, NAME)
                },
                None,
            )
            .await;
        assert!(
            matches!(&result, Err(OpError::InvalidRequest(message)) if message.contains("resolved_cell")),
            "{result:?}"
        );

        let address = |hint| RecallRequest {
            max_results: 1,
            want: Some(WantWire::Set),
            resolved_cell: Some(ResolvedCell {
                subject: subject.to_bytes(),
                predicate: "facts:interest".into(),
            }),
            ..request(RELATION, hint)
        };
        let control = corpus.recall(address(""), None).await.unwrap();
        let hinted = corpus
            .recall(address("Unindexed Person"), None)
            .await
            .unwrap();
        assert_eq!(control.shape, AnswerShapeWire::Set);
        assert_eq!(control.cell, address("").resolved_cell);
        assert_eq!(control.claims.len(), 1);
        assert!(!control.claims_next_cursor.is_empty());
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
        let published = &corpus.0.published;
        let space = corpus.0.space;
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
        let stats = resident.planning_stats(cue).unwrap();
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
                published.payload_key_loader(space),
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
            let published = &corpus.0.published;
            let space = corpus.0.space;
            let namespace = published.namespace();
            let model = MockDispatcher.fingerprint();
            let cue = "planetarium telescope";
            let mut nearest = [0.0; VECTOR_DIM];
            nearest[0] = 1.0;
            let mut farther = nearest;
            farther[1] = 1.0;

            let seed_as = |text, vector, model, subject_keyed| {
                published.seed_record_with_model(
                    space,
                    MemorySeed {
                        text,
                        kind: MemoryKind::Episodic,
                        session: SessionId::from(42),
                        vector: Some(vector),
                        subject_keyed,
                        file_text: true,
                    },
                    model,
                )
            };
            let seed = |text, vector, model| seed_as(text, vector, model, false);
            let rejected = seed(cue, &nearest, model);
            // The entity's mention cites this memory, so it names the subject
            // whose spelling the mention records.
            let committed = seed_as("planetarium", &farther, model, true);
            let vector_only = seed("unrelated", &nearest, model);
            seed("unrelated", &nearest, model);
            // Four committed and four overlay rows share the query's model.
            for _ in 8..size {
                seed("unrelated", &nearest, [0xCD; 16]);
            }

            let db = redb::Database::open(corpus.0.paths.records()).unwrap();
            let txn = corpus.0.graph_txn(&db, corpus.0.space);
            let scope = corpus.scope(space);
            let subject = corpus.entity(&txn, space, NAME, committed);
            let statement = corpus.fact(
                &txn,
                subject,
                Corpus::predicate(&txn, scope, "visited"),
                rejected,
                "visiting the planetarium",
            );
            // Recorded when its source was, before the read's record time.
            corpus
                .0
                .publish_at(txn, space, Corpus::source_recorded_at(&db, rejected));
            drop(db);

            let index = StatementCandidates::new([statement]);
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
            let stats = resident.planning_stats(cue).unwrap();
            let config = PlannerConfig::default();
            let context = SpacePlanContext::new(&config, stats, EXACT_RECALL_BUDGET);
            let plan =
                PhysicalPlan::lower_exact_recall_planned(&bound, &logical, None, &context).unwrap();

            let overlay = MemoryId::pack(namespace.raw(), 1000, 1);
            let lexical_generation = LexicalGenerationIdentity::new(
                *generation.namespace().as_bytes(),
                *generation.space().0.as_bytes(),
                *generation.generation().as_bytes(),
            )
            .unwrap();
            let published_statements = index
                .published_statements(
                    SpaceAddress::new(namespace, space),
                    lexical_generation,
                    &mut || {},
                )
                .unwrap();
            let tail = brain_index::StatementTail::default()
                .with_published(published_statements)
                .unwrap();
            // A claim is read as evidence through the space's sealed claim
            // images, which only the space's keys open.
            let keys = published.read_keys(space).clone();
            let admits_mention = |_: Option<brain_core::SubjectId>, _: SessionId| true;
            let inputs = || {
                let mut inputs = ExactRecallInputs::new(cue, Some((model, &nearest)), 0.0)
                    .read_at(100)
                    .with_statement_search(&index, &tail, &[], None)
                    .with_passage_search(
                        Some(keys.as_ref() as &dyn brain_metadata::EntityKeys),
                        &admits_mention,
                        &[],
                        None,
                        false,
                    );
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
                    published.payload_key_loader(space),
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

/// The claim the recalled `source` carries for the statement `fact`.
fn hit_claim(
    frame: &RecallResponseFrame,
    source: MemoryId,
    value: &str,
) -> brain_protocol::ops::memory::HitClaim {
    frame
        .memories
        .iter()
        .find(|hit| hit.memory_id == source.raw())
        .unwrap_or_else(|| panic!("memory {source:?} recalled"))
        .claims
        .iter()
        .find(|claim| match &claim.value {
            ClaimValueWire::Literal { text } => text == value,
            ClaimValueWire::Entity { entity, .. } => entity.name.as_deref() == Some(value),
            _ => false,
        })
        .unwrap_or_else(|| panic!("a claim valued {value}"))
        .clone()
}

#[test]
fn a_recalled_holding_names_its_holder_the_held_entity_and_its_class() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let space = corpus.0.space;
        let source = corpus.seed("My ferrets came along.", 42);
        let scope = corpus.scope(space);
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let holds = predicate_lookup_by_qname(
            &redb::ReadableDatabase::begin_read(&db).unwrap(),
            DeclScope::base("brain"),
            "holds",
        )
        .unwrap()
        .expect("the system schema declares brain:holds")
        .id;
        let txn = corpus.0.graph_txn(&db, corpus.0.space);
        let holder = corpus.entity(&txn, space, NAME, source);
        let ferrets = corpus.entity(&txn, space, "ferrets", source);
        let ferret =
            intern_open_class_type(&txn, scope, &OpenClassName::parse("ferret").unwrap(), 1)
                .unwrap();
        ClassTagWriter::open(&txn)
            .unwrap()
            .tag(scope, ferrets, ferret)
            .unwrap();
        let row = Corpus::source(&txn, source);
        let mut statement = Corpus::statement(holder, holds, source, "", row.ingested_at, None);
        statement.kind = StatementKind::Fact;
        statement.object = StatementObject::Entity(ferrets);
        let holding = corpus.insert(&txn, &statement, source);
        corpus.0.publish(txn, corpus.0.space);
        drop(db);

        let query = corpus
            .prepare(space, request("Avery North holds ferrets", ""))
            .await
            .unwrap()
            .with_statement_search(Arc::new(StatementCandidates::new([holding])));
        let frame = corpus.execute(space, query, None).unwrap();
        let claim = hit_claim(&frame, source, "ferrets");
        assert_eq!(
            claim.holder.as_ref().map(|holder| holder.id),
            Some(holder.to_bytes())
        );
        assert_eq!(claim.holder.unwrap().name.as_deref(), Some(NAME));
        assert_eq!(claim.subject_text, NAME);
        assert_eq!(claim.relation.label, "holds");
        assert_eq!(claim.relation.class, RelationClassWire::Holding);
        let ClaimValueWire::Entity { entity, classes } = &claim.value else {
            panic!("a holding of an entity is valued by the entity");
        };
        assert_eq!(entity.id, ferrets.to_bytes());
        assert_eq!(classes.to_vec(), ["ferret"]);
        assert_eq!(claim.polarity, brain_core::nodes::Polarity::Positive);
        assert_eq!(claim.modality, brain_core::nodes::Modality::Actual);
        assert_eq!(claim.kind, ClaimKindWire::State);
        assert_eq!(claim.currency, ClaimCurrencyWire::Current);
        assert_eq!(claim.sources.count(), 1);
        assert_eq!(
            claim.sources.first(),
            [ClaimSourceWire {
                memory_id: source.raw(),
                session_ordinal: row.session_ordinal(),
            }]
        );
    });
}

#[test]
fn an_intended_event_claim_is_marked_intended_and_dated() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let space = corpus.0.space;
        let source = corpus.seed("He plans the outing.", 42);
        let db = redb::Database::open(corpus.0.paths.records()).unwrap();
        let txn = corpus.0.graph_txn(&db, corpus.0.space);
        let predicate = Corpus::predicate(&txn, corpus.scope(space), RELATION);
        let entity = corpus.entity(&txn, space, NAME, source);
        let recorded_at = Corpus::source(&txn, source).ingested_at;
        let event_at = recorded_at + 86_400_000_000_000;
        let mut statement = Corpus::statement(
            entity,
            predicate,
            source,
            "hiking",
            recorded_at,
            Some(event_at),
        );
        statement.modality = ClaimModality::Intended;
        let intended = corpus.insert(&txn, &statement, source);
        corpus.0.publish(txn, corpus.0.space);
        drop(db);

        let query = corpus
            .prepare(space, request(QUESTION, ""))
            .await
            .unwrap()
            .with_statement_search(Arc::new(StatementCandidates::new([intended])));
        let frame = corpus.execute(space, query, None).unwrap();
        let claim = hit_claim(&frame, source, "hiking");
        assert_eq!(claim.modality, brain_core::nodes::Modality::Intended);
        assert_eq!(claim.kind, ClaimKindWire::Event);
        assert_eq!(claim.event_at_unix_nanos, Some(event_at));
        assert_eq!(claim.relation.label, RELATION);
        assert_eq!(claim.relation.class, RelationClassWire::Declared);
    });
}

/// How a later claim displaced an earlier one in its cell.
#[derive(Clone, Copy)]
enum Displacement {
    /// The later claim, in force from 4, was written into the cell.
    Written,
    /// As `Written`, told by the memory that told the earlier claim too.
    WrittenByEarlier,
    /// An explicit correction names the earlier claim; the later claim
    /// takes effect only at `from`.
    CorrectedFrom(u64),
}

/// A cell whose claim told by `told_earlier` (in force from 2, recorded at
/// 2) a later claim told by `source` (recorded at 4) displaced: the corpus
/// and both memories.
async fn displaced_cell(displacement: Displacement) -> (Corpus, MemoryId, MemoryId) {
    let corpus = Corpus::new();
    let told_earlier = corpus.seed("A quiet day.", 42);
    let source = corpus.seed("A busy day.", 42);
    let space = corpus.0.space;
    let db = redb::Database::open(corpus.0.paths.records()).unwrap();
    let txn = corpus.0.graph_txn(&db, corpus.0.space);
    let scope = corpus.scope(space);
    let predicate = predicate_intern(
        &txn,
        DeclScope::space("facts", scope.space_id_bytes),
        "assignment",
        Some(StatementKind::Fact),
        ObjectConstraint::ANY,
        1,
        "",
        true,
        1,
    )
    .unwrap();
    let entity = corpus.entity(&txn, space, NAME, told_earlier);
    corpus.mention(&txn, entity, source, NAME);
    let mut earlier = Corpus::statement(entity, predicate, told_earlier, "receiving", 2, None);
    earlier.valid_from_unix_nanos = Some(2);
    let earlier = corpus.insert(&txn, &earlier, told_earlier);
    corpus.0.publish_at(txn, space, 2);
    let txn = corpus.0.graph_txn(&db, space);
    let mut later = Corpus::statement(entity, predicate, source, "shipping", 4, None);
    match displacement {
        Displacement::Written => {
            later.valid_from_unix_nanos = Some(4);
            corpus.insert(&txn, &later, source);
        }
        Displacement::WrittenByEarlier => {
            let mut later = Corpus::statement(entity, predicate, told_earlier, "shipping", 4, None);
            later.valid_from_unix_nanos = Some(4);
            corpus.insert(&txn, &later, told_earlier);
        }
        Displacement::CorrectedFrom(from) => {
            later.valid_from_unix_nanos = Some(from);
            statement_supersede(&txn, scope, SessionId::from(42), earlier, &later, 4).unwrap();
        }
    }
    corpus.0.publish_at(txn, space, 4);
    drop(db);
    (corpus, told_earlier, source)
}

#[test]
fn a_claim_a_later_one_displaced_is_reported_superseded_and_its_successor_current() {
    run_in_glommio(|| async {
        let ask = |as_of: Option<u64>| RecallRequest {
            as_of_record_time_unix_nanos: as_of,
            ..request("assignment", NAME)
        };

        // The successor is in force today: it answers, current, and the
        // claim it displaced holds at no instant a present read sees, so
        // that claim brings its memory to no lane. That memory still
        // mentions the cell's holder, but a mention is no evidence of the
        // relation the cue asks, so it is not recalled. As of a record time
        // before the successor was recorded, the earlier claim was current.
        let (corpus, told_earlier, source) = displaced_cell(Displacement::Written).await;
        let frame = corpus.recall(ask(None), None).await.unwrap();
        assert_eq!(
            hit_claim(&frame, source, "shipping").currency,
            ClaimCurrencyWire::Current
        );
        assert!(frame
            .memories
            .iter()
            .all(|hit| hit.memory_id != told_earlier.raw()));
        let frame = corpus.recall(ask(Some(3)), None).await.unwrap();
        let claim = hit_claim(&frame, told_earlier, "receiving");
        assert_eq!(claim.currency, ClaimCurrencyWire::Current);
        assert_eq!(claim.relation.label, "assignment");

        // A correction that takes effect only later: the displaced claim
        // still holds today, answers, and is reported superseded.
        let later = u64::MAX / 2;
        let (corpus, told_earlier, _) = displaced_cell(Displacement::CorrectedFrom(later)).await;
        let frame = corpus.recall(ask(None), None).await.unwrap();
        let claim = hit_claim(&frame, told_earlier, "receiving");
        assert_eq!(claim.currency, ClaimCurrencyWire::Superseded);
        assert_eq!(claim.relation.label, "assignment");
    });
}

/// What became of a claim whose occurred time lies inside a recall's window.
#[derive(Clone, Copy, Debug)]
enum OccurredClaim {
    Live,
    /// Superseded by an explicit correction recorded later.
    Superseded,
    /// Marked superseded with no record-time end.
    WithdrawnUndated,
}

const OCCURRED_DAY: i64 = 1_700_000_000_000_000_000;
const DAY_NANOS: i64 = 86_400_000_000_000;

/// Two tellings the cue ranks alike; the lower-ranked one cites a claim
/// that occurred on [`OCCURRED_DAY`], left as `fate` says. Returns whether
/// that telling leads a recall windowed on the day, as of `as_of` (an
/// offset from when the tellings were recorded).
async fn occurred_claim_leads(fate: OccurredClaim, as_of: Option<u64>) -> bool {
    const TELLINGS: [&str; 2] = [
        "Okoro serviced pump station P7 intake.",
        "Okoro serviced pump station P7 outlet.",
    ];
    let cue = "Okoro pump station P7";
    let ask = |window: bool, as_of: Option<u64>| RecallRequest {
        time_window: window.then_some(brain_protocol::ops::memory::RecallTimeWindowWire {
            from_unix_nanos: Some(OCCURRED_DAY),
            until_unix_nanos: Some(OCCURRED_DAY + DAY_NANOS),
            reference_unix_nanos: None,
        }),
        as_of_record_time_unix_nanos: as_of,
        ..request(cue, "")
    };
    let order = |frame: &RecallResponseFrame| -> Vec<u128> {
        frame.memories.iter().map(|hit| hit.memory_id).collect()
    };
    let seed = |corpus: &Corpus| TELLINGS.map(|text| corpus.seed(text, 42));

    // The cue's own order, from the same tellings with no claim.
    let probe = Corpus::new();
    let probed = seed(&probe);
    let unwindowed = order(&probe.recall(ask(false, None), None).await.unwrap());
    assert_eq!(unwindowed.len(), 2, "the cue ranks both tellings");
    let lower_at = probed
        .iter()
        .position(|telling| telling.raw() == unwindowed[1])
        .unwrap();

    let corpus = Corpus::new();
    let space = corpus.0.space;
    let lower = seed(&corpus)[lower_at];
    let db = redb::Database::open(corpus.0.paths.records()).unwrap();
    let recorded = Corpus::source_recorded_at(&db, lower);
    let txn = corpus.0.graph_txn(&db, space);
    let scope = corpus.scope(space);
    let predicate = Corpus::predicate(&txn, scope, RELATION);
    let entity = corpus.entity(&txn, space, NAME, lower);
    let mut serviced = Corpus::statement(entity, predicate, lower, "intake", recorded, None);
    serviced.occurred =
        brain_core::OccurredTime::new(OCCURRED_DAY, Some(OCCURRED_DAY + DAY_NANOS), false);
    let claim = corpus.insert(&txn, &serviced, lower);
    if let OccurredClaim::WithdrawnUndated = fate {
        let mut rows = txn.open_statement_rows_mut().unwrap();
        let mut row = rows.get(claim.to_bytes()).unwrap().unwrap().value();
        row.currency = currency_byte::SUPERSEDED;
        row.superseded_by_bytes = Some(StatementId::new().to_bytes());
        rows.put_graph_row(&claim.to_bytes(), &row).unwrap();
    }
    corpus.0.publish_at(txn, space, recorded + 1);
    if let OccurredClaim::Superseded = fate {
        let txn = corpus.0.graph_txn(&db, space);
        let correction = Corpus::statement(entity, predicate, lower, "outlet", recorded + 3, None);
        statement_supersede(
            &txn,
            scope,
            SessionId::from(42),
            claim,
            &correction,
            recorded + 3,
        )
        .unwrap();
        corpus.0.publish_at(txn, space, recorded + 3);
    }
    drop(db);

    let as_of = as_of.map(|offset| recorded + offset);
    let windowed = order(&corpus.recall(ask(true, as_of), None).await.unwrap());
    assert!(
        windowed.contains(&lower.raw()),
        "{fate:?}: the window removes nothing"
    );
    windowed[0] == lower.raw()
}

#[test]
fn only_a_claim_the_read_admits_promotes_its_memory_into_the_window() {
    run_in_glommio(|| async {
        assert!(occurred_claim_leads(OccurredClaim::Live, None).await);
        assert!(!occurred_claim_leads(OccurredClaim::Superseded, None).await);
        assert!(!occurred_claim_leads(OccurredClaim::WithdrawnUndated, None).await);
        // As of a record time before the correction, the claim was live.
        assert!(occurred_claim_leads(OccurredClaim::Superseded, Some(2)).await);
    });
}

#[test]
fn a_memory_citing_a_displaced_claim_and_its_successor_is_recalled_through_the_live_one() {
    run_in_glommio(|| async {
        // One memory told both values; the displaced claim stops being a
        // route to it, the live claim still is.
        let (corpus, told_both, _) = displaced_cell(Displacement::WrittenByEarlier).await;
        let frame = corpus
            .recall(request("assignment", NAME), None)
            .await
            .unwrap();
        let claim = hit_claim(&frame, told_both, "shipping");
        assert_eq!(claim.currency, ClaimCurrencyWire::Current);
        let hit = frame
            .memories
            .iter()
            .find(|hit| hit.memory_id == told_both.raw())
            .unwrap();
        assert!(hit
            .contributing_retrievers
            .contains(&RetrieverNameWire::Statement));
    });
}

/// Avery North's `count` interests, each told by its own memory, and the
/// first of those memories.
async fn interests(corpus: &Corpus, count: usize) -> Vec<MemoryId> {
    interests_named(corpus, count, |index| format!("topic {index}")).await
}

/// Avery North's `count` interests, the `index`th named `interest(index)`,
/// each told by its own memory.
async fn interests_named(
    corpus: &Corpus,
    count: usize,
    interest: impl Fn(usize) -> String,
) -> Vec<MemoryId> {
    let space = corpus.0.space;
    let sources: Vec<MemoryId> = (0..count)
        .map(|index| corpus.seed(&format!("He enjoyed topic {index}."), 42))
        .collect();
    let db = redb::Database::open(corpus.0.paths.records()).unwrap();
    let txn = corpus.0.graph_txn(&db, corpus.0.space);
    let predicate = Corpus::predicate(&txn, corpus.scope(space), RELATION);
    let entity = corpus.entity(&txn, space, NAME, sources[0]);
    for (index, source) in sources.iter().enumerate() {
        corpus.mention(&txn, entity, *source, NAME);
        corpus.fact(&txn, entity, predicate, *source, &interest(index));
    }
    corpus.0.publish(txn, corpus.0.space);
    sources
}

#[test]
fn a_cue_naming_a_holder_and_a_relation_returns_the_holders_members_as_a_set() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let sources = interests(&corpus, 2).await;

        let frame = corpus.recall(request(QUESTION, ""), None).await.unwrap();
        assert_eq!(frame.sets.len(), 1);
        let set = &frame.sets[0];
        assert_eq!(set.holder().name.as_deref(), Some(NAME));
        assert_eq!(set.spans().len(), 1);
        assert!(!set.spans()[0].relaxed);
        assert_eq!(set.spans()[0].readings[0].label, RELATION);
        assert_eq!(
            set.spans()[0].readings[0].kind,
            SetReadingKindWire::Relation
        );
        assert_eq!(set.total(), 2);
        assert_eq!(set.truncation(), None);
        let mut told: Vec<u128> = set
            .members()
            .iter()
            .map(|member| {
                assert_eq!(member.claim().currency, ClaimCurrencyWire::Current);
                assert_eq!(member.claim().relation.label, RELATION);
                assert_eq!(member.role(), MemberRoleWire::Object);
                assert_eq!(member.occurrences().len(), 1);
                assert_eq!(member.occurrence_total(), 1);
                let memory = member.occurrences()[0].memory_id;
                match member.evidence() {
                    MemberEvidenceWire::Hit { rank } => {
                        assert_eq!(frame.memories[*rank as usize].memory_id, memory);
                    }
                    MemberEvidenceWire::Quote { memory_id, text } => {
                        assert_eq!(*memory_id, memory);
                        assert!(text.as_str().starts_with("He enjoyed topic"));
                    }
                }
                memory
            })
            .collect();
        told.sort_unstable();
        let mut expected: Vec<u128> = sources.iter().map(|source| source.raw()).collect();
        expected.sort_unstable();
        assert_eq!(told, expected);

        let unheld = corpus.recall(request(RELATION, ""), None).await.unwrap();
        assert!(
            unheld.sets.is_empty(),
            "a cue binding no holder plans no set"
        );
    });
}

fn cbor_len<T: serde::Serialize>(value: &T) -> usize {
    brain_protocol::ops::memory::encoded_len(value)
}

#[test]
fn a_set_larger_than_the_page_lists_every_member_past_it_with_an_exact_total() {
    run_in_glommio(|| async {
        let corpus = Corpus::new();
        let count = 120;
        interests(&corpus, count).await;

        let frame = corpus.recall(request(QUESTION, ""), None).await.unwrap();
        assert_eq!(frame.sets.len(), 1);
        let set = &frame.sets[0];
        assert_eq!(set.total() as usize, count, "the total counts every member");
        assert_eq!(set.members().len(), count, "the payload holds them all");
        assert_eq!(set.truncation(), None);
    });
}

/// The frame's evidence is complete only when its sets are listed in full:
/// a set whose members outgrow what one recall reads is listed short of its
/// total, the frame reports its evidence incomplete, and its only gap names
/// that set's holder; a set listed in full leaves the evidence complete with
/// no gap.
#[test]
fn a_set_listed_short_of_its_total_leaves_the_evidence_incomplete() {
    const WHOLE: usize = 300;
    const SHORT: usize = 12;
    fn gaps(frame: &RecallResponseFrame) -> &[RecallTraceGap] {
        &frame
            .trace
            .as_ref()
            .expect("the recall is traced")
            .resolution
            .gaps
    }
    run_in_glommio(|| async move {
        let whole = Corpus::new();
        interests(&whole, WHOLE).await;
        let frame = whole.recall(request(QUESTION, ""), None).await.unwrap();
        assert_eq!(frame.sets.len(), 1);
        assert_eq!(frame.sets[0].members().len(), WHOLE);
        assert_eq!(frame.sets[0].truncation(), None);
        assert!(gaps(&frame).is_empty());
        assert!(
            frame.evidence_complete,
            "a set listed in full keeps the evidence complete"
        );

        // Values of 1 MiB each: more than one recall's text budget holds.
        let short = Corpus::new();
        let padding = "x".repeat(1 << 20);
        interests_named(&short, SHORT, |index| format!("topic {index} {padding}")).await;
        let query = short
            .prepare(short.0.space, request(QUESTION, ""))
            .await
            .unwrap();
        // Reading that much text outlasts the default test deadline in an
        // unoptimised build.
        let frame = short
            .execute_within(short.0.space, query, None, Duration::from_secs(120))
            .unwrap();
        assert_eq!(frame.sets.len(), 1);
        let set = &frame.sets[0];
        assert_eq!(set.total() as usize, SHORT);
        assert!(set.members().len() < SHORT, "the set is listed short");
        assert_eq!(set.truncation(), Some(SetTruncationWire::Budget));
        assert!(
            !frame.evidence_complete,
            "a short listing is incomplete evidence"
        );
        assert_eq!(
            gaps(&frame),
            &[RecallTraceGap {
                item: RecallTraceDroppedId {
                    kind: RankedItemKindWire::Entity,
                    id: u128::from_be_bytes(set.holder().id),
                },
                reason: Some(RecallTraceDropReason::SetIncomplete),
            }],
            "the short set's holder is the one gap"
        );
    });
}

proptest::proptest! {
    #![proptest_config(proptest::prelude::ProptestConfig::with_cases(12))]

    /// Whatever the set's size and the page's, the frame with its sets fits
    /// one response payload beside the envelope reserve, the total stays
    /// exact, and a listing is marked exactly when it is short.
    #[test]
    fn a_frame_with_its_sets_fits_one_payload_and_marks_exactly_a_short_listing(
        count in 2usize..120,
        max_results in 1u32..8,
    ) {
        run_in_glommio(move || async move {
            let corpus = Corpus::new();
            interests(&corpus, count).await;
            let frame = corpus
                .recall(
                    RecallRequest {
                        max_results,
                        ..request(QUESTION, "")
                    },
                    None,
                )
                .await
                .unwrap();
            assert!(
                cbor_len(&frame)
                    + brain_ops::handlers::recall::RECALL_ENVELOPE_RESERVE_BYTES
                    <= brain_protocol::MAX_PAYLOAD_BYTES
            );
            assert_eq!(frame.sets.len(), 1);
            for set in frame.sets.iter() {
                assert_eq!(set.total() as usize, count);
                let full = set.members().len() == count
                    && set.members().iter().all(|member| {
                        member.occurrences().len() as u32 == member.occurrence_total()
                    });
                assert_eq!(set.truncation().is_none(), full, "{set:?}");
            }
        });
    }
}

impl Corpus {
    /// Hard-forget `memory` as its committed FORGET applies to the records,
    /// cascade included.
    fn hard_forget(&self, memory: MemoryId) {
        use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};

        let db = brain_metadata::MetadataDb::open(self.0.paths.records()).unwrap();
        let payload = ForgetPayload {
            memory_id: memory,
            request_id: brain_core::RequestId::from([3; 16]),
            space_id: self.0.space,
            namespace_id: self.0.published.namespace(),
            mode: ForgetMode::Hard,
            reason: ForgetReason::ClientRequest,
        };
        let (lsn, at) = (1_000_000, self.0.ingested_at + 1);
        let txn = db.statement_write_txn().unwrap();
        let prior = db.forget_memory_in_txn(&txn, lsn, at, &payload).unwrap();
        brain_metadata::recovery::memory::cascade_space_forget(
            &txn,
            &payload,
            lsn,
            prior,
            at,
            db.forget_grace(),
        )
        .unwrap();
        txn.commit().unwrap();
    }
}

#[path = "recall/said_at_window.rs"]
mod said_at_window;
#[path = "recall/sets.rs"]
mod sets;
