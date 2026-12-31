//! Extractor worker — settlement guarantees.
//!
//! Every memory the writer enqueues onto the extractor channel is settled
//! by one worker cycle: its durable pipeline audit row records the outcome
//! (status, the failing tier's reason, the item counts admitted) and its
//! queue row leaves the queue.

use redb::ReadableTable;
use std::rc::Rc;
use std::sync::Arc;

use brain_core::ExtractorKind;
use brain_core::{ExtractorId, Memory as CoreMemory, MemoryId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_extractors::{
    ExtractedItem, ExtractionContext, ExtractionFuture, ExtractionResult, Extractor,
    ExtractorRegistry,
};
use brain_metadata::tables::extractor_audit::{
    pipeline_audit_entry, pipeline_status, record_extracted, tier_status, ExtractorItemCounts,
    ExtractorPipelineAuditEntry,
};
use brain_planner::SharedMetadataDb;
use brain_workers::{ExtractorWorker, Worker, WorkerContext};
use std::sync::atomic::AtomicBool;
use std::time::{SystemTime, UNIX_EPOCH};

// ---------------------------------------------------------------------------
// Fixture.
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

struct Fixture {
    metadata: SharedMetadataDb,
    extractor_tx: flume::Sender<brain_ops::ExtractorEnqueue>,
    worker: ExtractorWorker,
    ctx: WorkerContext,
    _tempdir: tempfile::TempDir,
}

impl Fixture {
    /// Make a memory eligible for the durable extractor cycle: write its
    /// `MEMORIES_TABLE` row and its text into `TEXTS_TABLE` and durably
    /// enqueue it, all in one commit (mirrors `apply_upsert_memory`), then
    /// nudge the worker's wakeup channel. The worker reads its work from the
    /// durable queue + TEXTS_TABLE, not from the channel payload.
    ///
    /// The memory row is not optional. The apply pass resolves a memory's
    /// owning scope and its mention subject from that row, so a queued memory
    /// with no row is abandoned with nothing extracted — which a test then
    /// reads as the pipeline dropping candidates. Real ENCODE always writes
    /// the row before it enqueues; a synthetic id has to be planted the same
    /// way, and [`seed_memory_row`] says so.
    fn enqueue(&self, memory_id: MemoryId, text: &str) {
        use brain_metadata::tables::memory::MEMORIES_TABLE;
        // A test that planted the row itself owns the space it chose, so this
        // fills a gap and never overwrites a choice.
        let already = {
            let rtxn = self.metadata.read_txn().unwrap();
            let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
            let hit = t.get(&memory_id.to_be_bytes()).unwrap();
            hit.is_some()
        };
        if !already {
            seed_memory_row(&self.metadata, memory_id, SpaceId::default());
        }
        let wtxn = self.metadata.write_txn().unwrap();
        let scope =
            brain_metadata::tables::memory_payload::keying_of_row_in_write(&wtxn, memory_id)
                .unwrap()
                .scope();
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &wtxn,
            self.metadata
                .subject_keys(scope)
                .as_deref()
                .map(|keys| keys as _),
            memory_id,
            text.as_bytes(),
        )
        .unwrap();
        brain_metadata::extraction_queue_enqueue(&wtxn, memory_id, now_unix_nanos()).unwrap();
        wtxn.commit().unwrap();
        // Wakeup hint only — contents ignored by the worker.
        let _ = self.extractor_tx.send((memory_id, Arc::from(text)));
    }
}

fn build_fixture_with_registry(registry: ExtractorRegistry) -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();
    let fx = brain_workers::test_support::shard_fixture(
        tempdir.path(),
        Arc::new(NopDispatcher) as Arc<dyn Dispatcher>,
    );
    // The store the worker reaches, not the shard store.
    let metadata = fx.tenant.clone();
    let ops = brain_ops::test_support::ops_context_for_tests_owning_tempdir(fx.executor)
        .with_extractor_registry(registry);
    let ops = Rc::new(ops);

    let (tx, rx) = flume::bounded::<brain_ops::ExtractorEnqueue>(64);
    let worker = ExtractorWorker::new(rx);

    let ctx = WorkerContext {
        ops,
        shutdown: Arc::new(AtomicBool::new(false)),
    };

    Fixture {
        metadata,
        extractor_tx: tx,
        worker,
        ctx,
        _tempdir: tempdir,
    }
}

fn make_memory_id(slot: u64) -> MemoryId {
    let mut b = [0u8; 16];
    b[8..16].copy_from_slice(&slot.to_be_bytes());
    MemoryId::from_be_bytes(b)
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

/// Seed a `MEMORIES_TABLE` row for `memory_id` owned by `space_id`, so the
/// worker's `memory_scope` / `memory_space_id` lookups resolve the real
/// owner instead of falling back to the system-scope default. Real ENCODE
/// always writes this row before enqueueing extraction work; a
/// synthetic test id needs it planted explicitly.
fn seed_memory_row(metadata: &SharedMetadataDb, memory_id: MemoryId, space_id: SpaceId) {
    use brain_core::{MemoryKind, NamespaceId, SessionId};
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    let row = MemoryMetadata::new_active(
        memory_id,
        NamespaceId::SYSTEM,
        space_id,
        SessionId(0),
        0,
        0,
        Some(
            brain_metadata::tables::memory::MemorySubject::new(
                brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
            )
            .expect("fixture subject is not the knowledge base"),
        ),
        brain_core::TrustTier::Observed,
        MemoryKind::Episodic,
        [0u8; 16],
        1.0,
        0,
        now_unix_nanos(),
    );
    let wtxn = metadata.write_txn().unwrap();
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
        t.insert(&memory_id.to_be_bytes(), &row).unwrap();
    }
    wtxn.commit().unwrap();
}

// ---------------------------------------------------------------------------
// Stub extractors. Empty-success exercises the happy decide_status
// path; pipeline-failure exercises the FAILURE pipeline_status path.
// ---------------------------------------------------------------------------

struct EmptySuccessStub {
    id: ExtractorId,
}

impl Extractor for EmptySuccessStub {
    fn id(&self) -> ExtractorId {
        self.id
    }
    fn kind(&self) -> ExtractorKind {
        ExtractorKind::Pattern
    }
    fn name(&self) -> &str {
        "test:empty_success"
    }
    fn run<'a>(
        &'a self,
        _ctx: &'a ExtractionContext<'a>,
        _mem: &'a CoreMemory,
    ) -> ExtractionFuture<'a> {
        Box::pin(async { ExtractionResult::success(Vec::<ExtractedItem>::new(), 0, 0) })
    }
}

struct PipelineFailureStub {
    id: ExtractorId,
}

impl Extractor for PipelineFailureStub {
    fn id(&self) -> ExtractorId {
        self.id
    }
    fn kind(&self) -> ExtractorKind {
        ExtractorKind::Pattern
    }
    fn name(&self) -> &str {
        "test:pipeline_failure"
    }
    fn run<'a>(
        &'a self,
        _ctx: &'a ExtractionContext<'a>,
        _mem: &'a CoreMemory,
    ) -> ExtractionFuture<'a> {
        Box::pin(async { ExtractionResult::failure("forced failure", 0, 0) })
    }
}

// ---------------------------------------------------------------------------
// Helpers.
// ---------------------------------------------------------------------------

/// Drive `worker.run_cycle` to completion.
///
/// The cycle reaches `brain_ops::embedding`, which offloads onto
/// `brain_blocking::spawn(..)`. `glommio::executor()` resolves
/// through a scoped thread-local and panics on a thread that has no executor,
/// so the engine future has to be polled inside one. `LocalExecutor::run`
/// drives it on *this* thread and imposes no `Send`/`'static` bound, which is
/// what lets the `!Send` fixture be borrowed straight across. Nothing Tokio is
/// awaited inside the cycle, so blocking the current-thread test runtime for
/// its duration is safe.
async fn run_cycle(fixture: &Fixture) -> usize {
    glommio::LocalExecutor::default()
        .run(fixture.worker.run_cycle(&fixture.ctx))
        .unwrap()
}

/// The durable pipeline audit row the cycle recorded for `memory_id`.
fn audit_row(metadata: &SharedMetadataDb, memory_id: MemoryId) -> ExtractorPipelineAuditEntry {
    let rtxn = metadata.read_txn().unwrap();
    pipeline_audit_entry(&rtxn, memory_id)
        .unwrap()
        .expect("a settled memory has a pipeline audit row")
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// A clean pipeline run records a `SUCCESS` audit row with zero counts and
/// no reason: a reason on a succeeded row would be a false alarm.
#[tokio::test(flavor = "current_thread")]
async fn a_clean_run_records_a_succeeded_audit_row_without_a_reason() {
    let mut registry = ExtractorRegistry::new();
    registry.register(Arc::new(EmptySuccessStub {
        id: ExtractorId::from(1),
    }));
    let fixture = build_fixture_with_registry(registry);

    let memory_id = make_memory_id(42);
    fixture.enqueue(memory_id, "hello world");

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);

    let row = audit_row(&fixture.metadata, memory_id);
    assert_eq!(row.status, pipeline_status::SUCCESS);
    assert_eq!(row.item_counts.entities, 0);
    assert_eq!(row.item_counts.statements, 0);
    assert_eq!(row.item_counts.relations, 0);
    assert!(
        row.status_reason.is_empty(),
        "a succeeded extraction must carry no failure reason; got {:?}",
        row.status_reason,
    );
    assert!(!queue_contains(&fixture.metadata, memory_id));
}

/// A run whose every tier fails records a `FAILURE` audit row that carries
/// the failing tier's own reason: zero counts and a failed byte describe
/// every way extraction can break, and only the reason says which one did.
#[tokio::test(flavor = "current_thread")]
async fn failing_tiers_record_a_failed_audit_row_with_the_tier_reason() {
    let mut registry = ExtractorRegistry::new();
    registry.register(Arc::new(PipelineFailureStub {
        id: ExtractorId::from(2),
    }));
    let fixture = build_fixture_with_registry(registry);

    let memory_id = make_memory_id(43);
    fixture.enqueue(memory_id, "broken pipeline");

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);

    let row = audit_row(&fixture.metadata, memory_id);
    assert_eq!(row.status, pipeline_status::FAILURE);
    assert_eq!(row.item_counts.entities, 0);
    assert_eq!(row.item_counts.statements, 0);
    assert_eq!(row.item_counts.relations, 0);
    assert!(
        row.status_reason.contains("forced failure"),
        "the failing tier's reason must reach the audit row; got {:?}",
        row.status_reason,
    );
}

/// End-to-end: admission takes entities only from cited classifier
/// detections of declared types. A pattern extractor declared in the schema
/// language, persisted as an extractor definition, materialised from that
/// row and driven through a full worker cycle, matches spans but mints no
/// entity, and the memory still settles successfully.
#[tokio::test(flavor = "current_thread")]
async fn pattern_extractor_mentions_mint_no_entities() {
    let schema = brain_protocol::schema::parse_schema(
        r"define extractor entity_mentions {
    kind: pattern
    target: entity_or_statement
    patterns [
        /\b([A-Z]\.\s*[A-Z][a-z]+)\b/
    ]
    confidence: 0.7
}",
    )
    .expect("pattern extractor declaration parses");
    let ast = schema
        .items
        .into_iter()
        .find_map(|item| match item {
            brain_protocol::schema::SchemaItem::Extractor(ext) => Some(ext),
            _ => None,
        })
        .expect("the declaration names an extractor");
    let pattern_def = brain_metadata::tables::extractor::ExtractorDefinition::new(
        ExtractorId::from(1),
        "fixture".into(),
        "entity_mentions".into(),
        ExtractorKind::Pattern,
        1,
        serde_json::to_vec(&ast).expect("definition blob"),
        0,
    );
    let pattern = brain_extractors::materialize_pattern_extractor(&pattern_def)
        .expect("materialize declared pattern extractor");
    let mut registry = ExtractorRegistry::new();
    registry.register(Arc::new(pattern));

    let fixture = build_fixture_with_registry(registry);

    let memory_id = make_memory_id(99);
    fixture.enqueue(
        memory_id,
        "P. Sharma joined Stripe as a Senior Engineer in San Francisco",
    );

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);

    let row = audit_row(&fixture.metadata, memory_id);
    assert_eq!(
        row.item_counts.entities, 0,
        "a pattern extractor is not a classifier source; status={}",
        row.status,
    );
    assert_eq!(row.status, pipeline_status::SUCCESS);
}

/// Gated shard-faithful reproduction: build the registry with ALL
/// THREE tiers exactly as `brain-server` does — seeded defs + the
/// real classifier model + an entity-type-qname snapshot read from the
/// seeded DB — then drive a full cycle. This is the closest a test
/// can get to the live shard short of booting the server. If this
/// yields `entities=0`, the bug lives in the cross-tier wiring.
#[tokio::test(flavor = "current_thread")]
#[ignore = "requires BRAIN_NER_MODEL_PATH pointing at a local classifier checkpoint directory"]
async fn shard_registry_with_real_classifier_persists_entities() {
    use brain_extractors::{ClassifierConfig, LocalClassifier, MaterializeDeps};
    use redb::ReadableTable;
    use std::path::PathBuf;

    let model_path: PathBuf = std::env::var("BRAIN_NER_MODEL_PATH")
        .expect("set BRAIN_NER_MODEL_PATH")
        .into();

    // Build a fixture (seeds the system schema), then construct the
    // registry the way the shard does.
    let fixture = build_fixture_with_registry(ExtractorRegistry::new());
    let (defs, entity_type_qnames) = {
        let rtxn = fixture.metadata.read_txn().unwrap();
        let defs = brain_metadata::extractor_list(&rtxn).expect("extractor_list");
        let t = rtxn
            .open_table(brain_metadata::tables::entity_type::ENTITY_TYPES_TABLE)
            .unwrap();
        let mut rows: Vec<(u32, String)> = Vec::new();
        for entry in t.iter().unwrap() {
            let (k, v) = entry.unwrap();
            rows.push((k.value(), v.value().name));
        }
        rows.sort_by_key(|(id, _)| *id);
        let qnames: Vec<String> = rows
            .into_iter()
            .map(|(_, name)| format!("brain:{name}"))
            .collect();
        (defs, qnames)
    };
    assert!(
        !entity_type_qnames.is_empty(),
        "system schema must seed entity types for the classifier labels",
    );

    let model = LocalClassifier::load(&ClassifierConfig::with_model_path(model_path))
        .expect("load classifier");
    let deps = MaterializeDeps {
        llm_max_tokens: None,
        classifier_model: Some(Arc::new(model)),
        classifier_offload: None,
        credential_resolver: None,
        llm_cache: None,
    };
    let (registry, errors) = brain_extractors::build_registry_from_definitions(&defs, &deps);
    assert!(errors.is_empty(), "registry build errors: {errors:?}");
    assert_eq!(
        registry.iter_enabled().count(),
        3,
        "expected 3 enabled tiers"
    );

    // Rebuild the fixture with this registry (fresh seeded DB).
    let fixture = build_fixture_with_registry(registry);
    let memory_id = make_memory_id(123);
    fixture.enqueue(
        memory_id,
        "P. Sharma joined Stripe as a Senior Engineer in San Francisco",
    );

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);

    let row = audit_row(&fixture.metadata, memory_id);
    assert!(
        row.item_counts.entities > 0,
        "shard-faithful registry yielded zero entities (status={})",
        row.status,
    );
}

/// Read the durable extraction-queue depth.
fn queue_len(metadata: &SharedMetadataDb) -> u64 {
    let rtxn = metadata.read_txn().unwrap();
    brain_metadata::extraction_queue_len(&rtxn).unwrap()
}

/// Whether the durable queue holds a row for `memory_id`.
fn queue_contains(metadata: &SharedMetadataDb, memory_id: MemoryId) -> bool {
    let rtxn = metadata.read_txn().unwrap();
    brain_metadata::extraction_queue_drain(&rtxn, 1024)
        .unwrap()
        .iter()
        .any(|(id, _)| *id == memory_id)
}

/// After a memory's extraction commits, the worker removes its durable
/// `EXTRACTION_QUEUE_TABLE` row so a later cycle doesn't re-drain it.
/// The audit gate would prevent re-extraction anyway, but a stale row
/// would make the queue grow without bound.
#[tokio::test(flavor = "current_thread")]
async fn drained_memory_removes_its_queue_row() {
    let mut registry = ExtractorRegistry::new();
    registry.register(Arc::new(EmptySuccessStub {
        id: ExtractorId::from(1),
    }));
    let fixture = build_fixture_with_registry(registry);

    let memory_id = make_memory_id(77);
    fixture.enqueue(memory_id, "remove me after extraction");
    assert_eq!(queue_len(&fixture.metadata), 1, "row enqueued");

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);

    assert!(
        !queue_contains(&fixture.metadata, memory_id),
        "extracted memory's queue row must be removed",
    );
    assert_eq!(queue_len(&fixture.metadata), 0, "queue drained empty");
}

/// A drained memory that already has an audit row (a stale queue row
/// left by, e.g., a crash between the extraction commit and the queue
/// remove) is removed on the next cycle via the audit-gate path —
/// WITHOUT re-running extraction. Pins the resumable-cleanup contract.
#[tokio::test(flavor = "current_thread")]
async fn already_audited_memory_removes_stale_queue_row_without_reextracting() {
    // A stub that PANICS if invoked — proves the audit gate short-
    // circuits before any tier runs.
    struct NeverRunStub;
    impl Extractor for NeverRunStub {
        fn id(&self) -> ExtractorId {
            ExtractorId::from(9)
        }
        fn kind(&self) -> ExtractorKind {
            ExtractorKind::Pattern
        }
        fn name(&self) -> &str {
            "test:never_run"
        }
        fn run<'a>(
            &'a self,
            _ctx: &'a ExtractionContext<'a>,
            _mem: &'a CoreMemory,
        ) -> ExtractionFuture<'a> {
            Box::pin(async { panic!("extraction must not run for an already-audited memory") })
        }
    }

    let mut registry = ExtractorRegistry::new();
    registry.register(Arc::new(NeverRunStub));
    let fixture = build_fixture_with_registry(registry);

    let memory_id = make_memory_id(88);

    // Pre-seed an audit row (memory already extracted) AND a stale
    // durable queue row + text (the row that a crash would leave).
    {
        let wtxn = fixture.metadata.write_txn().unwrap();
        let entry = ExtractorPipelineAuditEntry::new(
            memory_id,
            now_unix_nanos(),
            pipeline_status::SUCCESS,
            String::new(),
            tier_status::ABSENT,
            tier_status::ABSENT,
            tier_status::ABSENT,
            ExtractorItemCounts::zero(),
            0,
        );
        record_extracted(&wtxn, &entry).unwrap();
        wtxn.commit().unwrap();
    }
    fixture.enqueue(memory_id, "stale queue row, already audited");
    assert_eq!(queue_len(&fixture.metadata), 1, "stale row present");

    // The cycle must take the AlreadyExtracted branch (NeverRunStub
    // would panic otherwise) and clean up the stale row.
    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);

    assert!(
        !queue_contains(&fixture.metadata, memory_id),
        "stale queue row must be removed via the audit-gate cleanup path",
    );
    assert_eq!(queue_len(&fixture.metadata), 0);
}
