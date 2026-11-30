//! Extractor worker — `StageCompleted` publish guarantees.
//!
//! Pins the wait-for-extraction contract: for every memory that
//! the writer enqueues onto the extractor channel, the worker
//! publishes exactly one `StageCompleted{Extractor}` envelope on
//! the per-shard event bus before the cycle ends. The earlier
//! cycle structure could drop the publish on the
//! skip-already-extracted branch and on the audit-failure-during-
//! apply-failure branch; this test file freezes the corrected
//! behavior.

use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use brain_core::ExtractorKind;
use brain_core::{ExtractorId, Memory as CoreMemory, MemoryId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_extractors::{
    ExtractedItem, ExtractionContext, ExtractionFuture, ExtractionResult, Extractor,
    ExtractorRegistry,
};
use brain_llm::client::{model_id_hash, LlmFuture};
use brain_llm::{LlmClient, LlmRequest, LlmResponse};
use brain_metadata::llm_cache::LlmCacheDb;
use brain_metadata::tables::extractor_audit::{
    pipeline_status, record_extracted, tier_status, ExtractorItemCounts,
    ExtractorPipelineAuditEntry,
};
use brain_ops::OpsContext;
use brain_planner::SharedMetadataDb;
use brain_protocol::shared::enums::{
    EventType, StageAuditStatus, StageHypePayload, StageKind, StageOutcome, StagePayload,
};
use brain_workers::{ExtractorWorker, HypeGenerator, Worker, WorkerContext};
use parking_lot::{Mutex as PLMutex, RwLock as PLRwLock};
use std::sync::atomic::AtomicBool;
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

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
    ops: Rc<OpsContext>,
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
            t.get(&memory_id.to_be_bytes()).unwrap().is_some()
        };
        if !already {
            seed_memory_row(&self.metadata, memory_id, SpaceId::default());
        }
        let wtxn = self.metadata.write_txn().unwrap();
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &wtxn,
            self.metadata.subject_keys(),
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

/// Builds a [`HypeGenerator`] over a store and a shard root the fixture owns.
type HypeFactory<'a> = &'a dyn Fn(
    brain_planner::executor::context::NamespaceStores,
    &tempfile::TempDir,
) -> HypeGenerator;

fn build_fixture_with_registry(registry: ExtractorRegistry) -> Fixture {
    build_fixture_with_registry_and_hype(registry, None)
}

/// Same as [`build_fixture_with_registry`], plus optionally wires a
/// [`HypeGenerator`] onto the worker so `run_cycle`'s trailing
/// `run_hype_pass` actually generates (rather than silently no-op'ing
/// with `worker.hype = None`).
///
/// The generator is built from a closure rather than handed in ready-made: it
/// has to be rooted in **this** fixture's resolver, the one the worker's own
/// lookups reach. A generator over a resolver of its own writes its questions
/// where nothing reads them, and resolves a memory's owning space from a
/// table that has no row for it.
fn build_fixture_with_registry_and_hype(
    registry: ExtractorRegistry,
    hype: Option<HypeFactory<'_>>,
) -> Fixture {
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
    let mut worker = ExtractorWorker::new(rx);
    if let Some(build_hype) = hype {
        worker = worker.with_hype(build_hype(ops.executor.stores.clone(), &tempdir));
    }

    let ctx = WorkerContext {
        ops: ops.clone(),
        shutdown: Arc::new(AtomicBool::new(false)),
    };

    Fixture {
        ops,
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
/// always writes this row before enqueueing extraction/HyPE work; a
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
    fn extractor_version(&self) -> u32 {
        1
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
    fn extractor_version(&self) -> u32 {
        1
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
/// `glommio::executor().spawn_blocking(..)`. `glommio::executor()` resolves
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

/// Collect every event currently sitting on the bus receiver. Returns
/// after the first `Empty` to keep the tests bounded.
fn drain_bus(
    rx: &mut tokio::sync::broadcast::Receiver<brain_ops::EventEnvelope>,
) -> Vec<brain_ops::EventEnvelope> {
    let mut out = Vec::new();
    loop {
        match rx.try_recv() {
            Ok(env) => out.push(env),
            Err(tokio::sync::broadcast::error::TryRecvError::Empty) => break,
            Err(tokio::sync::broadcast::error::TryRecvError::Closed) => break,
            Err(tokio::sync::broadcast::error::TryRecvError::Lagged(_)) => continue,
        }
    }
    out
}

fn stage_completed_for(
    events: &[brain_ops::EventEnvelope],
    memory_id: MemoryId,
) -> Vec<&brain_ops::EventEnvelope> {
    events
        .iter()
        .filter(|e| e.event_type == EventType::StageCompleted && e.memory_id == memory_id)
        .collect()
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// A single successful drain publishes exactly one
/// `StageCompleted{Extractor, Ok}` event with zero counts and
/// `audit_status = Succeeded`. Regression coverage: the happy path
/// must always publish.
#[tokio::test(flavor = "current_thread")]
async fn drain_success_publishes_one_ok_event() {
    let mut registry = ExtractorRegistry::new();
    registry.register(Arc::new(EmptySuccessStub {
        id: ExtractorId::from(1),
    }));
    let fixture = build_fixture_with_registry(registry);
    let mut rx = fixture.ops.events.receiver();

    let memory_id = make_memory_id(42);
    fixture.enqueue(memory_id, "hello world");

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);

    // Yield once so the broadcast receiver sees the publish. The
    // broadcast channel delivers synchronously but a `tokio::yield_now`
    // is cheap insurance.
    tokio::time::sleep(Duration::from_millis(0)).await;

    let events = drain_bus(&mut rx);
    let stage = stage_completed_for(&events, memory_id);
    assert_eq!(
        stage.len(),
        1,
        "expected exactly one StageCompleted for memory; got {}",
        stage.len(),
    );
    let env = stage[0];
    assert_eq!(env.stage_kind, Some(StageKind::Extractor));
    assert_eq!(env.stage_outcome, Some(StageOutcome::Ok));
    match env.stage_payload.as_ref().expect("payload populated") {
        StagePayload::Extractor(p) => {
            assert_eq!(p.entity_count, 0);
            assert_eq!(p.statement_count, 0);
            assert_eq!(p.relation_count, 0);
            assert_eq!(p.audit_status, StageAuditStatus::Succeeded);
            // The other half of the contract: a clean pass says nothing.
            // A reason on a `Succeeded` row would be a false alarm an
            // operator has to chase, so the field's emptiness here is as
            // load-bearing as its content on a failure.
            assert!(
                p.error_message.is_empty(),
                "a succeeded extraction must carry no failure reason; got {:?}",
                p.error_message,
            );
        }
        other => panic!("unexpected stage payload: {other:?}"),
    }
}

/// A drain whose pipeline run reports `Failure` from every tier
/// publishes exactly one `StageCompleted{Extractor, Failed}` event
/// with `audit_status = Failed`. The apply path itself succeeds
/// (writes a FAILURE audit row); the publish reflects the audit
/// byte. Regression coverage: failure outcomes still publish once.
#[tokio::test(flavor = "current_thread")]
async fn drain_pipeline_failure_publishes_one_failed_event() {
    let mut registry = ExtractorRegistry::new();
    registry.register(Arc::new(PipelineFailureStub {
        id: ExtractorId::from(2),
    }));
    let fixture = build_fixture_with_registry(registry);
    let mut rx = fixture.ops.events.receiver();

    let memory_id = make_memory_id(43);
    fixture.enqueue(memory_id, "broken pipeline");

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);
    tokio::time::sleep(Duration::from_millis(0)).await;

    let events = drain_bus(&mut rx);
    let stage = stage_completed_for(&events, memory_id);
    assert_eq!(
        stage.len(),
        1,
        "expected exactly one StageCompleted for memory; got {}",
        stage.len(),
    );
    let env = stage[0];
    assert_eq!(env.stage_outcome, Some(StageOutcome::Failed));
    match env.stage_payload.as_ref().expect("payload populated") {
        StagePayload::Extractor(p) => {
            assert_eq!(p.audit_status, StageAuditStatus::Failed);
            assert_eq!(p.entity_count, 0);
            assert_eq!(p.statement_count, 0);
            assert_eq!(p.relation_count, 0);
            // The tier's own words, carried the whole way out: the stub
            // fails with "forced failure", `decide_status` folds that into
            // the audit reason, and the published payload must repeat it.
            // Three zero counts and a `Failed` byte describe every way
            // extraction can break; this is the only field that says which
            // one happened.
            assert!(
                p.error_message.contains("forced failure"),
                "the failing tier's reason must reach the published payload; got {:?}",
                p.error_message,
            );
        }
        other => panic!("unexpected stage payload: {other:?}"),
    }
}

/// End-to-end: the seeded `brain:entity_mentions` pattern extractor,
/// materialised verbatim from the system schema and driven through a
/// full worker cycle, must persist at least one entity for entity-rich
/// text. This reproduces the `entities=0` ENCODE bug at the apply
/// boundary — if the entity count comes back zero here, candidates are
/// being dropped at resolution / write, not at the tier.
#[tokio::test(flavor = "current_thread")]
async fn seeded_pattern_extractor_persists_entities_end_to_end() {
    // Build the fixture first so its DB is seeded with the system
    // schema; then read the seeded pattern extractor def back out and
    // materialise it into the worker's registry — exactly the shard
    // path minus the live GLiNER model.
    let mut fixture = build_fixture_with_registry(ExtractorRegistry::new());
    let pattern_def = {
        // The seeded system schema lives in the namespace's `ns.meta`.
        let schema = fixture
            .metadata
            .namespace_meta()
            .expect("a space store has ns.meta");
        let rtxn = schema.read_txn().unwrap();
        let defs = brain_metadata::extractor_list(&rtxn).expect("extractor_list");
        defs.into_iter()
            .find(|d| d.kind() == Some(ExtractorKind::Pattern))
            .expect("system schema seeds a pattern extractor")
    };
    let pattern = brain_extractors::materialize_pattern_extractor(&pattern_def)
        .expect("materialize seeded pattern extractor");
    let mut registry = ExtractorRegistry::new();
    registry.register(Arc::new(pattern));

    // Rebuild the fixture with the populated registry, keeping the same
    // seeded DB semantics (a fresh seeded DB is equivalent).
    fixture = build_fixture_with_registry(registry);
    let mut rx = fixture.ops.events.receiver();

    let memory_id = make_memory_id(99);
    fixture.enqueue(
        memory_id,
        "P. Sharma joined Stripe as a Senior Engineer in San Francisco",
    );

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);
    tokio::time::sleep(Duration::from_millis(0)).await;

    let events = drain_bus(&mut rx);
    let stage = stage_completed_for(&events, memory_id);
    assert_eq!(stage.len(), 1, "expected one StageCompleted");
    match stage[0].stage_payload.as_ref().expect("payload") {
        StagePayload::Extractor(p) => {
            assert!(
                p.entity_count > 0,
                "seeded pattern extractor must persist entities for entity-rich text; \
                 got entity_count=0 with audit_status={:?}",
                p.audit_status,
            );
        }
        other => panic!("unexpected payload: {other:?}"),
    }
}

/// Gated shard-faithful reproduction: build the registry with ALL
/// THREE tiers exactly as `brain-server` does — seeded defs + the
/// real GLiNER model + an entity-type-qname snapshot read from the
/// seeded DB — then drive a full cycle. This is the closest a test
/// can get to the live shard short of booting the server. If this
/// yields `entities=0`, the bug lives in the cross-tier wiring.
#[tokio::test(flavor = "current_thread")]
#[ignore = "requires BRAIN_NER_MODEL_PATH pointing at a GLiNER pickle directory"]
async fn shard_registry_with_real_gliner_persists_entities() {
    use brain_extractors::{ClassifierConfig, GlinerClassifier, MaterializeDeps};
    use redb::ReadableTable;
    use std::path::PathBuf;

    let model_path: PathBuf = std::env::var("BRAIN_NER_MODEL_PATH")
        .expect("set BRAIN_NER_MODEL_PATH")
        .into();

    // Build a fixture (seeds the system schema), then construct the
    // registry the way the shard does.
    let fixture = build_fixture_with_registry(ExtractorRegistry::new());
    let (defs, entity_type_qnames) = {
        // The seeded system schema lives in the namespace's `ns.meta`.
        let schema = fixture
            .metadata
            .namespace_meta()
            .expect("a space store has ns.meta");
        let rtxn = schema.read_txn().unwrap();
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

    let model = GlinerClassifier::load(&ClassifierConfig::with_model_path(model_path))
        .expect("load gliner");
    let deps = MaterializeDeps {
        llm_max_tokens: None,
        classifier_model: Some(Arc::new(model)),
        classifier_offload: None,
        entity_type_qnames: Arc::new(entity_type_qnames),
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
    let mut rx = fixture.ops.events.receiver();
    let memory_id = make_memory_id(123);
    fixture.enqueue(
        memory_id,
        "P. Sharma joined Stripe as a Senior Engineer in San Francisco",
    );

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);
    tokio::time::sleep(Duration::from_millis(0)).await;

    let events = drain_bus(&mut rx);
    let stage = stage_completed_for(&events, memory_id);
    assert_eq!(stage.len(), 1);
    match stage[0].stage_payload.as_ref().expect("payload") {
        StagePayload::Extractor(p) => {
            assert!(
                p.entity_count > 0,
                "shard-faithful registry yielded entity_count=0 (audit_status={:?})",
                p.audit_status,
            );
        }
        other => panic!("unexpected payload: {other:?}"),
    }
}

/// A drain whose memory already has an audit row publishes exactly
/// one `StageCompleted{Extractor, Empty}` event with
/// `audit_status = Skipped`. **This is the behavior change** — the
/// pre-fix cycle silently `continue`d on this branch and dropped
/// the publish, stranding wait-for-extraction subscribers.
#[tokio::test(flavor = "current_thread")]
async fn drain_already_extracted_publishes_one_empty_event() {
    let registry = ExtractorRegistry::new();
    let fixture = build_fixture_with_registry(registry);
    let mut rx = fixture.ops.events.receiver();

    let memory_id = make_memory_id(44);

    // Pre-seed the audit table so the gate probe finds the row and
    // the cycle takes the AlreadyExtracted branch.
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

    fixture.enqueue(memory_id, "already extracted memory");

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);
    tokio::time::sleep(Duration::from_millis(0)).await;

    let events = drain_bus(&mut rx);
    let stage = stage_completed_for(&events, memory_id);
    assert_eq!(
        stage.len(),
        1,
        "expected exactly one StageCompleted for already-extracted memory; got {} (pre-fix behavior was zero — wait-for-extraction would hang)",
        stage.len(),
    );
    let env = stage[0];
    assert_eq!(env.stage_outcome, Some(StageOutcome::Empty));
    match env.stage_payload.as_ref().expect("payload populated") {
        StagePayload::Extractor(p) => {
            assert_eq!(p.audit_status, StageAuditStatus::Skipped);
        }
        other => panic!("unexpected stage payload: {other:?}"),
    }
    // The `_uuid` is unused but suppresses dead-code warnings if the
    // test helper above ever stops needing it.
    let _ = Uuid::nil();
}

/// The `StageCompleted{Extractor}` envelope carries the memory's REAL
/// owning `space_id` — not `SpaceId::default()` — so an space-scoped
/// SUBSCRIBE filter (`filter.spaces: [space]`) actually matches the
/// event. Regression coverage for the bug where every publish site
/// stamped the nil space, silently dropping the event for every
/// real (non-default-space) subscriber.
#[tokio::test(flavor = "current_thread")]
async fn drain_success_publishes_real_owning_space_id() {
    let mut registry = ExtractorRegistry::new();
    registry.register(Arc::new(EmptySuccessStub {
        id: ExtractorId::from(1),
    }));
    let fixture = build_fixture_with_registry(registry);
    let mut rx = fixture.ops.events.receiver();

    let owner = SpaceId::new();
    let memory_id = make_memory_id(300);
    seed_memory_row(&fixture.metadata, memory_id, owner);
    fixture.enqueue(memory_id, "hello world, owned memory");

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);
    tokio::time::sleep(Duration::from_millis(0)).await;

    let events = drain_bus(&mut rx);
    let stage = stage_completed_for(&events, memory_id);
    assert_eq!(stage.len(), 1);
    assert_eq!(
        stage[0].space_id, owner,
        "StageCompleted{{Extractor}} must carry the memory's real owning \
         space_id, not SpaceId::default()",
    );
    assert_ne!(stage[0].space_id, SpaceId::default());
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
        fn extractor_version(&self) -> u32 {
            1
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

// ---------------------------------------------------------------------------
// HyPE publish.
// ---------------------------------------------------------------------------

/// Fake LLM client that always replies with a fixed newline-delimited
/// question list at a fixed cost, regardless of the request. Enough to
/// drive [`HypeGenerator::generate_for`] through its real generate →
/// embed → persist → index path without a network call.
struct FakeHypeLlmClient {
    reply: String,
    cost_micro_usd: u64,
    /// When set, `complete` errors with this reason instead of replying.
    /// Models the real failure shapes — no provider key for the namespace,
    /// a completion budget too small for a reasoning model — which is the
    /// only way to exercise the `Failed` publish path.
    fail_with: Option<String>,
}

impl LlmClient for FakeHypeLlmClient {
    fn complete<'a>(&'a self, _request: LlmRequest) -> LlmFuture<'a> {
        let content = self.reply.clone();
        let cost_micro_usd = self.cost_micro_usd;
        let fail_with = self.fail_with.clone();
        Box::pin(async move {
            if let Some(reason) = fail_with {
                return Err(brain_llm::LlmError::OutputDecodeFailed { reason });
            }
            Ok(LlmResponse {
                truncated: false,
                content,
                tokens_in: 10,
                tokens_out: 20,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
                cost_micro_usd,
                model_version: "fake-hype-model-v1".to_string(),
            })
        })
    }

    fn model(&self) -> &str {
        "fake-hype-model"
    }

    fn model_id_hash(&self) -> u64 {
        model_id_hash("fake-hype-model")
    }
}

fn build_hype_generator(
    stores: brain_planner::executor::context::NamespaceStores,
    tempdir: &tempfile::TempDir,
    reply: &str,
    cost_micro_usd: u64,
) -> HypeGenerator {
    build_hype_generator_inner(stores, tempdir, reply, cost_micro_usd, None)
}

/// As [`build_hype_generator`], but the LLM client fails with `reason`.
fn build_failing_hype_generator(
    stores: brain_planner::executor::context::NamespaceStores,
    tempdir: &tempfile::TempDir,
    reason: &str,
) -> HypeGenerator {
    build_hype_generator_inner(stores, tempdir, "", 0, Some(reason))
}

fn build_hype_generator_inner(
    stores: brain_planner::executor::context::NamespaceStores,
    tempdir: &tempfile::TempDir,
    reply: &str,
    cost_micro_usd: u64,
    fail_with: Option<&str>,
) -> HypeGenerator {
    let cache_path = tempdir.path().join("llm_cache.redb");
    let cache = LlmCacheDb::open(&cache_path).expect("open llm cache");
    let index = Arc::new(PLRwLock::new(
        brain_index::HypeHnswIndex::new(brain_index::hype_default_params())
            .expect("HypeHnswIndex::new"),
    ));
    let client: Arc<dyn LlmClient> = Arc::new(FakeHypeLlmClient {
        reply: reply.to_string(),
        cost_micro_usd,
        fail_with: fail_with.map(str::to_string),
    });
    let (text_dispatcher, text_receiver) =
        brain_ops::index::text_indexer::MemoryTextDispatcher::default_channel();
    let _ = &text_receiver;
    HypeGenerator::new(
        Arc::new(brain_llm::FixedResolver::new(client)),
        Arc::new(NopDispatcher) as Arc<dyn Dispatcher>,
        index,
        stores,
        Arc::new(text_dispatcher),
        Arc::new(PLMutex::new(cache)),
        6,
    )
}

/// A cycle whose worker has HyPE wired publishes exactly one
/// `StageCompleted{Hype, Ok}` event per drained memory, carrying the
/// memory-identifying `memory_id` field on the envelope (the same field
/// the extractor's own `StageCompleted{Extractor}` publish uses) plus a
/// `StagePayload::Hype` with the real question count and LLM cost the
/// fake client reported. This is the event a `memory_ids`-scoped
/// SUBSCRIBE filter matches against.
#[tokio::test(flavor = "current_thread")]
async fn hype_pass_publishes_one_ok_event_with_questions_and_cost() {
    let registry = ExtractorRegistry::new();
    let fixture = build_fixture_with_registry_and_hype(
        registry,
        Some(&|stores, tempdir| {
            build_hype_generator(
                stores,
                tempdir,
                "Where does Priya work?\nWhat city is Priya based in?\nWhat is Priya's title?",
                777,
            )
        }),
    );
    let mut rx = fixture.ops.events.receiver();

    let memory_id = make_memory_id(200);
    fixture.enqueue(memory_id, "Priya Sharma works at Stripe in San Francisco");

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);
    tokio::time::sleep(Duration::from_millis(0)).await;

    let events = drain_bus(&mut rx);
    let hype_events: Vec<_> = events
        .iter()
        .filter(|e| {
            e.event_type == EventType::StageCompleted && e.stage_kind == Some(StageKind::Hype)
        })
        .collect();
    assert_eq!(
        hype_events.len(),
        1,
        "expected exactly one StageCompleted{{Hype}}; got {}",
        hype_events.len(),
    );
    let env = hype_events[0];
    // The memory-identifying field: same `memory_id` field the sibling
    // AutoEdge/TemporalEdge/Extractor `StageCompleted` publishes use, and
    // the field a `memory_ids`-scoped SUBSCRIBE filter matches against.
    assert_eq!(env.memory_id, memory_id);
    assert_eq!(env.stage_outcome, Some(StageOutcome::Ok));
    match env.stage_payload.as_ref().expect("payload populated") {
        StagePayload::Hype(StageHypePayload {
            questions_written,
            cost_micro_usd,
            error_message,
        }) => {
            assert_eq!(*questions_written, 3, "fake client returns 3 questions");
            assert_eq!(*cost_micro_usd, 777, "fake client's cost, not a cache hit");
            assert!(
                error_message.is_empty(),
                "a stage that succeeded carries no reason, got {error_message:?}",
            );
        }
        other => panic!("unexpected stage payload: {other:?}"),
    }
}

/// A memory whose HyPE pass yields zero questions (empty LLM reply)
/// still publishes exactly one `StageCompleted{Hype, Empty}` event —
/// mirroring how AutoEdge/TemporalEdge publish `Empty` rather than
/// dropping the publish on a zero-output cycle, so a `--wait` caller
/// never hangs.
#[tokio::test(flavor = "current_thread")]
async fn hype_pass_with_empty_reply_publishes_one_empty_event() {
    let registry = ExtractorRegistry::new();
    let fixture = build_fixture_with_registry_and_hype(
        registry,
        Some(&|stores, tempdir| build_hype_generator(stores, tempdir, "", 0)),
    );
    let mut rx = fixture.ops.events.receiver();

    let memory_id = make_memory_id(201);
    fixture.enqueue(memory_id, "text with no parseable questions");

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);
    tokio::time::sleep(Duration::from_millis(0)).await;

    let events = drain_bus(&mut rx);
    let hype_events: Vec<_> = events
        .iter()
        .filter(|e| {
            e.event_type == EventType::StageCompleted && e.stage_kind == Some(StageKind::Hype)
        })
        .collect();
    assert_eq!(hype_events.len(), 1);
    let env = hype_events[0];
    assert_eq!(env.memory_id, memory_id);
    assert_eq!(env.stage_outcome, Some(StageOutcome::Empty));
    match env.stage_payload.as_ref().expect("payload populated") {
        StagePayload::Hype(StageHypePayload {
            questions_written, ..
        }) => {
            assert_eq!(*questions_written, 0);
        }
        other => panic!("unexpected stage payload: {other:?}"),
    }
}

/// A HyPE stage that could not run publishes `Failed` **with the reason**.
///
/// Without it, `Failed` plus `questions_written: 0` is the same record for a
/// namespace with no provider key, a completion budget too small for a
/// reasoning model, and a dead embedder — three faults with three different
/// fixes. The cause is known at the failure site and logged, but with no field
/// on the stage record to put it in, everything downstream (the write trace,
/// the analytics row an operator actually reads) can say only that something
/// broke.
#[tokio::test(flavor = "current_thread")]
async fn a_failed_hype_pass_publishes_the_reason_it_failed() {
    let registry = ExtractorRegistry::new();
    let fixture = build_fixture_with_registry_and_hype(
        registry,
        // The real text of the budget fault, so this test also pins that the
        // provider's explanation survives the whole way to the stage record.
        Some(&|stores, tempdir| {
            build_failing_hype_generator(
                stores,
                tempdir,
                "openai returned no content: the completion budget was spent before any \
                 output (finish_reason=length)",
            )
        }),
    );
    let mut rx = fixture.ops.events.receiver();

    let memory_id = make_memory_id(202);
    fixture.enqueue(memory_id, "a memory whose hype pass cannot run");

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);
    tokio::time::sleep(Duration::from_millis(0)).await;

    let events = drain_bus(&mut rx);
    let hype_events: Vec<_> = events
        .iter()
        .filter(|e| {
            e.event_type == EventType::StageCompleted && e.stage_kind == Some(StageKind::Hype)
        })
        .collect();
    assert_eq!(hype_events.len(), 1);
    let env = hype_events[0];
    assert_eq!(env.memory_id, memory_id);
    assert_eq!(
        env.stage_outcome,
        Some(StageOutcome::Failed),
        "a stage that could not run is Failed, not Empty",
    );
    match env.stage_payload.as_ref().expect("payload populated") {
        StagePayload::Hype(StageHypePayload {
            questions_written,
            error_message,
            ..
        }) => {
            assert_eq!(*questions_written, 0);
            assert!(
                error_message.contains("finish_reason=length"),
                "the failure must name its cause; got {error_message:?}",
            );
        }
        other => panic!("unexpected stage payload: {other:?}"),
    }
}

/// The `StageCompleted{Hype}` envelope carries the memory's real owning
/// `space_id`, matching the sibling extractor-publish guarantee above —
/// both publishers share the same `memory_scope` lookup in
/// `run_hype_pass`, so this pins that the scope's space (not
/// `SpaceId::default()`) actually reaches the envelope.
#[tokio::test(flavor = "current_thread")]
async fn hype_pass_publishes_real_owning_space_id() {
    let registry = ExtractorRegistry::new();
    let fixture = build_fixture_with_registry_and_hype(
        registry,
        Some(&|stores, tempdir| {
            build_hype_generator(stores, tempdir, "Where does Priya work?", 42)
        }),
    );
    let mut rx = fixture.ops.events.receiver();

    let owner = SpaceId::new();
    let memory_id = make_memory_id(202);
    seed_memory_row(&fixture.metadata, memory_id, owner);
    fixture.enqueue(memory_id, "Priya Sharma works at Stripe in San Francisco");

    let drained = run_cycle(&fixture).await;
    assert_eq!(drained, 1);
    tokio::time::sleep(Duration::from_millis(0)).await;

    let events = drain_bus(&mut rx);
    let hype_events: Vec<_> = events
        .iter()
        .filter(|e| {
            e.event_type == EventType::StageCompleted && e.stage_kind == Some(StageKind::Hype)
        })
        .collect();
    assert_eq!(hype_events.len(), 1);
    assert_eq!(
        hype_events[0].space_id, owner,
        "StageCompleted{{Hype}} must carry the memory's real owning \
         space_id, not SpaceId::default()",
    );
    assert_ne!(hype_events[0].space_id, SpaceId::default());
}
