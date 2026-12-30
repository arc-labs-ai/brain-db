//! Entity-HNSW population on the extractor apply path.
//!
//! The resolver's embedding tier (3b) is only reachable when the entity
//! HNSW actually holds the entities earlier writes minted, and the index
//! is in-RAM: nothing but the apply path fills it between boots. These
//! tests pin that contract end to end, with a disambiguator wired — the
//! production configuration, since an LLM key is a hard boot requirement
//! — so the two-phase `Collect`/`Replay` flow is the one under test:
//!
//! * an extraction that mints entities leaves the index non-empty;
//! * a paraphrase above the cosine threshold folds onto the existing
//!   entity instead of minting a second node;
//! * a surface below the partial-match floor stays its own entity;
//! * a plan pass that gets rolled back contributes NO points (the index
//!   has no removal, so a leaked point would be permanent).

use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::ExtractorKind;
use brain_core::{EntityId, ExtractorId, Memory as CoreMemory, MemoryId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_extractors::resolver::{EmbeddingDeps, EntityDisambiguator, EMBED_RESOLVE_THRESHOLD};
use brain_extractors::{
    EntityMention, ExtractedItem, ExtractionContext, ExtractionFuture, ExtractionResult, Extractor,
    ExtractorRegistry, StatementMention,
};
use brain_index::entity_hnsw::{EntityHnswIndex, EntityHnswParams};
use brain_llm::client::{model_id_hash, LlmFuture};
use brain_llm::{LlmClient, LlmRequest, LlmResponse};
use brain_metadata::tables::audit::{
    resolution_outcome, ResolutionAudit, ENTITY_RESOLUTION_AUDIT_TABLE,
};
use brain_ops::OpsContext;
use brain_planner::SharedMetadataDb;
use brain_workers::{ExtractorWorker, Worker, WorkerContext};
use parking_lot::RwLock as PLRwLock;
use redb::ReadableTable;
use std::collections::HashMap;
use std::sync::Mutex as StdMutex;

// ---------------------------------------------------------------------------
// Surfaces + their staged embeddings.
//
// Staged embeddings exercise entity resolution thresholds:
// "billing team" vs "billing platform team"
// sits at 0.937 (auto-alias, threshold 0.78) while "Diego's team" sits at
// ~0.60 (below the 0.70 partial-match floor, correctly distinct).
// "ops crew" is placed inside the ambiguous band on purpose — that is the
// only thing that makes the plan pass roll back.
//
// Three axes, not two: a plane forces every pair's cosine to be a
// function of the other two, which would drag "Diego's team" up next to
// "ops crew" by construction rather than by intent.
// ---------------------------------------------------------------------------

const BILLING_TEAM: &str = "billing team";
const BILLING_PLATFORM_TEAM: &str = "billing platform team";
const DIEGOS_TEAM: &str = "Diego's team";
const OPS_CREW: &str = "ops crew";

const SURFACES: [&str; 4] = [BILLING_TEAM, BILLING_PLATFORM_TEAM, DIEGOS_TEAM, OPS_CREW];

const ENTITY_TYPE_QNAME: &str = "fixture:Organization";

/// The tenant namespace the fixture's memories belong to. Its schema declares
/// the entity type the stub's mentions name: a classifier mention grounds only
/// a type the memory's namespace declares.
const FIXTURE_NAMESPACE: &str = "fixture";
const FIXTURE_VOCABULARY: &str = "namespace fixture
define entity_type Organization { attributes {} }
define entity_type Person { attributes {} }";

/// Unit vector with the given weights on three fixed, otherwise-unused
/// axes. Cosine between two such vectors is the dot product of their
/// (normalised) weights.
fn unit3(a: f32, b: f32, c: f32) -> [f32; VECTOR_DIM] {
    let norm = (a * a + b * b + c * c).sqrt();
    let mut v = [0.0_f32; VECTOR_DIM];
    v[10] = a / norm;
    v[11] = b / norm;
    v[12] = c / norm;
    v
}

fn surface_vector(surface: &str) -> Option<[f32; VECTOR_DIM]> {
    match surface {
        BILLING_TEAM => Some(unit3(1.0, 0.0, 0.0)),
        // cosine 0.937 against BILLING_TEAM — well above the 0.78 threshold.
        BILLING_PLATFORM_TEAM => Some(unit3(0.937, 0.349_4, 0.0)),
        // cosine 0.60 against BILLING_TEAM and 0.438 against OPS_CREW —
        // below the 0.70 partial-match floor on both counts.
        DIEGOS_TEAM => Some(unit3(0.6, 0.0, 0.8)),
        // cosine 0.73 against BILLING_TEAM — inside [0.70, 0.78), the
        // ambiguous band that defers to the disambiguator.
        OPS_CREW => Some(unit3(0.73, 0.683_4, 0.0)),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

/// Embedder that answers from the surface table above and sends
/// everything else to its own far-away axis (cosine ~0 against the
/// fixtures), so incidental text can never perturb a resolve.
struct ScriptedEmbedder {
    fallbacks: StdMutex<HashMap<String, [f32; VECTOR_DIM]>>,
}

impl ScriptedEmbedder {
    fn new() -> Self {
        Self {
            fallbacks: StdMutex::new(HashMap::new()),
        }
    }
}

impl Dispatcher for ScriptedEmbedder {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            if let Some(v) = surface_vector(text) {
                return Ok(v);
            }
            let mut fallbacks = self.fallbacks.lock().expect("fallback table");
            let next = fallbacks.len();
            Ok(*fallbacks.entry(text.to_string()).or_insert_with(|| {
                let mut v = [0.0_f32; VECTOR_DIM];
                v[64 + next % (VECTOR_DIM - 64)] = 1.0;
                v
            }))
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
        [0x5A; 16]
    }
}

/// Disambiguator backend that always confirms. Both the confirm and the
/// uncertain replies merge an above-threshold candidate, so the verdict
/// isn't what these tests are measuring — what matters is that asking for
/// one forces the plan pass to be rolled back and replayed.
struct AlwaysYesLlm;

impl LlmClient for AlwaysYesLlm {
    fn complete<'a>(&'a self, _request: LlmRequest) -> LlmFuture<'a> {
        Box::pin(async {
            Ok(LlmResponse {
                truncated: false,
                content: "YES 0.95".to_string(),
                tokens_in: 8,
                tokens_out: 4,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
                cost_micro_usd: 1,
                model_version: "fake-disambiguator".to_string(),
            })
        })
    }

    fn model(&self) -> &str {
        "fake-disambiguator"
    }

    fn model_id_hash(&self) -> u64 {
        model_id_hash("fake-disambiguator")
    }
}

/// Extractor that files an `EntityMention` for every fixture surface that
/// appears in the memory text. Stands in for the classifier tier, the only
/// tier whose mentions ground entities, without pulling a model into the test.
struct SurfaceMentionStub {
    id: ExtractorId,
}

impl Extractor for SurfaceMentionStub {
    fn id(&self) -> ExtractorId {
        self.id
    }
    fn kind(&self) -> ExtractorKind {
        ExtractorKind::Classifier
    }
    fn name(&self) -> &str {
        "test:surface_mentions"
    }
    fn run<'a>(
        &'a self,
        _ctx: &'a ExtractionContext<'a>,
        mem: &'a CoreMemory,
    ) -> ExtractionFuture<'a> {
        let id = self.id;
        Box::pin(async move {
            let text = mem.text.as_deref().unwrap_or_default();
            let items: Vec<ExtractedItem> = SURFACES
                .iter()
                .filter_map(|surface| {
                    let start = text.find(surface)?;
                    Some(ExtractedItem::EntityMention(EntityMention {
                        entity_type_qname: ENTITY_TYPE_QNAME.to_string(),
                        text: (*surface).to_string(),
                        start,
                        end: start + surface.len(),
                        confidence: 0.9,
                        extractor_id: id.raw(),
                    }))
                })
                .collect();
            ExtractionResult::success(items, 0, 0)
        })
    }
}

/// Marks a memory whose text drives a cross-type exact-reuse resolution: the
/// stub files a mention of a surface an earlier memory minted, under another
/// declared type, and two statements about it.
const CROSS_TYPE_STMT_MARKER: &str = "STMT";

/// The type the cross-type mention names: declared, and not [`ENTITY_TYPE_QNAME`].
const CROSS_TYPE_QNAME: &str = "fixture:Person";

/// Extractor for the cross-type reuse test. On a memory whose text carries
/// [`CROSS_TYPE_STMT_MARKER`] it files a [`CROSS_TYPE_QNAME`] mention of
/// [`BILLING_TEAM`], which binds to the earlier entity by exact name, and two
/// statements about it, which read the per-memory `entity_map` and write no
/// audit row. On any other memory it behaves like the surface stub, filing an
/// entity mention for each fixture surface present (so a prior memory can MINT
/// the entity the later mention reuses).
struct CrossTypeReuseStub {
    id: ExtractorId,
}

impl Extractor for CrossTypeReuseStub {
    fn id(&self) -> ExtractorId {
        self.id
    }
    fn kind(&self) -> ExtractorKind {
        ExtractorKind::Classifier
    }
    fn name(&self) -> &str {
        "test:cross_type_reuse"
    }
    fn run<'a>(
        &'a self,
        _ctx: &'a ExtractionContext<'a>,
        mem: &'a CoreMemory,
    ) -> ExtractionFuture<'a> {
        let id = self.id;
        Box::pin(async move {
            let text = mem.text.as_deref().unwrap_or_default();
            if text.contains(CROSS_TYPE_STMT_MARKER) {
                // One mention under another type, resolved by cross-type
                // reuse, and two statements that reuse its cached id without
                // a resolution audit of their own.
                let stmt = |object: &str| {
                    ExtractedItem::StatementMention(StatementMention {
                        kind: 1, // Fact
                        subject_text: Some(BILLING_TEAM.to_string()),
                        predicate_qname: "brain:related_to".to_string(),
                        object_text: Some(object.to_string()),
                        confidence: 0.9,
                        extractor_id: id.raw(),

                        is_stateful: false,
                        subject_is_memory: false,
                        object_is_entity: false, // literal value — no object entity audit
                        event_at_unix_nanos: None,
                        subject_is_self: false,
                        retract: false,
                    })
                };
                let start = text.find(BILLING_TEAM).unwrap_or_default();
                let mention = ExtractedItem::EntityMention(EntityMention {
                    entity_type_qname: CROSS_TYPE_QNAME.to_string(),
                    text: BILLING_TEAM.to_string(),
                    start,
                    end: start + BILLING_TEAM.len(),
                    confidence: 0.9,
                    extractor_id: id.raw(),
                });
                return ExtractionResult::success(
                    vec![mention, stmt("invoicing"), stmt("billing")],
                    0,
                    0,
                );
            }
            let items: Vec<ExtractedItem> = SURFACES
                .iter()
                .filter_map(|surface| {
                    let start = text.find(surface)?;
                    Some(ExtractedItem::EntityMention(EntityMention {
                        entity_type_qname: ENTITY_TYPE_QNAME.to_string(),
                        text: (*surface).to_string(),
                        start,
                        end: start + surface.len(),
                        confidence: 0.9,
                        extractor_id: id.raw(),
                    }))
                })
                .collect();
            ExtractionResult::success(items, 0, 0)
        })
    }
}

struct Fixture {
    metadata: SharedMetadataDb,
    namespace: brain_core::NamespaceId,
    entity_hnsw: Arc<PLRwLock<EntityHnswIndex>>,
    extractor_tx: flume::Sender<brain_ops::ExtractorEnqueue>,
    worker: ExtractorWorker,
    ctx: WorkerContext,
    _ops: Rc<OpsContext>,
    _tempdir: tempfile::TempDir,
}

impl Fixture {
    /// Mirror `apply_upsert_memory`: memory row + text + durable queue
    /// row in one commit, then nudge the worker's wakeup channel.
    fn enqueue(&self, memory_id: MemoryId, text: &str) {
        use brain_core::{MemoryKind, SessionId};
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};

        let now = now_unix_nanos();
        let row = MemoryMetadata::new_active(
            memory_id,
            self.namespace,
            SpaceId(uuid::Uuid::from_bytes([0xC3; 16])),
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
            now,
        );
        let wtxn = self.metadata.write_txn().unwrap();
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
            t.insert(&memory_id.to_be_bytes(), &row).unwrap();
        }
        // The row above names a subject, so its text is SEALED. Writing an
        // unattributed payload onto a subject-named row is a refusal, not a
        // fallback — which is exactly the property that stops the
        // unattributed class from becoming a way to read a sealed row.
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
        brain_metadata::extraction_queue_enqueue(&wtxn, memory_id, now).unwrap();
        wtxn.commit().unwrap();
        let _ = self.extractor_tx.send((memory_id, Arc::from(text)));
    }

    /// Every live entity as `(id, canonical_name, has_stored_vector)`.
    fn live_entities(&self) -> Vec<(EntityId, String, bool)> {
        let rtxn = self.metadata.read_txn().unwrap();
        let keys = self.metadata.entity_key_source().expect("entity keys");
        brain_metadata::entity::ops::entity_iter_all_live_with_vectors(&rtxn, keys.as_ref())
            .unwrap()
            .into_iter()
            .map(|(id, name, vector)| (id, name, vector.is_some()))
            .collect()
    }

    fn hnsw_len(&self) -> usize {
        self.entity_hnsw.read().len()
    }

    /// Every per-mention resolution audit row, in no particular order, with
    /// its sealed surface opened through the store's keys — the only way a
    /// surface can be read back.
    fn resolution_audit_rows(&self) -> Vec<AuditRow> {
        let rtxn = self.metadata.read_txn().unwrap();
        let t = rtxn.open_table(ENTITY_RESOLUTION_AUDIT_TABLE).unwrap();
        t.iter()
            .unwrap()
            .map(|r| {
                let (k, v) = r.unwrap();
                let (namespace_id, space_id_bytes, _) = k.value();
                let row = v.value();
                let scope = brain_metadata::RowScope::from_bytes(namespace_id, space_id_bytes);
                let keys = self.metadata.entity_keys(scope).unwrap();
                let candidate_name = row
                    .open_candidate(&*keys, scope)
                    .expect("the writing subject's key is live")
                    .map(|name| name.to_string());
                AuditRow {
                    row,
                    candidate_name,
                }
            })
            .collect()
    }
}

/// A resolution audit row with its surface opened.
#[derive(Debug)]
struct AuditRow {
    row: ResolutionAudit,
    candidate_name: Option<String>,
}

impl std::ops::Deref for AuditRow {
    type Target = ResolutionAudit;
    fn deref(&self) -> &ResolutionAudit {
        &self.row
    }
}

fn build_fixture() -> Fixture {
    build_fixture_with_embedder(Arc::new(ScriptedEmbedder::new()))
}

fn build_fixture_with_embedder(embedder: Arc<dyn Dispatcher>) -> Fixture {
    build_fixture_full(embedder, |id| Arc::new(SurfaceMentionStub { id }))
}

/// The registered classifier's id: the apply pass grounds an entity mention
/// only when its source is the classifier.
fn classifier_id(metadata: &SharedMetadataDb) -> ExtractorId {
    let rtxn = metadata.read_txn().unwrap();
    let row = brain_metadata::extractor_list(&rtxn)
        .unwrap()
        .into_iter()
        .find(|row| row.kind == ExtractorKind::Classifier.as_u8())
        .expect("the system classifier is registered");
    ExtractorId::from(row.extractor_id)
}

/// Register [`FIXTURE_NAMESPACE`] on the shard and upload its vocabulary to
/// the store the sweep reaches.
fn declare_fixture_namespace(
    shard: &SharedMetadataDb,
    metadata: &SharedMetadataDb,
) -> brain_core::NamespaceId {
    use brain_protocol::schema::{parse_schema, validate};
    let wtxn = shard.write_txn().unwrap();
    let namespace =
        brain_metadata::namespace::namespace_intern_or_get(&wtxn, FIXTURE_NAMESPACE, 1).unwrap();
    wtxn.commit().unwrap();
    let schema = validate(&parse_schema(FIXTURE_VOCABULARY).unwrap()).unwrap();
    let wtxn = metadata.write_txn().unwrap();
    brain_metadata::schema::store::schema_upload(
        &wtxn,
        &schema,
        brain_metadata::tables::scope::SPACE_BASE,
        1,
    )
    .unwrap();
    wtxn.commit().unwrap();
    namespace
}

fn build_fixture_full(
    embedder: Arc<dyn Dispatcher>,
    extractor: impl FnOnce(ExtractorId) -> Arc<dyn Extractor>,
) -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();

    let fx = brain_workers::test_support::shard_fixture(tempdir.path(), embedder.clone());
    // The store the sweep reaches, not the shard store.
    let metadata = fx.tenant.clone();
    let namespace = declare_fixture_namespace(&fx.shard, &metadata);
    let executor = fx.executor;

    let mut registry = ExtractorRegistry::new();
    registry.register(extractor(classifier_id(&metadata)));
    let ops = Rc::new(
        brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)
            .with_extractor_registry(registry),
    );

    let entity_hnsw = Arc::new(PLRwLock::new(
        EntityHnswIndex::new(EntityHnswParams::default()).unwrap(),
    ));
    let (tx, rx) = flume::bounded::<brain_ops::ExtractorEnqueue>(64);
    let worker = ExtractorWorker::new(rx)
        .with_embed_deps(EmbeddingDeps {
            hnsw: entity_hnsw.clone(),
            embedder,
            embed_threshold: EMBED_RESOLVE_THRESHOLD,
        })
        .with_entity_disambiguator(Arc::new(EntityDisambiguator::new(Arc::new(
            brain_llm::FixedResolver::new(Arc::new(AlwaysYesLlm) as Arc<dyn LlmClient>),
        ))));

    let ctx = WorkerContext {
        ops: ops.clone(),
        shutdown: Arc::new(AtomicBool::new(false)),
    };

    Fixture {
        metadata,
        namespace,
        entity_hnsw,
        extractor_tx: tx,
        worker,
        ctx,
        _ops: ops,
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

async fn encode(fixture: &Fixture, slot: u64, text: &str) {
    fixture.enqueue(make_memory_id(slot), text);
    let drained = fixture.worker.run_cycle(&fixture.ctx).await.unwrap();
    assert_eq!(drained, 1, "expected the cycle to drain one memory");
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// The regression: an extraction that mints entities must leave the
/// entity HNSW non-empty. It was empty for the whole session, because the
/// pass that commits (plan pass, nothing ambiguous) deliberately skipped
/// index population — which starved tier-3b permanently, since a
/// partial-match can only come FROM the index.
#[tokio::test(flavor = "current_thread")]
async fn extraction_populates_the_entity_hnsw() {
    glommio::LocalExecutor::default().run(async {
        let fixture = build_fixture();
        assert_eq!(fixture.hnsw_len(), 0, "index starts empty");

        encode(&fixture, 1, "the billing team owns invoicing").await;

        let entities = fixture.live_entities();
        assert_eq!(entities.len(), 1, "one entity minted: {entities:?}");
        assert_eq!(
            fixture.hnsw_len(),
            1,
            "the committed pass must publish its entity vector into the HNSW",
        );
        let (id, _, has_vector) = &entities[0];
        assert!(
            fixture.entity_hnsw.read().contains(*id),
            "the minted entity is the point that landed",
        );
        assert!(
            has_vector,
            "the durable vector row must land too, so the boot rebuild can restore the index",
        );
    });
}

/// Two surfaces whose cosine clears the threshold (0.937 vs 0.78), each
/// encoded in its own memory, resolve to ONE entity. This only works if
/// the first memory's entity reached the index.
#[tokio::test(flavor = "current_thread")]
async fn paraphrase_above_threshold_folds_onto_the_existing_entity() {
    glommio::LocalExecutor::default().run(async {
        let fixture = build_fixture();

        encode(&fixture, 1, "the billing team owns invoicing").await;
        encode(
            &fixture,
            2,
            "the billing platform team shipped the migration",
        )
        .await;

        let entities = fixture.live_entities();
        assert_eq!(
            entities.len(),
            1,
            "the paraphrase must alias onto the first entity, not mint a second: {entities:?}",
        );
        assert_eq!(entities[0].1, BILLING_TEAM, "first surface stays canonical");
        assert_eq!(fixture.hnsw_len(), 1, "an alias adds no point");
    });
}

/// The over-merge guard: a surface below the partial-match floor (~0.60
/// vs a 0.70 floor) stays its own entity. Nothing about reviving tier-3b
/// may pull genuinely distinct teams together.
#[tokio::test(flavor = "current_thread")]
async fn below_floor_surface_stays_a_separate_entity() {
    glommio::LocalExecutor::default().run(async {
        let fixture = build_fixture();

        encode(&fixture, 1, "the billing team owns invoicing").await;
        encode(&fixture, 2, "Diego's team reviewed the rollout").await;

        let mut names: Vec<String> = fixture.live_entities().into_iter().map(|e| e.1).collect();
        names.sort();
        assert_eq!(
            names,
            vec![DIEGOS_TEAM.to_string(), BILLING_TEAM.to_string()],
            "a below-floor surface must stay distinct",
        );
        assert_eq!(fixture.hnsw_len(), 2, "both entities are indexed");
    });
}

/// A memory that lands a candidate in the ambiguous band makes the
/// extractor discard its plan pass and replay it. The discarded pass
/// minted entity rows redb rolled back — the HNSW, which cannot remove a
/// point, must have kept none of them. One point per live entity, exactly.
#[tokio::test(flavor = "current_thread")]
async fn rolled_back_plan_pass_leaves_no_ghost_points() {
    glommio::LocalExecutor::default().run(async {
        let fixture = build_fixture();

        encode(&fixture, 1, "the billing team owns invoicing").await;
        assert_eq!(fixture.hnsw_len(), 1);

        // "ops crew" sits at cosine 0.73 against "billing team" — inside the
        // ambiguous band, so the plan pass defers to the LLM and is rolled
        // back. "Diego's team" rides along and IS minted, twice: once in the
        // discarded plan pass, once in the replay that commits.
        encode(
            &fixture,
            2,
            "the ops crew paged Diego's team about the incident",
        )
        .await;

        let entities = fixture.live_entities();
        assert_eq!(
            fixture.hnsw_len(),
            entities.len(),
            "one HNSW point per live entity — a rolled-back pass must contribute none: {entities:?}",
        );
        for (id, name, _) in &entities {
            assert!(
                fixture.entity_hnsw.read().contains(*id),
                "live entity {name} missing from the index",
            );
        }
    });
}

// ---------------------------------------------------------------------------
// Per-mention resolution audit — every mention→entity resolution on the
// extractor apply path lands one row in ENTITY_RESOLUTION_AUDIT_TABLE, so a
// derivation is queryable (the acceptance suite's "all derivations logged").
// ---------------------------------------------------------------------------

/// Minting a fresh entity for a mention writes one `CREATED` resolution row,
/// carrying the surface, the new entity's id, and full (1.0) confidence.
#[tokio::test(flavor = "current_thread")]
async fn created_mention_writes_a_resolution_audit_row() {
    glommio::LocalExecutor::default().run(async {
        let fixture = build_fixture();
        encode(&fixture, 1, "the billing team owns invoicing").await;

        let entities = fixture.live_entities();
        assert_eq!(entities.len(), 1, "one entity minted: {entities:?}");
        let minted = entities[0].0;

        let rows = fixture.resolution_audit_rows();
        assert_eq!(rows.len(), 1, "exactly one resolution row: {rows:?}");
        let row = &rows[0];
        assert_eq!(row.candidate_name.as_deref(), Some(BILLING_TEAM));
        assert_eq!(row.outcome, resolution_outcome::CREATED);
        assert_eq!(row.resolved_entity(), Some(minted));
        assert!(
            (row.confidence - 1.0).abs() < f32::EPSILON,
            "a created entity resolves at full confidence: {}",
            row.confidence,
        );
    });
}

/// Re-resolving the same surface in a later memory hits the exact tier and
/// APPENDS a second row (append-only history), rather than overwriting the
/// first. Both rows point at the same entity.
#[tokio::test(flavor = "current_thread")]
async fn exact_reresolution_appends_a_row_preserving_history() {
    glommio::LocalExecutor::default().run(async {
        let fixture = build_fixture();
        encode(&fixture, 1, "the billing team owns invoicing").await;
        encode(&fixture, 2, "the billing team fixed a bug").await;

        let entities = fixture.live_entities();
        assert_eq!(entities.len(), 1, "still one entity: {entities:?}");
        let entity = entities[0].0;

        let mut rows = fixture.resolution_audit_rows();
        assert_eq!(rows.len(), 2, "two resolutions, two rows: {rows:?}");
        for r in &rows {
            assert_eq!(r.candidate_name.as_deref(), Some(BILLING_TEAM));
            assert_eq!(r.resolved_entity(), Some(entity));
        }
        // Order is audit-id (time) ordered on insert; sort by outcome to assert
        // the pair {CREATED, TIER_1_EXACT} regardless of iteration order.
        rows.sort_by_key(|r| r.outcome);
        assert_eq!(rows[0].outcome, resolution_outcome::TIER_1_EXACT);
        assert_eq!(rows[1].outcome, resolution_outcome::CREATED);
    });
}

/// A paraphrase that clears the cosine threshold is confirmed by the wired
/// disambiguator and folds onto the existing entity — logged as a `TIER_4_LLM`
/// resolution carrying the disambiguator's own confidence (0.95), proving the
/// real match score is threaded through to the audit rather than defaulted.
#[tokio::test(flavor = "current_thread")]
async fn paraphrase_logs_disambiguated_outcome_with_real_confidence() {
    glommio::LocalExecutor::default().run(async {
        let fixture = build_fixture();
        encode(&fixture, 1, "the billing team owns invoicing").await;
        encode(
            &fixture,
            2,
            "the billing platform team shipped the migration",
        )
        .await;

        let entities = fixture.live_entities();
        assert_eq!(entities.len(), 1, "paraphrase folds in: {entities:?}");
        let entity = entities[0].0;

        let rows = fixture.resolution_audit_rows();
        assert_eq!(rows.len(), 2, "two resolutions, two rows: {rows:?}");

        let created = rows
            .iter()
            .find(|r| r.outcome == resolution_outcome::CREATED)
            .expect("the first surface mints an entity");
        assert_eq!(created.candidate_name.as_deref(), Some(BILLING_TEAM));
        assert_eq!(created.resolved_entity(), Some(entity));

        let folded = rows
            .iter()
            .find(|r| r.outcome == resolution_outcome::TIER_4_LLM)
            .expect("the paraphrase is confirmed by the disambiguator");
        assert_eq!(
            folded.candidate_name.as_deref(),
            Some(BILLING_PLATFORM_TEAM)
        );
        assert_eq!(folded.resolved_entity(), Some(entity));
        assert!(
            (folded.confidence - 0.95).abs() < 1e-4,
            "the disambiguator's confidence is threaded through: {}",
            folded.confidence,
        );
    });
}

/// A mention that binds to an existing entity of a DIFFERENT type by exact
/// canonical name (cross-type exact reuse) is a genuine mention→entity
/// derivation, so it writes ONE `TIER_1_EXACT` resolution row at full (1.0)
/// confidence pointing at the reused entity. The statements about that subject
/// read the per-memory `entity_map` and write NO further row — proving the reuse
/// is logged exactly once, not double-counted, and the cache-hit path stays
/// silent.
#[tokio::test(flavor = "current_thread")]
async fn cross_type_exact_reuse_writes_one_tier1_row() {
    glommio::LocalExecutor::default().run(async {
        let fixture = build_fixture_full(Arc::new(ScriptedEmbedder::new()), |id| {
            Arc::new(CrossTypeReuseStub { id })
        });

        // Memory 1 mints "billing team" as an Organization entity (one CREATED row).
        encode(&fixture, 1, "the billing team owns invoicing").await;
        let entities = fixture.live_entities();
        assert_eq!(entities.len(), 1, "one entity minted: {entities:?}");
        let reused = entities[0].0;

        // Memory 2 names that same surface under another type and asserts two
        // statements about it — the cross-type reuse shape.
        encode(&fixture, 2, "STMT about the billing team roster").await;

        // The subject reused the existing entity rather than minting a second one.
        assert_eq!(
            fixture.live_entities().len(),
            1,
            "the statement subject reused the entity, minting none",
        );

        let rows = fixture.resolution_audit_rows();
        // Exactly one TIER_1_EXACT row for the reused subject: the first statement
        // logs the cross-type reuse; the second hits the entity_map cache and logs
        // nothing (no double-log).
        let reuse_rows: Vec<_> = rows
            .iter()
            .filter(|r| {
                r.candidate_name.as_deref() == Some(BILLING_TEAM)
                    && r.outcome == resolution_outcome::TIER_1_EXACT
            })
            .collect();
        assert_eq!(
            reuse_rows.len(),
            1,
            "cross-type reuse logs exactly one TIER_1_EXACT row: {rows:?}",
        );
        let row = reuse_rows[0];
        assert_eq!(
            row.resolved_entity(),
            Some(reused),
            "the reuse row points at the pre-existing entity",
        );
        assert!(
            (row.confidence - 1.0).abs() < f32::EPSILON,
            "a deterministic exact match resolves at full confidence: {}",
            row.confidence,
        );

        // Only the mint (CREATED) and the single reuse (TIER_1_EXACT) — no cache-hit
        // or self-routing path contributed a row.
        assert_eq!(rows.len(), 2, "one mint + one reuse only: {rows:?}");
    });
}
