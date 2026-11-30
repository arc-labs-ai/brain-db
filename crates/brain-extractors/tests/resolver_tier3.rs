//! Tier-3 embedding resolver — integration coverage against a
//! deterministic mocked embedder. The unit tests inside
//! `resolver.rs::tests` cover the same surface; this file pins the
//! external API shape that downstream callers (worker, future client
//! consumers) bind to.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use brain_core::Entity;
use brain_core::{EntityId, EntityType, EntityTypeId};
use brain_embed::Dispatcher;
use brain_extractors::resolver::{
    resolve_or_create_with_deps, Disambiguation, EmbeddingDeps, Resolution, ResolutionTier,
    ResolverError, StagedEntityVectors, EMBED_RESOLVE_THRESHOLD,
};
use brain_index::VECTOR_DIM;
use brain_metadata::entity::ops::{entity_get, normalize_name};
use brain_metadata::MetadataDb;
use brain_planner::executor::pools::{self as entity_pools, Lane};
use tempfile::TempDir;

/// The key source these tests name entities under: a fixed name-tag key, so a
/// tag computed in one transaction matches one computed in the next, plus the
/// fixture subject's data key.
fn keys() -> brain_metadata::tables::entity_mention::InMemoryEntityKeys {
    brain_metadata::tables::entity_mention::fixture_entity_keys()
}

/// The subject every surface form in these tests is attributed to, with the
/// keys that read what it wrote. An entity row holds no name: every spelling
/// is a mention sealed under one subject's data key, so a resolver pass names
/// a subject or it records nothing.
fn mctx(
    k: &brain_metadata::tables::entity_mention::InMemoryEntityKeys,
) -> brain_extractors::resolver::MentionContext<'_> {
    brain_extractors::resolver::MentionContext {
        keys: k,
        subject: brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
        session: brain_core::SessionId::DEFAULT,
        memory_id: brain_core::MemoryId::from_raw(1),
    }
}

/// Fixed (namespace, space) scope for resolver tests.
fn test_scope() -> brain_metadata::RowScope {
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xA1; 16])
}

const NOW: u64 = 1_700_000_000_000_000_000;

// ---------------------------------------------------------------------------
// Test fixtures.
// ---------------------------------------------------------------------------

/// Deterministic embedder backed by a name → vector table. Lookups
/// for unknown keys land on a distant unit axis so the cosine is ~0.
struct ScriptedEmbedder {
    table: Mutex<HashMap<String, [f32; VECTOR_DIM]>>,
}

impl ScriptedEmbedder {
    fn new() -> Self {
        Self {
            table: Mutex::new(HashMap::new()),
        }
    }

    fn set(&self, key: &str, v: [f32; VECTOR_DIM]) {
        self.table.lock().unwrap().insert(key.to_string(), v);
    }
}

impl Dispatcher for ScriptedEmbedder {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            if let Some(v) = self.table.lock().unwrap().get(text).copied() {
                return Ok(v);
            }
            // Fallback: hash-derived far-axis vector so unknown inputs
            // never spuriously match the seed corpus.
            let h = blake3::hash(text.as_bytes());
            let axis = (u32::from_le_bytes([
                h.as_bytes()[0],
                h.as_bytes()[1],
                h.as_bytes()[2],
                h.as_bytes()[3],
            ]) as usize
                % (VECTOR_DIM - 64))
                + 64;
            let mut v = [0.0_f32; VECTOR_DIM];
            v[axis] = 1.0;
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
        [0x88; 16]
    }
}

/// Two-axis unit vector with cosine = peak_w when aligned with another
/// vector of the same peak axis.
fn axis_pair(peak: usize, co: usize, peak_w: f32, co_w: f32) -> [f32; VECTOR_DIM] {
    let mut v = [0.0_f32; VECTOR_DIM];
    let norm = (peak_w * peak_w + co_w * co_w).sqrt();
    v[peak] = peak_w / norm;
    v[co] = co_w / norm;
    v
}

fn fresh_db() -> (TempDir, MetadataDb) {
    let dir = TempDir::new().unwrap();
    let db = MetadataDb::open(dir.path().join("metadata.redb")).expect("open");
    (dir, db)
}

/// A space store whose entity pool the embedding tier probes, loaded
/// (empty) up front so every later publish lands in it.
fn fresh_hnsw() -> Arc<MetadataDb> {
    let dir = TempDir::new().unwrap().keep();
    let store = Arc::new(MetadataDb::open(dir.join("pool.redb")).unwrap());
    entity_pools::with_pool(&store, Lane::Entity, |_| ());
    store
}

fn deps_for(embedder: Arc<ScriptedEmbedder>, hnsw: Arc<MetadataDb>) -> EmbeddingDeps {
    EmbeddingDeps {
        pools: Arc::new(hnsw),
        embedder: embedder as Arc<dyn Dispatcher>,
        embed_threshold: brain_extractors::resolver::EMBED_RESOLVE_THRESHOLD,
    }
}

/// Resolve with the embedding tier wired and publish whatever tier-4
/// staged, mirroring the production `commit()`-then-flush sequence (these
/// tests commit on the next line and never roll back, so the flush is
/// ordered with the commit either way).
fn resolve_and_publish(
    wtxn: &redb::WriteTransaction,
    scope: brain_metadata::RowScope,
    surface_form: &str,
    entity_type_qname: &str,
    confidence: f32,
    now_unix_nanos: u64,
    embed_deps: Option<&EmbeddingDeps>,
) -> Result<Resolution, ResolverError> {
    let mut staged = StagedEntityVectors::new();
    let res = resolve_or_create_with_deps(
        wtxn,
        &mctx(&keys()),
        scope,
        surface_form,
        entity_type_qname,
        confidence,
        now_unix_nanos,
        embed_deps,
        &mut staged,
        &mut Disambiguation::Off,
    );
    if let Some(store) = embed_deps.and_then(|deps| deps.pools.entity_store(scope)) {
        staged.flush_into_pool(&store);
    }
    res
}

fn seed_entity(
    db: &mut MetadataDb,
    hnsw: &Arc<MetadataDb>,
    type_id: EntityTypeId,
    canonical: &str,
    vector: [f32; VECTOR_DIM],
) -> EntityId {
    let id = EntityId::new();
    let ent = Entity::new_active(
        id,
        type_id,
        canonical.into(),
        normalize_name(canonical),
        NOW,
    );
    let wtxn = db.write_txn().unwrap();
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &keys(),
        test_scope(),
        &ent,
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
        brain_core::SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .unwrap();
    wtxn.commit().unwrap();
    entity_pools::update_if_loaded(hnsw, Lane::Entity, |p| p.insert(id.to_bytes(), 0, &vector));
    id
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[test]
fn tier_embedding_resolves_near_paraphrase_and_writes_alias() {
    // Two vectors aligned on the same dominant axis with cosine ~0.95
    // — well above the 0.78 threshold.
    let stripe_v = axis_pair(10, 11, 1.0, 0.0);
    let paraphrase_v = axis_pair(10, 11, 0.95, 0.31);

    let embedder = Arc::new(ScriptedEmbedder::new());
    embedder.set("Stripe Payments", paraphrase_v);

    let (_dir, mut db) = fresh_db();
    let hnsw = fresh_hnsw();
    let target_id = seed_entity(
        &mut db,
        &hnsw,
        EntityType::PERSON_ID,
        "Stripe Inc.",
        stripe_v,
    );

    let deps = deps_for(embedder, hnsw.clone());
    let wtxn = db.write_txn().unwrap();
    let res = resolve_and_publish(
        &wtxn,
        test_scope(),
        "Stripe Payments",
        "brain:Person",
        0.9,
        NOW + 1,
        Some(&deps),
    )
    .unwrap();
    wtxn.commit().unwrap();

    assert_eq!(res.entity_id, target_id, "tier-3 should reuse the seed");
    assert_eq!(res.tier, ResolutionTier::Embedding);

    let rtxn = db.read_txn().unwrap();
    let got = entity_get(&rtxn, &keys(), target_id).unwrap().unwrap();
    assert!(
        got.aliases.iter().any(|a| a == "Stripe Payments"),
        "alias not written; got {:?}",
        got.aliases,
    );
}

#[test]
fn tier_embedding_below_threshold_creates_new_entity() {
    let stripe_v = axis_pair(10, 11, 1.0, 0.0);
    let bitcoin_v = axis_pair(200, 201, 1.0, 0.0);

    let embedder = Arc::new(ScriptedEmbedder::new());
    embedder.set("Bitcoin", bitcoin_v);

    let (_dir, mut db) = fresh_db();
    let hnsw = fresh_hnsw();
    let seed_id = seed_entity(
        &mut db,
        &hnsw,
        EntityType::PERSON_ID,
        "Stripe Inc.",
        stripe_v,
    );

    let deps = deps_for(embedder, hnsw.clone());
    let wtxn = db.write_txn().unwrap();
    let res = resolve_and_publish(
        &wtxn,
        test_scope(),
        "Bitcoin",
        "brain:Person",
        0.9,
        NOW + 1,
        Some(&deps),
    )
    .unwrap();
    wtxn.commit().unwrap();

    assert_eq!(res.tier, ResolutionTier::Created);
    assert_ne!(res.entity_id, seed_id, "below-threshold must not reuse");
    // Tier-4 also populates the space's entity pool.
    assert!(entity_pools::with_pool(&hnsw, Lane::Entity, |p| p
        .contains_owner(&res.entity_id.to_bytes())));
}

#[test]
fn tier_embedding_respects_entity_type() {
    // A Person and an Organization share an embedding peak — the
    // embedding tier's type filter must reject the Organization
    // candidate. The query is a paraphrase that surface-matches neither
    // seeded name (shares only the leading token, like the Stripe case
    // in `tier_embedding_resolves_near_paraphrase`), so the exact /
    // alias / partial-name tiers all miss and tier-3 (embedding) is the
    // one under test. ("Wong" alone would be a partial-name subset of
    // both seeded names and resolve at an earlier tier.)
    let shared_peak = axis_pair(42, 43, 1.0, 0.0);

    let embedder = Arc::new(ScriptedEmbedder::new());
    embedder.set("Wong Group", shared_peak);

    let (_dir, mut db) = fresh_db();
    let hnsw = fresh_hnsw();

    // Intern Organization type.
    let org_type_id = {
        let wtxn = db.write_txn().unwrap();
        let id = brain_metadata::entity::types::entity_type_intern(
            &wtxn,
            brain_metadata::TypeScope::base(brain_core::NamespaceId::SYSTEM.raw()),
            "Organization",
            Vec::new(),
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    };

    let wong_person_id = seed_entity(
        &mut db,
        &hnsw,
        EntityType::PERSON_ID,
        "Wong Industries",
        shared_peak,
    );
    let _org_id = seed_entity(
        &mut db,
        &hnsw,
        org_type_id,
        "Wong Holdings",
        axis_pair(42, 43, 0.998, 0.063),
    );

    let deps = deps_for(embedder, hnsw);
    let wtxn = db.write_txn().unwrap();
    let res = resolve_and_publish(
        &wtxn,
        test_scope(),
        "Wong Group",
        "brain:Person",
        0.9,
        NOW + 1,
        Some(&deps),
    )
    .unwrap();
    wtxn.commit().unwrap();

    assert_eq!(res.entity_id, wong_person_id);
    assert_eq!(res.tier, ResolutionTier::Embedding);
}

#[test]
fn tier_create_populates_hnsw_for_next_paraphrase() {
    // First resolve mints; second resolve of a paraphrase short-
    // circuits at tier-3b. Confirms the synchronous HNSW
    // population path closes the loop.
    let canonical_v = axis_pair(77, 78, 1.0, 0.0);
    let paraphrase_v = axis_pair(77, 78, 0.95, 0.31);

    let embedder = Arc::new(ScriptedEmbedder::new());
    embedder.set("Brand New Co", canonical_v);
    embedder.set("Brand New Company", paraphrase_v);

    let (_dir, db) = fresh_db();
    let hnsw = fresh_hnsw();

    let deps = deps_for(embedder, hnsw.clone());

    let wtxn = db.write_txn().unwrap();
    let r1 = resolve_and_publish(
        &wtxn,
        test_scope(),
        "Brand New Co",
        "brain:Person",
        0.9,
        NOW,
        Some(&deps),
    )
    .unwrap();
    wtxn.commit().unwrap();
    assert_eq!(r1.tier, ResolutionTier::Created);
    assert!(entity_pools::with_pool(&hnsw, Lane::Entity, |p| p
        .contains_owner(&r1.entity_id.to_bytes())));

    let wtxn = db.write_txn().unwrap();
    let r2 = resolve_and_publish(
        &wtxn,
        test_scope(),
        "Brand New Company",
        "brain:Person",
        0.9,
        NOW + 1,
        Some(&deps),
    )
    .unwrap();
    wtxn.commit().unwrap();
    assert_eq!(r2.entity_id, r1.entity_id);
    assert_eq!(r2.tier, ResolutionTier::Embedding);
}

#[test]
fn tier_embedding_threshold_constant_matches_spec() {
    // Regression guard: tightening the constant changes Recall@10
    // behaviour materially. Pin the default at 0.78.
    assert!((EMBED_RESOLVE_THRESHOLD - 0.78).abs() < 1e-6);
}
