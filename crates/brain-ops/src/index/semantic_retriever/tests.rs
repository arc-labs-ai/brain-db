//! Unit tests for `BrainSemanticRetriever`.
//!
//! Every memory read is per space: the exact scan of a space's own rows at or
//! below the brute-force tier, its own graph above it once the graph covers
//! it, and the exact scan until then. There is no shared memory graph to fall
//! back on. `register_space` declares a row count
//! independently of the rows planted, which is how the routing gate is reached
//! without planting twenty thousand memories: the gate reads the registry, the
//! coverage proof reads the timeline.

use brain_metadata::DeclScope;
use std::sync::Arc;

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{
    RankedItem, RankedItemId, SemanticError, SemanticFilters, SemanticFiltersConfigSlot,
    SemanticQuery, SemanticRetriever, SemanticRetrieverConfig, SemanticScope, SpaceVectorSource,
    SEMANTIC_EF_SEARCH_MAX,
};
use brain_metadata::tables::memory::{
    space_timeline_key, MemoryMetadata, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
};
use brain_metadata::tables::space::{space_key, SpaceMetadata, SPACES_TABLE};
use brain_metadata::MetadataDb;
use brain_planner::executor::context::NamespaceStores;
use tempfile::TempDir;

use super::BrainSemanticRetriever;

// ---------------------------------------------------------------------------
// Fixtures.
// ---------------------------------------------------------------------------

/// Every fixture row lives in the system namespace unless a test names
/// another.
fn ns() -> u32 {
    brain_core::NamespaceId::SYSTEM.raw()
}

/// Embedder that returns the provided vector when asked for any
/// text; ignores the input. Lets tests pretend the query text
/// "matches" a known memory.
struct FixedDispatcher {
    vector: [f32; VECTOR_DIM],
    fingerprint: [u8; 16],
}

impl Dispatcher for FixedDispatcher {
    fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok(self.vector) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(texts.iter().map(|_| self.vector).collect()) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        self.fingerprint
    }
}

/// A near-orthonormal vector — first slot is one-hot.
fn one_hot(slot: usize) -> [f32; VECTOR_DIM] {
    let mut v = [0.0f32; VECTOR_DIM];
    v[slot % VECTOR_DIM] = 1.0;
    v
}

/// A corpus with real distance structure: every vector shares one axis
/// with `graded(0)` and tilts away from it by a distinct amount, so cosine
/// similarity is strictly decreasing in `n` and every pair is
/// distinguishable. Mutually orthogonal one-hot vectors leave a graph walk
/// no gradient to follow and make the result rest on how `hnsw_rs`
/// happened to seed its layer assignment, which is fresh on every run.
/// Unit norm holds exactly, since `(1 - t^2) + t^2 == 1`.
fn graded(n: usize) -> [f32; VECTOR_DIM] {
    let mut v = [0.0; VECTOR_DIM];
    let t = n as f32 / 256.0;
    v[0] = (1.0 - t * t).sqrt();
    v[1 + (n % (VECTOR_DIM - 1))] = t;
    v
}

thread_local! {
    /// The resolver the current test's fixture built, so a planted row lands in
    /// its own space's store (architecture §2) whichever store a helper was
    /// handed.
    static FIXTURE_STORES: std::cell::RefCell<Option<NamespaceStores>> =
        const { std::cell::RefCell::new(None) };
}

/// The store `space` of `namespace` owns, and the id a memory in it at `slot`
/// carries: its space's ordinal is part of the id.
fn space_store_and_id(
    namespace: u32,
    space: SpaceId,
    slot: u64,
    version: u32,
) -> (Option<Arc<MetadataDb>>, MemoryId) {
    FIXTURE_STORES.with(|cell| {
        let Some(stores) = cell.borrow().clone() else {
            return (None, MemoryId::pack(namespace, slot, version));
        };
        let ns_id = brain_core::NamespaceId::from(namespace);
        let ord = stores.space_ord(ns_id, space).expect("space ordinal");
        let store = stores.space_at(ns_id, ord).expect("space store");
        (
            Some(store),
            MemoryId::pack_in(namespace, ord, slot, version),
        )
    })
}

/// The namespace's own store, for registry rows.
fn registry_store(namespace: u32) -> Option<Arc<MetadataDb>> {
    FIXTURE_STORES.with(|cell| {
        cell.borrow().as_ref().map(|stores| {
            stores
                .namespace(brain_core::NamespaceId::from(namespace))
                .expect("ns.meta")
        })
    })
}

/// A shard root with its shard store and its namespace resolver, plus the
/// SYSTEM namespace's own store — the file every fixture row is planted in,
/// and the one the retriever must resolve to for a query in that namespace.
///
/// The resolver is returned rather than rebuilt per retriever: two resolvers
/// over one shard root each open the same per-namespace file and redb refuses
/// the second open.
fn fresh_metadata() -> (TempDir, NamespaceStores, Arc<MetadataDb>) {
    let dir = TempDir::new().expect("tempdir");
    let shard = MetadataDb::open(dir.path().join("metadata.redb")).expect("open shard metadata");
    // Every per-memory payload is sealed, including the embedding this file
    // plants, so the resolver has to hand each namespace store a key source.
    let stores = NamespaceStores::new(Arc::new(shard), dir.path().to_path_buf()).with_key_sources(
        Arc::new(brain_planner::executor::context::FixtureKeySources),
    );
    let tenant = stores
        .space(brain_core::NamespaceId::SYSTEM, [0u8; 16])
        .expect("open the system namespace store");
    FIXTURE_STORES.with(|cell| *cell.borrow_mut() = Some(stores.clone()));
    (dir, stores, tenant)
}

/// The store holding `namespace`'s rows, from the same resolver the retriever
/// under test holds — so a row planted here is one the retriever can reach
/// only by resolving that namespace.
fn store_for(stores: &NamespaceStores, namespace: u32) -> Arc<MetadataDb> {
    stores
        .space(brain_core::NamespaceId::from(namespace), [0u8; 16])
        .expect("open namespace store")
}

/// Empty `SpaceVectorSource`, passed as the shard read path passes its arena:
/// every lane resolves vectors from the by-id vector rows, never from the
/// arena, so returning `None` for every slot proves no lane depends on arena
/// content.
struct EmptyArena;

impl SpaceVectorSource for EmptyArena {
    fn vector_at(&self, _slot: u64, _expected_version: u32) -> Option<[f32; VECTOR_DIM]> {
        None
    }
}

fn write_memory_row(
    metadata: &MetadataDb,
    id: MemoryId,
    space: SpaceId,
    kind: MemoryKind,
    created_at_unix_ms: u64,
) {
    write_memory_row_ns(
        metadata,
        id,
        brain_core::NamespaceId::SYSTEM,
        space,
        kind,
        created_at_unix_ms,
    );
}

/// Like `write_memory_row` but lets the test choose the namespace, so the
/// tenant-wall cases can seed a row that must be excluded for a caller
/// scoped to a different namespace.
fn write_memory_row_ns(
    metadata: &MetadataDb,
    id: MemoryId,
    namespace: brain_core::NamespaceId,
    space: SpaceId,
    kind: MemoryKind,
    created_at_unix_ms: u64,
) {
    let mem = MemoryMetadata::new_active(
        id,
        namespace,
        space,
        SessionId::from(0),
        id.slot(),
        id.version(),
        None,
        brain_core::TrustTier::Observed,
        kind,
        [0u8; 16],
        0.5,
        0,
        created_at_unix_ms.saturating_mul(1_000_000),
    );
    let wtxn = metadata.write_txn().expect("wtxn");
    {
        let mut table = wtxn.open_table(MEMORIES_TABLE).expect("open");
        table.insert(&id.raw().to_be_bytes(), &mem).expect("insert");
    }
    wtxn.commit().expect("commit");
}

/// Plant a memory: its `MEMORIES_TABLE` row, its
/// `MEMORIES_BY_SPACE_TIMELINE_TABLE` key (which both single-space lanes
/// range-scan), and its live artifact vector (the by-id store the lanes
/// resolve against). `tombstoned` flips the row's `ACTIVE` flag off, which is
/// what a soft FORGET leaves behind.
// Test fixture: the params map 1:1 onto the row/timeline/artifact fields a
// planted memory needs; bundling them into a struct would only obscure them.
#[allow(clippy::too_many_arguments)]
fn plant_memory(
    metadata: &MetadataDb,
    slot: u64,
    version: u32,
    space: SpaceId,
    session_id: u64,
    created_ms: u64,
    vector: [f32; VECTOR_DIM],
    tombstoned: bool,
) -> MemoryId {
    plant(
        metadata,
        slot,
        version,
        space,
        session_id,
        created_ms,
        Some(vector),
        tombstoned,
    )
}

/// `plant_memory` for the space lanes, where the slot version and the session
/// never vary: version 1, the default session.
fn plant_space_memory(
    metadata: &MetadataDb,
    slot: u64,
    space: SpaceId,
    created_ms: u64,
    vector: [f32; VECTOR_DIM],
    tombstoned: bool,
) -> MemoryId {
    plant_memory(metadata, slot, 1, space, 0, created_ms, vector, tombstoned)
}

/// Plant a memory's row and timeline key with no stored vector — what a space
/// looks like when the artifact store is momentarily behind its timeline
/// index.
fn plant_row_only(metadata: &MetadataDb, slot: u64, space: SpaceId, created_ms: u64) -> MemoryId {
    plant(metadata, slot, 1, space, 0, created_ms, None, false)
}

#[allow(clippy::too_many_arguments)]
fn plant(
    metadata: &MetadataDb,
    slot: u64,
    version: u32,
    space: SpaceId,
    session_id: u64,
    created_ms: u64,
    vector: Option<[f32; VECTOR_DIM]>,
    tombstoned: bool,
) -> MemoryId {
    use brain_metadata::tables::memory::flags;
    let (store, id) = space_store_and_id(0, space, slot, version);
    let metadata = store.as_deref().unwrap_or(metadata);
    let namespace = brain_core::NamespaceId::SYSTEM;
    let mut mem = MemoryMetadata::new_active(
        id,
        namespace,
        space,
        SessionId::from(session_id),
        id.slot(),
        id.version(),
        None,
        brain_core::TrustTier::Observed,
        MemoryKind::Semantic,
        [0u8; 16],
        0.5,
        0,
        created_ms.saturating_mul(1_000_000),
    );
    if tombstoned {
        mem.set_flag(flags::ACTIVE, false);
    }
    let space_bytes: [u8; 16] = space.into();
    let wtxn = metadata.write_txn().expect("wtxn");
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open memories");
        t.insert(&id.raw().to_be_bytes(), &mem).expect("insert row");
        let mut tl = wtxn
            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .expect("open timeline");
        let key = space_timeline_key(
            namespace.raw(),
            space_bytes,
            created_ms.saturating_mul(1_000_000),
            session_id,
            id.raw().to_be_bytes(),
        );
        tl.insert(&key[..], &()).expect("insert timeline");
    }
    // Outside the block: the vector seals against the memory row, so this
    // reads MEMORIES and the table above must be closed first.
    if let Some(v) = vector.as_ref() {
        plant_vector(&wtxn, id, v);
    }
    wtxn.commit().expect("commit");
    id
}

/// `plant_space_memory` in a chosen namespace: the id is packed with that
/// namespace, the row and timeline key carry it, and the caller passes the
/// store that namespace owns. Lets a test give two namespaces rows in the same
/// space name.
fn plant_ns(
    metadata: &MetadataDb,
    namespace: u32,
    slot: u64,
    space: SpaceId,
    created_ms: u64,
    vector: [f32; VECTOR_DIM],
) -> MemoryId {
    let (store, id) = space_store_and_id(namespace, space, slot, 1);
    let metadata = store.as_deref().unwrap_or(metadata);
    let ns_id = brain_core::NamespaceId::from(namespace);
    let mem = MemoryMetadata::new_active(
        id,
        ns_id,
        space,
        SessionId::from(0),
        id.slot(),
        id.version(),
        None,
        brain_core::TrustTier::Observed,
        MemoryKind::Semantic,
        [0u8; 16],
        0.5,
        0,
        created_ms.saturating_mul(1_000_000),
    );
    let space_bytes: [u8; 16] = space.into();
    let wtxn = metadata.write_txn().expect("wtxn");
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).expect("open memories");
        t.insert(&id.raw().to_be_bytes(), &mem).expect("insert row");
        let mut tl = wtxn
            .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
            .expect("open timeline");
        let key = space_timeline_key(
            namespace,
            space_bytes,
            created_ms.saturating_mul(1_000_000),
            0,
            id.raw().to_be_bytes(),
        );
        tl.insert(&key[..], &()).expect("insert timeline");
    }
    // Outside the block: the vector seals against the memory row, so this
    // reads MEMORIES and the table above must be closed first.
    plant_vector(&wtxn, id, &vector);
    wtxn.commit().expect("commit");
    id
}

/// Seed a memory's ENCODE-time embedding where the live write path puts it:
/// the by-id `memory_vectors` table, **sealed** under whichever key the
/// memory row's subject column names, with the little-endian run as the
/// plaintext. The row must already be in this transaction — the write path's
/// own rule, not a test convenience.
/// The memory row a vector belongs to, with nothing else: no text, no
/// timeline entry, no space registration.
///
/// A vector is a payload under the key its memory row names, so **there is no
/// vector row without a memory row** — the write path's rule, not a test
/// convenience. A test that wants only a vector still has to say whose it is.
fn plant_bare_row(wtxn: &redb::WriteTransaction, id: MemoryId) {
    let mem = MemoryMetadata::new_active(
        id,
        id.namespace(),
        SpaceId::from([0u8; 16]),
        SessionId::from(0),
        id.slot(),
        id.version(),
        None,
        brain_core::TrustTier::Observed,
        MemoryKind::Semantic,
        [0u8; 16],
        0.5,
        0,
        1_000,
    );
    wtxn.open_table(MEMORIES_TABLE)
        .expect("open memories")
        .insert(&id.raw().to_be_bytes(), &mem)
        .expect("insert row");
}

fn plant_vector(wtxn: &redb::WriteTransaction, id: MemoryId, vector: &[f32; VECTOR_DIM]) {
    let mut bytes = Vec::with_capacity(VECTOR_DIM * 4);
    for f in vector {
        bytes.extend_from_slice(&f.to_le_bytes());
    }
    brain_metadata::tables::memory_payload::put_vector_self_scoped(
        wtxn,
        Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
        id,
        &bytes,
    )
    .expect("plant vector");
}

/// Register a space in the SPACES table with an explicit `memory_count` —
/// the routing input that chooses between the exact scan, the space's own
/// graph once it covers the space.
fn register_space(metadata: &MetadataDb, space: SpaceId, memory_count: u64) {
    let space_bytes: [u8; 16] = space.into();
    let mut meta = SpaceMetadata::new(0, String::new(), None);
    meta.memory_count = memory_count;
    // The registry is the namespace's own state, in its `ns.meta`.
    let registry = registry_store(ns());
    let metadata = registry.as_deref().unwrap_or(metadata);
    let wtxn = metadata.write_txn().expect("wtxn");
    {
        let mut t = wtxn.open_table(SPACES_TABLE).expect("open spaces");
        t.insert(&space_key(ns(), space_bytes), &meta)
            .expect("insert space");
    }
    wtxn.commit().expect("commit");
}

fn build_retriever(stores: NamespaceStores) -> BrainSemanticRetriever {
    build_retriever_for_query(stores, one_hot(0))
}

/// Retriever whose embedder answers every text with `query`, so a test can
/// aim the cue at a known planted memory.
fn build_retriever_for_query(
    stores: NamespaceStores,
    query: [f32; VECTOR_DIM],
) -> BrainSemanticRetriever {
    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: query,
        fingerprint: [0u8; 16],
    });
    BrainSemanticRetriever::new(embedder, stores)
}

/// Retriever whose embedder reports `embedder_fp` and whose indexes are
/// built from `index_fp`.
fn build_retriever_with_models(
    stores: NamespaceStores,
    embedder_fp: [u8; 16],
    index_fp: [u8; 16],
) -> BrainSemanticRetriever {
    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: embedder_fp,
    });
    BrainSemanticRetriever::new(embedder, stores).with_active_model_fp(index_fp)
}

fn ids(result: &[RankedItem]) -> Vec<MemoryId> {
    result
        .iter()
        .filter_map(|item| match item.id {
            RankedItemId::Memory(id) => Some(id),
            _ => None,
        })
        .collect()
}

/// Run a single-space memory query through the shard read path.
fn retrieve_space(
    retriever: &BrainSemanticRetriever,
    config: &SemanticRetrieverConfig,
    query: [f32; VECTOR_DIM],
) -> Vec<RankedItem> {
    retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(query)),
            SemanticScope::Memory,
            config,
            Some(&EmptyArena),
        )
        .expect("retrieve")
}

/// One warm call, through the `SemanticRetriever` trait object the background
/// driver holds — so the wiring the driver depends on is exercised, not only
/// the inherent method.
fn warm_once(retriever: &BrainSemanticRetriever, budget: usize) -> usize {
    let driver: &dyn SemanticRetriever = retriever;
    driver.warm_space_graphs(budget)
}

/// Drive the warm pass to completion and return the vectors it folded. One
/// call folds at most `SPACE_GRAPH_WARM_BUDGET`, so a space wider than one
/// budget takes several.
fn warm(retriever: &BrainSemanticRetriever) -> usize {
    let mut total = 0usize;
    for _ in 0..100_000 {
        let folded = warm_once(retriever, super::SPACE_GRAPH_WARM_BUDGET);
        if folded == 0 {
            return total;
        }
        total += folded;
    }
    panic!("warm pass never drained: folded {total}");
}

fn bruteforce_config(threshold: f32) -> SemanticRetrieverConfig {
    SemanticRetrieverConfig {
        similarity_threshold: threshold,
        top_k: 10,
        ..Default::default()
    }
}

fn filters_for(space: SpaceId, sessions: Vec<u64>) -> SemanticRetrieverConfig {
    let mut cfg = bruteforce_config(0.5);
    cfg.filters = SemanticFiltersConfigSlot(SemanticFilters {
        namespace_id: ns(),
        space_ids: vec![space],
        session_ids: sessions,
        ..Default::default()
    });
    cfg
}

/// A single-space config that admits every cosine, so a graded corpus's whole
/// ordering is observable rather than truncated by a threshold.
fn space_config(space: SpaceId) -> SemanticRetrieverConfig {
    SemanticRetrieverConfig {
        top_k: 10,
        filters: SemanticFiltersConfigSlot(SemanticFilters {
            namespace_id: ns(),
            space_ids: vec![space],
            ..Default::default()
        }),
        ..Default::default()
    }
}

// ---------------------------------------------------------------------------
// Embedding-model gate.
// ---------------------------------------------------------------------------

#[test]
fn a_cue_from_another_model_is_refused() {
    let (_dir, stores, _metadata) = fresh_metadata();
    let retriever = build_retriever_with_models(stores, [0xAB; 16], [0xCD; 16]);

    let err = retriever
        .retrieve(
            &SemanticQuery::Text("anything".into()),
            SemanticScope::Memory,
            &SemanticRetrieverConfig::default(),
            None,
        )
        .expect_err("a cue from another embedding model must not be scored");
    assert!(
        matches!(err, SemanticError::EmbedderFingerprintMismatch { .. }),
        "got {err:?}"
    );
}

#[test]
fn a_cue_from_the_indexed_model_is_served() {
    let (_dir, stores, _metadata) = fresh_metadata();
    let retriever = build_retriever_with_models(stores, [0xAB; 16], [0xAB; 16]);

    retriever
        .retrieve(
            &SemanticQuery::Text("anything".into()),
            SemanticScope::Memory,
            &SemanticRetrieverConfig::default(),
            None,
        )
        .expect("the indexed model's own cue is served");
}

// ---------------------------------------------------------------------------
// Scope dispatch / validation.
// ---------------------------------------------------------------------------

#[test]
fn statement_scope_without_handle_returns_empty() {
    let (_dir, stores, _metadata) = fresh_metadata();
    let retriever = build_retriever(stores);

    let result = retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Statement,
            &SemanticRetrieverConfig::default(),
            None,
        )
        .expect("retrieve");
    assert!(result.is_empty());
}

#[test]
fn ef_search_above_max_errors() {
    let (_dir, stores, _metadata) = fresh_metadata();
    let retriever = build_retriever(stores);

    let cfg = SemanticRetrieverConfig {
        ef_search: SEMANTIC_EF_SEARCH_MAX + 1,
        ..Default::default()
    };
    let err = retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Memory,
            &cfg,
            None,
        )
        .expect_err("rejects");
    assert!(matches!(err, SemanticError::QueryParseFailed(_)));
}

#[test]
fn wrong_scope_filter_errors() {
    let (_dir, stores, _metadata) = fresh_metadata();
    let retriever = build_retriever(stores);

    let cfg = SemanticRetrieverConfig {
        filters: SemanticFiltersConfigSlot(SemanticFilters {
            namespace_id: ns(),
            predicate_id: Some(brain_core::PredicateId::from(7)),
            ..Default::default()
        }),
        ..Default::default()
    };
    let err = retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Memory,
            &cfg,
            None,
        )
        .expect_err("rejects");
    assert!(matches!(err, SemanticError::QueryParseFailed(_)));
}

#[test]
fn empty_memory_corpus_returns_no_hits() {
    let (_dir, stores, _metadata) = fresh_metadata();
    let retriever = build_retriever(stores);

    let result = retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Memory,
            &SemanticRetrieverConfig::default(),
            None,
        )
        .expect("retrieve");
    assert!(result.is_empty());
}

// ---------------------------------------------------------------------------
// Memory scope end-to-end: planted rows, read per space.
// ---------------------------------------------------------------------------

/// A namespace-wide read with no filter beyond the namespace.
fn namespace_config(namespace: u32) -> SemanticRetrieverConfig {
    SemanticRetrieverConfig {
        top_k: 10,
        filters: SemanticFiltersConfigSlot(SemanticFilters {
            namespace_id: namespace,
            ..Default::default()
        }),
        ..Default::default()
    }
}

fn retrieve_with(
    retriever: &BrainSemanticRetriever,
    cfg: &SemanticRetrieverConfig,
    query: [f32; VECTOR_DIM],
) -> Vec<RankedItem> {
    retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(query)),
            SemanticScope::Memory,
            cfg,
            None,
        )
        .expect("retrieve")
}

#[test]
fn memory_scope_returns_ranked_hits() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let id1 = plant_space_memory(&metadata, 1, space, 1_000, one_hot(0), false);
    plant_space_memory(&metadata, 2, space, 2_000, one_hot(10), false);
    register_space(&metadata, space, 2);

    let retriever = build_retriever(stores);
    let result = retrieve_with(&retriever, &namespace_config(ns()), one_hot(0));

    assert!(!result.is_empty(), "must return at least one hit");
    assert_eq!(result[0].id, RankedItemId::Memory(id1));
    assert_eq!(result[0].rank, 1);
}

#[test]
fn space_id_filter_narrows() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space_a = SpaceId::new();
    let space_b = SpaceId::new();
    let id1 = plant_space_memory(&metadata, 1, space_a, 0, one_hot(0), false);
    plant_space_memory(&metadata, 2, space_b, 0, one_hot(1), false);
    register_space(&metadata, space_a, 1);
    register_space(&metadata, space_b, 1);

    let retriever = build_retriever(stores);
    let result = retrieve_with(&retriever, &space_config(space_a), one_hot(0));

    assert_eq!(
        ids(&result),
        vec![id1],
        "space filter must select exactly id1"
    );
}

/// A namespace-wide read probes every space of the namespace on its own and
/// merges the hits by cosine, so the best hit of each space competes for
/// the shared top-k.
#[test]
fn a_namespace_wide_read_merges_every_space_by_score() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space_a = SpaceId::new();
    let space_b = SpaceId::new();
    let mut near = [0.0_f32; VECTOR_DIM];
    near[0] = 0.8;
    near[1] = 0.6;
    let best = plant_space_memory(&metadata, 1, space_a, 0, one_hot(0), false);
    plant_space_memory(&metadata, 2, space_a, 0, one_hot(5), false);
    let second = plant_space_memory(&metadata, 3, space_b, 0, near, false);
    register_space(&metadata, space_a, 2);
    register_space(&metadata, space_b, 1);

    let retriever = build_retriever(stores);
    let mut cfg = namespace_config(ns());
    cfg.top_k = 2;
    let result = retrieve_with(&retriever, &cfg, one_hot(0));

    assert_eq!(ids(&result), vec![best, second]);
    assert_eq!(result[1].rank, 2);
    assert!(result[0].score > result[1].score);
}

#[test]
fn namespace_filter_excludes_foreign_namespace() {
    // The tenant wall, both halves. Three memories sit at the exact query
    // vector, so no vector match can explain an exclusion:
    //   `mine`     — the caller's namespace, in that namespace's own space
    //                store
    //   `theirs`   — a foreign namespace, in ITS own store, which the lane
    //                must not resolve for this caller
    //   `stowaway` — a foreign-namespace row sitting in the CALLER's space
    //                store, which is what the row-level wall exists for:
    //                resolving the right store is not on its own enough
    let (_dir, _stores, system) = fresh_metadata();
    let space = SpaceId::new();
    let own_ns = 7u32;
    let foreign_ns = 9u32;
    let mine = plant_ns(&system, own_ns, 1, space, 0, one_hot(0));
    let theirs = plant_ns(&system, foreign_ns, 2, space, 0, one_hot(0));
    let (own_store, _) = space_store_and_id(own_ns, space, 3, 1);
    let own_store = own_store.expect("own space store");
    let stowaway = MemoryId::pack(foreign_ns, 3, 1);
    write_memory_row_ns(
        &own_store,
        stowaway,
        brain_core::NamespaceId::from(foreign_ns),
        space,
        MemoryKind::Episodic,
        0,
    );
    {
        let wtxn = own_store.write_txn().expect("wtxn");
        plant_vector(&wtxn, stowaway, &one_hot(0));
        wtxn.commit().expect("commit");
    }
    register_space_in(&system, own_ns, space, 2);
    register_space_in(&system, foreign_ns, space, 1);

    let retriever = build_retriever(_stores);
    let found = ids(&retrieve_with(
        &retriever,
        &namespace_config(own_ns),
        one_hot(0),
    ));

    assert!(
        found.contains(&mine),
        "own-namespace memory must be returned, got {found:?}"
    );
    assert!(
        !found.contains(&theirs),
        "a foreign namespace's own store is never resolved for this caller, got {found:?}"
    );
    assert!(
        !found.contains(&stowaway),
        "the row-level wall must exclude a foreign-namespace row even in the caller's own \
         store, got {found:?}"
    );
}

#[test]
fn created_at_range_filter_narrows() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    plant_space_memory(&metadata, 1, space, 100, one_hot(0), false);
    let middle = plant_space_memory(&metadata, 2, space, 500, one_hot(1), false);
    plant_space_memory(&metadata, 3, space, 900, one_hot(2), false);
    register_space(&metadata, space, 3);

    let retriever = build_retriever(stores);
    let mut cfg = namespace_config(ns());
    cfg.filters.0.created_at_ms = Some(200..=800);
    let result = retrieve_with(&retriever, &cfg, one_hot(1));

    assert_eq!(
        ids(&result),
        vec![middle],
        "only the middle doc should match"
    );
}

#[test]
fn text_query_path_routes_through_embedder() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    plant_space_memory(&metadata, 1, space, 0, one_hot(0), false);
    register_space(&metadata, space, 1);

    // The embedder ignores its input and always returns one_hot(0).
    // Querying for an unrelated text still matches.
    let retriever = build_retriever(stores);
    let result = retriever
        .retrieve(
            &SemanticQuery::Text("totally unrelated text".into()),
            SemanticScope::Memory,
            &namespace_config(ns()),
            None,
        )
        .expect("retrieve");

    assert!(!result.is_empty(), "the embedder path must reach the space");
}

#[test]
fn similarity_threshold_drops_low_scores() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    plant_space_memory(&metadata, 1, space, 0, one_hot(0), false);
    plant_space_memory(&metadata, 2, space, 0, one_hot(100), false);
    register_space(&metadata, space, 2);

    let retriever = build_retriever(stores);
    // Threshold so high only the exact match survives.
    let mut cfg = namespace_config(ns());
    cfg.similarity_threshold = 0.95;
    let result = retrieve_with(&retriever, &cfg, one_hot(0));

    assert_eq!(result.len(), 1);
    assert!(result[0].score >= 0.95);
}

// ---------------------------------------------------------------------------
// Single-space exact-scan lane.
// ---------------------------------------------------------------------------

#[test]
fn bruteforce_returns_planted_space_exact_topk() {
    let (_dir, stores, metadata) = fresh_metadata();

    let space_a = SpaceId::new();
    let space_b = SpaceId::new();

    // Space A (sparse, planted): three memories, distinct one-hot vectors.
    // Slot 10 == query; slots 11/12 orthogonal.
    let id_match = plant_memory(&metadata, 10, 1, space_a, 0, 100, one_hot(0), false);
    plant_memory(&metadata, 11, 1, space_a, 0, 101, one_hot(1), false);
    plant_memory(&metadata, 12, 1, space_a, 0, 102, one_hot(2), false);
    register_space(&metadata, space_a, 3);

    // Space B (decoy-heavy): many memories at the exact query vector. If
    // the lane leaked across spaces these would flood the result.
    for slot in 100..200u64 {
        plant_memory(&metadata, slot, 1, space_b, 0, 50, one_hot(0), false);
    }
    register_space(&metadata, space_b, 100);

    let retriever = build_retriever(stores);
    let result = retrieve_space(&retriever, &filters_for(space_a, vec![]), one_hot(0));

    // Exact recall: only space A's slot-10 clears the 0.5 threshold
    // (cosine 1.0); slots 11/12 are orthogonal; space B never scanned.
    assert_eq!(result.len(), 1, "exactly the one on-topic space-A memory");
    assert_eq!(result[0].id, RankedItemId::Memory(id_match));
    assert!(result[0].score >= 0.99);
}

#[test]
fn bruteforce_respects_threshold_on_nonsense_query() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space_a = SpaceId::new();
    plant_memory(&metadata, 10, 1, space_a, 0, 100, one_hot(0), false);
    plant_memory(&metadata, 11, 1, space_a, 0, 101, one_hot(1), false);
    register_space(&metadata, space_a, 2);

    let retriever = build_retriever(stores);
    // Orthogonal to every planted vector → cosine 0 everywhere. All
    // candidates resolve a vector, so the lane runs (no fallthrough) and
    // simply returns nothing above threshold.
    let result = retrieve_space(&retriever, &filters_for(space_a, vec![]), one_hot(50));
    assert!(result.is_empty(), "no vector clears the 0.5 threshold");
}

#[test]
fn bruteforce_session_filter_applies_inline() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space_a = SpaceId::new();
    // Two memories, same vector, different sessions.
    let id_s1 = plant_memory(&metadata, 10, 1, space_a, 1, 100, one_hot(0), false);
    plant_memory(&metadata, 11, 1, space_a, 2, 101, one_hot(0), false);
    register_space(&metadata, space_a, 2);

    let retriever = build_retriever(stores);
    let result = retrieve_space(&retriever, &filters_for(space_a, vec![1]), one_hot(0));
    assert_eq!(result.len(), 1, "only session 1 survives the inline filter");
    assert_eq!(result[0].id, RankedItemId::Memory(id_s1));
}

#[test]
fn a_space_too_large_to_scan_is_served_by_its_own_graph() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space_a = SpaceId::new();
    let id = plant_memory(&metadata, 10, 1, space_a, 0, 100, one_hot(0), false);
    // memory_count above the cap → the exact scan declines and the space is
    // served by its own HNSW graph instead.
    register_space(&metadata, space_a, super::SPACE_BRUTEFORCE_MAX + 1);

    let retriever = build_retriever(stores);
    let result = retrieve_space(&retriever, &filters_for(space_a, vec![]), one_hot(0));
    // The space's graph absorbed its one row on the query's catch-up.
    assert_eq!(
        result.len(),
        1,
        "the space's own graph serves the oversized space"
    );
    assert_eq!(result[0].id, RankedItemId::Memory(id));
}

// ---------------------------------------------------------------------------
// Same-run encodes resolve via the by-id vector rows, and forgotten rows.
// ---------------------------------------------------------------------------

#[test]
fn bruteforce_resolves_same_run_encodes_via_artifact_store() {
    // A fresh small-space tenant writes memories this run. Those vectors live
    // only in the by-id vector rows (the arena mmap is populated solely by
    // WAL recovery on restart). A space-scoped RECALL must still find them.
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let id = plant_memory(&metadata, 10, 1, space, 0, 100, one_hot(0), false);
    register_space(&metadata, space, 1);

    let retriever = build_retriever(stores);
    let result = retrieve_space(&retriever, &filters_for(space, vec![]), one_hot(0));

    assert_eq!(result.len(), 1, "same-run encode must be recalled");
    assert_eq!(result[0].id, RankedItemId::Memory(id));
}

/// A row whose vector has not landed is skipped; the rest of the space still
/// answers.
#[test]
fn the_exact_scan_skips_a_row_with_no_stored_vector() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    plant_row_only(&metadata, 10, space, 100);
    let ready = plant_memory(&metadata, 11, 1, space, 0, 101, one_hot(0), false);
    register_space(&metadata, space, 2);

    let retriever = build_retriever(stores);
    let found = ids(&retrieve_space(
        &retriever,
        &filters_for(space, vec![]),
        one_hot(0),
    ));

    assert_eq!(found, vec![ready]);
}

/// `include_tombstoned` admits forgotten rows, and such a read is always
/// served by the exact scan over the space's memory rows: a space's graph is
/// folded from its live timeline and cannot promise to hold a forgotten row.
/// The same planted space is read small and large, under both settings, and
/// the lane that served is pinned.
#[test]
fn include_tombstoned_is_served_by_the_exact_scan() {
    for rows in [2u64, super::SPACE_BRUTEFORCE_MAX + 1] {
        for requested in [false, true] {
            let (_dir, stores, metadata) = fresh_metadata();
            let space = SpaceId::new();
            // Both at the exact cue, so only the tombstone gate can separate
            // them.
            let live = plant_memory(&metadata, 10, 1, space, 0, 100, one_hot(0), false);
            let dead = plant_memory(&metadata, 11, 1, space, 0, 101, one_hot(0), true);
            register_space(&metadata, space, rows);
            let retriever = build_retriever(stores);

            let mut cfg = filters_for(space, vec![]);
            cfg.filters.0.include_tombstoned = requested;

            let found = ids(&retrieve_space(&retriever, &cfg, one_hot(0)));

            let graph = retriever.space_graph_nodes(ns(), space.into());
            if rows > super::SPACE_BRUTEFORCE_MAX && !requested {
                assert!(
                    graph.is_some(),
                    "a live-only read of a large space is routed to its graph"
                );
            } else {
                assert_eq!(
                    graph, None,
                    "this read is an exact scan and builds no graph"
                );
            }
            assert!(
                found.contains(&live),
                "the live memory must surface ({rows} rows, include_tombstoned={requested}): {found:?}"
            );
            assert_eq!(
                found.contains(&dead),
                requested,
                "a forgotten memory surfaces exactly when asked for ({rows} rows): {found:?}"
            );
        }
    }
}

#[test]
fn a_namespace_wide_read_excludes_forgotten_rows_unless_asked() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();

    // 3 live + 3 forgotten, all at the exact query vector so cosine alone
    // cannot separate them — only the tombstone gate can. top_k=3: if the
    // forgotten rows were admitted they could fill the whole window.
    let live_ids: Vec<MemoryId> = (1..=3u64)
        .map(|slot| plant_space_memory(&metadata, slot, space, slot, one_hot(0), false))
        .collect();
    let dead_ids: Vec<MemoryId> = (10..=12u64)
        .map(|slot| plant_space_memory(&metadata, slot, space, slot, one_hot(0), true))
        .collect();
    register_space(&metadata, space, 6);
    let retriever = build_retriever(stores);

    let mut cfg = namespace_config(ns());
    cfg.top_k = 3;
    let found = ids(&retrieve_with(&retriever, &cfg, one_hot(0)));
    assert_eq!(found.len(), 3, "top_k live rows, none starved");
    for id in &live_ids {
        assert!(found.contains(id), "live {id:?} must be present");
    }

    let mut cfg2 = namespace_config(ns());
    cfg2.filters.0.include_tombstoned = true;
    let found2 = ids(&retrieve_with(&retriever, &cfg2, one_hot(0)));
    for id in dead_ids.iter().chain(live_ids.iter()) {
        assert!(
            found2.contains(id),
            "{id:?} admitted with include_tombstoned"
        );
    }
}

// ---------------------------------------------------------------------------
// Per-space HNSW lane: routing, the build's home, and coverage.
// ---------------------------------------------------------------------------

#[test]
fn a_space_over_the_threshold_is_served_by_its_own_graph() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let planted: Vec<MemoryId> = (1..=5usize)
        .map(|slot| {
            plant_space_memory(
                &metadata,
                slot as u64,
                space,
                slot as u64,
                one_hot(slot),
                false,
            )
        })
        .collect();
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let retriever = build_retriever_for_query(stores, one_hot(1));
    let config = space_config(space);

    retrieve_space(&retriever, &config, one_hot(1));
    warm(&retriever);
    let result = retrieve_space(&retriever, &config, one_hot(1));

    assert_eq!(
        result[0].id,
        RankedItemId::Memory(planted[0]),
        "the space's own graph must rank the exact match first"
    );
    assert_eq!(
        retriever.space_graph_nodes(ns(), space.into()),
        Some(5),
        "every row the space's timeline lists must be in its graph"
    );
}

/// A built graph is written to the space's `graph.hnsw` as structure only,
/// and a later activation (a fresh retriever, as after an eviction or a
/// restart) serves from that file instead of rebuilding.
#[test]
fn a_built_graph_is_persisted_without_vectors_and_served_after_reactivation() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let planted: Vec<MemoryId> = (1..=40usize)
        .map(|n| plant_space_memory(&metadata, n as u64, space, n as u64, graded(n), false))
        .collect();
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let config = space_config(space);

    let first = build_retriever_for_query(stores.clone(), graded(1));
    retrieve_space(&first, &config, graded(1));
    warm(&first);
    let built = retrieve_space(&first, &config, graded(1));
    assert_eq!(built[0].id, RankedItemId::Memory(planted[0]));

    let path = stores
        .space_paths(brain_core::NamespaceId::from(ns()), space)
        .unwrap()
        .graph_hnsw();
    let bytes = std::fs::read(&path).expect("a built graph is persisted");
    // Not one vector is in the file: no stored vector's leading 16 bytes
    // appear anywhere in it.
    for n in 1..=40usize {
        let v = graded(n);
        let head: Vec<u8> = v[..4].iter().flat_map(|x| x.to_le_bytes()).collect();
        assert!(
            !bytes.windows(16).any(|w| w == head.as_slice()),
            "vector {n} leaked"
        );
    }

    let second = build_retriever_for_query(stores, graded(1));
    retrieve_space(&second, &config, graded(1));
    assert_eq!(
        warm_once(&second, super::SPACE_GRAPH_WARM_BUDGET),
        1,
        "reactivation is one load of the persisted graph, not a refold of its rows"
    );
    assert_eq!(second.space_graph_nodes(ns(), space.into()), Some(40));
    let reloaded = retrieve_space(&second, &config, graded(1));
    assert_eq!(ids(&reloaded), ids(&built));
}

/// Each space's HyPE points live in that space's own pool: two spaces whose
/// memories carry the very same question vector never answer for each
/// other, whether the space is scanned exactly or served by its graph.
#[test]
fn a_hype_hit_never_crosses_into_another_space() {
    for rows in [2u64, super::SPACE_BRUTEFORCE_MAX + 1] {
        let (_dir, stores, metadata) = fresh_metadata();
        let (mine, theirs) = (SpaceId::new(), SpaceId::new());
        // Direct vectors orthogonal to the cue: only a HyPE hit can reach
        // either memory.
        let my_memory = plant_space_memory(&metadata, 1, mine, 1, one_hot(7), false);
        let their_memory = plant_space_memory(&metadata, 2, theirs, 1, one_hot(8), false);
        register_space(&metadata, mine, rows);
        register_space(&metadata, theirs, rows);
        for (space, memory) in [(mine, my_memory), (theirs, their_memory)] {
            let (store, _) = space_store_and_id(ns(), space, 0, 1);
            put_hype(&store.expect("space store"), memory, &graded(0));
        }
        let retriever = build_retriever_for_query(stores, graded(0));
        let mut config = space_config(mine);
        config.similarity_threshold = 0.3;
        retrieve_space(&retriever, &config, graded(0));
        warm(&retriever);

        let found = ids(&retrieve_space(&retriever, &config, graded(0)));
        assert!(found.contains(&my_memory), "{rows} rows: {found:?}");
        assert!(
            !found.contains(&their_memory),
            "another space's question vector must never answer here ({rows} rows): {found:?}"
        );
    }
}

/// The recall the lane actually delivers, against an exhaustive scan of
/// the same space. `graded` makes the exhaustive top-10 the ten lowest
/// `n`, so the truth set needs no second scan to compute. The walk is
/// approximate, so the bar is a recall floor plus an exact top-1 — not an
/// identity assertion, which would pass on one layer seeding and fail on
/// the next.
#[test]
fn a_space_graph_matches_an_exhaustive_scan_of_the_space() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let planted: Vec<MemoryId> = (1..=200usize)
        .map(|n| plant_space_memory(&metadata, n as u64, space, n as u64, graded(n), false))
        .collect();
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let retriever = build_retriever_for_query(stores, graded(0));
    let config = space_config(space);

    let scanned = ids(&retrieve_space(&retriever, &config, graded(0)));
    assert_eq!(
        scanned.first(),
        Some(&planted[0]),
        "the first query is answered by the exact scan"
    );
    assert_eq!(
        retriever.space_graph_nodes(ns(), space.into()),
        Some(0),
        "the first query marks the space; it does not build it"
    );
    assert_eq!(
        warm(&retriever),
        200,
        "the warm pass folds every row the space's timeline lists"
    );

    let result = retrieve_space(&retriever, &config, graded(0));

    assert_eq!(result.len(), 10, "the lane must fill top_k");
    let truth: std::collections::HashSet<MemoryId> = planted[..10].iter().copied().collect();
    let found = ids(&result);
    let hit = found.iter().filter(|id| truth.contains(id)).count();
    let recall = hit as f32 / truth.len() as f32;
    println!("per-space graph recall@10 over a 200-row space: {recall:.3}");
    assert!(
        recall >= 0.9,
        "recall@10 against an exhaustive scan was {recall:.3}, found {found:?}"
    );
    assert_eq!(found[0], planted[0], "the nearest row must rank first");
    assert!(
        result.windows(2).all(|pair| pair[0].score >= pair[1].score),
        "similarity must be non-increasing: {result:?}"
    );
}

#[test]
fn a_space_under_the_threshold_still_takes_brute_force() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let top = plant_space_memory(&metadata, 1, space, 1, one_hot(1), false);
    plant_space_memory(&metadata, 2, space, 2, one_hot(2), false);
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX);
    let retriever = build_retriever_for_query(stores, one_hot(1));

    let result = retrieve_space(&retriever, &space_config(space), one_hot(1));

    assert_eq!(result[0].id, RankedItemId::Memory(top));
    assert_eq!(
        retriever.space_graph_nodes(ns(), space.into()),
        None,
        "a space at or below the exact-scan cap must hold no graph"
    );
}

/// The build belongs to the warm pass, not to a caller. A space with more
/// rows outstanding than a query absorbs is served by the exact scan however
/// many times it is queried, and a part-folded graph is left alone.
#[test]
fn a_cold_space_is_built_by_the_warm_pass_not_by_its_queries() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let rows = super::SPACE_GRAPH_WARM_BUDGET + super::SPACE_GRAPH_CATCHUP_MAX + 1;
    let planted: Vec<MemoryId> = (1..=rows)
        .map(|n| plant_space_memory(&metadata, n as u64, space, n as u64, graded(n), false))
        .collect();
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let retriever = build_retriever_for_query(stores, graded(0));
    let config = space_config(space);

    for n in 1..=3 {
        assert_eq!(
            ids(&retrieve_space(&retriever, &config, graded(0))).first(),
            planted.first(),
            "query {n} is answered by the exact scan"
        );
    }
    assert_eq!(
        retriever.space_graph_nodes(ns(), space.into()),
        Some(0),
        "the space holds an empty graph, waiting on the warm pass"
    );

    assert_eq!(
        warm_once(&retriever, super::SPACE_GRAPH_WARM_BUDGET),
        super::SPACE_GRAPH_WARM_BUDGET,
        "one warm call folds exactly its budget"
    );
    assert_eq!(
        ids(&retrieve_space(&retriever, &config, graded(0))).first(),
        planted.first(),
        "an uncovered space is still answered, by the exact scan"
    );
    assert_eq!(
        retriever.space_graph_nodes(ns(), space.into()),
        Some(super::SPACE_GRAPH_WARM_BUDGET),
        "a query does not fold a space that needs a build"
    );

    warm(&retriever);
    let found = ids(&retrieve_space(&retriever, &config, graded(0)));
    assert_eq!(
        retriever.space_graph_nodes(ns(), space.into()),
        Some(rows),
        "the warm pass covers the space"
    );
    assert_eq!(
        found.first(),
        planted.first(),
        "the covered graph ranks the nearest row first: {found:?}"
    );
}

/// A write that lands behind where the warm pass had reached is folded in
/// like any other. The warm pass resumes from a cursor, so a row whose
/// timeline key sorts before it would otherwise be skipped forever; the
/// coverage proof scans the whole timeline and sends the space back to the
/// start. A backdated write, a clock step, and a restored row all look like
/// this.
#[test]
fn a_write_behind_the_warm_cursor_is_folded_in() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    // Wide enough that one warm call leaves the cursor partway through.
    let ahead = super::SPACE_GRAPH_WARM_BUDGET + 4;
    for n in 1..=ahead {
        plant_space_memory(&metadata, n as u64, space, 100 + n as u64, graded(n), false);
    }
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let retriever = build_retriever_for_query(stores.clone(), graded(0));
    let config = space_config(space);

    retrieve_space(&retriever, &config, graded(0));
    assert_eq!(
        warm_once(&retriever, super::SPACE_GRAPH_WARM_BUDGET),
        super::SPACE_GRAPH_WARM_BUDGET,
        "the cursor is left partway through the space"
    );

    // More rows than a query's catch-up absorbs, every one timestamped
    // before the cursor.
    let behind = super::SPACE_GRAPH_CATCHUP_MAX + 1;
    for n in 1..=behind {
        plant_space_memory(
            &metadata,
            (ahead + n) as u64,
            space,
            n as u64,
            graded(ahead + n),
            false,
        );
    }

    let folded_before = retriever.space_graph_nodes(ns(), space.into());
    assert!(
        !retrieve_space(&retriever, &config, graded(0)).is_empty(),
        "the uncovered space is answered by the exact scan"
    );
    assert_eq!(
        retriever.space_graph_nodes(ns(), space.into()),
        folded_before,
        "the query hands the backlog to the warm pass rather than folding it"
    );
    warm(&retriever);

    assert_eq!(
        retriever.space_graph_nodes(ns(), space.into()),
        Some(ahead + behind),
        "every row the timeline lists must be folded, including those behind the cursor"
    );
    assert!(
        !retrieve_space(&retriever, &config, graded(0)).is_empty(),
        "a covered graph must serve the query"
    );
}

#[test]
fn a_space_graph_never_surfaces_a_forgotten_memory() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let live: Vec<MemoryId> = (1..=4u64)
        .map(|n| plant_space_memory(&metadata, n, space, n, graded(n as usize), false))
        .collect();
    // Its vector is the query itself, so only the tombstone can keep it
    // out of the result.
    let dead = plant_space_memory(&metadata, 5, space, 5, graded(0), true);
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let retriever = build_retriever_for_query(stores, graded(0));
    let config = space_config(space);

    retrieve_space(&retriever, &config, graded(0));
    warm(&retriever);
    let found = ids(&retrieve_space(&retriever, &config, graded(0)));

    assert!(
        !found.contains(&dead),
        "a forgotten memory must not surface: {found:?}"
    );
    for (n, id) in live.iter().enumerate() {
        assert!(
            found.contains(id),
            "live row {} missing from {found:?}",
            n + 1
        );
    }
}

/// A memory written after the graph already covered the space is absorbed by
/// the next query's catch-up, so no write is ever invisible to the lane.
#[test]
fn a_write_after_the_graph_completed_is_folded_in() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    for n in 1..=3u64 {
        plant_space_memory(&metadata, n, space, n, graded(n as usize), false);
    }
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let retriever = build_retriever_for_query(stores.clone(), graded(0));
    let config = space_config(space);
    assert!(!retrieve_space(&retriever, &config, graded(0)).is_empty());
    warm(&retriever);

    let late = plant_space_memory(&metadata, 4, space, 4, graded(0), false);

    let result = retrieve_space(&retriever, &config, graded(0));
    assert_eq!(
        result[0].id,
        RankedItemId::Memory(late),
        "the later write must rank first on its own vector"
    );
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), Some(4));
}

/// The space's own graph applies the same HyPE union the exact-scan lane
/// applies, so a memory the cue matches only through a
/// generated question still joins the lane.
#[test]
fn a_space_graph_unions_hype_hits() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    // Its own vector is orthogonal to the cue, so at a 0.3 threshold the
    // direct lane cannot reach it; only a question-vector hit can.
    let bridged = plant_space_memory(&metadata, 1, space, 1, one_hot(7), false);
    let direct = plant_space_memory(&metadata, 2, space, 2, graded(40), false);
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let mut config = space_config(space);
    config.similarity_threshold = 0.3;

    let unbridged = build_retriever_for_query(stores.clone(), graded(0));
    assert!(
        !ids(&retrieve_space(&unbridged, &config, graded(0))).contains(&bridged),
        "the direct lane must not reach an orthogonal memory on its own"
    );

    let (space_store, _) = space_store_and_id(ns(), space, 0, 1);
    put_hype(&space_store.expect("space store"), bridged, &graded(0));
    let retriever = build_retriever_for_query(stores, graded(0));

    let found = ids(&retrieve_space(&retriever, &config, graded(0)));

    assert!(
        found.contains(&bridged),
        "a question-bridge hit must join the space lane: {found:?}"
    );
    assert!(
        found.contains(&direct),
        "the direct hit must survive the union: {found:?}"
    );
}

#[test]
fn a_space_beyond_the_node_budget_is_scanned_exactly() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let nearest = plant_space_memory(&metadata, 1, space, 1, graded(1), false);
    for n in 2..=3u64 {
        plant_space_memory(&metadata, n, space, n, graded(n as usize), false);
    }
    register_space(&metadata, space, super::space_hnsw_max_nodes() as u64 + 1);
    let retriever = build_retriever_for_query(stores, graded(0));

    assert_eq!(
        ids(&retrieve_space(&retriever, &space_config(space), graded(0))).first(),
        Some(&nearest),
        "a space past the resident node budget is answered by the exact scan"
    );
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), None);
}

/// A row the artifact store has no vector for leaves the graph short of
/// the space, so the graph declines and the exact scan answers rather than a
/// partial graph — and the graph picks the row up once its vector lands.
#[test]
fn a_row_without_a_stored_vector_declines_the_graph() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let ready = plant_space_memory(&metadata, 1, space, 1, graded(1), false);
    let late = plant_row_only(&metadata, 2, space, 2);
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let retriever = build_retriever_for_query(stores.clone(), graded(0));
    let config = space_config(space);

    assert_eq!(
        ids(&retrieve_space(&retriever, &config, graded(0))),
        vec![ready],
        "the exact scan answers with the row whose vector has landed"
    );
    assert_eq!(
        warm(&retriever),
        1,
        "the warm pass folds the row that has a vector and stops at the one that has none"
    );
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), Some(1));
    assert_eq!(
        warm(&retriever),
        0,
        "the vectorless row stays unfolded, and the graph unbuilt, until its vector lands"
    );

    // The vector lands in the store of the space the row lives in.
    let space_store = stores
        .space(brain_core::NamespaceId::SYSTEM, space)
        .expect("space store");
    let wtxn = space_store.write_txn().unwrap();
    plant_vector(&wtxn, late, &graded(0));
    wtxn.commit().unwrap();

    let found = ids(&retrieve_space(&retriever, &config, graded(0)));
    assert_eq!(
        found.first(),
        Some(&late),
        "the exact scan answers with the row once its vector lands: {found:?}"
    );
    warm(&retriever);
    let found = ids(&retrieve_space(&retriever, &config, graded(0)));
    assert_eq!(
        found.first(),
        Some(&late),
        "and so does the finished graph: {found:?}"
    );
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), Some(2));
}

// ---------------------------------------------------------------------------
// vector_for — resolve the stored embedding by id instead of re-embedding on
// the read hot path. The entity-graph walk calls this per candidate; a
// re-embed here burns the BGE model needlessly.
// ---------------------------------------------------------------------------

/// A vector the fixed test embedder never returns (it returns `one_hot(0)`),
/// so an exact match proves the value came from the by-id artifact store.
fn stored_vec() -> [f32; VECTOR_DIM] {
    let mut v = [0.0f32; VECTOR_DIM];
    for (i, slot) in v.iter_mut().enumerate() {
        *slot = ((i % 7) as f32).mul_add(0.125, 0.5);
    }
    v
}

#[test]
fn vector_for_resolves_stored_vector_by_id_not_by_embedding() {
    let (_dir, stores, metadata) = fresh_metadata();
    let id = MemoryId::pack(0, 1, 0);
    // Persist the exact ENCODE-time vector by id (the `memory_vectors` row,
    // which `get_artifact_vector` resolves). No TEXTS row is written, so the
    // only way to answer is the by-id lookup — a re-embed would have nothing
    // to read anyway, and would return `one_hot(0)` if it fell through.
    {
        let wtxn = metadata.write_txn().expect("wtxn");
        plant_bare_row(&wtxn, id);
        plant_vector(&wtxn, id, &stored_vec());
        wtxn.commit().expect("commit");
    }
    let retriever = build_retriever(stores);
    let got = retriever
        .vector_for(id)
        .expect("a stored vector that opens is not a refusal")
        .expect("vector resolves by id");
    assert_eq!(
        got,
        stored_vec(),
        "vector_for must return the stored vector verbatim",
    );
    assert_ne!(
        got,
        one_hot(0),
        "resolving by id must not fall through to the embedder",
    );
}

#[test]
fn vector_for_falls_back_to_embedding_when_artifact_absent() {
    let (_dir, stores, metadata) = fresh_metadata();
    let id = MemoryId::pack(0, 2, 0);
    // No artifact vector for this id — only a memory row and its text. This
    // is the fresh-this-run miss: the by-id store has nothing yet, so
    // vector_for reconstructs from the stored text via the embedder.
    //
    // The row is part of the fixture now, not scenery: a text is sealed under
    // its memory's own subject, and the row is the only thing that names it.
    {
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
        let wtxn = metadata.write_txn().expect("wtxn");
        {
            let mut m = wtxn.open_table(MEMORIES_TABLE).expect("open memories");
            m.insert(
                &id.to_be_bytes(),
                MemoryMetadata::new_active(
                    id,
                    brain_core::NamespaceId::SYSTEM,
                    brain_core::SpaceId::from([0u8; 16]),
                    brain_core::SessionId::from(0),
                    id.slot(),
                    id.version(),
                    None,
                    brain_core::TrustTier::Observed,
                    brain_core::MemoryKind::Episodic,
                    [0u8; 16],
                    0.5,
                    12,
                    1_000,
                ),
            )
            .expect("insert row");
        }
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &wtxn,
            Some(&brain_metadata::tables::entity_mention::fixture_entity_keys()),
            id,
            b"some passage",
        )
        .expect("insert text");
        wtxn.commit().expect("commit");
    }
    let retriever = build_retriever(stores);
    let got = retriever
        .vector_for(id)
        .expect("a text that opens is not a refusal")
        .expect("vector resolves via fallback");
    assert_eq!(
        got,
        one_hot(0),
        "fallback path embeds the stored text (fixed embedder returns one_hot(0))",
    );
}

#[test]
fn an_absent_vector_answers_absent_and_an_unopenable_one_answers_refused() {
    let (_dir, stores, metadata) = fresh_metadata();
    // A row whose vector was sealed under key material this store does not
    // hold: the payload IS there and will not open, which is what a destroyed
    // subject key looks like to a reader.
    let sealed_elsewhere = MemoryId::pack(0, 8, 0);
    {
        let wtxn = metadata.write_txn().expect("wtxn");
        plant_bare_row(&wtxn, sealed_elsewhere);
        let mut bytes = Vec::with_capacity(VECTOR_DIM * 4);
        for f in &stored_vec() {
            bytes.extend_from_slice(&f.to_le_bytes());
        }
        brain_metadata::tables::memory_payload::put_vector_self_scoped(
            &wtxn,
            Some(&brain_metadata::tables::entity_mention::InMemoryEntityKeys::new([0xA5; 32])),
            sealed_elsewhere,
            &bytes,
        )
        .expect("plant a vector under foreign key material");
        wtxn.commit().expect("commit");
    }
    let retriever = build_retriever(stores);

    // An id with no artifact vector and no TEXTS row: nothing to resolve or
    // embed. That is an ABSENCE, and the caller decides what an unscored
    // candidate is worth.
    assert!(
        matches!(retriever.vector_for(MemoryId::pack(0, 9, 0)), Ok(None)),
        "no by-id vector and no text is an absence",
    );

    // The sealed-elsewhere row is the other answer, and the distinction is
    // the property: a reader that returned `Ok(None)` for both would make a
    // sealed embedding indistinguishable from one that was never written.
    assert!(
        matches!(
            retriever.vector_for(sealed_elsewhere),
            Err(SemanticError::PayloadUnreadable)
        ),
        "a vector that is there and will not open is a refusal the caller can see",
    );
}

// ---------------------------------------------------------------------------
// Statement lane tenant wall.
// ---------------------------------------------------------------------------

/// Seed three statements that embed identically — mine, a sibling space's in
/// my namespace, and a foreign namespace's — and return the retriever plus
/// their ids. Only the metadata rows tell them apart, which is exactly what
/// the statement lane must read.
fn statement_wall_fixture() -> (
    TempDir,
    BrainSemanticRetriever,
    brain_core::NamespaceId,
    SpaceId,
    [brain_core::StatementId; 3],
) {
    use brain_core::{
        Entity, EntityId, EntityType, EvidenceRef, Statement, StatementKind, StatementObject,
        StatementValue, SubjectRef,
    };
    let (dir, stores, _system) = fresh_metadata();
    let my_ns = brain_core::NamespaceId::from(7u32);
    let foreign_ns = brain_core::NamespaceId::from(9u32);
    let my_space = SpaceId::from([0xA1; 16]);
    // Each row lands in its OWN namespace's store, as the write path puts it.
    // The foreign row is therefore in a different file, and the lane reaches
    // it only by resolving the wrong namespace.
    let scopes = [
        brain_metadata::RowScope::from_bytes(my_ns.raw(), my_space.into()),
        brain_metadata::RowScope::from_bytes(my_ns.raw(), [0xB2; 16]),
        brain_metadata::RowScope::from_bytes(foreign_ns.raw(), my_space.into()),
    ];

    let mut ids = Vec::new();
    for scope in scopes {
        let pid = intern_joined(&stores, scope.namespace());
        // The rows live in the store of the space they are scoped to.
        let store = stores
            .space(scope.namespace(), scope.space())
            .expect("space store");
        let wtxn = store.write_txn().unwrap();
        let subject = EntityId::new();
        brain_metadata::entity::ops::entity_put_named(
            &wtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            scope,
            &Entity::new_active(
                subject,
                EntityType::PERSON_ID,
                "Diego".into(),
                "Diego".into(),
                1,
            ),
            brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
            SessionId::DEFAULT,
            brain_core::MemoryId::from_raw(1),
            1,
        )
        .unwrap();
        let st = Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            pid,
            StatementObject::Value(StatementValue::Text("billing team".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            brain_core::ExtractorId::from(0),
            1,
            1,
        );
        brain_metadata::statement::crud::statement_create(&wtxn, scope, SessionId::DEFAULT, &st, 1)
            .unwrap();
        wtxn.commit().unwrap();
        put_statement_vector(&store, st.id, &one_hot(0));
        ids.push(st.id);
    }
    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever = BrainSemanticRetriever::new(embedder, stores);
    (dir, retriever, my_ns, my_space, [ids[0], ids[1], ids[2]])
}

/// Store a statement's embedding in its space's aid cache, and in the
/// space's statement pool if it is loaded.
fn put_statement_vector(
    store: &MetadataDb,
    id: brain_core::StatementId,
    vector: &[f32; VECTOR_DIM],
) {
    let aids = store.aids().expect("a space store carries its aid cache");
    let wtxn = aids.write_txn().unwrap();
    brain_metadata::statement_vector_put(&wtxn, id, vector).unwrap();
    wtxn.commit().unwrap();
    brain_planner::executor::pools::update_if_loaded(
        store,
        brain_planner::executor::pools::Lane::Statement,
        |pool| pool.replace_owner(id.to_bytes(), &[(0, *vector)]),
    );
}

/// Store a HyPE question vector for `memory` in its space's aid cache, and
/// in the space's HyPE pool if it is loaded.
fn put_hype(store: &MetadataDb, memory: MemoryId, vector: &[f32; VECTOR_DIM]) {
    let aids = store.aids().expect("a space store carries its aid cache");
    let wtxn = aids.write_txn().unwrap();
    brain_metadata::hype_vector_put(&wtxn, memory, 0, vector).unwrap();
    wtxn.commit().unwrap();
    brain_planner::executor::pools::update_if_loaded(
        store,
        brain_planner::executor::pools::Lane::Hype,
        |pool| pool.replace_owner(memory.to_be_bytes(), &[(0, *vector)]),
    );
}

/// Intern the fixtures' predicate in `namespace`'s own `ns.meta`, where its
/// schema lives; a space store holds rows only.
fn intern_joined(
    stores: &NamespaceStores,
    namespace: brain_core::NamespaceId,
) -> brain_core::PredicateId {
    let meta = stores.namespace(namespace).expect("ns.meta");
    let wtxn = meta.write_txn().unwrap();
    let pid = brain_metadata::schema::predicate::predicate_intern_or_get(
        &wtxn,
        DeclScope::base("test"),
        "joined",
        0,
        1,
    )
    .unwrap();
    wtxn.commit().unwrap();
    pid
}

fn statement_hits(
    retriever: &BrainSemanticRetriever,
    namespace: brain_core::NamespaceId,
    space_ids: Vec<SpaceId>,
) -> Vec<brain_core::StatementId> {
    let cfg = SemanticRetrieverConfig {
        top_k: 10,
        similarity_threshold: 0.0,
        filters: SemanticFiltersConfigSlot(SemanticFilters {
            namespace_id: namespace.raw(),
            space_ids,
            ..Default::default()
        }),
        ..Default::default()
    };
    retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Statement,
            &cfg,
            None,
        )
        .expect("retrieve")
        .into_iter()
        .map(|r| match r.id {
            RankedItemId::Statement(id) => id,
            other => panic!("statement lane returned {other:?}"),
        })
        .collect()
}

#[test]
fn statement_lane_keeps_only_the_callers_space() {
    let (_dir, retriever, ns, space, [mine, _sibling, _foreign]) = statement_wall_fixture();
    assert_eq!(statement_hits(&retriever, ns, vec![space]), vec![mine]);
}

#[test]
fn statement_lane_namespace_wide_never_crosses_namespaces() {
    let (_dir, retriever, ns, _space, [mine, sibling, foreign]) = statement_wall_fixture();
    let hits = statement_hits(&retriever, ns, Vec::new());
    assert_eq!(hits.len(), 2, "both of my namespace's spaces: {hits:?}");
    assert!(hits.contains(&mine) && hits.contains(&sibling));
    assert!(
        !hits.contains(&foreign),
        "a foreign namespace never surfaces"
    );
}

// ---------------------------------------------------------------------------
// Statement lane session scope.
// ---------------------------------------------------------------------------

/// Three statements that embed identically, in ONE `(namespace, space)` scope,
/// in sessions 7, 9 and the default (0). The lane sees one indistinguishable
/// vector per statement — the statement pool carries no
/// session — so only the metadata rows' session column can narrow the result.
/// Each carries a distinct object: `statement_create` collapses a
/// byte-identical repeat of an active `(subject, predicate, object)` into the
/// existing row, which would leave the fixture with one statement.
fn statement_session_fixture() -> (
    TempDir,
    BrainSemanticRetriever,
    brain_core::NamespaceId,
    SpaceId,
    [brain_core::StatementId; 3],
) {
    use brain_core::{
        Entity, EntityId, EntityType, EvidenceRef, Statement, StatementKind, StatementObject,
        StatementValue, SubjectRef,
    };
    let (dir, stores, _system) = fresh_metadata();
    let my_ns = brain_core::NamespaceId::from(7u32);
    let my_space = SpaceId::from([0xA1; 16]);
    let scope = brain_metadata::RowScope::from_bytes(my_ns.raw(), my_space.into());

    // The rows belong to namespace 7's space, so they are written to that
    // space's own store — the file the lane resolves for a query in it.
    let pid = intern_joined(&stores, my_ns);
    let metadata = stores.space(my_ns, my_space).expect("space store");
    let wtxn = metadata.write_txn().unwrap();
    let subject = EntityId::new();
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope,
        &Entity::new_active(
            subject,
            EntityType::PERSON_ID,
            "Diego".into(),
            "Diego".into(),
            1,
        ),
        brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
        SessionId::DEFAULT,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .unwrap();
    let mut ids = Vec::new();
    for (session, team) in [(7u64, "billing"), (9u64, "platform"), (0u64, "infra")] {
        let st = Statement::new_root(
            brain_core::StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            pid,
            StatementObject::Value(StatementValue::Text(format!("{team} team"))),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Asserted,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            brain_core::ExtractorId::from(0),
            1,
            1,
        );
        brain_metadata::statement::crud::statement_create(
            &wtxn,
            scope,
            SessionId::from(session),
            &st,
            1,
        )
        .unwrap();
        ids.push(st.id);
    }
    wtxn.commit().unwrap();
    for id in &ids {
        put_statement_vector(&metadata, *id, &one_hot(0));
    }
    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever = BrainSemanticRetriever::new(embedder, stores);
    (dir, retriever, my_ns, my_space, [ids[0], ids[1], ids[2]])
}

fn statement_hits_in_sessions(
    retriever: &BrainSemanticRetriever,
    namespace: brain_core::NamespaceId,
    space_ids: Vec<SpaceId>,
    session_ids: Vec<u64>,
) -> Vec<brain_core::StatementId> {
    let cfg = SemanticRetrieverConfig {
        top_k: 10,
        similarity_threshold: 0.0,
        filters: SemanticFiltersConfigSlot(SemanticFilters {
            namespace_id: namespace.raw(),
            space_ids,
            session_ids,
            ..Default::default()
        }),
        ..Default::default()
    };
    retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Statement,
            &cfg,
            None,
        )
        .expect("retrieve")
        .into_iter()
        .map(|r| match r.id {
            RankedItemId::Statement(id) => id,
            other => panic!("statement lane returned {other:?}"),
        })
        .collect()
}

#[test]
fn statement_lane_narrows_to_the_named_session() {
    let (_dir, retriever, ns, space, [s7, s9, s0]) = statement_session_fixture();
    assert_eq!(
        statement_hits_in_sessions(&retriever, ns, vec![space], vec![7]),
        vec![s7],
        "only the named session's statement is returned"
    );
    assert_eq!(
        statement_hits_in_sessions(&retriever, ns, vec![space], vec![9]),
        vec![s9]
    );
    let both = statement_hits_in_sessions(&retriever, ns, vec![space], vec![7, 9]);
    assert_eq!(both.len(), 2, "two sessions named: {both:?}");
    assert!(both.contains(&s7) && both.contains(&s9));
    assert!(!both.contains(&s0), "a session nobody named never surfaces");
}

#[test]
fn statement_lane_default_session_is_selectable_not_a_wildcard() {
    let (_dir, retriever, ns, space, [s7, s9, s0]) = statement_session_fixture();
    // Session 0 means "the statement carries no session" — a selectable value.
    assert_eq!(
        statement_hits_in_sessions(&retriever, ns, vec![space], vec![0]),
        vec![s0],
        "naming session 0 selects only the statements carrying no session"
    );
    // And it is not a wildcard in the other direction either: a statement
    // carrying no session is outside a filter naming a real session.
    let s7_only = statement_hits_in_sessions(&retriever, ns, vec![space], vec![7]);
    assert!(!s7_only.contains(&s0));
    // An empty filter admits every session in the caller's scope.
    let all = statement_hits_in_sessions(&retriever, ns, vec![space], Vec::new());
    assert_eq!(all.len(), 3, "an empty session filter admits all: {all:?}");
    assert!(all.contains(&s7) && all.contains(&s9) && all.contains(&s0));
}

#[test]
fn statement_lane_returns_nothing_for_a_session_with_no_statements() {
    let (_dir, retriever, ns, space, _) = statement_session_fixture();
    let hits = statement_hits_in_sessions(&retriever, ns, vec![space], vec![999]);
    assert!(
        hits.is_empty(),
        "a session with no statements narrows to nothing, it does not widen: {hits:?}"
    );
}

#[test]
fn statement_lane_session_never_widens_the_tenant_wall() {
    // Session narrows WITHIN `(namespace, space)`. A namespace-wide read in
    // another namespace sees nothing, whatever session it names.
    let (_dir, retriever, _ns, _space, _) = statement_session_fixture();
    let foreign = brain_core::NamespaceId::from(9u32);
    for sessions in [Vec::new(), vec![0u64], vec![7u64]] {
        let hits = statement_hits_in_sessions(&retriever, foreign, Vec::new(), sessions.clone());
        assert!(
            hits.is_empty(),
            "a foreign namespace stays walled for {sessions:?}: {hits:?}"
        );
    }
}

/// `ef_factor` must be a real lever on the probe beam.
///
/// It was not: `HnswIndex::resolve_ef` honours `ef_factor` only when the
/// per-query `ef` is `None`, and this retriever always passes `Some(..)`, so
/// the knob could be set, range-validated and documented while changing
/// nothing. These pin the two properties that matter — the default is inert,
/// and raising it widens the beam proportionally to `k`.
#[test]
fn ef_factor_one_reproduces_the_previous_beam() {
    // The floor is max(configured_ef, top_k * 1) — what the code did before
    // ef_factor was threaded through, in the occupancy-off default.
    assert_eq!(super::resolve_probe_ef(64, 64, 1_000, 1), 64);
    assert_eq!(
        super::resolve_probe_ef(64, 200, 1_000, 1),
        200,
        "the ef >= k invariant still holds when k exceeds configured_ef"
    );
    assert_eq!(super::resolve_probe_ef(128, 10, 1_000, 1), 128);
}

#[test]
fn ef_factor_widens_the_beam_past_k() {
    // The degenerate case the field exists for: configured_ef == top_k == 64,
    // so a factor of 1 leaves the beam exactly as wide as the result set.
    let degenerate = super::resolve_probe_ef(64, 64, 10_000, 1);
    let widened = super::resolve_probe_ef(64, 64, 10_000, 8);
    assert_eq!(degenerate, 64, "ef == k is the shipped default");
    assert!(
        widened > degenerate,
        "ef_factor=8 must widen the beam (got {widened}, not > {degenerate})"
    );
    // max(64, 64 * 8) = 512, clamped by the hard cap. Which is itself worth
    // knowing: at the default top_k = 64 the cap is 500, so ef_factor
    // saturates above 7 even though `IndexParams::validate` accepts 1..=16.
    // Raising it past that buys nothing and reads like it should.
    assert_eq!(
        widened, SEMANTIC_EF_SEARCH_MAX,
        "clamped to the cap, not 512"
    );
}

#[test]
fn ef_factor_saturates_at_eight_for_the_default_k() {
    // The knob's accepted range is 1..=16, but the beam is clamped to
    // EF_SEARCH_MAX (500), so at the shipped DEFAULT_TOP_K of 64 everything
    // from 8 upward is the same setting: 64 * 8 = 512, already over the cap.
    //
    // Nine of sixteen accepted values therefore do nothing at the default k,
    // and moving the factor from 8 to 16 reads as tuning while changing
    // nothing. Pinned so the threshold cannot drift without a test saying so —
    // if the cap or DEFAULT_TOP_K moves, this is where it surfaces.
    const K: usize = 64;

    let seven = super::resolve_probe_ef(64, K, 0, 7);
    assert_eq!(
        seven, 448,
        "k * 7 is still under the cap and must be distinct"
    );
    assert!(seven < SEMANTIC_EF_SEARCH_MAX);

    let eight = super::resolve_probe_ef(64, K, 0, 8);
    let sixteen = super::resolve_probe_ef(64, K, 0, 16);
    assert_eq!(
        eight, SEMANTIC_EF_SEARCH_MAX,
        "k * 8 = 512 crosses the cap, so 8 is already saturated"
    );
    assert_eq!(
        eight, sixteen,
        "every factor at or above 8 is the same setting at the default k"
    );
}

#[test]
fn ef_factor_cannot_exceed_the_hard_cap() {
    // A large k times a large factor must still land under the ceiling, or a
    // single query could ask the index to explore without bound.
    let v = super::resolve_probe_ef(64, 1_000, 10_000, 16);
    assert_eq!(
        v, SEMANTIC_EF_SEARCH_MAX,
        "the cap binds regardless of k * ef_factor"
    );
}

// ---------------------------------------------------------------------------
// Store resolution. Every read resolves the store of the namespace the call
// already names, and a row in the shard store is reachable by no read at all.
// ---------------------------------------------------------------------------

/// Register a space in a chosen store under a chosen namespace, so a test can
/// put the SAME space's registry row in two files with different counts.
fn register_space_in(metadata: &MetadataDb, namespace: u32, space: SpaceId, memory_count: u64) {
    let registry = registry_store(namespace);
    register_space_at(
        registry.as_deref().unwrap_or(metadata),
        namespace,
        space,
        memory_count,
    );
}

/// `register_space_in` into exactly `metadata`, with no redirect to the
/// namespace's `ns.meta` — for a decoy row planted in the shard store.
fn register_space_at(metadata: &MetadataDb, namespace: u32, space: SpaceId, memory_count: u64) {
    let space_bytes: [u8; 16] = space.into();
    let mut meta = SpaceMetadata::new(0, String::new(), None);
    meta.memory_count = memory_count;
    let wtxn = metadata.write_txn().expect("wtxn");
    {
        let mut t = wtxn.open_table(SPACES_TABLE).expect("open spaces");
        t.insert(&space_key(namespace, space_bytes), &meta)
            .expect("insert space");
    }
    wtxn.commit().expect("commit");
}

#[test]
fn the_namespace_wide_lane_reads_the_namespaces_own_store_not_the_shard_store() {
    let (_dir, stores, tenant) = fresh_metadata();
    let space = SpaceId::new();
    // One row in the space's own store — where the write path puts it.
    let mine = plant_space_memory(&tenant, 1, space, 1_000, one_hot(0), false);
    register_space(&tenant, space, 1);
    // One in the shard store, registered there too, which holds no tenant
    // row. A retriever bound there answers out of this row.
    let decoy = MemoryId::pack(0, 2, 0);
    write_memory_row(stores.shared(), decoy, space, MemoryKind::Episodic, 2_000);
    {
        let wtxn = stores.shared().write_txn().expect("wtxn");
        plant_vector(&wtxn, decoy, &one_hot(0));
        wtxn.commit().expect("commit");
    }
    register_space_at(stores.shared(), ns(), space, 1);

    let retriever = build_retriever(stores);
    let mut cfg = namespace_config(ns());
    cfg.similarity_threshold = 0.0;
    let hits = ids(&retrieve_with(&retriever, &cfg, one_hot(0)));
    assert_eq!(
        hits,
        vec![mine],
        "the lane must admit the row in the namespace's own store and nothing from the shard store"
    );
}

#[test]
fn the_space_registry_row_is_read_from_the_namespaces_own_store() {
    let (_dir, stores, tenant) = fresh_metadata();
    let space = SpaceId::new();
    // The same space, registered in both files with different counts. Only
    // the namespace's own count is the routing input.
    register_space_in(&tenant, ns(), space, 9);
    register_space_at(stores.shared(), ns(), space, 1);

    let retriever = build_retriever(stores);
    assert_eq!(
        retriever
            .space_row_count(ns(), space.into())
            .expect("space_row_count")
            .map(|(rows, _)| rows),
        Some(9),
        "the count must come from the namespace's own registry row, not the shard store's",
    );
}

#[test]
fn the_brute_force_fallthrough_does_not_fire_when_the_registry_row_is_where_it_belongs() {
    let (_dir, stores, tenant) = fresh_metadata();
    let space = SpaceId::new();
    register_space_in(&tenant, ns(), space, 3);

    let retriever = build_retriever(stores);
    assert_eq!(
        retriever
            .space_row_count(ns(), space.into())
            .expect("space_row_count")
            .map(|(rows, _)| rows),
        Some(3),
        "a registry row in the namespace's own store is found, so the routing gate reads a \
         count instead of falling through to a scan of a store with nothing in it",
    );
}

#[test]
fn the_brute_force_fallthrough_fires_when_the_namespace_has_no_registry_row() {
    let (_dir, stores, _tenant) = fresh_metadata();
    let space = SpaceId::new();
    // Registered ONLY in the shard store: from the namespace's point of view
    // the space has no row at all, which is the one case the fallthrough is
    // for.
    register_space_at(stores.shared(), ns(), space, 7);

    let retriever = build_retriever(stores);
    assert_eq!(
        retriever
            .space_row_count(ns(), space.into())
            .expect("space_row_count"),
        None,
        "a row only in the shard store is not this namespace's row",
    );
}

#[test]
fn a_single_space_query_is_served_from_the_namespaces_own_rows() {
    let (_dir, stores, tenant) = fresh_metadata();
    let space = SpaceId::new();
    // Small enough for the exact scan.
    register_space_in(&tenant, ns(), space, 2);
    let mine = plant_space_memory(&tenant, 1, space, 1_000, graded(0), false);

    // Any hit was served by the space's own lane reading its own store.
    let retriever = build_retriever_for_query(stores, graded(0));
    let hits = ids(&retrieve_space(&retriever, &space_config(space), graded(0)));
    assert_eq!(
        hits,
        vec![mine],
        "the exact scan must range the namespace's own timeline and resolve its own vectors",
    );
}

#[test]
fn vector_for_resolves_the_store_from_the_ids_own_namespace() {
    // A MemoryId carries its namespace in its top 32 bits (I1), so the only
    // input `vector_for` has is the id — and it must still reach the right
    // file. A different vector is planted for the SAME id in the shard store;
    // reading that one would be a cross-store answer with no error.
    let (_dir, stores, _system) = fresh_metadata();
    let namespace = 7u32;
    let id = MemoryId::pack(namespace, 1, 0);
    let owner = store_for(&stores, namespace);
    {
        let wtxn = owner.write_txn().expect("wtxn");
        plant_bare_row(&wtxn, id);
        plant_vector(&wtxn, id, &stored_vec());
        wtxn.commit().expect("commit");
    }
    {
        let wtxn = stores.shared().write_txn().expect("wtxn");
        plant_bare_row(&wtxn, id);
        plant_vector(&wtxn, id, &one_hot(3));
        wtxn.commit().expect("commit");
    }

    let retriever = build_retriever(stores);
    let got = retriever
        .vector_for(id)
        .expect("a stored vector that opens is not a refusal")
        .expect("vector resolves by id");
    assert_eq!(
        got,
        stored_vec(),
        "the vector must come from the store the id's namespace names",
    );
    assert_ne!(got, one_hot(3), "the shard store's row must be unreachable");
}

#[test]
fn the_warm_pass_folds_each_graphs_own_namespaces_rows() {
    // The warm pass keys its graphs on (namespace, space), so the rows it
    // folds come from that namespace's store. Two namespaces each hold a
    // same-named space with rows of their own; neither graph may fold the
    // other's.
    let (_dir, stores, _system) = fresh_metadata();
    let space = SpaceId::new();
    let left = 7u32;
    let right = 9u32;
    let left_store = store_for(&stores, left);
    let right_store = store_for(&stores, right);
    // Above the exact-scan cap, so the query routes to the space's own graph
    // and the warm pass is what builds it.
    register_space_in(&left_store, left, space, super::SPACE_BRUTEFORCE_MAX + 1);
    register_space_in(&right_store, right, space, super::SPACE_BRUTEFORCE_MAX + 1);
    for slot in 1..=3u64 {
        plant_ns(
            &left_store,
            left,
            slot,
            space,
            1_000 + slot,
            graded(slot as usize),
        );
    }
    plant_ns(&right_store, right, 1, space, 1_000, graded(1));

    let retriever = build_retriever_for_query(stores, graded(1));
    // Each namespace's own query marks its own graph resident.
    let mut left_cfg = space_config(space);
    left_cfg.filters.0.namespace_id = left;
    let _ = retrieve_space(&retriever, &left_cfg, graded(1));
    let mut right_cfg = space_config(space);
    right_cfg.filters.0.namespace_id = right;
    let _ = retrieve_space(&retriever, &right_cfg, graded(1));

    warm(&retriever);
    assert_eq!(
        retriever.space_graph_nodes(left, space.into()),
        Some(3),
        "the left namespace's graph holds exactly its own three rows",
    );
    assert_eq!(
        retriever.space_graph_nodes(right, space.into()),
        Some(1),
        "the right namespace's graph holds exactly its own one row",
    );
}

// ---------------------------------------------------------------------------
// Resident view (§14: the cost goes to activation, not to reads)
// ---------------------------------------------------------------------------

/// Remove a memory's stored vector, so any later read that still decrypts
/// per read can no longer score it.
fn drop_stored_vector(stores: &NamespaceStores, space: SpaceId, id: MemoryId) {
    let store = stores
        .space(brain_core::NamespaceId::from(ns()), space)
        .expect("space store");
    let wtxn = store.write_txn().unwrap();
    wtxn.open_table(brain_metadata::tables::memory_vector::MEMORY_VECTORS_TABLE)
        .unwrap()
        .remove(&id.to_be_bytes())
        .unwrap();
    wtxn.commit().unwrap();
}

/// An Active exact-tier space is decrypted once into its resident view: a
/// later read scores a memory even after its sealed vector row is gone, and
/// releasing the space (eviction, erasure phase 2) drops the view.
#[test]
fn an_active_space_reads_its_resident_view_until_released() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let planted: Vec<MemoryId> = (1..=5usize)
        .map(|n| plant_space_memory(&metadata, n as u64, space, n as u64, graded(n), false))
        .collect();
    register_space(&metadata, space, 5);
    let retriever = build_retriever_for_query(stores.clone(), graded(1));
    let config = space_config(space);

    let first = ids(&retrieve_space(&retriever, &config, graded(1)));
    assert_eq!(retriever.space_view_len(ns(), space.into()), Some(5));

    drop_stored_vector(&stores, space, planted[0]);
    let second = ids(&retrieve_space(&retriever, &config, graded(1)));
    assert_eq!(
        second, first,
        "the view serves the read; nothing is decrypted again"
    );

    retriever.release_space(ns(), space.into());
    assert_eq!(retriever.space_view_len(ns(), space.into()), None);
    let third = ids(&retrieve_space(&retriever, &config, graded(1)));
    assert!(
        !third.contains(&planted[0]),
        "a rebuilt view reads what the rows hold now"
    );
}

/// Activation pays the bulk decrypt, and a cold space read by a broad
/// read builds no view: it must not become resident (§8c).
#[test]
fn activation_builds_the_view_and_a_cold_read_builds_none() {
    let (_dir, stores, metadata) = fresh_metadata();
    let (hot, cold) = (SpaceId::new(), SpaceId::new());
    for n in 1..=3usize {
        plant_space_memory(&metadata, n as u64, hot, n as u64, graded(n), false);
        plant_space_memory(&metadata, 10 + n as u64, cold, n as u64, graded(n), false);
    }
    register_space(&metadata, hot, 3);
    register_space(&metadata, cold, 3);
    {
        let registry = registry_store(ns());
        let registry = registry.as_deref().unwrap_or(&metadata);
        let wtxn = registry.write_txn().unwrap();
        {
            let mut t = wtxn.open_table(SPACES_TABLE).unwrap();
            let key = space_key(ns(), cold.into());
            let mut meta = redb::ReadableTable::get(&t, &key).unwrap().unwrap().value();
            meta.activity = brain_metadata::tables::space::SpaceActivity::Inactive;
            t.insert(&key, &meta).unwrap();
        }
        wtxn.commit().unwrap();
    }
    let retriever = build_retriever_for_query(stores, graded(1));

    retriever.activate_space(ns(), hot.into());
    assert_eq!(retriever.space_view_len(ns(), hot.into()), Some(3));

    let broad = namespace_config(ns());
    let found = retrieve_with(&retriever, &broad, graded(1));
    assert!(!found.is_empty());
    assert_eq!(
        retriever.space_view_len(ns(), cold.into()),
        None,
        "a cold space is read per read and holds nothing resident"
    );
}

/// Make a memory's stored vector unopenable, as an erased subject's is: the
/// row is there, sealed for another memory, so opening it fails.
fn seal_as_erased(stores: &NamespaceStores, space: SpaceId, id: MemoryId, donor: MemoryId) {
    use brain_metadata::tables::memory_vector::MEMORY_VECTORS_TABLE;
    let store = stores
        .space(brain_core::NamespaceId::from(ns()), space)
        .expect("space store");
    let wtxn = store.write_txn().unwrap();
    {
        let mut t = wtxn.open_table(MEMORY_VECTORS_TABLE).unwrap();
        let sealed = redb::ReadableTable::get(&t, &donor.to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        t.insert(&id.to_be_bytes(), &sealed).unwrap();
    }
    wtxn.commit().unwrap();
}

/// Erasure phase 2 over a graph-tier space: once its graph is released and
/// its graph.hnsw gone, the warm pass rebuilds a graph holding only the rows
/// whose vectors still open — the erased memory is not in it.
#[test]
fn a_graph_rebuilt_after_phase_2_holds_no_erased_memory() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let planted: Vec<MemoryId> = (1..=20usize)
        .map(|n| plant_space_memory(&metadata, n as u64, space, n as u64, graded(n), false))
        .collect();
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let config = space_config(space);
    let retriever = build_retriever_for_query(stores.clone(), graded(1));
    retrieve_space(&retriever, &config, graded(1));
    warm(&retriever);
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), Some(20));

    // The erased subject's vector no longer opens.
    seal_as_erased(&stores, space, planted[0], planted[1]);
    // Phase 2: the RAM graph and the persisted structure are dropped.
    retriever.release_space(ns(), space.into());
    let graph_file = stores
        .space_paths(brain_core::NamespaceId::from(ns()), space)
        .unwrap()
        .graph_hnsw();
    std::fs::remove_file(&graph_file).unwrap();

    retrieve_space(&retriever, &config, graded(1));
    warm(&retriever);
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), Some(19));
    let found = ids(&retrieve_space(&retriever, &config, graded(1)));
    assert!(!found.contains(&planted[0]));
    let rebuilt = brain_index::space_graph::AdjacencyGraph::read(&graph_file).unwrap();
    assert!(
        !rebuilt.ids().contains(&planted[0]),
        "the new graph.hnsw names no erased id"
    );
}

/// End-to-end crossover for the memory lane: one space's exact scan over its
/// resident view against the same space's warmed graph, both through the
/// retriever's own lane functions (store, read txn, row predicate and all).
/// Sets `SPACE_BRUTEFORCE_MAX` (spec/19_benchmarks/07_space_layout.md). Run:
/// `cargo test --release -p brain-ops --lib crossover_end_to_end -- --ignored --nocapture`.
#[test]
#[ignore = "benchmark: run with --release --ignored --nocapture"]
fn crossover_end_to_end() {
    use std::time::Instant;

    fn clustered(i: u64) -> [f32; VECTOR_DIM] {
        let mut c = 1 + (i % 64);
        let mut n = 10_000 + i;
        let step = |s: &mut u64| {
            *s = s.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
            *s ^= *s << 13;
            *s ^= *s >> 7;
            *s ^= *s << 17;
            ((*s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
        };
        let v: [f32; VECTOR_DIM] = std::array::from_fn(|_| step(&mut c) + 0.6 * step(&mut n));
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.map(|x| x / n)
    }
    fn pct(v: &mut [f64], p: f64) -> f64 {
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * p).round() as usize]
    }
    const Q: u64 = 60;
    for n in [500u64, 1_000, 2_000, 5_000, 10_000, 20_000] {
        let (_dir, stores, metadata) = fresh_metadata();
        let space = SpaceId::new();
        let rows: Vec<[f32; VECTOR_DIM]> = (1..=n).map(clustered).collect();
        let (store, _) = space_store_and_id(0, space, 1, 1);
        let store = store.expect("space store");
        let space_bytes: [u8; 16] = space.into();
        let mut ids = Vec::with_capacity(n as usize);
        for chunk in (1..=n).collect::<Vec<_>>().chunks(1_000) {
            let wtxn = store.write_txn().expect("wtxn");
            let mut planted = Vec::new();
            {
                let mut t = wtxn.open_table(MEMORIES_TABLE).expect("memories");
                let mut tl = wtxn
                    .open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)
                    .expect("timeline");
                for &slot in chunk {
                    let (_, id) = space_store_and_id(0, space, slot, 1);
                    let mem = MemoryMetadata::new_active(
                        id,
                        brain_core::NamespaceId::SYSTEM,
                        space,
                        SessionId::from(0u64),
                        id.slot(),
                        id.version(),
                        None,
                        brain_core::TrustTier::Observed,
                        MemoryKind::Semantic,
                        [0u8; 16],
                        0.5,
                        0,
                        slot * 1_000_000,
                    );
                    t.insert(&id.raw().to_be_bytes(), &mem).expect("row");
                    let key = space_timeline_key(
                        ns(),
                        space_bytes,
                        slot * 1_000_000,
                        0,
                        id.raw().to_be_bytes(),
                    );
                    tl.insert(&key[..], &()).expect("timeline row");
                    planted.push((id, slot));
                }
            }
            for (id, slot) in planted {
                plant_vector(&wtxn, id, &rows[slot as usize - 1]);
                ids.push(id);
            }
            wtxn.commit().expect("commit");
        }
        register_space(&metadata, space, n);
        let retriever = build_retriever_for_query(stores, rows[0]);
        let mut config = space_config(space);
        config.similarity_threshold = f32::NEG_INFINITY;
        let filters = config.filters.0.clone();

        let queries: Vec<[f32; VECTOR_DIM]> = (0..Q).map(|i| clustered(9_000_000 + i)).collect();
        let truth: Vec<Vec<MemoryId>> = queries
            .iter()
            .map(|q| {
                let mut s: Vec<(f32, MemoryId)> = rows
                    .iter()
                    .zip(&ids)
                    .map(|(v, id)| (q.iter().zip(v).map(|(a, b)| a * b).sum(), *id))
                    .collect();
                s.sort_by(|a, b| b.0.total_cmp(&a.0));
                s.into_iter().take(10).map(|(_, id)| id).collect()
            })
            .collect();
        let report = |label: &str, f: &mut dyn FnMut(&[f32; VECTOR_DIM]) -> Vec<MemoryId>| {
            let mut lat = Vec::new();
            let mut hit = 0;
            for (q, t) in queries.iter().zip(&truth) {
                let start = Instant::now();
                let got = f(q);
                lat.push(start.elapsed().as_secs_f64() * 1e3);
                hit += got.iter().filter(|g| t.contains(g)).count();
            }
            println!(
                "E2E {label:<12} n={n:<6} p50={:>8.3}ms p95={:>8.3}ms recall@10={:.3}",
                pct(&mut lat, 0.5),
                pct(&mut lat, 0.95),
                hit as f64 / (Q as f64 * 10.0)
            );
        };

        // The exact tier: the resident view, built by the first read.
        let ids_of = |hits: Vec<(MemoryId, f32)>| hits.into_iter().map(|(id, _)| id).collect();
        let _ = retriever.brute_force_memory(&queries[0], &config, &filters, space_bytes, true);
        report("exact", &mut |q| {
            ids_of(
                retriever
                    .brute_force_memory(q, &config, &filters, space_bytes, true)
                    .expect("exact"),
            )
        });
        // The graph tier: the same space's own graph, warmed to cover it.
        let _ = retriever.per_space_memory(&queries[0], &config, &filters, space_bytes, n);
        while retriever.warm_space_graphs(1 << 20) > 0 {}
        report("graph", &mut |q| {
            ids_of(
                retriever
                    .per_space_memory(q, &config, &filters, space_bytes, n)
                    .expect("graph")
                    .expect("graph covers the space"),
            )
        });
    }
}
