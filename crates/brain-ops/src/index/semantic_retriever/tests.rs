//! Unit tests for `BrainSemanticRetriever`.
//!
//! The single-space lanes — the exact scan and a space's own HNSW graph — are
//! built over an EMPTY shared HNSW wherever a test asserts a hit, so any hit
//! returned was served by that space's own lane and not by the shared graph,
//! which has nothing to return. `register_space` declares a row count
//! independently of the rows planted, which is how the routing gate is reached
//! without planting twenty thousand memories: the gate reads the registry, the
//! coverage proof reads the timeline.

use brain_metadata::DeclScope;
use redb::ReadableTable;
use std::sync::Arc;

use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{
    HnswIndex, IndexParams, RankedItem, RankedItemId, SemanticError, SemanticFilters,
    SemanticFiltersConfigSlot, SemanticQuery, SemanticRetriever, SemanticRetrieverConfig,
    SemanticScope, SharedHnsw, SpaceVectorSource, SEMANTIC_EF_SEARCH_MAX,
};
use brain_metadata::registry::ScopeBound;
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

/// A shard root with its shard store and its namespace resolver, plus the
/// SYSTEM namespace's own store — the file every fixture row is planted in,
/// and the one the retriever must resolve to for a query in that namespace.
///
/// The resolver is returned rather than rebuilt per retriever: two resolvers
/// over one shard root each open the same per-namespace file and redb refuses
/// the second open.
fn fresh_metadata() -> (TempDir, NamespaceStores, Arc<MetadataDb>) {
    let dir = TempDir::new().expect("tempdir");
    // The shared store also seals decoy vectors in cross-store isolation tests.
    let shard = MetadataDb::open(dir.path().join("metadata.redb"))
        .expect("open shard metadata")
        .with_entity_keys(Arc::new(
            brain_metadata::tables::entity_mention::MintingFixtureKeys::new(),
        ));
    // Every per-memory payload is sealed, including the embedding this file
    // plants, so the resolver has to hand each namespace store a key source.
    let stores = NamespaceStores::new(Arc::new(shard), dir.path().to_path_buf()).with_key_sources(
        Arc::new(brain_planner::executor::context::FixtureKeySources),
    );
    let tenant = stores
        .get(brain_core::NamespaceId::SYSTEM)
        .expect("open the system namespace store");
    (dir, stores, tenant)
}

/// The store holding `namespace`'s rows, from the same resolver the retriever
/// under test holds — so a row planted here is one the retriever can reach
/// only by resolving that namespace.
fn store_for(stores: &NamespaceStores, namespace: u32) -> Arc<MetadataDb> {
    stores
        .get(brain_core::NamespaceId::from(namespace))
        .expect("open namespace store")
}

/// Intern `name` in the shard registry and return the id allocated to it.
///
/// Key material is addressed by the namespace NAME, so a namespace with no
/// registry row opens keyless and no sealed payload in it opens. Call it before
/// `store_for`: the resolver caches each database it opens, and a store opened
/// keyless stays keyless.
///
/// One name is one namespace. Two tenants need two names.
fn intern_namespace(stores: &NamespaceStores, name: &str) -> u32 {
    let wtxn = stores.shared().write_txn().expect("registry txn");
    let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, 1)
        .expect("intern namespace")
        .raw();
    wtxn.commit().expect("registry commit");
    id
}

/// Empty `SpaceVectorSource`: the single-space lanes resolve vectors from the
/// sealed frame store, while the arena mapping holds only
/// WAL-recovered vectors, so it is empty for same-run encodes). This mock
/// exists only to satisfy the shard-read-path gate (`arena.is_some()`);
/// returning `None` for every slot proves the lanes depend on no arena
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

/// Like `write_memory_row` but the row is soft-tombstoned (ACTIVE flag off).
/// Its HNSW node lingers, so the semantic lane must exclude it at source
/// unless `include_tombstoned` is set.
fn write_tombstoned_row(
    metadata: &MetadataDb,
    id: MemoryId,
    space: SpaceId,
    kind: MemoryKind,
    created_at_unix_ms: u64,
) {
    use brain_metadata::tables::memory::flags;
    let mut mem = MemoryMetadata::new_active(
        id,
        brain_core::NamespaceId::SYSTEM,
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
    mem.set_flag(flags::ACTIVE, false);
    let wtxn = metadata.write_txn().expect("wtxn");
    {
        let mut table = wtxn.open_table(MEMORIES_TABLE).expect("open");
        table.insert(&id.raw().to_be_bytes(), &mem).expect("insert");
    }
    wtxn.commit().expect("commit");
}

/// Plant a memory: its `MEMORIES_TABLE` row, its
/// `MEMORIES_BY_SPACE_TIMELINE_TABLE` key (which both single-space lanes
/// range-scan), and its vector frame (the durable store the lanes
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
/// looks like when no vector pointer was published for its timeline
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
    let wtxn = metadata.write_txn().expect("wtxn");
    let id = plant_in_txn(
        metadata, &wtxn, slot, version, space, session_id, created_ms, vector, tombstoned,
    );
    wtxn.commit().expect("commit");
    id
}

/// Plant the same row, timeline key and sealed vector in a caller-owned
/// transaction, so measurement fixtures can commit a batch at a time.
#[allow(clippy::too_many_arguments)]
fn plant_in_txn(
    metadata: &MetadataDb,
    wtxn: &redb::WriteTransaction,
    slot: u64,
    version: u32,
    space: SpaceId,
    session_id: u64,
    created_ms: u64,
    vector: Option<[f32; VECTOR_DIM]>,
    tombstoned: bool,
) -> MemoryId {
    use brain_metadata::tables::memory::flags;
    let id = MemoryId::pack(0, slot, version);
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
        plant_vector(metadata, wtxn, id, v);
    }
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
    let id = MemoryId::pack(namespace, slot, 1);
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
    plant_vector(metadata, &wtxn, id, &vector);
    wtxn.commit().expect("commit");
    id
}

/// Seed a memory's ENCODE-time embedding where the live write path puts it:
/// its space's sealed frames, under whichever key the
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

fn plant_vector(
    metadata: &MetadataDb,
    wtxn: &redb::WriteTransaction,
    id: MemoryId,
    vector: &[f32; VECTOR_DIM],
) {
    brain_metadata::memory_frames::append_memory_frame(metadata, wtxn, id, vector)
        .expect("plant vector frame");
}

/// Publish durable frame placements for rows already present in this space.
fn frame_memory_rows(
    stores: &NamespaceStores,
    metadata: &MetadataDb,
    space: SpaceId,
    rows: &[(MemoryId, [f32; VECTOR_DIM])],
) {
    use brain_metadata::{FrameCrypto, RowScope, SealedUnder, VectorPointer};
    use brain_storage::frames::pipeline::FrameAppender;
    use brain_storage::frames::writer::FrameKey;

    let paths = stores.namespace_paths(ns().into()).unwrap().space(space);
    let crypto = FrameCrypto::new(
        RowScope::from_bytes(ns(), space.into()),
        metadata.subject_keys().unwrap(),
    );
    let mut appender = FrameAppender::open(paths, space, "memory_embedding").unwrap();
    let rtxn = metadata.read_txn().unwrap();
    let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
    let mut placements = Vec::new();
    for &(id, vector) in rows {
        let row = memories.get(id.to_be_bytes()).unwrap().unwrap().value();
        let key = FrameKey {
            space,
            subject: row.subject(),
        };
        placements.extend(appender.push(&crypto, key, id.raw(), vector).unwrap());
    }
    placements.extend(appender.flush(&crypto).unwrap());
    assert_eq!(placements.len(), rows.len());
    let wtxn = metadata.write_txn().unwrap();
    for placement in placements {
        let sealed_under = if placement.key.subject.is_some() {
            SealedUnder::Subject
        } else {
            SealedUnder::Space
        };
        let pointer = VectorPointer::new(
            placement.segment,
            placement.frame_offset,
            placement.row_index,
            sealed_under,
        )
        .unwrap();
        brain_metadata::memory_vector_pointer_put(
            &wtxn,
            MemoryId::from_raw(placement.row_id),
            pointer,
        )
        .unwrap();
    }
    wtxn.commit().unwrap();
}

/// Register a space in the SPACES table with an explicit `memory_count` —
/// the routing input that chooses between the exact scan, the space's own
/// graph, and the shared graph.
fn register_space(metadata: &MetadataDb, space: SpaceId, memory_count: u64) {
    let space_bytes: [u8; 16] = space.into();
    let mut meta = SpaceMetadata::new(0, String::new(), None);
    meta.memory_count = memory_count;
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
    let (reader, _writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw::new");
    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: query,
        fingerprint: [0u8; 16],
    });
    BrainSemanticRetriever::new(embedder, reader, None, stores)
}

/// Retriever whose embedder reports `embedder_fp` and whose indexes are
/// built from `index_fp`.
fn build_retriever_with_models(
    stores: NamespaceStores,
    embedder_fp: [u8; 16],
    index_fp: [u8; 16],
) -> BrainSemanticRetriever {
    let (reader, _writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw::new");
    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: embedder_fp,
    });
    BrainSemanticRetriever::new(embedder, reader, None, stores).with_active_model_fp(index_fp)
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

/// The model a prepared PLAN or REASON cue is checked against is the index's
/// binding, not the retriever's own embedder.
#[test]
fn the_index_model_is_the_binding_not_the_embedder() {
    let (_dir, stores, _metadata) = fresh_metadata();
    let bound: &dyn SemanticRetriever =
        &build_retriever_with_models(stores, [0xAB; 16], [0xCD; 16]);
    assert_eq!(bound.index_model_fingerprint(), Some([0xCD; 16]));

    let (_dir, stores, _metadata) = fresh_metadata();
    let unbound: &dyn SemanticRetriever = &build_retriever(stores);
    assert_eq!(unbound.index_model_fingerprint(), None);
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
// Memory scope end-to-end (insert into SharedHnsw + filter through redb).
// ---------------------------------------------------------------------------

#[test]
fn memory_scope_returns_ranked_hits() {
    let (_dir, stores, metadata) = fresh_metadata();
    let (reader, mut writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw");
    let space = SpaceId::new();
    let id1 = MemoryId::pack(0, 1, 0);
    let id2 = MemoryId::pack(0, 2, 0);

    writer.insert(id1, &one_hot(0)).expect("insert id1");
    writer.insert(id2, &one_hot(10)).expect("insert id2");

    write_memory_row(&metadata, id1, space, MemoryKind::Episodic, 1_000);
    write_memory_row(&metadata, id2, space, MemoryKind::Episodic, 2_000);

    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever = BrainSemanticRetriever::new(embedder, reader, None, stores);

    let result = retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Memory,
            &SemanticRetrieverConfig::default(),
            None,
        )
        .expect("retrieve");

    assert!(!result.is_empty(), "must return at least one hit");
    // The first-slot one-hot must be the top hit.
    match result[0].id {
        RankedItemId::Memory(id) => assert_eq!(id, id1),
        other => panic!("expected MemoryId, got {other:?}"),
    }
    assert_eq!(result[0].rank, 1);
}

#[test]
fn space_id_filter_narrows() {
    let (_dir, stores, metadata) = fresh_metadata();
    let (reader, mut writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw");
    let space_a = SpaceId::new();
    let space_b = SpaceId::new();
    let id1 = MemoryId::pack(0, 1, 0);
    let id2 = MemoryId::pack(0, 2, 0);

    writer.insert(id1, &one_hot(0)).expect("ins1");
    writer.insert(id2, &one_hot(1)).expect("ins2");

    write_memory_row(&metadata, id1, space_a, MemoryKind::Episodic, 0);
    write_memory_row(&metadata, id2, space_b, MemoryKind::Episodic, 0);

    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever = BrainSemanticRetriever::new(embedder, reader, None, stores);

    let cfg = SemanticRetrieverConfig {
        filters: SemanticFiltersConfigSlot(SemanticFilters {
            namespace_id: ns(),
            space_ids: vec![space_a],
            ..Default::default()
        }),
        top_k: 10,
        ..Default::default()
    };

    let result = retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Memory,
            &cfg,
            None,
        )
        .expect("retrieve");

    assert_eq!(result.len(), 1, "space filter must select exactly id1");
    if let RankedItemId::Memory(id) = result[0].id {
        assert_eq!(id, id1);
    } else {
        panic!("expected Memory id");
    }
}

#[test]
fn namespace_filter_excludes_foreign_namespace() {
    // The tenant wall, both halves. Three memories sit in the shared HNSW at
    // the exact query vector, so no vector match can explain an exclusion:
    //   `mine`     — the caller's namespace, in that namespace's own store
    //   `theirs`   — a foreign namespace, in ITS own store, which is the file
    //                the write path puts it in and the one the lane must not
    //                resolve for this caller
    //   `stowaway` — a foreign-namespace row sitting in the CALLER's store,
    //                which is what the row-level wall exists for: resolving
    //                the right store is not on its own enough
    let (_dir, stores, _system) = fresh_metadata();
    let (reader, mut writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw");
    let space = SpaceId::new();
    let own_ns = brain_core::NamespaceId::from(7u32);
    let foreign_ns = brain_core::NamespaceId::from(9u32);
    let own_store = store_for(&stores, own_ns.raw());
    let foreign_store = store_for(&stores, foreign_ns.raw());
    // An id carries its own namespace (I1), so each is packed with the
    // namespace whose store holds it.
    let mine = MemoryId::pack(own_ns.raw(), 1, 0);
    let theirs = MemoryId::pack(foreign_ns.raw(), 2, 0);
    let stowaway = MemoryId::pack(foreign_ns.raw(), 3, 0);

    for id in [mine, theirs, stowaway] {
        writer.insert(id, &one_hot(0)).expect("insert");
    }

    write_memory_row_ns(&own_store, mine, own_ns, space, MemoryKind::Episodic, 0);
    write_memory_row_ns(
        &foreign_store,
        theirs,
        foreign_ns,
        space,
        MemoryKind::Episodic,
        0,
    );
    write_memory_row_ns(
        &own_store,
        stowaway,
        foreign_ns,
        space,
        MemoryKind::Episodic,
        0,
    );

    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever = BrainSemanticRetriever::new(embedder, reader, None, stores);

    let cfg = SemanticRetrieverConfig {
        filters: SemanticFiltersConfigSlot(SemanticFilters {
            namespace_id: own_ns.raw(),
            ..Default::default()
        }),
        top_k: 10,
        ..Default::default()
    };

    let result = retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Memory,
            &cfg,
            None,
        )
        .expect("retrieve");

    let found = ids(&result);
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
    let (reader, mut writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw");
    let space = SpaceId::new();
    let id1 = MemoryId::pack(0, 1, 0);
    let id2 = MemoryId::pack(0, 2, 0);
    let id3 = MemoryId::pack(0, 3, 0);

    writer.insert(id1, &one_hot(0)).expect("ins1");
    writer.insert(id2, &one_hot(1)).expect("ins2");
    writer.insert(id3, &one_hot(2)).expect("ins3");

    write_memory_row(&metadata, id1, space, MemoryKind::Episodic, 100);
    write_memory_row(&metadata, id2, space, MemoryKind::Episodic, 500);
    write_memory_row(&metadata, id3, space, MemoryKind::Episodic, 900);

    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever = BrainSemanticRetriever::new(embedder, reader, None, stores);

    let cfg = SemanticRetrieverConfig {
        filters: SemanticFiltersConfigSlot(SemanticFilters {
            namespace_id: ns(),
            created_at_ms: Some(200..=800),
            ..Default::default()
        }),
        top_k: 10,
        ..Default::default()
    };

    let result = retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(1))),
            SemanticScope::Memory,
            &cfg,
            None,
        )
        .expect("retrieve");

    assert_eq!(result.len(), 1, "only the middle doc should match");
}

#[test]
fn text_query_path_routes_through_embedder() {
    let (_dir, stores, metadata) = fresh_metadata();
    let (reader, mut writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw");
    let space = SpaceId::new();
    let id = MemoryId::pack(0, 1, 0);

    writer.insert(id, &one_hot(0)).expect("ins");

    write_memory_row(&metadata, id, space, MemoryKind::Episodic, 0);

    // The embedder ignores its input and always returns one_hot(0).
    // Querying for an unrelated text still matches.
    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever = BrainSemanticRetriever::new(embedder, reader, None, stores);

    let result = retriever
        .retrieve(
            &SemanticQuery::Text("totally unrelated text".into()),
            SemanticScope::Memory,
            &SemanticRetrieverConfig::default(),
            None,
        )
        .expect("retrieve");

    assert!(!result.is_empty(), "embedder path must reach HNSW");
}

#[test]
fn similarity_threshold_drops_low_scores() {
    let (_dir, stores, metadata) = fresh_metadata();
    let (reader, mut writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw");
    let space = SpaceId::new();
    let id1 = MemoryId::pack(0, 1, 0);
    let id2 = MemoryId::pack(0, 2, 0);

    writer.insert(id1, &one_hot(0)).expect("ins1");
    writer.insert(id2, &one_hot(100)).expect("ins2");

    write_memory_row(&metadata, id1, space, MemoryKind::Episodic, 0);
    write_memory_row(&metadata, id2, space, MemoryKind::Episodic, 0);

    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever = BrainSemanticRetriever::new(embedder, reader, None, stores);

    // Threshold so high only the exact match survives.
    let cfg = SemanticRetrieverConfig {
        similarity_threshold: 0.95,
        top_k: 10,
        ..Default::default()
    };
    let result = retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Memory,
            &cfg,
            None,
        )
        .expect("retrieve");

    assert_eq!(result.len(), 1);
    assert!(result[0].score >= 0.95);
}

// ---------------------------------------------------------------------------
// Single-space exact-scan lane.
// ---------------------------------------------------------------------------

/// Publish a resealed placement before retiring its old segment.
fn relocate_test_vector(
    metadata: &MetadataDb,
    paths: &brain_storage::layout::SpacePaths,
    space: SpaceId,
    id: MemoryId,
    vector: [f32; VECTOR_DIM],
) {
    use brain_metadata::{FrameCrypto, RowScope, VectorPointer};
    use brain_storage::frames::pipeline::{FrameBinding, FrameSealer};
    use brain_storage::frames::segment::VectorSegment;
    use brain_storage::frames::writer::FrameKey;

    let rtxn = metadata.read_txn().unwrap();
    let old = brain_metadata::memory_vector_pointer_get(&rtxn, id)
        .unwrap()
        .unwrap();
    let row = rtxn
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .get(id.to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    let sequence = old.segment + 1000;
    let mut segment = VectorSegment::create_exclusive(paths, space, sequence).unwrap();
    let crypto = FrameCrypto::new(
        RowScope::from_bytes(ns(), space.into()),
        metadata.subject_keys().unwrap(),
    );
    let body = brain_storage::frames::encode_body(&[(id.raw(), vector)]).unwrap();
    let (nonce, sealed) = crypto
        .seal(
            FrameKey {
                space,
                subject: row.subject(),
            },
            FrameBinding {
                segment: sequence,
                frame_index: 0,
                class: "memory_embedding",
            },
            &body,
        )
        .unwrap();
    let offset = segment.append_sealed(&nonce, &sealed).unwrap();
    let pointer = VectorPointer::new(sequence, offset, 0, old.sealed_under).unwrap();
    let wtxn = metadata.write_txn().unwrap();
    brain_metadata::memory_vector_pointer_put(&wtxn, id, pointer).unwrap();
    wtxn.commit().unwrap();
    assert!(VectorSegment::retire(paths, space, old.segment).unwrap());
}

#[test]
fn retired_segment_memory_is_scored_and_returned_by_recall_with_one_retry() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let id = plant_space_memory(&metadata, 1, space, 1, one_hot(0), false);
    register_space(&metadata, space, 1);
    let retriever = build_retriever(stores.clone());
    let paths = stores.namespace_paths(ns().into()).unwrap().space(space);
    super::BEFORE_EXACT_FRAME_SCAN.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move || {
            relocate_test_vector(&metadata, &paths, space, id, one_hot(0));
        }));
    });
    let config = filters_for(space, vec![]);
    let (result, events) = collect_exact_scan(|| retrieve_space(&retriever, &config, one_hot(0)));
    assert_eq!(ids(&result), vec![id]);
    assert_eq!(result[0].score, 1.0);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0]["rows_retried_after_reclamation"], "1");
    assert_eq!(events[0]["frames_refused"], "0");
    assert_eq!(events[0]["frames_opened"], "1");
}

#[test]
fn recall_survives_two_same_space_reclaim_relocations() {
    use brain_metadata::frames::reclaim::reclaim_memory_frames_bounded;
    use brain_metadata::RowScope;

    fn relocate_and_retire(
        stores: &NamespaceStores,
        metadata: &MetadataDb,
        space: SpaceId,
        live: MemoryId,
        orphan_slot: u64,
    ) {
        let scope = RowScope::from_bytes(ns(), space.into());
        let paths = stores.namespace_paths(ns().into()).unwrap().space(space);
        let keys = metadata.subject_keys().unwrap();
        let old = brain_metadata::memory_vector_pointer_get(&metadata.read_txn().unwrap(), live)
            .unwrap()
            .unwrap();

        let orphan =
            plant_space_memory(metadata, orphan_slot, space, orphan_slot, one_hot(1), true);
        let txn = metadata.write_txn().unwrap();
        brain_metadata::tables::memory::memory_scope_index_put(
            &txn,
            ns(),
            space.into(),
            orphan.to_be_bytes(),
        )
        .unwrap();
        brain_metadata::memory_vector_pointer_remove(&txn, orphan).unwrap();
        txn.commit().unwrap();

        let rewritten =
            reclaim_memory_frames_bounded(metadata, scope, &paths, keys, 8, None).unwrap();
        assert!(rewritten.refused_frame.is_none());
        assert!(rewritten
            .segments_superseded_pending_retirement
            .contains(&old.segment));
        let moved = brain_metadata::memory_vector_pointer_get(&metadata.read_txn().unwrap(), live)
            .unwrap()
            .unwrap();
        assert_ne!(moved.segment, old.segment);
        let retired =
            reclaim_memory_frames_bounded(metadata, scope, &paths, keys, 8, rewritten.next_batch)
                .unwrap();
        assert!(retired.refused_frame.is_none());
        assert!(retired.segments_retired.contains(&old.segment));
    }

    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let id = plant_space_memory(&metadata, 1, space, 1, one_hot(0), false);
    let txn = metadata.write_txn().unwrap();
    brain_metadata::tables::memory::memory_scope_index_put(
        &txn,
        ns(),
        space.into(),
        id.to_be_bytes(),
    )
    .unwrap();
    txn.commit().unwrap();
    register_space(&metadata, space, 1);
    let retriever = build_retriever(stores.clone());

    let first_stores = stores.clone();
    let first_metadata = metadata.clone();
    super::BEFORE_EXACT_FRAME_SCAN.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move || {
            relocate_and_retire(&first_stores, &first_metadata, space, id, 2);
        }));
    });
    super::AFTER_EXACT_POINTER_REFRESH.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move || {
            relocate_and_retire(&stores, &metadata, space, id, 3);
        }));
    });

    let config = filters_for(space, vec![]);
    let (result, events) = collect_exact_scan(|| retrieve_space(&retriever, &config, one_hot(0)));
    assert_eq!(ids(&result), vec![id]);
    assert_eq!(result[0].score, 1.0);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0]["rows_retried_after_reclamation"], "1");
    assert_eq!(events[0]["frames_refused"], "0");
    assert_eq!(events[0]["frames_opened"], "1");
}

#[test]
fn exact_scan_reports_vector_relocation_limit_without_partial_hits() {
    use brain_metadata::tables::memory_payload::MemoryPayloadError;
    use brain_metadata::{memory_vector_pointer_get, memory_vector_pointer_put, VectorPointer};

    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let stable = plant_space_memory(&metadata, 1, space, 1, one_hot(0), false);
    let moving = plant_row_only(&metadata, 2, space, 2);
    let txn = metadata.write_txn().unwrap();
    for id in [stable, moving] {
        brain_metadata::tables::memory::memory_scope_index_put(
            &txn,
            ns(),
            space.into(),
            id.to_be_bytes(),
        )
        .unwrap();
    }
    txn.commit().unwrap();
    register_space(&metadata, space, 2);
    let retriever = build_retriever(stores);
    let config = filters_for(space, vec![]);
    let query = one_hot(0);
    let baseline = retriever
        .brute_force_memory(&query, &config, &config.filters.0)
        .unwrap()
        .unwrap();
    assert_eq!(ids(&baseline), vec![stable]);
    assert_eq!(baseline[0].score, 1.0);

    let readable = memory_vector_pointer_get(&metadata.read_txn().unwrap(), stable)
        .unwrap()
        .unwrap();
    let first_missing = readable.segment + 1000;
    let publish_missing = move |segment| {
        let pointer = VectorPointer::new(
            segment,
            readable.frame_offset,
            readable.row_index(),
            readable.sealed_under,
        )
        .unwrap();
        let txn = metadata.write_txn().unwrap();
        memory_vector_pointer_put(&txn, moving, pointer).unwrap();
        txn.commit().unwrap();
    };
    publish_missing(first_missing);

    let publish_first_replacement = publish_missing.clone();
    super::BEFORE_EXACT_FRAME_SCAN.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move || {
            publish_first_replacement(first_missing + 1);
        }));
    });
    super::AFTER_EXACT_POINTER_REFRESH.with(|hook| {
        *hook.borrow_mut() = Some(Box::new(move || {
            publish_missing(first_missing + 2);
            super::AFTER_EXACT_POINTER_REFRESH.with(|hook| {
                *hook.borrow_mut() = Some(Box::new(move || {
                    publish_missing(first_missing + 3);
                }));
            });
        }));
    });

    let result = retriever.brute_force_memory(&query, &config, &config.filters.0);
    super::AFTER_EXACT_POINTER_REFRESH.with(|hook| {
        assert!(hook.borrow_mut().take().is_none());
    });
    let expected =
        super::ScanError::Payload(MemoryPayloadError::VectorRelocationLimit { memory_id: moving });
    assert!(matches!(
        result,
        Err(SemanticError::Internal(message))
            if message == format!("single-space frame scan: {expected}")
    ));
}

#[test]
fn fresh_pointer_to_an_absent_segment_is_typed_corruption_and_recall_fails() {
    use brain_metadata::tables::memory_payload::MemoryPayloadError;
    use brain_metadata::{FrameCrypto, RowScope, VectorPointer};
    use brain_storage::frames::segment::VectorSegment;
    use brain_storage::frames::writer::FrameKey;

    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let id = plant_space_memory(&metadata, 1, space, 1, one_hot(0), false);
    register_space(&metadata, space, 1);
    let rtxn = metadata.read_txn().unwrap();
    let old = brain_metadata::memory_vector_pointer_get(&rtxn, id)
        .unwrap()
        .unwrap();
    let row = rtxn
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .get(id.to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    let paths = stores.namespace_paths(ns().into()).unwrap().space(space);
    assert!(VectorSegment::retire(&paths, space, old.segment).unwrap());
    let fresh = VectorPointer::new(
        old.segment + 1000,
        old.frame_offset,
        old.row_index(),
        old.sealed_under,
    )
    .unwrap();
    let key = FrameKey {
        space,
        subject: row.subject(),
    };
    let reader = super::FrameReader::new(
        &paths,
        FrameCrypto::new(
            RowScope::from_bytes(ns(), space.into()),
            metadata.subject_keys().unwrap(),
        ),
        "memory_embedding",
    );
    let mut refreshes = 0;
    let result = super::rescore_with_pointer_refresh(
        &reader,
        &super::ExactScanLiveness(std::collections::HashSet::from([id.raw()])),
        &[(id.raw(), old, key)],
        &one_hot(0),
        0.0,
        10,
        |absent| {
            let expected = [old.segment, fresh.segment][refreshes];
            assert_eq!(absent, &[(id.raw(), expected)]);
            refreshes += 1;
            Ok(vec![(id.raw(), fresh, key)])
        },
    );
    assert_eq!(refreshes, 2);
    assert!(
        matches!(result, Err(super::ScanError::Payload(MemoryPayloadError::AbsentVectorSegment { memory_id, segment })) if memory_id == id && segment == fresh.segment)
    );

    let wtxn = metadata.write_txn().unwrap();
    brain_metadata::memory_vector_pointer_put(&wtxn, id, fresh).unwrap();
    wtxn.commit().unwrap();
    let retriever = build_retriever(stores);
    let config = filters_for(space, vec![]);
    assert!(retriever
        .brute_force_memory(&one_hot(0), &config, &config.filters.0)
        .is_err());
}

#[test]
fn present_segments_need_no_pointer_refresh_or_retry() {
    use brain_metadata::{FrameCrypto, RowScope};
    use brain_storage::frames::writer::FrameKey;

    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let id = plant_space_memory(&metadata, 1, space, 1, one_hot(0), false);
    register_space(&metadata, space, 1);
    let rtxn = metadata.read_txn().unwrap();
    let pointer = brain_metadata::memory_vector_pointer_get(&rtxn, id)
        .unwrap()
        .unwrap();
    let row = rtxn
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .get(id.to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    let paths = stores.namespace_paths(ns().into()).unwrap().space(space);
    let reader = super::FrameReader::new(
        &paths,
        FrameCrypto::new(
            RowScope::from_bytes(ns(), space.into()),
            metadata.subject_keys().unwrap(),
        ),
        "memory_embedding",
    );
    let (hits, report) = super::rescore_with_pointer_refresh(
        &reader,
        &super::ExactScanLiveness(std::collections::HashSet::from([id.raw()])),
        &[(
            id.raw(),
            pointer,
            FrameKey {
                space,
                subject: row.subject(),
            },
        )],
        &one_hot(0),
        0.0,
        10,
        |_| panic!("present segments must not read fresh pointers"),
    )
    .unwrap();
    assert_eq!(hits, vec![(id.raw(), 1.0)]);
    assert_eq!(report.rows_retried_after_reclamation, 0);
    assert!(report.absent_segment_rows.is_empty());
    assert_eq!(report.frames_refused, 0);
    let retriever = build_retriever(stores);
    let config = filters_for(space, vec![]);
    let (result, events) = collect_exact_scan(|| retrieve_space(&retriever, &config, one_hot(0)));
    assert_eq!(ids(&result), vec![id]);
    assert_eq!(events[0]["rows_retried_after_reclamation"], "0");
}

#[test]
fn memory_frame_reader_and_scan_agree_on_relocation_and_fresh_absence() {
    use brain_metadata::memory_frames::MemoryFrameReader;
    use brain_metadata::tables::memory_payload::MemoryPayloadError;
    use brain_metadata::{FrameCrypto, RowScope};
    use brain_storage::frames::segment::VectorSegment;
    use brain_storage::frames::writer::FrameKey;

    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let id = plant_space_memory(&metadata, 1, space, 1, one_hot(0), false);
    let snapshot = metadata.read_txn().unwrap();
    let stale = brain_metadata::memory_vector_pointer_get(&snapshot, id)
        .unwrap()
        .unwrap();
    let row = snapshot
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .get(id.to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    let paths = stores.namespace_paths(ns().into()).unwrap().space(space);
    let scope = RowScope::from_bytes(ns(), space.into());
    let vectors = MemoryFrameReader::new(&metadata, &snapshot, scope);
    relocate_test_vector(&metadata, &paths, space, id, one_hot(0));
    let key = FrameKey {
        space,
        subject: row.subject(),
    };
    let reader = super::FrameReader::new(
        &paths,
        FrameCrypto::new(scope, metadata.subject_keys().unwrap()),
        "memory_embedding",
    );
    let live = super::ExactScanLiveness(std::collections::HashSet::from([id.raw()]));
    let refresh = |_: &[(u128, u64)]| {
        let fresh = metadata.read_txn().unwrap();
        let pointer = brain_metadata::memory_vector_pointer_get(&fresh, id)
            .unwrap()
            .unwrap();
        Ok(vec![(id.raw(), pointer, key)])
    };
    assert_eq!(vectors.get(id).unwrap(), Some(one_hot(0)));
    let (hits, report) = super::rescore_with_pointer_refresh(
        &reader,
        &live,
        &[(id.raw(), stale, key)],
        &one_hot(0),
        0.0,
        10,
        refresh,
    )
    .unwrap();
    assert_eq!(hits, vec![(id.raw(), 1.0)]);
    assert_eq!(report.rows_retried_after_reclamation, 1);
    let current = brain_metadata::memory_vector_pointer_get(&metadata.read_txn().unwrap(), id)
        .unwrap()
        .unwrap();
    assert!(VectorSegment::retire(&paths, space, current.segment).unwrap());
    let expected = MemoryPayloadError::AbsentVectorSegment {
        memory_id: id,
        segment: current.segment,
    };
    assert_eq!(vectors.get(id), Err(expected));
    let error = super::rescore_with_pointer_refresh(
        &reader,
        &live,
        &[(id.raw(), stale, key)],
        &one_hot(0),
        0.0,
        10,
        refresh,
    )
    .unwrap_err();
    let super::ScanError::Payload(error) = error else {
        panic!("fresh absence must be typed payload corruption");
    };
    assert_eq!(
        error,
        MemoryPayloadError::AbsentVectorSegment {
            memory_id: id,
            segment: current.segment
        }
    );
    assert!(!super::vector_will_not_open(&error));
}

#[test]
fn frame_repacking_preserves_exact_scores_and_order() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let count = brain_storage::frames::FRAME_MAX_ROWS + 9;
    let wtxn = metadata.write_txn().unwrap();
    let mut rows = Vec::new();
    for slot in 0..count {
        let vector = match slot {
            0 => [0.0; VECTOR_DIM],
            1 => [f32::NAN; VECTOR_DIM],
            2 => [f32::INFINITY; VECTOR_DIM],
            3 => [1e-20; VECTOR_DIM],
            4 | 5 => one_hot(0).map(|lane| lane * 7.0),
            _ => std::array::from_fn(|lane| ((lane + slot * 3) % 23) as f32 * 0.3 - 2.0),
        };
        let id = plant_in_txn(
            &metadata,
            &wtxn,
            slot as u64,
            1,
            space,
            0,
            slot as u64,
            Some(vector),
            slot == count - 1,
        );
        rows.push((id, vector));
    }
    wtxn.commit().unwrap();
    register_space(&metadata, space, count as u64);
    let retriever = build_retriever(stores.clone());
    let queries = [
        one_hot(0).map(|lane| lane * 3.0),
        std::array::from_fn(|lane| (lane % 19) as f32 * 0.07 - 0.6),
        [0.0; VECTOR_DIM],
    ];
    let mut config = filters_for(space, vec![]);
    config.similarity_threshold = -1.0;
    config.top_k = count;
    let expected: Vec<_> = queries
        .iter()
        .map(|query| retrieve_space(&retriever, &config, *query))
        .collect();
    assert_eq!(expected[0].len(), count - 3, "dead and NaN scores drop");

    frame_memory_rows(&stores, &metadata, space, &rows);
    for (query, expected) in queries.into_iter().zip(expected) {
        for (threshold, top_k) in [(-1.0, count), (0.0, 7), (0.5, 3), (-1.0, 0)] {
            config.similarity_threshold = threshold;
            config.top_k = top_k;
            let expected: Vec<_> = expected
                .iter()
                .filter(|hit| hit.score >= threshold)
                .take(top_k)
                .map(|hit| (hit.id, hit.rank, hit.score.to_bits()))
                .collect();
            let actual: Vec<_> = retrieve_space(&retriever, &config, query)
                .into_iter()
                .map(|hit| (hit.id, hit.rank, hit.score.to_bits()))
                .collect();
            assert_eq!(actual, expected, "framed scores and ordering must be exact");
        }
    }
}

#[test]
fn a_row_without_a_pointer_is_skipped_alongside_framed_rows() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let framed = plant_space_memory(&metadata, 2, space, 2, graded(16), false);
    let unplaced = plant_row_only(&metadata, 1, space, 1);
    let tie = plant_space_memory(&metadata, 3, space, 3, one_hot(0), false);
    frame_memory_rows(
        &stores,
        &metadata,
        space,
        &[(framed, graded(16)), (tie, one_hot(0))],
    );
    register_space(&metadata, space, 3);
    assert_eq!(
        brain_metadata::memory_vector_pointer_get(&metadata.read_txn().unwrap(), unplaced).unwrap(),
        None,
    );
    let retriever = build_retriever(stores);
    let mut config = filters_for(space, vec![]);
    config.top_k = 2;
    let result = retrieve_space(&retriever, &config, one_hot(0));
    assert_eq!(ids(&result), vec![tie, framed]);
    assert_eq!(result[0].score, 1.0);
}

#[test]
fn a_destroyed_frame_key_drops_only_its_rows_and_counts_the_refusal() {
    use brain_core::SubjectId;
    use brain_metadata::tables::entity_mention::MintingFixtureKeys;
    use brain_planner::executor::context::{NamespaceKeyError, NamespaceKeySources, NamespaceKeys};
    use redb::ReadableTable;

    struct Keys(Arc<MintingFixtureKeys>);

    impl NamespaceKeySources for Keys {
        fn key_sources(
            &self,
            _: &brain_storage::NamespacePaths,
        ) -> Result<NamespaceKeys, NamespaceKeyError> {
            Ok(NamespaceKeys {
                entity: self.0.clone(),
                space: Arc::new(brain_metadata::registry::keys::InMemorySpaceKeys::new()),
            })
        }
    }

    let dir = TempDir::new().unwrap();
    let shard = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
    let keys = Arc::new(MintingFixtureKeys::new());
    let stores = NamespaceStores::new(Arc::new(shard), dir.path().to_path_buf())
        .with_key_sources(Arc::new(Keys(keys.clone())));
    let metadata = store_for(&stores, ns());
    let space = SpaceId::new();
    let erased = SubjectId::from_bytes([41; 16]);
    let retained = SubjectId::from_bytes([42; 16]);
    let mut rows = Vec::new();
    let wtxn = metadata.write_txn().unwrap();
    for (slot, subject, session) in [
        (1, Some(erased), 7),
        (2, Some(erased), 7),
        (3, Some(retained), 8),
        (4, None, 8),
    ] {
        let id = plant_in_txn(&metadata, &wtxn, slot, 1, space, session, slot, None, false);
        let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
        let mut row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
        row.subject_bytes = subject.map(SubjectId::to_bytes);
        table.insert(id.to_be_bytes(), row).unwrap();
        rows.push((id, one_hot(0)));
    }
    wtxn.commit().unwrap();
    frame_memory_rows(&stores, &metadata, space, &rows);
    register_space(&metadata, space, 4);
    let retriever = build_retriever(stores);
    let config = filters_for(space, vec![]);
    assert_eq!(retrieve_space(&retriever, &config, one_hot(0)).len(), 4);
    assert!(keys.destroy_subject(erased));
    let (result, events) = collect_exact_scan(|| retrieve_space(&retriever, &config, one_hot(0)));
    assert_eq!(ids(&result), vec![rows[2].0, rows[3].0]);
    assert_eq!(events.len(), 1);
    assert_eq!(events[0]["frames_refused"], "1");
    assert_eq!(events[0]["frames_opened"], "2");
    assert_eq!(events[0]["rows_retried_after_reclamation"], "0");
    assert_eq!(events[0]["resolved"], "4");

    // Even a scan consisting entirely of refused rows answers in this lane.
    let config = filters_for(space, vec![7]);
    let (result, events) = collect_exact_scan(|| {
        retriever
            .brute_force_memory(&one_hot(0), &config, &config.filters.0)
            .unwrap()
    });
    assert!(result.unwrap().is_empty());
    assert_eq!(events[0]["frames_refused"], "1");
    assert_eq!(events[0]["resolved"], "2");

    // Phase 1 may clear subjects while their old pointers remain visible.
    let wtxn = metadata.write_txn().unwrap();
    {
        let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
        for &(id, _) in &rows[..2] {
            let mut row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
            row.subject_bytes = None;
            table.insert(id.to_be_bytes(), row).unwrap();
        }
    }
    wtxn.commit().unwrap();
    let (result, events) = collect_exact_scan(|| {
        retriever
            .brute_force_memory(&one_hot(0), &config, &config.filters.0)
            .unwrap()
    });
    assert!(result.unwrap().is_empty());
    assert_eq!(events[0]["rows_refused"], "2");
    assert_eq!(events[0]["resolved"], "2");
}

/// PLAN and REASON read stored vectors by id. Once a subject's key is destroyed,
/// that subject's memory answers a refusal, never its old vector and never an
/// absence, while another subject's memory still answers its vector.
#[test]
fn an_erased_subjects_vector_is_refused_by_id() {
    use brain_core::SubjectId;
    use brain_metadata::tables::entity_mention::MintingFixtureKeys;
    use brain_planner::executor::context::{NamespaceKeyError, NamespaceKeySources, NamespaceKeys};
    use redb::ReadableTable;

    struct Keys(Arc<MintingFixtureKeys>);

    impl NamespaceKeySources for Keys {
        fn key_sources(
            &self,
            _: &brain_storage::NamespacePaths,
        ) -> Result<NamespaceKeys, NamespaceKeyError> {
            Ok(NamespaceKeys {
                entity: self.0.clone(),
                space: Arc::new(brain_metadata::registry::keys::InMemorySpaceKeys::new()),
            })
        }
    }

    let dir = TempDir::new().unwrap();
    let shard = MetadataDb::open(dir.path().join("metadata.redb")).unwrap();
    let keys = Arc::new(MintingFixtureKeys::new());
    let stores = NamespaceStores::new(Arc::new(shard), dir.path().to_path_buf())
        .with_key_sources(Arc::new(Keys(keys.clone())));
    let metadata = store_for(&stores, ns());
    let space = SpaceId::new();
    let erased = SubjectId::from_bytes([41; 16]);
    let retained = SubjectId::from_bytes([42; 16]);
    let mut rows = Vec::new();
    let wtxn = metadata.write_txn().unwrap();
    for (slot, subject) in [(1, erased), (2, retained)] {
        let id = plant_in_txn(&metadata, &wtxn, slot, 1, space, 7, slot, None, false);
        let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
        let mut row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
        row.subject_bytes = Some(subject.to_bytes());
        table.insert(id.to_be_bytes(), row).unwrap();
        rows.push((id, graded(slot as usize)));
    }
    wtxn.commit().unwrap();
    frame_memory_rows(&stores, &metadata, space, &rows);
    let retriever = build_retriever(stores);
    for (id, vector) in &rows {
        assert_eq!(retriever.vector_for(*id).unwrap(), Some(*vector));
    }

    assert!(keys.destroy_subject(erased));
    assert!(
        matches!(
            retriever.vector_for(rows[0].0),
            Err(SemanticError::PayloadUnreadable)
        ),
        "an erased subject's vector must not open"
    );
    assert_eq!(retriever.vector_for(rows[1].0).unwrap(), Some(rows[1].1));
}

/// Capture the exact lane's stage events without changing the global subscriber.
fn collect_exact_scan<T>(
    scan: impl FnOnce() -> T,
) -> (T, Vec<std::collections::BTreeMap<String, String>>) {
    use std::collections::BTreeMap;
    use std::sync::Mutex;
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Level, Metadata, Subscriber};

    #[derive(Default)]
    struct Fields(BTreeMap<String, String>);

    impl Visit for Fields {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            self.0.insert(field.name().to_owned(), format!("{value:?}"));
        }

        fn record_str(&mut self, field: &Field, value: &str) {
            self.0.insert(field.name().to_owned(), value.to_owned());
        }
    }

    struct Collector(Arc<Mutex<Vec<Fields>>>);

    impl Subscriber for Collector {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            *metadata.level() == Level::DEBUG
                && (metadata.target() == "brain_ops::semantic_retriever"
                    || metadata.target() == "brain_index::hnsw")
        }

        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }

        fn record(&self, _: &Id, _: &Record<'_>) {}

        fn record_follows_from(&self, _: &Id, _: &Id) {}

        fn event(&self, event: &Event<'_>) {
            let mut fields = Fields::default();
            event.record(&mut fields);
            if matches!(
                fields.0.get("message").map(String::as_str),
                Some("single-space scan stage costs" | "hnsw search work")
            ) {
                self.0.lock().expect("collector lock").push(fields);
            }
        }

        fn enter(&self, _: &Id) {}

        fn exit(&self, _: &Id) {}
    }

    let events = Arc::new(Mutex::new(Vec::new()));
    let result = tracing::subscriber::with_default(Collector(events.clone()), scan);
    let events = events.lock().expect("collector lock");
    (
        result,
        events.iter().map(|fields| fields.0.clone()).collect(),
    )
}

/// Attribute one exact scan at the 20,000-row cap, using the emitted stage costs.
/// Setup commits 1,000 rows per transaction; existing planting helpers still
/// commit once per row. The vector query calls no embedder and needs no provider
/// key, network or running stack. The thread-local subscriber captures DEBUG
/// events without a logging environment variable or a global subscriber.
///
/// The scan reads frames. `vector_micros` includes pointer lookup, frame grouping,
/// read, authentication, decoding and frame hit selection; `score_micros` measures
/// cosine arithmetic separately. Loop work and timer overhead keep stage totals
/// below `scan_micros`. The scan excludes the final merged sort, projection and
/// HyPE, which runs afterward; its share is printed against the scan for scale.
///
/// `hype_micros` is not measurable here: the fixture leaves `hype_index: None`,
/// so the near-zero value is only the no-op path. Production shards wire a HyPE
/// index; the production HyPE share is out of scope for this harness.
///
/// The page cache will be warm: setup just wrote every row. This measures the
/// warm lane, not production cold-cache behaviour. One scan is a sample, not p50.
/// Run in release mode; debug vector-scan timings are not informative:
///
/// ```text
/// devcontainer exec --workspace-folder . cargo test --release \
///   -p brain-ops --lib exact_scan_latency_attribution_at_cap -- --ignored --nocapture
/// ```
#[test]
#[ignore = "manual warm-cache latency measurement; never run in CI"]
fn exact_scan_latency_attribution_at_cap() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let rows = super::SPACE_BRUTEFORCE_MAX;
    let mut framed = Vec::new();
    for first in (0..rows).step_by(1_000) {
        let wtxn = metadata.write_txn().expect("batch txn");
        for slot in first..(first + 1_000).min(rows) {
            let id = plant_in_txn(
                &metadata,
                &wtxn,
                slot,
                1,
                space,
                0,
                slot,
                Some(one_hot(0)),
                false,
            );
            framed.push((id, one_hot(0)));
        }
        wtxn.commit().expect("batch commit");
    }
    frame_memory_rows(&stores, &metadata, space, &framed);
    drop(framed);
    register_space(&metadata, space, rows);

    let retriever = build_retriever(stores);
    let config = filters_for(space, vec![]);
    let (result, events) = collect_exact_scan(|| retrieve_space(&retriever, &config, one_hot(0)));

    assert_eq!(events.len(), 1, "one exact scan must emit its stage costs");
    let field = |name: &str| -> u128 {
        events[0]
            .get(name)
            .unwrap_or_else(|| panic!("scan event missing {name}"))
            .parse()
            .unwrap_or_else(|e| panic!("scan field {name} is not an integer: {e}"))
    };
    assert_eq!(field("candidates"), u128::from(rows), "scan every live row");
    assert_eq!(field("resolved"), u128::from(rows), "resolve every vector");
    assert_eq!(
        field("frames_opened"),
        u128::from(rows.div_ceil(brain_storage::frames::FRAME_MAX_ROWS as u64)),
        "authenticate each frame once",
    );
    assert_eq!(field("frames_refused"), 0);
    assert_eq!(
        result.len(),
        config.top_k,
        "planted vectors must return hits",
    );

    let scan_micros = field("scan_micros");
    assert_ne!(scan_micros, 0, "stage shares need a nonzero denominator");
    println!(
        "warm exact scan: candidates={rows}, resolved={rows}, hits={}",
        result.len(),
    );
    for name in [
        "scan_micros",
        "liveness_micros",
        "vector_micros",
        "score_micros",
        "hype_micros",
    ] {
        let micros = field(name);
        let share = 100.0 * micros as f64 / scan_micros as f64;
        println!("{name}={micros} us ({share:.2}% of scan_micros)");
    }
    println!("HyPE share is out of scope: no HyPE index; its no-op runs after the scan.");
}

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

    // HNSW is empty (never built), so any non-empty result proves the
    // exact-scan lane ran, not the shared graph.
    let retriever = build_retriever(stores);
    let result = retrieve_space(&retriever, &filters_for(space_a, vec![]), one_hot(0));

    // Exact recall: only space A's slot-10 clears the 0.5 threshold
    // (cosine 1.0); slots 11/12 are orthogonal; space B never scanned.
    assert_eq!(result.len(), 1, "exactly the one on-topic space-A memory");
    assert_eq!(result[0].id, RankedItemId::Memory(id_match));
    assert!(result[0].score >= 0.99);
}

/// A query naming SEVERAL spaces serves each from its own exact lane and
/// returns the union, ordered by cosine.
///
/// This is the shape a space-scoped RECALL takes once the caller's own space
/// is fused with the namespace's reserved knowledge space. The shared HNSW is
/// empty, so every hit here was served by a per-space lane: naming a second
/// space must not drop the read onto the shared graph.
#[test]
fn several_named_spaces_are_each_served_by_their_own_exact_lane() {
    let (_dir, stores, metadata) = fresh_metadata();

    let own = SpaceId::new();
    let knowledge = SpaceId::new();
    let stranger = SpaceId::new();

    // The knowledge space holds the better match; the caller's own space holds
    // a weaker one. Order here is the LANE's (by cosine) — the answer's
    // precedence is applied after fusion, not here.
    let mine = plant_memory(&metadata, 10, 1, own, 0, 100, graded(64), false);
    register_space(&metadata, own, 1);
    let tenant_wide = plant_memory(&metadata, 20, 1, knowledge, 0, 101, one_hot(0), false);
    register_space(&metadata, knowledge, 1);
    // A space the query does not name must stay out, however good its match.
    plant_memory(&metadata, 30, 1, stranger, 0, 102, one_hot(0), false);
    register_space(&metadata, stranger, 1);

    let retriever = build_retriever(stores);
    let mut cfg = bruteforce_config(0.5);
    cfg.filters = SemanticFiltersConfigSlot(SemanticFilters {
        namespace_id: ns(),
        space_ids: vec![own, knowledge],
        ..Default::default()
    });
    let result = retrieve_space(&retriever, &cfg, one_hot(0));

    let ids: Vec<RankedItemId> = result.iter().map(|r| r.id).collect();
    assert_eq!(
        ids,
        vec![
            RankedItemId::Memory(tenant_wide),
            RankedItemId::Memory(mine)
        ],
        "both named spaces must be served by their own lane, best cosine first",
    );
    assert_eq!(
        result.iter().map(|r| r.rank).collect::<Vec<_>>(),
        vec![1, 2],
        "the merged list is renumbered as one probe's result",
    );
}

/// An absent space contributes no hits alongside a space served exactly.
#[test]
fn an_unregistered_named_space_does_not_cost_its_neighbour_the_exact_lane() {
    let (_dir, stores, metadata) = fresh_metadata();

    let own = SpaceId::new();
    let unregistered = SpaceId::new();
    let mine = plant_memory(&metadata, 10, 1, own, 0, 100, one_hot(0), false);
    register_space(&metadata, own, 1);
    // Planted but never registered: the routing gate reads the registry.
    plant_memory(&metadata, 20, 1, unregistered, 0, 101, one_hot(0), false);

    let retriever = build_retriever(stores);
    let mut cfg = bruteforce_config(0.5);
    cfg.filters = SemanticFiltersConfigSlot(SemanticFilters {
        namespace_id: ns(),
        space_ids: vec![own, unregistered],
        ..Default::default()
    });
    let result = retrieve_space(&retriever, &cfg, one_hot(0));
    assert_eq!(
        result.iter().map(|r| r.id).collect::<Vec<_>>(),
        vec![RankedItemId::Memory(mine)],
    );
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

fn register_session_memory(metadata: &MetadataDb, space: SpaceId, session: u64) {
    let txn = metadata.write_txn().unwrap();
    brain_metadata::touch_on_write(
        &txn,
        metadata.space_keys(),
        ns(),
        space.into(),
        "scope-test",
        session,
        100_000_000,
        true,
    )
    .unwrap();
    txn.commit().unwrap();
}

#[test]
fn empty_scope_touches_no_index() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let id = plant_memory(&metadata, 10, 1, space, 7, 100, one_hot(0), false);
    register_session_memory(&metadata, space, 7);
    let retriever = build_retriever(stores);
    let mut graph = HnswIndex::with_capacity_hint(IndexParams::default_v1(), 1).unwrap();
    graph.insert(id, &one_hot(0)).unwrap();
    retriever.memory_index.swap(graph);

    let (hits, work) = collect_exact_scan(|| {
        retrieve_space(&retriever, &filters_for(space, vec![99]), one_hot(0))
    });
    assert!(hits.is_empty());
    assert!(work.is_empty());
}

#[test]
fn session_scope_with_few_live_rows_uses_exact_lane() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let mine = plant_memory(&metadata, 10, 1, space, 1, 100, one_hot(0), false);
    plant_memory(&metadata, 11, 1, space, 2, 101, one_hot(0), false);
    register_session_memory(&metadata, space, 1);
    register_session_memory(&metadata, space, 2);

    let retriever = build_retriever(stores);
    let (hits, work) =
        collect_exact_scan(|| retrieve_space(&retriever, &filters_for(space, vec![1]), one_hot(0)));
    assert_eq!(ids(&hits), vec![mine]);
    assert_eq!(work.len(), 1);
    assert_eq!(work[0]["message"], "single-space scan stage costs");
}

#[test]
fn forgotten_session_returns_nothing() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    plant_memory(&metadata, 10, 1, space, 7, 100, one_hot(0), true);
    plant_memory(&metadata, 11, 1, space, 8, 101, one_hot(0), false);
    register_session_memory(&metadata, space, 7);
    register_session_memory(&metadata, space, 8);
    let txn = metadata.write_txn().unwrap();
    brain_metadata::registry::tombstone_session_memory(&txn, ns(), space.into(), 7).unwrap();
    brain_metadata::registry::tombstone_space_memory(&txn, ns(), space.into()).unwrap();
    txn.commit().unwrap();

    let retriever = build_retriever(stores);
    let (hits, work) =
        collect_exact_scan(|| retrieve_space(&retriever, &filters_for(space, vec![7]), one_hot(0)));
    assert!(hits.is_empty());
    assert!(work.is_empty());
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
    // The shared HNSW is empty, so the hit can only have come from the
    // space's own graph.
    assert_eq!(
        result.len(),
        1,
        "the space's own graph serves the oversized space"
    );
    assert_eq!(result[0].id, RankedItemId::Memory(id));
}

#[test]
fn unreclaimed_tombstones_count_toward_the_scan_cost_gate() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let id = plant_memory(&metadata, 10, 1, space, 0, 100, one_hot(0), false);
    let mut meta = SpaceMetadata::new(0, String::new(), None);
    meta.memory_count = 1;
    meta.tombstone_count = super::SPACE_BRUTEFORCE_MAX;
    let wtxn = metadata.write_txn().unwrap();
    wtxn.open_table(SPACES_TABLE)
        .unwrap()
        .insert(&space_key(ns(), space.into()), &meta)
        .unwrap();
    wtxn.commit().unwrap();

    let retriever = build_retriever(stores);
    assert_eq!(
        retriever
            .space_scope(&filters_for(space, vec![]).filters.0, space)
            .unwrap()
            .1,
        super::SPACE_BRUTEFORCE_MAX + 1,
    );
    let result = retrieve_space(&retriever, &filters_for(space, vec![]), one_hot(0));
    assert_eq!(result.len(), 1);
    assert_eq!(result[0].id, RankedItemId::Memory(id));
    assert!(retriever
        .space_graphs
        .read()
        .graphs
        .contains_key(&(ns(), space.into())));
}

// ---------------------------------------------------------------------------
// Same-run encodes resolve through frames; unplaced rows are skipped.
// ---------------------------------------------------------------------------

#[test]
fn bruteforce_resolves_same_run_encodes_via_frames() {
    // The regression: a fresh small-space tenant writes memories this run.
    // Their frames and pointers are already durable, so a space-scoped
    // recall finds them in the same run.
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let id = plant_memory(&metadata, 10, 1, space, 0, 100, one_hot(0), false);
    register_space(&metadata, space, 1);

    let retriever = build_retriever(stores);
    let result = retrieve_space(&retriever, &filters_for(space, vec![]), one_hot(0));

    assert_eq!(result.len(), 1, "same-run encode must be recalled");
    assert_eq!(result[0].id, RankedItemId::Memory(id));
}

#[test]
fn bruteforce_skips_unplaced_rows_even_when_the_shared_graph_holds_them() {
    // An unplaced row stays outside the exact results even if a stale
    // shared graph still holds its vector.
    let (_dir, stores, metadata) = fresh_metadata();
    let (reader, mut writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw");
    let space = SpaceId::new();

    // Timeline row + metadata row, but DELIBERATELY no artifact vector.
    let id = plant_row_only(&metadata, 10, space, 100);
    register_space(&metadata, space, 1);

    // The shared HNSW DOES carry the live vector.
    writer.insert(id, &one_hot(0)).expect("insert hnsw");

    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever = BrainSemanticRetriever::new(embedder, reader, None, stores);

    let result = retrieve_space(&retriever, &filters_for(space, vec![]), one_hot(0));

    assert!(
        result.is_empty(),
        "a missing pointer makes the vector unreachable"
    );
}

/// `include_tombstoned` does not widen a read scoped to a single space.
///
/// Both single-space lanes enumerate the space's own timeline, and a FORGET
/// removes a memory's timeline row, so a forgotten memory is outside what the
/// space lists and neither lane can reach it. The same planted space is read
/// twice — once small enough for the exact scan, once large enough that its
/// own graph serves it — under both settings of the flag, and the lane that
/// served is pinned, so the test fails if either lane admits the forgotten row
/// or if routing stops exercising both.
#[test]
fn include_tombstoned_never_widens_a_single_space_read() {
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
            let SemanticFiltersConfigSlot(ref mut f) = cfg.filters;
            f.include_tombstoned = requested;

            let found = ids(&retrieve_space(&retriever, &cfg, one_hot(0)));

            let graph = retriever.space_graph_nodes(ns(), space.into());
            if rows <= super::SPACE_BRUTEFORCE_MAX {
                assert_eq!(
                    graph, None,
                    "a space at or below the cap is exact-scanned, holding no graph"
                );
            } else {
                assert_eq!(
                    graph,
                    Some(2),
                    "a space past the cap is served by its own graph"
                );
            }
            assert!(
                found.contains(&live),
                "the live memory must surface ({rows} rows, include_tombstoned={requested}): {found:?}"
            );
            assert!(
                !found.contains(&dead),
                "a forgotten memory is outside a single-space read ({rows} rows, include_tombstoned={requested}): {found:?}"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// The shared-HNSW lane excludes tombstoned rows at source, so live matches
// sitting below tombstoned candidates in the ef window are not starved. With
// include_tombstoned=true the tombstoned rows are admitted — the lane serves
// namespace-wide reads, where the shared graph still carries a forgotten
// memory's node.
// ---------------------------------------------------------------------------

#[test]
fn hnsw_lane_excludes_tombstoned_and_preserves_live_recall() {
    let (_dir, stores, metadata) = fresh_metadata();
    let (reader, mut writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw");
    let space = SpaceId::new();

    // 3 live + 3 tombstoned, all at the exact query vector so cosine alone
    // cannot separate them — only the tombstone gate can. top_k=3 < M(=3):
    // if the tombstoned rows were admitted they could fill the whole window
    // and starve the live rows.
    let mut live_ids = Vec::new();
    for slot in 1..=3u64 {
        let id = MemoryId::pack(0, slot, 1);
        writer.insert(id, &one_hot(0)).expect("insert live");
        write_memory_row(&metadata, id, space, MemoryKind::Episodic, slot);
        live_ids.push(id);
    }
    let mut dead_ids = Vec::new();
    for slot in 10..=12u64 {
        let id = MemoryId::pack(0, slot, 1);
        writer.insert(id, &one_hot(0)).expect("insert dead");
        write_tombstoned_row(&metadata, id, space, MemoryKind::Episodic, slot);
        dead_ids.push(id);
    }

    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever = BrainSemanticRetriever::new(embedder, reader, None, stores);

    // Default RECALL: tombstoned excluded. Use a namespace-only filter (no
    // space scope) so the shared-HNSW lane runs, not a single-space lane.
    let cfg = SemanticRetrieverConfig {
        filters: SemanticFiltersConfigSlot(SemanticFilters {
            namespace_id: ns(),
            ..Default::default()
        }),
        top_k: 3,
        ..Default::default()
    };
    let result = retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Memory,
            &cfg,
            None,
        )
        .expect("retrieve");
    let found = ids(&result);
    assert_eq!(
        found.len(),
        3,
        "top_k live rows, none starved by tombstoned"
    );
    for id in &live_ids {
        assert!(found.contains(id), "live {id:?} must be present");
    }
    for id in &dead_ids {
        assert!(!found.contains(id), "tombstoned {id:?} must be excluded");
    }

    // include_tombstoned: tombstoned admitted.
    let cfg2 = SemanticRetrieverConfig {
        filters: SemanticFiltersConfigSlot(SemanticFilters {
            namespace_id: ns(),
            include_tombstoned: true,
            ..Default::default()
        }),
        top_k: 10,
        ..Default::default()
    };
    let result2 = retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Memory,
            &cfg2,
            None,
        )
        .expect("retrieve");
    let found2 = ids(&result2);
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
    for slot in 1..=5usize {
        plant_space_memory(
            &metadata,
            slot as u64,
            space,
            slot as u64,
            one_hot(slot),
            false,
        );
    }
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let retriever = build_retriever_for_query(stores, one_hot(1));
    let config = space_config(space);

    retrieve_space(&retriever, &config, one_hot(1));
    warm(&retriever);
    let result = retrieve_space(&retriever, &config, one_hot(1));

    assert_eq!(
        result[0].id,
        RankedItemId::Memory(MemoryId::pack(0, 1, 1)),
        "the space's own graph must rank the exact match first"
    );
    assert_eq!(
        retriever.space_graph_nodes(ns(), space.into()),
        Some(5),
        "every row the space's timeline lists must be in its graph"
    );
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
    for n in 1..=200usize {
        plant_space_memory(&metadata, n as u64, space, n as u64, graded(n), false);
    }
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let retriever = build_retriever_for_query(stores, graded(0));
    let config = space_config(space);

    assert!(
        retrieve_space(&retriever, &config, graded(0)).is_empty(),
        "the first query marks the space; it does not build it"
    );
    assert_eq!(
        warm(&retriever),
        200,
        "the warm pass folds every row the space's timeline lists"
    );

    let result = retrieve_space(&retriever, &config, graded(0));

    assert_eq!(result.len(), 10, "the lane must fill top_k");
    let truth: std::collections::HashSet<MemoryId> =
        (1..=10).map(|n| MemoryId::pack(0, n, 1)).collect();
    let found = ids(&result);
    let hit = found.iter().filter(|id| truth.contains(id)).count();
    let recall = hit as f32 / truth.len() as f32;
    println!("per-space graph recall@10 over a 200-row space: {recall:.3}");
    assert!(
        recall >= 0.9,
        "recall@10 against an exhaustive scan was {recall:.3}, found {found:?}"
    );
    assert_eq!(
        found[0],
        MemoryId::pack(0, 1, 1),
        "the nearest row must rank first"
    );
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
/// rows outstanding than a query absorbs is served by the shared graph —
/// empty here — however many times it is queried, and a part-folded graph
/// never answers as if it covered the space.
#[test]
fn a_cold_space_is_built_by_the_warm_pass_not_by_its_queries() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let rows = super::SPACE_GRAPH_WARM_BUDGET + super::SPACE_GRAPH_CATCHUP_MAX + 1;
    for n in 1..=rows {
        plant_space_memory(&metadata, n as u64, space, n as u64, graded(n), false);
    }
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let retriever = build_retriever_for_query(stores, graded(0));
    let config = space_config(space);

    for n in 1..=3 {
        assert!(
            retrieve_space(&retriever, &config, graded(0)).is_empty(),
            "query {n} must not build the space's graph"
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
    assert!(
        retrieve_space(&retriever, &config, graded(0)).is_empty(),
        "a graph that does not cover its space must not answer"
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
        Some(&MemoryId::pack(0, 1, 1)),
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

    assert!(
        retrieve_space(&retriever, &config, graded(0)).is_empty(),
        "the space is uncovered again, so it must not be read"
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
    for n in 1..=4u64 {
        plant_space_memory(&metadata, n, space, n, graded(n as usize), false);
    }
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
    for n in 1..=4 {
        assert!(
            found.contains(&MemoryId::pack(0, n, 1)),
            "live row {n} missing from {found:?}"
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

    let late = plant_space_memory(&metadata, 4, space, 4, graded(0), false);

    let result = retrieve_space(&retriever, &config, graded(0));
    assert_eq!(
        result[0].id,
        RankedItemId::Memory(late),
        "the later write must rank first on its own vector"
    );
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), Some(4));
}

/// The space's own graph applies the same HyPE union the shared and
/// exact-scan lanes apply, so a memory the cue matches only through a
/// generated question still joins the lane.
#[test]
fn a_space_graph_unions_hype_hits() {
    use brain_index::entity_hnsw::EntityHnswParams;
    use brain_index::hype_hnsw::HypeHnswIndex;

    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    // Its own vector is orthogonal to the cue, so at a 0.3 threshold the
    // direct lane cannot reach it; only a question-vector hit can.
    let bridged = plant_space_memory(&metadata, 1, space, 1, one_hot(7), false);
    plant_space_memory(&metadata, 2, space, 2, graded(40), false);
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let mut config = space_config(space);
    config.similarity_threshold = 0.3;

    let unbridged = build_retriever_for_query(stores.clone(), graded(0));
    assert!(
        !ids(&retrieve_space(&unbridged, &config, graded(0))).contains(&bridged),
        "the direct lane must not reach an orthogonal memory on its own"
    );

    let mut hype = HypeHnswIndex::new(EntityHnswParams::default()).unwrap();
    hype.insert(bridged, &graded(0));
    let retriever = build_retriever_for_query(stores, graded(0))
        .with_hype_index(Arc::new(parking_lot::RwLock::new(hype)));

    let found = ids(&retrieve_space(&retriever, &config, graded(0)));

    assert!(
        found.contains(&bridged),
        "a question-bridge hit must join the space lane: {found:?}"
    );
    assert!(
        found.contains(&MemoryId::pack(0, 2, 1)),
        "the direct hit must survive the union: {found:?}"
    );
}

#[test]
fn a_space_beyond_the_node_budget_keeps_the_shared_path() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    for n in 1..=3u64 {
        plant_space_memory(&metadata, n, space, n, graded(n as usize), false);
    }
    register_space(&metadata, space, super::space_hnsw_max_nodes() as u64 + 1);
    let retriever = build_retriever_for_query(stores, graded(0));

    assert!(
        retrieve_space(&retriever, &space_config(space), graded(0)).is_empty(),
        "a space past the resident node budget must fall through"
    );
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), None);
}

/// A space that can never hold a graph takes none of the budget from the
/// spaces that can: it is refused before any resident graph is considered
/// for eviction.
#[test]
fn a_space_beyond_the_node_budget_evicts_nobody() {
    let (_dir, stores, metadata) = fresh_metadata();
    let served = SpaceId::new();
    plant_space_memory(&metadata, 1, served, 1, graded(1), false);
    register_space(&metadata, served, super::SPACE_BRUTEFORCE_MAX + 1);
    let huge = SpaceId::new();
    plant_space_memory(&metadata, 2, huge, 1, graded(2), false);
    register_space(&metadata, huge, super::space_hnsw_max_nodes() as u64 + 1);
    let retriever = build_retriever_for_query(stores, graded(0));
    retrieve_space(&retriever, &space_config(served), graded(0));
    assert_eq!(retriever.space_graph_nodes(ns(), served.into()), Some(1));

    retrieve_space(&retriever, &space_config(huge), graded(0));

    assert_eq!(
        retriever.space_graph_nodes(ns(), served.into()),
        Some(1),
        "the refused space must leave the resident graph standing"
    );
    assert_eq!(retriever.space_graph_nodes(ns(), huge.into()), None);
}

/// The resident graphs are bounded by space count, and the space that
/// went longest without a query is the one dropped.
#[test]
fn the_least_recently_queried_space_is_the_one_evicted() {
    let (_dir, stores, metadata) = fresh_metadata();
    let max_spaces = super::space_hnsw_max_spaces();
    let spaces: Vec<SpaceId> = (0..=max_spaces).map(|_| SpaceId::new()).collect();
    for (n, space) in spaces.iter().enumerate() {
        plant_space_memory(&metadata, n as u64 + 1, *space, 1, graded(n + 1), false);
        register_space(&metadata, *space, super::SPACE_BRUTEFORCE_MAX + 1);
    }
    let retriever = build_retriever_for_query(stores, graded(0));

    // Fill the cache, then query every space but the first again, so the
    // first is the one that went longest without a query.
    for space in &spaces[..max_spaces] {
        retrieve_space(&retriever, &space_config(*space), graded(0));
    }
    for space in &spaces[1..max_spaces] {
        retrieve_space(&retriever, &space_config(*space), graded(0));
    }
    // The extra space needs a slot.
    retrieve_space(&retriever, &space_config(spaces[max_spaces]), graded(0));

    assert_eq!(
        retriever.space_graph_nodes(ns(), spaces[0].into()),
        None,
        "the longest-idle space must be the one dropped"
    );
    for space in &spaces[1..] {
        assert_eq!(
            retriever.space_graph_nodes(ns(), (*space).into()),
            Some(1),
            "a recently queried space must keep its graph"
        );
    }
}

/// A row with no frame pointer leaves the graph short of
/// the space, so the lane declines rather than answer from a partial
/// graph — and picks the row up once its vector lands.
#[test]
fn a_row_without_a_stored_vector_declines_the_lane() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    plant_space_memory(&metadata, 1, space, 1, graded(1), false);
    let late = plant_row_only(&metadata, 2, space, 2);
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let retriever = build_retriever_for_query(stores.clone(), graded(0));
    let config = space_config(space);

    assert!(
        retrieve_space(&retriever, &config, graded(0)).is_empty(),
        "a graph that cannot cover the space must not be read"
    );
    assert_eq!(
        retriever.space_graph_nodes(ns(), space.into()),
        Some(1),
        "the row that has a vector is folded; the vectorless row leaves the space uncovered"
    );
    assert_eq!(
        warm(&retriever),
        0,
        "the warm pass cannot fold a row with no stored vector either"
    );

    let wtxn = metadata.write_txn().unwrap();
    plant_vector(&metadata, &wtxn, late, &graded(0));
    wtxn.commit().unwrap();

    let found = ids(&retrieve_space(&retriever, &config, graded(0)));
    assert_eq!(
        found.first(),
        Some(&late),
        "the row must join the graph once its vector lands: {found:?}"
    );
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), Some(2));
}

/// Plant a subject-owned vector and the membership entry the erasure sweep reads.
fn plant_subject_memory(metadata: &MetadataDb, slot: u64, space: SpaceId) -> MemoryId {
    use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
    use redb::ReadableTable;

    let id = plant_row_only(metadata, slot, space, slot);
    let wtxn = metadata.write_txn().unwrap();
    {
        let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
        let mut row = table.get(id.to_be_bytes()).unwrap().unwrap().value();
        row.subject_bytes = Some(FIXTURE_SUBJECT.to_bytes());
        table.insert(id.to_be_bytes(), row).unwrap();
    }
    brain_metadata::tables::memory::memory_scope_index_put(
        &wtxn,
        ns(),
        space.into(),
        id.to_be_bytes(),
    )
    .unwrap();
    plant_vector(metadata, &wtxn, id, &graded(0));
    wtxn.commit().unwrap();
    id
}

fn erase_fixture_subject(metadata: &MetadataDb, space: SpaceId) {
    use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};

    let mut keys = fixture_entity_keys();
    assert!(keys.destroy_subject(FIXTURE_SUBJECT));
    let wtxn = metadata.write_txn().unwrap();
    brain_metadata::subject_erase_phase1_live_store(
        &wtxn,
        metadata.aids(),
        &keys,
        brain_metadata::RowScope::from_bytes(ns(), space.into()),
        FIXTURE_SUBJECT,
    )
    .unwrap();
    wtxn.commit().unwrap();
}

#[test]
fn erased_vectors_count_as_covered_and_leave_the_warm_cursor_complete() {
    // Both sides of the catch-up limit must keep serving the space's own graph.
    for erased_count in [1, 4, 5, 6] {
        let (_dir, stores, metadata) = fresh_metadata();
        let space = SpaceId::new();
        for slot in 1..=erased_count {
            plant_subject_memory(&metadata, slot, space);
        }
        let live: Vec<_> = (20..26)
            .map(|slot| plant_space_memory(&metadata, slot, space, slot, graded(1), false))
            .collect();
        erase_fixture_subject(&metadata, space);
        register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
        let retriever = build_retriever_for_query(stores, graded(1));
        let config = space_config(space);

        assert!(retrieve_space(&retriever, &config, graded(1)).is_empty());
        assert_eq!(warm(&retriever), live.len());
        let cursor = {
            let cache = retriever.space_graphs.read();
            let graph = &cache.graphs[&(ns(), space.into())];
            assert!(graph.warm_complete);
            graph.warm_cursor.clone()
        };
        for _ in 0..3 {
            let found = ids(&retrieve_space(&retriever, &config, graded(1)));
            assert_eq!(found.len(), live.len());
            assert!(live.iter().all(|id| found.contains(id)));
            let cache = retriever.space_graphs.read();
            let graph = &cache.graphs[&(ns(), space.into())];
            assert_eq!(graph.index.len(), live.len());
            assert!(
                graph.warm_complete,
                "covered erased rows must not request a build"
            );
            assert_eq!(
                graph.warm_cursor, cursor,
                "coverage must not reset the warm cursor"
            );
        }
        assert_eq!(warm(&retriever), 0);
    }
}

#[test]
fn a_temporarily_unreadable_vector_leaves_coverage_missing_until_its_row_returns() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let live = plant_space_memory(&metadata, 1, space, 1, graded(1), false);
    let retry = plant_space_memory(&metadata, 2, space, 2, graded(0), false);
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    // Keep the frame and timeline but temporarily remove its owning row.
    let wtxn = metadata.write_txn().unwrap();
    let row = wtxn
        .open_table(MEMORIES_TABLE)
        .unwrap()
        .remove(retry.to_be_bytes())
        .unwrap()
        .unwrap()
        .value();
    wtxn.commit().unwrap();
    {
        let rtxn = metadata.read_txn().unwrap();
        let reader = brain_metadata::memory_frames::MemoryFrameReader::new(
            &metadata,
            &rtxn,
            brain_metadata::RowScope::from_bytes(ns(), space.into()),
        );
        assert!(matches!(reader.get(retry), Ok(None),));
    }
    let retriever = build_retriever_for_query(stores, graded(0));
    let config = space_config(space);
    assert!(retrieve_space(&retriever, &config, graded(0)).is_empty());
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), Some(1));
    assert_eq!(warm(&retriever), 0);
    {
        let cache = retriever.space_graphs.read();
        assert!(!cache.graphs[&(ns(), space.into())].warm_complete);
    }

    let wtxn = metadata.write_txn().unwrap();
    wtxn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(retry.to_be_bytes(), row)
        .unwrap();
    wtxn.commit().unwrap();
    let found = ids(&retrieve_space(&retriever, &config, graded(0)));
    assert_eq!(found.first(), Some(&retry));
    assert!(found.contains(&live));
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), Some(2));
}

#[test]
fn storage_errors_are_retryable_and_never_payload_open_refusals() {
    use brain_metadata::tables::memory_payload::MemoryPayloadError;

    assert!(!super::vector_will_not_open(&MemoryPayloadError::Storage(
        "transient read failure".into(),
    )));
    assert!(!super::vector_will_not_open(&MemoryPayloadError::NoRow));
    assert!(super::vector_will_not_open(
        &MemoryPayloadError::SubjectUnnamed
    ));
    assert!(super::vector_will_not_open(
        &MemoryPayloadError::NoSubjectKey
    ));
    assert!(super::vector_will_not_open(&MemoryPayloadError::Unreadable));
}

#[test]
fn dropping_an_erased_spaces_graph_rebuilds_only_readable_vectors() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    let erased = plant_subject_memory(&metadata, 1, space);
    let live = plant_space_memory(&metadata, 2, space, 2, graded(1), false);
    register_space(&metadata, space, super::SPACE_BRUTEFORCE_MAX + 1);
    let retriever = build_retriever_for_query(stores, graded(0));
    let config = space_config(space);
    assert_eq!(
        ids(&retrieve_space(&retriever, &config, graded(0)))[0],
        erased
    );
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), Some(2));

    erase_fixture_subject(&metadata, space);
    // A clone shares the cache, as the shard's erasure handle does.
    assert!(!retriever.drop_space_graph(ns() + 1, space.into()));
    assert!(!retriever.drop_space_graph(ns(), SpaceId::new().into()));
    assert!(retriever.clone().drop_space_graph(ns(), space.into()));
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), None);
    assert_eq!(
        ids(&retrieve_space(&retriever, &config, graded(0))),
        vec![live]
    );
    let cache = retriever.space_graphs.read();
    let graph = &cache.graphs[&(ns(), space.into())];
    assert_eq!(graph.index.len(), 1);
    assert!(!graph.index.contains(erased));
}

#[test]
fn erasure_in_a_small_space_has_no_cached_graph_to_drop() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    plant_subject_memory(&metadata, 1, space);
    let live = plant_space_memory(&metadata, 2, space, 2, graded(1), false);
    register_space(&metadata, space, 2);
    let retriever = build_retriever_for_query(stores, graded(0));
    let config = space_config(space);
    retrieve_space(&retriever, &config, graded(0));
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), None);

    erase_fixture_subject(&metadata, space);
    assert!(!retriever.drop_space_graph(ns(), space.into()));
    assert!(!retriever.drop_space_graph(ns(), space.into()));
    assert_eq!(
        ids(&retrieve_space(&retriever, &config, graded(0))),
        vec![live]
    );
    assert_eq!(retriever.space_graph_nodes(ns(), space.into()), None);
}

// ---------------------------------------------------------------------------
// vector_for — resolve the stored embedding by id instead of re-embedding on
// the read hot path. The entity-graph walk calls this per candidate; a
// re-embed here calls the embedding endpoint needlessly.
// ---------------------------------------------------------------------------

/// A vector the fixed test embedder never returns (it returns `one_hot(0)`),
/// so an exact match proves the value came from its sealed frame.
fn stored_vec() -> [f32; VECTOR_DIM] {
    let mut v = [0.0f32; VECTOR_DIM];
    for (i, slot) in v.iter_mut().enumerate() {
        *slot = ((i % 7) as f32).mul_add(0.125, 0.5);
    }
    v
}

#[test]
fn vector_for_resolves_the_pointer_and_frame() {
    let (_dir, stores, metadata) = fresh_metadata();
    let id = MemoryId::pack(0, 1, 0);
    // Persist the exact ENCODE-time vector in its frame (the row
    // selected by its frame pointer). No TEXTS row is written, so the
    // only way to answer is the frame lookup — a re-embed would have nothing
    // to read anyway, and would return `one_hot(0)` if it fell through.
    {
        let wtxn = metadata.write_txn().expect("wtxn");
        plant_bare_row(&wtxn, id);
        plant_vector(&metadata, &wtxn, id, &stored_vec());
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
fn an_absent_vector_answers_absent_and_an_unopenable_one_answers_refused() {
    let (_dir, stores, metadata) = fresh_metadata();
    // Tampering with a sealed frame refuses the vector, while an absent
    // pointer has no vector to open.
    let sealed_elsewhere = MemoryId::pack(0, 8, 0);
    {
        let wtxn = metadata.write_txn().expect("wtxn");
        plant_bare_row(&wtxn, sealed_elsewhere);
        brain_metadata::memory_frames::append_memory_frame(
            &metadata,
            &wtxn,
            sealed_elsewhere,
            &stored_vec(),
        )
        .unwrap();
        wtxn.commit().expect("commit");
    }
    {
        let rtxn = metadata.read_txn().unwrap();
        let pointer = brain_metadata::memory_vector_pointer_get(&rtxn, sealed_elsewhere)
            .unwrap()
            .unwrap();
        let path = brain_storage::layout::SpacePaths::at(
            metadata.path().parent().unwrap(),
            SpaceId::default(),
        )
        .vector_segment(pointer.segment);
        let mut bytes = std::fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(path, bytes).unwrap();
    }
    let retriever = build_retriever(stores);

    // An id with no artifact vector and no TEXTS row: nothing to resolve or
    // embed. That is an ABSENCE, and the caller decides what an unscored
    // candidate is worth.
    assert!(
        matches!(retriever.vector_for(MemoryId::pack(0, 9, 0)), Ok(None)),
        "a row with no pointer has no vector",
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
    use brain_index::statement_hnsw::{StatementHnswIndex, StatementHnswParams};
    use parking_lot::RwLock;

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
        let store = store_for(&stores, scope.namespace().raw());
        let wtxn = store.write_txn().unwrap();
        let pid = brain_metadata::schema::predicate::predicate_intern_or_get(
            &wtxn,
            DeclScope::base("test"),
            "joined",
            0,
            1,
        )
        .unwrap();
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
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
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
        ids.push(st.id);
    }

    let mut index = StatementHnswIndex::new(StatementHnswParams::default_v1()).unwrap();
    for id in &ids {
        index.insert(*id, &one_hot(0)).unwrap();
    }
    let (reader, _writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw::new");
    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever =
        BrainSemanticRetriever::new(embedder, reader, Some(Arc::new(RwLock::new(index))), stores);
    (dir, retriever, my_ns, my_space, [ids[0], ids[1], ids[2]])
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
/// vector per statement — the statement HNSW is shard-global and carries no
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
    use brain_index::statement_hnsw::{StatementHnswIndex, StatementHnswParams};
    use parking_lot::RwLock;

    let (dir, stores, _system) = fresh_metadata();
    let my_ns = brain_core::NamespaceId::from(7u32);
    let my_space = SpaceId::from([0xA1; 16]);
    let scope = brain_metadata::RowScope::from_bytes(my_ns.raw(), my_space.into());

    // The rows belong to namespace 7, so they are written to namespace 7's
    // own store — the file the lane resolves for a query in that namespace.
    let metadata = store_for(&stores, my_ns.raw());
    let wtxn = metadata.write_txn().unwrap();
    let pid = brain_metadata::schema::predicate::predicate_intern_or_get(
        &wtxn,
        DeclScope::base("test"),
        "joined",
        0,
        1,
    )
    .unwrap();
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
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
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

    let mut index = StatementHnswIndex::new(StatementHnswParams::default_v1()).unwrap();
    for id in &ids {
        index.insert(*id, &one_hot(0)).unwrap();
    }
    let (reader, _writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw::new");
    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever =
        BrainSemanticRetriever::new(embedder, reader, Some(Arc::new(RwLock::new(index))), stores);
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
    let (reader, mut writer) = SharedHnsw::new(IndexParams::default_v1()).expect("SharedHnsw");
    let space = SpaceId::new();
    let mine = MemoryId::pack(0, 1, 0);
    let decoy = MemoryId::pack(0, 2, 0);

    // Both ids are in the shared graph, so the walk reaches both and only the
    // metadata read decides which survives.
    writer.insert(mine, &one_hot(0)).expect("insert mine");
    writer.insert(decoy, &one_hot(0)).expect("insert decoy");

    // One row in the namespace's own store — where the write path puts it.
    write_memory_row(&tenant, mine, space, MemoryKind::Episodic, 1_000);
    // One in the shard store, which holds no tenant row. A retriever bound
    // there answers out of this row and misses the one above.
    write_memory_row(stores.shared(), decoy, space, MemoryKind::Episodic, 2_000);

    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0u8; 16],
    });
    let retriever = BrainSemanticRetriever::new(embedder, reader, None, stores);

    let cfg = SemanticRetrieverConfig {
        top_k: 10,
        similarity_threshold: 0.0,
        filters: SemanticFiltersConfigSlot(SemanticFilters {
            namespace_id: ns(),
            ..Default::default()
        }),
        ..Default::default()
    };
    let hits = ids(&retriever
        .retrieve(
            &SemanticQuery::Vector(Box::new(one_hot(0))),
            SemanticScope::Memory,
            &cfg,
            None,
        )
        .expect("retrieve"));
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
    register_space_in(stores.shared(), ns(), space, 1);

    let retriever = build_retriever(stores);
    assert_eq!(
        retriever
            .space_scope(&filters_for(space, vec![]).filters.0, space)
            .expect("space scope")
            .1,
        9,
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
            .space_scope(&filters_for(space, vec![]).filters.0, space)
            .expect("space scope")
            .1,
        3,
        "a registry row in the namespace's own store is found, so the routing gate reads a \
         count instead of falling through to a scan of a store with nothing in it",
    );
}

#[test]
fn the_scope_is_empty_when_the_namespace_has_no_registry_row() {
    let (_dir, stores, _tenant) = fresh_metadata();
    let space = SpaceId::new();
    register_space_in(stores.shared(), ns(), space, 7);

    let retriever = build_retriever(stores);
    assert_eq!(
        retriever
            .space_scope(&filters_for(space, vec![]).filters.0, space)
            .expect("space scope"),
        (ScopeBound::Empty, 0),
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

    // The shared HNSW is empty, so any hit was served by the space's own
    // lane reading the namespace's own store.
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
    let namespace = intern_namespace(&stores, "vector-owner");
    let id = MemoryId::pack(namespace, 1, 0);
    let owner = store_for(&stores, namespace);
    {
        let wtxn = owner.write_txn().expect("wtxn");
        plant_bare_row(&wtxn, id);
        plant_vector(&owner, &wtxn, id, &stored_vec());
        wtxn.commit().expect("commit");
    }
    {
        let wtxn = stores.shared().write_txn().expect("wtxn");
        plant_bare_row(&wtxn, id);
        plant_vector(stores.shared(), &wtxn, id, &one_hot(3));
        wtxn.commit().expect("commit");
    }
    {
        let rtxn = stores.shared().read_txn().expect("read decoy");
        assert_eq!(
            brain_metadata::memory_frames::read_memory_frame(stores.shared(), &rtxn, id)
                .expect("the shard's decoy frame opens under its own key source"),
            Some(one_hot(3)),
        );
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
    let left = intern_namespace(&stores, "left-tenant");
    let right = intern_namespace(&stores, "right-tenant");
    assert_ne!(
        left, right,
        "two tenants, or one namespace folds both graphs into one and the wall proves nothing",
    );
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

fn space_lane_hit(slot: u64, score: f32) -> RankedItem {
    RankedItem {
        id: RankedItemId::Memory(MemoryId::pack(0, slot, 1)),
        rank: 0,
        score,
        snippet: None,
    }
}

#[test]
fn stronger_later_lane_hits_survive_a_full_first_lane() {
    let own = vec![
        space_lane_hit(1, 0.20),
        space_lane_hit(2, 0.40),
        space_lane_hit(3, 0.10),
        space_lane_hit(4, 0.30),
    ];
    let knowledge = vec![
        space_lane_hit(10, 0.90),
        space_lane_hit(11, 1.00),
        space_lane_hit(12, 0.80),
    ];

    let merged = super::merge_space_lanes(vec![own, knowledge], 3);

    assert_eq!(
        merged.iter().map(|item| item.id).collect::<Vec<_>>(),
        vec![
            space_lane_hit(11, 1.00).id,
            space_lane_hit(10, 0.90).id,
            space_lane_hit(2, 0.40).id,
        ],
        "the later lane keeps its best hit and wins the shared slot by score",
    );
}

#[test]
fn each_space_lane_keeps_its_floor_against_stronger_later_hits() {
    let own = vec![
        space_lane_hit(1, 0.20),
        space_lane_hit(2, 0.40),
        space_lane_hit(3, 0.10),
        space_lane_hit(4, 0.30),
    ];
    let knowledge = (10..17).map(|slot| space_lane_hit(slot, 0.90)).collect();

    let merged = super::merge_space_lanes(vec![own, knowledge], 6);

    assert_eq!(
        merged.iter().map(|item| item.id).collect::<Vec<_>>(),
        [10, 11, 12, 2, 4, 1]
            .map(|slot| space_lane_hit(slot, 0.0).id)
            .to_vec(),
        "each lane keeps its three best hits",
    );
}

#[test]
fn underfilled_space_lane_returns_its_unused_share_to_the_score_pool() {
    let sparse = vec![space_lane_hit(1, 0.10)];
    let second = vec![
        space_lane_hit(10, 0.60),
        space_lane_hit(11, 0.90),
        space_lane_hit(12, 0.50),
        space_lane_hit(13, 0.80),
        space_lane_hit(14, 0.40),
    ];
    let third = vec![
        space_lane_hit(20, 0.70),
        space_lane_hit(21, 0.30),
        space_lane_hit(22, 0.20),
    ];

    let merged = super::merge_space_lanes(vec![sparse, second, third], 7);

    assert_eq!(merged.len(), 7);
    assert_eq!(
        merged.iter().map(|item| item.id).collect::<Vec<_>>(),
        [11, 13, 20, 10, 12, 21, 1]
            .map(|slot| space_lane_hit(slot, 0.0).id)
            .to_vec(),
        "the unused reservation and division remainder go to the best remaining scores",
    );
}

#[test]
fn space_lane_deduplication_keeps_the_best_score_and_first_lane_reservation() {
    let own = vec![
        space_lane_hit(1, 0.10),
        space_lane_hit(2, 0.20),
        space_lane_hit(3, 0.30),
    ];
    let knowledge = vec![
        space_lane_hit(1, 0.95),
        space_lane_hit(1, 0.40),
        space_lane_hit(10, 0.90),
        space_lane_hit(11, 0.80),
        space_lane_hit(12, 0.70),
    ];

    let merged = super::merge_space_lanes(vec![own, knowledge], 4);

    assert_eq!(
        merged.iter().map(|item| item.id).collect::<Vec<_>>(),
        [1, 10, 11, 3]
            .map(|slot| space_lane_hit(slot, 0.0).id)
            .to_vec(),
    );
    assert_eq!(merged[0].score, 0.95);
    assert_eq!(
        merged
            .iter()
            .filter(|item| item.id == space_lane_hit(1, 0.0).id)
            .count(),
        1,
    );
    assert!(merged.windows(2).all(|w| w[0].score >= w[1].score));
    assert_eq!(
        merged.iter().map(|item| item.rank).collect::<Vec<_>>(),
        vec![1, 2, 3, 4],
    );
}

#[test]
fn a_single_space_lane_preserves_its_order_ranks_and_payloads_when_truncated() {
    let mut direct = space_lane_hit(1, 0.20);
    direct.rank = 7;
    direct.snippet = Some("direct answer".to_owned());
    let mut bridge = space_lane_hit(2, 0.90);
    bridge.rank = 9;
    bridge.snippet = Some("question bridge".to_owned());

    let merged = super::merge_space_lanes(vec![vec![direct, bridge, space_lane_hit(3, 1.00)]], 2);

    assert_eq!(
        merged.iter().map(|item| item.id).collect::<Vec<_>>(),
        vec![space_lane_hit(1, 0.0).id, space_lane_hit(2, 0.0).id],
    );
    assert_eq!(
        merged.iter().map(|item| item.score).collect::<Vec<_>>(),
        vec![0.20, 0.90],
    );
    assert_eq!(
        merged.iter().map(|item| item.rank).collect::<Vec<_>>(),
        vec![7, 9],
    );
    assert_eq!(merged[0].snippet.as_deref(), Some("direct answer"));
    assert_eq!(merged[1].snippet.as_deref(), Some("question bridge"));
}

#[test]
fn a_zero_space_lane_budget_returns_no_hits() {
    for lanes in [
        Vec::new(),
        vec![vec![space_lane_hit(1, 0.20)]],
        vec![vec![space_lane_hit(1, 0.20)], vec![space_lane_hit(2, 0.90)]],
    ] {
        assert!(super::merge_space_lanes(lanes, 0).is_empty());
    }
}

#[test]
fn more_space_lanes_than_slots_spend_the_budget_by_score() {
    let merged = super::merge_space_lanes(
        vec![
            vec![space_lane_hit(1, 0.10)],
            vec![space_lane_hit(2, 0.80)],
            vec![space_lane_hit(3, 0.90)],
        ],
        2,
    );

    assert_eq!(
        merged.iter().map(|item| item.id).collect::<Vec<_>>(),
        vec![space_lane_hit(3, 0.90).id, space_lane_hit(2, 0.80).id],
    );
}

#[test]
fn empty_space_lanes_return_their_reservations_to_nonempty_lanes() {
    let merged = super::merge_space_lanes(
        vec![
            Vec::new(),
            vec![space_lane_hit(1, 0.20), space_lane_hit(2, 0.10)],
            Vec::new(),
            vec![space_lane_hit(3, 0.90), space_lane_hit(4, 0.80)],
        ],
        4,
    );

    assert_eq!(merged.len(), 4);
    assert_eq!(
        merged.iter().map(|item| item.id).collect::<Vec<_>>(),
        [3, 4, 1, 2]
            .map(|slot| space_lane_hit(slot, 0.0).id)
            .to_vec(),
    );
    assert!(super::merge_space_lanes(vec![Vec::new(), Vec::new()], 4).is_empty());
    assert!(super::merge_space_lanes(Vec::new(), 4).is_empty());
}

#[test]
fn equal_space_lane_scores_keep_first_seen_lane_and_hit_order() {
    for top_k in [1, 3] {
        let merged = super::merge_space_lanes(
            vec![
                vec![space_lane_hit(3, 0.50), space_lane_hit(1, 0.50)],
                vec![space_lane_hit(4, 0.50), space_lane_hit(2, 0.50)],
            ],
            top_k,
        );
        let expected = if top_k == 1 { vec![3] } else { vec![3, 1, 4] };

        assert_eq!(
            merged.iter().map(|item| item.id).collect::<Vec<_>>(),
            expected
                .into_iter()
                .map(|slot| space_lane_hit(slot, 0.0).id)
                .collect::<Vec<_>>(),
        );
    }
}

#[test]
fn deduplicated_space_lane_score_ties_keep_first_seen_order() {
    let own = vec![space_lane_hit(3, 0.20), space_lane_hit(1, 0.50)];
    let knowledge = vec![
        space_lane_hit(4, 0.50),
        space_lane_hit(3, 0.50),
        space_lane_hit(2, 0.50),
    ];

    let merged = super::merge_space_lanes(vec![own, knowledge], 3);

    assert_eq!(
        merged.iter().map(|item| item.id).collect::<Vec<_>>(),
        [3, 1, 4].map(|slot| space_lane_hit(slot, 0.0).id).to_vec(),
        "a raised duplicate score must retain the id's first-seen lane and hit order",
    );
    assert!(merged.iter().all(|item| item.score == 0.50));
}

/// The caller's own space retains its reserved share even when every
/// knowledge-space match has a higher score.
#[test]
fn a_stronger_knowledge_lane_cannot_push_the_own_space_answer_out_of_the_cut() {
    let hit = |slot: u64, score: f32| RankedItem {
        id: RankedItemId::Memory(MemoryId::pack(0, slot, 1)),
        rank: 0,
        score,
        snippet: None,
    };
    let own = hit(1, 0.30);
    let own_id = own.id;
    let knowledge: Vec<RankedItem> = (0..3_u64)
        .map(|i| hit(10 + i, 0.90 - 0.01 * i as f32))
        .collect();

    let merged = super::merge_space_lanes(vec![vec![own], knowledge], 3);

    assert_eq!(merged.len(), 3);
    assert!(
        merged.iter().any(|item| item.id == own_id),
        "the own-space hit was cut by cosine before precedence could apply",
    );
    assert!(
        merged.windows(2).all(|w| w[0].score >= w[1].score),
        "the survivors still read in descending cosine",
    );
}

/// A statement is one clause and a memory a whole passage, so the same cue
/// scores higher against the statement. The lane must not read that as the
/// statement being the better answer: the best memory stays at the head.
#[test]
fn a_higher_scoring_statement_cannot_push_the_best_memory_off_the_lane_head() {
    let mem = |slot: u64, score: f32| RankedItem {
        id: RankedItemId::Memory(MemoryId::pack(0, slot, 1)),
        rank: 0,
        score,
        snippet: None,
    };
    let stmt = |b: u8, score: f32| RankedItem {
        id: RankedItemId::Statement(brain_core::StatementId::from_bytes([b; 16])),
        rank: 0,
        score,
        snippet: None,
    };
    // Every statement outscores every memory, which is the shape a paraphrased
    // cue produces against this corpus.
    let memory = vec![mem(1, 0.47), mem(2, 0.45), mem(3, 0.44)];
    let best_memory = memory[0].id;
    let statement = vec![stmt(9, 0.57), stmt(8, 0.55), stmt(7, 0.51), stmt(6, 0.50)];

    let merged = super::merge_and_rerank(memory, statement, &bruteforce_config(0.0));

    assert_eq!(
        merged[0].id, best_memory,
        "the best memory lost the lane head to a statement's higher cosine",
    );
    assert_eq!(
        merged.iter().map(|i| i.rank).collect::<Vec<_>>(),
        (1..=merged.len() as u32).collect::<Vec<_>>(),
        "the lane must hand fusion a dense 1-based rank sequence",
    );
    assert!(
        matches!(merged[1].id, RankedItemId::Statement(_)),
        "the two corpora interleave, so the statement corpus takes rank 2",
    );
}

/// `top_k` is spent on both corpora, so the statement corpus being the larger
/// of the two cannot crowd memories out of the pool fusion sees.
#[test]
fn the_cut_spends_half_its_slots_on_each_corpus() {
    let mem = |slot: u64| RankedItem {
        id: RankedItemId::Memory(MemoryId::pack(0, slot, 1)),
        rank: 0,
        // Every memory scores below every statement.
        score: 0.30,
        snippet: None,
    };
    let stmt = |b: u8| RankedItem {
        id: RankedItemId::Statement(brain_core::StatementId::from_bytes([b; 16])),
        rank: 0,
        score: 0.90,
        snippet: None,
    };
    let memory: Vec<RankedItem> = (1..=20_u64).map(mem).collect();
    let statement: Vec<RankedItem> = (1..=60_u8).map(stmt).collect();
    let mut cfg = bruteforce_config(0.0);
    cfg.top_k = 10;

    let merged = super::merge_and_rerank(memory, statement, &cfg);

    assert_eq!(merged.len(), 10);
    let memories = merged
        .iter()
        .filter(|i| matches!(i.id, RankedItemId::Memory(_)))
        .count();
    assert_eq!(
        memories, 5,
        "the larger statement corpus took more than its half of the cut",
    );
}

/// One corpus empty is the single-lane case: the other keeps its own order.
#[test]
fn a_corpus_with_no_hits_leaves_the_other_untouched() {
    let mem = |slot: u64, score: f32| RankedItem {
        id: RankedItemId::Memory(MemoryId::pack(0, slot, 1)),
        rank: 0,
        score,
        snippet: None,
    };
    let memory = vec![mem(1, 0.9), mem(2, 0.8), mem(3, 0.7)];
    let ids: Vec<_> = memory.iter().map(|i| i.id).collect();

    let merged = super::merge_and_rerank(memory, Vec::new(), &bruteforce_config(0.0));

    assert_eq!(merged.iter().map(|i| i.id).collect::<Vec<_>>(), ids);
    assert_eq!(
        merged.iter().map(|i| i.rank).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
}

// ---------------------------------------------------------------------------
// The per-space graph budget.
//
// `install_space_graph_budget` writes a process-wide `OnceLock`, so a test
// that installs a budget fixes it for every other test in the binary. These
// tests therefore exercise only the derivations, against the fallback budget
// in force when nothing has installed one.
// ---------------------------------------------------------------------------

/// A cap of zero spaces refuses every graph and hands every tenant to the
/// shared walk, so the cap is at least one whatever the budget is. Any
/// budget `install_space_graph_budget` accepts is raised to
/// `SPACE_HNSW_MIN_BUDGET_BYTES`, and that minimum alone derives a cap of
/// one without the clamp doing the work.
#[test]
fn the_space_graph_cap_is_never_zero() {
    assert!(
        super::space_hnsw_max_spaces() >= 1,
        "a zero cap refuses every per-space graph",
    );

    let smallest_nodes = super::SPACE_HNSW_MIN_BUDGET_BYTES / super::SPACE_HNSW_BYTES_PER_NODE;
    assert!(
        smallest_nodes / (super::SPACE_BRUTEFORCE_MAX as usize + 1) >= 1,
        "the smallest accepted budget must hold one space's worth of nodes \
         before the floor is applied",
    );
}

/// The cap never promises more nodes than the budget holds. The admission
/// path checks both — a space count and a node total — and a cap derived
/// loosely would admit a last graph the node ceiling then refuses, leaving a
/// slot that nothing can ever fill.
#[test]
fn the_space_cap_never_promises_more_nodes_than_the_budget_holds() {
    let max_spaces = super::space_hnsw_max_spaces();
    let max_nodes = super::space_hnsw_max_nodes();
    let per_space = super::SPACE_BRUTEFORCE_MAX as usize + 1;

    assert!(
        max_spaces * per_space <= max_nodes,
        "{max_spaces} spaces of {per_space} nodes exceeds the {max_nodes}-node budget",
    );
    // And the cap is the largest count that fits: one more would not.
    assert!(
        (max_spaces + 1) * per_space > max_nodes,
        "the cap leaves a whole space's worth of budget unused",
    );
}

/// A space reaches the graph cache only above `SPACE_BRUTEFORCE_MAX` — at or
/// below it a query scans the space exactly. The smallest budget a shard
/// runs with therefore holds at least one space that is actually eligible.
#[test]
fn the_smallest_budget_holds_one_eligible_space() {
    let smallest_nodes = super::SPACE_HNSW_MIN_BUDGET_BYTES / super::SPACE_HNSW_BYTES_PER_NODE;
    assert!(
        smallest_nodes > super::SPACE_BRUTEFORCE_MAX as usize,
        "a budget below the brute-force threshold holds no space that needs a graph",
    );
    assert_eq!(
        smallest_nodes,
        super::SPACE_BRUTEFORCE_MAX as usize + 1,
        "the minimum is exactly one eligible space and no more",
    );
}

/// The numbers the fallback budget derives. A change to `VECTOR_DIM`, to the
/// per-node edge allowance or to the budget itself resizes the per-space
/// graph cache, which this records rather than letting it move silently.
#[test]
fn the_fallback_budget_derives_the_shipped_ceilings() {
    assert_eq!(super::SPACE_HNSW_BUDGET_FALLBACK_BYTES, 512 * 1024 * 1024);
    assert_eq!(super::SPACE_HNSW_BYTES_PER_NODE, VECTOR_DIM * 4 + 1024);
    assert_eq!(super::SPACE_HNSW_BYTES_PER_NODE, 5_120);
    assert_eq!(super::SPACE_BRUTEFORCE_MAX, 20_000);

    assert_eq!(
        super::space_hnsw_budget_bytes(),
        super::SPACE_HNSW_BUDGET_FALLBACK_BYTES,
        "no test may install a budget: the fallback is what this binary runs",
    );
    assert_eq!(super::space_hnsw_max_nodes(), 104_857);
    assert_eq!(super::space_hnsw_max_spaces(), 5);
    assert_eq!(super::SPACE_HNSW_MIN_BUDGET_BYTES, 102_405_120);
}

/// The resident nodes the graphs may hold stay inside the bytes the budget
/// named: the node ceiling times what a node costs never exceeds it.
#[test]
fn the_node_ceiling_stays_inside_the_budget() {
    let max_nodes = super::space_hnsw_max_nodes();
    assert!(
        max_nodes * super::SPACE_HNSW_BYTES_PER_NODE <= super::space_hnsw_budget_bytes(),
        "the node ceiling spends more than the budget",
    );
    assert!(
        (max_nodes + 1) * super::SPACE_HNSW_BYTES_PER_NODE > super::space_hnsw_budget_bytes(),
        "the node ceiling leaves a whole node's budget unused",
    );
}

fn recall_request_with_trace(trace: bool) -> brain_protocol::envelope::request::RecallRequest {
    brain_protocol::envelope::request::RecallRequest {
        scope: Default::default(),
        cue_text: "space scan attribution".into(),
        subject_name: String::new(),
        max_results: 50,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kind_filter: None,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: true,
        request_id: None,
        txn_id: None,
        trace,
        act_as: None,
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
    }
}

/// This fixture's semantic lane reads memories only.
struct RecallScanLane(BrainSemanticRetriever);

impl SemanticRetriever for RecallScanLane {
    fn retrieve(
        &self,
        query: &SemanticQuery,
        _scope: SemanticScope,
        config: &SemanticRetrieverConfig,
        arena: Option<&dyn SpaceVectorSource>,
    ) -> Result<Vec<RankedItem>, SemanticError> {
        self.0.retrieve(query, SemanticScope::Memory, config, arena)
    }
}

fn recall_trace_fixture(two_spaces: bool) -> (TempDir, crate::OpsContext, Vec<SpaceId>) {
    let (dir, stores, metadata) = fresh_metadata();
    let own = SpaceId::from([0xA1; 16]);
    let mut spaces = vec![own];
    if two_spaces {
        spaces.push(SpaceId::from(brain_metadata::knowledge_space(ns())));
    }
    for (slot, space) in spaces.iter().enumerate() {
        let id = plant_space_memory(&metadata, slot as u64 + 1, *space, 1, one_hot(0), false);
        register_space(&metadata, *space, 1);
        let wtxn = metadata.write_txn().unwrap();
        brain_metadata::tables::memory_payload::put_text_self_scoped(
            &wtxn,
            metadata.subject_keys(),
            id,
            b"space scan attribution",
        )
        .unwrap();
        wtxn.commit().unwrap();
    }
    let (index, writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
    let embedder: Arc<dyn Dispatcher> = Arc::new(FixedDispatcher {
        vector: one_hot(0),
        fingerprint: [0; 16],
    });
    let writer = Arc::new(crate::RealWriterHandle::new(stores.clone(), writer));
    let mut executor =
        crate::test_support::executor_sharing_stores(embedder, index, stores, writer);
    executor.caller_namespace = brain_core::NamespaceId::SYSTEM;
    executor.caller_space = own;
    executor.space_vectors = Some(std::rc::Rc::new(EmptyArena));
    let mut ctx = crate::test_support::ops_context_for_tests(executor, dir.path());
    ctx.semantic_retriever = Arc::new(RecallScanLane(BrainSemanticRetriever::new(
        ctx.executor.embedder.clone(),
        ctx.executor.index.clone(),
        None,
        ctx.executor.stores.clone(),
    )));
    (dir, ctx, spaces)
}

#[cfg(target_os = "linux")]
#[test]
fn traced_recall_delivers_the_scans_frame_counts_to_the_caller() {
    crate::test_support::run_in_glommio(|| async {
        let (_dir, ctx, spaces) = recall_trace_fixture(false);
        let frame = crate::handlers::recall::handle_recall(recall_request_with_trace(true), &ctx)
            .await
            .unwrap();
        let reads = &frame.trace.as_ref().unwrap().space_reads;
        assert_eq!(reads.len(), 1);
        assert_eq!(reads[0].space, Into::<[u8; 16]>::into(spaces[0]));
        assert_eq!(reads[0].frames_opened, Some(1));
        assert_eq!(reads[0].rows_scored, Some(1));
        assert_eq!(reads[0].rows_dropped_dead, Some(0));
        assert_eq!(reads[0].hits, 1);
        assert_eq!(reads[0].tip.as_ref().unwrap().frames, 1);
        assert_eq!(
            reads[0].strategy,
            brain_protocol::envelope::response::RecallTraceReadStrategy::Rescore
        );
        assert_eq!(frame.memories.len(), 1);
        let body = brain_protocol::envelope::response::ResponseBody::Recall(frame);
        let decoded = brain_protocol::envelope::response::ResponseBody::decode(
            brain_protocol::codec::opcode::Opcode::RecallResp,
            &body.encode(),
        )
        .unwrap();
        assert_eq!(decoded, body);
    });
}

#[cfg(target_os = "linux")]
#[test]
fn untraced_recall_does_not_collect_or_read_trace_snapshots() {
    crate::test_support::run_in_glommio(|| async {
        let (_dir, ctx, _spaces) = recall_trace_fixture(false);
        super::TRACE_TIP_READS.with(|reads| reads.set(0));
        let untraced =
            crate::handlers::recall::handle_recall(recall_request_with_trace(false), &ctx)
                .await
                .unwrap();
        assert!(untraced.trace.is_none());
        super::TRACE_TIP_READS.with(|reads| assert_eq!(reads.get(), 0));
        assert!(!crate::read_capture::enabled());
        let traced = crate::handlers::recall::handle_recall(recall_request_with_trace(true), &ctx)
            .await
            .unwrap();
        super::TRACE_TIP_READS.with(|reads| assert_eq!(reads.get(), 1));
        assert_eq!(untraced.memories, traced.memories);
    });
}

#[cfg(target_os = "linux")]
#[test]
fn traced_recall_names_both_the_callers_space_and_the_knowledge_space() {
    crate::test_support::run_in_glommio(|| async {
        let (_dir, ctx, spaces) = recall_trace_fixture(true);
        let frame = crate::handlers::recall::handle_recall(recall_request_with_trace(true), &ctx)
            .await
            .unwrap();
        let reads = &frame.trace.as_ref().unwrap().space_reads;
        assert_eq!(reads.len(), 2);
        assert_eq!(
            reads.iter().map(|read| read.space).collect::<Vec<_>>(),
            spaces
                .into_iter()
                .map(Into::<[u8; 16]>::into)
                .collect::<Vec<_>>()
        );
        for read in reads {
            assert_eq!(read.frames_opened, Some(1));
            assert_eq!(read.rows_scored, Some(1));
        }
        assert_eq!(frame.memories.len(), 2);
    });
}

#[cfg(target_os = "linux")]
#[test]
fn production_recall_reports_shared_graph_work_without_claiming_a_frame_scan() {
    crate::test_support::run_in_glommio(|| async {
        let (_dir, mut ctx, spaces) = recall_trace_fixture(true);
        ctx.semantic_retriever = Arc::new(BrainSemanticRetriever::new(
            ctx.executor.embedder.clone(),
            ctx.executor.index.clone(),
            None,
            ctx.executor.stores.clone(),
        ));
        let frame = crate::handlers::recall::handle_recall(recall_request_with_trace(true), &ctx)
            .await
            .unwrap();
        let reads = &frame.trace.as_ref().unwrap().space_reads;
        assert_eq!(reads.len(), 2);
        assert_eq!(
            reads.iter().map(|read| read.space).collect::<Vec<_>>(),
            spaces
                .into_iter()
                .map(Into::<[u8; 16]>::into)
                .collect::<Vec<_>>()
        );
        for read in reads {
            assert_eq!(
                read.strategy,
                brain_protocol::envelope::response::RecallTraceReadStrategy::SharedHnsw
            );
            assert!(read.frames_opened.is_none());
            assert!(read.rows_scored.is_none());
            assert!(read.tip.is_some());
        }
    });
}

#[test]
fn space_read_carries_the_frame_count_reported_by_the_scan() {
    let (_dir, stores, metadata) = fresh_metadata();
    let space = SpaceId::new();
    plant_space_memory(&metadata, 1, space, 1, one_hot(0), false);
    register_space(&metadata, space, 1);
    let retriever = build_retriever(stores);
    let config = filters_for(space, vec![]);
    let ((hits, reads), events) = collect_exact_scan(|| {
        futures_lite::future::block_on(crate::read_capture::capture(true, async {
            retrieve_space(&retriever, &config, one_hot(0))
        }))
    });
    assert_eq!(events.len(), 1);
    assert_eq!(reads.len(), 1);
    assert_eq!(
        reads[0].frames_opened,
        Some(events[0]["frames_opened"].parse::<u64>().unwrap())
    );
    assert_eq!(reads[0].rows_scored, Some(1));
    assert_eq!(reads[0].hits, hits.len() as u64);
}
