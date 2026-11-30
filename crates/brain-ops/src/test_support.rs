//! Test helpers shared between brain-ops's unit tests and its
//! integration tests under `tests/`. Linux-only — the runtime
//! production targets (Glommio) is Linux-only, and so are the
//! tests that exercise it.
//!
//! Keep this surface minimal. Test-specific helpers that belong to
//! one file should stay in that file; only put things here when they
//! are needed in two places.

#[cfg(target_os = "linux")]
pub use linux::run_in_glommio;

use std::path::Path;
use std::sync::Arc;

use brain_embed::Dispatcher;
use brain_index::{
    GraphRetriever, LexicalRetriever, SemanticRetriever, SharedHnsw, TantivyLexicalRetriever,
};
use brain_metadata::MetadataDb;
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::response::ResponseBody;

use crate::DispatchOutcome;

/// Unwrap a non-streaming `dispatch` outcome. The vast majority of
/// integration-test call sites assert against a single response frame;
/// expecting a `Stream` here is a test-author bug, not a runtime case
/// to handle.
pub fn single_body(outcome: DispatchOutcome) -> ResponseBody {
    match outcome {
        DispatchOutcome::Single(b) => b,
        DispatchOutcome::Stream(_) => {
            panic!("expected DispatchOutcome::Single, got Stream")
        }
    }
}

/// Build a real `LexicalRetriever` over the namespace lexical registry rooted
/// at `dir`. Tests pass a `tempfile::TempDir` so the indexes live for the
/// duration of the test only.
///
/// Nothing is opened here: a namespace's index is opened the first time that
/// namespace is read or written, so this helper cannot fail.
#[must_use]
pub fn tantivy_for_tests(dir: &Path) -> Arc<dyn LexicalRetriever> {
    Arc::new(TantivyLexicalRetriever::new(
        crate::index::text_indexer::lexical_indexes_at(dir),
    ))
}

/// Rebuild the memory-text lexical index from redb and return a fresh
/// retriever over it. Fixtures encode through the writer (redb + HNSW)
/// but no background text-indexer runs in a unit test, so the lexical
/// lane would otherwise stay empty. Production keeps it populated (the
/// indexer worker, or `rebuild_memory_text` on cold start), so a fixture
/// that skips this measures a shard with one retrieval lane dark. Call it
/// after seeding and before recall so the fixture matches a fully-indexed
/// shard.
#[must_use]
pub fn reindex_memory_lexical_for_tests(
    dir: &Path,
    ctx: &crate::OpsContext,
) -> Arc<dyn LexicalRetriever> {
    // One rebuild per namespace: an index belongs to one namespace and its
    // swap touches that namespace's directory alone, so every namespace the
    // fixture seeded needs its own pass.
    let dirs = crate::index::text_indexer::ShardLexicalDirs::new(dir);
    for (namespace, _) in ctx.executor.stores.sweep_namespaces() {
        let spaces = ctx
            .executor
            .stores
            .namespace_spaces(namespace)
            .expect("the namespace's space stores open");
        let rows: Vec<&brain_metadata::MetadataDb> =
            spaces.iter().map(|(_, store)| store.as_ref()).collect();
        crate::index::text_indexer::rebuild_memory_text_from(&dirs, namespace, &rows)
            .expect("rebuild_memory_text on a tempdir must succeed");
    }
    tantivy_for_tests(dir)
}

/// Build a real `SemanticRetriever` over the in-memory HNSW. The
/// statement-side HNSW is left `None` — the integration tests that
/// exercise statement-semantic paths build the index themselves.
///
/// Takes the resolver, not one store: the retriever reads each row from the
/// store of the namespace the query names. Pass the fixture's own resolver
/// rather than building a second one — two resolvers over one shard root each
/// open the same per-namespace file and redb refuses the second open.
#[must_use]
pub fn semantic_for_tests(
    embedder: Arc<dyn Dispatcher>,
    memory_index: SharedHnsw,
    stores: brain_planner::executor::context::NamespaceStores,
) -> Arc<dyn SemanticRetriever> {
    Arc::new(
        crate::index::semantic_retriever::BrainSemanticRetriever::new(
            embedder,
            memory_index,
            None,
            stores,
        ),
    )
}

/// Build a real `GraphRetriever` over the namespace store set.
///
/// Takes the resolver, not one store: every walk resolves its store from the
/// namespace its own config names. Pass the fixture's own resolver rather
/// than building a second one — two resolvers over one shard root each open
/// the same per-namespace file and redb refuses the second open.
#[must_use]
pub fn graph_for_tests(
    stores: brain_planner::executor::context::NamespaceStores,
) -> Arc<dyn GraphRetriever> {
    Arc::new(crate::index::graph_retriever::BrainGraphRetriever::new(
        stores,
    ))
}

/// Build all three retrievers in one call. Most fixtures use this so
/// each test's set-up stays a one-liner.
#[must_use]
pub fn retrievers_for_tests(
    dir: &Path,
    embedder: Arc<dyn Dispatcher>,
    memory_index: SharedHnsw,
    stores: brain_planner::executor::context::NamespaceStores,
) -> (
    Arc<dyn LexicalRetriever>,
    Arc<dyn SemanticRetriever>,
    Arc<dyn GraphRetriever>,
) {
    (
        tantivy_for_tests(dir),
        semantic_for_tests(embedder, memory_index, stores.clone()),
        graph_for_tests(stores),
    )
}

/// One-shot helper: build a default `OpsContext` whose three retriever
/// slots are wired to real impls backed by `dir`. Pulls the embedder /
/// memory HNSW / metadata out of the already-built `ExecutorContext`
/// so the test only has to pass one `ExecutorContext` value.
#[must_use]
pub fn ops_context_for_tests(
    executor: brain_planner::ExecutorContext,
    dir: &Path,
) -> crate::OpsContext {
    let embedder = executor.embedder.clone();
    let memory_index = executor.index.clone();
    // The resolver, not one store. Every row a retriever reads — a memory,
    // an entity, a relation, a statement — is written on behalf of one tenant
    // and lands in that tenant's database, so a retriever over
    // `stores.shared()` searches a file the write path never touched and
    // every lane comes back empty. Both the semantic and the graph lane
    // resolve their store per call from this resolver.
    let (lexical, semantic, graph) =
        retrievers_for_tests(dir, embedder, memory_index, executor.stores.clone());
    crate::OpsContext::new(executor, lexical, semantic, graph)
}

/// Drop-in shorthand for tests that don't keep a tempdir handle in
/// scope — leaks a fresh tempdir for the tantivy index so the test
/// process can pretend the storage doesn't exist. Use this only when
/// the test has no `TempDir` to thread through.
///
/// Production code never calls this — there's no `Path` argument, so
/// it can't accidentally pollute a real shard's directory.
#[must_use]
pub fn ops_context_for_tests_owning_tempdir(
    executor: brain_planner::ExecutorContext,
) -> crate::OpsContext {
    let tempdir = tempfile::tempdir().expect("tempdir for ops_context_for_tests_owning_tempdir");
    let ctx = ops_context_for_tests(executor, tempdir.path());
    // Test lifecycle: the tantivy `Index` keeps the underlying directory
    // pinned via its inner `Arc`. Leaking the `TempDir` lets the
    // directory survive until the test process exits, matching the
    // pre-pivot behavior where tantivy slots stayed `None` and there
    // was no directory to keep around.
    std::mem::forget(tempdir);
    ctx
}

/// A fixture rooted in one shard directory, with the two stores a test has to
/// tell apart.
///
/// `shard` holds what must never be split per tenant — the namespace name→id
/// registry above all. `tenant` holds the authenticated caller's rows, and is
/// the store every write in the fixture lands in. Seeding one and reading the
/// other is the single most expensive mistake available here: the row is
/// written, the read finds nothing, and the test reports an engine fault.
pub struct KeyedOpsFixture {
    pub ctx: crate::OpsContext,
    /// Shard-level state: the namespace registry, worker checkpoints.
    pub shard: SharedMetadataDb,
    /// The caller namespace's own database — where a write lands and where a
    /// fixture's own assertions must read.
    pub tenant: SharedMetadataDb,
}

/// The one namespace→store resolver a fixture may hold, keyed so that writes
/// land.
///
/// Two resolvers over one shard root each open the same per-namespace file and
/// redb refuses the second open, so the writer and the executor must share
/// **this** value rather than build one apiece. The keys are attached on the
/// chain from construction because [`NamespaceStores`] caches every database it
/// opens: a store opened keyless stays keyless and keeps refusing every entity
/// write and every space provisioning.
///
/// [`NamespaceStores`]: brain_planner::executor::context::NamespaceStores
#[must_use]
pub fn keyed_stores_for_tests(
    shard: SharedMetadataDb,
    shard_root: &Path,
) -> brain_planner::executor::context::NamespaceStores {
    brain_planner::executor::context::NamespaceStores::new(shard, shard_root.to_path_buf())
        .with_key_sources(Arc::new(
            brain_planner::executor::context::FixtureKeySources,
        ))
}

/// Build an `ExecutorContext` that resolves through `stores` — the same
/// resolver the writer was built over.
///
/// `ExecutorContext::new` derives a resolver of its own from the store's path,
/// which is the second open this replaces.
#[must_use]
pub fn executor_sharing_stores(
    embedder: Arc<dyn Dispatcher>,
    index: brain_index::SharedHnsw,
    stores: brain_planner::executor::context::NamespaceStores,
    writer: Arc<dyn brain_planner::WriterHandle>,
) -> brain_planner::ExecutorContext {
    let shard = stores.shared().clone();
    let mut executor = brain_planner::ExecutorContext::new(embedder, index, shard, writer);
    executor.stores = stores;
    executor
}

/// The store a write made on behalf of `namespace`, in the fixture's caller
/// space, lands in.
///
/// A fixture's own assertions read here. The shard store — `MetadataDb::open`'s
/// return value, the one a fixture builds first — holds the namespace registry
/// and nothing a tenant owns, so a row asserted against it is always absent and
/// the test reports the write path as broken.
#[must_use]
pub fn tenant_store_for(
    ctx: &crate::OpsContext,
    namespace: brain_core::NamespaceId,
) -> SharedMetadataDb {
    ctx.executor
        .stores
        .space(namespace, ctx.executor.caller_space)
        .expect("tenant_store_for: space store must open")
}

/// The store `name`'s writes land in, for a fixture that knows the namespace it
/// dispatched under by name rather than by id.
///
/// The name→id resolution is the registry's, so it reads the shard store; the
/// returned handle is the tenant's.
#[must_use]
pub fn tenant_store_named(ctx: &crate::OpsContext, name: &str) -> SharedMetadataDb {
    tenant_store_for(ctx, namespace_id_named(ctx, name))
}

/// The id the registry gave `name`. Panics when it was never interned.
#[must_use]
pub fn namespace_id_named(ctx: &crate::OpsContext, name: &str) -> brain_core::NamespaceId {
    let rtxn = ctx
        .executor
        .stores
        .shared()
        .read_txn()
        .expect("namespace_id_named: shard read txn");
    brain_metadata::namespace::namespace_lookup_by_name(&rtxn, name)
        .expect("namespace_id_named: registry read")
        .unwrap_or_else(|| panic!("namespace_id_named: namespace {name} was never interned"))
}

/// `name`'s `ns.meta`: its schema, space registry, legal holds and residency.
/// A space store holds none of these, so a fixture seeding or asserting a
/// declaration reads here.
#[must_use]
pub fn namespace_store_named(ctx: &crate::OpsContext, name: &str) -> SharedMetadataDb {
    ctx.executor
        .stores
        .namespace(namespace_id_named(ctx, name))
        .expect("namespace_store_named: ns.meta must open")
}

/// The store of space `space` in namespace `name`, for a fixture whose caller
/// acts in a space other than the shared context's own.
#[must_use]
pub fn space_store_named(
    ctx: &crate::OpsContext,
    name: &str,
    space: impl Into<[u8; 16]>,
) -> SharedMetadataDb {
    ctx.executor
        .stores
        .space(namespace_id_named(ctx, name), space)
        .expect("space_store_named: space store must open")
}

/// The store a [`crate::RequestCaller::for_tests`] write lands in.
#[must_use]
pub fn default_tenant_store(ctx: &crate::OpsContext) -> SharedMetadataDb {
    default_tenant(ctx).1
}

/// The namespace a [`crate::RequestCaller::for_tests`] write is owned by, and
/// the store it lands in.
///
/// That caller holds the default space, and dispatch leaves a default-space
/// caller's scope alone: the per-request context keeps the shared context's
/// own namespace, which is `SYSTEM`. Resolving the caller's namespace STRING
/// instead would intern a second namespace and open a store the write never
/// touched.
///
/// A fixture that writes a memory row by hand needs both halves: the row
/// carries its owning namespace and every read re-checks it
/// (`memory_in_caller_scope`), so a row stamped with another namespace is
/// walled out of its own caller's reads.
#[must_use]
pub fn default_tenant(ctx: &crate::OpsContext) -> (brain_core::NamespaceId, SharedMetadataDb) {
    let namespace = ctx.executor.caller_namespace;
    (namespace, tenant_store_for(ctx, namespace))
}

/// The store memory `id`'s row lives in, read from the id itself.
///
/// A `MemoryId` carries its namespace in its top 32 bits, so a fixture
/// asserting against a row it was handed needs no separate record of which
/// tenant wrote it.
#[must_use]
pub fn store_of_memory(ctx: &crate::OpsContext, id: brain_core::MemoryId) -> SharedMetadataDb {
    ctx.executor
        .stores
        .memory_store(id)
        .expect("store_of_memory: the memory's space store must open")
}

/// The writer and the executor over one keyed resolver, for a fixture that
/// already holds its own shard store and HNSW pair.
///
/// This is the whole of the fixture change most files need: it replaces a
/// `RealWriterHandle::for_tests` + `ExecutorContext::new` pair, each of which
/// built a resolver of its own — `for_tests` under a temp root of its own
/// making, so the write landed in a file the executor never opened.
#[must_use]
pub fn keyed_executor_for_tests(
    embedder: Arc<dyn Dispatcher>,
    index: brain_index::SharedHnsw,
    hnsw_writer: brain_index::Writer,
    shard: SharedMetadataDb,
    shard_root: &Path,
) -> brain_planner::ExecutorContext {
    let stores = keyed_stores_for_tests(shard, shard_root);
    let writer = Arc::new(crate::RealWriterHandle::new(stores.clone(), hnsw_writer));
    executor_sharing_stores(
        embedder,
        index,
        stores,
        writer as Arc<dyn brain_planner::WriterHandle>,
    )
}

/// The whole default fixture: one keyed shard root, one resolver shared by the
/// writer and the executor, real retrievers over the caller's own store.
///
/// A test that needs to configure the writer (an event bus, a WAL sink, a
/// question index) builds it from [`keyed_stores_for_tests`] and finishes with
/// [`executor_sharing_stores`] instead; everything else wants this.
#[must_use]
pub fn keyed_ops_context_for_tests(
    embedder: Arc<dyn Dispatcher>,
    shard_root: &Path,
) -> KeyedOpsFixture {
    let shard: SharedMetadataDb = Arc::new(
        MetadataDb::open(shard_root.join("metadata.redb"))
            .expect("keyed_ops_context_for_tests: shard store must open"),
    );
    let (index, hnsw_writer) = brain_index::SharedHnsw::new(brain_index::IndexParams::default_v1())
        .expect("keyed_ops_context_for_tests: SharedHnsw::new");
    let stores = keyed_stores_for_tests(shard.clone(), shard_root);
    let writer = Arc::new(crate::RealWriterHandle::new(stores.clone(), hnsw_writer));
    let executor = executor_sharing_stores(
        embedder,
        index,
        stores,
        writer as Arc<dyn brain_planner::WriterHandle>,
    );
    let tenant = executor
        .tenant_store()
        .expect("keyed_ops_context_for_tests: caller namespace store must open");
    let ctx = ops_context_for_tests(executor, shard_root);
    KeyedOpsFixture { ctx, shard, tenant }
}

#[cfg(target_os = "linux")]
mod linux {
    /// Run an async test body inside a fresh Glommio executor on a
    /// dedicated OS thread. Mirrors the `glommio_run` helper used
    /// across `brain-workers/tests/*`.
    ///
    /// Tests that drive any code which production runs on a shard
    /// (e.g. anything reached through `brain_ops::dispatch`, or any
    /// worker spawned via `glommio::spawn_local`) must use this so
    /// the runtime under test matches the runtime in production.
    pub fn run_in_glommio<F, Fut, T>(f: F) -> T
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: std::future::Future<Output = T> + 'static,
        T: Send + 'static,
    {
        glommio::LocalExecutorBuilder::default()
            .name("brain-ops-test")
            .spawn(move || async move { f().await })
            .expect("spawn glommio test executor")
            .join()
            .expect("test executor join")
    }
}

/// Intern two distinct namespaces in `db` and return their ids.
///
/// # Why this exists
///
/// Every worker test in this repo runs a single namespace, so a background
/// sweep that silently narrows to one tenant passes all of them. Once each
/// namespace has its own metadata store, a sweep written against one handle
/// instead of `NamespaceStores::sweep_targets()` stops processing every other
/// tenant's rows — and nothing fails.
///
/// A sweep test is therefore only meaningful if rows exist under **two**
/// namespaces and the assertion covers both. This seeds the namespaces; the
/// test seeds its own rows under each, because every worker sweeps a different
/// table and there is no useful generic row.
///
/// ```ignore
/// let (ns_a, ns_b) = two_namespaces(&db);
/// seed_my_rows(&db, ns_a);
/// seed_my_rows(&db, ns_b);
/// run_the_sweep();
/// assert_swept(ns_a);
/// assert_swept(ns_b);  // the half that catches a narrowed sweep
/// ```
#[must_use]
pub fn two_namespaces(db: &MetadataDb) -> (brain_core::NamespaceId, brain_core::NamespaceId) {
    let wtxn = db.write_txn().expect("two_namespaces: write txn");
    let a = brain_metadata::namespace::namespace_intern_or_get(&wtxn, "tenant-a", 1)
        .expect("intern tenant-a");
    let b = brain_metadata::namespace::namespace_intern_or_get(&wtxn, "tenant-b", 2)
        .expect("intern tenant-b");
    wtxn.commit().expect("two_namespaces: commit");
    assert_ne!(
        a, b,
        "two_namespaces must return distinct ids or a sweep test proves nothing"
    );
    (a, b)
}
