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

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use brain_crypto::sealed::{DerivedLexicalFile, DerivedLexicalRecord, DerivedLexicalScope};
use brain_crypto::SealedSecret;
use brain_embed::Dispatcher;
use brain_index::{
    GraphRetriever, LexicalCipher, LexicalCipherError, LexicalFileRecord,
    LexicalGenerationIdentity, LexicalOpenError, LexicalRecordKind, LexicalRetriever, LexicalScope,
    SemanticRetriever, SharedHnsw, SpaceAddress, TantivyLexicalRetriever,
};
use brain_metadata::{GenerationLexicalKey, GenerationReadKeys, MetadataDb};
use brain_planner::executor::{context::NamespaceStores, ResidentSpaceRead};
use brain_planner::SharedMetadataDb;
use brain_protocol::envelope::response::ResponseBody;

use crate::index::text_indexer::{
    lexical_indexes, rebuild_memory_text, RebuildSnapshot, ShardLexicalDirs, ShardLexicalKeys,
    ShardLexicalLayout,
};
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

/// Commit a fixture's graph rows and their retained images at one scoped
/// position, sealing statement images under the store's entity keys, or the
/// fixture keys for a store holding none.
#[cfg(test)]
pub fn publish_graph_fixture<T>(
    db: &MetadataDb,
    scope: brain_metadata::RowScope,
    position: u64,
    apply: impl FnOnce(&brain_metadata::StatementWriteTransaction) -> T,
) -> T {
    let fixture = brain_metadata::tables::entity_mention::fixture_entity_keys();
    let held = db.entity_keys(scope).ok();
    let keys: &dyn brain_metadata::SubjectDataKeys = match held.as_deref() {
        Some(keys) => keys,
        None => &fixture,
    };
    let txn = db.statement_write_txn().expect("fixture graph transaction");
    let result = txn
        .with_graph_versions(scope, std::convert::identity, |txn| Ok(apply(txn)))
        .expect("fixture graph edits");
    txn.stage_statement_publication(
        scope,
        brain_storage::wal::Lsn(position),
        0,
        position,
        Some(keys),
    )
    .expect("fixture graph publication");
    txn.commit().expect("commit fixture graph");
    result
}

/// Open a fixture's lexical indexes through its admitted generation keys.
#[must_use]
pub fn tantivy_for_tests(dirs: Arc<ShardLexicalDirs>) -> Arc<dyn LexicalRetriever> {
    Arc::new(TantivyLexicalRetriever::new(lexical_indexes(dirs)))
}

/// Build a keyed lexical factory for the generations published by a fixture.
#[must_use]
pub fn lexical_dirs_for_tests(
    catalog: Arc<brain_storage::NamespaceCatalog>,
    generations: impl IntoIterator<Item = (brain_core::NamespaceId, Arc<GenerationReadKeys>)>,
) -> Arc<ShardLexicalDirs> {
    let mut admitted = HashMap::new();
    for (namespace, keys) in generations {
        let identity = keys.identity();
        let space = SpaceAddress::new(namespace, identity.space());
        let physical = LexicalGenerationIdentity::new(
            *identity.namespace().as_bytes(),
            *identity.space().0.as_bytes(),
            *identity.generation().as_bytes(),
        )
        .expect("published fixture lexical identity");
        assert!(admitted.insert(space, (physical, keys)).is_none());
    }
    Arc::new(ShardLexicalDirs::new(
        ShardLexicalLayout::new(catalog),
        Arc::new(FixtureLexicalKeys(admitted)),
    ))
}

/// Rebuild a fixture's memory index from its admitted records and return a fresh reader.
#[must_use]
pub fn reindex_memory_lexical_for_tests(
    dirs: Arc<ShardLexicalDirs>,
    read: &ResidentSpaceRead,
    keys: &GenerationReadKeys,
) -> Arc<dyn LexicalRetriever> {
    let indexes = lexical_indexes(dirs);
    read.with_scoped_snapshot(
        |error| panic!("fixture records snapshot: {error}"),
        |txn, scope| {
            let source = RebuildSnapshot::new(read.identity(), scope, txn, keys)?;
            rebuild_memory_text(indexes.dirs().as_ref(), indexes.writers(), &source)
        },
    )
    .expect("fixture memory lexical rebuild");
    Arc::new(TantivyLexicalRetriever::new(indexes))
}

/// Create generation custody for a fixture that writes lexical records directly.
pub fn lexical_generation_for_tests(
    catalog: &brain_storage::NamespaceCatalog,
    space: SpaceAddress,
) -> Arc<GenerationReadKeys> {
    use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
    use brain_metadata::GenerationRootKeys;
    use std::num::NonZeroUsize;

    let paths = catalog
        .lookup(space.namespace())
        .expect("fixture namespace");
    let identity = brain_storage::SpaceIdentity::new(
        paths.uuid(),
        space.space(),
        brain_core::SpaceId::new().0,
    )
    .expect("fixture generation");
    let ring = Arc::new(KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap());
    let signer = LogSigner::generate().unwrap();
    let dir = catalog
        .shard_root()
        .join(format!("fixture-custody-{}", identity.generation()));
    let mut custody =
        GenerationKeystore::create(&dir, Arc::new(MemoryReplica::new()), signer.verifier())
            .unwrap();
    let mut roots = GenerationRootKeys::new(identity, &mut custody, &ring).unwrap();
    let binding = roots.mint_root().unwrap().binding();
    roots.admit_payload_key(binding, None).unwrap();
    roots
        .admit_payload_key(
            binding,
            Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        )
        .unwrap();
    Arc::new(
        GenerationReadKeys::open(
            identity,
            binding,
            ring,
            Arc::new(custody),
            NonZeroUsize::MIN,
        )
        .unwrap(),
    )
}

/// Admit fixture lexical addresses with distinct generation keys.
pub fn lexical_addresses_for_tests(
    catalog: Arc<brain_storage::NamespaceCatalog>,
    addresses: impl IntoIterator<Item = SpaceAddress>,
) -> Arc<ShardLexicalDirs> {
    let generations = addresses
        .into_iter()
        .map(|space| {
            (
                space.namespace(),
                lexical_generation_for_tests(&catalog, space),
            )
        })
        .collect::<Vec<_>>();
    lexical_dirs_for_tests(catalog, generations)
}

#[derive(Debug)]
struct FixtureLexicalKeys(
    HashMap<SpaceAddress, (LexicalGenerationIdentity, Arc<GenerationReadKeys>)>,
);

impl ShardLexicalKeys for FixtureLexicalKeys {
    fn generation(
        &self,
        space: SpaceAddress,
    ) -> Result<Option<LexicalGenerationIdentity>, LexicalOpenError> {
        Ok(self.0.get(&space).map(|(identity, _)| *identity))
    }

    fn cipher(
        &self,
        space: SpaceAddress,
        identity: LexicalGenerationIdentity,
        scope: LexicalScope,
    ) -> Result<Arc<dyn LexicalCipher>, LexicalOpenError> {
        let error = |source| LexicalOpenError::Key {
            space,
            scope,
            source,
        };
        let (admitted, keys) = self
            .0
            .get(&space)
            .ok_or_else(|| error(LexicalCipherError::Unavailable))?;
        if *admitted != identity {
            return Err(error(LexicalCipherError::ScopeMismatch));
        }
        let key = keys
            .lexical_key()
            .map_err(|_| error(LexicalCipherError::Unavailable))?;
        Ok(Arc::new(FixtureLexicalCipher {
            identity,
            scope,
            key,
        }))
    }
}

struct FixtureLexicalCipher {
    identity: LexicalGenerationIdentity,
    scope: LexicalScope,
    key: GenerationLexicalKey,
}

impl FixtureLexicalCipher {
    fn binding<'a>(
        &self,
        record: &'a LexicalFileRecord<'_>,
    ) -> Result<(DerivedLexicalFile<'a>, DerivedLexicalRecord), LexicalCipherError> {
        let binding = record.binding();
        binding.check_scope(self.identity, self.scope)?;
        let scope = match self.scope {
            LexicalScope::MemoryText => DerivedLexicalScope::MemoryText,
            LexicalScope::StatementText => DerivedLexicalScope::StatementText,
        };
        let file = DerivedLexicalFile::new(
            binding.format_version(),
            scope,
            binding.filename_bytes(),
            binding.file_id(),
        );
        let record = match record.kind() {
            LexicalRecordKind::Header => DerivedLexicalRecord::Header,
            LexicalRecordKind::Chunk {
                index,
                plaintext_len,
            } => DerivedLexicalRecord::Chunk {
                index,
                plaintext_len,
            },
            LexicalRecordKind::Eof {
                total_plaintext_len,
                chunk_count,
            } => DerivedLexicalRecord::Eof {
                total_plaintext_len,
                chunk_count,
            },
        };
        Ok((file, record))
    }
}

impl LexicalCipher for FixtureLexicalCipher {
    fn identity(&self) -> LexicalGenerationIdentity {
        self.identity
    }

    fn scope(&self) -> LexicalScope {
        self.scope
    }

    fn new_file_id(&self) -> Result<[u8; 16], LexicalCipherError> {
        self.key
            .new_file_id()
            .map_err(|_| LexicalCipherError::SealFailed)
    }

    fn seal(
        &self,
        record: &LexicalFileRecord<'_>,
        plaintext: &[u8],
    ) -> Result<Vec<u8>, LexicalCipherError> {
        let (file, record) = self.binding(record)?;
        let sealed = self
            .key
            .seal_lexical(file, record, plaintext)
            .map_err(|_| LexicalCipherError::SealFailed)?;
        let mut bytes = Vec::with_capacity(16 + sealed.ciphertext.len());
        bytes.extend_from_slice(&sealed.kek_id.to_be_bytes());
        bytes.extend_from_slice(&sealed.nonce);
        bytes.extend_from_slice(&sealed.ciphertext);
        Ok(bytes)
    }

    fn open(
        &self,
        record: &LexicalFileRecord<'_>,
        sealed: &[u8],
    ) -> Result<Vec<u8>, LexicalCipherError> {
        let (file, record) = self.binding(record)?;
        if sealed.len() < self.sealed_overhead() {
            return Err(LexicalCipherError::MalformedEnvelope);
        }
        let malformed = |_| LexicalCipherError::MalformedEnvelope;
        let (kek_id, rest) = sealed.split_at(4);
        let (nonce, ciphertext) = rest.split_at(12);
        self.key
            .open_lexical(
                file,
                record,
                &SealedSecret {
                    kek_id: u32::from_be_bytes(kek_id.try_into().map_err(malformed)?),
                    nonce: nonce.try_into().map_err(malformed)?,
                    ciphertext: ciphertext.to_vec(),
                },
            )
            .map(|mut plaintext| std::mem::take(&mut *plaintext))
            .map_err(|_| LexicalCipherError::AuthenticationFailed)
    }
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
    use crate::index::semantic_retriever::BrainSemanticRetriever;

    Arc::new(BrainSemanticRetriever::new(
        embedder,
        memory_index,
        None,
        stores,
    ))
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
    embedder: Arc<dyn Dispatcher>,
    memory_index: SharedHnsw,
    stores: NamespaceStores,
) -> (
    Arc<dyn LexicalRetriever>,
    Arc<dyn SemanticRetriever>,
    Arc<dyn GraphRetriever>,
) {
    (
        tantivy_for_tests(lexical_dirs_for_tests(stores.catalog().clone(), [])),
        semantic_for_tests(embedder, memory_index, stores.clone()),
        graph_for_tests(stores),
    )
}

/// One-shot helper: build a default `OpsContext` whose three retriever
/// slots are wired to the executor's namespace stores. Pulls the embedder /
/// memory HNSW / metadata out of the already-built `ExecutorContext`
/// so the test only has to pass one `ExecutorContext` value.
#[must_use]
pub fn ops_context_for_tests(
    executor: brain_planner::ExecutorContext,
    _dir: &Path,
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
        retrievers_for_tests(embedder, memory_index, executor.stores.clone());
    let executor = executor.with_semantic_retriever(semantic.clone());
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
#[must_use]
pub fn executor_sharing_stores(
    embedder: Arc<dyn Dispatcher>,
    index: brain_index::SharedHnsw,
    stores: brain_planner::executor::context::NamespaceStores,
    writer: Arc<dyn brain_planner::WriterHandle>,
) -> brain_planner::ExecutorContext {
    brain_planner::ExecutorContext::new(embedder, index, stores, writer)
}

/// The store a write made on behalf of `namespace` lands in.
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
        .get(namespace)
        .expect("tenant_store_for: namespace store must open")
}

/// The store `name`'s writes land in, for a fixture that knows the namespace it
/// dispatched under by name rather than by id.
///
/// The name→id resolution is the registry's, so it reads the shard store; the
/// returned handle is the tenant's.
#[must_use]
pub fn tenant_store_named(ctx: &crate::OpsContext, name: &str) -> SharedMetadataDb {
    let rtxn = ctx
        .executor
        .stores
        .shared()
        .read_txn()
        .expect("tenant_store_named: shard read txn");
    let id = brain_metadata::namespace::namespace_lookup_by_name(&rtxn, name)
        .expect("tenant_store_named: registry read")
        .unwrap_or_else(|| panic!("tenant_store_named: namespace {name} was never interned"));
    drop(rtxn);
    tenant_store_for(ctx, id)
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
    tenant_store_for(ctx, id.namespace())
}

/// Builds a test executor whose writer shares its keyed namespace stores.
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
    let (index, hnsw_writer) = brain_index::SharedHnsw::new(brain_index::IndexParams::default())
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
