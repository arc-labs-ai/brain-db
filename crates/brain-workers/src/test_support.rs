//! One keyed shard root for a worker fixture.
//!
//! Every worker in this crate sweeps `NamespaceStores::sweep_targets()`, which
//! visits one store per `ns/<id>` directory under the shard root and never the
//! shard-level store. Two consequences decide whether a fixture's rows are
//! visible to the worker under test, and both are what this module exists to
//! get right once:
//!
//! - **One resolver.** The writer and the executor must share a single
//!   [`NamespaceStores`]. Each builds one of its own otherwise, and redb
//!   refuses a second open of the same per-namespace file — so the write lands
//!   in one resolver's store and every read reaches the other's.
//! - **Keys attached before the first open.** A keyless store refuses every
//!   entity write and every space provisioning. [`NamespaceStores`] caches the
//!   databases it opens, so a store opened keyless stays keyless: the key
//!   sources go on the chain from construction, never afterwards.
//!
//! Seed and assert against [`ShardFixture::tenant`] — the store the sweep
//! reaches. A row seeded into [`ShardFixture::shard`] is a row no worker in
//! this crate ever visits.
//!
//! The caller owns the shard root (a `tempfile::TempDir` in every current
//! fixture) and keeps it alive for the test's duration.

use std::path::Path;
use std::sync::Arc;

use brain_core::{bounds::MachineBounds, MemoryBudget};
use brain_embed::Dispatcher;
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::MetadataDb;
use brain_ops::RealWriterHandle;
use brain_planner::executor::context::{
    FixtureKeySources, NamespaceStorePartition, NamespaceStores,
};
use brain_planner::{ExecutorContext, SharedMetadataDb, WriterHandle};

/// The pieces a fixture needs before its writer exists, for a test that has to
/// configure the writer — an event bus, a WAL sink, a job channel, a metrics
/// handle.
///
/// Build the writer with `RealWriterHandle::new(stores.clone(), hnsw_writer)`
/// and finish with [`executor_over`], which is what keeps the single resolver.
pub struct ShardParts {
    /// The one resolver. The writer and the executor both go through this
    /// value; neither may build its own.
    pub stores: NamespaceStores,
    /// The read side of the memory HNSW.
    pub index: SharedHnsw,
    /// The write side, consumed by whichever writer the fixture builds.
    pub hnsw_writer: brain_index::Writer,
    /// Shard-level state: the namespace name→id registry, worker checkpoints.
    pub shard: SharedMetadataDb,
}

impl ShardParts {
    /// Size the resident store partition before opening or sharing any store.
    #[must_use]
    pub fn with_open_stores(mut self, capacity: usize) -> Self {
        let bounds = MachineBounds {
            open_namespace_stores_per_shard: capacity,
            ..MachineBounds::default()
        };
        self.stores = self.stores.with_admission(NamespaceStorePartition::new(
            MemoryBudget::from_sensed(None),
            &bounds,
        ));
        self
    }
}

/// Open a keyed shard root at `shard_root` and mint the HNSW pair.
///
/// # Panics
/// On a shard store that will not open or an HNSW that will not build — both a
/// bug in the fixture rather than a case under test.
#[must_use]
pub fn shard_parts(shard_root: &Path) -> ShardParts {
    let shard: SharedMetadataDb = Arc::new(
        MetadataDb::open(shard_root.join("metadata.redb")).expect("shard store must open"),
    );
    let (index, hnsw_writer) =
        SharedHnsw::new(IndexParams::default()).expect("SharedHnsw::new must succeed");
    // On the chain from `new`, before anything resolves a store.
    let stores = NamespaceStores::new(shard.clone(), shard_root.to_path_buf())
        .with_key_sources(Arc::new(FixtureKeySources));
    ShardParts {
        stores,
        index,
        hnsw_writer,
        shard,
    }
}

/// An executor resolving through `stores` — the same resolver the writer was
/// built over.
#[must_use]
pub fn executor_over(
    stores: &NamespaceStores,
    index: SharedHnsw,
    embedder: Arc<dyn Dispatcher>,
    writer: Arc<dyn WriterHandle>,
) -> ExecutorContext {
    ExecutorContext::new(embedder, index, stores.clone(), writer)
}

/// The store the authenticated caller's writes land in, and the one
/// `sweep_targets()` visits.
///
/// # Panics
/// On a namespace store that will not open.
#[must_use]
pub fn tenant_store(executor: &ExecutorContext) -> SharedMetadataDb {
    executor
        .tenant_store()
        .expect("caller namespace store must open")
}

/// The whole default fixture: one keyed shard root, one resolver shared by the
/// writer and the executor.
pub struct ShardFixture {
    pub executor: ExecutorContext,
    pub writer: Arc<RealWriterHandle>,
    pub index: SharedHnsw,
    /// Shard-level state: the namespace registry, worker checkpoints.
    pub shard: SharedMetadataDb,
    /// The caller namespace's own database — where a write lands, where a
    /// fixture seeds, and the only store a sweep reaches.
    pub tenant: SharedMetadataDb,
}

/// A key source admitting exactly `subjects`, under the same name-tag key
/// [`brain_metadata::tables::entity_mention::fixture_entity_keys`] uses.
///
/// The default fixture admits one subject, which is enough for a test that
/// only needs a mention to be writable. A test about WHOSE mention a row is
/// needs two, so that one subject's erasure can be shown to reach its own
/// mentions and not the other's.
struct SubjectsKeySource(Vec<brain_metadata::tables::entity_mention::SubjectId>);

impl brain_planner::executor::context::NamespaceKeySources for SubjectsKeySource {
    fn key_sources(
        &self,
        _namespace: &brain_storage::NamespacePaths,
    ) -> Result<
        brain_planner::executor::context::NamespaceKeys,
        brain_planner::executor::context::NamespaceKeyError,
    > {
        use brain_metadata::tables::entity_mention::{InMemoryEntityKeys, KEY_LEN};
        let mut keys = InMemoryEntityKeys::new([0x5A; KEY_LEN]);
        for s in &self.0 {
            // A per-subject data key derived from the id, so two subjects
            // never share one and a mention sealed for one does not open for
            // the other.
            let mut dk = [0u8; KEY_LEN];
            dk[..16].copy_from_slice(&s.to_bytes());
            keys.admit_subject(*s, dk);
        }
        Ok(brain_planner::executor::context::NamespaceKeys {
            entity: Arc::new(keys),
            space: Arc::new(brain_metadata::registry::keys::InMemorySpaceKeys::new()),
        })
    }
}

/// [`shard_parts`] whose key source admits each of `subjects` and nothing
/// else.
///
/// # Panics
/// On a shard store that will not open or an HNSW that will not build.
#[must_use]
pub fn shard_parts_admitting(
    shard_root: &Path,
    subjects: &[brain_metadata::tables::entity_mention::SubjectId],
) -> ShardParts {
    let shard: SharedMetadataDb = Arc::new(
        MetadataDb::open(shard_root.join("metadata.redb")).expect("shard store must open"),
    );
    let (index, hnsw_writer) =
        SharedHnsw::new(IndexParams::default()).expect("SharedHnsw::new must succeed");
    let stores = NamespaceStores::new(shard.clone(), shard_root.to_path_buf())
        .with_key_sources(Arc::new(SubjectsKeySource(subjects.to_vec())));
    ShardParts {
        stores,
        index,
        hnsw_writer,
        shard,
    }
}

/// [`shard_fixture`] whose key source admits each of `subjects`.
#[must_use]
pub fn shard_fixture_admitting(
    shard_root: &Path,
    embedder: Arc<dyn Dispatcher>,
    subjects: &[brain_metadata::tables::entity_mention::SubjectId],
) -> ShardFixture {
    let ShardParts {
        stores,
        index,
        hnsw_writer,
        shard,
    } = shard_parts_admitting(shard_root, subjects);
    let writer = Arc::new(RealWriterHandle::new(stores.clone(), hnsw_writer));
    let executor = executor_over(
        &stores,
        index.clone(),
        embedder,
        writer.clone() as Arc<dyn WriterHandle>,
    );
    let tenant = tenant_store(&executor);
    ShardFixture {
        executor,
        writer,
        index,
        shard,
        tenant,
    }
}

/// One call for the common case: a default writer, nothing to configure.
///
/// A fixture that must configure the writer uses [`shard_parts`] and
/// [`executor_over`] instead.
#[must_use]
pub fn shard_fixture(shard_root: &Path, embedder: Arc<dyn Dispatcher>) -> ShardFixture {
    fixture_from_parts(shard_parts(shard_root), embedder)
}

/// Build a fixture with room for the caller store and other resident stores.
#[must_use]
pub fn shard_fixture_with_open_stores(
    shard_root: &Path,
    embedder: Arc<dyn Dispatcher>,
    capacity: usize,
) -> ShardFixture {
    fixture_from_parts(shard_parts(shard_root).with_open_stores(capacity), embedder)
}

fn fixture_from_parts(parts: ShardParts, embedder: Arc<dyn Dispatcher>) -> ShardFixture {
    let ShardParts {
        stores,
        index,
        hnsw_writer,
        shard,
    } = parts;
    let writer = Arc::new(RealWriterHandle::new(stores.clone(), hnsw_writer));
    let executor = executor_over(
        &stores,
        index.clone(),
        embedder,
        writer.clone() as Arc<dyn WriterHandle>,
    );
    let tenant = tenant_store(&executor);
    ShardFixture {
        executor,
        writer,
        index,
        shard,
        tenant,
    }
}
