//! One keyed shard root for a worker fixture.
//!
//! Namespace-wide workers sweep `NamespaceStores::sweep_targets()`, which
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
//! For namespace-wide workers, seed and assert against [`ShardFixture::tenant`] — the store the sweep
//! reaches. A row seeded into [`ShardFixture::shard`] is a row no worker in
//! the namespace sweep visits. Exact-space workers use active placements
//! and their records files.
//!
//! The caller owns the shard root (a `tempfile::TempDir` in every current
//! fixture) and keeps it alive for the test's duration.

use std::path::Path;
use std::sync::Arc;

#[cfg(test)]
use brain_core::NamespaceId;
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

/// Provision active placements using the caller's test-only crypto dependencies.
#[macro_export]
macro_rules! provision_placements {
    ($root:expr, $stores:expr, $ids:expr) => {{
        use std::num::{NonZeroU64, NonZeroUsize};

        use brain_core::SpaceId;
        use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
        use brain_metadata::{
            SpacePlacements, SpaceProvisionOutcome, SpacePublicationContinuation,
            StagedSpaceRegistration,
        };

        let root = $root;
        let stores = $stores;
        let namespace = stores.admit_namespace("idle-history").unwrap();
        let catalog = stores.catalog();
        let paths = catalog.lookup(namespace).unwrap();
        let control = stores.get(namespace).unwrap();
        SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
            .unwrap()
            .initialize()
            .unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let signer = LogSigner::generate().unwrap();
        let mut custody = GenerationKeystore::create(
            &root.join("history-custody"),
            Arc::new(MemoryReplica::new()),
            signer.verifier(),
        )
        .unwrap();
        let cache = NonZeroUsize::new(1024 * 1024).unwrap();
        let mut publication = SpacePublicationContinuation::new(
            &control,
            catalog,
            namespace,
            &mut custody,
            &ring,
            cache,
            NonZeroU64::MIN,
        )
        .unwrap();
        for id in $ids {
            let registration = StagedSpaceRegistration::new(
                paths.uuid(),
                SpaceId::from([id; 16]),
                [id; 16],
                1,
                "history".into(),
                None,
            )
            .unwrap();
            assert!(matches!(
                publication.provision_first(registration).unwrap(),
                SpaceProvisionOutcome::Published(_)
            ));
        }
        namespace
    }};
}

pub use crate::provision_placements;

#[cfg(test)]
pub fn provision_placements(
    root: &Path,
    stores: &NamespaceStores,
    ids: impl IntoIterator<Item = u8>,
) -> NamespaceId {
    provision_placements!(root, stores, ids)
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
/// `sweep_targets()` visits, with
/// [`brain_metadata::test_support::FIXTURE_ENTITY_TYPES`] declared in the
/// caller's namespace for the entities a fixture seeds.
///
/// # Panics
/// On a namespace store that will not open.
#[must_use]
pub fn tenant_store(executor: &ExecutorContext) -> SharedMetadataDb {
    let store = executor
        .tenant_store()
        .expect("caller namespace store must open");
    brain_metadata::test_support::declare_fixture_entity_types(
        store.db(),
        executor.caller_namespace.raw(),
    );
    store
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
            entity: Arc::new(brain_metadata::EveryScopeEntityKeys::new(Arc::new(keys))),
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

/// A worker clock whose every monotonic reading is `step` later than the one before, at one
/// fixed Unix instant.
#[cfg(test)]
pub struct SteppingClock {
    start: std::time::Instant,
    step: std::time::Duration,
    readings: std::cell::Cell<u32>,
    unix_nanos: u64,
}

#[cfg(test)]
impl SteppingClock {
    pub fn new(step: std::time::Duration, unix_nanos: u64) -> std::rc::Rc<Self> {
        std::rc::Rc::new(Self {
            start: std::time::Instant::now(),
            step,
            readings: std::cell::Cell::new(0),
            unix_nanos,
        })
    }
}

#[cfg(test)]
impl crate::WorkerClock for SteppingClock {
    fn unix_nanos(&self) -> u64 {
        self.unix_nanos
    }

    fn monotonic_now(&self) -> std::time::Instant {
        let reading = self.readings.get();
        self.readings.set(reading + 1);
        self.start + self.step * reading
    }
}
