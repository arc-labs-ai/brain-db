//! `MetadataDb` — the public composition layer over the main metadata
//! database's tables in `crate::tables`.
//!
//! ## Surface
//!
//! - [`MetadataDb::open`] — opens or creates the redb file and materializes the metadata tables.
//! - [`MetadataDb::read_txn`] — `&self`; many can coexist (redb MVCC).
//! - [`MetadataDb::write_txn`] — `&self`; redb itself serialises writes
//!   per database. The single-writer-per-shard discipline lives at the
//!   shard's writer task, not in the borrow checker — Brain wraps
//!   `MetadataDb` in `Arc` so readers and the writer task share one
//!   handle without a mutex blocking reads against reads.
//! - [`MetadataDb::path`], [`MetadataDb::db`] — diagnostics and an
//!   escape hatch for operations the wrapper doesn't surface.
//!
//! ## What does NOT live here
//!
//! - **`impl MetadataSink for MetadataDb`** — lives in `recovery/`.
//! - **Typed convenience methods** (`db.get_memory(&id)` etc.) —
//!   deliberately omitted. Callers open multiple tables inside one
//!   write transaction; wrapping each row type in a dedicated method
//!   would (a) duplicate redb's API, (b) break batching, (c) hide
//!   transaction granularity from the caller. Callers
//!   `use brain_metadata::tables::memory::MEMORIES_TABLE;` and open
//!   whatever they need.
//! - **Cached table handles** — profile-driven; not done yet.
//! - **Write-transaction timeout** — writer-task concern; `MetadataDb`
//!   doesn't auto-abort.

use std::fs::OpenOptions;
use std::num::NonZeroUsize;
use std::ops::Bound;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use brain_core::{CacheGrant, CacheRefusal, MemoryId, SessionId};
use redb::backends::FileBackend;
use redb::{
    BackendError, Database, ReadTransaction, ReadableDatabase, StorageBackend, TransactionError,
    WriteTransaction,
};

use crate::cascade::ForgetGrace;
use crate::checkpoint_durability::{
    CheckpointDurability, CommitMode, DeferredStore, DurabilityMark,
};
use crate::checkpoint_progress::{CheckpointProgress, CheckpointState};
use crate::entity::ops::EntityOpError;
use crate::registry::keys::{RefuseSpaceKeys, SpaceKeys};
use crate::space_session_index::SessionIndexRead;
use crate::system_schema::{seed_system_schema, SystemSchemaError};
use crate::tables::checkpoint::max_durable_lsn;
#[cfg(test)]
use crate::tables::checkpoint::CHECKPOINTS_TABLE;
use crate::tables::entity_mention::{
    EntityKeySource, EntityKeys, EveryScopeEntityKeys, MentionKeyError, SpaceEntityKeys,
};
use crate::tables::scope::RowScope;
use crate::HistoryRetention;

impl Default for HistoryRetention {
    fn default() -> Self {
        Self::DEFAULT
    }
}

#[cfg(target_os = "linux")]
#[path = "space_records.rs"]
mod space_records;
#[cfg(target_os = "linux")]
pub use space_records::OWNER_TABLE as SPACE_RECORDS_OWNER_TABLE;

#[cfg(target_os = "linux")]
#[path = "space_registration.rs"]
mod space_registration;

#[cfg(target_os = "linux")]
#[path = "space_provisioning.rs"]
mod space_provisioning;

#[cfg(target_os = "linux")]
pub use space_provisioning::{
    ActiveSpaceProvision, ActiveSpaceRequest, SpaceProvisionOutcome, SpacePublicationContinuation,
    SpacePublicationError,
};

#[cfg(target_os = "linux")]
pub use space_records::{
    AnalyzerFingerprint, LexicalAnalyzer, LexicalIndexing, PublishedSpaceRecords, SpaceRecordsError,
};
#[cfg(target_os = "linux")]
pub use space_registration::{
    verify_staged_registration, SpaceCreateReceipt, SpaceRegistrationError, StagedGeneration,
    StagedSpaceRegistration, VerifiedStagedRegistration,
};

/// A storage fault that requires reopening the metadata database.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MetadataReopenCause {
    #[error("redb reported a previous I/O failure")]
    PreviousIo,
    #[error("redb reported a closed database")]
    DatabaseClosed,
}

/// Public type wrapping the redb metadata file.
///
/// Designed to be shared via `Arc<MetadataDb>` across a shard's reader
/// paths and its single writer task. Reads (`read_txn`) and writes
/// (`write_txn`) both take `&self` because redb itself coordinates
/// MVCC reads and per-database write serialisation; wrapping the
/// handle in a mutex would only block readers against readers without
/// adding any actual safety. The single-writer-per-shard invariant is
/// enforced architecturally — one dedicated writer task per shard
/// drives `write_txn` — not by the borrow checker.
pub struct MetadataDb {
    db: Arc<Database>,
    forget_grace: ForgetGrace,
    history_retention: HistoryRetention,
    lifecycle: Option<StoreLifecycle>,
    statement_maintainers: Option<Arc<crate::StatementMaintainers>>,
    path: PathBuf,
    namespace_write_fault: std::sync::OnceLock<MetadataReopenCause>,

    /// The recovery target and the checkpoints still awaiting their
    /// `CheckpointEnd`. The recovery target is loaded at
    /// [`MetadataDb::open`] from the `checkpoints` table and advanced on
    /// `CheckpointEnd`.
    checkpoints: CheckpointProgress,
    checkpoint_durability: Arc<CheckpointDurability>,
    commit_mode: CommitMode,

    /// The key source the entity graph reads, one key tree per space: the
    /// MAC key a space's name tags are computed under, and the per-subject
    /// data keys its mentions are sealed under.
    ///
    /// Injected rather than derived, and `None` until it is. Key
    /// material never lives in the space directory, so an open cannot
    /// find it there — and nothing may invent one, because a name tag is
    /// only an index key for as long as every write in the space
    /// computes the same one. An entity operation that needs a name
    /// while this is `None` refuses rather than guessing.
    entity_keys: Option<Arc<dyn EntityKeySource>>,

    /// The space-key half of the key tree: what mints a space's key when
    /// the space comes into being and destroys it first on a purge.
    ///
    /// Injected rather than derived, and `None` until it is — in which
    /// case [`MetadataDb::space_keys`] answers
    /// [`RefuseSpaceKeys`], so **no space is provisioned and no write
    /// lands**. That is the fail-closed state a store with no key
    /// material is in, stated as a refusal at the moment a space would
    /// be created rather than as a surprise at the first entity write.
    space_keys: Option<Arc<dyn SpaceKeys + Send + Sync>>,

    /// The retrieval aids that belong to this store, in their own file
    /// ([`crate::aids`]).
    ///
    /// `None` is a COLD CACHE, not a missing dependency: an aid read finds
    /// nothing, an aid write is dropped, and every answer is unchanged
    /// because no answer depends on an aid existing (§4a). Attached by
    /// whoever opened the store, because the cache is a sibling file and the
    /// opener is the one that knows the directory.
    aids: Option<Arc<crate::AidsCache>>,
}

/// The key source a store with no keystore attached uses: every mint is
/// refused, so no space exists to write into.
static REFUSE_SPACE_KEYS: RefuseSpaceKeys = RefuseSpaceKeys;

/// Prints shape only — a key source has no `Debug`, and one that did
/// would put key material in any log line that formats the handle.
impl std::fmt::Debug for MetadataDb {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MetadataDb")
            .field("path", &self.path)
            .field("entity_keys", &self.entity_keys.is_some())
            .field("space_keys", &self.space_keys.is_some())
            .field("aids", &self.aids.is_some())
            .finish()
    }
}

/// Receives lease transitions and the final backend close outcome.
pub trait StoreObserver: Send + Sync {
    fn on_active(&self);
    fn on_quiet(&self);
    fn on_released(&self);
    /// Retains the failed backend's grant for the owning registry lifetime.
    fn on_close_failed(&self, grant: CacheGrant, cause: &'static str);
}

struct LeaseState {
    observer: Box<dyn StoreObserver>,
    live: AtomicUsize,
    fail_close: AtomicBool,
    #[cfg(test)]
    fail_sync: AtomicBool,
}

/// Lease accounting for one budgeted backend. Concurrent callbacks can
/// overlap. An observer updating an eviction index can consult
/// [`Self::is_active`] while updating that index.
#[derive(Clone)]
pub struct StoreLifecycle(Arc<LeaseState>);

impl StoreLifecycle {
    pub fn new(observer: impl StoreObserver + 'static) -> Self {
        Self(Arc::new(LeaseState {
            observer: Box::new(observer),
            live: AtomicUsize::new(0),
            fail_close: AtomicBool::new(false),
            #[cfg(test)]
            fail_sync: AtomicBool::new(false),
        }))
    }

    #[doc(hidden)]
    pub fn inject_close_failure(&self) {
        self.0.fail_close.store(true, Ordering::Release);
    }

    #[must_use]
    pub fn is_active(&self) -> bool {
        self.0.live.load(Ordering::Acquire) != 0
    }

    #[must_use]
    pub fn lease(&self) -> StoreLease {
        let lease = StoreLease {
            lifecycle: self.clone(),
        };
        if self.0.live.fetch_add(1, Ordering::AcqRel) == 0 {
            self.0.observer.on_active();
        }
        lease
    }
}

/// Keeps the store active until the lease is dropped.
pub struct StoreLease {
    lifecycle: StoreLifecycle,
}

impl Drop for StoreLease {
    fn drop(&mut self) {
        if self.lifecycle.0.live.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.lifecycle.0.observer.on_quiet();
        }
    }
}

/// A read snapshot. On a budgeted store the transaction drops before the
/// lease, and the lease drops before the retained database handle.
///
/// redb 5.0.1 (`src/db.rs:888-918`) closes reads when the database drops,
/// returning `StorageError::DatabaseClosed`. A budgeted read keeps the
/// database alive and takes a lease to exclude it from eviction. Writes take
/// no lease. redb defers their database close until they end, and the backend
/// keeps the grant until it can signal release.
#[derive(Debug)]
pub struct StoreRead {
    txn: ReadTransaction,
    _retained: Option<ReadRetention>,
}

struct ReadRetention {
    _lease: Option<StoreLease>,
    _db: Arc<Database>,
    _deferred: Option<Arc<DeferredStore>>,
}

impl std::fmt::Debug for ReadRetention {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReadRetention").finish_non_exhaustive()
    }
}

impl StoreRead {
    #[doc(hidden)]
    pub fn begin(
        db: &Arc<Database>,
        lifecycle: Option<&StoreLifecycle>,
    ) -> Result<Self, TransactionError> {
        Self::begin_retained(db, lifecycle, None)
    }

    fn begin_retained(
        db: &Arc<Database>,
        lifecycle: Option<&StoreLifecycle>,
        deferred: Option<&Arc<DeferredStore>>,
    ) -> Result<Self, TransactionError> {
        let retained = (lifecycle.is_some() || deferred.is_some()).then(|| ReadRetention {
            _lease: lifecycle.map(StoreLifecycle::lease),
            _db: Arc::clone(db),
            _deferred: deferred.cloned(),
        });
        Ok(Self {
            txn: db.begin_read()?,
            _retained: retained,
        })
    }
}

impl std::ops::Deref for StoreRead {
    type Target = ReadTransaction;

    fn deref(&self) -> &Self::Target {
        &self.txn
    }
}

impl SessionIndexRead for StoreRead {
    fn session_memories_first_n(
        &self,
        session: SessionId,
        limit: usize,
    ) -> Result<Vec<MemoryId>, redb::Error> {
        self.txn.session_memories_first_n(session, limit)
    }
}

/// Keeps the grant available for the duration of an open, including any
/// cold-cache replacement, and transfers its lifetime to the live backend.
#[doc(hidden)]
pub struct BudgetedOpen(Arc<StoreCharge>);

struct StoreCharge {
    grant: Option<CacheGrant>,
    lifecycle: StoreLifecycle,
    published: AtomicBool,
    close_failure: OnceLock<&'static str>,
}

impl Drop for StoreCharge {
    fn drop(&mut self) {
        if *self.published.get_mut() {
            let grant = self.grant.take().expect("live store owns its grant");
            let observer = &self.lifecycle.0.observer;
            if let Some(&cause) = self.close_failure.get() {
                observer.on_close_failed(grant, cause);
            } else {
                drop(grant);
                observer.on_released();
            }
        }
    }
}

impl BudgetedOpen {
    pub fn new(grant: CacheGrant, lifecycle: StoreLifecycle) -> Self {
        Self(Arc::new(StoreCharge {
            grant: Some(grant),
            lifecycle,
            published: AtomicBool::new(false),
            close_failure: OnceLock::new(),
        }))
    }

    pub fn open(
        &self,
        path: &Path,
        cache_bytes: usize,
        create: bool,
    ) -> Result<Database, redb::DatabaseError> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(create)
            .truncate(false)
            .open(path)?;
        Database::builder()
            .set_cache_size(cache_bytes)
            .create_with_backend(self.backend(FileBackend::new(file)))
    }

    fn backend(&self, file: FileBackend) -> BudgetedFile {
        BudgetedFile {
            file,
            charge: Arc::clone(&self.0),
        }
    }

    #[must_use]
    pub fn publish(self) -> StoreLifecycle {
        self.0.published.store(true, Ordering::Release);
        self.0.lifecycle.clone()
    }
}

/// A published backend returns its grant only after a successful close.
struct BudgetedFile {
    file: FileBackend,
    charge: Arc<StoreCharge>,
}

impl std::fmt::Debug for BudgetedFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BudgetedFile").finish_non_exhaustive()
    }
}

impl StorageBackend for BudgetedFile {
    fn len(&self) -> Result<u64, BackendError> {
        self.file.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.file.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.file.set_len(len)
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        #[cfg(test)]
        if self.charge.lifecycle.0.fail_sync.load(Ordering::Acquire) {
            return Err(BackendError::Io(
                std::io::ErrorKind::PermissionDenied.into(),
            ));
        }
        self.file.sync_data()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.file.write(offset, data)
    }

    fn close(&self) -> Result<(), BackendError> {
        let outcome = if self
            .charge
            .lifecycle
            .0
            .fail_close
            .swap(false, Ordering::AcqRel)
        {
            Err(BackendError::Io(
                std::io::ErrorKind::PermissionDenied.into(),
            ))
        } else {
            self.file.close()
        };
        if let Err(error) = &outcome {
            if self.charge.published.load(Ordering::Acquire) {
                self.charge.close_failure.get_or_init(|| match error {
                    BackendError::Io(_) => "io",
                    BackendError::Unsupported => "unsupported",
                    _ => "backend",
                });
            }
        }
        outcome
    }

    fn try_lock_range(&self, start: Bound<u64>, end: Bound<u64>) -> Result<bool, BackendError> {
        self.file.try_lock_range(start, end)
    }

    fn try_lock_shared_range(
        &self,
        start: Bound<u64>,
        end: Bound<u64>,
    ) -> Result<bool, BackendError> {
        self.file.try_lock_shared_range(start, end)
    }

    fn lock_range(&self, start: Bound<u64>, end: Bound<u64>) -> Result<(), BackendError> {
        self.file.lock_range(start, end)
    }

    fn lock_shared_range(&self, start: Bound<u64>, end: Bound<u64>) -> Result<(), BackendError> {
        self.file.lock_shared_range(start, end)
    }

    fn unlock_range(&self, start: Bound<u64>, end: Bound<u64>) -> Result<(), BackendError> {
        self.file.unlock_range(start, end)
    }

    fn query_lock_range(&self, start: Bound<u64>, end: Bound<u64>) -> Result<bool, BackendError> {
        self.file.query_lock_range(start, end)
    }
}

/// A namespace store could not be admitted under the configured limits.
#[derive(thiserror::Error, Debug)]
pub enum StoreAdmission {
    /// Every slot holds a store in use or a failed close, and none is closing.
    #[error("namespace store capacity of {capacity} is saturated")]
    Saturated { capacity: NonZeroUsize },
    /// A slot was closing or opening, and none came free before the
    /// request's deadline.
    #[error("no namespace store slot of {capacity} was released before the request deadline")]
    Deadline { capacity: NonZeroUsize },
    #[error(transparent)]
    Budget(#[from] CacheRefusal),
}

/// Errors returned by [`MetadataDb::open`].
///
/// After open, read/write transaction errors propagate as their native
/// [`redb::TransactionError`] — wrapping every transaction begin in a
/// custom enum would force a useless `?` indirection at every call
/// site.
#[derive(thiserror::Error, Debug)]
pub enum MetadataDbError {
    #[error(transparent)]
    StoredRow(#[from] crate::tables::StoredRowDecodeError),

    #[error(transparent)]
    Admission(#[from] StoreAdmission),

    #[error("metadata cache size {requested} bytes exceeds its grant of {granted} bytes")]
    CacheGrantTooSmall { requested: usize, granted: u64 },

    #[error("redb database error: {0}")]
    Database(#[from] redb::DatabaseError),

    #[error("redb transaction error: {0}")]
    Transaction(#[from] redb::TransactionError),

    #[error("redb metadata table: {0}")]
    Table(#[from] redb::TableError),

    #[error("redb metadata storage: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb metadata commit: {0}")]
    Commit(#[from] redb::CommitError),

    /// Metadata open could not seed or reconcile the embedded system schema.
    #[error("system schema seed: {0}")]
    SystemSchemaSeed(#[from] SystemSchemaError),

    /// The namespace's storage address could not be read from the shard's
    /// `namespaces.catalog`. A namespace whose address is unknown has no
    /// directory, so there is no file to open its store in — and naming one by
    /// the interned id would put two shards' first tenants in one place.
    #[error("namespace storage address: {0}")]
    NamespaceAddress(#[from] brain_storage::NamespaceCatalogError),

    /// The namespace's keystore exists and one of its destruction-log replicas
    /// is gone. The store stays closed until an operator re-anchors the replica.
    #[error("namespace {namespace}: key custody is lost: {detail}")]
    KeyCustodyLost { namespace: String, detail: String },

    /// Reclaiming the store's free pages failed. The store is unchanged.
    #[error("redb compaction error: {0}")]
    Compaction(#[from] redb::CompactionError),
}

fn load_durable_lsn(db: &impl ReadableDatabase) -> Result<u64, MetadataDbError> {
    let txn = db.begin_read()?;
    max_durable_lsn(&txn)
}

impl MetadataDb {
    /// Open or create the metadata file at `path`.
    ///
    /// Materializes the typed metadata tables in a single transaction.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, MetadataDbError> {
        Self::open_shared(path, Arc::default())
    }

    /// Open or create the shard's metadata file in its capture registry.
    pub fn open_shared(
        path: impl AsRef<Path>,
        checkpoint: Arc<CheckpointDurability>,
    ) -> Result<Self, MetadataDbError> {
        let path = path.as_ref().to_path_buf();
        let mut builder = Database::builder();
        builder.set_cache_size(crate::page_cache::metadata_bytes());
        let db = checkpoint.open_store(&path, &builder, true, std::convert::identity)?;
        Self::finish_open(db, path, checkpoint)
    }

    /// Open or create shard metadata and attribute backend traffic to its owner.
    pub fn open_counted(
        path: impl AsRef<Path>,
        counters: Arc<crate::counting_backend::IoCounters>,
        checkpoint: Arc<CheckpointDurability>,
    ) -> Result<Self, MetadataDbError> {
        let path = path.as_ref().to_path_buf();
        let mut builder = Database::builder();
        builder.set_cache_size(crate::page_cache::metadata_bytes());
        let db = checkpoint.open_store(&path, &builder, true, |file| {
            crate::counting_backend::CountingBackend::new(file, counters)
        })?;
        Self::finish_open(db, path, checkpoint)
    }

    /// Open or create a metadata file with an admitted page cache.
    ///
    /// The cache must fit within the grant. The database and its outstanding
    /// transactions retain the charge until the backend is dropped.
    pub fn open_budgeted(
        path: impl AsRef<Path>,
        cache_bytes: NonZeroUsize,
        grant: CacheGrant,
        lifecycle: StoreLifecycle,
        checkpoint: &Arc<CheckpointDurability>,
    ) -> Result<Self, MetadataDbError> {
        if cache_bytes.get() as u64 > grant.bytes() {
            return Err(MetadataDbError::CacheGrantTooSmall {
                requested: cache_bytes.get(),
                granted: grant.bytes(),
            });
        }

        let path = path.as_ref().to_path_buf();
        let open = BudgetedOpen::new(grant, lifecycle);
        let mut builder = Database::builder();
        builder.set_cache_size(cache_bytes.get());
        let db = checkpoint.open_store(&path, &builder, true, |file| open.backend(file))?;
        let mut store = Self::finish_open(db, path, checkpoint.clone())?;
        store.lifecycle = Some(open.publish());
        Ok(store)
    }

    fn finish_open(
        db: Database,
        path: PathBuf,
        checkpoint: Arc<CheckpointDurability>,
    ) -> Result<Self, MetadataDbError> {
        let txn = db.begin_write()?;
        crate::tables::materialize_all_tables(&txn)?;
        txn.commit()?;

        let durable_lsn = load_durable_lsn(&db)?;
        seed_system_schema(&db)?;

        Ok(Self::from_opened(db, path, durable_lsn, checkpoint))
    }

    fn from_opened(
        db: Database,
        path: PathBuf,
        durable_lsn: u64,
        checkpoint_durability: Arc<CheckpointDurability>,
    ) -> Self {
        Self {
            db: Arc::new(db),
            forget_grace: ForgetGrace::DEFAULT,
            history_retention: HistoryRetention::default(),
            lifecycle: None,
            path,
            namespace_write_fault: std::sync::OnceLock::new(),
            statement_maintainers: None,
            checkpoints: CheckpointProgress::new(durable_lsn),
            checkpoint_durability,
            commit_mode: CommitMode::Immediate,
            entity_keys: None,
            space_keys: None,
            aids: None,
        }
    }

    pub fn namespace_write_fault(&self) -> Option<MetadataReopenCause> {
        self.namespace_write_fault.get().copied()
    }

    pub fn latch_namespace_write_fault(&self, cause: MetadataReopenCause) -> MetadataReopenCause {
        if self.namespace_write_fault.set(cause).is_ok() {
            tracing::warn!(error = %cause, "namespace metadata store requires reopen");
        }
        *self
            .namespace_write_fault
            .get()
            .expect("a namespace write fault is latched")
    }

    /// Reclaim the pages this store's committed writes left behind.
    ///
    /// redb is a copy-on-write B-tree: a committed write allocates new pages
    /// and the pages it replaced are reusable only once every read
    /// transaction that could still reference them has ended. A store written
    /// in many small transactions therefore holds pages no row needs, and
    /// this is what returns them to the file.
    ///
    /// Answers whether anything moved. Exclusive for the whole call: no
    /// transaction on this store may be open, and none can be opened until it
    /// returns, so a caller runs it where the shard is not serving reads.
    ///
    /// # Errors
    /// Any redb compaction failure. The store is unchanged when it fails.
    pub fn compact(&mut self) -> Result<bool, MetadataDbError> {
        let db = Arc::get_mut(&mut self.db).ok_or(redb::CompactionError::TransactionInProgress)?;
        Ok(db.compact(redb::CompactionMode::Balanced)?)
    }

    /// Attach the retrieval-aid cache that sits beside this store.
    ///
    /// Opened by the caller, not here: a store's path is this type's business
    /// but a sibling file's lifetime is the opener's, and `MetadataDb::open`
    /// is called on throwaway paths all over the test suite where creating a
    /// second file would be a surprise.
    #[must_use]
    pub fn with_aids(mut self, aids: Arc<crate::AidsCache>) -> Self {
        self.aids = Some(aids);
        self
    }

    /// Attach the retrieval-aid cache in place.
    pub fn set_aids(&mut self, aids: Arc<crate::AidsCache>) {
        self.aids = Some(aids);
    }

    /// This store's retrieval aids, or `None` for a cold cache.
    ///
    /// Every caller treats `None` as "no aid for this row", which is the same
    /// answer an evicted entry gives. Nothing refuses on a missing aid cache:
    /// §4a's aids are never authoritative, so a store without one answers
    /// every read, slightly worse ordered.
    #[must_use]
    pub fn aids(&self) -> Option<&crate::AidsCache> {
        self.aids.as_deref()
    }

    /// Attach the configured forget grace period before sharing the store.
    #[must_use]
    pub fn with_forget_grace(mut self, forget_grace: ForgetGrace) -> Self {
        self.set_forget_grace(forget_grace);
        self
    }

    /// Set the forget grace period in place.
    pub fn set_forget_grace(&mut self, forget_grace: ForgetGrace) {
        self.forget_grace = forget_grace;
    }

    /// The grace period for restoring forgotten memories.
    #[must_use]
    pub fn forget_grace(&self) -> ForgetGrace {
        self.forget_grace
    }

    /// Attach the configured history retention before sharing the store.
    #[must_use]
    pub fn with_history_retention(mut self, history_retention: HistoryRetention) -> Self {
        self.set_history_retention(history_retention);
        self
    }

    /// Set the retention policy for subsequent history writes in this store.
    /// Existing history is untouched by this call.
    pub fn set_history_retention(&mut self, history_retention: HistoryRetention) {
        self.history_retention = history_retention;
    }

    /// Return the current retention policy supplied to new statement writers.
    #[must_use]
    pub fn history_retention(&self) -> HistoryRetention {
        self.history_retention
    }

    /// Attach one key tree that answers for every space of this store.
    ///
    /// **A test fixture's route.** Production stores attach a per-space
    /// source with [`Self::with_entity_key_source`].
    #[must_use]
    pub fn with_entity_keys(self, keys: Arc<dyn EntityKeys + Send + Sync>) -> Self {
        self.with_entity_key_source(Arc::new(EveryScopeEntityKeys::new(keys)))
    }

    /// Attach one key tree that answers for every space, in place.
    pub fn set_entity_keys(&mut self, keys: Arc<dyn EntityKeys + Send + Sync>) {
        self.set_entity_key_source(Arc::new(EveryScopeEntityKeys::new(keys)));
    }

    /// Attach the source of each space's entity keys. Called once, by
    /// whoever opened the store and therefore holds its keys.
    #[must_use]
    pub fn with_entity_key_source(mut self, source: Arc<dyn EntityKeySource>) -> Self {
        self.entity_keys = Some(source);
        self
    }

    /// Attach the source of each space's entity keys, in place.
    pub fn set_entity_key_source(&mut self, source: Arc<dyn EntityKeySource>) {
        self.entity_keys = Some(source);
    }

    /// The source of every space's entity keys, or `None` when none is
    /// attached.
    #[must_use]
    pub fn entity_key_source(&self) -> Option<&Arc<dyn EntityKeySource>> {
        self.entity_keys.as_ref()
    }

    /// The entity keys of the space `scope` names.
    ///
    /// # Errors
    /// [`MentionKeyError::NoSpaceKey`] when no key source has been
    /// attached, or the space has no live key: without one no tag is
    /// computable and no mention is readable, which is the state a purged
    /// space is in.
    pub fn entity_keys(&self, scope: RowScope) -> Result<SpaceEntityKeys, EntityOpError> {
        self.entity_keys
            .as_deref()
            .ok_or(EntityOpError::Key(MentionKeyError::NoSpaceKey))?
            .space_keys(scope)
            .map_err(EntityOpError::Key)
    }

    /// The keys the sealed payloads of the space `scope` names open under,
    /// or `None` when no key source is attached or the space has no live
    /// key.
    ///
    /// Every per-memory payload class is sealed, so `None` means this space
    /// writes none and reads none — which is the state to be in rather than
    /// one to discover later. A payload refuses under `None` exactly as it
    /// refuses under a destroyed key, which is the coarseness **I5** asks
    /// for, so handing this straight to a payload reader is not a fail-open:
    /// it moves the refusal from the table open to the payload.
    #[must_use]
    pub fn subject_keys(&self, scope: RowScope) -> Option<SpaceEntityKeys> {
        self.entity_keys.as_deref()?.space_keys(scope).ok()
    }

    /// Attach the key source space provisioning mints from. Called once,
    /// by whoever holds the keystore — the same keystore the entity
    /// graph's key source reads, so a space's key and its subjects' keys
    /// are one tree.
    #[must_use]
    pub fn with_space_keys(mut self, keys: Arc<dyn SpaceKeys + Send + Sync>) -> Self {
        self.space_keys = Some(keys);
        self
    }

    /// Attach the space-key source in place.
    pub fn set_space_keys(&mut self, keys: Arc<dyn SpaceKeys + Send + Sync>) {
        self.space_keys = Some(keys);
    }

    /// The key source space provisioning mints from.
    ///
    /// Infallible on purpose: with nothing attached this is
    /// [`RefuseSpaceKeys`], whose every mint refuses. A store with no
    /// key material therefore provisions no space and admits no write,
    /// which is the state to be in rather than one to discover later.
    #[must_use]
    pub fn space_keys(&self) -> &(dyn SpaceKeys + Send + Sync) {
        self.space_keys
            .as_deref()
            .unwrap_or(&REFUSE_SPACE_KEYS as &(dyn SpaceKeys + Send + Sync))
    }

    /// Begin a read transaction. `&self` — many can coexist (redb
    /// uses MVCC). Reads never block writes; writes never block reads.
    pub fn read_txn(&self) -> Result<StoreRead, TransactionError> {
        let deferred = match &self.commit_mode {
            CommitMode::Immediate => None,
            CommitMode::Deferred(store) => Some(store),
        };
        StoreRead::begin_retained(&self.db, self.lifecycle.as_ref(), deferred)
    }

    /// Begin a write transaction. Takes `&self` so a shared
    /// `Arc<MetadataDb>` can drive both readers and the writer task
    /// without a wrapping mutex serialising readers against readers.
    ///
    /// redb itself enforces single-writer-per-database at the file
    /// level. Brain layers the single-writer-per-shard discipline on
    /// top: every shard owns one writer task, so the borrow checker's
    /// `&mut self` belt-and-suspenders constraint stops earning its
    /// keep once `MetadataDb` is reached through `Arc<...>`. Callers
    /// outside the writer task must not invoke this.
    pub fn write_txn(&self) -> Result<WriteTransaction, TransactionError> {
        self.commit_mode.begin(&self.db)
    }

    /// The stores whose commits must be persisted before this shard checkpoints.
    #[must_use]
    pub fn checkpoint_durability(&self) -> &Arc<CheckpointDurability> {
        &self.checkpoint_durability
    }

    /// This store's position in its commit order. Sample it after a read
    /// snapshot begins to name every commit that snapshot can see.
    #[must_use]
    pub fn durability_mark(&self) -> DurabilityMark {
        match &self.commit_mode {
            CommitMode::Immediate => DurabilityMark::default(),
            CommitMode::Deferred(store) => store.durability_mark(),
        }
    }

    /// Whether every commit before `mark` survives a crash. A store that
    /// commits immediately always is; a deferred store is once a checkpoint
    /// has persisted it past the mark.
    #[must_use]
    pub fn is_durable_through(&self, mark: DurabilityMark) -> bool {
        match &self.commit_mode {
            CommitMode::Immediate => true,
            CommitMode::Deferred(store) => store.is_durable_through(mark),
        }
    }

    #[cfg(any(target_os = "linux", test))]
    fn with_deferred_commits(mut self, path: &Path) -> Self {
        self.commit_mode = CommitMode::Deferred(DeferredStore::register(
            &self.checkpoint_durability,
            &self.db,
            path,
        ));
        self
    }

    pub fn with_statement_maintainers(
        mut self,
        maintainers: Arc<crate::StatementMaintainers>,
    ) -> Self {
        self.statement_maintainers = (!maintainers.is_empty()).then_some(maintainers);
        self
    }

    pub fn statement_maintainers(&self) -> Option<&Arc<crate::StatementMaintainers>> {
        self.statement_maintainers.as_ref()
    }

    pub fn statement_write_txn(
        &self,
    ) -> Result<crate::StatementWriteTransaction, TransactionError> {
        crate::StatementWriteTransaction::begin_with_history_retention(
            &self.db,
            self.statement_maintainers.as_ref(),
            self.history_retention(),
            &self.commit_mode,
        )
        .map(|txn| txn.with_entity_keys(self.entity_keys.clone()))
    }

    /// The path the DB was opened from. Useful for diagnostics
    /// (e.g. `tracing::error!(path = %db.path().display(), ...)`).
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Escape hatch for operations the wrapper doesn't surface
    /// (e.g. backup, compact, internal statistics).
    ///
    /// **Do not** use this to call `begin_write` — that would
    /// circumvent the single-writer-per-shard discipline encoded in
    /// [`write_txn`]'s `&mut self` signature. The borrow checker
    /// can't seal this hatch perfectly; the discipline is on the
    /// caller from here.
    #[doc(hidden)]
    #[must_use]
    pub fn db(&self) -> &Database {
        &self.db
    }
}

impl CheckpointState for MetadataDb {
    fn checkpoints(&self) -> &CheckpointProgress {
        &self.checkpoints
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::tables::entity_type::{EntityTypeDefinition, ENTITY_TYPES_TABLE};
    use crate::tables::scope::DeclScope;
    use redb::{ReadableTable, ReadableTableMetadata};

    fn db_path(dir: &tempfile::TempDir) -> PathBuf {
        dir.path().join("metadata.redb")
    }

    #[test]
    fn memories_metadata_db_carries_forget_grace() {
        let dir = tempfile::tempdir().unwrap();
        let one_day = ForgetGrace::new(std::time::Duration::from_secs(24 * 60 * 60)).unwrap();
        let default = MetadataDb::open(db_path(&dir)).unwrap();
        assert_eq!(default.forget_grace(), ForgetGrace::DEFAULT);

        let configured = MetadataDb::open(dir.path().join("configured.redb"))
            .unwrap()
            .with_forget_grace(one_day);
        assert_eq!(configured.forget_grace(), one_day);
    }

    const CACHE_BYTES: NonZeroUsize = NonZeroUsize::new(1024 * 1024).unwrap();

    use brain_core::{CacheConsumer, MemoryBudget};
    use std::sync::Mutex;

    #[derive(Clone, Default)]
    struct Events {
        observed: Arc<Mutex<Vec<&'static str>>>,
        retained: Arc<Mutex<Option<CacheGrant>>>,
    }

    impl Events {
        fn assert(&self, expected: &[&str]) {
            let observed = self.observed.lock().unwrap().clone();
            assert_eq!(observed, expected);
        }
    }

    impl StoreObserver for Events {
        fn on_active(&self) {
            self.observed.lock().unwrap().push("active");
        }

        fn on_quiet(&self) {
            self.observed.lock().unwrap().push("quiet");
        }

        fn on_released(&self) {
            self.observed.lock().unwrap().push("released");
        }

        fn on_close_failed(&self, grant: CacheGrant, cause: &'static str) {
            assert_eq!(cause, "io");
            self.observed.lock().unwrap().push("failed");
            *self.retained.lock().unwrap() = Some(grant);
        }
    }

    fn lifecycle_fixture() -> (StoreLifecycle, Events) {
        let events = Events::default();
        (StoreLifecycle::new(events.clone()), events)
    }

    const DEFERRED_ROWS: redb::TableDefinition<u64, u64> =
        redb::TableDefinition::new("deferred_rows");

    fn write_deferred_row(txn: &WriteTransaction, key: u64) {
        txn.open_table(DEFERRED_ROWS)
            .unwrap()
            .insert(key, key)
            .unwrap();
    }

    fn deferred_rows(read: &ReadTransaction) -> Vec<u64> {
        read.open_table(DEFERRED_ROWS)
            .unwrap()
            .iter()
            .unwrap()
            .map(|row| row.unwrap().0.value())
            .collect()
    }

    fn initialized_store(path: &Path, checkpoint: &Arc<CheckpointDurability>) -> MetadataDb {
        let store = MetadataDb::open_shared(path, checkpoint.clone()).unwrap();
        let init = store.write_txn().unwrap();
        init.open_table(DEFERRED_ROWS).unwrap();
        init.commit().unwrap();
        store
    }

    #[test]
    fn a_deferred_commit_is_visible_at_once_and_durable_only_after_persist() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        let checkpoint = Arc::new(CheckpointDurability::default());
        let store = initialized_store(&path, &checkpoint).with_deferred_commits(&path);
        let write = store.write_txn().unwrap();
        write_deferred_row(&write, 1);
        write.commit().unwrap();
        let statement = store.statement_write_txn().unwrap();
        write_deferred_row(&statement, 2);
        statement.commit().unwrap();
        assert_eq!(deferred_rows(&store.read_txn().unwrap()), [1, 2]);

        let crash_rows = |name| {
            let image = dir.path().join(name);
            std::fs::copy(&path, &image).unwrap();
            let repaired = std::rc::Rc::new(std::cell::Cell::new(false));
            let observed = repaired.clone();
            let reopened = Database::builder()
                .set_repair_callback(move |_| observed.set(true))
                .open(image)
                .unwrap();
            assert!(repaired.get());
            deferred_rows(&reopened.begin_read().unwrap())
        };
        assert!(crash_rows("before").is_empty());

        checkpoint.persist().unwrap();

        assert_eq!(crash_rows("after"), [1, 2]);
    }

    #[test]
    fn a_checkpoint_skips_a_store_until_another_deferred_write_begins() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        let checkpoint = Arc::new(CheckpointDurability::default());
        let store = initialized_store(&path, &checkpoint).with_deferred_commits(&path);
        let CommitMode::Deferred(registered) = &store.commit_mode else {
            unreachable!();
        };
        checkpoint.persist().unwrap();
        assert_eq!(registered.checkpoint_commits(), 0);

        let write = store.write_txn().unwrap();
        write_deferred_row(&write, 1);
        write.commit().unwrap();
        store.write_txn().unwrap().abort().unwrap();
        checkpoint.persist().unwrap();
        checkpoint.persist().unwrap();
        assert_eq!(registered.checkpoint_commits(), 1);

        let write = store.write_txn().unwrap();
        write_deferred_row(&write, 2);
        write.commit().unwrap();
        let write = store.statement_write_txn().unwrap();
        write_deferred_row(&write, 3);
        write.commit_durable().unwrap();
        checkpoint.persist().unwrap();
        assert_eq!(registered.checkpoint_commits(), 1);

        let image = dir.path().join("crash.redb");
        std::fs::copy(path, &image).unwrap();
        let reopened = Database::open(image).unwrap();
        assert_eq!(deferred_rows(&reopened.begin_read().unwrap()), [1, 2, 3]);
    }

    #[test]
    fn a_deferred_store_closed_between_checkpoints_keeps_its_commits() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        let checkpoint = Arc::new(CheckpointDurability::default());
        let store = initialized_store(&path, &checkpoint).with_deferred_commits(&path);
        let write = store.write_txn().unwrap();
        write_deferred_row(&write, 1);
        write.commit().unwrap();

        let read = store.read_txn().unwrap();
        drop(store);
        assert_eq!(deferred_rows(&read), [1]);
        drop(read);
        let reopened = Database::builder()
            .set_repair_callback(|repair| repair.abort())
            .open(path)
            .unwrap();
        assert_eq!(deferred_rows(&reopened.begin_read().unwrap()), [1]);
        checkpoint.persist().unwrap();
    }

    #[test]
    fn a_failed_deferred_close_refuses_every_later_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        let bytes = CACHE_BYTES.get() as u64;
        let budget = MemoryBudget::from_sensed(Some(bytes));
        let grant = budget
            .reserve(CacheConsumer::NamespaceMetadataPageCaches, bytes)
            .unwrap();
        let (lifecycle, _) = lifecycle_fixture();
        let checkpoint = Arc::new(CheckpointDurability::default());
        let store =
            MetadataDb::open_budgeted(&path, CACHE_BYTES, grant, lifecycle.clone(), &checkpoint)
                .unwrap()
                .with_deferred_commits(&path);
        let write = store.write_txn().unwrap();
        write_deferred_row(&write, 1);
        write.commit().unwrap();

        lifecycle.0.fail_sync.store(true, Ordering::Release);
        drop(store);
        lifecycle.0.fail_sync.store(false, Ordering::Release);

        let other_path = dir.path().join("other.redb");
        let _other = initialized_store(&other_path, &checkpoint).with_deferred_commits(&other_path);
        for _ in 0..2 {
            let close_error = checkpoint.persist().unwrap_err();
            assert!(close_error.to_string().contains(path.to_str().unwrap()));
            assert!(std::error::Error::source(&close_error).is_some());
        }
    }

    #[test]
    fn store_lifecycle_read_txn_outlives_handle() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = CACHE_BYTES.get() as u64;
        for (name, consumer) in [
            ("metadata", CacheConsumer::NamespaceMetadataPageCaches),
            ("aid", CacheConsumer::AidsPageCaches),
        ] {
            let path = dir.path().join(name);
            let budget = MemoryBudget::from_sensed(Some(bytes));
            let grant = budget.reserve(consumer, bytes).unwrap();
            let (lifecycle, events) = lifecycle_fixture();

            let check = |read: &ReadTransaction, second: &ReadTransaction| {
                events.assert(&["active"]);
                assert!(lifecycle.is_active());
                assert_eq!(budget.reserved_bytes(), bytes);
                assert!(read.list_tables().unwrap().next().is_some());
                assert!(second.list_tables().unwrap().next().is_some());
            };

            if name == "metadata" {
                let store = MetadataDb::open_budgeted(
                    &path,
                    CACHE_BYTES,
                    grant,
                    lifecycle.clone(),
                    &Arc::default(),
                )
                .unwrap();
                let read = store.read_txn().unwrap();
                let second = store.read_txn().unwrap();
                drop(store);
                check(&read, &second);
                drop(read);
                events.assert(&["active"]);
                drop(second);
            } else {
                let store =
                    crate::AidsCache::open_budgeted(&path, CACHE_BYTES, grant, lifecycle.clone())
                        .unwrap();
                let read = store.read_txn().unwrap();
                let second = store.read_txn().unwrap();
                drop(store);
                check(read.inner(), second.inner());
                drop(read);
                events.assert(&["active"]);
                drop(second);
            }
            assert!(!lifecycle.is_active());
            events.assert(&["active", "quiet", "released"]);
            assert_eq!(budget.reserved_bytes(), 0);
        }
    }

    #[test]
    fn store_lifecycle_write_txn_defers_release() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = CACHE_BYTES.get() as u64;
        for (name, consumer) in [
            ("metadata", CacheConsumer::NamespaceMetadataPageCaches),
            ("aid", CacheConsumer::AidsPageCaches),
        ] {
            let path = dir.path().join(name);
            let budget = MemoryBudget::from_sensed(Some(bytes));
            let grant = budget.reserve(consumer, bytes).unwrap();
            let (lifecycle, events) = lifecycle_fixture();
            let check = || {
                assert_eq!(budget.reserved_bytes(), bytes);
                assert!(!lifecycle.is_active());
                events.assert(&[]);
            };
            if name == "metadata" {
                let store = MetadataDb::open_budgeted(
                    &path,
                    CACHE_BYTES,
                    grant,
                    lifecycle.clone(),
                    &Arc::default(),
                )
                .unwrap();
                let write = store.write_txn().unwrap();
                check();
                drop(store);
                check();
                write.commit().unwrap();
            } else {
                let store =
                    crate::AidsCache::open_budgeted(&path, CACHE_BYTES, grant, lifecycle.clone())
                        .unwrap();
                let write = store.write_txn().unwrap();
                check();
                drop(store);
                check();
                write.commit().unwrap();
            }
            events.assert(&["released"]);
            assert_eq!(budget.reserved_bytes(), 0);
        }
    }

    #[test]
    fn store_lifecycle_failed_close_never_notifies_release() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = CACHE_BYTES.get() as u64;
        let budget = MemoryBudget::from_sensed(Some(bytes));
        let grant = budget
            .reserve(CacheConsumer::NamespaceMetadataPageCaches, bytes)
            .unwrap();
        let (lifecycle, events) = lifecycle_fixture();
        let store = MetadataDb::open_budgeted(
            db_path(&dir),
            CACHE_BYTES,
            grant,
            lifecycle.clone(),
            &Arc::default(),
        )
        .unwrap();

        lifecycle.inject_close_failure();
        drop(store);
        events.assert(&["failed"]);
        assert_eq!(budget.reserved_bytes(), bytes);
        drop((events, lifecycle));
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[test]
    fn store_lifecycle_unpublished_close_failure_does_not_poison_replacement() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = CACHE_BYTES.get() as u64;
        let budget = MemoryBudget::from_sensed(Some(bytes));
        let grant = budget
            .reserve(CacheConsumer::AidsPageCaches, bytes)
            .unwrap();
        let (lifecycle, events) = lifecycle_fixture();
        let open = BudgetedOpen::new(grant, lifecycle.clone());

        let discarded = open
            .open(&dir.path().join("discarded"), CACHE_BYTES.get(), true)
            .unwrap();
        lifecycle.inject_close_failure();
        assert!(discarded.close().is_err());
        events.assert(&[]);
        assert_eq!(budget.reserved_bytes(), bytes);

        let replacement = open
            .open(&dir.path().join("replacement"), CACHE_BYTES.get(), true)
            .unwrap();
        let _lifecycle = open.publish();
        replacement.close().unwrap();
        events.assert(&["released"]);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[test]
    fn store_lifecycle_aid_open_failure_returns_grant() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("parent-is-file");
        std::fs::write(&path, b"file").unwrap();
        let bytes = CACHE_BYTES.get() as u64;
        let budget = MemoryBudget::from_sensed(Some(2 * bytes));
        let _existing = budget
            .reserve(CacheConsumer::AidsPageCaches, bytes)
            .unwrap();
        let grant = budget
            .reserve(CacheConsumer::AidsPageCaches, bytes)
            .unwrap();
        let (lifecycle, events) = lifecycle_fixture();
        let error =
            crate::AidsCache::open_budgeted(path.join("aids.cache"), CACHE_BYTES, grant, lifecycle)
                .unwrap_err();
        assert!(matches!(error, crate::aids::AidsCacheError::Io { .. }));
        events.assert(&[]);
        assert_eq!(budget.reserved_bytes(), bytes);
    }

    #[test]
    fn store_lifecycle_aid_grant_too_small() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing").join("aids.cache");
        let bytes = CACHE_BYTES.get() as u64;
        let budget = MemoryBudget::from_sensed(Some(bytes));
        let grant = budget
            .reserve(CacheConsumer::AidsPageCaches, bytes - 1)
            .unwrap();
        let (lifecycle, events) = lifecycle_fixture();
        let error =
            crate::AidsCache::open_budgeted(&path, CACHE_BYTES, grant, lifecycle).unwrap_err();
        assert!(
            matches!(error, crate::aids::AidsCacheError::CacheGrantTooSmall { requested, granted }
            if requested == CACHE_BYTES.get() && granted == bytes - 1)
        );
        assert!(!path.parent().unwrap().exists());
        events.assert(&[]);
        assert_eq!(budget.reserved_bytes(), 0);
    }

    #[test]
    fn store_lifecycle_admission_formats_limits() {
        let saturated = MetadataDbError::Admission(StoreAdmission::Saturated {
            capacity: NonZeroUsize::new(17).unwrap(),
        });
        assert_eq!(
            saturated.to_string(),
            "namespace store capacity of 17 is saturated"
        );
        let budget = MemoryBudget::from_sensed(Some(23));
        let refusal = budget
            .reserve(CacheConsumer::AidsPageCaches, 41)
            .unwrap_err();
        let err = MetadataDbError::Admission(StoreAdmission::Budget(refusal));
        assert_eq!(
            err.to_string(),
            "aids_page_caches asked for 41 bytes and the memory budget has 23 left"
        );
    }

    #[test]
    fn budgeted_open_retains_charge_through_transaction() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        let bytes = CACHE_BYTES.get() as u64;
        let budget = MemoryBudget::from_sensed(Some(bytes));
        let consumer = CacheConsumer::NamespaceMetadataPageCaches;
        let grant = budget.reserve(consumer, bytes).unwrap();
        let db = MetadataDb::open_budgeted(
            &path,
            CACHE_BYTES,
            grant,
            lifecycle_fixture().0,
            &Arc::default(),
        )
        .unwrap();
        assert_eq!(budget.reserved_bytes(), bytes);

        let read = db.read_txn().unwrap();
        let write = db.write_txn().unwrap();
        drop(db);
        assert_eq!(budget.reserved_bytes(), bytes);
        assert!(matches!(
            MetadataDb::open(&path),
            Err(MetadataDbError::Database(
                redb::DatabaseError::DatabaseAlreadyOpen
            ))
        ));
        write.commit().unwrap();
        assert_eq!(budget.reserved_bytes(), bytes);
        drop(read);
        assert_eq!(budget.reserved_bytes(), 0);
        MetadataDb::open(&path).unwrap();
    }

    #[test]
    fn budgeted_open_failure_returns_grant() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("missing").join("metadata.redb");
        let bytes = CACHE_BYTES.get() as u64;
        let budget = MemoryBudget::from_sensed(Some(2 * bytes));
        let consumer = CacheConsumer::NamespaceMetadataPageCaches;
        let _existing = budget.reserve(consumer, bytes).unwrap();

        let grant = budget.reserve(consumer, bytes).unwrap();
        assert_eq!(budget.reserved_bytes(), 2 * bytes);
        let err = MetadataDb::open_budgeted(
            &path,
            CACHE_BYTES,
            grant,
            lifecycle_fixture().0,
            &Arc::default(),
        )
        .unwrap_err();
        assert!(matches!(
            err,
            MetadataDbError::Database(redb::DatabaseError::Storage(
                redb::StorageError::Io(error)
            )) if error.kind() == std::io::ErrorKind::NotFound
        ));
        assert_eq!(budget.reserved_bytes(), bytes);

        let grant = budget.reserve(consumer, bytes - 1).unwrap();
        let path = db_path(&dir);
        assert!(matches!(
            MetadataDb::open_budgeted(
                &path,
                CACHE_BYTES,
                grant,
                lifecycle_fixture().0,
                &Arc::default()
            ),
            Err(MetadataDbError::CacheGrantTooSmall { .. })
        ));
        assert_eq!(budget.reserved_bytes(), bytes);
        assert!(!path.exists());
    }

    #[test]
    fn namespace_write_fault_is_scoped_to_the_open_handle() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        let db = MetadataDb::open(&path).unwrap();
        let first = MetadataReopenCause::PreviousIo;

        assert_eq!(db.namespace_write_fault(), None);
        assert_eq!(db.latch_namespace_write_fault(first), first);
        assert_eq!(
            db.latch_namespace_write_fault(MetadataReopenCause::DatabaseClosed),
            first
        );
        assert_eq!(db.namespace_write_fault(), Some(first));

        drop(db);
        let reopened = MetadataDb::open(&path).unwrap();
        assert_eq!(reopened.namespace_write_fault(), None);
    }

    #[test]
    fn open_materializes_metadata_tables() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        for _ in 0..2 {
            let db = MetadataDb::open(&path).unwrap();
            assert_eq!(db.path(), path.as_path());
            db.read_txn()
                .unwrap()
                .open_table(CHECKPOINTS_TABLE)
                .unwrap();
        }
    }

    #[test]
    fn open_refuses_a_foreign_checkpoint_table() {
        const FOREIGN: redb::TableDefinition<u64, &[u8]> =
            redb::TableDefinition::new("checkpoints");
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        {
            let db = Database::create(&path).unwrap();
            let txn = db.begin_write().unwrap();
            txn.open_table(FOREIGN).unwrap();
            txn.commit().unwrap();
        }
        assert!(matches!(
            MetadataDb::open(&path),
            Err(MetadataDbError::Table(_))
        ));
    }

    // -----------------------------------------------------------------
    // System schema bootstrap.
    // -----------------------------------------------------------------

    #[test]
    fn system_schema_open_and_reopen_have_no_declared_entity_types() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        for _ in 0..2 {
            let db = MetadataDb::open(&path).unwrap();
            let txn = db.read_txn().unwrap();
            assert!(txn
                .open_table(ENTITY_TYPES_TABLE)
                .unwrap()
                .is_empty()
                .unwrap());
        }
    }

    #[test]
    fn system_schema_seed_skipped_when_brain_namespace_active() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);

        // First open seeds the system schema → schema_active("brain") = Some(1).
        drop(MetadataDb::open(&path).unwrap());

        {
            let db = redb::Database::create(&path).unwrap();
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
                let row = EntityTypeDefinition::new(
                    brain_core::EntityTypeId(42),
                    7,
                    "UserCustomNoun".into(),
                    Vec::new(),
                    1_700_000_000_000_000_000,
                );
                t.insert(&42u32, &row).unwrap();
            }
            wtxn.commit().unwrap();
        }

        // Re-open: seed must be a no-op. The seed gates on
        // `schema_active("brain")`, not on table emptiness.
        let db = MetadataDb::open(&path).unwrap();
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(ENTITY_TYPES_TABLE).unwrap();
        let mut rows: Vec<u32> = t.iter().unwrap().map(|e| e.unwrap().0.value()).collect();
        rows.sort_unstable();
        assert_eq!(rows, [42], "reopen preserves the user declaration");
    }

    // -----------------------------------------------------------------
    // Built-in relation type seeding.
    // -----------------------------------------------------------------

    #[test]
    fn builtin_relation_types_seeded_on_fresh_open() {
        let dir = tempfile::tempdir().unwrap();
        let db = MetadataDb::open(db_path(&dir)).unwrap();

        let rtxn = db.read_txn().unwrap();
        let got = crate::relation::types::relation_type_lookup_by_qname(
            &rtxn,
            DeclScope::base("brain"),
            "related_to",
        )
        .unwrap()
        .expect("brain:related_to seeded");
        assert_eq!(got.canonical(), "brain:related_to");
        assert_eq!(got.cardinality, brain_core::Cardinality::ManyToMany);
        assert!(got.is_symmetric);
        assert!(got.from_type.is_none());
        assert!(got.to_type.is_none());
    }

    #[test]
    fn builtin_relation_types_seed_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let path = db_path(&dir);
        drop(MetadataDb::open(&path).unwrap());
        let db = MetadataDb::open(&path).unwrap();

        let rtxn = db.read_txn().unwrap();
        let all = crate::relation::types::relation_type_list(&rtxn, Some("brain")).unwrap();
        assert_eq!(
            all.len(),
            1,
            "re-open must not duplicate the generic relation type"
        );
    }
}
