//! Persists deferred commits and captures consistent shard store images.

use std::collections::HashMap;
use std::fs::{File, Metadata, OpenOptions};
use std::io;
use std::ops::Bound;
use std::os::unix::fs::{FileExt, MetadataExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::Mutex;
use redb::backends::FileBackend;
use redb::{
    BackendError, Builder, CommitError, Database, DatabaseError, Durability, StorageBackend,
    StorageError, TransactionError, WriteTransaction,
};

/// A generation whose commits could not be made durable.
#[derive(Clone, Debug, thiserror::Error)]
#[error("persist generation store {}: {cause}", path.display())]
pub struct CheckpointDurabilityError {
    path: PathBuf,
    #[source]
    cause: Arc<redb::Error>,
}

/// A store image could not be captured.
#[derive(Debug, thiserror::Error)]
pub enum StoreCaptureError {
    #[error("capture store {}: {source}", path.display())]
    Io { path: PathBuf, source: io::Error },
}

/// The stores a shard checkpoint or backup covers.
#[derive(Debug, Default)]
pub struct CheckpointDurability {
    stores: Mutex<Vec<Arc<RegisteredStore>>>,
    close_fault: OnceLock<CheckpointDurabilityError>,
    captures: Mutex<HashMap<FileIdentity, Weak<CaptureCell>>>,
}

#[derive(Debug, PartialEq, Eq, Hash)]
struct FileIdentity {
    dev: u64,
    ino: u64,
}

impl From<&Metadata> for FileIdentity {
    fn from(metadata: &Metadata) -> Self {
        Self {
            dev: metadata.dev(),
            ino: metadata.ino(),
        }
    }
}

#[derive(Debug, Default)]
struct CaptureCell {
    active: Mutex<Option<ActiveCapture>>,
}

#[derive(Debug)]
struct ActiveCapture {
    source: File,
    target: File,
    len_at_start: u64,
    scratch: Vec<u8>,
    copied: Vec<usize>,
    failure: Option<io::Error>,
}

impl ActiveCapture {
    fn new(source: File, target: File, metadata: &Metadata) -> io::Result<Self> {
        // st_blksize is the filesystem's reported optimal I/O size.
        let chunk_size = usize::try_from(metadata.blksize())
            .ok()
            .filter(|size| *size != 0)
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "invalid I/O block size"))?;
        let chunks = metadata.len().div_ceil(chunk_size as u64);
        let words =
            usize::try_from(chunks.div_ceil(usize::BITS.into())).map_err(io::Error::other)?;
        let mut copied = Vec::new();
        copied.try_reserve_exact(words).map_err(io::Error::other)?;
        copied.resize(words, 0);
        let mut scratch = Vec::new();
        scratch
            .try_reserve_exact(chunk_size)
            .map_err(io::Error::other)?;
        scratch.resize(chunk_size, 0);
        Ok(Self {
            source,
            target,
            len_at_start: metadata.len(),
            scratch,
            copied,
            failure: None,
        })
    }

    fn chunk_size(&self) -> u64 {
        self.scratch.len() as u64
    }

    fn preserve(&mut self, start: u64, end: u64) {
        let end = end.min(self.len_at_start);
        if self.failure.is_some() || start >= end {
            return;
        }
        let chunk_size = self.chunk_size();
        for chunk in start / chunk_size..end.div_ceil(chunk_size) {
            if let Err(error) = self.copy_chunk(chunk) {
                self.failure = Some(error);
                break;
            }
        }
    }

    fn copy_chunk(&mut self, chunk: u64) -> io::Result<()> {
        let word = &mut self.copied[(chunk / u64::from(usize::BITS)) as usize];
        let bit = 1 << (chunk % u64::from(usize::BITS));
        if *word & bit == 0 {
            let offset = chunk * self.scratch.len() as u64;
            let len = (self.len_at_start - offset).min(self.scratch.len() as u64) as usize;
            let bytes = &mut self.scratch[..len];
            self.source.read_exact_at(bytes, offset)?;
            self.target.write_all_at(bytes, offset)?;
            *word |= bit;
        }
        Ok(())
    }
}

struct CaptureLease<'a>(&'a CaptureCell);

impl Drop for CaptureLease<'_> {
    fn drop(&mut self) {
        let image = self.0.active.lock().take();
        drop(image);
    }
}

#[derive(Debug)]
struct CapturedBackend<B> {
    inner: B,
    capture: Arc<CaptureCell>,
}

impl<B: StorageBackend> StorageBackend for CapturedBackend<B> {
    fn len(&self) -> Result<u64, BackendError> {
        self.inner.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(offset, out)
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        let mut active = self.capture.active.lock();
        if let Some(image) = active.as_mut() {
            if len < self.inner.len()? {
                image.preserve(len, image.len_at_start);
            }
        }
        self.inner.set_len(len)
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        self.inner.sync_data()
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        let mut active = self.capture.active.lock();
        if let Some(image) = active.as_mut() {
            image.preserve(offset, offset.saturating_add(data.len() as u64));
        }
        self.inner.write(offset, data)
    }

    fn close(&self) -> Result<(), BackendError> {
        self.inner.close()
    }

    fn try_lock_range(&self, start: Bound<u64>, end: Bound<u64>) -> Result<bool, BackendError> {
        self.inner.try_lock_range(start, end)
    }

    fn try_lock_shared_range(
        &self,
        start: Bound<u64>,
        end: Bound<u64>,
    ) -> Result<bool, BackendError> {
        self.inner.try_lock_shared_range(start, end)
    }

    fn lock_range(&self, start: Bound<u64>, end: Bound<u64>) -> Result<(), BackendError> {
        self.inner.lock_range(start, end)
    }

    fn lock_shared_range(&self, start: Bound<u64>, end: Bound<u64>) -> Result<(), BackendError> {
        self.inner.lock_shared_range(start, end)
    }

    fn unlock_range(&self, start: Bound<u64>, end: Bound<u64>) -> Result<(), BackendError> {
        self.inner.unlock_range(start, end)
    }

    fn query_lock_range(&self, start: Bound<u64>, end: Bound<u64>) -> Result<bool, BackendError> {
        self.inner.query_lock_range(start, end)
    }
}

#[derive(Debug)]
struct RegisteredStore {
    db: Weak<Database>,
    path: PathBuf,
    lifecycle: Mutex<Lifecycle>,
    deferred_begins: AtomicU64,
    durable_through: AtomicU64,
    #[cfg(test)]
    checkpoint_commits: AtomicU64,
}

#[derive(Debug, PartialEq, Eq)]
enum Lifecycle {
    Open,
    Closed,
}

impl CheckpointDurability {
    /// Make outstanding deferred commits durable. A failed close prevents
    /// this shard from claiming a new durable prefix until it replays the WAL.
    pub fn persist(&self) -> Result<(), CheckpointDurabilityError> {
        let stores = {
            let mut registered = self.stores.lock();
            registered.retain(|store| store.db.strong_count() != 0);
            registered.clone()
        };
        self.check_close_fault()?;
        for store in stores {
            let lifecycle = store.lifecycle.lock();
            if *lifecycle == Lifecycle::Closed || !store.needs_persist() {
                continue;
            }
            let Some(db) = store.db.upgrade() else {
                continue;
            };
            let txn = db
                .begin_write()
                .map_err(|cause| store_error(&store.path, cause.into()))?;
            // An immediate writer may have flushed the store while we waited.
            if store.needs_persist() {
                store
                    .commit_durable(txn)
                    .map_err(|cause| store_error(&store.path, cause.into()))?;
                #[cfg(test)]
                store.checkpoint_commits.fetch_add(1, Ordering::Relaxed);
            }
        }
        self.check_close_fault()
    }

    /// Register the open inode before redb can initialize or repair it.
    pub fn open_store<B: StorageBackend>(
        &self,
        path: &Path,
        builder: &Builder,
        create: bool,
        wrap: impl FnOnce(FileBackend) -> B,
    ) -> Result<Database, DatabaseError> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(create)
            .truncate(false)
            .open(path)?;
        self.open_store_file(file, builder, create, wrap)
    }

    /// Register the exact descriptor already held by an exclusive stage.
    pub fn open_store_file<B: StorageBackend>(
        &self,
        file: File,
        builder: &Builder,
        create: bool,
        wrap: impl FnOnce(FileBackend) -> B,
    ) -> Result<Database, DatabaseError> {
        let metadata = file.metadata()?;
        if !create && metadata.len() == 0 {
            return Err(
                io::Error::new(io::ErrorKind::InvalidData, "existing store is empty").into(),
            );
        }
        let capture = self.capture_cell(FileIdentity::from(&metadata));
        builder.create_with_backend(CapturedBackend {
            inner: wrap(FileBackend::new(file)),
            capture,
        })
    }

    fn capture_cell(&self, file: FileIdentity) -> Arc<CaptureCell> {
        let mut captures = self.captures.lock();
        if let Some(cell) = captures.get(&file).and_then(Weak::upgrade) {
            return cell;
        }
        captures.retain(|_, cell| cell.strong_count() != 0);
        let cell = Arc::new(CaptureCell::default());
        captures.insert(file, Arc::downgrade(&cell));
        cell
    }

    /// Whether this inode has a live backend or capture in this registry.
    #[must_use]
    pub fn is_on_capture_list(&self, path: &Path) -> bool {
        std::fs::metadata(path).is_ok_and(|metadata| {
            self.captures
                .lock()
                .get(&FileIdentity::from(&metadata))
                .is_some_and(|cell| cell.strong_count() != 0)
        })
    }

    /// Capture the source inode at a single boundary in the backend's writes.
    /// The target must not exist.
    pub fn capture_store(&self, source: &Path, target: &Path) -> Result<(), StoreCaptureError> {
        self.capture_store_with(source, target, brain_storage::reflink, || {})
    }

    fn capture_store_with(
        &self,
        source: &Path,
        target: &Path,
        reflink: impl FnOnce(&File, &File) -> io::Result<()>,
        mut between_chunks: impl FnMut(),
    ) -> Result<(), StoreCaptureError> {
        let io_error = |source_error| StoreCaptureError::Io {
            path: source.to_path_buf(),
            source: source_error,
        };
        let source = File::open(source).map_err(io_error)?;
        let cell = self.capture_cell(FileIdentity::from(&source.metadata().map_err(io_error)?));
        let target_file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(target)
            .map_err(io_error)?;

        let result = (|| {
            let mut active = cell.active.lock();
            if active.is_some() {
                return Err(io::Error::new(
                    io::ErrorKind::WouldBlock,
                    "store capture is active",
                ));
            }
            if reflink(&source, &target_file).is_ok() {
                drop(active);
                return target_file.sync_all();
            }
            let metadata = source.metadata()?;
            let image =
                ActiveCapture::new(source.try_clone()?, target_file.try_clone()?, &metadata)?;
            let chunks = image.len_at_start.div_ceil(image.chunk_size());
            *active = Some(image);
            drop(active);
            let capture = CaptureLease(&cell);

            for chunk in 0..chunks {
                {
                    let mut active = cell.active.lock();
                    let image = active.as_mut().expect("capture lease owns the image");
                    // A failed target discards the backup without failing store writes.
                    if let Some(error) = image.failure.take() {
                        return Err(error);
                    }
                    image.copy_chunk(chunk)?;
                    parking_lot::MutexGuard::unlock_fair(active);
                }
                between_chunks();
            }
            drop(capture);
            target_file.set_len(metadata.len())?;
            target_file.sync_all()
        })();
        if result.is_err() {
            let _ = std::fs::remove_file(target);
        }
        result.map_err(io_error)
    }

    fn check_close_fault(&self) -> Result<(), CheckpointDurabilityError> {
        self.close_fault.get().cloned().map_or(Ok(()), Err)
    }
}

impl RegisteredStore {
    fn needs_persist(&self) -> bool {
        let durable = self.durable_through.load(Ordering::Acquire);
        self.deferred_begins.load(Ordering::Acquire) != durable
    }

    fn commit_durable(&self, txn: WriteTransaction) -> Result<(), CommitError> {
        // Sample with redb's write slot held. A deferred writer can begin
        // as soon as commit releases it, before we publish this advance.
        let through = self.deferred_begins.load(Ordering::Acquire);
        commit_immediate(txn)?;
        self.durable_through.fetch_max(through, Ordering::Release);
        Ok(())
    }
}

fn commit_immediate(mut txn: WriteTransaction) -> Result<(), CommitError> {
    txn.set_durability(Durability::Immediate)
        .map_err(durability_error)?;
    txn.commit()
}

fn durability_error(cause: redb::SetDurabilityError) -> StorageError {
    StorageError::Io(std::io::Error::other(cause))
}

fn store_error(path: &Path, cause: redb::Error) -> CheckpointDurabilityError {
    CheckpointDurabilityError {
        path: path.to_path_buf(),
        cause: Arc::new(cause),
    }
}

/// All store owners, including retained reads, keep this close obligation alive.
pub struct DeferredStore {
    db: Arc<Database>,
    registered: Arc<RegisteredStore>,
    checkpoint: Arc<CheckpointDurability>,
}

impl DeferredStore {
    pub fn register(
        checkpoint: &Arc<CheckpointDurability>,
        db: &Arc<Database>,
        path: &Path,
    ) -> Arc<Self> {
        let registered = Arc::new(RegisteredStore {
            db: Arc::downgrade(db),
            path: path.to_path_buf(),
            lifecycle: Mutex::new(Lifecycle::Open),
            deferred_begins: AtomicU64::new(0),
            durable_through: AtomicU64::new(0),
            #[cfg(test)]
            checkpoint_commits: AtomicU64::new(0),
        });
        let mut stores = checkpoint.stores.lock();
        stores.retain(|store| store.db.strong_count() != 0);
        stores.push(registered.clone());
        Arc::new(Self {
            db: db.clone(),
            registered,
            checkpoint: checkpoint.clone(),
        })
    }

    #[cfg(test)]
    pub fn checkpoint_commits(&self) -> u64 {
        self.registered.checkpoint_commits.load(Ordering::Relaxed)
    }
}

impl Drop for DeferredStore {
    fn drop(&mut self) {
        // Hold the database alive until the close outcome is known. A concurrent
        // checkpoint can either acquire the database or observe the outcome.
        let mut lifecycle = self.registered.lifecycle.lock();
        if self.registered.needs_persist() {
            let result = self
                .db
                .try_begin_write()
                .map_err(redb::Error::from)
                .and_then(|txn| {
                    self.registered
                        .commit_durable(txn)
                        .map_err(redb::Error::from)
                });
            if let Err(cause) = result {
                let fault = store_error(&self.registered.path, cause);
                tracing::warn!(error = %fault, "generation close could not persist commits");
                let _ = self.checkpoint.close_fault.set(fault);
            }
        }
        *lifecycle = Lifecycle::Closed;
    }
}

#[derive(Clone)]
pub enum CommitMode {
    Immediate,
    Deferred(Arc<DeferredStore>),
}

impl CommitMode {
    pub fn begin(&self, db: &Database) -> Result<WriteTransaction, TransactionError> {
        let mut txn = db.begin_write()?;
        if let Self::Deferred(store) = self {
            txn.set_durability(Durability::None)
                .map_err(durability_error)?;
            store
                .registered
                .deferred_begins
                .fetch_add(1, Ordering::Release);
        }
        Ok(txn)
    }

    pub fn commit_durable(&self, txn: WriteTransaction) -> Result<(), CommitError> {
        match self {
            Self::Immediate => commit_immediate(txn),
            Self::Deferred(store) => store.registered.commit_durable(txn),
        }
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::db::{StoreLifecycle, StoreObserver};
    use crate::MetadataDb;
    use brain_core::{CacheConsumer, CacheGrant, MemoryBudget};
    use redb::{ReadableDatabase, ReadableTable, TableDefinition};
    use std::num::NonZeroUsize;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    // A stalled capture or writer must fail the fixture.
    const THREAD_TIMEOUT: Duration = Duration::from_secs(10);
    const ROWS: TableDefinition<u64, &[u8]> = TableDefinition::new("rows");
    // The fixture spans a multi-megabyte copy with space left after the first chunk.
    const PAYLOAD_BYTES: usize = 4 * 1024 * 1024;

    struct Observer;

    impl StoreObserver for Observer {
        fn on_active(&self) {}
        fn on_quiet(&self) {}
        fn on_released(&self) {}
        fn on_close_failed(&self, _: CacheGrant, cause: &'static str) {
            panic!("fixture store could not close: {cause}");
        }
    }

    fn open_rows(checkpoint: &CheckpointDurability, path: &Path) -> Database {
        checkpoint
            .open_store(path, &Database::builder(), true, std::convert::identity)
            .unwrap()
    }

    fn commit_row(db: &Database, index: u64, value: &[u8]) {
        let mut txn = db.begin_write().unwrap();
        txn.set_durability(Durability::Immediate).unwrap();
        txn.open_table(ROWS).unwrap().insert(index, value).unwrap();
        txn.commit().unwrap();
    }

    fn capture_in_chunks(
        checkpoint: &CheckpointDurability,
        source: &Path,
        target: &Path,
        while_paused: impl FnOnce(),
    ) {
        thread::scope(|scope| {
            let (paused, arrived) = mpsc::sync_channel(0);
            let (resume, wait) = mpsc::sync_channel(0);
            let copier = scope.spawn(move || {
                let mut pause = Some((paused, wait));
                checkpoint.capture_store_with(
                    source,
                    target,
                    |_, _| Err(io::ErrorKind::Unsupported.into()),
                    || {
                        if let Some((paused, wait)) = pause.take() {
                            paused.send(()).unwrap();
                            wait.recv_timeout(THREAD_TIMEOUT)
                                .expect("resume the copier");
                        }
                    },
                )
            });
            arrived
                .recv_timeout(THREAD_TIMEOUT)
                .expect("the copier paused");
            while_paused();
            resume.send(()).unwrap();
            copier.join().unwrap().unwrap();
        });
    }

    #[test]
    fn a_store_is_on_the_capture_list_before_its_first_write() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join(brain_storage::layout::METADATA_DB_FILE);
        let target = dir.path().join("image");
        let checkpoint = Arc::new(CheckpointDurability::default());
        let db = open_rows(&checkpoint, &source);
        commit_row(&db, 0, &vec![0; PAYLOAD_BYTES]);
        drop(db);
        let before = std::fs::read(&source).unwrap();
        assert!(!checkpoint.is_on_capture_list(&source));

        capture_in_chunks(&checkpoint, &source, &target, || {
            let cache = NonZeroUsize::new(crate::page_cache::metadata_bytes()).unwrap();
            let budget = MemoryBudget::from_sensed(Some(cache.get() as u64));
            let grant = budget
                .reserve(
                    CacheConsumer::NamespaceMetadataPageCaches,
                    cache.get() as u64,
                )
                .unwrap();
            let db = MetadataDb::open_budgeted(
                &source,
                cache,
                grant,
                StoreLifecycle::new(Observer),
                &checkpoint,
            )
            .unwrap();
            assert!(checkpoint.is_on_capture_list(&source));
            drop(db);
        });

        assert_ne!(std::fs::read(&source).unwrap(), before);
        assert_eq!(std::fs::read(&target).unwrap(), before);
    }

    #[test]
    fn a_capture_image_is_the_store_at_one_instant_while_writers_continue() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("rows");
        let target = dir.path().join("image");
        let checkpoint = CheckpointDurability::default();
        let db = open_rows(&checkpoint, &source);
        commit_row(&db, 0, &vec![0; PAYLOAD_BYTES]);
        let committed = AtomicU64::new(1);

        thread::scope(|scope| {
            let (did_commit, progress) = mpsc::sync_channel(1);
            let (stop, stopped) = mpsc::channel();
            let (db, committed) = (&db, &committed);
            let writer = scope.spawn(move || {
                let mut next = 1;
                while matches!(stopped.try_recv(), Err(mpsc::TryRecvError::Empty)) {
                    commit_row(db, next, &next.to_le_bytes());
                    next += 1;
                    committed.store(next, Ordering::Release);
                    if matches!(
                        did_commit.try_send(next),
                        Err(mpsc::TrySendError::Disconnected(_))
                    ) {
                        break;
                    }
                }
            });
            progress
                .recv_timeout(THREAD_TIMEOUT)
                .expect("the writer started");
            capture_in_chunks(&checkpoint, &source, &target, || {
                let at_pause = committed.load(Ordering::Acquire);
                while progress
                    .recv_timeout(THREAD_TIMEOUT)
                    .expect("writer made progress while the capture was paused")
                    <= at_pause
                {}
            });
            stop.send(()).unwrap();
            writer.join().unwrap();
        });

        let mut image = Database::open(&target).unwrap();
        assert!(image.check_integrity().unwrap());
        let txn = image.begin_read().unwrap();
        let rows = txn.open_table(ROWS).unwrap();
        let mut count = 0;
        for row in rows.iter().unwrap() {
            assert_eq!(row.unwrap().0.value(), count);
            count += 1;
        }
        assert!(count > 1);
        assert!(count < committed.load(Ordering::Acquire));
    }

    #[test]
    fn a_capture_never_takes_the_write_slot() {
        let dir = tempfile::tempdir().unwrap();
        let source = dir.path().join("rows");
        let target = dir.path().join("image");
        let checkpoint = CheckpointDurability::default();
        let db = open_rows(&checkpoint, &source);
        commit_row(&db, 0, &vec![0; PAYLOAD_BYTES]);

        capture_in_chunks(&checkpoint, &source, &target, || {
            db.try_begin_write().unwrap().abort().unwrap();
        });
    }
}
