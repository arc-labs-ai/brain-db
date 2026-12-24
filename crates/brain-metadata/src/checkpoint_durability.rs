//! Persists deferred commits and captures consistent shard store images.

use std::io;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::Mutex;
use redb::{CommitError, Database, Durability, StorageError, TransactionError, WriteTransaction};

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
    #[error("acquire write slot for {}: {source}", path.display())]
    Transaction {
        path: PathBuf,
        source: TransactionError,
    },
}

/// The stores a shard checkpoint or backup covers.
#[derive(Debug, Default)]
pub struct CheckpointDurability {
    stores: Mutex<Vec<Arc<RegisteredStore>>>,
    close_fault: OnceLock<CheckpointDurabilityError>,
    capture_targets: Mutex<Vec<CaptureTarget>>,
    opened: AtomicU64,
}

#[derive(Debug)]
struct CaptureTarget {
    db: Weak<Database>,
    file: FileIdentity,
    deferred: Option<Weak<RegisteredStore>>,
}

#[derive(Debug, PartialEq, Eq)]
struct FileIdentity {
    dev: u64,
    ino: u64,
}

impl FileIdentity {
    fn at(path: &Path) -> io::Result<Self> {
        let metadata = std::fs::metadata(path)?;
        Ok(Self {
            dev: metadata.dev(),
            ino: metadata.ino(),
        })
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

    /// Register the database opened at this path before admitting any writers.
    pub fn track_capture(&self, db: &Arc<Database>, path: &Path) -> io::Result<()> {
        self.register_capture(db, FileIdentity::at(path)?, None);
        Ok(())
    }

    fn register_capture(
        &self,
        db: &Arc<Database>,
        file: FileIdentity,
        deferred: Option<Weak<RegisteredStore>>,
    ) {
        let mut targets = self.capture_targets.lock();
        targets.retain(|target| target.db.strong_count() != 0);
        targets.push(CaptureTarget {
            db: Arc::downgrade(db),
            file,
            deferred,
        });
        self.opened.fetch_add(1, Ordering::Release);
    }

    /// Copy a tracked store under its write slot. Retry an unlocked copy if
    /// any store was registered during that copy.
    pub fn capture(
        &self,
        path: &Path,
        mut copy: impl FnMut() -> io::Result<()>,
    ) -> Result<(), StoreCaptureError> {
        let io_error = |source| StoreCaptureError::Io {
            path: path.to_path_buf(),
            source,
        };
        loop {
            let opened = self.opened.load(Ordering::Acquire);
            let file = FileIdentity::at(path).map_err(io_error)?;
            let db = {
                let mut targets = self.capture_targets.lock();
                targets.retain(|target| target.db.strong_count() != 0);
                targets.iter().find_map(|target| {
                    if target.file != file {
                        return None;
                    }
                    target
                        .db
                        .upgrade()
                        .map(|db| (db, target.deferred.as_ref().and_then(Weak::upgrade)))
                })
            };
            if let Some((db, deferred)) = db {
                // The deferred owner can close and flush after the copy releases
                // the write slot.
                let _lifecycle = deferred.as_ref().map(|store| store.lifecycle.lock());
                let txn = db
                    .begin_write()
                    .map_err(|source| StoreCaptureError::Transaction {
                        path: path.to_path_buf(),
                        source,
                    })?;
                let result = copy().map_err(io_error);
                drop(txn);
                return result;
            }
            copy().map_err(io_error)?;
            if self.opened.load(Ordering::Acquire) == opened {
                return Ok(());
            }
        }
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
        opened_path: &Path,
    ) -> io::Result<Arc<Self>> {
        let file = FileIdentity::at(opened_path)?;
        let registered = Arc::new(RegisteredStore {
            db: Arc::downgrade(db),
            path: path.to_path_buf(),
            lifecycle: Mutex::new(Lifecycle::Open),
            deferred_begins: AtomicU64::new(0),
            durable_through: AtomicU64::new(0),
            #[cfg(test)]
            checkpoint_commits: AtomicU64::new(0),
        });
        checkpoint.register_capture(db, file, Some(Arc::downgrade(&registered)));
        let mut stores = checkpoint.stores.lock();
        stores.retain(|store| store.db.strong_count() != 0);
        stores.push(registered.clone());
        Ok(Arc::new(Self {
            db: db.clone(),
            registered,
            checkpoint: checkpoint.clone(),
        }))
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
    use brain_storage::layout::METADATA_DB_FILE;

    #[test]
    fn a_capture_of_an_open_store_holds_its_write_slot() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(METADATA_DB_FILE);
        let db = Arc::new(Database::create(&path).unwrap());
        let checkpoint = CheckpointDurability::default();
        checkpoint.track_capture(&db, &path).unwrap();
        checkpoint
            .capture(&path, || {
                assert!(matches!(
                    db.try_begin_write(),
                    Err(TransactionError::WouldBlock)
                ));
                Ok(())
            })
            .unwrap();
        assert!(db.try_begin_write().is_ok());
    }

    #[test]
    fn a_store_opened_during_a_capture_is_copied_again_under_its_write_slot() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(METADATA_DB_FILE);
        drop(Database::create(&path).unwrap());
        let checkpoint = CheckpointDurability::default();
        let mut live: Option<Arc<Database>> = None;
        let mut copies = 0;
        checkpoint
            .capture(&path, || {
                copies += 1;
                if let Some(db) = &live {
                    assert!(matches!(
                        db.try_begin_write(),
                        Err(TransactionError::WouldBlock)
                    ));
                } else {
                    let db = Arc::new(Database::open(&path).unwrap());
                    checkpoint.track_capture(&db, &path)?;
                    live = Some(db);
                }
                Ok(())
            })
            .unwrap();
        // The first copy observes registration and the second holds its write slot.
        assert_eq!(copies, 2);
    }
}
