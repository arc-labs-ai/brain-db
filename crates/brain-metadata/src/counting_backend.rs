use std::fs::OpenOptions;
use std::ops::Bound;

use std::sync::{
    atomic::{AtomicU64, Ordering::Relaxed},
    Arc,
};

#[derive(Debug, Default)]
pub struct IoCounters {
    read_bytes: AtomicU64,
    written_bytes: AtomicU64,
    page_reads: AtomicU64,
    syncs: AtomicU64,
}

#[derive(Clone, Copy, Debug)]
pub struct IoSnapshot {
    pub read_bytes: u64,
    pub written_bytes: u64,
    pub page_reads: u64,
    pub syncs: u64,
}

impl IoCounters {
    #[must_use]
    pub fn snapshot(&self) -> IoSnapshot {
        IoSnapshot {
            read_bytes: self.read_bytes.load(Relaxed),
            written_bytes: self.written_bytes.load(Relaxed),
            page_reads: self.page_reads.load(Relaxed),
            syncs: self.syncs.load(Relaxed),
        }
    }
}
use redb::backends::FileBackend;
use redb::{BackendError, StorageBackend};

/// Creates or opens the redb file at `path` for reading and writing without
/// truncating it, with its I/O recorded in `counters`.
pub fn create_counted(
    builder: &redb::Builder,
    path: impl AsRef<std::path::Path>,
    counters: Arc<IoCounters>,
) -> Result<redb::Database, redb::DatabaseError> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(redb::DatabaseError::from)?;
    builder.create_with_backend(CountingBackend::new(FileBackend::new(file), counters))
}

#[derive(Debug)]
pub struct CountingBackend<B: StorageBackend> {
    inner: B,
    counters: Arc<IoCounters>,
}

impl<B: StorageBackend> CountingBackend<B> {
    pub fn new(inner: B, counters: Arc<IoCounters>) -> Self {
        Self { inner, counters }
    }
}

impl<B: StorageBackend> StorageBackend for CountingBackend<B> {
    fn len(&self) -> Result<u64, BackendError> {
        self.inner.len()
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(offset, out)?;
        self.counters
            .read_bytes
            .fetch_add(out.len() as u64, Relaxed);
        self.counters.page_reads.fetch_add(1, Relaxed);
        Ok(())
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.inner.set_len(len)
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        self.inner.sync_data()?;
        self.counters.syncs.fetch_add(1, Relaxed);
        Ok(())
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(offset, data)?;
        self.counters
            .written_bytes
            .fetch_add(data.len() as u64, Relaxed);
        Ok(())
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
