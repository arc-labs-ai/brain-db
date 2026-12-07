use std::fs::OpenOptions;
use std::io;
use std::ops::Bound;
use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

use brain_storage::{record_read, record_write, timed_sync, DiskClass};
use redb::backends::FileBackend;
use redb::{BackendError, StorageBackend};

/// Creates or opens the redb file at `path` for reading and writing without
/// truncating it, with its I/O counted under `class`.
pub fn create_counted(
    builder: &redb::Builder,
    path: impl AsRef<std::path::Path>,
    class: DiskClass,
) -> Result<redb::Database, redb::DatabaseError> {
    let file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(redb::DatabaseError::from)?;
    builder.create_with_backend(CountingBackend::new(FileBackend::new(file), class))
}

#[derive(Debug)]
pub struct CountingBackend<B: StorageBackend> {
    inner: B,
    class: DiskClass,
    open_mode: OpenMode,
}

#[derive(Debug)]
enum OpenMode {
    AllowEmpty,
    Existing { has_written: AtomicBool },
}

impl<B: StorageBackend> CountingBackend<B> {
    pub fn new(inner: B, class: DiskClass) -> Self {
        Self {
            inner,
            class,
            open_mode: OpenMode::AllowEmpty,
        }
    }

    /// Count I/O and refuse a zero length until the first successful nonempty write.
    /// Construction performs no I/O or allocation.
    pub fn existing(inner: B, class: DiskClass) -> Self {
        Self {
            inner,
            class,
            open_mode: OpenMode::Existing {
                has_written: AtomicBool::new(false),
            },
        }
    }
}

impl<B: StorageBackend> StorageBackend for CountingBackend<B> {
    fn len(&self) -> Result<u64, BackendError> {
        let len = self.inner.len()?;
        if let OpenMode::Existing { has_written } = &self.open_mode {
            // The marker carries no data that needs to be published to another thread.
            if len == 0 && !has_written.load(Relaxed) {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "empty redb file").into());
            }
        }
        Ok(len)
    }

    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.inner.read(offset, out)?;
        record_read(self.class, out.len());
        Ok(())
    }

    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.inner.set_len(len)
    }

    fn sync_data(&self) -> Result<(), BackendError> {
        timed_sync(self.class, || self.inner.sync_data())
    }

    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.inner.write(offset, data)?;
        if let OpenMode::Existing { has_written } = &self.open_mode {
            if !data.is_empty() && !has_written.load(Relaxed) {
                has_written.store(true, Relaxed);
            }
        }
        record_write(self.class, data.len());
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

#[cfg(test)]
mod tests {
    use std::io;
    use std::ops::Bound::{Excluded, Included};
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};

    use brain_storage::io_metrics_snapshot;
    use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};

    use super::*;

    /// A counter grows when telemetry is compiled in and stays unchanged otherwise.
    fn assert_counted(after: u64, before: u64) {
        if brain_telemetry::ENABLED {
            assert!(after > before, "counter did not grow: {before} -> {after}");
        } else {
            assert_eq!(after, before);
        }
    }

    #[test]
    fn create_counted_preserves_rows_on_reopen_and_counts_writes() {
        const TABLE: TableDefinition<u64, u64> = TableDefinition::new("counted");
        let class = DiskClass::Arena;
        let class_index = class as usize;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("counted.redb");
        let mut builder = Database::builder();
        builder.set_cache_size(1024 * 1024);

        let db = create_counted(&builder, &path, class).unwrap();
        let before = io_metrics_snapshot();
        let txn = db.begin_write().unwrap();
        txn.open_table(TABLE).unwrap().insert(1, 2).unwrap();
        txn.commit().unwrap();
        let after = io_metrics_snapshot();
        assert_counted(
            after.bytes()[class_index][1],
            before.bytes()[class_index][1],
        );
        drop(db);

        let db = create_counted(&builder, &path, class).unwrap();
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(TABLE).unwrap();
        assert_eq!(table.get(1).unwrap().unwrap().value(), 2);
    }

    #[test]
    fn database_round_trip_counts_io() {
        const TABLE: TableDefinition<u64, u64> = TableDefinition::new("counted");
        let class = DiskClass::Lexical;
        let class_index = class as usize;
        let file = tempfile::NamedTempFile::new().unwrap();
        let mut builder = Database::builder();
        builder.set_cache_size(1024 * 1024);
        let before = io_metrics_snapshot();

        let db = builder
            .create_with_backend(CountingBackend::new(
                FileBackend::new(file.reopen().unwrap()),
                class,
            ))
            .unwrap();
        let txn = db.begin_write().unwrap();
        txn.open_table(TABLE).unwrap().insert(1, 2).unwrap();
        txn.commit().unwrap();
        drop(db);

        let db = builder
            .open_read_only_with_backend(CountingBackend::new(
                FileBackend::new(std::fs::File::open(file.path()).unwrap()),
                class,
            ))
            .unwrap();
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(TABLE).unwrap();
        assert_eq!(table.get(1).unwrap().unwrap().value(), 2);

        let after = io_metrics_snapshot();
        assert_counted(
            after.bytes()[class_index][0],
            before.bytes()[class_index][0],
        );
        assert_counted(
            after.bytes()[class_index][1],
            before.bytes()[class_index][1],
        );
        assert_counted(
            after.fsync_duration()[class_index].count(),
            before.fsync_duration()[class_index].count(),
        );
    }

    #[derive(Debug, Default)]
    struct ProbeBackend {
        locked: AtomicBool,
    }

    impl StorageBackend for ProbeBackend {
        fn len(&self) -> Result<u64, BackendError> {
            unreachable!()
        }

        fn read(&self, _: u64, _: &mut [u8]) -> Result<(), BackendError> {
            Err(BackendError::Io(io::Error::other("read failed")))
        }

        fn set_len(&self, _: u64) -> Result<(), BackendError> {
            unreachable!()
        }

        fn sync_data(&self) -> Result<(), BackendError> {
            Err(BackendError::Io(io::Error::other("sync failed")))
        }

        fn write(&self, _: u64, _: &[u8]) -> Result<(), BackendError> {
            Err(BackendError::Io(io::Error::other("write failed")))
        }

        fn try_lock_range(&self, start: Bound<u64>, end: Bound<u64>) -> Result<bool, BackendError> {
            assert_eq!((start, end), (Included(7), Excluded(11)));
            Ok(!self.locked.swap(true, Relaxed))
        }

        fn unlock_range(&self, start: Bound<u64>, end: Bound<u64>) -> Result<(), BackendError> {
            assert_eq!((start, end), (Included(7), Excluded(11)));
            assert!(self.locked.swap(false, Relaxed));
            Ok(())
        }
    }

    #[test]
    fn failed_io_preserves_errors_and_metrics() {
        let class = DiskClass::Postings;
        let class_index = class as usize;
        let backend = CountingBackend::new(ProbeBackend::default(), class);
        let before = io_metrics_snapshot();

        for (result, message) in [
            (backend.read(0, &mut [0; 8]), "read failed"),
            (backend.write(0, &[0; 8]), "write failed"),
            (backend.sync_data(), "sync failed"),
        ] {
            let Err(BackendError::Io(error)) = result else {
                panic!("expected inner I/O error for {message}");
            };
            assert_eq!(error.kind(), io::ErrorKind::Other);
            assert_eq!(error.to_string(), message);
        }

        let after = io_metrics_snapshot();
        assert_eq!(after.bytes()[class_index], before.bytes()[class_index]);
        assert_eq!(
            after.page_bytes()[class_index],
            before.page_bytes()[class_index]
        );
        assert_eq!(
            after.fsync_duration()[class_index].count(),
            before.fsync_duration()[class_index].count()
        );
    }

    #[test]
    fn forwards_lock_and_unlock_ranges() {
        let backend = CountingBackend::new(ProbeBackend::default(), DiskClass::RedbRecords);
        let (start, end) = (Included(7), Excluded(11));
        assert!(backend.try_lock_range(start, end).unwrap());
        assert!(!backend.try_lock_range(start, end).unwrap());
        backend.unlock_range(start, end).unwrap();
        assert!(backend.try_lock_range(start, end).unwrap());
        backend.unlock_range(start, end).unwrap();
    }
}
