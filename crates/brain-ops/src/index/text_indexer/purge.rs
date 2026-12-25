//! Physical cleanup of committed text-index deletions.

use tantivy::{IndexWriter, TantivyError};
use thiserror::Error;

#[derive(Debug, PartialEq, Eq)]
pub struct PurgeOutcome {
    segments_merged: usize,
}

#[derive(Debug, Error)]
pub enum PurgeError {
    #[error("read searchable segment metadata: {0}")]
    Metas(#[source] TantivyError),
    #[error("merge segments carrying deletions: {0}")]
    Merge(#[source] TantivyError),
    #[error("garbage collect obsolete segment files: {0}")]
    Gc(#[source] TantivyError),
}

impl PurgeError {
    pub fn stage(&self) -> &'static str {
        match self {
            Self::Metas(_) => "metas",
            Self::Merge(_) => "merge",
            Self::Gc(_) => "gc",
        }
    }
}

/// Rewrite searchable segments with committed deletions and collect obsolete files.
pub fn purge_deletes(writer: &mut IndexWriter) -> Result<PurgeOutcome, PurgeError> {
    let segments: Vec<_> = writer
        .index()
        .searchable_segment_metas()
        .map_err(PurgeError::Metas)?
        .into_iter()
        .filter(|meta| meta.num_deleted_docs() > 0)
        .map(|meta| meta.id())
        .collect();
    let segments_merged = segments.len();
    if segments_merged == 0 {
        return Ok(PurgeOutcome { segments_merged });
    }

    writer.merge(&segments).wait().map_err(PurgeError::Merge)?;

    let gc = writer
        .garbage_collect_files()
        .wait()
        .map_err(PurgeError::Gc)?;
    // Tantivy reports per-file deletion failures in the GC result without their I/O errors.
    if !gc.failed_to_delete_files.is_empty() {
        return Err(PurgeError::Gc(
            std::io::Error::other(format!(
                "{} obsolete files could not be deleted",
                gc.failed_to_delete_files.len()
            ))
            .into(),
        ));
    }

    Ok(PurgeOutcome { segments_merged })
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::path::Path;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;

    use tantivy::directory::error::{DeleteError, OpenReadError, OpenWriteError};
    use tantivy::directory::{
        Directory, FileHandle, MmapDirectory, WatchCallback, WatchHandle, WritePtr,
    };
    use tantivy::merge_policy::NoMergePolicy;
    use tantivy::schema::{Field, Schema, STORED, STRING};
    use tantivy::{doc, Index, IndexSettings, Term};

    use super::*;

    const ERASED: &str = "alices-recoverable-text-752a98cf";
    const RETAINED: &str = "bobs-retained-text-983fb6d1";

    fn seeded_index(directory: impl Directory) -> (Index, IndexWriter, Field) {
        let mut schema = Schema::builder();
        let text = schema.add_text_field("text", STRING | STORED);
        let index = Index::create(directory, schema.build(), IndexSettings::default()).unwrap();
        let mut writer = index.writer_with_num_threads(1, 20_000_000).unwrap();
        writer.set_merge_policy(Box::new(NoMergePolicy));
        writer.add_document(doc!(text => ERASED)).unwrap();
        writer.add_document(doc!(text => RETAINED)).unwrap();
        writer.commit().unwrap();
        (index, writer, text)
    }

    fn commit_delete(writer: &mut IndexWriter, text: Field) {
        writer.delete_term(Term::from_field_text(text, ERASED));
        writer.commit().unwrap();
    }

    fn contains_bytes(path: &Path, marker: &str) -> bool {
        let mut found = false;
        for entry in std::fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            if entry.file_type().unwrap().is_file() {
                let bytes = std::fs::read(entry.path()).unwrap();
                found |= bytes
                    .windows(marker.len())
                    .any(|window| window == marker.as_bytes());
            }
        }
        found
    }

    #[test]
    fn purge_leaves_no_deleted_docs() {
        let root = tempfile::tempdir().unwrap();
        let (index, mut writer, text) = seeded_index(MmapDirectory::open(root.path()).unwrap());
        commit_delete(&mut writer, text);
        assert!(contains_bytes(root.path(), ERASED));
        assert_eq!(
            purge_deletes(&mut writer).unwrap(),
            PurgeOutcome { segments_merged: 1 }
        );
        let metas = index.searchable_segment_metas().unwrap();
        assert_eq!(metas.len(), 1);
        assert_eq!(metas[0].num_deleted_docs(), 0);
        assert!(!contains_bytes(root.path(), ERASED));
        assert!(contains_bytes(root.path(), RETAINED));
    }

    #[test]
    fn purge_clean_index_merges_nothing() {
        let root = tempfile::tempdir().unwrap();
        let (index, mut writer, _) = seeded_index(MmapDirectory::open(root.path()).unwrap());
        let before = index.searchable_segment_ids().unwrap();
        assert_eq!(
            purge_deletes(&mut writer).unwrap(),
            PurgeOutcome { segments_merged: 0 }
        );
        assert_eq!(index.searchable_segment_ids().unwrap(), before);
    }

    #[derive(Clone, Debug)]
    struct GcReadOnlyDirectory {
        inner: MmapDirectory,
        read_only: Arc<AtomicBool>,
    }

    impl Directory for GcReadOnlyDirectory {
        fn get_file_handle(&self, path: &Path) -> Result<Arc<dyn FileHandle>, OpenReadError> {
            self.inner.get_file_handle(path)
        }

        fn delete(&self, path: &Path) -> Result<(), DeleteError> {
            if self.read_only.load(Ordering::Relaxed) {
                return Err(DeleteError::IoError {
                    io_error: Arc::new(io::Error::from(io::ErrorKind::ReadOnlyFilesystem)),
                    filepath: path.to_owned(),
                });
            }
            self.inner.delete(path)
        }

        fn exists(&self, path: &Path) -> Result<bool, OpenReadError> {
            self.inner.exists(path)
        }

        fn open_write(&self, path: &Path) -> Result<WritePtr, OpenWriteError> {
            self.inner.open_write(path)
        }

        fn atomic_read(&self, path: &Path) -> Result<Vec<u8>, OpenReadError> {
            self.inner.atomic_read(path)
        }

        fn atomic_write(&self, path: &Path, data: &[u8]) -> io::Result<()> {
            self.inner.atomic_write(path, data)
        }

        fn sync_directory(&self) -> io::Result<()> {
            self.inner.sync_directory()
        }

        fn watch(&self, callback: WatchCallback) -> tantivy::Result<WatchHandle> {
            self.inner.watch(callback)
        }

        fn acquire_lock(
            &self,
            lock: &tantivy::directory::Lock,
        ) -> Result<tantivy::directory::DirectoryLock, tantivy::directory::error::LockError>
        {
            self.inner.acquire_lock(lock)
        }
    }

    #[test]
    fn purge_reports_gc_failure() {
        let root = tempfile::tempdir().unwrap();
        let directory = GcReadOnlyDirectory {
            inner: MmapDirectory::open(root.path()).unwrap(),
            read_only: Arc::new(AtomicBool::new(false)),
        };
        let (index, mut writer, text) = seeded_index(directory.clone());
        commit_delete(&mut writer, text);
        directory.read_only.store(true, Ordering::Relaxed);

        assert!(matches!(
            purge_deletes(&mut writer),
            Err(PurgeError::Gc(TantivyError::IoError(_)))
        ));
        assert_eq!(index.reader().unwrap().searcher().num_docs(), 1);
        assert!(contains_bytes(root.path(), ERASED));
    }
}
