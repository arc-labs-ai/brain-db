//! `aids.cache` — the retrieval aids, in a file of their own.
//!
//! A retrieval aid is a derived vector that closes the question/statement
//! asymmetry (§4a): a generated question is embedded and indexed beside the
//! memory or statement it answers, so a question-shaped cue matches a
//! statement-shaped row. There are two families, and both live here:
//!
//! - **HyPE** — per memory, LLM-generated questions, in [`hype`].
//! - **the statement question bridge** — per statement, templated questions,
//!   in [`question`].
//!
//! ## Why a file and not a table
//!
//! §2 gives the aids `aids.cache`, outside the row store, and §4a gives the
//! reason: they are a **cache**, not data. A cache in the row store is a
//! cache in name only — it rides the row store's durability, its snapshot and
//! its deletion paths, and it cannot be dropped. In its own file it can be:
//!
//! - **the snapshot set is `rows.redb` + `vectors.arena` + `archive/`**
//!   (**I2**), and this file is none of the three, so no snapshot carries it.
//!   The arena carries slot metadata and no vectors; memory embeddings
//!   remain sealed in the row store. The aid vectors are plaintext — 1024
//!   `f32` lanes per row, and §14's physics says a stored embedding
//!   reconstructs an approximation of its source text — so a plaintext aid
//!   inside `rows.redb` would falsify §2's "a snapshot holds no plaintext
//!   index". Keeping the aid cache outside the snapshot set keeps plaintext
//!   aid vectors out of snapshots.
//! - **it is droppable**, and dropping it loses nothing the engine cannot
//!   recompute: the HyPE question TEXT is persisted in the per-memory
//!   write-artifact bundle, sealed under the row's own key
//!   ([`crate::tables::memory_artifacts`]), and a statement's questions are
//!   templated from its own row. So a rebuild needs the embedder and neither
//!   an LLM nor a network, which is the condition **I2** puts on a recovery.
//! - **an absent file is a COLD CACHE, not a compatibility fallback.** A
//!   missing or stale-format `aids.cache` is created empty and refilled by
//!   the derivation workers. That is the one "if the file is missing" branch
//!   a cache legitimately needs; there is no second read path, no migration
//!   and no dual-write anywhere in this module.
//!
//! ## What this file is NOT
//!
//! It is not durable. No WAL record describes an aid, replay writes none, and
//! a torn write costs a cache miss rather than a durability event. Nothing an
//! answer depends on is stored here: every aid hit is validated against the
//! owning row before it reaches a reader (`brain_ops`'s semantic retriever
//! filters a HyPE hit through the memory row and a bridge hit through the
//! statement row), so a stale entry is invisible rather than wrong.
//!
//! ## Format, and what happens to a stale one
//!
//! The file carries its own format stamp, independent of the row store's
//! schema version. A stamp this build does not write is not migrated and not
//! refused: the file is **deleted and recreated empty**. Refusing at open is
//! what a store of record does (§13a); dropping is what a cache does, and the
//! difference is that nothing here is the only copy of anything.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use std::sync::Arc;

use brain_core::CacheGrant;
use redb::{
    Database, ReadTransaction, ReadableDatabase, ReadableTable, TableDefinition, WriteTransaction,
};

use crate::db::{BudgetedOpen, StoreLifecycle, StoreRead};

pub mod budget;
pub mod hype;
pub mod question;
pub mod sealed;
pub mod tables;
pub mod trim;

/// The file name §2 specifies, beside the row store it was taken out of.
///
/// Defined by [`brain_storage::layout`], which is the single source of truth
/// for every production path, and re-exported here because this module is
/// what opens the file.
pub use brain_storage::layout::AIDS_CACHE_FILE;

/// The aid cache's own on-disk format.
///
/// Separate from [`crate::storage_version::CURRENT_SCHEMA_VERSION`] because
/// the two files have different failure answers: a row store at an
/// unrecognised version refuses at open, and this one is dropped.
pub const AIDS_CACHE_FORMAT: u32 = 1;

const AIDS_META_TABLE: TableDefinition<'static, &'static str, u32> =
    TableDefinition::new("__aids_meta");

const AIDS_FORMAT_KEY: &str = "aids_format";

/// Why the aid cache could not be opened.
///
/// A stale format is not one of them — that is handled by dropping the file.
/// [`Self::Database`] carrying `DatabaseAlreadyOpen` IS one of them, and
/// deliberately: contention is not corruption, and dropping a file another
/// live handle holds would unlink the inode under it.
#[derive(thiserror::Error, Debug)]
pub enum AidsCacheError {
    #[error("aid cache size {requested} bytes exceeds its grant of {granted} bytes")]
    CacheGrantTooSmall { requested: usize, granted: u64 },

    #[error("aids.cache database: {0}")]
    Database(#[from] redb::DatabaseError),
    #[error("aids.cache transaction: {0}")]
    Transaction(#[from] redb::TransactionError),
    #[error("aids.cache table: {0}")]
    Table(#[from] redb::TableError),
    #[error("aids.cache storage: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("aids.cache commit: {0}")]
    Commit(#[from] redb::CommitError),
    #[error("aids.cache io at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// One space's — in this build, one namespace's — retrieval aids.
///
/// Opened beside the row store by whoever opens the row store, and handed to
/// it with [`crate::MetadataDb::set_aids`]. A store with none attached has a
/// cold cache: aid reads return nothing and aid writes are dropped, which
/// costs ranking and never costs an answer.
pub struct AidsCache {
    db: Arc<Database>,
    lifecycle: Option<StoreLifecycle>,
    path: PathBuf,
}

impl std::fmt::Debug for AidsCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AidsCache")
            .field("path", &self.path)
            .finish()
    }
}

impl AidsCache {
    /// The page cache one space's aid store grows to before redb evicts.
    /// One store is open per opened space, so the figure multiplies by the
    /// spaces a process holds; 2 MiB keeps a few hundred aid vectors resident
    /// and leaves the rest to the file, where a miss costs ranking and never
    /// an answer.
    pub const CACHE_BYTES: usize = 2 * 1024 * 1024;

    /// Open or create the aid cache at `path` with [`Self::CACHE_BYTES`] of
    /// page cache.
    ///
    /// A file whose format stamp is not [`AIDS_CACHE_FORMAT`] — including one
    /// with no stamp at all — is removed and recreated empty. See the module
    /// docs: this is the cold-cache branch, and it is the only one.
    ///
    /// # Errors
    /// Filesystem and redb faults. A stale format is not a fault.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, AidsCacheError> {
        Self::open_with_cache(path, Self::CACHE_BYTES)
    }

    /// Open or create the aid cache at `path` with `cache_bytes` of page
    /// cache, on the same terms as [`Self::open`].
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_with_cache(
        path: impl AsRef<Path>,
        cache_bytes: usize,
    ) -> Result<Self, AidsCacheError> {
        Self::open_using(path.as_ref(), |path, create| {
            let mut builder = Database::builder();
            builder.set_cache_size(cache_bytes);
            if create {
                builder.create(path)
            } else {
                builder.open(path)
            }
        })
    }

    /// Opens an aid cache with a charge that follows the published backend's
    /// close outcome. Cold replacement attempts remain unpublished.
    pub fn open_budgeted(
        path: impl AsRef<Path>,
        cache_bytes: NonZeroUsize,
        grant: CacheGrant,
        lifecycle: StoreLifecycle,
    ) -> Result<Self, AidsCacheError> {
        if cache_bytes.get() as u64 > grant.bytes() {
            return Err(AidsCacheError::CacheGrantTooSmall {
                requested: cache_bytes.get(),
                granted: grant.bytes(),
            });
        }
        let open = BudgetedOpen::new(grant, lifecycle);
        let mut cache = Self::open_using(path.as_ref(), |path, create| {
            open.open(path, cache_bytes.get(), create)
        })?;
        cache.lifecycle = Some(open.publish());
        Ok(cache)
    }

    fn open_using(
        path: &Path,
        open: impl Fn(&Path, bool) -> Result<Database, redb::DatabaseError>,
    ) -> Result<Self, AidsCacheError> {
        let path = path.to_path_buf();
        if path.exists() {
            match Self::open_at_current_format(&path, &open) {
                Ok(Some(cache)) => return Ok(cache),
                Ok(None) => {
                    tracing::info!(
                        target: "brain_metadata::aids",
                        path = %path.display(),
                        "aids.cache is not at this build's format; dropping it and starting cold",
                    );
                    std::fs::remove_file(&path).map_err(|source| AidsCacheError::Io {
                        path: path.clone(),
                        source,
                    })?;
                }
                // CONTENTION IS NOT CORRUPTION, and this is the one branch
                // where getting that wrong destroys data. redb's lock is
                // per inode and process-wide, so a second handle on the same
                // file answers `DatabaseAlreadyOpen` — and deleting the file
                // then would unlink the inode the LIVE handle is still using,
                // leaving two divergent caches with the same name. So this
                // case propagates and the caller runs cold; only a file this
                // build cannot read AT ALL is dropped.
                Err(error @ AidsCacheError::Database(redb::DatabaseError::DatabaseAlreadyOpen)) => {
                    return Err(error);
                }
                Err(error) => {
                    // A cache that will not open is a cache, not a store of
                    // record: drop it rather than refusing the boot that
                    // needs it. The one thing not done here is to continue
                    // reading a file redb rejected.
                    tracing::warn!(
                        target: "brain_metadata::aids",
                        path = %path.display(),
                        %error,
                        "aids.cache would not open; dropping it and starting cold",
                    );
                    std::fs::remove_file(&path).map_err(|source| AidsCacheError::Io {
                        path: path.clone(),
                        source,
                    })?;
                }
            }
        }
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|source| AidsCacheError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        let db = open(&path, true)?;
        {
            let wtxn = AidWrite(db.begin_write()?);
            {
                let mut meta = wtxn.inner().open_table(AIDS_META_TABLE)?;
                meta.insert(AIDS_FORMAT_KEY, &AIDS_CACHE_FORMAT)?;
            }
            tables::materialize(&wtxn)?;
            wtxn.commit()?;
        }
        Ok(Self {
            db: Arc::new(db),
            lifecycle: None,
            path,
        })
    }

    /// The aid cache that belongs beside the row store at `row_store`.
    ///
    /// # Errors
    /// As [`Self::open`].
    pub fn open_beside(row_store: &Path) -> Result<Self, AidsCacheError> {
        Self::open(brain_storage::layout::aids_cache_beside(row_store))
    }

    /// `Ok(Some(_))` when the file opens at this build's format, `Ok(None)`
    /// when it opens at another one.
    fn open_at_current_format(
        path: &Path,
        open: impl Fn(&Path, bool) -> Result<Database, redb::DatabaseError>,
    ) -> Result<Option<Self>, AidsCacheError> {
        let db = open(path, false)?;
        let stamped = {
            let rtxn = db.begin_read()?;
            match rtxn.open_table(AIDS_META_TABLE) {
                Ok(meta) => meta.get(AIDS_FORMAT_KEY)?.map(|v| v.value()),
                Err(redb::TableError::TableDoesNotExist(_)) => None,
                Err(e) => return Err(e.into()),
            }
        };
        if stamped != Some(AIDS_CACHE_FORMAT) {
            return Ok(None);
        }
        {
            let wtxn = AidWrite(db.begin_write()?);
            tables::materialize(&wtxn)?;
            wtxn.commit()?;
        }
        Ok(Some(Self {
            db: Arc::new(db),
            lifecycle: None,
            path: path.to_path_buf(),
        }))
    }

    /// Where this cache lives.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// A read transaction over the aid cache.
    ///
    /// Returns [`AidRead`], not a bare [`ReadTransaction`], and that is the
    /// whole point of the type: an aid op takes an aid transaction, so the row
    /// store's transaction cannot be handed to one. Before the wrapper
    /// existed, every aid op took a `&redb::WriteTransaction` and a caller
    /// that passed the row store's would compile and write the aid tables
    /// back into `metadata.redb` — the move would have been a rename with a
    /// silent second home. The exclusion from the row store is therefore
    /// enforced by the compiler rather than by a list someone has to keep.
    ///
    /// # Errors
    /// redb failure.
    pub fn read_txn(&self) -> Result<AidRead, AidsCacheError> {
        Ok(AidRead(StoreRead::begin(
            &self.db,
            self.lifecycle.as_ref(),
        )?))
    }

    /// A write transaction over the aid cache.
    ///
    /// Never the row store's transaction: the two files commit separately, so
    /// an aid write and the row write it describes are not atomic. That is
    /// what a cache buys, and it is safe in one direction only — a reader
    /// validates every aid hit against the owning row, so a stale aid is
    /// ignored and a missing aid is a cache miss.
    ///
    /// # Errors
    /// redb failure.
    pub fn write_txn(&self) -> Result<AidWrite, AidsCacheError> {
        Ok(AidWrite(self.db.begin_write()?))
    }

    /// Drop every aid in this cache, leaving the file in place and empty.
    ///
    /// What a space purge uses: the aid vectors are plaintext, so a purge that
    /// destroyed the space key and left them would leave §14's ghost vectors
    /// behind. Returns the number of rows removed.
    ///
    /// # Errors
    /// redb failure.
    pub fn clear(&self) -> Result<usize, AidsCacheError> {
        let wtxn = AidWrite(self.db.begin_write()?);
        let removed = tables::clear_all(&wtxn)?;
        wtxn.commit()?;
        Ok(removed)
    }

    /// How many aid rows this cache holds, across both families.
    ///
    /// # Errors
    /// redb failure.
    pub fn len(&self) -> Result<usize, AidsCacheError> {
        let rtxn = self.read_txn()?;
        tables::count_all(&rtxn)
    }

    /// Whether this cache is cold.
    ///
    /// # Errors
    /// redb failure.
    pub fn is_empty(&self) -> Result<bool, AidsCacheError> {
        Ok(self.len()? == 0)
    }
}

/// A read transaction over `aids.cache`, and nothing else.
///
/// The row store's [`redb::ReadTransaction`] cannot be turned into one, so an
/// aid read cannot be pointed at `metadata.redb` by accident.
pub struct AidRead(StoreRead);

impl AidRead {
    /// The underlying transaction, for a caller that opens an aid table
    /// directly — the boot rebuild and the tests that count rows.
    ///
    /// Exposing it re-opens nothing: the hole the wrapper closes is passing
    /// the ROW STORE's transaction to an aid op, and no `&ReadTransaction` can
    /// become an `AidRead`. This direction only lets a caller read the file it
    /// already has in hand.
    #[must_use]
    pub fn inner(&self) -> &ReadTransaction {
        &self.0
    }
}

/// A write transaction over `aids.cache`, and nothing else.
///
/// Committed on its own, never with the row-store write it describes: §4a's
/// aids are a cache, and the price of a cache in its own file is that the two
/// commits are independent.
pub struct AidWrite(WriteTransaction);

impl AidWrite {
    /// The underlying transaction, for a caller that opens an aid table
    /// directly. See [`AidRead::inner`] for why this is not the hole the
    /// wrapper closes.
    #[must_use]
    pub fn inner(&self) -> &WriteTransaction {
        &self.0
    }

    /// Commit the aid writes.
    ///
    /// # Errors
    /// redb failure.
    pub fn commit(self) -> Result<(), AidsCacheError> {
        self.0.commit()?;
        Ok(())
    }
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;

    /// Both the create path and the current-format reopen path hand redb the
    /// configured cache: a cache far below the workload evicts on each, and
    /// the same workload at redb's default does not.
    #[test]
    fn the_configured_cache_is_the_one_redb_enforces_on_create_and_reopen() {
        use crate::page_cache::eviction_probe;
        const TINY: usize = 64 * 1024;
        const WORKLOAD: u64 = 2 * 1024 * 1024;
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(AIDS_CACHE_FILE);
        assert_eq!(
            eviction_probe::control_evictions(&dir.path().join("control.redb"), WORKLOAD),
            0
        );
        let created = AidsCache::open_with_cache(&path, TINY).expect("create");
        assert!(eviction_probe::evictions_after_writing(&created.db, WORKLOAD) > 0);
        drop(created);
        let reopened = AidsCache::open_with_cache(&path, TINY).expect("reopen");
        assert!(eviction_probe::evictions_after_writing(&reopened.db, WORKLOAD) > 0);
    }

    /// `open` passes [`AidsCache::CACHE_BYTES`]: a workload four times that
    /// size evicts through it.
    #[test]
    fn open_runs_with_the_documented_cache() {
        use crate::page_cache::eviction_probe;
        const { assert!(AidsCache::CACHE_BYTES < 1024 * 1024 * 1024) };
        let dir = tempfile::tempdir().unwrap();
        let cache = AidsCache::open(dir.path().join(AIDS_CACHE_FILE)).expect("open");
        let workload = 4 * AidsCache::CACHE_BYTES as u64;
        assert_eq!(
            eviction_probe::control_evictions(&dir.path().join("control.redb"), workload),
            0
        );
        assert!(eviction_probe::evictions_after_writing(&cache.db, workload) > 0);
    }

    #[test]
    fn a_fresh_cache_is_stamped_and_cold() {
        let dir = tempfile::tempdir().unwrap();
        let cache = AidsCache::open(dir.path().join(AIDS_CACHE_FILE)).expect("open");
        assert!(cache.is_empty().unwrap(), "a fresh aid cache holds nothing");
        assert!(cache.path().ends_with(AIDS_CACHE_FILE));
    }

    #[test]
    fn the_cache_lands_beside_the_row_store_it_came_out_of() {
        let dir = tempfile::tempdir().unwrap();
        let row_store = dir.path().join("metadata.redb");
        let cache = AidsCache::open_beside(&row_store).expect("open");
        assert_eq!(cache.path(), dir.path().join(AIDS_CACHE_FILE));
    }

    #[test]
    fn a_stale_format_stamp_drops_the_cache_rather_than_refusing() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(AIDS_CACHE_FILE);
        {
            let cache = AidsCache::open(&path).expect("open");
            let wtxn = cache.write_txn().unwrap();
            hype::hype_vector_put(
                &wtxn,
                brain_core::MemoryId::pack(1, 7, 0),
                0,
                &[0.5; brain_core::VECTOR_DIM],
            )
            .unwrap();
            wtxn.commit().unwrap();
            assert_eq!(cache.len().unwrap(), 1);
            // Stamp a format this build does not write.
            let wtxn = cache.write_txn().unwrap();
            {
                let mut meta = wtxn.inner().open_table(AIDS_META_TABLE).unwrap();
                meta.insert(AIDS_FORMAT_KEY, &(AIDS_CACHE_FORMAT + 1))
                    .unwrap();
            }
            wtxn.commit().unwrap();
        }
        let reopened = AidsCache::open(&path).expect("a stale cache opens cold, never refuses");
        assert!(
            reopened.is_empty().unwrap(),
            "a cache at another format is dropped, not migrated and not refused",
        );
    }

    /// A second handle on a live aid cache is REFUSED, and the file is left
    /// where it is.
    ///
    /// The one branch in `open` whose failure mode is destructive: redb's lock
    /// is per inode and process-wide, so a concurrent open answers
    /// `DatabaseAlreadyOpen`, and treating that as "a cache this build cannot
    /// read" would unlink the inode the live handle is still writing through.
    /// The caller runs cold instead, which is what `NamespaceStores::get`
    /// logs.
    #[test]
    fn a_contended_cache_is_refused_rather_than_dropped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(AIDS_CACHE_FILE);
        let held = AidsCache::open(&path).expect("first open");
        let wtxn = held.write_txn().unwrap();
        hype::hype_vector_put(
            &wtxn,
            brain_core::MemoryId::pack(1, 3, 0),
            0,
            &[0.75; brain_core::VECTOR_DIM],
        )
        .unwrap();
        wtxn.commit().unwrap();

        let second = AidsCache::open(&path);
        assert!(
            second.is_err(),
            "a second handle must be refused, not handed a fresh empty file",
        );
        assert!(path.is_file(), "and the live file must still be there");
        assert_eq!(
            held.len().unwrap(),
            1,
            "with the row the live handle wrote still in it",
        );
    }

    #[test]
    fn clear_empties_both_aid_families() {
        let dir = tempfile::tempdir().unwrap();
        let cache = AidsCache::open(dir.path().join(AIDS_CACHE_FILE)).expect("open");
        let wtxn = cache.write_txn().unwrap();
        hype::hype_vector_put(
            &wtxn,
            brain_core::MemoryId::pack(1, 1, 0),
            0,
            &[0.1; brain_core::VECTOR_DIM],
        )
        .unwrap();
        hype::hype_generation_put(
            &wtxn,
            brain_core::MemoryId::pack(1, 1, 0),
            hype::HypeGeneration::current([3u8; 32]),
        )
        .unwrap();
        question::statement_question_put(
            &wtxn,
            brain_core::StatementId::from_bytes([9u8; 16]),
            0,
            brain_core::Slot::Object,
            &[0.2; brain_core::VECTOR_DIM],
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(cache.len().unwrap(), 3);
        assert_eq!(cache.clear().unwrap(), 3);
        assert!(cache.is_empty().unwrap(), "a purge leaves no aid behind");
    }

    /// The generation gate dies with the vectors it gates, so a dropped cache
    /// genuinely refills.
    ///
    /// A gate that outlived the file would report the aids already generated
    /// for a memory whose vectors are gone, and nothing would ever derive them
    /// again — which would make the aids something other than a cache.
    #[test]
    fn dropping_the_file_takes_the_generation_gate_with_the_vectors() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(AIDS_CACHE_FILE);
        let id = brain_core::MemoryId::pack(1, 5, 0);
        let input = [4u8; 32];
        {
            let cache = AidsCache::open(&path).expect("open");
            let wtxn = cache.write_txn().unwrap();
            hype::hype_vector_put(&wtxn, id, 0, &[0.3; brain_core::VECTOR_DIM]).unwrap();
            hype::hype_generation_put(&wtxn, id, hype::HypeGeneration::current(input)).unwrap();
            wtxn.commit().unwrap();
            let rtxn = cache.read_txn().unwrap();
            assert!(
                hype::hype_generation_is_current(&rtxn, id, input).unwrap(),
                "the gate is closed while the vectors are there",
            );
        }

        std::fs::remove_file(&path).unwrap();

        let cache = AidsCache::open(&path).expect("a dropped cache reopens cold");
        let rtxn = cache.read_txn().unwrap();
        assert!(
            !hype::hype_has_vectors(&rtxn, id).unwrap(),
            "the vectors went with the file",
        );
        assert!(
            !hype::hype_generation_is_current(&rtxn, id, input).unwrap(),
            "and so did the gate, so traffic regenerates the aid",
        );
    }
}
