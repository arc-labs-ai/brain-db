//! Per-shard LLM response cache.
//!
//! ## Why a separate redb file
//!
//! The cache payload (raw LLM responses) can grow to multiple GB per
//! shard — nothing caps it by size; only the per-row TTL and the
//! sweeper bound it. Keeping it inside `metadata.redb` would slow every
//! hot-path metadata read. A separate file (`llm_cache.redb`) decouples
//! the cache's growth from the hot substrate metadata.
//!
//! ## What it holds
//!
//! Only [`scoped`]'s sealed tables. A cached provider response is derived
//! from a memory's text and can quote it back verbatim, so it is sealed under
//! the memory's subject data key and keyed by scope: erasing the subject
//! destroys the key that opens it and the key that addresses it. There is no
//! plaintext table and no unscoped one, and nothing in this crate can write
//! one.
//!
//! ## Retired plaintext tables
//!
//! An earlier build cached responses unsealed, in `llm_responses` and
//! `llm_response_ttl`, keyed by a bare content hash with no subject. A key
//! destruction could not reach those rows. [`LlmCacheDb::open`] deletes both
//! file when it finds either table and starts a fresh one, so a file written
//! by that build does not keep plaintext that this build can no longer expire.
//! Replacing the file is one step, so an interruption leaves the old file or
//! none; deleting the tables in place would leave their bytes in free pages
//! with nothing left to say they need clearing. Nothing durable is lost: every
//! row was recomputable by re-asking the model.

use std::path::{Path, PathBuf};

use brain_storage::DiskClass;
use redb::{Database, ReadTransaction, ReadableDatabase, TableHandle, WriteTransaction};

use crate::create_counted;

/// The scoped, sealed cache: `(namespace, space, subject, row, keyed digest,
/// …)` keys over ciphertext values.
pub mod scoped;

/// Tables an earlier build wrote responses to in plaintext.
const RETIRED_PLAINTEXT_TABLES: [&str; 2] = ["llm_responses", "llm_response_ttl"];

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

/// LLM-cache errors. Smaller surface than `MetadataDbError` since the
/// cache has no schema-version table, no checkpoint integration, and
/// no transaction-buffering semantics.
#[derive(thiserror::Error, Debug)]
pub enum LlmCacheError {
    #[error("opening LLM cache redb at {path}: {source}")]
    Open {
        path: PathBuf,
        #[source]
        source: redb::DatabaseError,
    },

    #[error("initializing LLM cache table: {0}")]
    Table(#[from] redb::TableError),

    #[error("listing LLM cache tables: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("transaction error: {0}")]
    Transaction(#[from] redb::TransactionError),

    #[error("commit error: {0}")]
    Commit(#[from] redb::CommitError),

    #[error("removing the LLM cache {path} that holds retired plaintext tables: {source}")]
    Remove {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// Open or create the redb file. The second database every shard opens, and so
/// the second one whose page cache is multiplied by the shard count. Sized from
/// the same process-wide decision as the metadata file, at the smaller share a
/// response cache earns.
fn create(path: &Path) -> Result<Database, LlmCacheError> {
    let mut builder = Database::builder();
    builder.set_cache_size(crate::page_cache::llm_cache_bytes());
    create_counted(&builder, path, DiskClass::Control).map_err(|source| LlmCacheError::Open {
        path: path.to_path_buf(),
        source,
    })
}

/// Whether the file still lists a table an earlier build wrote in plaintext.
/// Listed by name, so no definition of the retired rows survives here.
fn holds_retired_tables(db: &Database) -> Result<bool, LlmCacheError> {
    Ok(db
        .begin_read()?
        .list_tables()?
        .any(|handle| RETIRED_PLAINTEXT_TABLES.contains(&handle.name())))
}

// ---------------------------------------------------------------------------
// LlmCacheDb wrapper.
// ---------------------------------------------------------------------------

/// Per-shard LLM response cache.
///
/// Mirrors [`crate::db::MetadataDb`]'s `&mut self` single-writer
/// discipline: only one writer task per shard can call `write_txn`.
/// Many concurrent readers are allowed via `read_txn`.
pub struct LlmCacheDb {
    db: Database,
    path: PathBuf,
}

impl LlmCacheDb {
    /// Open or create the cache file. Idempotent — opening a
    /// pre-existing file with its tables initialized completes in
    /// microseconds.
    ///
    /// Replaces the file with an empty one if it still holds the retired
    /// plaintext tables, so none of their pages survive.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, LlmCacheError> {
        let path = path.as_ref().to_path_buf();
        let mut db = create(&path)?;
        if holds_retired_tables(&db)? {
            drop(db);
            std::fs::remove_file(&path).map_err(|source| LlmCacheError::Remove {
                path: path.clone(),
                source,
            })?;
            db = create(&path)?;
        }

        // Touch the sealed tables so they exist after open(). Idempotent:
        // redb skips the create if a table with the same name + sigs is
        // already present.
        let wtxn = db.begin_write()?;
        {
            let _ = wtxn.open_table(scoped::LLM_RESPONSES_SEALED_TABLE)?;
        }
        {
            let _ = wtxn.open_table(scoped::LLM_RESPONSE_SEALED_TTL_TABLE)?;
        }
        wtxn.commit()?;

        Ok(Self { db, path })
    }

    /// Begin a read transaction. Many can coexist (redb MVCC).
    pub fn read_txn(&self) -> Result<ReadTransaction, redb::TransactionError> {
        self.db.begin_read()
    }

    /// Begin a write transaction. `&mut self` enforces
    /// single-writer-per-shard at compile time.
    pub fn write_txn(&mut self) -> Result<WriteTransaction, redb::TransactionError> {
        self.db.begin_write()
    }

    /// Path the cache was opened from.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Escape hatch; same caveat as `MetadataDb::db` — don't call
    /// `begin_write` through this and bypass the single-writer
    /// discipline.
    #[doc(hidden)]
    #[must_use]
    pub fn db(&self) -> &Database {
        &self.db
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use redb::TableDefinition;

    fn cache_path(dir: &tempfile::TempDir) -> PathBuf {
        dir.path().join("llm_cache.redb")
    }

    #[test]
    fn open_creates_file_and_sealed_tables() {
        let dir = tempfile::tempdir().unwrap();
        let path = cache_path(&dir);
        let db = LlmCacheDb::open(&path).unwrap();
        assert!(path.exists());
        let rtxn = db.read_txn().unwrap();
        rtxn.open_table(scoped::LLM_RESPONSES_SEALED_TABLE)
            .expect("the sealed responses table exists after open");
        rtxn.open_table(scoped::LLM_RESPONSE_SEALED_TTL_TABLE)
            .expect("the sealed ttl index exists after open");
        assert_eq!(db.path(), path.as_path());
    }

    #[test]
    fn open_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let path = cache_path(&dir);
        drop(LlmCacheDb::open(&path).unwrap());
        LlmCacheDb::open(&path).expect("reopening an initialised cache succeeds");
    }

    /// A file an earlier build wrote in plaintext does not keep those rows.
    ///
    /// The retired tables hold provider responses that quote memory text and
    /// have no subject in their key, so no key destruction reaches them and
    /// nothing in this build would ever expire them. Opening the file replaces
    /// it, so no page that held them is carried over.
    #[test]
    fn opening_a_file_with_the_retired_plaintext_tables_replaces_it() {
        const RETIRED_RESPONSES: TableDefinition<'static, u32, &'static [u8]> =
            TableDefinition::new("llm_responses");
        const RETIRED_TTL: TableDefinition<'static, u64, ()> =
            TableDefinition::new("llm_response_ttl");
        let needle = b"a plaintext provider reply";

        let dir = tempfile::tempdir().unwrap();
        let path = cache_path(&dir);
        {
            let db = Database::create(&path).unwrap();
            let wtxn = db.begin_write().unwrap();
            {
                // Enough rows that a purge which only unlists the table would
                // leave the bytes in free pages.
                let mut reply = needle.to_vec();
                reply.resize(2048, b'.');
                let mut t = wtxn.open_table(RETIRED_RESPONSES).unwrap();
                for i in 0..512u32 {
                    t.insert(&i, reply.as_slice()).unwrap();
                }
                let mut ttl = wtxn.open_table(RETIRED_TTL).unwrap();
                ttl.insert(&1u64, &()).unwrap();
            }
            wtxn.commit().unwrap();
        }
        assert!(
            std::fs::read(&path)
                .unwrap()
                .windows(needle.len())
                .any(|w| w == needle),
            "the fixture must start with the plaintext on disk",
        );

        let db = LlmCacheDb::open(&path).expect("a file with retired tables still opens");
        let rtxn = db.read_txn().unwrap();
        let remaining: Vec<String> = rtxn
            .list_tables()
            .unwrap()
            .map(|h| h.name().to_string())
            .collect();
        assert!(
            !remaining
                .iter()
                .any(|n| RETIRED_PLAINTEXT_TABLES.contains(&n.as_str())),
            "retired plaintext tables must be gone: {remaining:?}",
        );
        drop(rtxn);
        drop(db);

        // Not merely unlisted: the bytes are gone from the file on disk.
        let raw = std::fs::read(&path).unwrap();
        assert!(
            !raw.windows(needle.len()).any(|w| w == needle),
            "the retired plaintext must not survive in the file's free pages",
        );
    }
}
