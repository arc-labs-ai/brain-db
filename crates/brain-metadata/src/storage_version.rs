//! Schema version tracking for the redb metadata store.
//!
//! Every redb file written by `brain-metadata` carries a singleton
//! `__schema_meta` table whose rows record the schema and sealed-format stamps
//! the file was written against. [`open_or_init_schema`] is the entry point:
//!
//! - **Fresh DB** (table absent): writes [`CURRENT_SCHEMA_VERSION`].
//! - **Matching stamp**: returns the stored schema stamp.
//! - **Incompatible older stamp**: returns [`SchemaError::SchemaTooOld`]. The
//!   file is refused at open and requires a fresh data directory.
//! - **Incompatible newer stamp**: returns [`SchemaError::SchemaVersionTooNew`].
//!   The binary cannot read that file.
//!
//! ## One schema stamp for the whole file
//!
//! The single `__schema_meta` row covers every table in the file. They
//! ship from the same crate and co-evolve: bumping one table's format
//! bumps the file's.
//!
//! Internal "private" tables get an underscore-prefixed name; the
//! domain tables never use that prefix.
//!
//! ## Sealed payloads have an independent format stamp
//!
//! A table that seals payloads has a second way to become unreadable that
//! the schema stamp does not describe: the AEAD associated data can
//! change without any redb type or key layout changing. Every such store
//! therefore carries [`SEALED_FORMAT_KEY`] in the same `__schema_meta`
//! singleton, checked by [`open_or_init_sealed_format`]. An incompatible
//! sealed-format stamp is refused at open rather than failing per row.
//!
//! The two stamps are separate rows because they name different causes:
//! a schema mismatch means a row cannot be decoded, and a sealed-format
//! mismatch means a row decodes and its payload cannot be opened. A
//! reader who cannot tell them apart looks for the wrong fault.

use redb::{Database, ReadTransaction, ReadableDatabase, ReadableTable, TableDefinition};

pub mod space_stamp;

pub const SPACE_RECORDS_OWNER_STAMP_VERSION: u32 = 1;
pub const SPACE_RECORDS_OWNER_STAMP_LENGTH: usize = 68;

#[derive(Debug, thiserror::Error)]
pub enum SpaceRecordsOwnerStampError {
    #[error(
        "space records owner stamp has length {0}; expected {}",
        SPACE_RECORDS_OWNER_STAMP_LENGTH
    )]
    Length(usize),
    #[error("space records owner stamp version {0} is unsupported")]
    Version(u32),
    #[error("space records owner stamp disagrees with authenticated scope or binding")]
    Mismatch,
}

/// Exact records format bound to an authenticated point-in-time key snapshot.
/// This stamp grants no ongoing key/lifecycle authority.
#[derive(Debug)]
pub struct SpaceRecordsOwnerStamp {
    snapshot: crate::GenerationKeySnapshot,
}

impl SpaceRecordsOwnerStamp {
    #[must_use]
    pub fn from_snapshot(snapshot: crate::GenerationKeySnapshot) -> Self {
        Self { snapshot }
    }

    #[must_use]
    pub fn identity(&self) -> brain_storage::SpaceIdentity {
        self.snapshot.identity()
    }

    #[must_use]
    pub fn binding(&self) -> brain_crypto::GenerationBindingId {
        self.snapshot.binding()
    }

    #[must_use]
    pub fn to_bytes(&self) -> [u8; SPACE_RECORDS_OWNER_STAMP_LENGTH] {
        let identity = self.identity();
        let mut bytes = [0; SPACE_RECORDS_OWNER_STAMP_LENGTH];
        bytes[..4].copy_from_slice(&SPACE_RECORDS_OWNER_STAMP_VERSION.to_le_bytes());
        bytes[4..20].copy_from_slice(identity.namespace().as_bytes());
        bytes[20..36].copy_from_slice(identity.space().0.as_bytes());
        bytes[36..52].copy_from_slice(identity.generation().as_bytes());
        bytes[52..].copy_from_slice(self.binding().as_bytes());
        bytes
    }

    pub fn require_exact(&self, bytes: &[u8]) -> Result<(), SpaceRecordsOwnerStampError> {
        if bytes.len() != SPACE_RECORDS_OWNER_STAMP_LENGTH {
            return Err(SpaceRecordsOwnerStampError::Length(bytes.len()));
        }
        let mut version = [0; 4];
        version.copy_from_slice(&bytes[..4]);
        let version = u32::from_le_bytes(version);
        if version != SPACE_RECORDS_OWNER_STAMP_VERSION {
            return Err(SpaceRecordsOwnerStampError::Version(version));
        }
        if bytes != self.to_bytes().as_slice() {
            return Err(SpaceRecordsOwnerStampError::Mismatch);
        }
        Ok(())
    }
}

/// The opaque schema stamp accepted by this build. Every redb file carries
/// the stamp for its row layout and indexes. A different stamp is refused
/// before the database is returned to callers; incompatible files require a
/// fresh data directory.
/// Version 7 adds `subject_postings`, `subject_names` and `subject_names_by_entity`.
/// Version 7 also includes the four statement-vector tables (`__space_statement_embed_queue`,
/// `__space_statement_vectors`, `__space_statement_vector_placements` and
/// `__space_statement_vector_meta`), the statement WAL body tag, the
/// `statement_embedding` frame class, and the five-kind work-hint row.
pub const CURRENT_SCHEMA_VERSION: u32 = 7;

/// Singleton key inside [`SCHEMA_META_TABLE`].
pub const SCHEMA_VERSION_KEY: &str = "schema_version";

/// Table tracking the on-disk schema version.
pub const SCHEMA_META_TABLE: TableDefinition<'static, &'static str, u32> =
    TableDefinition::new("__schema_meta");

/// The opaque authenticated-binding stamp accepted by this build. It is
/// owned by `brain-crypto`; metadata checks it before any sealed row is read.
/// A different stamp is refused because those ciphertexts cannot be opened
/// under this build's binding. The operator must use a fresh data directory.
pub const CURRENT_SEALED_FORMAT: u32 = brain_crypto::BINDING_FORMAT + 1;

/// Singleton key inside [`SCHEMA_META_TABLE`] recording the sealed-payload
/// format the store's ciphertexts are bound to.
pub const SEALED_FORMAT_KEY: &str = "sealed_format";

/// Errors returned by [`open_or_init_schema`].
#[derive(thiserror::Error, Debug)]
pub enum SchemaError {
    #[error("redb error: {0}")]
    Redb(#[from] redb::Error),

    #[error("redb transaction error: {0}")]
    Transaction(#[from] redb::TransactionError),

    #[error("redb commit error: {0}")]
    Commit(#[from] redb::CommitError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("existing space records have no schema-version stamp")]
    MissingSchemaStamp,

    #[error("existing space records have no sealed-format stamp")]
    MissingSealedStamp,

    #[error(
        "schema stamp {found} is newer than this binary supports ({supported}); \
         upgrade the substrate or restore from a compatible backup"
    )]
    SchemaVersionTooNew { found: u32, supported: u32 },

    #[error(
        "schema stamp {found} is incompatible with this build's required stamp {current}; \
         delete the data directory and start with a fresh store."
    )]
    SchemaTooOld { found: u32, current: u32 },

    /// The store's sealed payloads are bound to an incompatible authenticated
    /// encoding, so none of them can be opened.
    ///
    /// Distinct from a wrong key and from a tampered row on purpose. A
    /// `brain_crypto::CryptoError::OpenFailed` is deliberately coarse — it
    /// cannot tell those two apart, and must not — so a whole-store format
    /// break with no version of its own would report itself as one of them,
    /// once per row, and send the reader hunting a key problem that does not
    /// exist.
    #[error(
        "sealed-format stamp {found} is incompatible with this build's required stamp {current}; \
         payloads are refused before row reads, distinct from an individual wrong key or tampered row. \
         Delete the data directory and start with a fresh store."
    )]
    SealedFormatTooOld { found: u32, current: u32 },

    #[error(
        "this store holds sealed payloads but carries no sealed-format stamp. The stamp is \
         written before any payload is sealed, so a store in this state was interrupted \
         between its first seal and its stamp. It is refused rather than stamped at the \
         current format, because stamping it would claim a binding its existing payloads \
         were never sealed under. Delete the data directory and start with a fresh store."
    )]
    SealedFormatUnstamped,

    /// The stored stamp does not match this build's supported format.
    #[error(
        "sealed-format stamp {found} is incompatible with this build's supported stamp {supported}; \
         use a compatible build or start with a fresh data directory."
    )]
    SealedFormatTooNew { found: u32, supported: u32 },
}

/// Validate both exact stamps on existing space records without writing or
/// interpreting an absent stamp as an empty store.
pub fn require_existing_space_stamps(txn: &ReadTransaction) -> Result<u32, SchemaError> {
    let table = match txn.open_table(SCHEMA_META_TABLE) {
        Ok(table) => table,
        Err(redb::TableError::TableDoesNotExist(_)) => return Err(SchemaError::MissingSchemaStamp),
        Err(error) => return Err(error.into()),
    };
    let schema = table
        .get(SCHEMA_VERSION_KEY)?
        .ok_or(SchemaError::MissingSchemaStamp)?
        .value();
    if schema > CURRENT_SCHEMA_VERSION {
        return Err(SchemaError::SchemaVersionTooNew {
            found: schema,
            supported: CURRENT_SCHEMA_VERSION,
        });
    }
    if schema < CURRENT_SCHEMA_VERSION {
        return Err(SchemaError::SchemaTooOld {
            found: schema,
            current: CURRENT_SCHEMA_VERSION,
        });
    }
    let sealed = table
        .get(SEALED_FORMAT_KEY)?
        .ok_or(SchemaError::MissingSealedStamp)?
        .value();
    if sealed > CURRENT_SEALED_FORMAT {
        return Err(SchemaError::SealedFormatTooNew {
            found: sealed,
            supported: CURRENT_SEALED_FORMAT,
        });
    }
    if sealed < CURRENT_SEALED_FORMAT {
        return Err(SchemaError::SealedFormatTooOld {
            found: sealed,
            current: CURRENT_SEALED_FORMAT,
        });
    }
    Ok(schema)
}

/// Read the schema version from `db`, or initialize it on a fresh DB.
///
/// See the module docs for behavior across the four cases (fresh, same,
/// older, newer).
pub fn open_or_init_schema(db: &Database) -> Result<u32, SchemaError> {
    // Peek with a read transaction first to decide fresh vs existing.
    let mut fresh = false;
    let stored_version = {
        let rtxn = db.begin_read()?;
        match rtxn.open_table(SCHEMA_META_TABLE) {
            Ok(table) => match table.get(SCHEMA_VERSION_KEY)? {
                Some(stored) => Some(stored.value()),
                // Meta table exists but key is missing — treat as fresh.
                None => {
                    fresh = true;
                    None
                }
            },
            Err(redb::TableError::TableDoesNotExist(_)) => {
                fresh = true;
                None
            }
            Err(e) => return Err(e.into()),
        }
    };

    if let Some(v) = stored_version {
        if v > CURRENT_SCHEMA_VERSION {
            return Err(SchemaError::SchemaVersionTooNew {
                found: v,
                supported: CURRENT_SCHEMA_VERSION,
            });
        }
        if v < CURRENT_SCHEMA_VERSION {
            // A schema mismatch is refused; callers only receive stores
            // written against this build's layout.
            return Err(SchemaError::SchemaTooOld {
                found: v,
                current: CURRENT_SCHEMA_VERSION,
            });
        }
    }

    // Single write-txn does both jobs: stamp the version (if fresh) and
    // materialize the tables `materialize_all_tables` lists. Running it
    // on every open keeps that set present from byte zero; tables it
    // omits are created by their first write.
    let wtxn = db.begin_write()?;
    {
        let mut table = wtxn.open_table(SCHEMA_META_TABLE)?;
        if fresh {
            table.insert(SCHEMA_VERSION_KEY, &CURRENT_SCHEMA_VERSION)?;
        }
    }
    crate::tables::materialize_all_tables(&wtxn)?;
    wtxn.commit()?;

    // The sealed-payload gate. Runs after the tables exist so the question
    // "does this store already hold a sealed payload" can be asked of the
    // tables themselves, and before any caller is handed the database, so no
    // payload is ever decrypted under a binding the store was not sealed
    // with.
    //
    // The sealed row tables are entity mentions, texts, and memory artifacts.
    // Embeddings live in frames and do not participate in this row-payload gate.
    // A store whose every memory was hard-forgotten has empty text and artifact
    // tables while its dedup MAC keys survive. Folding this into the
    // clause above would stamp such a store current and then fail per row, so
    // each sealed table answers for itself.
    let holds_sealed = crate::tables::entity_mention::holds_sealed_mentions(db)?
        || crate::tables::memory_payload::holds_sealed_memory_payloads(db)?
        || crate::tables::fingerprint::holds_sealed_dedup_keys(db)?
        || crate::tables::lexical_postings::holds_sealed_lexical_key(db)?;
    open_or_init_sealed_format(db, holds_sealed)?;

    if fresh {
        tracing::debug!(
            schema_version = CURRENT_SCHEMA_VERSION,
            "initialized brain-metadata schema"
        );
    } else {
        tracing::debug!(
            schema_version = CURRENT_SCHEMA_VERSION,
            "opened brain-metadata at existing schema"
        );
    }
    Ok(CURRENT_SCHEMA_VERSION)
}

/// Check the store's sealed-payload format, or stamp it on a store that has
/// nothing sealed yet.
///
/// Mirrors the keystore's `STATE_FORMAT` rule: a store bound to any other
/// format is refused, named, and not migrated. The caller answers one local
/// question — whether the store already holds a sealed payload — because
/// only the caller knows which of its tables seal.
///
/// Four cases:
///
/// - **Stamped, current**: returns [`CURRENT_SEALED_FORMAT`].
/// - **Stamped, older**: [`SchemaError::SealedFormatTooOld`].
/// - **Stamped, newer**: [`SchemaError::SealedFormatTooNew`].
/// - **Unstamped**: stamps the current format when `holds_sealed_rows` is
///   false, because a store with nothing sealed is bound to no format and
///   every payload it goes on to hold will be sealed by this build. When it
///   is true, the store holds payloads sealed under a binding no stamp
///   names — a store interrupted between its first seal and its stamp — and
///   is refused as [`SchemaError::SealedFormatUnstamped`] rather than
///   stamped at a binding its existing payloads were never sealed under.
///
/// The refusal is a property of the stamp and never of a row, so it does not
/// depend on which row a reader would have reached first, and it fires on a
/// store whose rows would all have opened cleanly had the stamp matched.
///
/// # Errors
/// [`SchemaError`] on a redb failure, or one of the two format refusals.
pub fn open_or_init_sealed_format(
    db: &Database,
    holds_sealed_rows: bool,
) -> Result<u32, SchemaError> {
    let stored = {
        let rtxn = db.begin_read()?;
        match rtxn.open_table(SCHEMA_META_TABLE) {
            Ok(table) => table.get(SEALED_FORMAT_KEY)?.map(|v| v.value()),
            Err(redb::TableError::TableDoesNotExist(_)) => None,
            Err(e) => return Err(e.into()),
        }
    };

    match stored {
        Some(v) if v > CURRENT_SEALED_FORMAT => Err(SchemaError::SealedFormatTooNew {
            found: v,
            supported: CURRENT_SEALED_FORMAT,
        }),
        Some(v) if v < CURRENT_SEALED_FORMAT => Err(SchemaError::SealedFormatTooOld {
            found: v,
            current: CURRENT_SEALED_FORMAT,
        }),
        Some(v) => Ok(v),
        None if holds_sealed_rows => Err(SchemaError::SealedFormatUnstamped),
        None => {
            let wtxn = db.begin_write()?;
            {
                let mut table = wtxn.open_table(SCHEMA_META_TABLE)?;
                table.insert(SEALED_FORMAT_KEY, &CURRENT_SEALED_FORMAT)?;
            }
            wtxn.commit()?;
            Ok(CURRENT_SEALED_FORMAT)
        }
    }
}

/// Whether `db` carries a sealed-payload format stamp at all.
///
/// Exposed so a store's own open path can report what it refused on, and so
/// a test can prove the stamp is written rather than assumed.
///
/// # Errors
/// [`SchemaError`] on a redb failure.
pub fn stored_sealed_format(db: &Database) -> Result<Option<u32>, SchemaError> {
    let rtxn = db.begin_read()?;
    match rtxn.open_table(SCHEMA_META_TABLE) {
        Ok(table) => Ok(table.get(SEALED_FORMAT_KEY)?.map(|v| v.value())),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(None),
        Err(e) => Err(e.into()),
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

// redb internally uses mmap, which miri doesn't shim. Gate the test module
// behind `not(miri)` (consistent with brain-storage's pattern).
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use redb::Database;
    use std::path::PathBuf;

    /// A sealed-format stamp one below the current binding.
    ///
    /// Nothing writes this: a store is always stamped at the current format.
    /// Defined against it so these tests keep meaning "older" if the binding
    /// ever moves forward again.
    const OLDER_THAN_CURRENT: u32 = CURRENT_SEALED_FORMAT - 1;

    fn fresh_db(dir: &tempfile::TempDir) -> (Database, PathBuf) {
        let path = dir.path().join("test.redb");
        let db = Database::create(&path).expect("create redb");
        (db, path)
    }

    #[test]
    fn fresh_db_initializes_at_current_version() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _) = fresh_db(&dir);
        let v = open_or_init_schema(&db).unwrap();
        assert_eq!(v, CURRENT_SCHEMA_VERSION);
    }

    #[test]
    fn reopen_reads_existing_version() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");

        // Initialize then drop.
        {
            let db = Database::create(&path).unwrap();
            assert_eq!(open_or_init_schema(&db).unwrap(), CURRENT_SCHEMA_VERSION);
        }
        // Reopen; same version observed.
        let db = Database::open(&path).unwrap();
        let v = open_or_init_schema(&db).unwrap();
        assert_eq!(v, CURRENT_SCHEMA_VERSION);
    }

    #[test]
    fn future_version_refuses_to_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");

        // Hand-write a future version (current + 1) into the singleton.
        let future = CURRENT_SCHEMA_VERSION + 1;
        {
            let db = Database::create(&path).unwrap();
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(SCHEMA_META_TABLE).unwrap();
                t.insert(SCHEMA_VERSION_KEY, &future).unwrap();
            }
            wtxn.commit().unwrap();
        }

        let db = Database::open(&path).unwrap();
        let err = open_or_init_schema(&db).unwrap_err();
        match err {
            SchemaError::SchemaVersionTooNew { found, supported } => {
                assert_eq!(found, future);
                assert_eq!(supported, CURRENT_SCHEMA_VERSION);
            }
            other => panic!("expected SchemaVersionTooNew, got {other:?}"),
        }
    }

    #[test]
    fn older_schema_stamp_refuses_to_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        let older = CURRENT_SCHEMA_VERSION - 1;

        {
            let db = Database::create(&path).unwrap();
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(SCHEMA_META_TABLE).unwrap();
                t.insert(SCHEMA_VERSION_KEY, &older).unwrap();
            }
            wtxn.commit().unwrap();
        }

        let err = crate::MetadataDb::open(&path).unwrap_err();
        match err {
            crate::MetadataDbError::Schema(SchemaError::SchemaTooOld { found, current }) => {
                assert_eq!(found, older);
                assert_eq!(current, CURRENT_SCHEMA_VERSION);
            }
            other => panic!("expected SchemaTooOld, got {other:?}"),
        }
    }

    #[test]
    fn schema_six_store_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let (db, path) = fresh_db(&dir);
        let txn = db.begin_write().unwrap();
        txn.open_table(SCHEMA_META_TABLE)
            .unwrap()
            .insert(SCHEMA_VERSION_KEY, &6)
            .unwrap();
        txn.commit().unwrap();
        drop(db);

        let result = crate::MetadataDb::open(&path);
        assert!(
            matches!(
                result,
                Err(crate::MetadataDbError::Schema(SchemaError::SchemaTooOld {
                    found: 6,
                    current: 7,
                }))
            ),
            "expected schema 6 to be refused by schema 7, got {result:?}"
        );
    }

    // -----------------------------------------------------------------
    // The sealed-payload format.
    // -----------------------------------------------------------------

    use crate::tables::entity_mention::{
        EntityMentionRow, MentionIdentity, MentionSeal, MentionSequence, SubjectId,
        ENTITY_MENTIONS_TABLE,
    };

    /// One mention row, sealed under a throwaway key. Its payload is only
    /// ever asked whether it exists, so the key is irrelevant: the point is
    /// that the file holds a ciphertext bound to the current binding.
    fn insert_one_sealed_mention(db: &Database) {
        let ring =
            brain_crypto::KeyRing::new(1, brain_crypto::generate_kek().unwrap().as_ref()).unwrap();
        let sealed = ring
            .seal(
                b"a mention payload",
                brain_crypto::Binding::row("acme", "row-1", "brain:entity-mention-spelling"),
            )
            .unwrap();
        let row = EntityMentionRow::new(
            MentionIdentity::new(
                crate::tables::scope::RowScope::from_bytes(
                    brain_core::NamespaceId::SYSTEM.raw(),
                    [4; 16],
                ),
                brain_core::EntityId::from([1; 16]),
                1_700_000_000_000_000_000,
                MentionSequence::FIRST,
                Some(SubjectId::from_bytes([2; 16])),
            ),
            MentionSeal::Subject(sealed),
        );
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(ENTITY_MENTIONS_TABLE).unwrap();
            t.insert(&row.key(), &row).unwrap();
        }
        wtxn.commit().unwrap();
    }

    fn write_sealed_stamp(db: &Database, version: Option<u32>) {
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(SCHEMA_META_TABLE).unwrap();
            match version {
                Some(v) => {
                    t.insert(SEALED_FORMAT_KEY, &v).unwrap();
                }
                None => {
                    t.remove(SEALED_FORMAT_KEY).unwrap();
                }
            }
        }
        wtxn.commit().unwrap();
    }

    /// A file this build created records the sealed-payload format it seals
    /// under, so the next open has something to check rather than a
    /// convention to assume.
    #[test]
    fn a_fresh_file_records_the_sealed_format_it_seals_under() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _) = fresh_db(&dir);
        open_or_init_schema(&db).unwrap();
        assert_eq!(
            stored_sealed_format(&db).unwrap(),
            Some(CURRENT_SEALED_FORMAT)
        );
    }

    /// A file whose mention payloads were sealed before `Binding` gained its
    /// structural tag is refused at open, naming the format — not a key and
    /// not a row.
    #[test]
    fn a_file_sealed_under_the_previous_binding_is_refused_at_open() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            open_or_init_schema(&db).unwrap();
            insert_one_sealed_mention(&db);
            write_sealed_stamp(&db, Some(OLDER_THAN_CURRENT));
        }

        let db = Database::open(&path).unwrap();
        let err = open_or_init_schema(&db).unwrap_err();
        match err {
            SchemaError::SealedFormatTooOld { found, current } => {
                assert_eq!(found, OLDER_THAN_CURRENT);
                assert_eq!(current, CURRENT_SEALED_FORMAT);
                let rendered = err.to_string();
                assert!(
                    rendered.contains("sealed-format stamp"),
                    "the message must name the format as the cause: {rendered}"
                );
                assert!(
                    rendered.contains("wrong key"),
                    "the message must rule out the causes it is confused with: {rendered}"
                );
            }
            other => panic!("expected SealedFormatTooOld, got {other:?}"),
        }
    }

    /// The stamp is written before any payload is sealed, so a file holding
    /// sealed rows without one was interrupted between its first seal and its
    /// stamp. It is refused as unstamped rather than read as a missing row.
    #[test]
    fn an_unstamped_file_holding_a_sealed_mention_is_refused_as_unstamped() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            open_or_init_schema(&db).unwrap();
            insert_one_sealed_mention(&db);
            write_sealed_stamp(&db, None);
        }

        let db = Database::open(&path).unwrap();
        assert!(matches!(
            open_or_init_schema(&db),
            Err(SchemaError::SealedFormatUnstamped)
        ));
    }

    /// A file with nothing sealed in it is bound to no format: every payload
    /// it goes on to hold will be sealed by this build, so it is stamped
    /// rather than refused.
    #[test]
    fn an_unstamped_file_with_no_sealed_mention_is_stamped_rather_than_refused() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            open_or_init_schema(&db).unwrap();
            write_sealed_stamp(&db, None);
        }

        let db = Database::open(&path).unwrap();
        assert_eq!(open_or_init_schema(&db).unwrap(), CURRENT_SCHEMA_VERSION);
        assert_eq!(
            stored_sealed_format(&db).unwrap(),
            Some(CURRENT_SEALED_FORMAT)
        );
    }

    /// The refusal is a property of the stamp, so it fires on a file holding
    /// no row at all — which is how we know no per-row decryption is reached
    /// first, and that the failure cannot depend on scan order.
    #[test]
    fn the_sealed_format_refusal_fires_before_any_row_is_read() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            open_or_init_schema(&db).unwrap();
            write_sealed_stamp(&db, Some(OLDER_THAN_CURRENT));
        }

        let db = Database::open(&path).unwrap();
        assert!(matches!(
            open_or_init_schema(&db),
            Err(SchemaError::SealedFormatTooOld { .. })
        ));
    }

    /// Two different causes, two different errors. A row-layout break and a
    /// sealed-payload break both mean "wipe the directory", but they send a
    /// reader to different code, so they are never the same error.
    #[test]
    fn a_sealed_format_break_is_a_different_error_from_a_schema_version_break() {
        let dir = tempfile::tempdir().unwrap();

        let stale_schema = dir.path().join("schema.redb");
        {
            let db = Database::create(&stale_schema).unwrap();
            let wtxn = db.begin_write().unwrap();
            {
                let mut t = wtxn.open_table(SCHEMA_META_TABLE).unwrap();
                t.insert(SCHEMA_VERSION_KEY, &(CURRENT_SCHEMA_VERSION - 1))
                    .unwrap();
            }
            wtxn.commit().unwrap();
        }
        let db = Database::open(&stale_schema).unwrap();
        let schema_err = open_or_init_schema(&db).unwrap_err();
        drop(db);

        let stale_seal = dir.path().join("seal.redb");
        {
            let db = Database::create(&stale_seal).unwrap();
            open_or_init_schema(&db).unwrap();
            insert_one_sealed_mention(&db);
            write_sealed_stamp(&db, Some(OLDER_THAN_CURRENT));
        }
        let db = Database::open(&stale_seal).unwrap();
        let seal_err = open_or_init_schema(&db).unwrap_err();

        assert!(matches!(schema_err, SchemaError::SchemaTooOld { .. }));
        assert!(matches!(seal_err, SchemaError::SealedFormatTooOld { .. }));
        assert_ne!(schema_err.to_string(), seal_err.to_string());
    }

    /// A file at the current format on both counts opens, and reopening is a
    /// no-op rather than a second stamp.
    #[test]
    fn a_current_format_file_opens_and_reopens() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            open_or_init_schema(&db).unwrap();
            insert_one_sealed_mention(&db);
        }
        let db = Database::open(&path).unwrap();
        assert_eq!(open_or_init_schema(&db).unwrap(), CURRENT_SCHEMA_VERSION);
        assert_eq!(open_or_init_schema(&db).unwrap(), CURRENT_SCHEMA_VERSION);
        assert_eq!(
            stored_sealed_format(&db).unwrap(),
            Some(CURRENT_SEALED_FORMAT)
        );
    }

    #[test]
    fn schema_stamp_reinitialization_is_idempotent() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _) = fresh_db(&dir);
        let first = open_or_init_schema(&db).unwrap();
        let second = open_or_init_schema(&db).unwrap();
        let third = open_or_init_schema(&db).unwrap();
        assert_eq!(first, second);
        assert_eq!(second, third);
        assert_eq!(first, CURRENT_SCHEMA_VERSION);
    }

    #[test]
    fn table_present_but_row_missing_initializes_to_the_current_version() {
        // Edge case: someone created the table but didn't write the row.
        // Our code treats this as fresh and initializes.
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            let wtxn = db.begin_write().unwrap();
            {
                // Open the table but don't insert anything.
                let _t = wtxn.open_table(SCHEMA_META_TABLE).unwrap();
            }
            wtxn.commit().unwrap();
        }
        let db = Database::open(&path).unwrap();
        let v = open_or_init_schema(&db).unwrap();
        assert_eq!(v, CURRENT_SCHEMA_VERSION);
    }
}
