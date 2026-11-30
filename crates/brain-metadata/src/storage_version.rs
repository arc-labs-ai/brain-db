//! Schema version tracking for the redb metadata store.
//!
//! Every redb file written by `brain-metadata` carries a singleton
//! `__schema_meta` table whose only row records the schema version the
//! file was written against. [`open_or_init_schema`] is the entry point:
//!
//! - **Fresh DB** (table absent): writes [`CURRENT_SCHEMA_VERSION`].
//! - **Same version**: returns the stored version.
//! - **Older version**: returns [`SchemaError::SchemaTooOld`]. The file is
//!   refused at open, and reading it requires a fresh data directory.
//! - **Newer version**: returns [`SchemaError::SchemaVersionTooNew`];
//!   the binary is older than the file it's trying to read.
//!
//! ## One version for the whole file
//!
//! The single `__schema_meta` row covers every table in the file. They
//! ship from the same crate and co-evolve: bumping one table's format
//! bumps the file's.
//!
//! Internal "private" tables get an underscore-prefixed name; the
//! domain tables never use that prefix.
//!
//! ## The sealed-payload format is a second version in the same singleton
//!
//! A table that seals payloads has a second way to become unreadable that
//! the schema version does not describe: the AEAD associated data can
//! change without any redb type or key layout changing. Every such store
//! therefore carries [`SEALED_FORMAT_KEY`] in the same `__schema_meta`
//! singleton, checked by [`open_or_init_sealed_format`], and a store
//! sealed under an earlier binding is refused at open with
//! [`SchemaError::SealedFormatTooOld`] rather than failing per row.
//!
//! The two versions are separate rows because they name different causes:
//! a schema mismatch means a row cannot be decoded, and a sealed-format
//! mismatch means a row decodes and its payload cannot be opened. A
//! reader who cannot tell them apart looks for the wrong fault.

use redb::{Database, ReadableDatabase, TableDefinition};

/// The schema version this crate writes. Every redb file carries it, and a
/// file written against a different version is refused at open, so a layout
/// mismatch is reported as a version error.
///
/// Refusal at open is what makes the mismatch visible, because the readers
/// resolve a stored row without surfacing a decode failure: `memory_artifact.rs`
/// parses its bundle with `serde_json::from_str(..).ok().unwrap_or_default()`,
/// so a row written against another layout reads as an EMPTY bundle and blanks
/// the inspect view of every stored memory; `tables/mod.rs` resolves rkyv rows
/// with `expect("... redb file is corrupt")`, so the same mismatch panics the
/// reading thread, which both the admin audit query and the audit sweeper are.
///
/// A version change requires a fresh data directory.
///
/// v3: a relation's properties became payload. `relation_metadata` lost
/// its plaintext `properties_blob` and gained `subject_bytes` and a
/// `sealed_properties` ciphertext under the contributing subject's data
/// key. There is no dual read and no plaintext fallback, so a v2 row is
/// unreadable by construction rather than merely stale.
///
/// v4: the cell index arrived. `statements_by_cell` keys statements by
/// `(namespace, space, subject, predicate, is_current, statement_id)`, which
/// is what makes a declared `(subject, predicate)` cell prefix-addressable.
/// A v3 file carries no such table, so every cell in it reads as absent —
/// which is a wrong answer, not a slow one. Refused at open; there is no
/// backfill path.
///
/// v5: the contest index carries its scope. `statement_contradiction_audit`
/// keys a contest by `(namespace, space, subject, predicate)` — the cell
/// index's own key, under the same tenant prefix — where v4 keyed it by
/// `(subject, predicate)` alone. A v4 row is addressed by no v5 reader, so
/// every open contest in such a file would read as absent and a contested
/// cell would answer `EMPTY`. Refused at open; there is no backfill path.
///
/// v6: an evidence entry names its writer. `(writer, source)` is the key
/// evidence is kept under (§6), so `evidence_inline` on `statement_metadata`,
/// the `evidence_overflow` row's parallel vectors, and `forget_undo_log`'s
/// dropped-entry columns each carry the citing writer's key id. A v5 row
/// carries no such column and there is nothing to backfill it from: the
/// writer of a past citation is not recoverable from the row, and inventing
/// one would file every entry under a single identity, which is the collapse
/// the version closes. Refused at open; a fresh data directory.
///
/// v7: a merge records the contests it re-keyed. The contest index is keyed
/// on the cell (§5b), so a merge that re-points a claim's subject moves the
/// contest over that cell with it — and `merge_log`'s `MergeRecord` gains
/// `rerouted_contests`, the per-cell diff an unmerge needs to put each moved
/// row back under the id an operator holds. A v6 row carries no such column
/// and nothing can backfill it: which of two unioned contests a claim came
/// from is not recoverable from the merged row. Refused at open; a fresh data
/// directory.
///
/// v8: a memory row names its subject and its tier. `memory_metadata` gains
/// `subject_bytes` — the plaintext scope column **I2** already lists, which
/// is what lets an extraction file a mention under the subject whose memory
/// supplied it — and `tier`, the provenance tier §12a's inheritance rule
/// takes the `MIN` over. A v7 row carries neither and nothing can backfill
/// them: which end user contributed a stored memory is not recoverable from
/// the row, and stamping a stand-in would file every subject's mentions
/// under one identity, while defaulting a tier would hand every v7 memory
/// the tier an attacker would have chosen. Refused at open; a fresh data
/// directory.
///
/// v9: a memory's text and its write-artifact bundle are **sealed payloads**.
/// `texts` and `memory_artifacts` carry `MemoryPayload` — ciphertext under
/// the row's subject data key, bound to the scope-qualified row id and the
/// payload class — in place of raw UTF-8 and raw JSON. §9a names memory text
/// among the classes a destroyed subject key must reach, and the artifact
/// bundle holds the analyzed term list for that same text, so leaving either
/// in the clear left the other's seal cosmetic. A v8 row is plaintext in a
/// column typed as a seal and nothing can migrate it: re-sealing needs the
/// subject's data key, which is minted at that subject's first seal and so
/// does not exist for a store that has never sealed one. Refused at open; a
/// fresh data directory.
///
/// v10: the by-id embedding is a **sealed payload** too, and a memory that
/// names no subject is sealed under the space-level payload key rather than
/// stored in the clear. `memory_vectors` carries `MemoryPayload` in place of
/// a flat little-endian `f32` run — §14's physics is that a stored embedding
/// reconstructs an approximation of its source text, so a plaintext vector
/// beside sealed text was the same exposure through a side door, and this
/// table is the embedding's only durable home. In the same break
/// `MemoryPayload::Unattributed` is gone: both variants are ciphertext now,
/// one under a subject data key and one under the space-level payload key
/// (§3c). A v9 store has plaintext vectors in a column typed as a seal and
/// plaintext payloads in a variant that no longer exists; neither can be
/// migrated, because re-sealing needs keys that a store which never sealed
/// has never minted. Refused at open; a fresh data directory.
///
/// v11: the **retrieval aids left this file**. `hype_question_vectors`, the
/// HyPE generation gate and `statement_question_vectors` are now rows in
/// `aids.cache` ([`crate::aids`]), the file §2 has always specified and
/// nothing created. They were the row store's only plaintext vectors with no
/// subject in their key, which put them inside **I2**'s declared snapshot set
/// with no key reaching them, and §9a phase 2 claimed they were both shredded
/// by phase 1 and dropped as a cache when neither was true. A v10 store holds
/// them in the three tables this build no longer opens; nothing migrates them
/// and nothing needs to, because they are a cache and a cold cache is the
/// correct state for a store this build has not derived into. Refused at
/// open, like every other version break here; a fresh data directory, and the
/// aids re-derive from the question text the sealed write-artifact bundle
/// already holds.
pub const CURRENT_SCHEMA_VERSION: u32 = 12;

/// Singleton key inside [`SCHEMA_META_TABLE`].
pub const SCHEMA_VERSION_KEY: &str = "schema_version";

/// Table tracking the on-disk schema version.
pub const SCHEMA_META_TABLE: TableDefinition<'static, &'static str, u32> =
    TableDefinition::new("__schema_meta");

/// The sealed-payload format this build seals and opens.
///
/// This is the version of the **authenticated encoding** every sealed
/// payload in a `brain-metadata` store is bound to — not of any row layout.
/// `brain_crypto::sealed::Binding` renders the associated data for every
/// seal, so a change to that rendering makes every existing ciphertext fail
/// to open while leaving redb's types, keys and row encodings identical.
///
/// v2: `Binding` gained a private structural kind discriminant whose tag
/// byte leads the authenticated encoding, so a credential ciphertext cannot
/// open as a row payload whatever strings the caller passes. The tag is part
/// of the associated data of every seal, so no v1 payload opens under this
/// build.
///
/// There is nothing to migrate to: a payload cannot be read in order to be
/// re-sealed. The operational answer to a v1 store is to delete it.
///
/// **The value is `brain-crypto`'s**, not this crate's. It describes an encoding
/// that crate owns, so a change to the binding and the bump that change requires
/// are one edit in one file. Re-declaring it here would mean a third change to
/// the binding could ship with a stale stamp and nothing would fail to build.
pub const CURRENT_SEALED_FORMAT: u32 = brain_crypto::BINDING_FORMAT;

/// The sealed-payload format a store that carries no [`SEALED_FORMAT_KEY`]
/// row was written under.
///
/// Absence is not ambiguity. The stamp was introduced together with the
/// tagged binding, so a store holding sealed rows and no stamp was sealed
/// under the untagged one, and reporting it as v1 names the actual cause
/// instead of reporting a missing row.
pub const PRE_VERSIONED_SEALED_FORMAT: u32 = 1;

/// Singleton key inside [`SCHEMA_META_TABLE`] recording the sealed-payload
/// format the store's ciphertexts are bound to.
pub const SEALED_FORMAT_KEY: &str = "sealed_format";

/// Errors returned by [`open_or_init_schema`].
#[derive(thiserror::Error, Debug)]
pub enum SchemaError {
    /// A store at one level of the space layout holds another level's
    /// table: something wrote it into the wrong file.
    #[error(
        "the {level:?} store holds `{table}`, a table of another level; a write was routed \
         to the wrong store"
    )]
    ForeignTable {
        level: crate::tables::StoreLevel,
        table: String,
    },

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

    #[error(
        "schema version {found} is newer than this binary supports ({supported}); \
         upgrade the substrate or restore from a compatible backup"
    )]
    SchemaVersionTooNew { found: u32, supported: u32 },

    #[error(
        "data/ contains an older schema version (v{found}); this binary requires v{current}. \
         Phase C is a hard break — delete the data/ directory and restart for a fresh DB."
    )]
    SchemaTooOld { found: u32, current: u32 },

    /// The store's sealed payloads are bound to an earlier authenticated
    /// encoding, so none of them can be opened.
    ///
    /// Distinct from a wrong key and from a tampered row on purpose. A
    /// `brain_crypto::CryptoError::OpenFailed` is deliberately coarse — it
    /// cannot tell those two apart, and must not — so a whole-store format
    /// break with no version of its own would report itself as one of them,
    /// once per row, and send the reader hunting a key problem that does not
    /// exist.
    #[error(
        "this store's sealed payloads are bound to sealed-payload format v{found}; \
         this build seals and opens v{current}. The AEAD associated data differs \
         between the two formats, so every payload sealed under the older binding \
         fails to open. Refused at open rather than per row, because a per-row open \
         failure cannot be told from a wrong key or a tampered row. There is no \
         migration: a payload cannot be read in order to be re-sealed. Delete the \
         store and start fresh."
    )]
    SealedFormatTooOld { found: u32, current: u32 },

    /// The store was sealed by a newer build than this one.
    #[error(
        "this store's sealed payloads are bound to sealed-payload format v{found}, \
         newer than the v{supported} this build can open; run a newer binary or \
         restore a store this one sealed"
    )]
    SealedFormatTooNew { found: u32, supported: u32 },
}

/// Read the schema version from `db`, or initialize it on a fresh DB.
///
/// See the module docs for behavior across the four cases (fresh, same,
/// older, newer).
pub fn open_or_init_schema(db: &Database) -> Result<u32, SchemaError> {
    open_or_init_schema_at(db, None)
}

/// [`open_or_init_schema`] for a store at one level of the space layout:
/// `Some(level)` materializes only that level's tables, so a read that reaches
/// the wrong store fails with `TableDoesNotExist` instead of finding an empty
/// table. `None` materializes every table, for a store that holds them all.
///
/// # Errors
/// As [`open_or_init_schema`].
pub fn open_or_init_schema_at(
    db: &Database,
    level: Option<crate::tables::StoreLevel>,
) -> Result<u32, SchemaError> {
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
            // No in-place migration and no migration tool: a file written by
            // an older schema is refused, and the operator starts from a fresh
            // store.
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
    match level {
        Some(level) => crate::tables::materialize_tables(&wtxn, level)?,
        None => crate::tables::materialize_all_tables(&wtxn)?,
    }
    wtxn.commit()?;
    if let Some(level) = level {
        if let Some(table) = crate::tables::foreign_table(db, level)? {
            return Err(SchemaError::ForeignTable { level, table });
        }
    }

    // The sealed-payload gate. Runs after the tables exist so the question
    // "does this store already hold a sealed payload" can be asked of the
    // tables themselves, and before any caller is handed the database, so no
    // payload is ever decrypted under a binding the store was not sealed
    // with.
    //
    // FOUR sealed tables, not one: `entity_mentions`, `texts`,
    // `memory_artifacts` and `memory_vectors`. A gate that asked only about
    // mentions would stamp a store whose only sealed payloads are memory
    // texts as current-format, and one that stopped at the first three would
    // do the same to a store whose only seals are embeddings — a stale
    // binding would then surface as a coarse per-row failure instead of the
    // single refusal at open §13a specifies. Adding a sealed table is a
    // change to `holds_sealed_memory_payloads` before it is anywhere else.
    // A store whose every memory was hard-forgotten has empty text, artifact and
    // vector tables while its dedup MAC keys survive. Folding this into the
    // clause above would stamp such a store current and then fail per row, so
    // each sealed table answers for itself.
    let holds_sealed = crate::tables::entity_mention::holds_sealed_mentions(db)?
        || crate::tables::memory_payload::holds_sealed_memory_payloads(db)?
        || crate::tables::fingerprint::holds_sealed_dedup_keys(db)?;
    open_or_init_sealed_format(db, holds_sealed)?;

    if fresh {
        tracing::info!(
            schema_version = CURRENT_SCHEMA_VERSION,
            "initialized brain-metadata schema"
        );
    } else {
        tracing::info!(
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
///   is true, the store was sealed before the stamp existed and is refused
///   as [`PRE_VERSIONED_SEALED_FORMAT`].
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
        None if holds_sealed_rows => Err(SchemaError::SealedFormatTooOld {
            found: PRE_VERSIONED_SEALED_FORMAT,
            current: CURRENT_SEALED_FORMAT,
        }),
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
    fn a_file_from_an_older_layout_is_refused_rather_than_read() {
        // There is no migration path: a file whose rows were written against
        // an earlier layout is rejected at open so the operator deletes the
        // directory, rather than being read by a binary whose decoders would
        // resolve those rows as empty or panic on them.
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

        let db = Database::open(&path).unwrap();
        let err = open_or_init_schema(&db).unwrap_err();
        match err {
            SchemaError::SchemaTooOld { found, current } => {
                assert_eq!(found, older);
                assert_eq!(current, CURRENT_SCHEMA_VERSION);
            }
            other => panic!("expected SchemaTooOld, got {other:?}"),
        }
    }

    // -----------------------------------------------------------------
    // The sealed-payload format.
    // -----------------------------------------------------------------

    use crate::tables::entity_mention::{EntityMentionRow, ENTITY_MENTIONS_TABLE};

    /// One mention row, sealed under a throwaway key. Its payload is only
    /// ever asked whether it exists, so the key is irrelevant: the point is
    /// that the file holds a ciphertext bound to the current binding.
    fn insert_one_sealed_mention(db: &Database) {
        let ring =
            brain_crypto::KeyRing::new(1, brain_crypto::generate_kek().unwrap().as_ref()).unwrap();
        let sealed = ring
            .seal(
                b"a mention payload",
                brain_crypto::Binding::row("acme", "row-1", "brain:entity-mention:v1"),
            )
            .unwrap();
        let row = EntityMentionRow {
            entity_id_bytes: [1u8; 16],
            subject_bytes: [2u8; 16],
            session_id: 7,
            memory_id_bytes: [3u8; 16],
            recorded_at_unix_nanos: 1_700_000_000_000_000_000,
            sealed,
            flags: 0,
        };
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(ENTITY_MENTIONS_TABLE).unwrap();
            t.insert(&row.key(), &row).unwrap();
        }
        wtxn.commit().unwrap();
    }

    /// One sealed payload in the `memory_vectors` table, and nothing else
    /// sealed anywhere.
    ///
    /// The ciphertext's binding is arbitrary: this fixture is about the GATE,
    /// which reads the stored variant and never attempts an open. A real
    /// ciphertext under a real key would prove nothing extra and would need a
    /// keystore.
    fn insert_one_sealed_vector(db: &Database) {
        use crate::tables::memory_payload::MemoryPayload;
        use crate::tables::memory_vector::MEMORY_VECTORS_TABLE;
        let ring =
            brain_crypto::KeyRing::new(1, brain_crypto::generate_kek().unwrap().as_ref()).unwrap();
        let sealed = ring
            .seal(
                &[0u8; 64],
                brain_crypto::Binding::row("acme", "row-1", "brain:memory-vector:v1"),
            )
            .unwrap();
        let wtxn = db.begin_write().unwrap();
        {
            let mut t = wtxn.open_table(MEMORY_VECTORS_TABLE).unwrap();
            t.insert(&[1u8; 16], MemoryPayload::Subject(sealed))
                .unwrap();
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
            write_sealed_stamp(&db, Some(PRE_VERSIONED_SEALED_FORMAT));
        }

        let db = Database::open(&path).unwrap();
        let err = open_or_init_schema(&db).unwrap_err();
        match err {
            SchemaError::SealedFormatTooOld { found, current } => {
                assert_eq!(found, PRE_VERSIONED_SEALED_FORMAT);
                assert_eq!(current, CURRENT_SEALED_FORMAT);
                let rendered = err.to_string();
                assert!(
                    rendered.contains("sealed-payload format"),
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

    /// A file that predates the stamp holds payloads sealed under the untagged
    /// binding, so an absent stamp is reported as that format rather than as a
    /// missing row.
    #[test]
    fn an_unstamped_file_holding_a_sealed_mention_is_refused_as_the_pre_versioned_format() {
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
            Err(SchemaError::SealedFormatTooOld {
                found: PRE_VERSIONED_SEALED_FORMAT,
                current: CURRENT_SEALED_FORMAT,
            })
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
            write_sealed_stamp(&db, Some(PRE_VERSIONED_SEALED_FORMAT));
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
            write_sealed_stamp(&db, Some(PRE_VERSIONED_SEALED_FORMAT));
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
    fn idempotent_reinit_returns_same_version() {
        let dir = tempfile::tempdir().unwrap();
        let (db, _) = fresh_db(&dir);
        let v1 = open_or_init_schema(&db).unwrap();
        let v2 = open_or_init_schema(&db).unwrap();
        let v3 = open_or_init_schema(&db).unwrap();
        assert_eq!(v1, v2);
        assert_eq!(v2, v3);
        assert_eq!(v1, CURRENT_SCHEMA_VERSION);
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

    /// **The trap of the slice that sealed the vector row.**
    ///
    /// §13a's distinguishability is the format stamp AT OPEN, and that gate
    /// has to OR in EVERY sealing table. There are four now, and
    /// `memory_vectors` is the one added last — so a store whose ONLY seals
    /// are embeddings must be refused exactly as one whose only seals are
    /// mentions is. A gate that stopped at the first three would have stamped
    /// this store current and then failed per row, which is precisely the
    /// per-row coarse failure the stamp exists to replace.
    ///
    /// Asserted against a store with NO sealed mention, NO sealed text and NO
    /// sealed bundle, so the refusal can only have come from the vector
    /// table.
    #[test]
    fn the_format_stamp_gate_refuses_a_store_whose_only_seals_are_vectors() {
        use crate::tables::entity_mention::ENTITY_MENTIONS_TABLE;
        use crate::tables::memory_artifacts::MEMORY_ARTIFACTS_TABLE;
        use crate::tables::text::TEXTS_TABLE;

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            open_or_init_schema(&db).unwrap();
            insert_one_sealed_vector(&db);
            write_sealed_stamp(&db, None);

            // Nothing else in the store is sealed, so nothing else could be
            // the cause of the refusal below.
            use redb::ReadableTableMetadata;
            let rtxn = db.begin_read().unwrap();
            for empty in [TEXTS_TABLE, MEMORY_ARTIFACTS_TABLE] {
                // `memory_artifacts` is created by its first write, so an
                // absent table is the emptiest it gets.
                let rows = match rtxn.open_table(empty) {
                    Ok(t) => t.len().unwrap(),
                    Err(redb::TableError::TableDoesNotExist(_)) => 0,
                    Err(e) => panic!("open: {e}"),
                };
                assert_eq!(rows, 0, "the fixture must seal nothing but the vector");
            }
            assert_eq!(
                rtxn.open_table(ENTITY_MENTIONS_TABLE)
                    .unwrap()
                    .len()
                    .unwrap(),
                0,
                "the fixture must seal nothing but the vector"
            );
        }

        let db = Database::open(&path).unwrap();
        assert!(
            matches!(
                open_or_init_schema(&db),
                Err(SchemaError::SealedFormatTooOld {
                    found: PRE_VERSIONED_SEALED_FORMAT,
                    current: CURRENT_SEALED_FORMAT,
                })
            ),
            "a store holding only sealed vectors must be refused at open, not stamped current"
        );
    }

    /// And the same store with a CURRENT stamp opens, so the test above is
    /// about the gate reaching the table and not about the table being
    /// unreadable.
    #[test]
    fn a_store_whose_only_seals_are_vectors_opens_at_the_current_stamp() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("test.redb");
        {
            let db = Database::create(&path).unwrap();
            open_or_init_schema(&db).unwrap();
            insert_one_sealed_vector(&db);
        }
        let db = Database::open(&path).unwrap();
        assert_eq!(open_or_init_schema(&db).unwrap(), CURRENT_SCHEMA_VERSION);
    }
}
