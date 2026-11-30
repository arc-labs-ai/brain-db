//! redb table definitions and value types, one module per domain.
//!
//! Most of the catalog shares the main metadata database, alongside the
//! internal `__schema_meta` row from [`crate::storage_version`].
//! `api_keys` / `api_keys_by_space`, `llm_credentials`, the LLM response
//! cache and the RETRIEVAL AIDS ([`crate::aids`]) each live in their own
//! redb file. The aids are the one of those four that left this file rather
//! than starting outside it: they are a cache (§4a), and §2 puts them in
//! `aids.cache` so a snapshot of the row store carries no plaintext
//! vector.

pub mod api_keys;
pub mod audit;
pub mod checkpoint;
pub mod contradiction;
pub mod edge;
pub mod entity;
pub mod entity_mention;
pub mod entity_type;
pub mod extraction_queue;
pub mod extractor;
pub mod extractor_audit;
pub mod fingerprint;
pub mod forget_undo;
pub mod id_cursor;
pub mod idempotency;
pub mod kind;
pub mod llm_credential;
pub mod llm_spend;
pub mod memory;
pub mod memory_artifacts;
pub mod memory_payload;
pub mod memory_vector;
pub mod merge;
pub mod merge_review_queue;
pub mod namespace;
pub mod next_lsn;
pub mod predicate;
pub mod raw_rows;
pub mod relation;
pub mod relation_type;
pub mod residency;
pub mod schema_version;
pub mod scope;
pub mod session;
pub mod slot_version;
pub mod space;
pub mod statement;
pub mod text;
pub mod worker_checkpoints;

/// Boilerplate `redb::Value` impl for an rkyv-archived struct.
///
/// Each value type in the phase bodies uses the same encoding
/// pattern (rkyv with `check_bytes`, deserialize-on-read, type_name
/// versioned with `::v1`). This macro emits that impl from the type
/// name and a stable `type_name` string.
///
/// Mirrors the per-file impl in substrate tables (`space.rs`,
/// `memory.rs`); collapsed into a macro here because 11 opaque-body
/// value structs share the exact same body.
#[macro_export]
macro_rules! impl_redb_rkyv_value {
    ($ty:ty, $type_name:literal) => {
        impl ::redb::Value for $ty {
            type SelfType<'a> = $ty;
            type AsBytes<'a> = ::std::vec::Vec<u8>;

            fn fixed_width() -> Option<usize> {
                None
            }

            fn from_bytes<'a>(data: &'a [u8]) -> Self::SelfType<'a>
            where
                Self: 'a,
            {
                let mut buf = ::rkyv::util::AlignedVec::<16>::with_capacity(data.len());
                buf.extend_from_slice(data);
                ::rkyv::from_bytes::<$ty, ::rkyv::rancor::Error>(&buf).expect(concat!(
                    stringify!($ty),
                    " bytes failed rkyv validation; redb file is corrupt"
                ))
            }

            fn as_bytes<'a, 'b: 'a>(value: &'a Self::SelfType<'b>) -> Self::AsBytes<'a>
            where
                Self: 'a,
                Self: 'b,
            {
                ::rkyv::to_bytes::<::rkyv::rancor::Error>(value)
                    .expect(concat!(stringify!($ty), " is rkyv-serializable"))
                    .into_vec()
            }

            fn type_name() -> ::redb::TypeName {
                ::redb::TypeName::new($type_name)
            }
        }
    };
}

/// Open the main-metadata-DB tables listed below inside `wtxn` so redb
/// materializes them. After this returns, a read path may call
/// `open_table(T)` on any of them without a `TableDoesNotExist`
/// fallback — the contract enforced by
/// [`crate::storage_version::open_or_init_schema`].
///
/// Not every table in the main database is listed. `entity_types_by_scope`,
/// `memory_artifacts`, `predicate_review_queue`, `space_residency` and
/// `resident_budget` are created by their first write, so every
/// read-transaction reader of one keeps a `TableDoesNotExist` arm and reads an
/// absent table as an empty one. `arena_slot_cursor_witness` is created by its
/// first write too and needs no arm: the only thing that opens it is the write
/// transaction reserving a run of arena slots, which creates it.
///
/// The `hype_*` tables and `statement_question_vectors` are not in this
/// database. They are retrieval aids and live in `aids.cache`
/// ([`crate::aids`]), whose `tables::materialize` creates all three on every
/// open — both through `AidsCache::open` and through
/// `open_at_current_format` — so a cold cache reads them empty rather than
/// absent.
///
/// `memory_vectors` IS listed, and for one reason: it holds sealed payloads,
/// and the sealed-payload format gate asks every sealing table whether the
/// store already holds a seal. A table that does not exist answers "no seal",
/// which is a correct answer only if it is also true that nothing was ever
/// written there — and the gate must not depend on that.
///
/// Tables that live in their own redb files — api_keys, llm_credentials,
/// llm_cache, erasure_receipts and the aid cache above — self-init inside
/// their own `open()` constructors and are NOT listed here.
pub fn materialize_all_tables(wtxn: &::redb::WriteTransaction) -> Result<(), ::redb::TableError> {
    materialize_every_store_tables(wtxn)?;
    materialize_shard_tables(wtxn)?;
    materialize_namespace_tables(wtxn)?;
    materialize_space_tables(wtxn)
}

/// Which store a table lives in. The space layout (architecture §2) puts
/// shard-wide bookkeeping in the shard store, the namespace's registry and
/// schema in `ns.meta`, and a space's rows in that space's own store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreLevel {
    /// The shard store: the namespace registry, the LSN and checkpoints.
    Shard,
    /// A namespace's `ns.meta`: its spaces, holds, budgets and schema.
    Namespace,
    /// One space's store: everything the space owns.
    Space,
}

/// Materialize the tables that live at `level`.
pub fn materialize_tables(
    wtxn: &::redb::WriteTransaction,
    level: StoreLevel,
) -> Result<(), ::redb::TableError> {
    materialize_every_store_tables(wtxn)?;
    match level {
        StoreLevel::Shard => materialize_shard_tables(wtxn),
        StoreLevel::Namespace => materialize_namespace_tables(wtxn),
        StoreLevel::Space => materialize_space_tables(wtxn),
    }
}

/// The names of the tables `level` holds and no other level does.
///
/// Read off the level functions themselves, by materializing each into an
/// in-memory database, so there is no second list to keep in step with them.
#[must_use]
pub fn level_table_names(level: StoreLevel) -> &'static std::collections::HashSet<String> {
    use std::sync::OnceLock;
    static SETS: OnceLock<[std::collections::HashSet<String>; 3]> = OnceLock::new();
    let sets = SETS.get_or_init(|| {
        let names = |f: fn(&::redb::WriteTransaction) -> Result<(), ::redb::TableError>| {
            use ::redb::{ReadableDatabase, TableHandle};
            let db = ::redb::Database::builder()
                .create_with_backend(::redb::backends::InMemoryBackend::new())
                .expect("in-memory redb");
            let wtxn = db.begin_write().expect("in-memory write");
            f(&wtxn).expect("materialize in memory");
            wtxn.commit().expect("in-memory commit");
            let rtxn = db.begin_read().expect("in-memory read");
            rtxn.list_tables()
                .expect("list tables")
                .map(|t| t.name().to_owned())
                .collect::<std::collections::HashSet<_>>()
        };
        [
            names(materialize_shard_tables),
            names(materialize_namespace_tables),
            names(materialize_space_tables),
        ]
    });
    match level {
        StoreLevel::Shard => &sets[0],
        StoreLevel::Namespace => &sets[1],
        StoreLevel::Space => &sets[2],
    }
}

/// A table of another level holding rows, found in a store at `level`: the
/// first one, if any. Finding one means a row lives where no read of its level
/// will look — a write was routed to the wrong store.
///
/// # Errors
/// A redb failure listing the store's tables.
pub fn foreign_table(
    db: &::redb::Database,
    level: StoreLevel,
) -> Result<Option<String>, ::redb::StorageError> {
    use ::redb::{ReadableDatabase, TableHandle};
    let others: Vec<_> = [StoreLevel::Shard, StoreLevel::Namespace, StoreLevel::Space]
        .into_iter()
        .filter(|other| *other != level)
        .map(level_table_names)
        .collect();
    let rtxn = db
        .begin_read()
        .map_err(|e| ::redb::StorageError::Corrupted(e.to_string()))?;
    for table in rtxn.list_tables()? {
        let name = table.name().to_owned();
        if level_table_names(level).contains(&name) || !others.iter().any(|set| set.contains(&name))
        {
            continue;
        }
        // An empty table holds no row in the wrong place: opening a table in
        // a write transaction creates it, and a schema write that merely
        // looked for rows leaves exactly that behind.
        use ::redb::ReadableTableMetadata;
        let rows = rtxn
            .open_untyped_table(table)
            .map_err(|e| ::redb::StorageError::Corrupted(e.to_string()))?
            .len()?;
        if rows > 0 {
            return Ok(Some(name));
        }
    }
    Ok(None)
}

/// Every table the level functions below materialize, imported once so each
/// level function names its tables and nothing else.
mod all_table_imports {
    pub(super) use super::audit::{
        ENTITY_RESOLUTION_AUDIT_TABLE, EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE,
        EXTRACTOR_AUDIT_BY_MEMORY_TABLE, EXTRACTOR_AUDIT_BY_TIME_TABLE, EXTRACTOR_AUDIT_TABLE,
    };
    pub(super) use super::checkpoint::CHECKPOINTS_TABLE;
    pub(super) use super::contradiction::STATEMENT_CONTRADICTION_AUDIT_TABLE;
    pub(super) use super::edge::{EDGES_REVERSE_TABLE, EDGES_TABLE};
    pub(super) use super::entity::{
        ENTITIES_TABLE, ENTITY_ALIAS_TAGS_TABLE, ENTITY_BY_NAME_TAG_TABLE, ENTITY_BY_TYPE_TABLE,
        ENTITY_TRIGRAMS_TABLE, ENTITY_VECTORS_TABLE,
    };
    pub(super) use super::entity_mention::{
        ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_BY_SUBJECT_TABLE, ENTITY_MENTIONS_TABLE,
        RELATIONS_BY_SUBJECT_TABLE,
    };
    pub(super) use super::entity_type::ENTITY_TYPES_TABLE;
    pub(super) use super::extraction_queue::EXTRACTION_QUEUE_TABLE;
    pub(super) use super::extractor::{
        EXTRACTORS_BY_SCOPE_TABLE, EXTRACTORS_TABLE, EXTRACTOR_ID_HIGH_WATER_TABLE,
    };
    pub(super) use super::extractor_audit::EXTRACTOR_PIPELINE_AUDIT_TABLE;
    pub(super) use super::fingerprint::{DEDUP_MAC_KEYS_TABLE, FINGERPRINTS_TABLE};
    pub(super) use super::forget_undo::FORGET_UNDO_LOG_TABLE;
    pub(super) use super::id_cursor::{
        ARENA_SLOT_CURSOR_TABLE, ARENA_SLOT_CURSOR_WITNESS_TABLE, ENTITY_TYPE_ID_CURSOR_TABLE,
        KIND_BYTE_CURSOR_TABLE, NAMESPACE_ID_CURSOR_TABLE, SHARD_EMBEDDING_MODEL_TABLE,
    };
    pub(super) use super::idempotency::IDEMPOTENCY_TABLE;
    pub(super) use super::kind::{KINDS_BY_BYTE_TABLE, KINDS_TABLE};
    pub(super) use super::llm_spend::LLM_SPEND_TABLE;
    pub(super) use super::memory::{
        MEMORIES_BY_SCOPE_TABLE, MEMORIES_BY_SPACE_TIMELINE_TABLE, MEMORIES_TABLE,
    };
    pub(super) use super::memory_vector::MEMORY_VECTORS_TABLE;
    pub(super) use super::merge::{ENTITY_MERGE_AUDIT_OVERFLOW, MERGE_LOG_TABLE};
    pub(super) use super::merge_review_queue::{
        MERGE_REVIEW_BY_STATUS_TABLE, MERGE_REVIEW_QUEUE_TABLE,
    };
    pub(super) use super::namespace::{NAMESPACES_TABLE, NAMESPACE_BY_NAME_TABLE};
    pub(super) use super::next_lsn::NEXT_LSN_TABLE;
    pub(super) use super::predicate::{
        PREDICATES_BY_SCOPE_TABLE, PREDICATES_TABLE, PREDICATE_EMBEDDINGS_TABLE,
        PREDICATE_ID_HIGH_WATER_TABLE,
    };
    pub(super) use super::relation::{
        RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE, RELATION_TYPE_EMBEDDINGS_TABLE,
    };
    pub(super) use super::relation_type::{
        RELATION_TYPES_BY_SCOPE_TABLE, RELATION_TYPES_TABLE, RELATION_TYPE_ID_HIGH_WATER_TABLE,
    };
    pub(super) use super::schema_version::{SCHEMA_ACTIVE_VERSIONS_TABLE, SCHEMA_VERSIONS_TABLE};
    pub(super) use super::session::{SESSIONS_TABLE, SESSION_BY_SCOPE_TABLE};
    pub(super) use super::slot_version::SLOT_VERSIONS_TABLE;
    pub(super) use super::space::{SPACES_TABLE, SPACE_ORDINALS_TABLE, SPACE_ORDINAL_CURSOR_TABLE};
    pub(super) use super::statement::{
        EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_CELL_TABLE, STATEMENTS_BY_EVENT_TIME_TABLE,
        STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_BY_OBJECT_ENTITY_TABLE,
        STATEMENTS_BY_PREDICATE_ID_TABLE, STATEMENTS_BY_PREDICATE_TABLE,
        STATEMENTS_BY_SUBJECT_ID_TABLE, STATEMENTS_BY_SUBJECT_TABLE, STATEMENTS_TABLE,
        STATEMENT_CHAIN_TABLE, STATEMENT_EMBED_QUEUE_TABLE,
    };
    pub(super) use super::text::TEXTS_TABLE;
    pub(super) use super::worker_checkpoints::WORKER_CHECKPOINTS_TABLE;
    pub(super) use super::{
        relation::RELATIONS_BY_SESSION_TABLE, statement::STATEMENTS_BY_SESSION_TABLE,
    };
    pub(super) use crate::legal_hold::LEGAL_HOLDS_TABLE;
}

/// Tables every store holds, whichever level it is: the replays of the
/// writes it receives, and the highest WAL position it has applied, so replay
/// can tell what each store already holds.
#[allow(clippy::wildcard_imports)]
pub fn materialize_every_store_tables(
    wtxn: &::redb::WriteTransaction,
) -> Result<(), ::redb::TableError> {
    use self::all_table_imports::*;
    let _ = wtxn.open_table(IDEMPOTENCY_TABLE)?;
    let _ = wtxn.open_table(NEXT_LSN_TABLE)?;
    Ok(())
}

/// The shard store's tables.
#[allow(clippy::wildcard_imports)]
pub fn materialize_shard_tables(wtxn: &::redb::WriteTransaction) -> Result<(), ::redb::TableError> {
    use self::all_table_imports::*;
    let _ = wtxn.open_table(CHECKPOINTS_TABLE)?;
    let _ = wtxn.open_table(SHARD_EMBEDDING_MODEL_TABLE)?;
    let _ = wtxn.open_table(NAMESPACE_BY_NAME_TABLE)?;
    let _ = wtxn.open_table(NAMESPACE_ID_CURSOR_TABLE)?;
    let _ = wtxn.open_table(NAMESPACES_TABLE)?;
    let _ = wtxn.open_table(WORKER_CHECKPOINTS_TABLE)?;
    Ok(())
}

/// A namespace's `ns.meta` tables.
#[allow(clippy::wildcard_imports)]
pub fn materialize_namespace_tables(
    wtxn: &::redb::WriteTransaction,
) -> Result<(), ::redb::TableError> {
    use self::all_table_imports::*;
    let _ = wtxn.open_table(SPACES_TABLE)?;
    let _ = wtxn.open_table(ENTITY_TYPES_TABLE)?;
    let _ = wtxn.open_table(ENTITY_TYPE_ID_CURSOR_TABLE)?;
    let _ = wtxn.open_table(EXTRACTORS_TABLE)?;
    let _ = wtxn.open_table(EXTRACTORS_BY_SCOPE_TABLE)?;
    let _ = wtxn.open_table(EXTRACTOR_ID_HIGH_WATER_TABLE)?;
    let _ = wtxn.open_table(LEGAL_HOLDS_TABLE)?;
    let _ = wtxn.open_table(KIND_BYTE_CURSOR_TABLE)?;
    let _ = wtxn.open_table(KINDS_BY_BYTE_TABLE)?;
    let _ = wtxn.open_table(KINDS_TABLE)?;
    let _ = wtxn.open_table(LLM_SPEND_TABLE)?;
    let _ = wtxn.open_table(PREDICATES_TABLE)?;
    let _ = wtxn.open_table(PREDICATES_BY_SCOPE_TABLE)?;
    let _ = wtxn.open_table(PREDICATE_EMBEDDINGS_TABLE)?;
    let _ = wtxn.open_table(PREDICATE_ID_HIGH_WATER_TABLE)?;
    let _ = wtxn.open_table(RELATION_TYPES_TABLE)?;
    let _ = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
    let _ = wtxn.open_table(RELATION_TYPE_EMBEDDINGS_TABLE)?;
    let _ = wtxn.open_table(RELATION_TYPE_ID_HIGH_WATER_TABLE)?;
    let _ = wtxn.open_table(SCHEMA_VERSIONS_TABLE)?;
    let _ = wtxn.open_table(SCHEMA_ACTIVE_VERSIONS_TABLE)?;
    let _ = wtxn.open_table(SPACE_ORDINALS_TABLE)?;
    let _ = wtxn.open_table(SPACE_ORDINAL_CURSOR_TABLE)?;
    // A mirror of the namespace's own registry row (and the system
    // namespace's), so a schema write resolves names to the shard's ids.
    let _ = wtxn.open_table(NAMESPACES_TABLE)?;
    let _ = wtxn.open_table(NAMESPACE_BY_NAME_TABLE)?;
    Ok(())
}

/// One space's tables.
#[allow(clippy::wildcard_imports)]
pub fn materialize_space_tables(wtxn: &::redb::WriteTransaction) -> Result<(), ::redb::TableError> {
    use self::all_table_imports::*;
    let _ = wtxn.open_table(MEMORY_VECTORS_TABLE)?;
    let _ = wtxn.open_table(ARENA_SLOT_CURSOR_TABLE)?;
    let _ = wtxn.open_table(ARENA_SLOT_CURSOR_WITNESS_TABLE)?;
    let _ = wtxn.open_table(EXTRACTOR_AUDIT_TABLE)?;
    let _ = wtxn.open_table(EXTRACTOR_AUDIT_BY_MEMORY_TABLE)?;
    let _ = wtxn.open_table(EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE)?;
    let _ = wtxn.open_table(EXTRACTOR_AUDIT_BY_TIME_TABLE)?;
    let _ = wtxn.open_table(ENTITY_RESOLUTION_AUDIT_TABLE)?;
    let _ = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
    let _ = wtxn.open_table(SESSIONS_TABLE)?;
    let _ = wtxn.open_table(SESSION_BY_SCOPE_TABLE)?;
    let _ = wtxn.open_table(EDGES_TABLE)?;
    let _ = wtxn.open_table(EDGES_REVERSE_TABLE)?;
    let _ = wtxn.open_table(ENTITIES_TABLE)?;
    let _ = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
    let _ = wtxn.open_table(ENTITY_ALIAS_TAGS_TABLE)?;
    let _ = wtxn.open_table(ENTITY_MENTIONS_TABLE)?;
    let _ = wtxn.open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)?;
    let _ = wtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
    let _ = wtxn.open_table(RELATIONS_BY_SUBJECT_TABLE)?;
    let _ = wtxn.open_table(ENTITY_TRIGRAMS_TABLE)?;
    let _ = wtxn.open_table(ENTITY_BY_TYPE_TABLE)?;
    let _ = wtxn.open_table(ENTITY_VECTORS_TABLE)?;
    let _ = wtxn.open_table(EXTRACTION_QUEUE_TABLE)?;
    let _ = wtxn.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE)?;
    let _ = wtxn.open_table(FINGERPRINTS_TABLE)?;
    let _ = wtxn.open_table(DEDUP_MAC_KEYS_TABLE)?;
    let _ = wtxn.open_table(FORGET_UNDO_LOG_TABLE)?;
    let _ = wtxn.open_table(MEMORIES_TABLE)?;
    let _ = wtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)?;
    let _ = wtxn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
    let _ = wtxn.open_table(MERGE_LOG_TABLE)?;
    let _ = wtxn.open_table(ENTITY_MERGE_AUDIT_OVERFLOW)?;
    let _ = wtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
    let _ = wtxn.open_table(MERGE_REVIEW_BY_STATUS_TABLE)?;
    let _ = wtxn.open_table(RELATION_METADATA_TABLE)?;
    let _ = wtxn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
    let _ = wtxn.open_table(SLOT_VERSIONS_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_EVENT_TIME_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_SESSION_TABLE)?;
    let _ = wtxn.open_table(RELATIONS_BY_SESSION_TABLE)?;
    let _ = wtxn.open_table(STATEMENT_CHAIN_TABLE)?;
    let _ = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
    let _ = wtxn.open_table(STATEMENT_EMBED_QUEUE_TABLE)?;
    let _ = wtxn.open_table(TEXTS_TABLE)?;
    Ok(())
}

#[cfg(all(test, not(miri)))]
pub(crate) fn fresh_db(dir: &tempfile::TempDir) -> redb::Database {
    let db = redb::Database::create(dir.path().join("test.redb")).expect("create redb");
    // Materialize the listed tables once on creation so read-only tests
    // (counting rows on empty tables, missing-key lookups, etc.)
    // don't trip TableDoesNotExist. Re-opening an existing table is a
    // no-op, so this stays idempotent across repeated calls.
    {
        let wtxn = db.begin_write().expect("begin_write");
        materialize_all_tables(&wtxn).expect("materialize");
        wtxn.commit().expect("commit");
    }
    db
}
