//! redb table definitions and value types, one module per domain.
//!
//! Most of the catalog shares the main metadata database.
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
pub mod counter_reconcile_cursor;
pub mod edge;
pub mod entity;
pub mod entity_class;
pub mod entity_collect_cursor;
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
pub mod lexical_postings;
pub mod llm_credential;
pub mod llm_spend;
pub mod memory;
pub mod memory_artifacts;
mod memory_counts;
pub use memory_counts::{
    apply_memory_count_delta, read_memory_counts, read_memory_counts_with_dirty,
    recount_memory_counts, MemoryCountDelta, MemoryCountError, MemoryCounts,
};
pub mod memory_ivf_list;
pub mod memory_ivf_pending;
pub mod memory_payload;
pub mod memory_source;
pub mod merge;
pub mod merge_review_queue;
pub mod namespace;
pub mod next_lsn;
pub mod open_reference;
pub mod predicate;
pub mod relation;
pub mod relation_type;
pub mod residency;
pub mod schema_version;
pub mod scope;
pub mod session;
pub mod set_members;
pub mod shard_model;
pub mod slot_version;
pub mod space;
pub mod statement;
pub mod text;
pub mod vector_pointer;
pub mod worker_checkpoints;

/// A memory's sealed active generation, canonical assertions and stage receipt.
pub const SPACE_ASSERTION_SETS_TABLE: redb::TableDefinition<[u8; 16], (u64, &[u8])> =
    redb::TableDefinition::new("__space_assertion_sets");

/// Namespace, space and memory map to grace expiry, publication LSN and sealed set.
pub type AssertionForgetUndoKey = (u32, [u8; 16], [u8; 16]);
pub const SPACE_ASSERTION_FORGET_UNDO_TABLE: redb::TableDefinition<
    AssertionForgetUndoKey,
    (u64, u64, &[u8]),
> = redb::TableDefinition::new("__space_assertion_forget_undo");

/// The newest rebuild target and cursor in an exact-space records database.
pub const SPACE_SCHEMA_REBUILD_STATE_TABLE: redb::TableDefinition<(), &[u8]> =
    redb::TableDefinition::new("__space_schema_rebuild_state");

/// An invalid archive at a specific durable table address.
#[derive(Debug, thiserror::Error)]
#[error("invalid stored row in {table} at key {key}: {source}")]
pub struct StoredRowDecodeError {
    table: &'static str,
    key: String,
    #[source]
    source: rkyv::rancor::Error,
}

impl StoredRowDecodeError {
    fn new(table: &'static str, key: &[u8], source: rkyv::rancor::Error) -> Self {
        Self {
            table,
            key: format!("{key:02x?}"),
            source,
        }
    }
}

/// Preserve the archive's redb type identity while reading its raw bytes.
#[derive(Debug)]
pub struct ArchiveBytes<V>(std::marker::PhantomData<V>);

impl<V: redb::Value> redb::Value for ArchiveBytes<V> {
    type SelfType<'a>
        = &'a [u8]
    where
        Self: 'a;
    type AsBytes<'a>
        = &'a [u8]
    where
        Self: 'a;

    fn fixed_width() -> Option<usize> {
        V::fixed_width()
    }

    fn from_bytes<'a>(data: &'a [u8]) -> Self::SelfType<'a>
    where
        Self: 'a,
    {
        data
    }

    fn as_bytes<'a, 'b: 'a>(value: &'a Self::SelfType<'b>) -> Self::AsBytes<'a>
    where
        Self: 'a,
        Self: 'b,
    {
        value
    }

    fn type_name() -> redb::TypeName {
        V::type_name()
    }
}

/// Boilerplate `redb::Value` impl for an rkyv-archived struct.
///
/// Each value type in the phase bodies uses the same encoding
/// pattern (rkyv with `check_bytes`, deserialize-on-read, a stable type name). This macro emits that impl from the type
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
/// [`crate::MetadataDb::open`].
///
/// Not every table in the main database is listed. `entity_types_by_scope`,
/// `memory_artifact_sections`, `predicate_review_queue`, `space_residency`,
/// `resident_budget` and `current_relations_by_memory` are created by their first write, so every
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
/// Memory embeddings have no row table to materialize. Their frame pointers are
/// materialized here, and vector bytes live in the owning space's segments.
/// Entity vectors' queue, pointer, receipt and placement tables are
/// materialized here as well.
///
/// Tables that live in their own redb files — api_keys, llm_credentials,
/// llm_cache, erasure_receipts and the aid cache above — self-init inside
/// their own `open()` constructors and are NOT listed here.
pub fn materialize_all_tables(wtxn: &::redb::WriteTransaction) -> Result<(), ::redb::TableError> {
    use audit::{
        ENTITY_RESOLUTION_AUDIT_TABLE, EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE,
        EXTRACTOR_AUDIT_BY_MEMORY_TABLE, EXTRACTOR_AUDIT_BY_TIME_TABLE, EXTRACTOR_AUDIT_TABLE,
    };
    use checkpoint::CHECKPOINTS_TABLE;
    use contradiction::STATEMENT_CONTRADICTION_AUDIT_TABLE;
    use counter_reconcile_cursor::COUNTER_RECONCILE_CURSOR_TABLE;
    use edge::{EDGES_REVERSE_TABLE, EDGES_TABLE, INSPECT_LINKS_TABLE};
    use entity::{
        ENTITIES_TABLE, ENTITY_ALIAS_TAGS_TABLE, ENTITY_BY_NAME_TAG_TABLE, ENTITY_BY_TYPE_TABLE,
        ENTITY_MERGED_FROM_TABLE, ENTITY_TRIGRAMS_TABLE, ENTITY_VECTORS_TABLE,
    };
    use entity_mention::{
        ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_BY_SUBJECT_TABLE, ENTITY_MENTIONS_TABLE,
        ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE, ENTITY_MENTION_CITATIONS_TABLE,
        RELATIONS_BY_SUBJECT_TABLE,
    };
    use entity_type::{ENTITY_TYPES_BY_SCOPE_TABLE, ENTITY_TYPES_TABLE};
    use extraction_queue::EXTRACTION_QUEUE_TABLE;
    use extractor::{EXTRACTORS_BY_SCOPE_TABLE, EXTRACTORS_TABLE, EXTRACTOR_ID_HIGH_WATER_TABLE};
    use extractor_audit::EXTRACTOR_PIPELINE_AUDIT_TABLE;
    use fingerprint::{DEDUP_MAC_KEYS_TABLE, FINGERPRINTS_TABLE};
    use forget_undo::FORGET_UNDO_LOG_TABLE;
    use id_cursor::{
        ARENA_SLOT_CURSOR_TABLE, ENTITY_TYPE_ID_CURSOR_TABLE, KIND_BYTE_CURSOR_TABLE,
        NAMESPACE_ID_CURSOR_TABLE,
    };
    use idempotency::IDEMPOTENCY_TABLE;
    use kind::{KINDS_BY_BYTE_TABLE, KINDS_TABLE};
    use llm_spend::LLM_SPEND_TABLE;
    use memory::{
        MEMORIES_BY_SCOPE_TABLE, MEMORIES_BY_SPACE_SAID_AT_TABLE, MEMORIES_BY_SPACE_TIMELINE_TABLE,
        MEMORIES_TABLE,
    };
    use merge::{ENTITY_MERGE_AUDIT_OVERFLOW, MERGE_LOG_TABLE};
    use merge_review_queue::{MERGE_REVIEW_BY_STATUS_TABLE, MERGE_REVIEW_QUEUE_TABLE};
    use namespace::{NAMESPACES_TABLE, NAMESPACE_BY_NAME_TABLE};
    use next_lsn::NEXT_LSN_TABLE;
    use predicate::{
        PREDICATES_BY_SCOPE_TABLE, PREDICATES_TABLE, PREDICATE_EMBEDDINGS_TABLE,
        PREDICATE_ID_HIGH_WATER_TABLE, PREDICATE_SURFACES_TABLE,
    };
    use relation::{
        RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE, RELATION_TYPE_EMBEDDINGS_TABLE,
    };
    use relation_type::{
        RELATION_TYPES_BY_SCOPE_TABLE, RELATION_TYPES_TABLE, RELATION_TYPE_ID_HIGH_WATER_TABLE,
    };
    use schema_version::{SCHEMA_ACTIVE_VERSIONS_TABLE, SCHEMA_VERSIONS_TABLE};
    use session::{SESSIONS_TABLE, SESSION_BY_SCOPE_TABLE};
    use slot_version::SLOT_VERSIONS_TABLE;
    use space::SPACES_TABLE;
    use statement::{
        EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_CELL_TABLE, STATEMENTS_BY_EVIDENCE_TABLE,
        STATEMENTS_BY_OBJECT_ENTITY_TABLE, STATEMENTS_BY_OCCURRED_TABLE,
        STATEMENTS_BY_PREDICATE_ID_TABLE, STATEMENTS_BY_PREDICATE_TABLE,
        STATEMENTS_BY_SUBJECT_ID_TABLE, STATEMENTS_BY_SUBJECT_TABLE, STATEMENT_CHAIN_TABLE,
    };
    use text::TEXTS_TABLE;
    use vector_pointer::MEMORY_VECTOR_POINTERS_TABLE;
    use worker_checkpoints::WORKER_CHECKPOINTS_TABLE;

    let _ = wtxn.open_table(SPACES_TABLE)?;
    crate::space_stats::materialize(wtxn)?;
    crate::snapshot::materialize_versions(wtxn)?;
    crate::space_stats::materialize_index_counts(wtxn)?;
    let _ = wtxn.open_table(MEMORY_VECTOR_POINTERS_TABLE)?;
    vector_pointer::materialize_vector_placement_tables(wtxn)?;
    memory_ivf_list::materialize(wtxn)?;
    memory_ivf_pending::materialize(wtxn)?;
    let _ = wtxn.open_table(EXTRACTOR_AUDIT_TABLE)?;
    let _ = wtxn.open_table(EXTRACTOR_AUDIT_BY_MEMORY_TABLE)?;
    let _ = wtxn.open_table(EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE)?;
    let _ = wtxn.open_table(EXTRACTOR_AUDIT_BY_TIME_TABLE)?;
    let _ = wtxn.open_table(ENTITY_RESOLUTION_AUDIT_TABLE)?;
    let _ = wtxn.open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)?;
    let _ = wtxn.open_table(CHECKPOINTS_TABLE)?;
    let _ = wtxn.open_table(SESSIONS_TABLE)?;
    let _ = wtxn.open_table(SESSION_BY_SCOPE_TABLE)?;
    let _ = wtxn.open_table(EDGES_TABLE)?;
    let _ = wtxn.open_table(EDGES_REVERSE_TABLE)?;
    let _ = wtxn.open_table(INSPECT_LINKS_TABLE)?;
    let _ = wtxn.open_table(ENTITY_TYPES_TABLE)?;
    let _ = wtxn.open_table(ENTITY_TYPES_BY_SCOPE_TABLE)?;
    let _ = wtxn.open_table(ENTITY_TYPE_ID_CURSOR_TABLE)?;
    let _ = wtxn.open_table(ENTITIES_TABLE)?;
    let _ = wtxn.open_table(ENTITY_BY_NAME_TAG_TABLE)?;
    let _ = wtxn.open_table(ENTITY_ALIAS_TAGS_TABLE)?;
    let _ = wtxn.open_table(crate::entity::subject_names::SUBJECT_NAMES_TABLE)?;
    let _ = wtxn.open_table(crate::entity::subject_names::SUBJECT_NAMES_BY_ENTITY_TABLE)?;
    open_reference::materialize(wtxn)?;
    crate::entity::distinct::materialize(wtxn)?;
    let _ = wtxn.open_table(ENTITY_MENTIONS_TABLE)?;
    let _ = wtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE)?;
    let _ = wtxn.open_table(ENTITY_MENTION_CITATIONS_BY_SESSION_TABLE)?;
    let _ = wtxn.open_table(ENTITY_MENTIONS_BY_SUBJECT_TABLE)?;
    let _ = wtxn.open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)?;
    entity_mention::materialize_entity_facets(wtxn)?;
    let _ = wtxn.open_table(RELATIONS_BY_SUBJECT_TABLE)?;
    let _ = wtxn.open_table(ENTITY_TRIGRAMS_TABLE)?;
    let _ = wtxn.open_table(ENTITY_BY_TYPE_TABLE)?;
    let _ = wtxn.open_table(ENTITY_MERGED_FROM_TABLE)?;
    let _ = wtxn.open_table(entity_class::ENTITIES_BY_CLASS_TABLE)?;
    let _ = wtxn.open_table(entity_class::CLASSES_BY_ENTITY_TABLE)?;
    let _ = wtxn.open_table(set_members::SET_MEMBERS_TABLE)?;
    let _ = wtxn.open_table(set_members::SET_MEMBER_CLAIMS_TABLE)?;
    let _ = wtxn.open_table(ENTITY_VECTORS_TABLE)?;
    let _ = wtxn.open_table(EXTRACTION_QUEUE_TABLE)?;
    let _ = wtxn.open_table(EXTRACTORS_TABLE)?;
    let _ = wtxn.open_table(EXTRACTORS_BY_SCOPE_TABLE)?;
    let _ = wtxn.open_table(EXTRACTOR_ID_HIGH_WATER_TABLE)?;
    let _ = wtxn.open_table(EXTRACTOR_PIPELINE_AUDIT_TABLE)?;
    let _ = wtxn.open_table(FINGERPRINTS_TABLE)?;
    let _ = wtxn.open_table(DEDUP_MAC_KEYS_TABLE)?;
    let _ = wtxn.open_multimap_table(lexical_postings::LEXICAL_POSTINGS_TABLE)?;
    let _ = wtxn.open_multimap_table(lexical_postings::LEXICAL_FORWARD_TABLE)?;
    let _ = wtxn.open_table(lexical_postings::LEXICAL_KEY_TABLE)?;
    let _ = wtxn.open_table(lexical_postings::LEXICAL_KEY_ID_TABLE)?;
    let _ = wtxn.open_table(FORGET_UNDO_LOG_TABLE)?;
    let _ = wtxn.open_table(IDEMPOTENCY_TABLE)?;
    let _ = wtxn.open_table(crate::legal_hold::LEGAL_HOLDS_TABLE)?;
    let _ = wtxn.open_table(ARENA_SLOT_CURSOR_TABLE)?;
    let _ = wtxn.open_table(KIND_BYTE_CURSOR_TABLE)?;
    let _ = wtxn.open_table(KINDS_BY_BYTE_TABLE)?;
    let _ = wtxn.open_table(KINDS_TABLE)?;
    let _ = wtxn.open_table(LLM_SPEND_TABLE)?;
    let _ = wtxn.open_table(MEMORIES_TABLE)?;
    drop(wtxn.open_table(memory_source::MEMORY_SOURCE_TABLE)?);
    memory_counts::materialize(wtxn)?;
    let _ = wtxn.open_table(MEMORIES_BY_SPACE_TIMELINE_TABLE)?;
    let _ = wtxn.open_table(MEMORIES_BY_SPACE_SAID_AT_TABLE)?;
    let _ = wtxn.open_table(MEMORIES_BY_SCOPE_TABLE)?;
    let _ = wtxn.open_table(MERGE_LOG_TABLE)?;
    let _ = wtxn.open_table(ENTITY_MERGE_AUDIT_OVERFLOW)?;
    let _ = wtxn.open_table(MERGE_REVIEW_QUEUE_TABLE)?;
    let _ = wtxn.open_table(MERGE_REVIEW_BY_STATUS_TABLE)?;
    let _ = wtxn.open_table(NAMESPACE_BY_NAME_TABLE)?;
    let _ = wtxn.open_table(NAMESPACE_ID_CURSOR_TABLE)?;
    let _ = wtxn.open_table(NAMESPACES_TABLE)?;
    let _ = wtxn.open_table(NEXT_LSN_TABLE)?;
    let _ = wtxn.open_table(PREDICATES_TABLE)?;
    let _ = wtxn.open_table(PREDICATES_BY_SCOPE_TABLE)?;
    let _ = wtxn.open_table(PREDICATE_EMBEDDINGS_TABLE)?;
    let _ = wtxn.open_table(PREDICATE_ID_HIGH_WATER_TABLE)?;
    let _ = wtxn.open_table(PREDICATE_SURFACES_TABLE)?;
    let _ = wtxn.open_table(RELATION_METADATA_TABLE)?;
    let _ = wtxn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
    let _ = wtxn.open_table(RELATION_TYPES_TABLE)?;
    let _ = wtxn.open_table(RELATION_TYPES_BY_SCOPE_TABLE)?;
    let _ = wtxn.open_table(RELATION_TYPE_EMBEDDINGS_TABLE)?;
    let _ = wtxn.open_table(RELATION_TYPE_ID_HIGH_WATER_TABLE)?;
    let _ = wtxn.open_table(SCHEMA_VERSIONS_TABLE)?;
    let _ = wtxn.open_table(SCHEMA_ACTIVE_VERSIONS_TABLE)?;
    let _ = wtxn.open_table(SLOT_VERSIONS_TABLE)?;
    crate::space_stats::materialize_statement_rows(wtxn)?;
    let _ = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?;
    let _ = wtxn.open_table(statement::STATEMENTS_BY_STATED_BY_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_CELL_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_PREDICATE_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_OCCURRED_TABLE)?;
    let _ = wtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)?;
    let _ = wtxn.open_table(statement::STATEMENTS_BY_SESSION_TABLE)?;
    let _ = wtxn.open_table(relation::RELATIONS_BY_SESSION_TABLE)?;
    let _ = wtxn.open_table(STATEMENT_CHAIN_TABLE)?;
    let _ = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
    let _ = wtxn.open_table(TEXTS_TABLE)?;
    let _ = wtxn.open_table(WORKER_CHECKPOINTS_TABLE)?;
    let _ = wtxn.open_table(COUNTER_RECONCILE_CURSOR_TABLE)?;
    entity_collect_cursor::materialize(wtxn)?;
    crate::space_edit::materialize_space_edit_receipts(wtxn)?;
    crate::space_txn_receipt::materialize_space_txn_receipts(wtxn)?;
    crate::space_claim::materialize_space_claim_receipts(wtxn)?;
    #[cfg(target_os = "linux")]
    crate::SpaceCreateReceipt::materialize_table(wtxn)?;
    crate::entity::duplicates::materialize_merge_proposal_tables(wtxn)?;
    crate::space_schema::materialize_space_schema_tables(wtxn)?;
    let _ = wtxn.open_table(SPACE_SCHEMA_REBUILD_STATE_TABLE)?;
    let _ = wtxn.open_table(SPACE_ASSERTION_SETS_TABLE)?;
    let _ = wtxn.open_table(SPACE_ASSERTION_FORGET_UNDO_TABLE)?;
    let _ = wtxn.open_table(crate::space_settlement::memory_resolution::MEMORY_RESOLUTION_TABLE)?;
    let _ = wtxn.open_table(crate::tables::entity::ENTITY_DESCRIPTION_ANCHORS_TABLE)?;
    let _ = wtxn.open_table(crate::tables::entity::ENTITY_DESCRIPTION_WORDS_TABLE)?;
    crate::space_usage::materialize_space_usage_tables(wtxn)?;
    crate::space_link::materialize_space_link_tables(wtxn)?;
    crate::space_work_hint::materialize_work_pending_table(wtxn)?;
    crate::space_repair_journal::materialize_space_repair_intent(wtxn)?;
    crate::space_session_index::materialize_space_session_index(wtxn)?;
    crate::space_exchange::materialize_tables(wtxn)?;
    session::materialize_session_ordinals(wtxn)?;
    crate::space_entity_vectors::materialize_space_entity_vector_tables(wtxn)?;
    crate::space_statement_vectors::materialize_space_statement_vector_tables(wtxn)?;
    Ok(())
}

#[cfg(all(test, not(miri)))]
pub fn fresh_db(dir: &tempfile::TempDir) -> redb::Database {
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

#[cfg(all(test, not(miri)))]
mod tests {
    use super::entity::{merged_from_bounds, ENTITY_MERGED_FROM_TABLE};
    use super::scope::RowScope;
    use redb::{ReadableDatabase, ReadableTable, ReadableTableMetadata};

    /// A survivor read opens the merged-from table on a read transaction, so
    /// a freshly materialized store holds it, empty.
    #[test]
    fn materialize_creates_the_merged_from_table() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = super::fresh_db(&dir);
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(ENTITY_MERGED_FROM_TABLE).unwrap();
        let (lo, hi) = merged_from_bounds(
            RowScope::from_bytes(1, [0xA1; 16]),
            brain_core::EntityId::new(),
        );
        assert_eq!(table.range(lo..=hi).unwrap().count(), 0);
    }

    /// Edit receipts and merge proposals are read on a read transaction with
    /// no missing-table fallback, so a freshly materialized store holds both,
    /// empty.
    #[test]
    fn materialize_creates_the_edit_receipt_and_merge_proposal_tables() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = super::fresh_db(&dir);
        let rtxn = db.begin_read().unwrap();
        let identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId::new(),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        let receipt = crate::space_edit::read_space_edit_receipt(
            &rtxn,
            identity,
            brain_core::NamespaceId::from(7),
            brain_core::RequestId::new(),
        )
        .unwrap();
        assert!(receipt.is_none());
        let proposals =
            crate::entity::merge_proposals_of(&rtxn, brain_core::EntityId::new()).unwrap();
        assert!(proposals.is_empty());
    }

    /// The link queue, link receipts and work hints are read on a read
    /// transaction with no missing-table fallback, so a freshly materialized
    /// store holds all three, empty.
    #[test]
    fn materialize_creates_the_link_and_work_hint_tables() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = super::fresh_db(&dir);
        let rtxn = db.begin_read().unwrap();
        assert!(crate::link_queue(&rtxn, 8).unwrap().is_empty());
        let identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId::new(),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        assert!(crate::read_space_link_receipt(&rtxn, identity, [7; 16])
            .unwrap()
            .is_none());
        let space = brain_core::SpaceId::new();
        assert!(crate::work_pending_get(&rtxn, space).unwrap().is_none());
        assert!(crate::work_pending_list(&rtxn, None, None, 8)
            .unwrap()
            .is_empty());
    }

    /// Transaction, claim and create receipts are read on a read transaction
    /// with no missing-table fallback, so a freshly materialized store holds
    /// all four tables, empty.
    #[test]
    fn materialize_creates_the_txn_claim_and_create_receipt_tables() {
        let dir = tempfile::TempDir::new().unwrap();
        let db = super::fresh_db(&dir);
        let rtxn = db.begin_read().unwrap();
        let identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId::new(),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        let transaction = brain_core::TxnId(uuid::Uuid::now_v7());
        assert!(crate::read_space_txn_receipt(&rtxn, identity, transaction)
            .unwrap()
            .is_none());
        assert!(
            crate::space_txn_receipt::space_txn_receipt_eviction_floor(&rtxn)
                .unwrap()
                .is_none()
        );
        assert!(crate::read_space_claim_receipt(
            &rtxn,
            identity,
            brain_core::NamespaceId::from(7),
            brain_core::RequestId::new(),
        )
        .unwrap()
        .is_none());
        #[cfg(target_os = "linux")]
        {
            let create: redb::TableDefinition<&[u8; 16], &[u8]> =
                redb::TableDefinition::new("__space_create_receipts");
            assert_eq!(rtxn.open_table(create).unwrap().len().unwrap(), 0);
        }
    }

    /// The entity vector queue, pointers, receipts and placement index are
    /// read on a read transaction with no missing-table fallback, so a
    /// freshly materialized store answers every reader empty.
    #[test]
    fn materialize_creates_the_entity_vector_tables() {
        use crate::space_entity_vectors::{
            entity_embed_queue, entity_vector_placements, entity_vector_pointer,
            entity_vector_rows, read_space_entity_vectors_receipt,
        };
        let dir = tempfile::TempDir::new().unwrap();
        let db = super::fresh_db(&dir);
        let rtxn = db.begin_read().unwrap();
        let keys = super::entity_mention::InMemoryEntityKeys::new([0x5A; 32]);
        assert!(entity_embed_queue(&rtxn, &keys, 8).unwrap().is_empty());
        let identity = brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId::new(),
            uuid::Uuid::now_v7(),
        )
        .unwrap();
        assert!(read_space_entity_vectors_receipt(&rtxn, identity, [7; 16])
            .unwrap()
            .is_none());
        let entity = brain_core::EntityId::new();
        assert!(entity_vector_pointer(&rtxn, entity).unwrap().is_none());
        let scope = RowScope::new(brain_core::NamespaceId::from(7), identity.space());
        let frames = brain_storage::layout::SpacePaths::at(dir.path().join("ns"), identity.space());
        let page = entity_vector_rows(&rtxn, &frames, scope, &keys, None, 8).unwrap();
        assert!(page.rows.is_empty());
        assert!(page.resume_after.is_none());
        let placements = entity_vector_placements(&rtxn, scope).unwrap();
        assert!(placements.last_segment().unwrap().is_none());
        assert!(placements.first_segment(0, u64::MAX).unwrap().is_none());
        assert!(placements.first_at_or_after(0, 0).unwrap().is_none());
        let (rows, next) = placements.frame_rows(0, 0, u64::MAX).unwrap();
        assert!(rows.is_empty());
        assert!(next.is_none());
    }
}
