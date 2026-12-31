//! Statement metadata operations.
//!
//! Free functions over `redb::{ReadTransaction, WriteTransaction}`,
//! mirroring the [`crate::entity::ops`] / [`crate::schema::predicate`]
//! precedent. Every mutation runs inside the caller-supplied write
//! txn; commit is the caller's responsibility, which keeps multi-table
//! atomicity in the substrate's single-writer-per-shard discipline.
//!
//! - [`crud`]: create / get + index helpers.
//! - [`supersede`]: supersession chain mechanics.
//! - [`tombstone`]: soft-delete (`tombstone`) and retract.
//! - [`list`]: listing, the cell read, history-walk, the contested-cell
//!   surface, filter struct.
//! - [`evidence`]: inline/overflow evidence packing and reclamation.
//! - [`resolve`]: the truth ladder over a `(subject, predicate)` cell,
//!   and the contest index a contested cell is read from.
//! - `cell`: the write path into a cell — the verdict and the rows it
//!   writes.
//! - `row_write`: the row writes every statement mutation shares.
//! - [`embed_text`]: the canonical text the Statement HNSW embeds.

mod cell;
pub use cell::{withdraw_origin_claims, CellWithdrawn};
mod cell_log;
pub use cell_log::{
    cell_by_origin_scope_bounds, cell_log_scope_bounds, CellLogEntry, CellLogKey, CellOrder,
    CELL_LOG_BY_ORIGIN_TABLE, CELL_LOG_TABLE,
};
pub mod crud;
pub mod embed_text;
pub mod evidence;
pub mod list;
mod live;
pub use live::{
    has_no_withdrawal, withdrawn_by_operation, withdrawn_undated, RecordView, StatementEligibility,
};
#[cfg(test)]
mod canonical_citation_tests;
pub mod resolve;
mod row_write;
pub use row_write::CanonicalOrder;
pub mod supersede;
pub mod tombstone;
pub mod vector_frames;

// Flat re-exports so `brain_metadata::statement::*` covers the original
// statement_ops API surface without consumers having to walk the
// sub-modules.
pub use crud::{
    add_to_predicate_index, allocate_evidence_overflow, cell_index_insert, cell_index_remove,
    cell_index_resubject, cell_index_set_current, evidence_overflow_load,
    flip_by_subject_to_current, rekey_predicate_index, remove_from_predicate_index,
    remove_from_session_index, set_occurred_posting, set_predicate_posting, statement_create,
    statement_create_ordered, statement_create_resolved, statement_get, statement_get_scoped,
    statement_schema_version, write_statement_rows,
};
pub use embed_text::{render_embed_text, render_statement_value};
pub use evidence::{
    evidence_overflow_put, pack_evidence_entries, pack_evidence_ids, read_evidence_entries_w,
    read_evidence_ids, read_evidence_ids_w, reclaim_evidence_overflow,
};
pub use list::{
    statement_cell_read, statement_history, statement_history_page, statement_list,
    statement_list_accessed, statement_list_in_session, statement_list_page,
    statements_citing_memory, statements_contesting, CellReadout, ListAccess, ListIndex,
    StatementHistoryPage, StatementListCursor, StatementListFilter, StatementPage,
    StatementPageExtra, DEFAULT_LIST_LIMIT,
};
pub use resolve::{
    cell_resettle, cell_resettle_revert, contest_audit_id, contest_claims, contest_list_open,
    contest_names, contest_record, contest_resolve, contest_restore, contest_resubject,
    currency_from_byte, currency_to_byte, CellEnding, ContestMoved,
};
pub use supersede::{
    statement_supersede, JudgeError, JudgeFuture, JudgeVerdict, StatementJudge,
    StatementSimilarityCandidate, StatementSimilaritySource,
};
pub use tombstone::{statement_retract, statement_tombstone, tombstone_currency};

use brain_core::{AuditId, EntityId, EntityTypeId, MemoryId, StatementId, StatementKind};

// ---------------------------------------------------------------------------
// Errors.
// ---------------------------------------------------------------------------

#[derive(thiserror::Error, Debug)]
pub enum StatementOpError {
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),

    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),

    #[error("kind registry: {0}")]
    Kind(#[from] crate::schema::kind::KindOpError),

    #[error("statement {0:?} not found")]
    NotFound(StatementId),

    #[error("statement {0:?} already exists")]
    AlreadyExists(StatementId),

    #[error("predicate {0} not registered")]
    UnknownPredicate(u32),

    #[error("subject {0:?} not registered")]
    UnknownSubject(EntityId),

    /// Missing and non-resident memory references share one refusal.
    #[error("evidence memory {0:?} not found")]
    UnknownEvidenceMemory(MemoryId),

    #[error("object entity {0:?} not registered")]
    UnknownObjectEntity(EntityId),

    /// The predicate declares `object: Entity<Type>` and the object
    /// entity has a different entity type.
    #[error(
        "object entity {entity:?} has entity type {actual:?} but predicate requires {expected:?}"
    )]
    ObjectEntityTypeMismatch {
        entity: EntityId,
        expected: EntityTypeId,
        actual: EntityTypeId,
    },

    #[error(
        "subject entity {entity:?} has entity type {actual:?} but predicate requires {expected:?}"
    )]
    SubjectEntityTypeMismatch {
        entity: EntityId,
        expected: EntityTypeId,
        actual: EntityTypeId,
    },

    #[error("invalid argument: {0}")]
    InvalidArgument(&'static str),

    #[error("statement {statement:?} is contested{}", match .contest {
        Some(id) => format!(" in open contest {id:?}"),
        None => " with no open contest".into(),
    })]
    Contested {
        statement: StatementId,
        contest: Option<AuditId>,
    },

    #[error("statement {0:?} already superseded by {1:?}")]
    AlreadySuperseded(StatementId, StatementId),

    #[error("statement {0:?} is tombstoned")]
    AlreadyTombstoned(StatementId),

    #[error("events cannot be superseded")]
    EventCannotSupersede,

    #[error("kind mismatch on supersede: old={old:?} new={new:?}")]
    KindMismatch {
        old: StatementKind,
        new: StatementKind,
    },

    #[error("subject mismatch on supersede")]
    SubjectMismatch,

    #[error("predicate mismatch on supersede")]
    PredicateMismatch,

    #[error("metadata row decode failed — file may be corrupt")]
    DecodeFailed,

    #[error("predicate op: {0}")]
    PredicateOp(#[from] crate::schema::predicate::PredicateOpError),

    #[error("entity op: {0}")]
    EntityOp(#[from] crate::entity::ops::EntityOpError),
}

impl From<crate::VersionStoreError> for StatementOpError {
    fn from(error: crate::VersionStoreError) -> Self {
        match error {
            crate::VersionStoreError::Table(error) => Self::Table(error),
            crate::VersionStoreError::Storage(error) => Self::Storage(error),
            error => Self::Storage(crate::snapshot::version_storage_error(error)),
        }
    }
}

impl From<crate::query_access::ScopedReadError> for StatementOpError {
    fn from(error: crate::query_access::ScopedReadError) -> Self {
        use crate::query_access::ScopedReadError;
        match error {
            ScopedReadError::Table(error) => Self::Table(error),
            ScopedReadError::Storage(error) => Self::Storage(error),
            ScopedReadError::Version(error) => error.into(),
            error => Self::Storage(crate::snapshot::version_storage_error(error)),
        }
    }
}
