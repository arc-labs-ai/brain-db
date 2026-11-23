//! Statement metadata operations.
//!
//! Free functions over `redb::{ReadTransaction, WriteTransaction}`,
//! mirroring the [`crate::entity::ops`] / [`crate::schema::predicate`]
//! precedent. Every mutation runs inside the caller-supplied write
//! txn; commit is the caller's responsibility, which keeps multi-table
//! atomicity in the substrate's single-writer-per-shard discipline.
//!
//! - [`crud`]: create / get + the shared invariant + index helpers.
//! - [`supersede`]: supersession chain mechanics.
//! - [`tombstone`]: soft-delete (`tombstone`) and retract.
//! - [`list`]: listing, history-walk, contradiction surface, filter
//!   struct.
//! - [`evidence`]: inline/overflow evidence packing and reclamation.
//! - [`contradiction`]: the Fact-vs-Fact audit surface.
//! - [`embed_queue`]: statements awaiting an embedding.

pub mod contradiction;
pub mod crud;
pub mod embed_queue;
pub mod evidence;
pub mod list;
pub mod supersede;
pub mod tombstone;

// Flat re-exports so `brain_metadata::statement::*` covers the original
// statement_ops API surface without consumers having to walk the
// sub-modules.
pub use contradiction::{
    contradiction_audit_list_pending, contradiction_audit_names, contradiction_audit_record,
};
pub use crud::{
    add_to_predicate_index, allocate_evidence_overflow, evidence_overflow_load,
    flip_by_subject_to_current, rekey_predicate_index, remove_from_predicate_index,
    statement_create, statement_get,
};
pub use embed_queue::{
    statement_embed_queue_len, statement_embed_queue_peek, statement_embed_queue_remove,
    statement_embed_queue_remove_many, statement_embed_queue_seed_all_live,
};
pub use evidence::{
    pack_evidence_entries, pack_evidence_ids, read_evidence_entries_w, read_evidence_ids,
    read_evidence_ids_w, reclaim_evidence_overflow,
};
pub use list::{
    statement_history, statement_history_page, statement_list, statement_list_page,
    statements_citing_memory, statements_contradicting, StatementHistoryPage, StatementListCursor,
    StatementListFilter, StatementPage, StatementPageExtra, DEFAULT_LIST_LIMIT,
};
pub use supersede::{
    statement_supersede, JudgeError, JudgeFuture, JudgeVerdict, StatementJudge,
    StatementSimilarityCandidate, StatementSimilaritySource,
};
pub use tombstone::{statement_retract, statement_tombstone};

use brain_core::{EntityId, EntityTypeId, StatementId, StatementKind};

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
