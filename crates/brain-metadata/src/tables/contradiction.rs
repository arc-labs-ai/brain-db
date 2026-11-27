//! `statement_contradiction_audit` — durable record of Fact-vs-Fact
//! contradictions detected at `statement_create` time.
//!
//! When a new Fact disagrees with an already-active Fact on the same
//! `(subject, predicate)` (different object, overlapping validity), the
//! insert still proceeds — coexisting Facts are allowed — but the
//! conflict is recorded here so an operator can find and reconcile it
//! via `ADMIN_LIST_PENDING_CONTRADICTIONS`.
//!
//! The row is keyed by `(namespace, space, subject, predicate_id)`: at
//! most one open contradiction per cell, so re-detection updates the same
//! row rather than fanning out duplicates. The row is **self-contained**
//! — it stores the contradicting statement ids — so liveness is
//! re-checked directly against `statements` at list time (the
//! `statements_by_subject` index is single-value and cannot enumerate
//! coexisting Facts).

use crate::impl_redb_rkyv_value;
use crate::tables::scope::RowScope;
use brain_core::{AuditId, EntityId, PredicateId};
use redb::TableDefinition;

/// `ContradictionAudit::outcome` byte values. Stable; never reassigned.
pub mod contradiction_outcome {
    /// The contradiction is still live (≥2 coexisting current Facts with
    /// distinct objects). Surfaced by `ADMIN_LIST_PENDING_CONTRADICTIONS`.
    pub const PENDING: u8 = 0;
    /// The contradiction no longer holds — one side was superseded,
    /// retracted, or tombstoned, leaving ≤1 distinct object.
    pub const RESOLVED: u8 = 1;
}

/// `(namespace_id, space_id_bytes, subject_bytes, predicate_id) →
/// `ContradictionAudit`. One open row per cell.
///
/// **The contest index, keyed on the same cell as the cell index** — the
/// `(subject, predicate)` pair under the same leading `(namespace, space)`
/// scope prefix every other secondary index carries. The prefix is the
/// tenant wall: a contest opened in one space is a different row from a
/// contest on the same pair in another, so opening one cannot overwrite the
/// other and closing one cannot close the other. Spaces are different
/// worlds and nothing joins them (§3c), which is as true of a disagreement
/// as of the claims that produced it.
///
/// A space purge range-deletes its own prefix, so a contest row cannot
/// outlive the space that produced it — it names a subject id and a
/// predicate id, which is an identifier record outside every data key.
pub const STATEMENT_CONTRADICTION_AUDIT_TABLE: TableDefinition<
    'static,
    ContestIndexKey,
    ContradictionAudit,
> = TableDefinition::new("statement_contradiction_audit");

/// One key of [`STATEMENT_CONTRADICTION_AUDIT_TABLE`].
pub type ContestIndexKey = (u32, [u8; 16], [u8; 16], u32);

/// Build the contest-index key addressing the contest over one cell.
#[must_use]
pub fn contest_index_key(
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
) -> ContestIndexKey {
    (
        scope.namespace_id,
        scope.space_id_bytes,
        subject.to_bytes(),
        predicate.raw(),
    )
}

/// The inclusive range covering every contest row in one scope.
#[must_use]
pub fn contest_index_scope_bounds(scope: RowScope) -> (ContestIndexKey, ContestIndexKey) {
    (
        (scope.namespace_id, scope.space_id_bytes, [0u8; 16], 0),
        (
            scope.namespace_id,
            scope.space_id_bytes,
            [0xffu8; 16],
            u32::MAX,
        ),
    )
}

#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct ContradictionAudit {
    /// Stable UUIDv7-shaped id, **derived** from the write that opened the
    /// contest (`statement::contest_audit_id`) and preserved across updates.
    /// Lets operators reference a specific contradiction and pass the
    /// reference back; derived rather than minted so that a corpus restored
    /// from the log answers to the id the operator was given.
    pub audit_id_bytes: [u8; 16],
    pub subject_bytes: [u8; 16],
    pub predicate_id: u32,
    /// The disagreeing statement ids. Pruned to the still-live subset
    /// whenever the row is re-checked.
    pub contradicting_statement_ids: Vec<[u8; 16]>,
    pub detected_at_unix_nanos: u64,
    /// Wall-clock at which the contradiction was found resolved, or
    /// `None` while still pending.
    pub resolved_at_unix_nanos: Option<u64>,
    /// [`contradiction_outcome`] discriminant.
    pub outcome: u8,
}

impl ContradictionAudit {
    #[must_use]
    pub fn audit_id(&self) -> AuditId {
        AuditId::from(self.audit_id_bytes)
    }
}

impl_redb_rkyv_value!(ContradictionAudit, "brain_metadata::ContradictionAudit");
