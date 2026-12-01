//! `forget_undo_log` table: the additive undo journal that makes a
//! **soft** FORGET cascade reversible within the tombstone-grace window.
//!
//! The forward cascade ([`crate::cascade::cascade_forget_to_statements`]
//! / [`crate::cascade::cascade_forget_to_edges`]) strips a forgotten
//! memory from every dependent statement / relation: it drops the
//! evidence entry, removes the `STATEMENTS_BY_EVIDENCE` /
//! `RELATION_BY_EVIDENCE` reverse-index row, recomputes confidence, and
//! — when the memory was the sole evidence — tombstones the row with
//! reason `SourceMemoryForgotten`. All of that is lossy: nothing else
//! records which rows cited the memory or at what confidence.
//!
//! For a soft FORGET the cascade therefore writes one
//! [`ForgetUndoRecord`] per mutated dependent row *before/as* it mutates
//! it, capturing exactly what is needed to reverse the change. The
//! [`crate::cascade::cascade_revert_forget`] executor replays these
//! records to restore the pre-FORGET state, then deletes each consumed
//! row so a second revert run is a structural no-op.
//!
//! A **hard** FORGET is irreversible by design (the privacy escape
//! hatch), so it writes no undo records. Once the tombstone-grace window
//! passes and slot reclamation runs, the undo rows for that memory are
//! deleted too — after grace the forget can no longer be undone.
//!
//! The table is materialized by
//! [`crate::tables::materialize_all_tables`] on open, so a reader never
//! has to handle its absence.

use crate::tables::scope::RowScope;
use redb::TableDefinition;

/// `(namespace_id, space_id_bytes, forgotten_memory_id_bytes, dependent_record_id_bytes)` →
/// [`ForgetUndoRecord`].
///
/// Readers must hold the forgotten memory's scope. Each scope occupies one
/// contiguous range, with each memory's dependents contiguous inside it.
/// The dependent id names a statement or relation; `record_kind` identifies
/// the dependent table.
pub const FORGET_UNDO_LOG_TABLE: TableDefinition<'static, ForgetUndoKey, ForgetUndoRecord> =
    TableDefinition::new("forget_undo_log");

/// Scope, forgotten memory, and the dependent record to restore.
pub type ForgetUndoKey = (u32, [u8; 16], [u8; 16], [u8; 16]);

/// Address one dependent in the forgotten memory's scope.
#[must_use]
pub fn forget_undo_key(scope: RowScope, memory: [u8; 16], dependent: [u8; 16]) -> ForgetUndoKey {
    (scope.namespace_id, scope.space_id_bytes, memory, dependent)
}

/// Inclusive bounds for every dependent of one scoped memory.
#[must_use]
pub fn forget_undo_memory_bounds(
    scope: RowScope,
    memory: [u8; 16],
) -> (ForgetUndoKey, ForgetUndoKey) {
    (
        forget_undo_key(scope, memory, [0; 16]),
        forget_undo_key(scope, memory, [0xff; 16]),
    )
}

/// Inclusive bounds for every undo record in one scope.
#[must_use]
pub fn forget_undo_scope_bounds(scope: RowScope) -> (ForgetUndoKey, ForgetUndoKey) {
    (
        forget_undo_key(scope, [0; 16], [0; 16]),
        forget_undo_key(scope, [0xff; 16], [0xff; 16]),
    )
}

/// [`ForgetUndoRecord::record_kind`] byte values.
pub mod record_kind {
    /// The dependent row lives in `STATEMENTS_TABLE`.
    pub const STATEMENT: u8 = 1;
    /// The dependent row lives in `RELATION_METADATA_TABLE`.
    pub const RELATION: u8 = 2;
}

/// [`ForgetUndoRecord::outcome`] byte values — what the forward cascade
/// did to the dependent row, so the revert executor knows how to invert
/// it.
pub mod outcome {
    /// The row kept other evidence; the cascade only dropped the
    /// forgotten memory's entry and recomputed confidence.
    pub const EVIDENCE_DROPPED: u8 = 1;
    /// The row's evidence list emptied but the row was kept (confidence
    /// threshold not crossed) with stale-evidence semantics.
    pub const KEPT_STALE: u8 = 2;
    /// The row's evidence list emptied and the row was tombstoned with
    /// reason `SourceMemoryForgotten`.
    pub const TOMBSTONED: u8 = 3;
}

/// One reversible unit of a soft FORGET cascade: everything needed to
/// re-attach the forgotten memory to one dependent statement / relation.
///
/// The dropped-evidence fields mirror
/// [`crate::tables::statement::EvidenceEntryRow`]; for a relation only
/// `dropped_memory_id_bytes` is meaningful (relation evidence carries no
/// per-entry writer / confidence / extractor), and the other four are zero.
#[derive(rkyv::Archive, rkyv::Serialize, rkyv::Deserialize, Debug, Clone, PartialEq)]
pub struct ForgetUndoRecord {
    /// [`record_kind`] discriminant — statement vs relation.
    pub record_kind: u8,
    /// The forgotten memory's id — half the key of the evidence entry the
    /// cascade stripped and the revert must re-attach.
    pub dropped_memory_id_bytes: [u8; 16],
    /// The other half: the writer that cited the forgotten memory. Restoring
    /// an entry under the wrong writer would file one source's citation under
    /// another's, which is a corroboration the fold would then honour. `0` for
    /// relation evidence.
    pub dropped_writer_key_id: u64,
    /// Dropped-entry confidence (milli). `0` for relation evidence.
    pub dropped_confidence_milli: u16,
    /// Dropped-entry timestamp. `0` for relation evidence.
    pub dropped_timestamp_unix_nanos: u64,
    /// Dropped-entry extractor id. `0` for relation evidence.
    pub dropped_extractor_id: u32,
    /// The dependent row's confidence before the cascade mutated it.
    pub prior_confidence: f32,
    /// The dependent row's `is_current` byte before the cascade.
    pub prior_is_current: u8,
    /// The dependent row's `tombstone_reason` byte before the cascade
    /// (statements only; `0` for relations, which carry no reason).
    pub prior_tombstone_reason: u8,
    /// The dependent statement's evidence-overflow id before the cascade,
    /// if it owned one (statements only; always `None` for relations).
    pub prior_overflow_id_bytes: Option<[u8; 16]>,
    /// [`outcome`] discriminant — what the cascade did to this row.
    pub outcome: u8,
    /// Wall-clock (unix nanos) after which this undo row is no longer
    /// valid: the source memory's tombstone-grace expiry. Slot
    /// reclamation deletes undo rows past this instant so a post-grace
    /// forget stays irreversible.
    pub grace_expiry_unix_nanos: u64,
}

crate::impl_redb_rkyv_value!(ForgetUndoRecord, "brain_metadata::ForgetUndoRecord");

impl ForgetUndoRecord {
    /// `true` when this record addresses a statement row.
    #[must_use]
    pub fn is_statement(&self) -> bool {
        self.record_kind == record_kind::STATEMENT
    }

    /// `true` when this record addresses a relation row.
    #[must_use]
    pub fn is_relation(&self) -> bool {
        self.record_kind == record_kind::RELATION
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use redb::ReadableDatabase;

    #[test]
    fn scope_ranges_isolate_and_round_trip_interleaved_memories() {
        let dir = tempfile::tempdir().unwrap();
        let db = redb::Database::create(dir.path().join("undo.redb")).unwrap();
        let scope = RowScope::from_bytes(7, [8; 16]);
        let sibling = RowScope::from_bytes(7, [9; 16]);
        let stranger = RowScope::from_bytes(8, [8; 16]);
        let absent = RowScope::from_bytes(7, [10; 16]);
        let record = |memory| ForgetUndoRecord {
            record_kind: record_kind::STATEMENT,
            dropped_memory_id_bytes: memory,
            dropped_writer_key_id: 42,
            dropped_confidence_milli: 900,
            dropped_timestamp_unix_nanos: 123,
            dropped_extractor_id: 3,
            prior_confidence: 0.9,
            prior_is_current: 1,
            prior_tombstone_reason: 0,
            prior_overflow_id_bytes: None,
            outcome: outcome::EVIDENCE_DROPPED,
            grace_expiry_unix_nanos: 456,
        };
        let expected = vec![
            (forget_undo_key(scope, [0; 16], [0; 16]), record([0; 16])),
            (forget_undo_key(scope, [2; 16], [1; 16]), record([2; 16])),
            (forget_undo_key(scope, [2; 16], [0xff; 16]), record([2; 16])),
            (
                forget_undo_key(scope, [0xff; 16], [0xff; 16]),
                record([0xff; 16]),
            ),
        ];
        let wtxn = db.begin_write().unwrap();
        {
            let mut table = wtxn.open_table(FORGET_UNDO_LOG_TABLE).unwrap();
            for (key, row) in &expected {
                table.insert(key, row).unwrap();
            }
            for other in [sibling, stranger] {
                for memory in [[1; 16], [3; 16]] {
                    table
                        .insert(&forget_undo_key(other, memory, [1; 16]), &record(memory))
                        .unwrap();
                }
            }
        }
        wtxn.commit().unwrap();
        let rtxn = db.begin_read().unwrap();
        let table = rtxn.open_table(FORGET_UNDO_LOG_TABLE).unwrap();
        let (lo, hi) = forget_undo_scope_bounds(scope);
        let rows: Vec<_> = table
            .range(lo..=hi)
            .unwrap()
            .map(|entry| {
                let (key, row) = entry.unwrap();
                (key.value(), row.value())
            })
            .collect();
        assert_eq!(rows, expected);
        let (lo, hi) = forget_undo_scope_bounds(absent);
        assert_eq!(table.range(lo..=hi).unwrap().count(), 0);
        let (lo, hi) = forget_undo_memory_bounds(scope, [2; 16]);
        let dependents: Vec<_> = table
            .range(lo..=hi)
            .unwrap()
            .map(|entry| entry.unwrap().0.value().3)
            .collect();
        assert_eq!(dependents, vec![[1; 16], [0xff; 16]]);
        assert!(table
            .get(&forget_undo_key(sibling, [2; 16], [1; 16]))
            .unwrap()
            .is_none());
        for other in [sibling, stranger] {
            let (lo, hi) = forget_undo_scope_bounds(other);
            let keys: Vec<_> = table
                .range(lo..=hi)
                .unwrap()
                .map(|entry| entry.unwrap().0.value())
                .collect();
            assert_eq!(
                keys,
                vec![
                    forget_undo_key(other, [1; 16], [1; 16]),
                    forget_undo_key(other, [3; 16], [1; 16]),
                ]
            );
        }
    }
}
