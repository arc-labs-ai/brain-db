//! Removing one memory's citations from a statement when the memory is
//! reclaimed or forgotten, and the re-score and tombstone that follow.

use crate::StatementWriteTransaction;
use brain_core::{
    aggregate_confidence, ConfidenceConfig, EvidenceEntry, EvidenceOverflowId, EvidenceRef,
    MemoryId, StatementId, StatementKind, TombstoneReason,
};
use redb::WriteTransaction;

use crate::statement::evidence::{
    pack_evidence_entries, read_evidence_entries_w, reclaim_evidence_overflow,
};
use crate::statement::tombstone::statement_tombstone;
use crate::statement::{rekey_predicate_index, StatementOpError};
use crate::tables::scope::RowScope;
use crate::tables::statement::{EvidenceEntryRow, StatementMetadata};

/// Read every evidence entry owned by a statement, including overflow entries.
pub fn read_statement_evidence_entries_w(
    wtxn: &WriteTransaction,
    statement: &StatementMetadata,
) -> Result<Vec<EvidenceEntry>, StatementOpError> {
    match statement.evidence_overflow_id_bytes {
        Some(bytes) => read_evidence_entries_w(
            wtxn,
            statement.scope(),
            &EvidenceRef::Overflow(EvidenceOverflowId::from(bytes)),
        ),
        None => Ok(statement
            .evidence_inline
            .iter()
            .map(EvidenceEntryRow::to_entry)
            .collect()),
    }
}

/// Deferred index and tombstone changes for a statement that lost evidence.
/// The caller must persist the rescored row and release its statement and
/// overflow write handles before finishing these changes in the same transaction.
pub struct EvidenceRemovalEffects {
    scope: RowScope,
    predicate_id: u32,
    kind: u8,
    old_confidence: f32,
    new_confidence: f32,
    statement_id: StatementId,
    tombstone: bool,
    at_unix_nanos: u64,
}

impl EvidenceRemovalEffects {
    pub fn will_tombstone(&self) -> bool {
        self.tombstone
    }

    /// Re-key the confidence bucket before a tombstone removes the current entry.
    pub fn finish(
        self,
        wtxn: &StatementWriteTransaction,
    ) -> Result<Option<StatementId>, StatementOpError> {
        if self.old_confidence != self.new_confidence {
            rekey_predicate_index(
                wtxn,
                self.scope,
                self.predicate_id,
                self.kind,
                self.old_confidence,
                self.new_confidence,
                &self.statement_id.to_bytes(),
            )?;
        }
        if self.tombstone {
            statement_tombstone(
                wtxn,
                self.statement_id,
                TombstoneReason::SourceMemoryForgotten,
                self.at_unix_nanos,
            )?;
            return Ok(Some(self.statement_id));
        }
        Ok(None)
    }
}

/// Re-score surviving evidence with the FORGET confidence policy. Metadata-free
/// survivors preserve the writer's confidence. A statement stands while it
/// holds at least one evidence entry: exhausted evidence forces zero and
/// tombstones the statement when the deferred effects finish.
pub fn rescore_after_evidence_removal(
    row: &mut StatementMetadata,
    surviving: &[EvidenceEntry],
    at_unix_nanos: u64,
) -> EvidenceRemovalEffects {
    let old_confidence = row.confidence;
    row.confidence = if surviving.is_empty() {
        0.0
    } else if surviving.iter().any(|entry| entry.confidence_milli > 0) {
        aggregate_confidence(
            surviving,
            at_unix_nanos,
            StatementKind::from_u8(row.kind),
            &ConfidenceConfig::standard(),
        )
    } else {
        old_confidence
    };
    EvidenceRemovalEffects {
        scope: row.scope(),
        predicate_id: row.predicate_id,
        kind: row.kind,
        old_confidence,
        new_confidence: row.confidence,
        statement_id: row.statement_id(),
        tombstone: surviving.is_empty(),
        at_unix_nanos,
    }
}

/// Remove every citation of one memory, preserving all other evidence entries.
/// An uncited memory leaves the statement and its overflow row unchanged.
/// Orphaned overflow rows are released. The caller must persist the rescored row
/// before finishing any tombstone, and remove the memory's evidence-index entry
/// in the same transaction.
pub fn remove_evidence_memory(
    wtxn: &WriteTransaction,
    statement: &mut StatementMetadata,
    memory_id: MemoryId,
) -> Result<bool, StatementOpError> {
    let prior_overflow = statement.evidence_overflow_id_bytes;
    let scope = statement.scope();
    let mut entries = read_statement_evidence_entries_w(wtxn, statement)?;
    let prior_len = entries.len();
    entries.retain(|entry| entry.memory_id != memory_id);
    if entries.len() == prior_len {
        return Ok(false);
    }

    let reference = pack_evidence_entries(wtxn, scope, entries, statement.extracted_at_unix_nanos)?;
    match reference {
        EvidenceRef::Inline(entries) => {
            statement.evidence_inline = entries.iter().map(EvidenceEntryRow::from_entry).collect();
            statement.evidence_overflow_id_bytes = None;
        }
        EvidenceRef::Overflow(id) => {
            statement.evidence_inline.clear();
            statement.evidence_overflow_id_bytes = Some(id.to_bytes());
        }
    }
    if let Some(bytes) = prior_overflow {
        reclaim_evidence_overflow(
            wtxn,
            scope,
            &EvidenceRef::Overflow(EvidenceOverflowId::from(bytes)),
        )?;
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::rescore_after_evidence_removal;
    use crate::tables::scope::RowScope;
    use crate::tables::statement::metadata_from_statement;
    use brain_core::{
        EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, Polarity, PredicateId, SourceGroup,
        Statement, StatementId, StatementKind, StatementObject, StatementValue, SubjectRef,
        TrustTier, WriterChannel,
    };
    use proptest::prelude::*;

    fn claim(confidence: f32) -> crate::tables::statement::StatementMetadata {
        let row = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Memory(MemoryId::from_raw(1)),
            PredicateId::from(1),
            StatementObject::Value(StatementValue::Text("claim".into())),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            confidence,
            EvidenceRef::default(),
            ExtractorId::from(0),
            1,
            1,
        );
        metadata_from_statement(&row, RowScope::from_bytes(0, [2; 16]))
    }

    proptest! {
        /// A statement stands while any evidence survives, whatever the
        /// confidences involved, and losing its last entry always retires it.
        #[test]
        fn statement_is_retired_exactly_when_its_evidence_empties(
            stored in 0.0f32..=1.0,
            survivors in prop::collection::vec((0.0f32..=1.0, 0u64..1_000_000), 0..8),
        ) {
            let mut row = claim(stored);
            let entries: Vec<EvidenceEntry> = survivors
                .iter()
                .enumerate()
                .map(|(i, (confidence, at))| {
                    EvidenceEntry::from_parts(
                        MemoryId::from_raw(10 + i as u128),
                        SourceGroup::from_group_id(1),
                        *confidence,
                        *at,
                        ExtractorId::from(0),
                    )
                })
                .collect();
            let effects = rescore_after_evidence_removal(&mut row, &entries, 2_000_000);
            prop_assert_eq!(effects.will_tombstone(), entries.is_empty());
            if entries.is_empty() {
                prop_assert_eq!(row.confidence, 0.0);
            }
        }
    }
}
