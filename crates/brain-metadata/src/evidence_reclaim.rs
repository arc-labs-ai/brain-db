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
/// survivors preserve the writer's confidence; exhausted evidence forces zero
/// and tombstones at every positive threshold when the deferred effects finish.
pub fn rescore_after_evidence_removal(
    row: &mut StatementMetadata,
    surviving: &[EvidenceEntry],
    at_unix_nanos: u64,
    confidence_threshold: f32,
) -> EvidenceRemovalEffects {
    let old_confidence = row.confidence;
    row.confidence = if surviving.is_empty() {
        0.0
    } else if surviving.iter().any(|entry| entry.confidence_milli > 0) {
        aggregate_confidence(
            surviving,
            at_unix_nanos,
            StatementKind::from_u8(row.kind),
            &ConfidenceConfig::default_v1(),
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
        tombstone: surviving.is_empty() && 0.0 < confidence_threshold,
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
