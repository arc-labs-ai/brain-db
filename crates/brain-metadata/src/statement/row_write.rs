//! The row writes every statement mutation shares: the per-kind shape
//! check, inserting a new statement after proving its memories resident,
//! the confidence recompute over evidence, and the flip of a claim to
//! non-current.

use crate::StatementWriteTransaction;
use brain_core::{EvidenceEntry, EvidenceRef, Statement, StatementKind, SubjectRef};
use redb::{ReadableTable, WriteTransaction};

use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    evidence_overflow_key, EvidenceOverflow, EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_SUBJECT_TABLE,
};

use super::crud::{cell_index_set_current, write_statement_rows};
use super::StatementOpError;

/// Per-kind invariants validated before any storage access.
pub fn validate_statement_shape(s: &Statement) -> Result<(), StatementOpError> {
    if !(0.0..=1.0).contains(&s.confidence) || s.confidence.is_nan() {
        return Err(StatementOpError::InvalidArgument(
            "confidence must be in [0, 1] and not NaN",
        ));
    }
    match s.kind {
        // An Event MAY carry no distinct event_at: a dateless or same-day action
        // (whose only resolved date equals the memory's own message anchor) still
        // IS an event — it happened at a time we simply couldn't pin to a distinct
        // calendar date. Storing it as an Event with `event_at = None` keeps the
        // temporal role available so the read answers "when" from the evidence
        // memory's own `occurred_at`, instead of losing the fact by demoting it to
        // a timeless Fact. Only a NON-Event is forbidden a time.
        StatementKind::Event => {
            // Events are point-in-time, not validity ranges: they carry
            // event_at (or nothing), never valid_from / valid_to.
            if s.valid_from_unix_nanos.is_some() || s.valid_to_unix_nanos.is_some() {
                return Err(StatementOpError::InvalidArgument(
                    "Event may not set valid_from_unix_nanos / valid_to_unix_nanos",
                ));
            }
        }
        _ => {
            if s.event_at_unix_nanos.is_some() {
                return Err(StatementOpError::InvalidArgument(
                    "only Event may set event_at_unix_nanos",
                ));
            }
        }
    }
    if let (Some(from), Some(to)) = (s.valid_from_unix_nanos, s.valid_to_unix_nanos) {
        if from > to {
            return Err(StatementOpError::InvalidArgument(
                "valid_from must be <= valid_to",
            ));
        }
    }
    Ok(())
}

/// Insert a fresh statement row + every secondary index in one call.
/// Used by both `statement_create` (root path) and `statement_supersede`
/// (new-statement path).
pub fn insert_new_statement(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    session: brain_core::SessionId,
    s: &Statement,
) -> Result<(), StatementOpError> {
    // Explicit supersession also inserts through this path. No statement or
    // subject or reverse-evidence index entry may name a foreign memory.
    require_resident_memories(wtxn, scope, s)?;
    write_statement_rows(wtxn, scope, session, s)
}

/// Recompute a statement's confidence via noisy-OR over its evidence,
/// **iff** the evidence carries per-entry metadata. Wire callers send
/// `EvidenceRef::Inline` with `confidence_milli = 0` (per-entry metadata
/// dropped on the wire), so this is a no-op for them; in-process callers
/// (extractors / tests) populate the field. Shared by `statement_create`
/// and `statement_supersede` so the aggregation hookup lives in one
/// place.
pub fn recompute_confidence_from_evidence(
    wtxn: &WriteTransaction,
    scope: RowScope,
    stmt: &mut Statement,
    now_unix_nanos: u64,
) -> Result<(), StatementOpError> {
    if evidence_has_per_entry_metadata(wtxn, scope, &stmt.evidence)? {
        let entries = resolve_evidence_entries(wtxn, scope, &stmt.evidence)?;
        stmt.confidence = brain_core::aggregate_confidence(
            &entries,
            now_unix_nanos,
            stmt.kind,
            &brain_core::ConfidenceConfig::default_v1(),
        );
    }
    Ok(())
}

/// Flip a statement's `by_subject` index entry from current (`is_current
/// = 1`) to non-current (`0`). Shared by `statement_tombstone` and the
/// old-row path of `statement_supersede` — the deactivation flip is the
/// same in both.
///
/// The claim stays in its cell and only changes half: a displaced claim is
/// what tells a cell that was emptied apart from a cell that never existed.
pub fn flip_by_subject_to_noncurrent(
    wtxn: &WriteTransaction,
    scope: RowScope,
    subject_entity_bytes: [u8; 16],
    kind: u8,
    predicate_id: u32,
    statement_id_bytes: &[u8; 16],
) -> Result<(), StatementOpError> {
    {
        let mut bys = wtxn.open_table(STATEMENTS_BY_SUBJECT_TABLE)?;
        bys.remove(&(
            scope.namespace_id,
            scope.space_id_bytes,
            subject_entity_bytes,
            kind,
            predicate_id,
            1u8,
            *statement_id_bytes,
        ))?;
        bys.insert(
            &(
                scope.namespace_id,
                scope.space_id_bytes,
                subject_entity_bytes,
                kind,
                predicate_id,
                0u8,
                *statement_id_bytes,
            ),
            statement_id_bytes,
        )?;
    }
    cell_index_set_current(
        wtxn,
        scope,
        subject_entity_bytes,
        predicate_id,
        0,
        statement_id_bytes,
    )?;
    Ok(())
}

/// True iff any inline evidence entry carries per-entry metadata
/// (`confidence_milli > 0`). Overflow rows are assumed to carry full
/// metadata (the four parallel vectors store confidence_milli per
/// entry). Noisy-OR aggregation gates on this signal — see the design
/// note in `statement_create`.
fn evidence_has_per_entry_metadata(
    wtxn: &WriteTransaction,
    scope: RowScope,
    evidence: &EvidenceRef,
) -> Result<bool, StatementOpError> {
    match evidence {
        EvidenceRef::Inline(entries) => Ok(entries.iter().any(|e| e.confidence_milli > 0)),
        EvidenceRef::Overflow(id) => {
            let t = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
            let row: Option<EvidenceOverflow> = t
                .get(&evidence_overflow_key(scope, id.to_bytes()))?
                .map(|g| g.value());
            let Some(over) = row else {
                return Ok(false);
            };
            Ok(over.confidences_milli.iter().any(|&c| c > 0))
        }
    }
}

/// Materialise the `EvidenceEntry` slice an evidence ref refers to.
/// Inline → clone; Overflow → load + project the four parallel vectors.
pub fn resolve_evidence_entries(
    wtxn: &WriteTransaction,
    scope: RowScope,
    evidence: &EvidenceRef,
) -> Result<Vec<EvidenceEntry>, StatementOpError> {
    match evidence {
        EvidenceRef::Inline(entries) => Ok(entries.to_vec()),
        EvidenceRef::Overflow(id) => {
            let t = wtxn.open_table(EVIDENCE_OVERFLOW_TABLE)?;
            let row: Option<EvidenceOverflow> = t
                .get(&evidence_overflow_key(scope, id.to_bytes()))?
                .map(|g| g.value());
            let Some(over) = row else {
                return Err(StatementOpError::InvalidArgument(
                    "evidence overflow id references missing row",
                ));
            };
            Ok(over.to_entries())
        }
    }
}

/// Memory subjects and citations must belong to the statement's namespace
/// and space, regardless of forget flags. Absent and non-resident memories
/// produce the same refusal naming only the supplied memory id (I5).
pub fn require_resident_memories(
    wtxn: &WriteTransaction,
    scope: RowScope,
    statement: &Statement,
) -> Result<(), StatementOpError> {
    let entries = resolve_evidence_entries(wtxn, scope, &statement.evidence)?;
    let subject = match statement.subject {
        SubjectRef::Memory(id) => Some(id),
        _ => None,
    };
    let memories = wtxn.open_table(MEMORIES_TABLE)?;
    for id in subject
        .into_iter()
        .chain(entries.into_iter().map(|entry| entry.memory_id))
    {
        let row = memories.get(&id.to_be_bytes())?;
        if !row.is_some_and(|row| memory_in_scope(&row.value(), scope)) {
            return Err(StatementOpError::UnknownEvidenceMemory(id));
        }
    }
    Ok(())
}

pub fn memory_in_scope(memory: &MemoryMetadata, scope: RowScope) -> bool {
    memory.namespace_id == scope.namespace_id && memory.space_id_bytes == scope.space_id_bytes
}

#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use brain_core::{EntityId, PredicateId, StatementId, StatementObject, StatementValue};

    const T0: u64 = 1_700_000_000_000_000_000;

    // -- S1: Event validity invariants (validate_statement_shape) ---------

    fn fresh_fact(subject: EntityId, predicate: PredicateId, object: EntityId) -> Statement {
        let id = StatementId::new();
        Statement::new_root(
            id,
            StatementKind::Fact,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Entity(object),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            brain_core::ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        )
    }

    fn fresh_event(subject: EntityId, predicate: PredicateId, when: u64) -> Statement {
        let mut s = Statement::new_root(
            StatementId::new(),
            StatementKind::Event,
            SubjectRef::Entity(subject),
            predicate,
            StatementObject::Value(StatementValue::Text("scheduled".into())),
            brain_core::Polarity::Affirmed,
            brain_core::TrustTier::Observed,
            brain_core::WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            brain_core::ExtractorId::from(0),
            1_700_000_000_000_000_000,
            1,
        );
        s.event_at_unix_nanos = Some(when);
        s
    }

    #[test]
    fn event_with_valid_from_rejected() {
        let subj = EntityId::new();
        let pred = PredicateId::from(1);
        let mut s = fresh_event(subj, pred, T0 + 10);
        s.valid_from_unix_nanos = Some(T0);
        assert!(
            matches!(
                validate_statement_shape(&s),
                Err(StatementOpError::InvalidArgument(_))
            ),
            "an Event carrying valid_from must be rejected"
        );
    }

    #[test]
    fn event_with_valid_to_rejected() {
        let subj = EntityId::new();
        let pred = PredicateId::from(1);
        let mut s = fresh_event(subj, pred, T0 + 10);
        s.valid_to_unix_nanos = Some(T0 + 20);
        assert!(matches!(
            validate_statement_shape(&s),
            Err(StatementOpError::InvalidArgument(_))
        ));
    }

    #[test]
    fn event_with_only_event_at_accepted() {
        let subj = EntityId::new();
        let pred = PredicateId::from(1);
        let s = fresh_event(subj, pred, T0 + 10);
        assert!(validate_statement_shape(&s).is_ok());
    }

    #[test]
    fn fact_with_validity_accepted() {
        let subj = EntityId::new();
        let obj = EntityId::new();
        let pred = PredicateId::from(1);
        let mut s = fresh_fact(subj, pred, obj);
        s.valid_from_unix_nanos = Some(T0);
        s.valid_to_unix_nanos = Some(T0 + 100);
        assert!(validate_statement_shape(&s).is_ok());
    }
}
