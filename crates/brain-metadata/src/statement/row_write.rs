//! The row writes every statement mutation shares: the per-kind shape
//! check, inserting a new statement after proving its memories resident,
//! the confidence recompute over evidence, and the flip of a claim to
//! non-current.

use std::collections::{HashMap, HashSet};

use crate::StatementWriteTransaction;
use brain_core::nodes::statement::{CanonicalFact, EvidenceSpan, FactValidationError};
use brain_core::{
    EvidenceEntry, EvidenceRef, MemoryId, SessionId, Statement, StatementId, StatementKind,
    StatementObject, SubjectRef,
};
use redb::{ReadableTable, WriteTransaction};

use crate::tables::entity_mention::SubjectDataKeys;
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::memory_payload::{open_text_in_write, MemoryPayloadError};
use crate::tables::merge::ValidityBound;
use crate::tables::scope::RowScope;
use crate::tables::statement::{
    evidence_overflow_key, EvidenceOverflow, OpenStatementRows, StatementMetadata,
    EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_SUBJECT_TABLE,
};

use super::cell_log::CellOrder;
use super::crud::{cell_index_set_current, statement_create_ordered, write_statement_rows};
use super::{CellEnding, StatementOpError};

/// Per-kind invariants validated before any storage access.
pub fn validate_statement_shape(s: &Statement) -> Result<(), StatementOpError> {
    if !(0.0..=1.0).contains(&s.confidence) || s.confidence.is_nan() {
        return Err(StatementOpError::InvalidArgument(
            "confidence must be in [0, 1] and not NaN",
        ));
    }
    if matches!(s.subject, SubjectRef::Literal(_)) != s.literal_subject.is_some() {
        return Err(StatementOpError::InvalidArgument(
            "literal_subject is present exactly for a literal subject",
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
            if s.event_time.is_some() {
                return Err(StatementOpError::InvalidArgument(
                    "only Event may set event_time",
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

/// How a published fact takes its place in its cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CanonicalOrder {
    /// Settles against the cell as it stands.
    Arrival { at_unix_nanos: u64 },
    /// A derived fact: settles in the order of the write it was derived from.
    Origin {
        claim: brain_core::derivation_order::ClaimOrigin,
        at_unix_nanos: u64,
    },
}

impl StatementWriteTransaction {
    /// Publish an extracted fact and its checked citation spans through the
    /// statement lifecycle, and report how its `(subject, predicate)` cell
    /// resolved it: admitted, superseding earlier claims, superseded on
    /// arrival, folded into a re-asserted claim or contested.
    pub fn create_canonical_statement(
        &self,
        scope: RowScope,
        session: SessionId,
        statement: &Statement,
        fact: &CanonicalFact,
        keys: &dyn SubjectDataKeys,
        order: CanonicalOrder,
    ) -> Result<CellEnding, StatementOpError> {
        self.check_canonical_citations(scope, statement, fact, keys)?;
        insert_canonical_statement(self, scope, session, statement, fact, order)
    }

    /// Publish an extracted fact that restates `restated`, a claim already on
    /// record, as evidence for that claim: its citations join the claim's,
    /// and the claim's value, validity and standing in its cell stay as they
    /// are. The write ends [`CellEnding::Folded`] into `restated`.
    pub fn restate_canonical_statement(
        &self,
        scope: RowScope,
        restated: StatementId,
        statement: &Statement,
        fact: &CanonicalFact,
        keys: &dyn SubjectDataKeys,
        now_unix_nanos: u64,
    ) -> Result<CellEnding, StatementOpError> {
        self.check_canonical_citations(scope, statement, fact, keys)?;
        require_resident_memories(self, scope, statement)?;
        let id_bytes = restated.to_bytes();
        let live = self
            .open_statement_rows()?
            .get(&id_bytes)?
            .is_some_and(|row| {
                let row = row.value();
                row.scope() == scope && !row.is_tombstoned()
            });
        if !live {
            return Err(StatementOpError::NotFound(restated));
        }
        super::cell::fold_evidence_into(self, restated, statement, now_unix_nanos)?;
        let mut rows = self.open_statement_rows_mut()?;
        let mut row = rows
            .get(id_bytes)?
            .map(|row| row.value())
            .ok_or(StatementOpError::NotFound(restated))?;
        row.extend_canonical_citations(fact.evidence());
        rows.put_graph_row(&id_bytes, &row)?;
        Ok(CellEnding::Folded { into: restated })
    }

    /// Checks that the fact matches its statement and that every citation
    /// cites an active evidence memory of `scope` at a valid span.
    fn check_canonical_citations(
        &self,
        scope: RowScope,
        statement: &Statement,
        fact: &CanonicalFact,
        keys: &dyn SubjectDataKeys,
    ) -> Result<(), StatementOpError> {
        validate_canonical_statement_shape(statement, fact)?;
        let entries = resolve_evidence_entries(self, scope, &statement.evidence)?;
        let mut by_source = HashMap::<MemoryId, Vec<&EvidenceSpan>>::new();
        for span in fact.evidence() {
            by_source.entry(span.memory_id()).or_default().push(span);
        }
        let mismatched_evidence = StatementOpError::InvalidArgument(
            "fact citations and evidence contributors must name the same memories",
        );
        if entries
            .iter()
            .any(|entry| !by_source.contains_key(&entry.memory_id))
        {
            return Err(mismatched_evidence);
        }
        for entry in entries {
            let id = entry.memory_id;
            let Some(spans) = by_source.remove(&id) else {
                continue;
            };
            with_source_text(self, scope, keys, id, |text| {
                for span in spans {
                    EvidenceSpan::new(id, text, span.start(), span.end())?;
                }
                Ok(())
            })?;
        }
        if !by_source.is_empty() {
            return Err(mismatched_evidence);
        }
        Ok(())
    }

    /// Publish an authored fact whose contributor references cite entire source memories.
    pub fn create_authored_fact(
        &self,
        scope: RowScope,
        session: SessionId,
        statement: &Statement,
        keys: &dyn SubjectDataKeys,
        now_unix_nanos: u64,
    ) -> Result<CellEnding, StatementOpError> {
        validate_statement_shape(statement)?;
        let SubjectRef::Entity(subject) = statement.subject else {
            return Err(StatementOpError::InvalidArgument(
                "a canonical fact requires an entity subject",
            ));
        };
        let spans = self.authored_spans(scope, statement, keys)?;
        let fact = CanonicalFact::new(
            subject,
            statement.predicate,
            statement.object.clone(),
            spans,
        )
        .map_err(invalid_fact)?;
        insert_canonical_statement(
            self,
            scope,
            session,
            statement,
            &fact,
            CanonicalOrder::Arrival {
                at_unix_nanos: now_unix_nanos,
            },
        )
    }

    fn authored_spans(
        &self,
        scope: RowScope,
        statement: &Statement,
        keys: &dyn SubjectDataKeys,
    ) -> Result<Vec<EvidenceSpan>, StatementOpError> {
        let entries = resolve_evidence_entries(self, scope, &statement.evidence)?;
        let mut seen = HashSet::new();
        let mut spans = Vec::new();
        for entry in entries {
            let id = entry.memory_id;
            if seen.insert(id) {
                spans.push(with_source_text(self, scope, keys, id, |text| {
                    EvidenceSpan::whole(id, text)
                })?);
            }
        }
        Ok(spans)
    }

    /// Resolve source coordinates before writing an authored replacement.
    pub fn authored_citations(
        &self,
        scope: RowScope,
        statement: &Statement,
        keys: Option<&dyn SubjectDataKeys>,
    ) -> Result<Vec<EvidenceSpan>, StatementOpError> {
        use brain_core::nodes::statement::FactObjectKey;
        if !matches!(statement.subject, SubjectRef::Entity(_))
            || statement.evidence.is_empty()
            || FactObjectKey::try_from(&statement.object).is_err()
        {
            return Ok(Vec::new());
        }
        let keys = keys.ok_or(StatementOpError::InvalidArgument(
            "canonical citation keys are unavailable",
        ))?;
        self.authored_spans(scope, statement, keys)
    }

    /// Attach checked citations to the revision that owns the surviving contributors.
    pub fn attach_authored_citations(
        &self,
        scope: RowScope,
        id: StatementId,
        spans: &[EvidenceSpan],
    ) -> Result<(), StatementOpError> {
        if spans.is_empty() {
            return Ok(());
        }
        let mut rows = self.open_statement_rows_mut()?;
        let key = id.to_bytes();
        let mut row = rows
            .get(key)?
            .map(|row| row.value())
            .filter(|row| row.scope() == scope)
            .ok_or(StatementOpError::NotFound(id))?;
        row.extend_canonical_citations(spans);
        rows.put_graph_row(&key, &row)?;
        Ok(())
    }
}

fn validate_canonical_statement_shape(
    statement: &Statement,
    fact: &CanonicalFact,
) -> Result<(), StatementOpError> {
    validate_statement_shape(statement)?;
    if statement.subject != SubjectRef::Entity(fact.subject())
        || statement.predicate != fact.predicate()
        || &statement.object != fact.object()
    {
        return Err(StatementOpError::InvalidArgument(
            "canonical fact must match the statement subject, predicate, and object",
        ));
    }
    Ok(())
}

fn with_source_text<T>(
    wtxn: &WriteTransaction,
    scope: RowScope,
    keys: &dyn SubjectDataKeys,
    id: MemoryId,
    validate: impl FnOnce(&str) -> Result<T, FactValidationError>,
) -> Result<T, StatementOpError> {
    let memory = {
        let memories = wtxn.open_table(MEMORIES_TABLE)?;
        let row = memories.get(id.to_be_bytes())?;
        row.map(|row| row.value())
    };
    let Some(memory) = memory.filter(|row| {
        id.namespace().raw() == scope.namespace_id
            && row.memory_id_bytes == id.to_be_bytes()
            && memory_in_scope(row, scope)
            && row.is_active()
    }) else {
        return Err(StatementOpError::UnknownEvidenceMemory(id));
    };
    let bytes = open_text_in_write(wtxn, Some(keys), id)
        .map_err(|error| match error {
            MemoryPayloadError::Storage(_) => {
                redb::StorageError::Io(std::io::Error::other(error)).into()
            }
            _ => StatementOpError::UnknownEvidenceMemory(id),
        })?
        .ok_or(StatementOpError::UnknownEvidenceMemory(id))?;
    let text = std::str::from_utf8(&bytes).map_err(|_| StatementOpError::DecodeFailed)?;
    // A fact cites the memory's derivation text: its stored text and its
    // attachment descriptions.
    let text = memory
        .derivation_text(Some(keys), text)
        .map_err(|_| StatementOpError::UnknownEvidenceMemory(id))?;
    validate(&text).map_err(invalid_fact)
}

fn invalid_fact(error: FactValidationError) -> StatementOpError {
    let message = match error {
        FactValidationError::InvalidEvidenceRange => "fact citation start must precede its end",
        FactValidationError::EvidenceOffsetOverflow => "fact citation offset is too large",
        FactValidationError::EvidenceOutOfBounds => "fact citation exceeds its source text",
        FactValidationError::EvidenceNotCharBoundary => {
            "fact citation must align to UTF-8 boundaries"
        }
        FactValidationError::MissingEvidence => "a canonical fact requires a citation",
        FactValidationError::UnsupportedObject => {
            "a canonical fact object must be an entity or scalar"
        }
        FactValidationError::NonFiniteFloat => "a canonical fact float must be finite",
    };
    StatementOpError::InvalidArgument(message)
}

fn insert_canonical_statement(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    session: SessionId,
    statement: &Statement,
    fact: &CanonicalFact,
    order: CanonicalOrder,
) -> Result<CellEnding, StatementOpError> {
    let cell_order = match order {
        CanonicalOrder::Arrival { at_unix_nanos } => CellOrder::Arrival { at_unix_nanos },
        CanonicalOrder::Origin {
            claim,
            at_unix_nanos,
        } => CellOrder::Origin {
            claim,
            at_unix_nanos,
            citations: fact.evidence(),
        },
    };
    let now_unix_nanos = cell_order.at_unix_nanos();
    if let StatementObject::Entity(object) = fact.object() {
        let entities = wtxn.open_table(crate::tables::entity::ENTITIES_TABLE)?;
        let row = entities
            .get(object.to_bytes())?
            .map(|row| row.value())
            .filter(|row| row.scope() == scope)
            .ok_or(StatementOpError::UnknownObjectEntity(*object))?;
        crate::entity::ops::require_live(&row)?;
    }
    let ending = statement_create_ordered(wtxn, scope, session, statement, cell_order)?;
    let id = ending.stored_id(statement.id);
    if id != statement.id && statement.kind == StatementKind::Event {
        super::cell::fold_evidence_into(wtxn, id, statement, now_unix_nanos)?;
    }
    let mut rows = wtxn.open_statement_rows_mut()?;
    let id_bytes = id.to_bytes();
    let mut row = rows
        .get(id_bytes)?
        .map(|row| row.value())
        .ok_or(StatementOpError::NotFound(id))?;
    row.extend_canonical_citations(fact.evidence());
    rows.put_graph_row(&id_bytes, &row)?;
    Ok(ending)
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
            &brain_core::ConfidenceConfig::standard(),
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

/// Ends a current claim's world-time window at `end` when it runs past it,
/// leaving its currency: the claim stays current and is in force only before
/// `end`. Returns what reopens it, or `None` when nothing changed.
pub fn close_validity(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    id: StatementId,
    end: u64,
) -> Result<Option<ValidityBound>, StatementOpError> {
    let found: Option<StatementMetadata> = {
        let t = wtxn.open_statement_rows()?;
        let row = t.get(&id.to_bytes())?.map(|g| g.value());
        row
    };
    let Some(mut m) = found else {
        return Ok(None);
    };
    if m.scope() != scope || m.valid_to_unix_nanos.is_some_and(|to| to <= end) {
        return Ok(None);
    }
    let bound = ValidityBound {
        statement_id_bytes: m.statement_id_bytes,
        valid_to_before: m.valid_to_unix_nanos,
        valid_to_after: end,
    };
    m.valid_to_unix_nanos = Some(end);
    let mut t = wtxn.open_statement_rows_mut()?;
    t.put_graph_row(&m.statement_id_bytes, &m)?;
    Ok(Some(bound))
}

/// Restores the end a [`close_validity`] replaced, only while the claim
/// still ends where that close put it.
pub fn reopen_validity(
    wtxn: &StatementWriteTransaction,
    scope: RowScope,
    bound: &ValidityBound,
) -> Result<(), StatementOpError> {
    let found: Option<StatementMetadata> = {
        let t = wtxn.open_statement_rows()?;
        let row = t.get(&bound.statement_id_bytes)?.map(|g| g.value());
        row
    };
    let Some(mut m) = found else {
        return Ok(());
    };
    if m.scope() != scope || m.valid_to_unix_nanos != Some(bound.valid_to_after) {
        return Ok(());
    }
    m.valid_to_unix_nanos = bound.valid_to_before;
    let mut t = wtxn.open_statement_rows_mut()?;
    t.put_graph_row(&m.statement_id_bytes, &m)?;
    Ok(())
}
