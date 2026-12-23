use brain_core::nodes::{statement::EvidenceSpan, EventId};
use brain_core::{RelationId, StatementObject};
use brain_metadata::relation::types::relation_type_of_predicate;
use brain_metadata::statement::StatementEligibility;
use brain_metadata::tables::memory_payload::MemoryPayloadError;
use brain_metadata::tables::relation::{relation_flags, RELATION_METADATA_TABLE};
use brain_metadata::tables::statement::{
    decode_object, StatementCitation, STATEMENTS_BY_EVIDENCE_TABLE,
};
use brain_metadata::{EventPosting, EventTimeSource};
use brain_protocol::ops::memory::{
    RecallTraceAdmission, RecallTraceDisposition, RecallTraceLane, RecallTraceRefusal,
    TraceDocumentKind, TraceEvidenceId,
};

use crate::executor::{RecallTraceSink, TraceRow};
use crate::plan::recall::{RecallSlots, TraversalDirection};

use super::*;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VoteRefusal {
    UnresolvedSlot,
    SubjectMismatch,
    RelationMismatch,
    DirectionMismatch,
    MissingEvidence,
    NotVisible,
    NotLive,
    OutsideTime,
    Duplicate,
    WorkLimit,
    Deadline,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvidenceRoute {
    Fact(StatementId),
    Document {
        id: StatementId,
        kind: TraceDocumentKind,
        fact: StatementId,
    },
    Relationship {
        id: RelationId,
        document: Option<StatementId>,
    },
    Occurrence {
        event: EventId,
        fact: StatementId,
        document: Option<StatementId>,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct LiveEvidencePath {
    route: EvidenceRoute,
    witness: EvidenceSpan,
    predicate: PredicateId,
    from: EntityId,
    to: Option<EntityId>,
    symmetric: bool,
}

impl LiveEvidencePath {
    pub fn route(&self) -> EvidenceRoute {
        self.route
    }

    pub fn witness(&self) -> EvidenceSpan {
        self.witness
    }
}

/// Operand bits refer to the positions in the frozen plan, including repeated entity IDs.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct MatchedOperands(u64);

impl MatchedOperands {
    pub fn contains(self, position: usize) -> bool {
        position < u64::BITS as usize && self.0 & (1 << position) != 0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VoteAdmission {
    Admitted(MatchedOperands),
    Refused(VoteRefusal),
}

pub fn match_evidence_path(slots: &RecallSlots, path: &LiveEvidencePath) -> VoteAdmission {
    let Some(relation) = slots.relation().filter(|_| slots.has_structured_match()) else {
        return VoteAdmission::Refused(VoteRefusal::UnresolvedSlot);
    };
    if !relation.contains(path.predicate) {
        return VoteAdmission::Refused(VoteRefusal::RelationMismatch);
    }
    let mut operands = 0;
    let mut wrong_direction = false;
    for (position, subject) in slots.subjects().iter().enumerate() {
        let Some(entity) = subject.entity().resolved().copied() else {
            continue;
        };
        let from = path.from == entity;
        let to = path.to == Some(entity);
        let matches = match subject.direction() {
            Some(TraversalDirection::Outgoing) => from || (path.symmetric && to),
            Some(TraversalDirection::Incoming) => to || (path.symmetric && from),
            Some(TraversalDirection::Both) => (from && to) || (path.symmetric && (from || to)),
            None => false,
        };
        if matches {
            operands |= 1_u64 << position;
        } else {
            wrong_direction |= from || to;
        }
    }
    if operands != 0 {
        VoteAdmission::Admitted(MatchedOperands(operands))
    } else if wrong_direction {
        VoteAdmission::Refused(VoteRefusal::DirectionMismatch)
    } else {
        VoteAdmission::Refused(VoteRefusal::SubjectMismatch)
    }
}

pub struct EvidenceView<'a, 'snapshot> {
    resident: &'a ResidentSpaceUse,
    read: RecallRead<'snapshot>,
    overlay: Option<&'a RecallTxnOverlay>,
    accepts: &'a dyn Fn(&MemoryMetadata) -> bool,
    scope: RowScope,
}

impl<'a, 'snapshot> EvidenceView<'a, 'snapshot> {
    pub fn new(
        resident: &'a ResidentSpaceUse,
        read: RecallRead<'snapshot>,
        inputs: &'a ExactRecallInputs<'_>,
        accepts: &'a dyn Fn(&MemoryMetadata) -> bool,
    ) -> Self {
        Self {
            resident,
            read,
            overlay: inputs.overlay.as_ref(),
            accepts,
            scope: RowScope::new(resident.records.namespace, resident.identity().space()),
        }
    }

    pub fn source(&self, memory: MemoryId) -> RecallResult<Result<MemoryMetadata, VoteRefusal>> {
        self.read.context.check()?;
        if self
            .overlay
            .is_some_and(|overlay| overlay.is_tombstoned(memory))
        {
            return Ok(Err(VoteRefusal::NotLive));
        }
        match self.resident.read_memory_row_from(self.read.table, memory) {
            Ok(Some(row)) if !(self.accepts)(&row) => Ok(Err(VoteRefusal::NotVisible)),
            Ok(Some(row)) if !self.read.admits_row(&row) => Ok(Err(VoteRefusal::NotLive)),
            Ok(Some(row)) => Ok(Ok(row)),
            Ok(None) => Ok(Err(VoteRefusal::MissingEvidence)),
            Err(ResidentSpaceRecordsError::MemoryOwnerMismatch) => Ok(Err(VoteRefusal::NotVisible)),
            Err(error) => Err(error.into()),
        }
    }

    pub fn text<K, F>(
        &self,
        source: &MemoryMetadata,
        keys: &mut RecallKeys<'_, K, F>,
    ) -> RecallResult<Result<String, VoteRefusal>>
    where
        K: SubjectDataKeys,
        F: FnMut(Option<SubjectId>) -> Result<K, GenerationKeyError>,
    {
        let keys = keys.for_subject(self.read.context, source.subject())?;
        let read = self
            .resident
            .read_text(self.read.snapshot.txn, source, keys)
            .and_then(|text| {
                text.map(|text| source.owned_derivation_text(Some(keys), text))
                    .transpose()
                    .map_err(ResidentSpaceRecordsError::from)
            });
        match read {
            Ok(Some(text)) => Ok(Ok(text)),
            Ok(None) => Ok(Err(VoteRefusal::MissingEvidence)),
            Err(ResidentSpaceRecordsError::Payload(
                MemoryPayloadError::NoSubjectKey
                | MemoryPayloadError::NoSpaceKey
                | MemoryPayloadError::NoRow
                | MemoryPayloadError::SubjectUnnamed
                | MemoryPayloadError::Unreadable
                | MemoryPayloadError::VariantMismatch,
            )) => Ok(Err(VoteRefusal::NotVisible)),
            Err(error) => Err(error.into()),
        }
    }

    pub fn fact<'statement>(
        &self,
        statement: &'statement StatementMetadata,
        at: u64,
        event_from: Option<u64>,
    ) -> Result<FactEvidence<'statement>, VoteRefusal> {
        if statement.scope() != self.scope {
            return Err(VoteRefusal::NotVisible);
        }
        let eligible =
            StatementEligibility::at(statement, self.scope, at).ok_or(VoteRefusal::NotLive)?;
        if statement.subject_kind != subject_kind_byte::ENTITY {
            return Err(VoteRefusal::MissingEvidence);
        }
        if event_from.is_some_and(|from| statement.event_at_unix_nanos.is_some_and(|at| at < from))
        {
            return Err(VoteRefusal::OutsideTime);
        }
        let to = match decode_object(&statement.object_blob) {
            Some(StatementObject::Entity(id)) => Some(id),
            Some(StatementObject::Value(_)) => None,
            _ => return Err(VoteRefusal::MissingEvidence),
        };
        Ok(FactEvidence {
            statement,
            at,
            eligible,
            predicate: PredicateId::from(statement.predicate_id),
            from: EntityId::from_bytes(statement.subject_entity_bytes),
            to,
        })
    }

    pub fn fact_path(
        &self,
        fact: &FactEvidence<'_>,
        citation: FactCitation<'_>,
        source: &MemoryMetadata,
        text: &str,
        route: EvidenceRoute,
    ) -> RecallResult<Result<LiveEvidencePath, VoteRefusal>> {
        let memory = citation.memory_id();
        let statement = fact.statement;
        if citation.fact != statement.statement_id() {
            return Ok(Err(VoteRefusal::MissingEvidence));
        }
        if source.ingested_at > fact.at {
            return Ok(Err(VoteRefusal::NotLive));
        }
        if !fact.eligible.accepts_source(source, memory, self.scope) {
            return Ok(Err(VoteRefusal::NotVisible));
        }
        if statement.evidence_overflow_id_bytes.is_some() {
            let txn = self.read.snapshot.txn;
            let index = txn
                .open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                .map_err(records)?;
            let key = (
                self.scope.namespace_id,
                self.scope.space_id_bytes,
                memory.to_be_bytes(),
                statement.statement_id().to_bytes(),
            );
            if index.get(key).map_err(records)?.is_none() {
                return Ok(Err(VoteRefusal::MissingEvidence));
            }
        }
        let Ok(witness) = EvidenceSpan::new(memory, text, citation.start(), citation.end()) else {
            return Ok(Err(VoteRefusal::MissingEvidence));
        };
        Ok(Ok(LiveEvidencePath {
            route,
            witness,
            predicate: fact.predicate,
            from: fact.from,
            to: fact.to,
            symmetric: false,
        }))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn event_path(
        &self,
        posting: &EventPosting,
        statement: &StatementMetadata,
        source: &MemoryMetadata,
        text: &str,
        document: Option<StatementId>,
        at: u64,
        event_from: Option<u64>,
        mut charge_citation: impl FnMut() -> bool,
    ) -> RecallResult<Result<LiveEvidencePath, VoteRefusal>> {
        let fact = match self.fact(statement, at, None) {
            Ok(fact) => fact,
            Err(refusal) => return Ok(Err(refusal)),
        };
        if posting.recorded_at_unix_nanos() > at {
            return Ok(Err(VoteRefusal::NotLive));
        }
        if let Some(from) = event_from {
            let Some((interval, _, basis)) = posting.resolved_time().map_err(records)? else {
                return Ok(Err(VoteRefusal::OutsideTime));
            };
            if interval.end_unix_nanos() <= from {
                return Ok(Err(VoteRefusal::OutsideTime));
            }
            let basis = match basis {
                EventTimeSource::DeclaredTimestamp { source } => [Some(source), None],
                EventTimeSource::SourceExpression {
                    expression, anchor, ..
                } => [
                    Some(expression.memory()),
                    (expression.memory() != anchor).then_some(anchor),
                ],
            };
            for memory in basis
                .into_iter()
                .flatten()
                .filter(|&id| id != source.memory_id())
            {
                if !charge_citation() {
                    return Ok(Err(VoteRefusal::WorkLimit));
                }
                match self.source(memory)? {
                    Ok(row) if row.ingested_at <= at => {}
                    Ok(_) => return Ok(Err(VoteRefusal::NotLive)),
                    Err(refusal) => return Ok(Err(refusal)),
                }
            }
        }
        if posting.fact_id() != statement.statement_id() || posting.predicate() != fact.predicate {
            return Ok(Err(VoteRefusal::RelationMismatch));
        }
        let witness = posting.witness();
        for citation in fact.citations() {
            if !charge_citation() {
                return Ok(Err(VoteRefusal::WorkLimit));
            }
            if (citation.memory_id(), citation.start(), citation.end())
                != (witness.memory(), witness.start(), witness.end())
            {
                continue;
            }
            return self.fact_path(
                &fact,
                citation,
                source,
                text,
                EvidenceRoute::Occurrence {
                    event: posting.event_id(),
                    fact: posting.fact_id(),
                    document,
                },
            );
        }
        Ok(Err(VoteRefusal::MissingEvidence))
    }

    pub fn relationship_path(
        &self,
        slots: &RecallSlots,
        source: &MemoryMetadata,
        witness: EvidenceSpan,
        id: RelationId,
        document: Option<StatementId>,
        at: u64,
    ) -> RecallResult<Result<LiveEvidencePath, VoteRefusal>> {
        let Some(relation) = slots.relation() else {
            return Ok(Err(VoteRefusal::UnresolvedSlot));
        };
        let txn = self.read.snapshot.txn;
        let rows = match txn.open_table(RELATION_METADATA_TABLE) {
            Ok(rows) => rows,
            Err(redb::TableError::TableDoesNotExist(_)) => {
                return Ok(Err(VoteRefusal::MissingEvidence))
            }
            Err(error) => return Err(records(error).into()),
        };
        let Some(row) = rows.get(id.to_bytes()).map_err(records)? else {
            return Ok(Err(VoteRefusal::MissingEvidence));
        };
        let row = row.value();
        if row.namespace_id != self.scope.namespace_id
            || row.space_id_bytes != self.scope.space_id_bytes
            || row
                .asserted_by()
                .is_some_and(|subject| source.subject() != Some(subject))
        {
            return Ok(Err(VoteRefusal::NotVisible));
        }
        if row.is_tombstoned()
            || row.flags & relation_flags::ARCHIVED != 0
            || row.extracted_at_unix_nanos > at
            || row.valid_from_unix_nanos.is_some_and(|from| from > at)
            || row.valid_to_unix_nanos.is_some_and(|until| until <= at)
            || (!row.is_current() && row.valid_to_unix_nanos.is_none())
        {
            return Ok(Err(VoteRefusal::NotLive));
        }
        if slots
            .time()
            .resolved()
            .and_then(|time| time.event_from_unix_nanos)
            .is_some_and(|from| row.valid_from_unix_nanos.is_some_and(|start| start < from))
        {
            return Ok(Err(VoteRefusal::OutsideTime));
        }
        if witness.memory_id() != source.memory_id()
            || !row.evidence_inline.contains(&source.memory_id_bytes)
        {
            return Ok(Err(VoteRefusal::MissingEvidence));
        }
        let Some((from, to)) = row.entity_endpoints() else {
            return Ok(Err(VoteRefusal::DirectionMismatch));
        };
        // The path is of the first sense whose relation type is the row's.
        let mut sense = None;
        for &predicate_id in relation.senses() {
            let Some(predicate) = predicate_get(txn, predicate_id).map_err(records)? else {
                continue;
            };
            if relation_type_of_predicate(txn, &predicate, self.scope.space_id_bytes)
                .map_err(ResidentSpaceRecordsError::from)?
                .is_some_and(|relation| relation.id.raw() == row.relation_type_id)
            {
                sense = Some(predicate_id);
                break;
            }
        }
        let Some(predicate_id) = sense else {
            return Ok(Err(VoteRefusal::RelationMismatch));
        };
        Ok(Ok(LiveEvidencePath {
            route: EvidenceRoute::Relationship { id, document },
            witness,
            predicate: predicate_id,
            from,
            to: Some(to),
            symmetric: row.is_symmetric(),
        }))
    }
}

pub struct FactEvidence<'a> {
    statement: &'a StatementMetadata,
    at: u64,
    eligible: StatementEligibility,
    predicate: PredicateId,
    from: EntityId,
    to: Option<EntityId>,
}

fn records(error: impl std::fmt::Display) -> ResidentSpaceRecordsError {
    ResidentSpaceRecordsError::SearchIndex(error.to_string())
}

impl FactEvidence<'_> {
    pub fn citations(&self) -> impl Iterator<Item = FactCitation<'_>> {
        let fact = self.statement.statement_id();
        self.statement
            .canonical_citations()
            .map(move |citation| FactCitation { fact, citation })
    }
}

pub struct FactCitation<'a> {
    fact: StatementId,
    citation: &'a StatementCitation,
}

impl FactCitation<'_> {
    pub fn memory_id(&self) -> MemoryId {
        self.citation.memory_id()
    }

    pub fn start(&self) -> u32 {
        self.citation.start()
    }

    pub fn end(&self) -> u32 {
        self.citation.end()
    }
}

pub fn record_vote(
    trace: Option<&mut RecallTraceSink>,
    lane: RecallTraceLane,
    outcome: Result<&LiveEvidencePath, VoteRefusal>,
) {
    let Some(trace) = trace else { return };
    let mut row = RecallTraceDisposition {
        lane,
        admission: RecallTraceAdmission::Admitted,
        count: 1,
        source_memory_id: None,
        document_id: None,
        document_kind: None,
        evidence: None,
    };
    match outcome {
        Ok(path) => {
            row.source_memory_id = Some(path.witness.memory_id().raw());
            match path.route {
                EvidenceRoute::Fact(id) => {
                    row.evidence = Some(TraceEvidenceId::Fact(id.to_bytes()))
                }
                EvidenceRoute::Document { id, kind, fact } => {
                    row.document_id = Some(id.to_bytes());
                    row.document_kind = Some(kind);
                    row.evidence = Some(TraceEvidenceId::Fact(fact.to_bytes()));
                }
                EvidenceRoute::Relationship { document, .. } => {
                    row.document_id = document.map(StatementId::to_bytes);
                    row.document_kind = document.map(|_| TraceDocumentKind::Relationship);
                    row.evidence = Some(TraceEvidenceId::Memory(path.witness.memory_id().raw()));
                }
                EvidenceRoute::Occurrence {
                    event, document, ..
                } => {
                    row.document_id = document.map(StatementId::to_bytes);
                    row.document_kind = document.map(|_| TraceDocumentKind::Occurrence);
                    row.evidence = Some(TraceEvidenceId::Event(event.to_bytes()));
                }
            }
        }
        Err(refusal) => {
            let reason = match refusal {
                VoteRefusal::UnresolvedSlot => RecallTraceRefusal::UnresolvedSlot,
                VoteRefusal::SubjectMismatch | VoteRefusal::DirectionMismatch => {
                    RecallTraceRefusal::SubjectMismatch
                }
                VoteRefusal::RelationMismatch => RecallTraceRefusal::RelationMismatch,
                VoteRefusal::MissingEvidence => RecallTraceRefusal::MissingEvidence,
                VoteRefusal::NotVisible => RecallTraceRefusal::NotVisible,
                VoteRefusal::NotLive => RecallTraceRefusal::NotLive,
                VoteRefusal::OutsideTime => RecallTraceRefusal::OutsideTime,
                VoteRefusal::Duplicate => RecallTraceRefusal::Duplicate,
                VoteRefusal::WorkLimit => RecallTraceRefusal::WorkLimit,
                VoteRefusal::Deadline => RecallTraceRefusal::Deadline,
            };
            row.admission = RecallTraceAdmission::Refused { reason };
        }
    }
    trace.record(TraceRow::Disposition(row));
}
