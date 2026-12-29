use std::collections::HashSet;

use brain_core::{
    EdgeKindRef, EntityId, EntityTypeId, MemoryId, NodeRef, PredicateId, Relation, RelationId,
    RelationTypeId, StatementId, StatementObject,
};
use brain_metadata::query_access::{
    Candidate, CandidateRefusal, ClaimEnd, CursorBudget, CursorItem, CursorStop, IndexKey,
    ScopedReadError,
};
use brain_metadata::relation::types::relation_type_of_predicate;
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::tables::{
    edge::{self, EdgeKey, EDGES_REVERSE_TABLE, EDGES_TABLE},
    entity_mention::MentionByMemoryKey,
    memory::MemoryMetadata,
    scope::RowScope,
};
use brain_metadata::TextReader;
use brain_protocol::ops::memory::{
    RecallTraceAdmission, RecallTraceDisposition, RecallTraceLane, RecallTraceLaneBudget,
    RecallTraceRefusal, RecallTraceStop, RecallTraceWork, TraceEvidenceId, TraceReadBackend,
};
use redb::ReadableTable;

use crate::executor::{RecallTraceSink, TraceRow};
use crate::plan::recall::{
    AnswerTypeCandidate, RecallSlots, RecallTimeConstraint, ReverseWorkBudget, TraversalDirection,
};

use super::{ResidentRecallRead, ResidentSpaceRecordsError, ReverseReadStage, ReverseReadWork};

type RecordsResult<T> = Result<T, ResidentSpaceRecordsError>;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ReverseSource {
    Fact {
        id: StatementId,
        start: u32,
        end: u32,
    },
    Relation {
        id: RelationId,
        kind: RelationTypeId,
        mention: Option<MentionByMemoryKey>,
    },
}

/// A citation supported by a typed path. Operand bits preserve positions in the frozen plan.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReversePath {
    pub scope: RowScope,
    pub predicate: PredicateId,
    pub from: EntityId,
    pub to: Option<EntityId>,
    pub matched_operands: u64,
    pub source: ReverseSource,
    pub memory: MemoryId,
}

#[derive(Default)]
pub struct ReverseLaneOutput {
    pub paths: Vec<ReversePath>,
    pub first_stop: Option<(ReverseReadStage, RecallTraceStop)>,
}

pub fn reverse_candidates(
    read: &ResidentRecallRead<'_>,
    slots: &RecallSlots,
    admitted_budget: ReverseWorkBudget,
    trace: Option<&mut RecallTraceSink>,
) -> RecordsResult<ReverseLaneOutput> {
    let Some(relation) = slots.relation().filter(|_| slots.has_structured_match()) else {
        disposition(trace, Err(RecallTraceRefusal::UnresolvedSlot));
        return Ok(ReverseLaneOutput::default());
    };

    let mut lane = ReverseLane {
        read,
        slots,
        predicate: relation.senses()[0],
        time: slots.time().resolved().copied().unwrap_or_default(),
        texts: read.source_text_reader()?,
        work: ReverseReadWork::new(read.deadline(), admitted_budget),
        paths: Vec::new(),
        seen: HashSet::new(),
        trace,
    };
    // Every sense of the cue's verb is read under the one admitted budget.
    let constraints = fact_constraints(slots);
    for &sense in relation.senses() {
        if lane.work.first_stop().is_some() {
            break;
        }
        lane.predicate = sense;
        for (subject, object) in &constraints {
            if lane.work.first_stop().is_some() {
                break;
            }
            lane.facts(*subject, *object)?;
        }
        if read.graph_enabled() && lane.work.first_stop().is_none() {
            lane.relations()?;
        }
    }
    let remaining = lane.work.remaining();
    let first_stop = lane.work.first_stop();
    if let Some(trace) = lane.trace {
        for (work, ceiling, remaining, stop) in [
            (
                RecallTraceWork::PostingVisits,
                admitted_budget.probes(),
                remaining.probes(),
                first_stop
                    .map(|(_, stop)| stop)
                    .filter(|stop| *stop != RecallTraceStop::CandidateLimit),
            ),
            (
                RecallTraceWork::Candidates,
                admitted_budget.candidates(),
                remaining.candidates(),
                first_stop
                    .map(|(_, stop)| stop)
                    .filter(|stop| *stop == RecallTraceStop::CandidateLimit),
            ),
        ] {
            trace.record(TraceRow::Lane(RecallTraceLaneBudget {
                lexical_fallback: None,
                lane: RecallTraceLane::ReverseIndex,
                statement_bucket: None,
                backend: Some(TraceReadBackend::NativePostings),
                work,
                ceiling,
                consumed: ceiling - remaining,
                first_stop: stop,
            }));
        }
    }
    Ok(ReverseLaneOutput {
        paths: lane.paths,
        first_stop,
    })
}

/// The reverse discovery lane preserves its cue-wide floor. Required rows
/// supply typed time operands to their occurrence's filter.
fn discovery_time_matches(time: RecallTimeConstraint, event_at: Option<u64>) -> bool {
    time.event_from_unix_nanos
        .is_none_or(|floor| event_at.is_some_and(|at| at >= floor))
}

struct ReverseLane<'a, 'read, 'trace> {
    read: &'a ResidentRecallRead<'read>,
    slots: &'a RecallSlots,
    predicate: PredicateId,
    time: RecallTimeConstraint,
    texts: TextReader<'read>,
    work: ReverseReadWork<'a>,
    paths: Vec<ReversePath>,
    seen: HashSet<MemoryId>,
    trace: Option<&'trace mut RecallTraceSink>,
}

impl ReverseLane<'_, '_, '_> {
    fn record_at(&self) -> u64 {
        self.time
            .record_as_of_unix_nanos
            .unwrap_or(self.read.read_at())
    }

    fn facts(&mut self, subject: Option<EntityId>, object: Option<EntityId>) -> RecordsResult<()> {
        let key = match (subject, object) {
            (_, Some(entity)) => IndexKey::Endpoint {
                end: ClaimEnd::Object,
                entity,
                predicate: Some(self.predicate),
            },
            (Some(entity), None) => IndexKey::Endpoint {
                end: ClaimEnd::Subject,
                entity,
                predicate: Some(self.predicate),
            },
            (None, None) => IndexKey::Predicate(self.predicate),
        };
        if !self.work.probe(ReverseReadStage::SelectPosting) {
            return Ok(());
        }
        let read = self.read;
        let scoped = read.scoped();
        let mut entries = scoped.claim_candidates(key)?;
        while let Some(entry) = self.work.next(ReverseReadStage::Fact, &mut entries) {
            let Candidate::Claim(id, stamp) = entry? else {
                continue;
            };
            let Some(item) = self.scoped_probe(ReverseReadStage::Fact, |budget| {
                scoped.claim(key, id, stamp, budget)
            })?
            else {
                break;
            };
            let claim = match item {
                CursorItem::Claim(claim) => claim,
                CursorItem::Refused(
                    CandidateRefusal::NotAdmitted
                    | CandidateRefusal::ExcludedSources
                    | CandidateRefusal::UnavailableSources,
                ) => {
                    self.refuse(RecallTraceRefusal::NotVisible);
                    continue;
                }
                _ => {
                    self.refuse(RecallTraceRefusal::NotLive);
                    continue;
                }
            };
            let Some(from) = claim.subject().as_entity() else {
                continue;
            };
            let to = match claim.object() {
                StatementObject::Entity(entity) => Some(*entity),
                StatementObject::Value(_) => None,
                _ => continue,
            };
            if subject.is_some_and(|entity| entity != from) {
                self.refuse(RecallTraceRefusal::SubjectMismatch);
                continue;
            }
            if !discovery_time_matches(self.time, super::said_at::claim_event_at(claim.row())) {
                self.refuse(RecallTraceRefusal::OutsideTime);
                continue;
            }
            let Some(path) = self.match_path(from, to, false, ReverseReadStage::Fact)? else {
                continue;
            };
            let mut citations = claim.row().canonical_citations();
            while let Some(citation) = self.work.next(ReverseReadStage::Evidence, &mut citations) {
                let memory = citation.memory_id();
                if !claim.cites(memory) {
                    self.refuse(RecallTraceRefusal::MissingEvidence);
                    continue;
                }
                let Some(source) = self.source(memory)? else {
                    continue;
                };
                if citation.end() > source.text_size {
                    self.refuse(RecallTraceRefusal::MissingEvidence);
                    continue;
                }
                self.admit(
                    path,
                    memory,
                    ReverseSource::Fact {
                        id,
                        start: citation.start(),
                        end: citation.end(),
                    },
                );
            }
        }
        Ok(())
    }

    fn relations(&mut self) -> RecordsResult<()> {
        if self.time.event_from_unix_nanos.is_some() {
            return Ok(());
        }
        let txn = self.read.transaction();
        let scope = self.read.scope();
        if !self.work.probe(ReverseReadStage::Relation) {
            return Ok(());
        }
        let Some(predicate) = predicate_get(txn, self.predicate)? else {
            return Ok(());
        };
        if !self.work.probe(ReverseReadStage::Relation) {
            return Ok(());
        }
        let Some(kind) = relation_type_of_predicate(txn, &predicate, scope.space_id_bytes)? else {
            return Ok(());
        };
        let mut visited = Vec::new();
        for operand in self.slots.subjects() {
            if self.work.first_stop().is_some() {
                break;
            }
            if let (Some(&entity), Some(direction)) =
                (operand.entity().resolved(), operand.direction())
            {
                // An operand the stored claims hold at either end is read both ways.
                let directions: &[TraversalDirection] = match direction {
                    TraversalDirection::Both => {
                        &[TraversalDirection::Outgoing, TraversalDirection::Incoming]
                    }
                    TraversalDirection::Outgoing => &[TraversalDirection::Outgoing],
                    TraversalDirection::Incoming => &[TraversalDirection::Incoming],
                };
                for &direction in directions {
                    if !visited.contains(&(entity, direction)) {
                        visited.push((entity, direction));
                        self.relation_postings(kind.id, entity, direction)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn relation_postings(
        &mut self,
        kind: RelationTypeId,
        entity: EntityId,
        direction: TraversalDirection,
    ) -> RecordsResult<()> {
        if !self.work.probe(ReverseReadStage::Relation) {
            return Ok(());
        }
        let txn = self.read.transaction();
        let outgoing = direction != TraversalDirection::Incoming;
        let anchor = NodeRef::Entity(entity);
        let edge_kind = EdgeKindRef::Typed(kind);
        let (lo, hi) = edge::range_bounds(anchor, Some(edge_kind));
        let postings = txn.open_table(if outgoing {
            EDGES_TABLE
        } else {
            EDGES_REVERSE_TABLE
        })?;
        let mut cursor = postings.range(lo.as_slice()..=hi.as_slice())?;
        while let Some(posting) = self.work.next(ReverseReadStage::Relation, &mut cursor) {
            let (key, _) = posting?;
            let Ok(edge) = EdgeKey::decode(key.value()) else {
                self.refuse(RecallTraceRefusal::MissingEvidence);
                continue;
            };
            if edge.from != anchor || edge.kind != edge_kind {
                self.refuse(RecallTraceRefusal::RelationMismatch);
                continue;
            }
            let id = RelationId::from(edge.disambiguator);
            let scoped = self.read.scoped();
            let Some(row) = self
                .scoped_probe(ReverseReadStage::Relation, |budget| {
                    scoped.relation(id, budget)
                })?
                .flatten()
            else {
                self.refuse(RecallTraceRefusal::NotLive);
                continue;
            };
            if row.relation_type_id != kind.raw() {
                self.refuse(RecallTraceRefusal::RelationMismatch);
                continue;
            }
            let at = self.record_at();
            let Some((from, to)) = row.entity_endpoints() else {
                self.refuse(RecallTraceRefusal::SubjectMismatch);
                continue;
            };
            let (head, tail) = if outgoing { (from, to) } else { (to, from) };
            if !((anchor == NodeRef::Entity(head) && edge.to == NodeRef::Entity(tail))
                || (row.is_symmetric()
                    && anchor == NodeRef::Entity(tail)
                    && edge.to == NodeRef::Entity(head)))
            {
                self.refuse(RecallTraceRefusal::SubjectMismatch);
                continue;
            }
            let Some(path) = self.match_path(
                from,
                Some(to),
                row.is_symmetric(),
                ReverseReadStage::Relation,
            )?
            else {
                continue;
            };
            if !self
                .read
                .admits_contributor(row.asserted_by(), row.session())
            {
                self.refuse(RecallTraceRefusal::NotVisible);
                continue;
            }
            if let Some(subject) = row.asserted_by() {
                if !self
                    .read
                    .relation_attributed_to(&mut self.work, id, subject)?
                {
                    self.refuse(RecallTraceRefusal::NotVisible);
                    continue;
                }
            }
            if !self.work.probe(ReverseReadStage::Relation) {
                break;
            }
            if !self.read.opens_relation(id, &row) {
                self.refuse(RecallTraceRefusal::NotVisible);
                continue;
            }
            if !Relation::is_default_traversable(row.polarity(), row.modality()) {
                self.refuse(RecallTraceRefusal::RelationMismatch);
                continue;
            }
            for &memory_bytes in &row.evidence_inline {
                if !self.work.candidate() {
                    break;
                }
                let memory = MemoryId::from_be_bytes(memory_bytes);
                let Some(source) = self.source(memory)? else {
                    if self.work.first_stop().is_some() {
                        break;
                    }
                    continue;
                };
                if !self.work.probe(ReverseReadStage::Evidence) {
                    break;
                }

                let mention = if row.asserted_by() == source.subject() {
                    None
                } else {
                    let Some(subject) = source.subject() else {
                        self.refuse(RecallTraceRefusal::NotVisible);
                        continue;
                    };
                    if !self
                        .read
                        .relation_attributed_to(&mut self.work, id, subject)?
                    {
                        self.refuse(RecallTraceRefusal::NotVisible);
                        continue;
                    }
                    let Some(mention) =
                        self.read
                            .relation_mention(&mut self.work, &source, entity, at)?
                    else {
                        self.refuse(RecallTraceRefusal::MissingEvidence);
                        continue;
                    };
                    Some(mention)
                };
                self.admit(path, memory, ReverseSource::Relation { id, kind, mention });
            }
        }
        Ok(())
    }

    fn match_path(
        &mut self,
        from: EntityId,
        to: Option<EntityId>,
        symmetric: bool,
        stage: ReverseReadStage,
    ) -> RecordsResult<Option<MatchedPath>> {
        let mut operands = 0;
        let mut answer_is_from = false;
        let mut answer_is_to = false;
        for (position, operand) in self.slots.subjects().iter().enumerate() {
            let Some(&entity) = operand.entity().resolved() else {
                return Ok(None);
            };
            let left = entity == from;
            let right = to == Some(entity);
            let outgoing = left || symmetric && right;
            let incoming = right || symmetric && left;
            let matches = match operand.direction() {
                Some(TraversalDirection::Outgoing) => outgoing,
                Some(TraversalDirection::Incoming) => incoming,
                Some(TraversalDirection::Both) => outgoing || incoming,
                None => false,
            };
            if matches {
                operands |= 1_u64 << position;
                answer_is_from |= right;
                answer_is_to |= left;
            }
        }
        if operands == 0 {
            self.refuse(RecallTraceRefusal::SubjectMismatch);
            return Ok(None);
        }
        let Some(from_type) = self.entity_type(from, stage)? else {
            self.refuse(RecallTraceRefusal::NotLive);
            return Ok(None);
        };
        let to_type = match to {
            Some(entity) if entity == from => Some(from_type),
            Some(entity) => {
                let Some(kind) = self.entity_type(entity, stage)? else {
                    self.refuse(RecallTraceRefusal::NotLive);
                    return Ok(None);
                };
                Some(kind)
            }
            None => None,
        };
        if let Some(AnswerTypeCandidate::EntityType(kind)) = self.slots.answer_type().resolved() {
            if !(answer_is_from && from_type == *kind || answer_is_to && to_type == Some(*kind)) {
                self.refuse(RecallTraceRefusal::SubjectMismatch);
                return Ok(None);
            }
        }
        Ok(Some(MatchedPath { from, to, operands }))
    }

    fn entity_type(
        &mut self,
        id: EntityId,
        stage: ReverseReadStage,
    ) -> RecordsResult<Option<EntityTypeId>> {
        let scoped = self.read.scoped();
        self.scoped_probe(stage, |budget| {
            let key = IndexKey::Entity(id);
            match scoped.entity(key, brain_metadata::VersionRow::Entity(id), budget)? {
                CursorItem::Entity(entity) => Ok(Some(entity.row().entity_type())),
                _ => Ok(None),
            }
        })
        .map(Option::flatten)
    }

    fn scoped_probe<T>(
        &mut self,
        stage: ReverseReadStage,
        read: impl FnOnce(&mut CursorBudget) -> Result<T, ScopedReadError>,
    ) -> RecordsResult<Option<T>> {
        let remaining = self.work.remaining();
        let probes = usize::try_from(remaining.probes()).unwrap_or(usize::MAX);
        let candidates = usize::try_from(remaining.candidates()).unwrap_or(usize::MAX);
        let mut budget = self
            .read
            .cursor_budget(candidates, probes)
            .with_evidence_candidates();
        let result = read(&mut budget);
        for _ in 0..budget.evidence_visited() {
            if !self.work.candidate() {
                return Ok(None);
            }
        }
        for _ in 0..budget.spent() {
            if !self.work.probe(stage) {
                return Ok(None);
            }
        }
        match result {
            Ok(value) => Ok(Some(value)),
            Err(ScopedReadError::Stopped(CursorStop::Rows)) => {
                self.work.candidate();
                Ok(None)
            }
            Err(ScopedReadError::Stopped(_)) => {
                self.work.probe(stage);
                Ok(None)
            }
            Err(error) => Err(error.into()),
        }
    }

    fn source(&mut self, memory: MemoryId) -> RecordsResult<Option<MemoryMetadata>> {
        if memory == MemoryId::NULL || memory.namespace() != self.read.scope().namespace() {
            self.refuse(RecallTraceRefusal::NotVisible);
            return Ok(None);
        }
        let scoped = self.read.scoped();
        let Some(row) = self
            .scoped_probe(ReverseReadStage::Evidence, |budget| {
                scoped.source(memory, budget)
            })?
            .flatten()
        else {
            self.refuse(RecallTraceRefusal::NotVisible);
            return Ok(None);
        };
        if row.text_size > 0 {
            if !self.work.probe(ReverseReadStage::Evidence) {
                return Ok(None);
            }
            if !self.texts.present(memory)? {
                self.refuse(RecallTraceRefusal::MissingEvidence);
                return Ok(None);
            }
        }
        Ok(Some(row))
    }

    fn admit(&mut self, path: MatchedPath, memory: MemoryId, source: ReverseSource) {
        if !self.seen.insert(memory) {
            self.refuse(RecallTraceRefusal::Duplicate);
            return;
        }
        let path = ReversePath {
            scope: self.read.scope(),
            predicate: self.predicate,
            from: path.from,
            to: path.to,
            matched_operands: path.operands,
            source,
            memory,
        };
        disposition(self.trace.as_deref_mut(), Ok(path));
        self.paths.push(path);
    }

    fn refuse(&mut self, reason: RecallTraceRefusal) {
        if self.work.first_stop().is_none() {
            disposition(self.trace.as_deref_mut(), Err(reason));
        }
    }
}

#[derive(Clone, Copy)]
struct MatchedPath {
    from: EntityId,
    to: Option<EntityId>,
    operands: u64,
}

/// The (subject, object) pairs the fact lane reads: every subject operand
/// with every object operand, an unbound side read open. An operand the
/// stored claims hold at either end is read on each side, never on both of
/// one pair.
fn fact_constraints(slots: &RecallSlots) -> Vec<(Option<EntityId>, Option<EntityId>)> {
    let mut subjects = Vec::new();
    let mut objects = Vec::new();
    let mut either = Vec::new();
    for operand in slots.subjects() {
        let Some(&entity) = operand.entity().resolved() else {
            continue;
        };
        let side = match operand.direction() {
            Some(TraversalDirection::Outgoing) => &mut subjects,
            Some(TraversalDirection::Incoming) => &mut objects,
            Some(TraversalDirection::Both) => &mut either,
            None => continue,
        };
        if !side.contains(&entity) {
            side.push(entity);
        }
    }
    let side = |held: &[EntityId]| -> Vec<Option<EntityId>> {
        let mut side: Vec<Option<EntityId>> = held.iter().copied().map(Some).collect();
        side.extend(either.iter().copied().map(Some));
        if held.is_empty() {
            side.push(None);
        }
        side
    };
    let (subjects, objects) = (side(&subjects), side(&objects));
    let mut paths = Vec::new();
    for &subject in &subjects {
        for &object in &objects {
            let one_end =
                subject == object && subject.is_none_or(|entity| either.contains(&entity));
            if !one_end && !paths.contains(&(subject, object)) {
                paths.push((subject, object));
            }
        }
    }
    paths
}

fn disposition(
    trace: Option<&mut RecallTraceSink>,
    result: Result<ReversePath, RecallTraceRefusal>,
) {
    let Some(trace) = trace else {
        return;
    };
    let (admission, memory, evidence) = match result {
        Ok(path) => (
            RecallTraceAdmission::Admitted,
            Some(path.memory.raw()),
            Some(match path.source {
                ReverseSource::Fact { id, .. } => TraceEvidenceId::Fact(id.to_bytes()),
                ReverseSource::Relation { .. } => TraceEvidenceId::Memory(path.memory.raw()),
            }),
        ),
        Err(reason) => (RecallTraceAdmission::Refused { reason }, None, None),
    };
    trace.record(TraceRow::Disposition(RecallTraceDisposition {
        lane: RecallTraceLane::ReverseIndex,
        admission,
        count: 1,
        source_memory_id: memory,
        document_id: None,
        document_kind: None,
        evidence,
    }));
}
