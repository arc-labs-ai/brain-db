use std::collections::{HashSet, VecDeque};

use brain_core::nodes::relation::ValidityInterval;
use brain_core::{
    EdgeKindRef, EntityId, EntityTypeId, MemoryId, NodeRef, PredicateId, Relation, RelationId,
    RelationTypeId, StatementId, StatementObject,
};
use brain_metadata::relation::types::relation_type_of_predicate;
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::statement::StatementEligibility;
use brain_metadata::tables::{
    edge::{self, EdgeKey, EDGES_REVERSE_TABLE, EDGES_TABLE},
    entity::ENTITIES_TABLE,
    entity_mention::MentionByMemoryKey,
    memory::{MemoryMetadata, MEMORIES_TABLE},
    relation::{relation_flags, RELATION_BY_EVIDENCE_TABLE, RELATION_METADATA_TABLE},
    scope::RowScope,
    statement::{
        confidence_bucket, decode_object, evidence_overflow_key, object_index_bounds,
        object_index_key, subject_kind_byte, OpenStatementRows, StatementMetadata,
        EVIDENCE_OVERFLOW_TABLE, STATEMENTS_BY_EVIDENCE_TABLE, STATEMENTS_BY_OBJECT_ENTITY_TABLE,
        STATEMENTS_BY_PREDICATE_ID_TABLE, STATEMENTS_BY_PREDICATE_TABLE,
        STATEMENTS_BY_SUBJECT_ID_TABLE,
    },
};
use brain_metadata::TextReader;
use brain_protocol::ops::memory::{
    RecallTraceAdmission, RecallTraceDisposition, RecallTraceLane, RecallTraceLaneBudget,
    RecallTraceRefusal, RecallTraceStop, RecallTraceWork, TraceEvidenceId, TraceReadBackend,
};
use redb::{ReadOnlyTable, ReadableTable};

use crate::executor::{RecallTraceSink, TraceRow};
use crate::plan::recall::{
    AnswerTypeCandidate, RecallSlots, RecallTimeConstraint, ReverseWorkBudget, TraversalDirection,
};

use super::{ResidentRecallRead, ResidentSpaceRecordsError, ReverseReadStage, ReverseReadWork};

const SELECTIVITY_SAMPLE: usize = 8;

type RecordsResult<T> = Result<T, ResidentSpaceRecordsError>;
type MemoryRows = ReadOnlyTable<[u8; 16], MemoryMetadata>;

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
        memories: read.transaction().open_table(MEMORIES_TABLE)?,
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

struct ReverseLane<'a, 'read, 'trace> {
    read: &'a ResidentRecallRead<'read>,
    slots: &'a RecallSlots,
    predicate: PredicateId,
    time: RecallTimeConstraint,
    memories: MemoryRows,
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
        let txn = self.read.transaction();
        let scope = self.read.scope();
        let indexes = FactIndexes::new(
            subject,
            self.predicate,
            object,
            self.time.record_as_of_unix_nanos.is_some(),
        );
        let Some(mut lead) = indexes.select(self.read, &mut self.work)? else {
            return Ok(());
        };
        let facts = txn.open_statement_rows()?;
        let evidence = txn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)?;
        while let Some(entry) = lead.next(&mut self.work)? {
            if !self.work.probe(ReverseReadStage::Fact) {
                break;
            }
            let Some(row) = facts.get(entry.id)?.map(|row| row.value()) else {
                self.refuse(RecallTraceRefusal::MissingEvidence);
                continue;
            };
            let Some(path) = self.fact_match(&row, &entry)? else {
                continue;
            };
            if !indexes.intersect(self.read, &mut self.work, lead.index, &row)? {
                self.refuse(RecallTraceRefusal::MissingEvidence);
                continue;
            }
            let historical_sources = match self.time.record_as_of_unix_nanos {
                Some(as_of) => Some(self.sources_at(&row, as_of)?),
                None => None,
            };
            for citation in row.canonical_citations() {
                let memory = citation.memory_id();
                if historical_sources
                    .as_ref()
                    .is_some_and(|sources| !sources.contains(&memory.to_be_bytes()))
                {
                    if !self.work.candidate() {
                        break;
                    }
                    self.refuse(RecallTraceRefusal::OutsideTime);
                    continue;
                }
                let Some(source) = self.source(memory)? else {
                    if self.work.first_stop().is_some() {
                        break;
                    }
                    continue;
                };
                if citation.end() > source.text_size {
                    self.refuse(RecallTraceRefusal::MissingEvidence);
                    continue;
                }
                if !self.work.probe(ReverseReadStage::Evidence) {
                    break;
                }
                if evidence
                    .get((
                        scope.namespace_id,
                        scope.space_id_bytes,
                        memory.to_be_bytes(),
                        entry.id,
                    ))?
                    .is_none()
                {
                    self.refuse(RecallTraceRefusal::MissingEvidence);
                    continue;
                }
                self.admit(
                    path,
                    memory,
                    ReverseSource::Fact {
                        id: row.statement_id(),
                        start: citation.start(),
                        end: citation.end(),
                    },
                );
            }
        }
        Ok(())
    }

    fn sources_at(
        &mut self,
        row: &StatementMetadata,
        as_of: u64,
    ) -> RecordsResult<HashSet<[u8; 16]>> {
        let mut keys = HashSet::new();
        if let Some(id) = row.evidence_overflow_id_bytes {
            if !self.work.probe(ReverseReadStage::Evidence) {
                return Ok(keys);
            }
            let table = self
                .read
                .transaction()
                .open_table(EVIDENCE_OVERFLOW_TABLE)?;
            let Some(overflow) = table
                .get(evidence_overflow_key(self.read.scope(), id))?
                .map(|row| row.value())
            else {
                return Ok(keys);
            };
            if overflow.overflow_id_bytes != id
                || overflow.memory_ids.len() != overflow.timestamps_unix_nanos.len()
            {
                return Ok(keys);
            }
            let mut entries = overflow
                .memory_ids
                .into_iter()
                .zip(overflow.timestamps_unix_nanos);
            while let Some((memory, at)) = self.work.next(ReverseReadStage::Evidence, &mut entries)
            {
                if at <= as_of {
                    keys.insert(memory);
                }
            }
        } else {
            let mut entries = row.evidence_inline.iter();
            while let Some(entry) = self.work.next(ReverseReadStage::Evidence, &mut entries) {
                if entry.timestamp_unix_nanos <= as_of {
                    keys.insert(entry.memory_id_bytes);
                }
            }
        }
        Ok(keys)
    }

    fn fact_match(
        &mut self,
        row: &StatementMetadata,
        posting: &FactEntry,
    ) -> RecordsResult<Option<MatchedPath>> {
        if row.statement_id_bytes != posting.id
            || !posting.matches(row)
            || row.subject_kind != subject_kind_byte::ENTITY
        {
            self.refuse(RecallTraceRefusal::MissingEvidence);
            return Ok(None);
        }
        if StatementEligibility::at(row, self.read.scope(), self.record_at()).is_none()
            || (self.time.record_as_of_unix_nanos.is_none() && !row.is_current())
        {
            self.refuse(RecallTraceRefusal::NotLive);
            return Ok(None);
        }
        if self
            .time
            .event_from_unix_nanos
            .is_some_and(|floor| row.event_at_unix_nanos.is_none_or(|at| at < floor))
        {
            self.refuse(RecallTraceRefusal::OutsideTime);
            return Ok(None);
        }
        if row.predicate_id != self.predicate.raw() {
            self.refuse(RecallTraceRefusal::RelationMismatch);
            return Ok(None);
        }
        let to = match decode_object(&row.object_blob) {
            Some(StatementObject::Entity(entity)) => Some(entity),
            Some(StatementObject::Value(_)) => None,
            _ => {
                self.refuse(RecallTraceRefusal::MissingEvidence);
                return Ok(None);
            }
        };
        self.match_path(
            EntityId::from_bytes(row.subject_entity_bytes),
            to,
            false,
            ReverseReadStage::Fact,
        )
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
        let scope = self.read.scope();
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
        let rows = txn.open_table(RELATION_METADATA_TABLE)?;
        let evidence = txn.open_table(RELATION_BY_EVIDENCE_TABLE)?;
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
            if !self.work.probe(ReverseReadStage::Relation) {
                break;
            }
            let Some(row) = rows.get(edge.disambiguator)?.map(|row| row.value()) else {
                self.refuse(RecallTraceRefusal::MissingEvidence);
                continue;
            };
            if row.scope() != scope || row.relation_type_id != kind.raw() {
                self.refuse(RecallTraceRefusal::NotVisible);
                continue;
            }
            let at = self.record_at();
            if row.is_tombstoned()
                || row.flags & relation_flags::ARCHIVED != 0
                || row.extracted_at_unix_nanos > at
                || !ValidityInterval::stored(row.valid_from_unix_nanos, row.valid_to_unix_nanos)
                    .holds_at(at)
                || !row.is_current()
            {
                self.refuse(RecallTraceRefusal::NotLive);
                continue;
            }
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
            let id = RelationId::from(edge.disambiguator);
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
                if evidence
                    .get((
                        scope.namespace_id,
                        scope.space_id_bytes,
                        memory_bytes,
                        edge.disambiguator,
                    ))?
                    .is_none()
                {
                    self.refuse(RecallTraceRefusal::MissingEvidence);
                    continue;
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
        if !self.work.probe(stage) {
            return Ok(None);
        }
        let entities = self.read.transaction().open_table(ENTITIES_TABLE)?;
        let entity = entities.get(id.to_bytes())?;
        Ok(entity
            .map(|row| row.value())
            .filter(|row| {
                row.entity_id() == id
                    && row.scope() == self.read.scope()
                    && !row.is_tombstoned()
                    && !row.is_orphaned()
                    && row.merged_into().is_none()
            })
            .map(|row| row.entity_type()))
    }

    fn source(&mut self, memory: MemoryId) -> RecordsResult<Option<MemoryMetadata>> {
        if !self.work.candidate() || !self.work.probe(ReverseReadStage::Evidence) {
            return Ok(None);
        }
        if memory == MemoryId::NULL || memory.namespace() != self.read.scope().namespace() {
            self.refuse(RecallTraceRefusal::NotVisible);
            return Ok(None);
        }
        let Some(row) = self
            .memories
            .get(memory.to_be_bytes())?
            .map(|row| row.value())
        else {
            self.refuse(RecallTraceRefusal::MissingEvidence);
            return Ok(None);
        };
        if row.memory_id() != memory || !self.read.admits_source(&row) {
            self.refuse(RecallTraceRefusal::NotVisible);
            return Ok(None);
        }
        if row.ingested_at > self.record_at() {
            self.refuse(RecallTraceRefusal::OutsideTime);
            return Ok(None);
        }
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

#[derive(Clone, Copy, PartialEq, Eq)]
enum FactIndex {
    Subject(EntityId),
    Predicate(PredicateId),
    HistoricalPredicate(PredicateId),
    Object(EntityId, PredicateId),
}

struct FactIndexes([Option<FactIndex>; 3]);

impl FactIndexes {
    fn new(
        subject: Option<EntityId>,
        predicate: PredicateId,
        object: Option<EntityId>,
        historical: bool,
    ) -> Self {
        let by_predicate = if historical {
            FactIndex::HistoricalPredicate(predicate)
        } else {
            FactIndex::Predicate(predicate)
        };
        Self([
            subject.map(FactIndex::Subject),
            Some(by_predicate),
            object.map(|object| FactIndex::Object(object, predicate)),
        ])
    }

    fn select(
        &self,
        read: &ResidentRecallRead<'_>,
        work: &mut ReverseReadWork<'_>,
    ) -> RecordsResult<Option<FactLead>> {
        let mut lead: Option<FactLead> = None;
        for &index in self.0.iter().flatten() {
            if !work.probe(ReverseReadStage::SelectPosting) {
                return Ok(None);
            }
            let mut cursor = index.open(read)?;
            let mut sample = VecDeque::new();
            let target = lead
                .as_ref()
                .map_or(SELECTIVITY_SAMPLE, |lead| lead.sample.len());
            for _ in 0..target {
                let Some(entry) = work.next(ReverseReadStage::SelectPosting, &mut cursor) else {
                    break;
                };
                sample.push_back(entry?);
            }
            if work.first_stop().is_some() {
                return Ok(None);
            }
            if lead.is_none() || sample.len() < target {
                lead = Some(FactLead {
                    index,
                    sample,
                    cursor,
                });
            }
            if lead.as_ref().is_some_and(|lead| lead.sample.is_empty()) {
                break;
            }
        }
        Ok(lead)
    }

    fn intersect(
        &self,
        read: &ResidentRecallRead<'_>,
        work: &mut ReverseReadWork<'_>,
        lead: FactIndex,
        row: &StatementMetadata,
    ) -> RecordsResult<bool> {
        for &index in self.0.iter().flatten().filter(|&&index| index != lead) {
            if !work.probe(ReverseReadStage::Fact) || !index.contains(read, row)? {
                return Ok(false);
            }
        }
        Ok(true)
    }
}

type FactCursor = Box<dyn Iterator<Item = Result<FactEntry, redb::StorageError>>>;

struct FactLead {
    index: FactIndex,
    sample: VecDeque<FactEntry>,
    cursor: FactCursor,
}

impl FactLead {
    fn next(&mut self, work: &mut ReverseReadWork<'_>) -> RecordsResult<Option<FactEntry>> {
        if work.first_stop().is_some() {
            return Ok(None);
        }
        match self.sample.pop_front() {
            Some(entry) => Ok(Some(entry)),
            None => Ok(work
                .next(ReverseReadStage::Fact, &mut self.cursor)
                .transpose()?),
        }
    }
}

struct FactEntry {
    id: [u8; 16],
    index: FactIndex,
    kind: Option<u8>,
    bucket: Option<u8>,
    agrees_with_value: bool,
}

impl FactEntry {
    fn unique(id: [u8; 16], index: FactIndex) -> Self {
        Self {
            id,
            index,
            kind: None,
            bucket: None,
            agrees_with_value: true,
        }
    }

    fn matches(&self, row: &StatementMetadata) -> bool {
        self.agrees_with_value
            && self.kind.is_none_or(|kind| row.kind == kind)
            && self
                .bucket
                .is_none_or(|bucket| confidence_bucket(row.confidence) == bucket)
            && self.index.matches_identity(row)
    }
}

impl FactIndex {
    fn matches_identity(self, row: &StatementMetadata) -> bool {
        match self {
            Self::Subject(entity) => row.subject_entity_bytes == entity.to_bytes(),
            Self::Predicate(predicate) | Self::HistoricalPredicate(predicate) => {
                row.predicate_id == predicate.raw()
            }
            Self::Object(entity, predicate) => {
                row.predicate_id == predicate.raw()
                    && decode_object(&row.object_blob) == Some(StatementObject::Entity(entity))
            }
        }
    }

    fn open(self, read: &ResidentRecallRead<'_>) -> RecordsResult<FactCursor> {
        let txn = read.transaction();
        let RowScope {
            namespace_id: ns,
            space_id_bytes: space,
        } = read.scope();
        let first = [0; 16];
        let last = [u8::MAX; 16];
        Ok(match self {
            Self::Subject(entity) => {
                let entity = entity.to_bytes();
                let range = txn
                    .open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?
                    .range_owned((ns, space, entity, first)..=(ns, space, entity, last))?;
                Box::new(range.rev().map(move |entry| {
                    let (key, _) = entry?;
                    Ok(FactEntry::unique(key.value().3, self))
                }))
            }
            Self::Predicate(predicate) => {
                let predicate = predicate.raw();
                let range = txn.open_table(STATEMENTS_BY_PREDICATE_TABLE)?.range_owned(
                    (ns, space, predicate, 0, 0, first)
                        ..=(ns, space, predicate, u8::MAX, u8::MAX, last),
                )?;
                Box::new(range.rev().map(move |entry| {
                    let (key, value) = entry?;
                    let (_, _, _, kind, bucket, id) = key.value();
                    Ok(FactEntry {
                        id,
                        index: self,
                        kind: Some(kind),
                        bucket: Some(bucket),
                        agrees_with_value: id == value.value(),
                    })
                }))
            }
            Self::HistoricalPredicate(predicate) => {
                let predicate = predicate.raw();
                let range = txn
                    .open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)?
                    .range_owned((ns, space, predicate, first)..=(ns, space, predicate, last))?;
                Box::new(range.rev().map(move |entry| {
                    let (key, _) = entry?;
                    Ok(FactEntry::unique(key.value().3, self))
                }))
            }
            Self::Object(entity, predicate) => {
                let (lo, hi) =
                    object_index_bounds(read.scope(), entity.to_bytes(), Some(predicate.raw()));
                let range = txn
                    .open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)?
                    .range_owned(lo..=hi)?;
                Box::new(range.rev().map(move |entry| {
                    let (key, value) = entry?;
                    let (_, _, _, _, kind, id) = key.value();
                    Ok(FactEntry {
                        id,
                        index: self,
                        kind: Some(kind),
                        bucket: None,
                        agrees_with_value: id == value.value(),
                    })
                }))
            }
        })
    }

    fn contains(
        self,
        read: &ResidentRecallRead<'_>,
        row: &StatementMetadata,
    ) -> RecordsResult<bool> {
        if !self.matches_identity(row) {
            return Ok(false);
        }
        let txn = read.transaction();
        let RowScope {
            namespace_id: ns,
            space_id_bytes: space,
        } = read.scope();
        let id = row.statement_id_bytes;
        Ok(match self {
            Self::Subject(entity) => txn
                .open_table(STATEMENTS_BY_SUBJECT_ID_TABLE)?
                .get((ns, space, entity.to_bytes(), id))?
                .is_some(),
            Self::Predicate(predicate) => txn
                .open_table(STATEMENTS_BY_PREDICATE_TABLE)?
                .get((
                    ns,
                    space,
                    predicate.raw(),
                    row.kind,
                    confidence_bucket(row.confidence),
                    id,
                ))?
                .is_some_and(|value| value.value() == id),
            Self::HistoricalPredicate(predicate) => txn
                .open_table(STATEMENTS_BY_PREDICATE_ID_TABLE)?
                .get((ns, space, predicate.raw(), id))?
                .is_some(),
            Self::Object(entity, predicate) => txn
                .open_table(STATEMENTS_BY_OBJECT_ENTITY_TABLE)?
                .get(object_index_key(
                    read.scope(),
                    entity.to_bytes(),
                    predicate.raw(),
                    row.kind,
                    id,
                ))?
                .is_some_and(|value| value.value() == id),
        })
    }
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
