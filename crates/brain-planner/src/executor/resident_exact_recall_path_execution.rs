use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::time::Instant;

use brain_core::time::Span;
use brain_core::{StatementObject, StatementValue};
use brain_metadata::query_access::{ClaimEnd, ReadWork};
use brain_metadata::space_stats::{
    CountPopulation, ObservedPrefixCount, PhysicalPrefix, PrefixPublication, PrefixReader,
};
use brain_metadata::statement::resolve::{modality_byte, polarity_byte};
use brain_metadata::tables::entity_class::CLASSES_BY_ENTITY_TABLE;
use brain_metadata::tables::entity_mention::{
    mentions_of_memory_bounds, StoredValue, ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_TABLE,
};
use brain_metadata::{MentionPayload, StepEnd, StepFar, VersionRow};

use super::super::*;
use super::{PathAnchor, PathEdge, WalkCompletion, WalkPath, WalkReport, WalkStop};
use crate::query::{
    execute_rows, read_error, AdmittedRow, Completion, IdentityType, IncompleteReason, JoinKind,
    NullOrder, PhysicalRowPlan, PinnedRowStats, ProjectedRow, PullError, PulledRow, QueryFault,
    QueryStop, ReadGrant, ReadRequest, ReadSource, RelationOccurrence, RowAccessBounds,
    RowIdentity, RowLoweringError, RowOperator, RowPlan, RowPull, RowSource, RowStatistics,
    RowStep, Scalar, ScalarType, ScopedSeek, SeekConstraint, SortDirection, SortKey, TimeAxis, Var,
    VersionedRow, Witness, WorkBudget,
};

// protocol-token: the query engine's claim scan source name
const PATH_CLAIM_SOURCE: &str = "claims";
// protocol-token: the query engine's entity lookup source name
const PATH_ENTITY_SOURCE: &str = "entities";
const BY_SUBJECT: &str = "claims_by_subject";
const BY_OBJECT: &str = "claims_by_object";
const CLASSES: &str = "entity_classes";

pub fn execute_paths(
    recall: &ResidentRecallRead<'_>,
    source: &RecallRead<'_>,
    admits: &dyn Fn(&MemoryMetadata) -> bool,
    inputs: &ExactRecallInputs<'_>,
    slots: &RecallSlots,
    plans: &[RowPlan],
    limits: OperatorBudget,
) -> RecallResult<WalkReport> {
    let started = Instant::now();
    let scope = source.context.scope();
    let contributor = |subject, session| recall.admits_contributor(subject, session);
    let admission = ReadAdmission::new(recall.entity_keys(), &contributor, admits)
        .excluding(
            inputs
                .overlay
                .as_ref()
                .map(RecallTxnOverlay::forgotten_memories),
        )
        .with_evidence_limit(brain_metadata::STEP_EVIDENCE);
    let read = ScopedSeek::open(
        source.snapshot,
        inputs.record_as_of,
        Some(if recall.read_at() == 0 {
            u64::MAX
        } else {
            recall.read_at()
        }),
        admission,
    )
    .map_err(path_fault)?;
    let counts = PrefixReader::open(
        read.read().transaction(),
        recall.scope(),
        inputs.record_as_of,
    )
    .ok();
    let publication = counts.as_ref().map_or(
        PrefixPublication {
            selected: read.read().record(),
            applied: None,
        },
        |counts| counts.pin().publication(),
    );
    let rows = limits.rows() as usize;
    let until = recall
        .deadline()
        .expires_at()
        .checked_sub(occurrences::DEADLINE_RESERVE)
        .unwrap_or(started);
    let Ok(mut budget) = WorkBudget::new(
        rows,
        limits.candidates() as usize,
        limits.bytes() as usize,
        recall.deadline().with_cutoff(until),
    ) else {
        return Ok(WalkReport {
            stop: Some((WalkStop::Rows, 1)),
            ..WalkReport::default()
        });
    };
    let report = RefCell::new(WalkReport::default());
    for logical in plans {
        let mut catalog = AccessCatalog {
            counts: counts.as_ref(),
            indexes: BTreeMap::new(),
            scope,
        };
        let mut shape = PathShape {
            anchor: None,
            edges: Vec::new(),
            class_checked: false,
        };
        catalog
            .enroll(logical, &mut shape)
            .map_err(|_| QueryExecutionError::InvalidRecallPlan)?;
        let entity = shape.anchor.ok_or(QueryExecutionError::InvalidRecallPlan)?;
        let operand = slots
            .subjects()
            .iter()
            .position(|operand| match operand.entity() {
                SlotResolution::Resolved(id) => *id == entity,
                SlotResolution::Ambiguous(ids) => ids.contains(&entity),
                SlotResolution::Unknown => false,
            })
            .ok_or(QueryExecutionError::InvalidRecallPlan)?;
        let anchor = PathAnchor {
            entity,
            operand,
            ambiguous: matches!(
                slots.subjects()[operand].entity(),
                SlotResolution::Ambiguous(_)
            ),
        };
        let stats = PinnedRowStats::new(&catalog, publication);
        let plan =
            match PhysicalPlan::lower_rows(logical, Some(stats), QueryBudget::new(limits), until) {
                Ok(PhysicalPlan::Rows(plan)) => plan,
                Err(RowLoweringError::Deadline) => {
                    budget.mark_incomplete(IncompleteReason::Stopped(QueryStop::Deadline));
                    break;
                }
                _ => return Err(QueryExecutionError::InvalidRecallPlan),
            };
        let adapter = PathRead {
            read: &read,
            recall,
            report: &report,
            anchor,
            shape: &shape,
            reads: Cell::new(0),
        };
        let mut cursor = match execute_rows(&plan, &adapter, &mut budget) {
            Ok(cursor) => cursor,
            Err(PullError::Stopped(stop)) => {
                if stop == QueryStop::Cancelled {
                    return Err(crate::executor::QueryInterrupted::Cancelled.into());
                }
                break;
            }
            Err(fault) => return Err(path_fault(fault)),
        };
        loop {
            match cursor.next().map_err(path_fault)? {
                RowStep::Row(_) => {}
                RowStep::Stopped(QueryStop::Cancelled) => {
                    return Err(crate::executor::QueryInterrupted::Cancelled.into());
                }
                RowStep::Exhausted | RowStep::Stopped(_) => break,
            }
        }
        report.borrow_mut().reads += adapter.reads.get();
        if matches!(cursor.completion(), Completion::Incomplete(_)) {
            break;
        }
    }
    let mut report = report.into_inner();
    report.rows = (rows - budget.remaining_rows()) as u32;
    report.elapsed = started.elapsed();
    let reasons = budget.incomplete();
    let stop = if reasons.contains(IncompleteReason::Stopped(QueryStop::Deadline)) {
        Some(WalkStop::Deadline)
    } else if reasons.is_empty() {
        None
    } else {
        Some(WalkStop::Rows)
    };
    let mut reached = 0;
    let complete = report.answer().is_some();
    for path in &mut report.paths {
        if let WalkCompletion::Partial {
            reached: depth,
            stop: reason,
            ..
        } = &mut path.completion
        {
            reached = reached.max(*depth);
            if let Some(stop) = stop.filter(|_| *reason != WalkStop::KindMismatch) {
                *reason = stop;
            }
        }
    }
    report.stop = stop
        .or_else(|| (!complete).then_some(WalkStop::NoEdge))
        .map(|stop| (stop, reached.saturating_add(1)));
    Ok(report)
}

fn path_fault(error: impl std::fmt::Display) -> QueryExecutionError {
    ResidentSpaceRecordsError::SearchIndex(error.to_string()).into()
}

fn read_fault(error: impl Into<brain_metadata::query_access::ScopedReadError>) -> PullError {
    read_error(error.into())
}

struct PathShape {
    anchor: Option<EntityId>,
    edges: Vec<RelationOccurrence>,
    class_checked: bool,
}

struct AccessCatalog<'a> {
    indexes: BTreeMap<RelationOccurrence, Vec<ReadSource>>,
    counts: Option<&'a PrefixReader<'a>>,
    scope: QueryScope,
}

impl AccessCatalog<'_> {
    fn enroll(
        &mut self,
        plan: &RowPlan,
        shape: &mut PathShape,
    ) -> Result<(), crate::query::RowPlanError> {
        match plan.operator() {
            RowOperator::Scan(source) if source.name() == PATH_CLAIM_SOURCE => {
                let fields = source.shape().fields();
                let indexes = [(BY_SUBJECT, fields[1].var()), (BY_OBJECT, fields[2].var())]
                    .into_iter()
                    .map(|(name, var)| {
                        ReadSource::new(
                            name,
                            source.occurrence(),
                            source.shape().clone(),
                            vec![SortKey {
                                var,
                                direction: SortDirection::Ascending,
                                nulls: NullOrder::Last,
                            }],
                        )
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                self.indexes.insert(source.occurrence(), indexes);
                shape.edges.push(source.occurrence());
            }
            RowOperator::Seek { source, .. } if source.name() == CLASSES => {
                shape.class_checked = true
            }
            RowOperator::Seek {
                source,
                constraint: SeekConstraint::Prefix(prefix),
            } if source.name() == PATH_ENTITY_SOURCE => {
                shape.anchor = prefix.first().and_then(|(_, value)| entity(value));
            }
            _ => {}
        }
        for child in plan.inputs() {
            self.enroll(child, shape)?;
        }
        Ok(())
    }
}

impl RowStatistics for AccessCatalog<'_> {
    fn scope(&self) -> QueryScope {
        self.scope
    }

    fn publication(&self) -> PrefixPublication {
        self.counts.map_or(
            PrefixPublication {
                selected: None,
                applied: None,
            },
            |counts| counts.pin().publication(),
        )
    }

    fn indexes(&self, source: &ReadSource) -> &[ReadSource] {
        self.indexes
            .get(&source.occurrence())
            .map_or(&[], Vec::as_slice)
    }

    fn supports(&self, source: &ReadSource, bounds: RowAccessBounds<'_>) -> bool {
        if source.name() == PATH_CLAIM_SOURCE {
            return matches!(bounds, RowAccessBounds::Seek(None));
        }
        match bounds {
            RowAccessBounds::Seek(Some(SeekConstraint::Prefix(prefix))) => match source.name() {
                CLASSES => matches!(prefix.len(), 1 | 2),
                PATH_ENTITY_SOURCE | BY_SUBJECT | BY_OBJECT => prefix.len() == 1,
                _ => false,
            },
            RowAccessBounds::Lookup { fixed, keys } => match source.name() {
                CLASSES => fixed.len() + keys.len() == 2,
                PATH_ENTITY_SOURCE | BY_SUBJECT | BY_OBJECT => fixed.len() + keys.len() == 1,
                _ => false,
            },
            _ => false,
        }
    }

    fn next_key(&self, _: &ReadSource, _: Option<&SeekConstraint>) -> Option<Var> {
        None
    }

    fn prefix(
        &self,
        source: &ReadSource,
        seek: Option<&SeekConstraint>,
        grant: &mut dyn ReadWork,
    ) -> Option<ObservedPrefixCount> {
        let value = || match seek? {
            SeekConstraint::Prefix(prefix) => prefix.first().and_then(|(_, value)| entity(value)),
            _ => None,
        };
        let (key, population) = match source.name() {
            PATH_ENTITY_SOURCE => (IndexKey::Entity(value()?), CountPopulation::PointProbes),
            CLASSES => match seek? {
                SeekConstraint::Prefix(prefix) if prefix.len() == 2 => (
                    IndexKey::Entity(prefix.iter().find_map(|(_, scalar)| entity(scalar))?),
                    CountPopulation::PointProbes,
                ),
                SeekConstraint::Prefix(_) => {
                    (IndexKey::Entities, CountPopulation::RetainedCandidates)
                }
                _ => return None,
            },
            PATH_CLAIM_SOURCE => (IndexKey::Claims, CountPopulation::RetainedCandidates),
            BY_SUBJECT | BY_OBJECT => {
                let end = if source.name() == BY_SUBJECT {
                    ClaimEnd::Subject
                } else {
                    ClaimEnd::Object
                };
                (
                    IndexKey::Endpoint {
                        end,
                        entity: value()?,
                        predicate: None,
                    },
                    CountPopulation::RetainedCandidates,
                )
            }
            _ => return None,
        };
        let counts = self.counts?;
        counts.observe(key, grant).ok()?.count_for(
            counts.pin(),
            PhysicalPrefix::Storage(key),
            population,
        )
    }
}

fn entity(value: &Scalar) -> Option<EntityId> {
    match value {
        Scalar::Identity(IdentityType::Entity, id) => Some(EntityId::from_bytes(*id)),
        _ => None,
    }
}

fn entity_value(entity: EntityId) -> Scalar {
    Scalar::Identity(IdentityType::Entity, entity.to_bytes())
}

struct PathRead<'a, 'pin> {
    read: &'a ScopedSeek<'pin>,
    recall: &'a ResidentRecallRead<'pin>,
    report: &'a RefCell<WalkReport>,
    anchor: PathAnchor,
    shape: &'a PathShape,
    reads: Cell<u32>,
}

impl RowSource for PathRead<'_, '_> {
    fn scope(&self) -> QueryScope {
        self.read.scope()
    }

    fn open<'a>(
        &'a self,
        request: ReadRequest<'a, '_>,
        _: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError> {
        let contract = request.contract();
        let fields = request.source().shape().fields();
        let keys = request
            .lookup()
            .or_else(|| match request.constraint()? {
                SeekConstraint::Prefix(keys) | SeekConstraint::Range { prefix: keys, .. } => {
                    Some(keys)
                }
                SeekConstraint::Empty => None,
            })
            .unwrap_or_default();
        let get = |var: Var| {
            keys.iter()
                .find_map(|(key, value)| (*key == var).then_some(value))
        };
        let depth = self
            .shape
            .edges
            .iter()
            .position(|occurrence| *occurrence == request.source().occurrence());
        let mut class = None;
        let key = match request.source().name() {
            PATH_CLAIM_SOURCE => IndexKey::Claims,
            BY_SUBJECT | BY_OBJECT => {
                let (end, field) = if request.source().name() == BY_SUBJECT {
                    (ClaimEnd::Subject, fields[1])
                } else {
                    (ClaimEnd::Object, fields[2])
                };
                match get(field.var()).and_then(entity) {
                    Some(entity) => IndexKey::Endpoint {
                        end,
                        entity,
                        predicate: None,
                    },
                    None => return Err(QueryFault::InvalidStrategy.into()),
                }
            }
            PATH_ENTITY_SOURCE => IndexKey::Entity(
                get(fields[0].var())
                    .and_then(entity)
                    .ok_or(QueryFault::SourceContract)?,
            ),
            CLASSES => {
                let Some(Scalar::Unsigned(kind)) = get(fields[1].var()) else {
                    return Err(QueryFault::InvalidStrategy.into());
                };
                class = Some(u32::try_from(*kind).map_err(|_| QueryFault::SourceContract)?);
                get(fields[0].var())
                    .and_then(entity)
                    .map_or(IndexKey::Entities, IndexKey::Entity)
            }
            _ => return Err(QueryFault::SourceContract.into()),
        };
        self.reads.set(self.reads.get() + 1);
        let mut input =
            self.read.pull_source(
                key,
                contract,
                None,
                move |admitted, row, budget| match admitted {
                    AdmittedRow::Claim(claim) => self.claim(claim, row, budget),
                    AdmittedRow::Entity(visible) => {
                        let VersionRow::Entity(id) = visible.id().row() else {
                            return Err(QueryFault::InvalidVersion.into());
                        };
                        row.push(&entity_value(id))?;
                        if let Some(class) = class {
                            let scope = self.recall.scope();
                            budget.charge(1)?;
                            if visible.row().entity_type().raw() != class
                                && self
                                    .recall
                                    .transaction()
                                    .open_table(CLASSES_BY_ENTITY_TABLE)
                                    .map_err(read_fault)?
                                    .get((
                                        scope.namespace_id,
                                        scope.space_id_bytes,
                                        id.to_bytes(),
                                        class,
                                    ))
                                    .map_err(read_fault)?
                                    .is_none()
                            {
                                return Ok(false);
                            }
                            row.push(&Scalar::Unsigned(u64::from(class)))?;
                        }
                        Ok(true)
                    }
                },
            );
        if let Some(depth) = depth {
            let mut report = self.report.borrow_mut();
            if report.depths.len() <= depth {
                report.depths.resize_with(depth + 1, Default::default);
            }
            report.depths[depth].states_expanded += 1;
        }
        Ok(Box::new(move |budget: &mut WorkBudget| {
            let start = Instant::now();
            let available = budget.remaining_rows();
            let step = input.pull(budget);
            let mut report = self.report.borrow_mut();
            report.slowest_read = report.slowest_read.max(start.elapsed());
            if let Some(depth) = depth {
                let stats = &mut report.depths[depth];
                stats.rows_allowed = stats.rows_allowed.max(available as u32);
                stats.rows_read += (available - budget.remaining_rows()) as u32;
                if matches!(step, Ok(RowStep::Stopped(_)) | Err(PullError::Stopped(_))) {
                    stats.truncated += 1;
                }
            }
            step
        }))
    }

    fn observes(&self, plan: &PhysicalRowPlan) -> bool {
        match plan.operator() {
            RowOperator::Project(_) => true,
            RowOperator::Filter(_) => matches!(plan.inputs()[0].operator(), RowOperator::Expand(_)),
            RowOperator::Join {
                kind: JoinKind::Inner,
                ..
            } => self.shape.class_checked,
            _ => false,
        }
    }

    fn observe(
        &self,
        operator: &RowOperator,
        row: &PulledRow,
        budget: &mut WorkBudget,
    ) -> Result<(), PullError> {
        let complete = matches!(operator, RowOperator::Project(_));
        if !complete && self.report.borrow().answer().is_some() {
            return Ok(());
        }
        let mut witnesses = Vec::new();
        let mut reserved = budget.reserve(0)?;
        let mut refused = false;
        let depth = self.shape.edges.len();
        let display_limit = depth * brain_metadata::STEP_EVIDENCE.max(1);
        reserved.grow(display_limit * std::mem::size_of::<Witness>())?;
        witnesses.reserve_exact(display_limit);
        let omitted = row.visit_witnesses(budget, |witness| {
            if witnesses.len() < display_limit {
                witnesses.push(witness);
            } else {
                refused = true;
            }
        });
        let mut path = WalkPath {
            anchor: self.anchor,
            edges: Vec::new(),
            completion: WalkCompletion::Complete,
            score: 1.0,
        };
        let mut from = self.anchor.entity;
        let mut last_source = None;
        let mut groups = witnesses.chunk_by(|left, right| {
            left.row() == right.row() && left.occurrence() == right.occurrence()
        });
        for group in &mut groups {
            let version = group[0].row();
            let id = StatementId::from_bytes(version.id);
            let CursorItem::Claim(claim) = self
                .read
                .read()
                .claim(
                    IndexKey::Claim(id),
                    id,
                    Some(version.recorded_from),
                    &mut ReadGrant::new(budget)?,
                )
                .map_err(read_error)?
            else {
                return Err(QueryFault::InvalidVersion.into());
            };
            let subject = claim
                .subject()
                .as_entity()
                .ok_or(QueryFault::SourceContract)?;
            let (end, to) = if from == subject {
                let far = match claim.object() {
                    StatementObject::Entity(entity) => StepFar::Entity(*entity),
                    StatementObject::Value(value) => StepFar::Value(StoredValue::of(value)),
                    _ => return Err(QueryFault::SourceContract.into()),
                };
                (StepEnd::Subject, far)
            } else {
                if !matches!(claim.object(), StatementObject::Entity(id) if *id == from) {
                    return Err(QueryFault::SourceContract.into());
                }
                (StepEnd::Object, StepFar::Entity(subject))
            };
            let evidence: Vec<_> = group
                .iter()
                .filter_map(|witness| witness.source())
                .map(|source| MemoryId::from_be_bytes(source.id))
                .collect();
            let next_source = evidence.first().copied();
            if let Some((before, after)) = last_source
                .zip(next_source)
                .filter(|(before, after)| before != after)
            {
                let before = self.spelling(from, before, budget)?;
                let after = self.spelling(from, after, budget)?;
                if before
                    .zip(after)
                    .is_some_and(|(left, right)| !left.is_subset(&right) && !right.is_subset(&left))
                {
                    self.report.borrow_mut().witness_rejects += 1;
                    return Ok(());
                }
            }
            last_source = next_source;
            path.edges.push(PathEdge {
                statement: id,
                predicate: PredicateId::from(claim.row().predicate_id),
                end,
                from,
                to,
                evidence,
                truncated: omitted || refused,
            });
            let support = f64::from(claim.evidence().count().max(1));
            path.score *=
                f64::from(claim.row().confidence.clamp(0.0, 1.0)) * support / (support + 1.0);
            match path.edges.last().expect("edge just appended").to {
                StepFar::Entity(entity) => from = entity,
                StepFar::Value(_) => break,
            }
        }
        let reached = path.edges.len();
        if complete && reached != depth && (omitted || refused) {
            budget.mark_incomplete(IncompleteReason::IncompleteSource);
        }
        if reached == 0 {
            return Ok(());
        }
        if !complete || reached != depth {
            path.completion = WalkCompletion::Partial {
                reached: reached as u8,
                of: depth as u8,
                stop: if reached == depth {
                    WalkStop::KindMismatch
                } else {
                    WalkStop::NoEdge
                },
            };
        }
        self.report.borrow_mut().retain(path);
        Ok(())
    }
}

impl PathRead<'_, '_> {
    fn claim(
        &self,
        claim: &VisibleClaim,
        row: &mut ProjectedRow<'_>,
        budget: &mut WorkBudget,
    ) -> Result<bool, PullError> {
        let header = claim.row();
        let mut report = self.report.borrow_mut();
        if header.polarity != polarity_byte::AFFIRMED {
            report.refused.denied += 1;
            return Ok(false);
        }
        if header.modality != modality_byte::ACTUAL {
            report.refused.modality += 1;
            return Ok(false);
        }
        let Some(subject) = claim.subject().as_entity() else {
            report.refused.unbound += 1;
            return Ok(false);
        };
        drop(report);
        let (object, text) = match claim.object() {
            StatementObject::Entity(id) => (entity_value(*id), None),
            StatementObject::Value(StatementValue::Text(text)) => (
                Scalar::Null(ScalarType::Identity(IdentityType::Entity)),
                Some(text.as_str()),
            ),
            StatementObject::Value(_) => (
                Scalar::Null(ScalarType::Identity(IdentityType::Entity)),
                None,
            ),
            _ => return Ok(false),
        };
        let predicate = PredicateId::from(header.predicate_id);
        let RowIdentity::Stored(version) = AdmittedRow::Claim(claim).identity(self.scope())? else {
            return Err(QueryFault::InvalidVersion.into());
        };
        row.push(&Scalar::Identity(IdentityType::Claim, version.id))?;
        row.push(&entity_value(subject))?;
        row.push(&object)?;
        row.push(&Scalar::Unsigned(u64::from(predicate.raw())))?;
        budget.charge(1)?;
        let label = predicate_get(self.recall.transaction(), predicate)
            .map_err(|_| QueryFault::SourceContract)?
            .ok_or(QueryFault::SourceContract)?;
        row.text(&label.name)?;
        if let Some(text) = text {
            row.text(text)?;
        } else {
            row.push(&Scalar::Null(ScalarType::Text))?;
        }
        row.push(
            &header
                .event_at_unix_nanos
                .map_or(Scalar::Null(ScalarType::Time(TimeAxis::Event)), |time| {
                    Scalar::Time(TimeAxis::Event, time)
                }),
        )?;
        let occurrence = row.contract().occurrences()[0];
        let samples = claim.evidence().sample();
        if samples.is_empty() {
            row.witness(Witness::stored(occurrence, version), budget)?;
        }
        for &id in samples {
            let source = self
                .read
                .read()
                .admitted_source_version(id, &mut ReadGrant::new(budget)?)
                .map_err(read_error)?
                .ok_or(QueryFault::InvalidVersion)?;
            let source = VersionedRow {
                scope: self.scope(),
                kind: IdentityType::Memory,
                id: id.to_be_bytes(),
                recorded_from: source.recorded_from(),
            };
            let mut span = None;
            for citation in header.canonical_citations() {
                budget.charge(1)?;
                if citation.memory_id() == id {
                    span = Span::new(citation.start(), citation.end()).ok();
                    break;
                }
            }
            row.witness(
                Witness::cited(occurrence, version, source, span).map_err(QueryFault::from)?,
                budget,
            )?;
        }
        Ok(true)
    }

    fn spelling(
        &self,
        entity: EntityId,
        memory: MemoryId,
        budget: &mut WorkBudget,
    ) -> Result<Option<HashSet<String>>, PullError> {
        let txn = self.recall.transaction();
        budget.charge(1)?;
        let by_memory = txn
            .open_table(ENTITY_MENTIONS_BY_MEMORY_TABLE)
            .map_err(read_fault)?;
        let (low, high) = mentions_of_memory_bounds(self.recall.scope(), memory);
        let bytes = entity.to_bytes();
        let low = (low.0, low.1, low.2, bytes, 0, [0; 16]);
        let high = (high.0, high.1, high.2, bytes, u64::MAX, [u8::MAX; 16]);
        let Some(first) = by_memory.range(low..=high).map_err(read_fault)?.next() else {
            return Ok(None);
        };
        budget.candidate()?;
        let (key, _) = first.map_err(read_fault)?;
        let (namespace, space, _, entity, first_seen, sequence) = key.value();
        budget.charge(1)?;
        let mentions = txn.open_table(ENTITY_MENTIONS_TABLE).map_err(read_fault)?;
        let Some(row) = mentions
            .get((namespace, space, entity, first_seen, sequence))
            .map_err(read_fault)?
        else {
            return Ok(None);
        };
        let row = row.value();
        let _memory = budget.reserve(row.sealed().sealed().ciphertext.len().saturating_mul(2))?;
        let Ok(plain) =
            self.recall
                .entity_keys()
                .open_mention(row.subject(), &row.aad(), row.sealed())
        else {
            return Ok(None);
        };
        Ok(MentionPayload::decode(&plain)
            .ok()
            .map(|payload| brain_core::word_set(&payload.spelling)))
    }
}
