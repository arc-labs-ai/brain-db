use std::cell::{Cell, RefCell};
use std::time::Instant;

use brain_core::nodes::{AssertionTimeAxis, AssertionTimeBound, ProjectedAssertionTime};
use brain_core::time::{Span, TimePoint};
use brain_core::RelationId;
use brain_core::{StatementObject, StatementValue};
use brain_metadata::query_access::IndexKey;
use brain_metadata::relation::{
    seek_assertion_edges, AssertionEdgeEnd, AssertionEdgePrefix, AssertionEdgeSeek,
};
use brain_metadata::space_stats::{PrefixPublication, PrefixReader};
use brain_metadata::statement::resolve::{modality_byte, polarity_byte};
use brain_metadata::tables::entity_class::CLASSES_BY_ENTITY_TABLE;
use brain_metadata::tables::entity_mention::{
    mentions_of_memory_bounds, StoredValue, ENTITY_MENTIONS_BY_MEMORY_TABLE, ENTITY_MENTIONS_TABLE,
};
use brain_metadata::{MentionPayload, StepEnd, StepFar, VersionRow};

use super::super::required::{enroll_source, ClaimBindings};
use super::super::*;
use super::{
    AssertionPathEdge, PathAnchor, PathEdge, PathEvidence, WalkCompletion, WalkPath, WalkReport,
    WalkStop,
};
use crate::query::{
    present_alternatives, read_error, AdmittedRow, IdentityType, IncompleteCause, IncompleteReason,
    JoinKind, PhysicalRowPlan, PinnedRowStats, ProjectedRow, PullError, PulledRow, QueryFault,
    QueryStop, ReadFailure, ReadGrant, ReadRequest, RelationOccurrence, RowAccessCatalog,
    RowIdentity, RowOperator, RowPhysicalRange, RowPlan, RowPull, RowSource, RowStep, Scalar,
    ScalarType, ScopedSeek, SeekConstraint, TimeAxis, TimeRange, VersionedRow, Witness, WorkBudget,
};

pub fn execute_paths(
    recall: &ResidentRecallRead<'_>,
    scope: QueryScope,
    slots: &RecallSlots,
    plans: &[RowPlan],
    limits: OperatorBudget,
) -> RecallResult<WalkReport> {
    let started = Instant::now();
    let rows = limits.rows() as usize;
    let cutoff = recall
        .deadline()
        .expires_at()
        .checked_sub(occurrences::DEADLINE_RESERVE)
        .unwrap_or(started);
    let mut budget = match WorkBudget::new(
        rows,
        limits.candidates() as usize,
        limits.bytes() as usize,
        recall.deadline().with_cutoff(cutoff),
    ) {
        Ok(budget) => budget,
        Err(stop) => return limited_walk(stop),
    };
    let read = recall.scoped();
    let publication = PrefixPublication {
        selected: read.record(),
        applied: read.coordinates().applied(),
    };
    let counts = PrefixReader::for_scoped(read).ok();
    let mut catalog = RowAccessCatalog::new(scope, recall.scope(), publication, counts.as_ref())
        .map_err(path_fault)?;
    let mut memory = match budget.reserve(0) {
        Ok(memory) => memory,
        Err(stop) => return limited_walk(stop),
    };
    let mut shapes = Vec::new();
    for plan in plans {
        match PathShape::enroll(plan, slots, &mut catalog, &mut memory, &mut budget) {
            Ok(shape) => shapes.push(shape),
            Err(ReadFailure::Stopped(stop)) => return limited_walk(stop),
            Err(error) => return Err(presentation_fault(error)),
        }
    }
    let report = RefCell::new(WalkReport::default());
    let branch = Cell::new(0);
    let projector = PathRead {
        recall,
        scope,
        catalog: &catalog,
        report: &report,
        shapes: &shapes,
        branch: &branch,
    };
    match present_alternatives(
        plans,
        PinnedRowStats::new(&catalog, publication),
        QueryBudget::new(limits),
        &projector,
        &mut budget,
        |index| branch.set(index),
    ) {
        Ok(()) | Err(ReadFailure::Incomplete(IncompleteCause::Ledger(_))) => {}
        Err(ReadFailure::Stopped(QueryStop::Cancelled)) => {
            return Err(crate::executor::QueryInterrupted::Cancelled.into())
        }
        Err(ReadFailure::Stopped(stop)) => budget.mark_incomplete(IncompleteReason::Stopped(stop)),
        Err(error) => return Err(presentation_fault(error)),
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

fn limited_walk(stop: QueryStop) -> RecallResult<WalkReport> {
    let stop = match stop {
        QueryStop::Cancelled => return Err(crate::executor::QueryInterrupted::Cancelled.into()),
        QueryStop::Deadline => WalkStop::Deadline,
        _ => WalkStop::Rows,
    };
    Ok(WalkReport {
        stop: Some((stop, 1)),
        ..WalkReport::default()
    })
}

fn presentation_fault(error: ReadFailure) -> QueryExecutionError {
    match error {
        ReadFailure::Faulted(fault) => path_fault(fault),
        _ => QueryExecutionError::InvalidRecallPlan,
    }
}

fn path_fault(error: impl std::fmt::Display) -> QueryExecutionError {
    ResidentSpaceRecordsError::SearchIndex(error.to_string()).into()
}

fn read_fault(error: impl Into<brain_metadata::query_access::ScopedReadError>) -> PullError {
    read_error(error.into())
}

struct PathShape {
    anchor: PathAnchor,
    edges: Vec<RelationOccurrence>,
    class_checked: bool,
}

impl PathShape {
    fn enroll(
        plan: &RowPlan,
        slots: &RecallSlots,
        catalog: &mut RowAccessCatalog<'_>,
        memory: &mut crate::query::FrontierReservation,
        budget: &mut WorkBudget,
    ) -> Result<Self, ReadFailure> {
        let mut anchor = None;
        let mut edges = Vec::new();
        let mut class_checked = false;
        memory.grow(std::mem::size_of::<Self>())?;
        let mut visit = |source: &crate::query::ReadSource,
                         seek: Option<&SeekConstraint>,
                         budget: &mut WorkBudget| {
            enroll_source(source, ClaimBindings::Stored, catalog, memory, budget)?;
            match source.name() {
                // protocol-token: the logical edge relation in a path plan.
                "assertion relations" | "path literal claims" => {
                    memory.grow(std::mem::size_of::<RelationOccurrence>())?;
                    edges.push(source.occurrence());
                }
                "entity_classes" => class_checked = true,
                // protocol-token: the logical starting relation in a path plan.
                "entities" => {
                    if let Some(SeekConstraint::Prefix(prefix)) = seek {
                        anchor = prefix.first().and_then(|(_, value)| entity(value));
                    }
                }
                _ => {}
            }
            Ok::<_, ReadFailure>(())
        };
        visit_sources(plan, budget, &mut visit)?;
        let entity = anchor.ok_or(QueryFault::SourceContract)?;
        let operand = slots
            .subjects()
            .iter()
            .position(|operand| match operand.entity() {
                SlotResolution::Resolved(id) => *id == entity,
                SlotResolution::Ambiguous(ids) => ids.contains(&entity),
                SlotResolution::Unknown => false,
            })
            .ok_or(QueryFault::SourceContract)?;
        let ambiguous = matches!(
            slots.subjects()[operand].entity(),
            SlotResolution::Ambiguous(_)
        );
        Ok(Self {
            anchor: PathAnchor {
                entity,
                operand,
                ambiguous,
            },
            edges,
            class_checked,
        })
    }
}

fn visit_sources(
    plan: &RowPlan,
    budget: &mut WorkBudget,
    visit: &mut impl FnMut(
        &crate::query::ReadSource,
        Option<&SeekConstraint>,
        &mut WorkBudget,
    ) -> Result<(), ReadFailure>,
) -> Result<(), ReadFailure> {
    budget.charge(1)?;
    match plan.operator() {
        RowOperator::Scan(source) => visit(source, None, budget)?,
        RowOperator::Seek { source, constraint } => visit(source, Some(constraint), budget)?,
        _ => {}
    }
    for input in plan.inputs() {
        visit_sources(input, budget, visit)?;
    }
    Ok(())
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
    recall: &'a ResidentRecallRead<'pin>,
    scope: QueryScope,
    catalog: &'a RowAccessCatalog<'a>,
    report: &'a RefCell<WalkReport>,
    shapes: &'a [PathShape],
    branch: &'a Cell<usize>,
}

impl PathRead<'_, '_> {
    fn shape(&self) -> &PathShape {
        &self.shapes[self.branch.get()]
    }
}

impl RowSource for PathRead<'_, '_> {
    fn scope(&self) -> QueryScope {
        self.scope
    }

    fn open<'a>(
        &'a self,
        request: ReadRequest<'a, '_>,
        budget: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError> {
        let range = self
            .catalog
            .resolve(request.source(), request.constraint(), request.lookup())
            .ok_or(QueryFault::UncoveredDomain)?;
        let RowPhysicalRange::Key(key) = range else {
            return Ok(Box::new(|budget: &mut WorkBudget| {
                budget.charge(1)?;
                Ok(RowStep::Exhausted)
            }));
        };
        let class = match request.logical_constraint() {
            Some(SeekConstraint::Prefix(bounds))
                if request.source().shape().fields().len() == 2 =>
            {
                bounds.iter().find_map(|(_, value)| match value {
                    Scalar::Unsigned(class) => u32::try_from(*class).ok(),
                    _ => None,
                })
            }
            _ => None,
        };
        let depth = self
            .shape()
            .edges
            .iter()
            .position(|occurrence| *occurrence == request.source().occurrence());
        let mut input: Box<dyn RowPull + 'a> = match key {
            IndexKey::AssertionRelations => self.open_relations(None, request, budget)?,
            IndexKey::AssertionEndpoint {
                end,
                entity,
                predicate,
            } => self.open_relations(Some((end, entity, predicate)), request, budget)?,
            _ => Box::new(ScopedSeek::pull_effective(
                self.recall.scoped(),
                key,
                request.contract(),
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
            )),
        };
        {
            let mut report = self.report.borrow_mut();
            report.reads += 1;
            if let Some(depth) = depth {
                if report.depths.len() <= depth {
                    report.depths.resize_with(depth + 1, Default::default);
                }
                report.depths[depth].states_expanded += 1;
            }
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
            } => self.shape().class_checked,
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
        let depth = self.shape().edges.len();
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
            anchor: self.shape().anchor,
            edges: Vec::new(),
            completion: WalkCompletion::Complete,
            score: 1.0,
        };
        let mut from = self.shape().anchor.entity;
        let mut last_source = None;
        let mut groups = witnesses.chunk_by(|left, right| {
            left.row() == right.row() && left.occurrence() == right.occurrence()
        });
        for group in &mut groups {
            let version = group[0].row();
            let (stored, predicate, subject, object, support) = match version.kind {
                IdentityType::Relation => {
                    let id = RelationId::from_bytes(version.id);
                    let read = self.recall.scoped();
                    let relation = read
                        .relation(id, &mut ReadGrant::new(budget)?)
                        .map_err(read_error)?
                        .ok_or(QueryFault::InvalidVersion)?;
                    let (from, to) = relation
                        .entity_endpoints()
                        .ok_or(QueryFault::SourceContract)?;
                    let label = relation.open_label().ok_or(QueryFault::SourceContract)?;
                    let predicate = label.predicate.ok_or(QueryFault::SourceContract)?;
                    let source = group[0].source().ok_or(QueryFault::InvalidVersion)?;
                    let packed =
                        self.relation_time(id, MemoryId::from_be_bytes(source.id), budget)?;
                    let time = packed.projected().map_err(|_| QueryFault::SourceContract)?;
                    let edge = PathEvidence::Relation(Box::new(AssertionPathEdge {
                        id,
                        from_role: label.source_role.ok_or(QueryFault::SourceContract)?,
                        to_role: label.role.ok_or(QueryFault::SourceContract)?,
                        time,
                    }));
                    (
                        edge,
                        predicate,
                        from,
                        StepFar::Entity(to),
                        f64::from(relation.confidence),
                    )
                }
                IdentityType::Claim => {
                    let id = StatementId::from_bytes(version.id);
                    let claim = super::super::statements::reopen_proof_claim(
                        self.recall.scoped(),
                        version,
                        None,
                        &mut ReadGrant::new(budget)?,
                    )?;
                    let subject = claim
                        .subject()
                        .as_entity()
                        .ok_or(QueryFault::SourceContract)?;
                    let far = match claim.object() {
                        StatementObject::Entity(entity) => StepFar::Entity(*entity),
                        StatementObject::Value(value) => StepFar::Value(StoredValue::of(value)),
                        _ => return Err(QueryFault::SourceContract.into()),
                    };
                    let support = f64::from(claim.evidence().count().max(1));
                    let score = f64::from(claim.row().confidence.clamp(0.0, 1.0)) * support
                        / (support + 1.0);
                    (
                        PathEvidence::Claim(id),
                        PredicateId::from(claim.row().predicate_id),
                        subject,
                        far,
                        score,
                    )
                }
                _ => return Err(QueryFault::InvalidVersion.into()),
            };
            let (end, to) = if from == subject {
                (StepEnd::Subject, object)
            } else if object == StepFar::Entity(from) {
                (StepEnd::Object, StepFar::Entity(subject))
            } else {
                return Err(QueryFault::SourceContract.into());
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
                let before = self.presentation_spelling(from, before, budget)?;
                let after = self.presentation_spelling(from, after, budget)?;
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
                row: stored,
                predicate,
                end,
                from,
                to,
                evidence,
                proof: group.to_vec(),
                truncated: omitted || refused,
            });
            path.score *= support;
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
    fn open_relations<'a>(
        &'a self,
        endpoint: Option<(AssertionEdgeEnd, EntityId, Option<PredicateId>)>,
        request: ReadRequest<'a, '_>,
        budget: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError> {
        budget.charge(1)?;
        let read = self.recall.scoped();
        let contract = request.contract();
        let occurrence = request.source().occurrence();
        let mut candidates = seek_assertion_edges(
            read.transaction(),
            read.scope(),
            endpoint.map(|(end, entity, predicate)| {
                AssertionEdgeSeek::new(
                    end,
                    entity,
                    predicate.map_or(
                        AssertionEdgePrefix::Endpoint,
                        AssertionEdgePrefix::Predicate,
                    ),
                )
            }),
        )
        .map_err(read_error)?;
        Ok(Box::new(move |budget: &mut WorkBudget| {
            loop {
                budget.charge(1)?;
                let Some(id) = candidates.next().transpose().map_err(read_fault)? else {
                    return Ok(RowStep::Exhausted);
                };
                budget.candidate()?;
                let Some(record) = read
                    .relation(id, &mut ReadGrant::new(budget)?)
                    .map_err(read_error)?
                else {
                    continue;
                };
                if !matches!(
                    record.polarity(),
                    brain_core::nodes::assertion::Polarity::Affirmed
                ) || !matches!(
                    record.modality(),
                    brain_core::nodes::assertion::Modality::Actual
                        | brain_core::nodes::assertion::Modality::Habitual
                ) {
                    continue;
                }
                let Some((from, to)) = record.entity_endpoints() else {
                    continue;
                };
                let Some(label) = record.open_label() else {
                    continue;
                };
                let Some(predicate) = label.predicate.filter(|_| label.source_role.is_some())
                else {
                    continue;
                };
                if endpoint.is_some_and(|(end, entity, expected)| {
                    let actual = match end {
                        AssertionEdgeEnd::From => from,
                        AssertionEdgeEnd::To => to,
                    };
                    entity != actual || expected.is_some_and(|expected| predicate != expected)
                }) {
                    continue;
                }
                // Assertion edges have one originating memory, which must be admitted at this pin.
                let Some(&source) = record.evidence_inline.first() else {
                    continue;
                };
                let memory = MemoryId::from_be_bytes(source);
                let Some(source) = read
                    .admitted_source_version(memory, &mut ReadGrant::new(budget)?)
                    .map_err(read_error)?
                else {
                    continue;
                };
                let Some(identity) = read
                    .visible_version(VersionRow::Relation(id), &mut ReadGrant::new(budget)?)
                    .map_err(read_error)?
                else {
                    continue;
                };
                let version = VersionedRow {
                    scope: self.scope,
                    kind: IdentityType::Relation,
                    id: id.to_bytes(),
                    recorded_from: identity.recorded_from(),
                };
                let packed = self.relation_time(id, memory, budget)?;
                let time = packed.projected().map_err(|_| QueryFault::SourceContract)?;
                let source = VersionedRow {
                    scope: self.scope,
                    kind: IdentityType::Memory,
                    id: memory.to_be_bytes(),
                    recorded_from: source.recorded_from(),
                };
                let span = packed.citation().map_err(|_| QueryFault::SourceContract)?;
                let mut row = ProjectedRow::new(contract, budget)?;
                row.push(&Scalar::Identity(IdentityType::Relation, version.id))?;
                row.push(&entity_value(from))?;
                row.push(&entity_value(to))?;
                row.push(&Scalar::Unsigned(u64::from(predicate.raw())))?;
                row.text(&label.text)?;
                row.push(&Scalar::Null(ScalarType::Text))?;
                row.push(&as_event_interval(time))?;
                row.witness(
                    Witness::new(occurrence, version, source, span).map_err(QueryFault::from)?,
                    budget,
                )?;
                return row.finish(RowIdentity::Stored(version)).map(RowStep::Row);
            }
        }))
    }

    fn relation_time(
        &self,
        id: RelationId,
        source: MemoryId,
        budget: &mut WorkBudget,
    ) -> Result<brain_metadata::EventPostingTime, PullError> {
        budget.charge(1)?;
        brain_metadata::AssertionProjection::Relation(id)
            .time_for_source(self.recall.transaction(), source, |_| true)
            .map_err(|error| read_error(Box::new(error).into()))?
            .map(|(_, time)| time)
            .ok_or_else(|| QueryFault::InvalidVersion.into())
    }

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
        let interval = header.occurred().and_then(|time| {
            let start = time.start_after_epoch()?;
            let end = time.end_unix_nanos().map(u64::try_from).transpose().ok()?;
            TimeRange::new(TimeAxis::Event, Some(start), end).ok()
        });
        row.push(&interval.map_or(
            Scalar::Null(ScalarType::Interval(TimeAxis::Event)),
            Scalar::Interval,
        ))?;
        let occurrence = row.contract().occurrences()[0];
        let samples = &claim.evidence().sample()[..claim
            .evidence()
            .sample()
            .len()
            .min(brain_metadata::STEP_EVIDENCE)];
        if samples.is_empty() {
            row.witness(Witness::stored(occurrence, version), budget)?;
        }
        for &id in samples {
            let source = self
                .recall
                .scoped()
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

    fn presentation_spelling(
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

fn as_event_interval(time: ProjectedAssertionTime) -> Scalar {
    let unknown = Scalar::Null(ScalarType::Interval(TimeAxis::Event));
    let ProjectedAssertionTime::Stated {
        axis: AssertionTimeAxis::Occurred,
        bounds,
        ..
    } = time
    else {
        return unknown;
    };
    let endpoint = |bound| match bound {
        AssertionTimeBound::Known(TimePoint::Instant(value)) => u64::try_from(value).ok().map(Some),
        AssertionTimeBound::Open => Some(None),
        _ => None,
    };
    endpoint(bounds.start())
        .zip(endpoint(bounds.end()))
        .and_then(|(start, end)| TimeRange::new(TimeAxis::Event, start, end).ok())
        .map_or(unknown, Scalar::Interval)
}
