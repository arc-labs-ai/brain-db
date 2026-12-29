//! Required row reads over an admitted records pin.

use std::mem::size_of;

use brain_core::{
    nodes::{AssertionTimeAxis, AssertionTimeBound, ProjectedAssertionTime},
    time::TimePoint,
    EntityId, PredicateId, StatementId,
};
#[cfg(test)]
use brain_core::{StatementObject, StatementValue};
use brain_metadata::query_access::{ClaimEnd, ScopedRead, ScopedReadError, VisibleClaim};
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::space_stats::{PrefixPublication, PrefixReader};
use brain_metadata::tables::entity_class::CLASSES_BY_ENTITY_TABLE;
use brain_metadata::{AssertionProjection, OverlayVisibility, RecordedSelection, VersionRow};
use redb::ReadableTable;

use crate::executor::recall_trace::{trace_required_read, trace_required_seek};
use crate::plan::recall::{
    BindingOutcome, BindingStop, BindingUnavailable, BoundRecall, RequiredIntent, SlotStop,
    ASSERTION_RELATIONS, PATH_LITERAL_CLAIMS,
};
use crate::query::{
    execute_required_rows, lower_required_rows, read_error, refuse_required_rows, AdmittedRow,
    BranchId, Field, IdentityType, IncompleteCause, NullOrder, PinnedRowStats, PullError,
    PulledRow, QueryFault, QueryScope, QueryStop, ReadDeclaration, ReadDomain, ReadFailure,
    ReadGrant, ReadOutcome, ReadSource, RequiredBranch, RequiredRowSource, RowAccessCatalog,
    RowAccessKey, RowConsumption, RowOperator, RowPlan, RowStatistics, Scalar, ScalarType,
    ScopedCandidate, ScopedProjection, ScopedRowSource, SeekConstraint, SortDirection, SortKey,
    TimeAxis, TimeRange, WorkBudget,
};

use super::ResidentRecallRead;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RequiredCoverage {
    Covered,
    PendingOverlay,
    Unsettled,
    Uncovered,
    HistoryUnavailable,
}

impl RequiredCoverage {
    fn check(self) -> Result<(), ReadFailure> {
        let cause = match self {
            Self::Covered => return Ok(()),
            Self::PendingOverlay => IncompleteCause::PendingOverlay,
            Self::Unsettled => IncompleteCause::Unsettled,
            Self::Uncovered => IncompleteCause::UncoveredDomain,
            Self::HistoryUnavailable => return Err(ReadFailure::HistoryUnavailable),
        };
        Err(ReadFailure::Incomplete(cause))
    }
}

impl ResidentRecallRead<'_> {
    /// Run a checked binding on this pin before opening any discovery lane.
    pub fn execute_bound_recall(
        &self,
        scope: QueryScope,
        bound: &BoundRecall,
        coverage: RequiredCoverage,
        budget: &mut WorkBudget,
        consume: impl FnMut(BranchId, PulledRow, &mut WorkBudget) -> Result<RowConsumption, ReadFailure>,
    ) -> ReadOutcome {
        let refusal = match bound.outcome() {
            BindingOutcome::Bound(intent) => {
                if intent.alternatives()[0].contract().scope() != scope {
                    return refuse(
                        intent,
                        self.scoped(),
                        budget,
                        QueryFault::ScopeMismatch.into(),
                    );
                }
                if bound.record_as_of() != self.record_cutoff() {
                    return refuse(
                        intent,
                        self.scoped(),
                        budget,
                        ReadFailure::HistoryUnavailable,
                    );
                }
                return self.execute_required_claims(intent, coverage, budget, consume);
            }
            other => binding_refusal(other).expect("only a bound intent can execute"),
        };
        let read = self.scoped();
        let declaration = ReadDeclaration::new(ReadDomain::scoped(scope, read), Box::new([]));
        let outcome = refuse_required_rows(declaration, budget, refusal);
        trace_required_read(&outcome, budget);
        outcome
    }

    /// Execute any covered row family under this resident admission.
    pub fn execute_required_read<S: RequiredRowSource>(
        &self,
        intent: &RequiredIntent,
        catalog: &dyn RowStatistics,
        coverage: RequiredCoverage,
        budget: &mut WorkBudget,
        admit: impl FnOnce(&mut WorkBudget) -> Result<S, ReadFailure>,
        consume: impl FnMut(BranchId, PulledRow, &mut WorkBudget) -> Result<RowConsumption, ReadFailure>,
    ) -> ReadOutcome {
        self.execute_declared_required_read(
            intent,
            declare(intent, self.scoped()),
            catalog,
            coverage,
            budget,
            admit,
            consume,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn execute_declared_required_read<S: RequiredRowSource>(
        &self,
        intent: &RequiredIntent,
        declaration: ReadDeclaration,
        catalog: &dyn RowStatistics,
        coverage: RequiredCoverage,
        budget: &mut WorkBudget,
        admit: impl FnOnce(&mut WorkBudget) -> Result<S, ReadFailure>,
        consume: impl FnMut(BranchId, PulledRow, &mut WorkBudget) -> Result<RowConsumption, ReadFailure>,
    ) -> ReadOutcome {
        let read = self.scoped();
        let scope = intent.alternatives()[0].contract().scope();
        let coordinates = read.coordinates();
        let publication = PrefixPublication {
            selected: coordinates.record(),
            applied: coordinates.applied(),
        };
        let stats = PinnedRowStats::new(catalog, publication);
        let outcome = execute_required_rows(
            declaration,
            budget,
            |budget| {
                if self.scope() != read.scope()
                    || read.scope().space() != scope.identity().space()
                    || read
                        .generation()
                        .is_some_and(|owner| owner != scope.identity())
                    || catalog.scope() != scope
                {
                    return Err(QueryFault::ScopeMismatch.into());
                }
                if coordinates.overlay() == OverlayVisibility::IncludePending
                    && self.has_required_overlay()
                {
                    RequiredCoverage::PendingOverlay.check()?;
                }
                coverage.check()?;
                admit(budget)
            },
            |branch, budget| {
                lower_required_rows(&intent.alternatives()[branch.0 as usize], stats, budget)
            },
            consume,
        );
        trace_required_read(&outcome, budget);
        outcome
    }

    /// Execute bound claim and entity occurrences without a discovery provider.
    pub fn execute_required_claims(
        &self,
        intent: &RequiredIntent,
        coverage: RequiredCoverage,
        budget: &mut WorkBudget,
        consume: impl FnMut(BranchId, PulledRow, &mut WorkBudget) -> Result<RowConsumption, ReadFailure>,
    ) -> ReadOutcome {
        self.execute_declared_required_claims(
            intent,
            declare(intent, self.scoped()),
            coverage,
            budget,
            consume,
        )
    }

    /// Run the proof projector's enrolled declaration through the same exact root.
    pub fn execute_declared_required_claims(
        &self,
        intent: &RequiredIntent,
        declaration: ReadDeclaration,
        coverage: RequiredCoverage,
        budget: &mut WorkBudget,
        consume: impl FnMut(BranchId, PulledRow, &mut WorkBudget) -> Result<RowConsumption, ReadFailure>,
    ) -> ReadOutcome {
        let read = self.scoped();
        let scope = intent.alternatives()[0].contract().scope();
        let coordinates = read.coordinates();
        let refuse = |declaration, budget: &mut WorkBudget, failure| {
            let outcome = refuse_required_rows(declaration, budget, failure);
            trace_required_read(&outcome, budget);
            outcome
        };
        if declaration.domain() != ReadDomain::scoped(scope, read) {
            return refuse(declaration, budget, QueryFault::ScopeMismatch.into());
        }
        let mut prepare = || -> Result<_, ReadFailure> {
            if coordinates.overlay() == OverlayVisibility::IncludePending
                && self.has_required_overlay()
            {
                RequiredCoverage::PendingOverlay.check()?;
            }
            coverage.check()?;
            budget.charge(1)?;
            let catalog_memory = budget.reserve(size_of::<RowAccessCatalog<'_>>())?;
            let publication = PrefixPublication {
                selected: coordinates.record(),
                applied: coordinates.applied(),
            };
            Ok((
                catalog_memory,
                publication,
                PrefixReader::for_scoped(read).ok(),
            ))
        };
        let (mut catalog_memory, publication, counts) = match prepare() {
            Ok(result) => result,
            Err(failure) => return refuse(declaration, budget, failure),
        };
        let mut catalog =
            match RowAccessCatalog::new(scope, read.scope(), publication, counts.as_ref()) {
                Ok(catalog) => catalog,
                Err(error) => {
                    return refuse(declaration, budget, QueryFault::Lowering(error).into())
                }
            };
        let current = matches!(coordinates.recorded(), RecordedSelection::Current(_));
        for branch in intent.alternatives() {
            if let Err(failure) = enroll(branch, current, &mut catalog, &mut catalog_memory, budget)
            {
                return refuse(declaration, budget, failure);
            }
        }
        self.execute_declared_required_read(
            intent,
            declaration,
            &catalog,
            coverage,
            budget,
            |_| {
                Ok(ScopedRowSource::checked(
                    scope,
                    read,
                    &catalog,
                    |candidate, output, budget| project(read, candidate, output, budget),
                    &trace_required_seek,
                )?)
            },
            consume,
        )
    }
}

pub fn binding_refusal(outcome: &BindingOutcome) -> Option<ReadFailure> {
    Some(match outcome {
        BindingOutcome::Bound(_) => return None,
        BindingOutcome::RankedDiscovery => ReadFailure::Unbound,
        BindingOutcome::Ambiguous(_) => ReadFailure::Ambiguous,
        BindingOutcome::Unavailable(BindingUnavailable::HistoricalVocabulary) => {
            ReadFailure::HistoryUnavailable
        }
        BindingOutcome::Unavailable(BindingUnavailable::Inventory) => QueryFault::SourceRead.into(),
        BindingOutcome::Stopped(
            BindingStop::Plan(SlotStop::Deadline)
            | BindingStop::Slot {
                reason: SlotStop::Deadline,
                ..
            },
        ) => QueryStop::Deadline.into(),
        BindingOutcome::Stopped(_) => QueryStop::Work.into(),
    })
}

fn declare(intent: &RequiredIntent, read: &ScopedRead<'_>) -> ReadDeclaration {
    let scope = intent.alternatives()[0].contract().scope();
    let branches = intent
        .answer_requirements()
        .branches()
        .iter()
        .map(|branch| {
            let mut occurrences: Box<[_]> = branch
                .occurrences()
                .iter()
                .map(|item| item.occurrence())
                .collect();
            occurrences.sort_unstable();
            RequiredBranch::new(branch.id(), occurrences)
        })
        .collect();
    ReadDeclaration::new(ReadDomain::scoped(scope, read), branches)
}

fn refuse(
    intent: &RequiredIntent,
    read: &ScopedRead<'_>,
    budget: &mut WorkBudget,
    failure: ReadFailure,
) -> ReadOutcome {
    let outcome = refuse_required_rows(declare(intent, read), budget, failure);
    trace_required_read(&outcome, budget);
    outcome
}

fn enroll(
    plan: &RowPlan,
    current: bool,
    catalog: &mut RowAccessCatalog<'_>,
    memory: &mut crate::query::FrontierReservation,
    budget: &mut WorkBudget,
) -> Result<(), ReadFailure> {
    budget.charge(1)?;
    let source = match plan.operator() {
        RowOperator::Scan(source) | RowOperator::Seek { source, .. } => Some(source),
        _ => None,
    };
    if let Some(source) = source {
        if source.name() == "entity_classes" && !current {
            return Err(ReadFailure::HistoryUnavailable);
        }
        enroll_source(source, ClaimBindings::Canonical, catalog, memory, budget)?;
    }
    for input in plan.inputs() {
        enroll(input, current, catalog, memory, budget)?;
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ClaimBindings {
    Canonical,
    Stored,
}

pub fn enroll_source(
    source: &ReadSource,
    bindings: ClaimBindings,
    catalog: &mut RowAccessCatalog<'_>,
    memory: &mut crate::query::FrontierReservation,
    budget: &mut WorkBudget,
) -> Result<(), ReadFailure> {
    let fields = source.shape().fields();
    match (source.name(), fields.len()) {
        ("claims", 7..) => {
            budget.charge(fields.len())?;
            if !checked_claim_fields(source, fields) {
                return Err(QueryFault::SourceContract.into());
            }
        }
        ("claims", _) => return Err(QueryFault::SourceContract.into()),
        (ASSERTION_RELATIONS | PATH_LITERAL_CLAIMS, 7) => {}
        ("claim cell", 3) | ("entities", 1) | ("entity_classes", 2) => {}
        _ => return Ok(()),
    }
    budget.charge(1)?;
    memory.grow(size_of::<ReadSource>() + std::mem::size_of_val(source.order()))?;
    catalog.enroll_logical_source(source);
    let mut add = |name, order: Vec<SortKey>, key| {
        budget.charge(1)?;
        memory.grow(
            size_of::<ReadSource>()
                + size_of::<RowAccessKey>()
                + std::mem::size_of_val(order.as_slice()),
        )?;
        let access = ReadSource::new(name, source.occurrence(), source.shape().clone(), order)
            .map_err(QueryFault::Lowering)?;
        catalog.enroll(access, key).map_err(QueryFault::Lowering)?;
        Ok::<_, ReadFailure>(())
    };
    let order = |position: usize| SortKey {
        var: fields[position].var(),
        direction: SortDirection::Ascending,
        nulls: NullOrder::Last,
    };
    match (source.name(), fields.len()) {
        ("claims", 7..) => {
            add("claims", Vec::new(), RowAccessKey::Claims)?;
            match bindings {
                ClaimBindings::Canonical => {
                    add(
                        "claim versions",
                        vec![order(0)],
                        RowAccessKey::Claim(fields[0].var()),
                    )?;
                    add(
                        "claims by predicate",
                        vec![order(3)],
                        RowAccessKey::Predicate(fields[3].var()),
                    )?;
                }
                ClaimBindings::Stored => {
                    for (end, endpoint, name) in [
                        (ClaimEnd::Subject, 1, "claims by subject"),
                        (ClaimEnd::Object, 2, "claims by object"),
                    ] {
                        add(
                            name,
                            vec![order(endpoint)],
                            RowAccessKey::RawEndpoint {
                                end,
                                entity: fields[endpoint].var(),
                                predicate: None,
                            },
                        )?;
                    }
                }
            }
            Ok(())
        }
        (ASSERTION_RELATIONS, 7) => {
            use brain_metadata::relation::AssertionEdgeEnd;
            add(
                "assertion relations",
                Vec::new(),
                RowAccessKey::AssertionRelations,
            )?;
            for (end, endpoint, name, typed) in [
                (
                    AssertionEdgeEnd::From,
                    1,
                    "assertion relations by source role",
                    "assertion relations by source role and predicate",
                ),
                (
                    AssertionEdgeEnd::To,
                    2,
                    "assertion relations by target role",
                    "assertion relations by target role and predicate",
                ),
            ] {
                add(
                    name,
                    vec![order(endpoint)],
                    RowAccessKey::AssertionEndpoint {
                        end,
                        entity: fields[endpoint].var(),
                        predicate: None,
                    },
                )?;
                add(
                    typed,
                    vec![order(endpoint), order(3)],
                    RowAccessKey::AssertionEndpoint {
                        end,
                        entity: fields[endpoint].var(),
                        predicate: Some(fields[3].var()),
                    },
                )?;
            }
            Ok(())
        }
        (PATH_LITERAL_CLAIMS, 7) => {
            add("path literal claims", Vec::new(), RowAccessKey::Claims)?;
            add(
                "path literal claims by subject",
                vec![order(1)],
                RowAccessKey::RawEndpoint {
                    end: ClaimEnd::Subject,
                    entity: fields[1].var(),
                    predicate: None,
                },
            )
        }
        ("claim cell", 3) => add("claim cell scan", Vec::new(), RowAccessKey::Claims),
        ("entities", 1) => {
            add(
                "entities",
                source.order().to_vec(),
                RowAccessKey::Entity(fields[0].var()),
            )?;
            add("entity scan", Vec::new(), RowAccessKey::Entities)
        }
        ("entity_classes", 2) => {
            add("class membership scan", Vec::new(), RowAccessKey::Entities)?;
            add(
                "entity in class",
                vec![order(1), order(0)],
                RowAccessKey::EntityInClass {
                    class: fields[1].var(),
                    entity: fields[0].var(),
                },
            )
        }
        _ => Ok(()),
    }
}

fn checked_claim_fields(source: &ReadSource, fields: &[Field]) -> bool {
    let [claim, subject, object, predicate, label, literal, event, rest @ ..] = fields else {
        return false;
    };
    let entity = ScalarType::Identity(IdentityType::Entity);
    claim.scalar_type() == ScalarType::Identity(IdentityType::Claim)
        && subject.scalar_type() == entity
        && object.scalar_type() == entity
        && predicate.scalar_type() == ScalarType::Unsigned
        && label.scalar_type() == ScalarType::Text
        && ScopedProjection::supports_claim_literal(literal.scalar_type())
        && matches!(
            event.scalar_type(),
            ScalarType::Time(TimeAxis::Event) | ScalarType::Interval(TimeAxis::Event)
        )
        && rest.iter().all(|field| {
            field.occurrence() == Some(source.occurrence())
                && matches!(
                    field.scalar_type(),
                    ScalarType::Time(TimeAxis::Record) | ScalarType::Interval(TimeAxis::Valid)
                )
                || field.scalar_type() == ScalarType::Bool
                    && !field.nullable()
                    && field.occurrence().is_none()
        })
}

fn project(
    read: &ScopedRead<'_>,
    candidate: ScopedCandidate<'_>,
    output: &mut ScopedProjection<'_, '_>,
    budget: &mut WorkBudget,
) -> Result<bool, PullError> {
    match (candidate.source().shape().fields(), candidate.row()) {
        ([_, _, _, _, _, _, time @ ..], AdmittedRow::Claim(claim)) if !time.is_empty() => {
            project_claim(read, claim, Some(time), output, budget)
        }
        ([_, _, _], AdmittedRow::Claim(claim)) => project_claim(read, claim, None, output, budget),
        ([_], AdmittedRow::Entity(entity)) => {
            output.push(&entity_value(entity.canonical().key().id()))?;
            Ok(true)
        }
        ([_, class], AdmittedRow::Entity(entity)) => {
            let Some(SeekConstraint::Prefix(fixed)) = candidate.constraint() else {
                return Err(QueryFault::UncoveredDomain.into());
            };
            let class = class.var();
            let Some((_, Scalar::Unsigned(kind))) = fixed.iter().find(|(var, _)| *var == class)
            else {
                return Err(QueryFault::UncoveredDomain.into());
            };
            let Ok(kind) = u32::try_from(*kind) else {
                return Ok(false);
            };
            let entity_id = entity.canonical().key().id();
            if entity.row().entity_type().raw() != kind {
                budget.charge(1)?;
                let table = read
                    .transaction()
                    .open_table(CLASSES_BY_ENTITY_TABLE)
                    .map_err(|error| read_error(ScopedReadError::from(error)))?;
                let scope = read.scope();
                if table
                    .get((
                        scope.namespace_id,
                        scope.space_id_bytes,
                        entity_id.to_bytes(),
                        kind,
                    ))
                    .map_err(|error| read_error(ScopedReadError::from(error)))?
                    .is_none()
                {
                    return Ok(false);
                }
            }
            output.push(&entity_value(entity_id))?;
            output.push(&Scalar::Unsigned(u64::from(kind)))?;
            Ok(true)
        }
        _ => Err(QueryFault::UncoveredDomain.into()),
    }
}

fn project_claim(
    read: &ScopedRead<'_>,
    claim: &VisibleClaim,
    time: Option<&[Field]>,
    output: &mut ScopedProjection<'_, '_>,
    budget: &mut WorkBudget,
) -> Result<bool, PullError> {
    let Some(subject) = canonical(read, claim.subject().as_entity(), budget)? else {
        return Ok(false);
    };
    let VersionRow::Statement(statement) = claim.id().row() else {
        return Err(QueryFault::InvalidVersion.into());
    };
    output.push(&Scalar::Identity(IdentityType::Claim, statement.to_bytes()))?;
    output.push(&entity_value(subject))?;
    if time.is_some() {
        let object = canonical(read, claim.object().as_entity(), budget)?;
        // An entity endpoint without admission cannot act as a literal or unknown endpoint.
        if claim.object().as_entity().is_some() && object.is_none() {
            return Ok(false);
        }
        output.push(&object.map_or(
            Scalar::Null(ScalarType::Identity(IdentityType::Entity)),
            entity_value,
        ))?;
        output.push(&Scalar::Unsigned(u64::from(claim.row().predicate_id)))?;
    }
    budget.charge(1)?;
    let label = predicate_get(
        read.transaction(),
        PredicateId::from(claim.row().predicate_id),
    )
    .map_err(QueryFault::Predicate)?
    .ok_or(QueryFault::UncoveredDomain)?;
    if let Some(time) = time {
        output.text(&label.name)?;
        output.claim_literal(claim.object())?;
        for field in time {
            budget.charge(1)?;
            let value = match field.scalar_type() {
                ScalarType::Time(TimeAxis::Event) => claim
                    .row()
                    .event_at_unix_nanos
                    .map_or(Scalar::Null(ScalarType::Time(TimeAxis::Event)), |at| {
                        Scalar::Time(TimeAxis::Event, at)
                    }),
                ScalarType::Interval(TimeAxis::Event) => {
                    claim_event_interval(read, statement, claim, budget)?
                }
                ScalarType::Bool => {
                    use brain_metadata::statement::resolve::{
                        modality_from_byte, polarity_from_byte,
                    };
                    let polarity = polarity_from_byte(claim.row().polarity)
                        .ok_or(QueryFault::SourceContract)?;
                    let modality = modality_from_byte(claim.row().modality)
                        .ok_or(QueryFault::SourceContract)?;
                    Scalar::Bool(polarity == brain_core::Polarity::Affirmed && modality.is_actual())
                }
                ScalarType::Time(TimeAxis::Record) => {
                    Scalar::Time(TimeAxis::Record, claim.id().recorded_from().recorded_at())
                }
                ScalarType::Interval(TimeAxis::Valid) => {
                    let validity = claim.row().validity_interval();
                    let range = if validity.is_empty() {
                        TimeRange::empty(TimeAxis::Valid)
                    } else {
                        TimeRange::new(TimeAxis::Valid, validity.from(), validity.to())?
                    };
                    Scalar::Interval(range)
                }
                _ => return Err(QueryFault::SourceContract.into()),
            };
            output.push(&value)?;
        }
    } else {
        let _label = budget.reserve(
            label
                .namespace
                .len()
                .saturating_add(label.name.len())
                .saturating_add(1),
        )?;
        output.text(&label.canonical())?;
    }
    Ok(true)
}

/// Preserve a cited interval's half-open endpoints on the instant axis.
pub fn as_event_interval(time: ProjectedAssertionTime) -> Scalar {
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

/// Why a claim's cited event interval could not be read.
#[derive(Debug)]
pub enum CitedTimeFault {
    Assertion(brain_metadata::AssertionTableError),
    Projection(brain_metadata::SpaceDerivationError),
}

/// The event interval `claim` carries: the occurred interval stated by the
/// first of its sampled citing sources whose assertion states one; unknown
/// when a citing assertion states a time but no occurred interval; else the
/// claim's authored event instant as a one-nanosecond interval. Every reader
/// of a claim's event interval, row and witness alike, reads it here.
pub fn cited_event_interval<E>(
    read: &ScopedRead<'_>,
    id: StatementId,
    claim: &VisibleClaim,
    mut charge: impl FnMut() -> Result<(), E>,
    fault: impl Fn(CitedTimeFault) -> E,
) -> Result<Scalar, E> {
    let unknown = Scalar::Null(ScalarType::Interval(TimeAxis::Event));
    let mut projected = false;
    for &source in claim.evidence().sample() {
        charge()?;
        let time = AssertionProjection::Statement(id)
            .time_for_source(read.transaction(), source, |_| true)
            .map_err(|error| fault(CitedTimeFault::Assertion(error)))?;
        if let Some((_, time)) = time {
            projected = true;
            let interval = as_event_interval(
                time.projected()
                    .map_err(|error| fault(CitedTimeFault::Projection(error)))?,
            );
            if interval != unknown {
                return Ok(interval);
            }
        }
    }
    if projected {
        return Ok(unknown);
    }
    let interval = claim
        .row()
        .event_at_unix_nanos
        .and_then(|start| TimeRange::new(TimeAxis::Event, Some(start), start.checked_add(1)).ok());
    Ok(interval.map_or(unknown, Scalar::Interval))
}

/// [`cited_event_interval`] charged to a row read's work budget.
pub fn claim_event_interval(
    read: &ScopedRead<'_>,
    id: StatementId,
    claim: &VisibleClaim,
    budget: &mut WorkBudget,
) -> Result<Scalar, PullError> {
    cited_event_interval(
        read,
        id,
        claim,
        || budget.charge(1).map_err(PullError::from),
        |fault| match fault {
            CitedTimeFault::Assertion(error) => read_error(Box::new(error).into()),
            CitedTimeFault::Projection(_) => QueryFault::SourceContract.into(),
        },
    )
}

fn canonical(
    read: &ScopedRead<'_>,
    entity: Option<EntityId>,
    budget: &mut WorkBudget,
) -> Result<Option<EntityId>, PullError> {
    let Some(entity) = entity else {
        return Ok(None);
    };
    Ok(read
        .canonical_entity(entity, &mut ReadGrant::new(budget)?)
        .map_err(read_error)?
        .map(|entity| entity.canonical().key().id()))
}

fn entity_value(entity: EntityId) -> Scalar {
    Scalar::Identity(IdentityType::Entity, entity.to_bytes())
}

#[cfg(test)]
#[path = "resident_exact_recall_required_tests.rs"]
mod tests;
