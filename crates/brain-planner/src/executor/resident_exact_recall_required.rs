//! Required row reads over an admitted records pin.

use std::mem::size_of;

use brain_core::{EntityId, PredicateId, StatementObject, StatementValue};
use brain_metadata::query_access::{ClaimEnd, ScopedRead, ScopedReadError, VisibleClaim};
use brain_metadata::schema::predicate::predicate_get;
use brain_metadata::space_stats::{PrefixPublication, PrefixReader};
use brain_metadata::tables::entity_class::CLASSES_BY_ENTITY_TABLE;
use brain_metadata::{OverlayVisibility, RecordedSelection, VersionRow};
use redb::ReadableTable;

use crate::executor::recall_trace::{trace_required_read, trace_required_seek};
use crate::plan::recall::{
    BindingOutcome, BindingStop, BindingUnavailable, BoundRecall, RequiredIntent, SlotStop,
};
use crate::query::{
    execute_required_rows, lower_required_rows, read_error, refuse_required_rows, AdmittedRow,
    BranchId, IdentityType, IncompleteCause, NullOrder, PinnedRowStats, PullError, PulledRow,
    QueryFault, QueryScope, QueryStop, ReadDeclaration, ReadDomain, ReadFailure, ReadGrant,
    ReadOutcome, ReadSource, RequiredBranch, RequiredRowSource, RowAccessCatalog, RowAccessKey,
    RowConsumption, RowOperator, RowPlan, RowStatistics, Scalar, ScalarType, ScopedCandidate,
    ScopedProjection, ScopedRowSource, SeekConstraint, SortDirection, SortKey, TimeAxis,
    WorkBudget,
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
        let read = self.scoped();
        let refusal = match bound.outcome() {
            BindingOutcome::Bound(intent)
                if intent.alternatives()[0].contract().scope() != scope =>
            {
                QueryFault::ScopeMismatch.into()
            }
            BindingOutcome::Bound(intent) if bound.record_as_of() != self.record_cutoff() => {
                return refuse(intent, read, budget, ReadFailure::HistoryUnavailable)
            }
            BindingOutcome::Bound(intent) => {
                return self.execute_required_claims(intent, coverage, budget, consume)
            }
            BindingOutcome::RankedDiscovery => ReadFailure::Unbound,
            BindingOutcome::Ambiguous(_) => ReadFailure::Ambiguous,
            BindingOutcome::Unavailable(BindingUnavailable::HistoricalVocabulary) => {
                ReadFailure::HistoryUnavailable
            }
            BindingOutcome::Unavailable(BindingUnavailable::Inventory) => {
                QueryFault::SourceRead.into()
            }
            BindingOutcome::Stopped(
                BindingStop::Plan(SlotStop::Deadline)
                | BindingStop::Slot {
                    reason: SlotStop::Deadline,
                    ..
                },
            ) => QueryStop::Deadline.into(),
            BindingOutcome::Stopped(_) => QueryStop::Work.into(),
        };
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
        let read = self.scoped();
        let declaration = declare(intent, read);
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
        let read = self.scoped();
        let scope = intent.alternatives()[0].contract().scope();
        let coordinates = read.coordinates();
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
            Err(failure) => return refuse(intent, read, budget, failure),
        };
        let mut catalog =
            match RowAccessCatalog::new(scope, read.scope(), publication, counts.as_ref()) {
                Ok(catalog) => catalog,
                Err(error) => {
                    return refuse(intent, read, budget, QueryFault::Lowering(error).into())
                }
            };
        let current = matches!(coordinates.recorded(), RecordedSelection::Current(_));
        for branch in intent.alternatives() {
            if let Err(failure) = enroll(branch, current, &mut catalog, &mut catalog_memory, budget)
            {
                return refuse(intent, read, budget, failure);
            }
        }
        self.execute_required_read(
            intent,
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
    if !matches!(
        (source.name(), fields.len()),
        ("claims", 7) | ("claim cell", 3) | ("entities", 1) | ("entity_classes", 2)
    ) {
        return Ok(());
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
        ("claims", 7) => {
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

fn project(
    read: &ScopedRead<'_>,
    candidate: ScopedCandidate<'_>,
    output: &mut ScopedProjection<'_, '_>,
    budget: &mut WorkBudget,
) -> Result<bool, PullError> {
    match (candidate.source().shape().fields(), candidate.row()) {
        ([_, _, _, _, _, _, _], AdmittedRow::Claim(claim)) => {
            project_claim(read, claim, false, output, budget)
        }
        ([_, _, _], AdmittedRow::Claim(claim)) => project_claim(read, claim, true, output, budget),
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
    cell: bool,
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
    if !cell {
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
    if cell {
        let _label = budget.reserve(
            label
                .namespace
                .len()
                .saturating_add(label.name.len())
                .saturating_add(1),
        )?;
        output.text(&label.canonical())?;
    } else {
        output.text(&label.name)?;
        match claim.object() {
            StatementObject::Value(StatementValue::Text(text)) => output.text(text)?,
            _ => output.push(&Scalar::Null(ScalarType::Text))?,
        }
        output.push(
            &claim
                .row()
                .event_at_unix_nanos
                .map_or(Scalar::Null(ScalarType::Time(TimeAxis::Event)), |time| {
                    Scalar::Time(TimeAxis::Event, time)
                }),
        )?;
    }
    Ok(true)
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
