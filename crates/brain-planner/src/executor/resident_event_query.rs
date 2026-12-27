use std::cell::RefCell;
use std::mem::size_of;
use std::rc::Rc;

use brain_core::nodes::EventDistinctKey;
use brain_core::time::Span;
use brain_core::StatementObject;
use brain_metadata::query_access::{CursorItem, IndexKey};
use brain_metadata::{
    event_postings, EventLookup, EventPosting, EventPostingCursor, EventPostingStart,
    EventProjection, EventTimeSource, EventWitness, VersionRow,
};
use brain_protocol::ops::memory::{EVENT_MAX_INTERSECT_OPERANDS, EVENT_MAX_WITNESSES};

use super::resident_exact_recall_sets::collect_exact_rows;
use super::{
    PageAccessError, PageBinding, QueryInterrupted, RequiredCoverage, RequiredResidentReadError,
    ResidentProofRequest, ResidentProofResult, ResidentRankedContext, ResidentReadFamily,
    ResidentRecallRead,
};
use crate::plan::recall::{
    event_fields, BoundRecall, EventDistinctProjection, EventOperator, EVENT_COUNT,
};
use crate::query::{
    present_row_plan, read_error, validate_scoped_witness, FrontierReservation, IdentityType,
    IncompleteCause, OperatorBudget, ProjectedRow, PullError, QueryBudget, QueryFault, QueryScope,
    QueryStop, ReadDomain, ReadFailure, ReadGrant, ReadRequest, ReadSource, RequiredRowSource,
    RowAccessBounds, RowConsumption, RowIdentity, RowLoweringError, RowPlanError, RowPull,
    RowSource, RowStatistics, RowStep, Scalar, ScalarType, SeekConstraint, TimeAxis, TimeRange,
    Var, VersionedRow, Witness, WorkBudget, EXACT_RECALL_BUDGET,
};
use brain_metadata::query_access::ReadWork;
use brain_metadata::space_stats::{ObservedPrefixCount, PrefixPublication};

#[derive(Debug, Eq, PartialEq)]
pub struct EventPageValue {
    key: EventDistinctKey,
    witnesses: Vec<EventWitness>,
}

impl EventPageValue {
    pub fn key(&self) -> &EventDistinctKey {
        &self.key
    }

    pub fn witnesses(&self) -> &[EventWitness] {
        &self.witnesses
    }

    pub fn into_parts(self) -> (EventDistinctKey, Vec<EventWitness>) {
        (self.key, self.witnesses)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventIncompleteReason {
    WorkBudgetExhausted,
    DeadlineExceeded,
    PageBudgetExhausted,
}

#[derive(Debug, Eq, PartialEq)]
pub enum EventOperatorOutcome {
    CompletePage {
        values: Vec<EventPageValue>,
        next_after: Option<EventDistinctKey>,
    },
    CompleteCount {
        total: u64,
        witnesses: Vec<EventWitness>,
        more_witnesses: bool,
    },
    Incomplete(EventIncompleteReason),
}

#[derive(Debug, thiserror::Error)]
pub enum EventOperatorError<E> {
    #[error("continuation does not match the event operator")]
    InvalidContinuation,
    #[error(transparent)]
    Interrupted(QueryInterrupted),
    #[error(transparent)]
    Bind(#[from] RowPlanError),
    #[error(transparent)]
    Lower(RowLoweringError),
    #[error(transparent)]
    Query(Rc<QueryFault>),
    #[error("current event visibility could not be verified: {0}")]
    Visibility(#[source] E),
}

type CheckedPosting = (EventPosting, FrontierReservation);

/// An index-prefix cursor in the event posting order.
struct Prefix {
    lookup: EventLookup,
    head: Option<CheckedPosting>,
    resume: Option<EventPostingCursor>,
    complete: bool,
}

impl Prefix {
    fn advance(
        &mut self,
        read: &ResidentRecallRead<'_>,
        projection: EventProjection,
        after: Option<&EventDistinctKey>,
        budget: &mut WorkBudget,
    ) -> Result<(), PullError> {
        self.head = None;
        if self.complete {
            return Ok(());
        }
        let start = match (&self.resume, after) {
            (Some(cursor), _) => EventPostingStart::Resume(cursor),
            (None, Some(key)) => EventPostingStart::AfterDistinct(key),
            (None, None) => EventPostingStart::First,
        };
        // One posting, its primary probe, and the range lookahead.
        let visits = budget.remaining_rows().min(3);
        budget.charge(1)?;
        let mut batch = event_postings(
            read.transaction(),
            &self.lookup,
            projection,
            None,
            start,
            visits,
        )
        .map_err(storage_error)?;
        for _ in 0..batch.visited {
            budget.candidate()?;
        }
        if !batch.complete && batch.resume.is_none() {
            return Err(QueryStop::Rows.into());
        }
        self.complete = batch.complete;
        self.resume = batch.resume;
        if let Some(posting) = batch.postings.pop() {
            let payload = brain_metadata::tables::statement::encode_object(posting.object()).len();
            let bytes = size_of::<EventPosting>()
                + std::mem::size_of_val(posting.participants())
                + payload * 3; // decoded value, distinct key and resume key
            self.head = Some((posting, budget.reserve(bytes)?));
        }
        Ok(())
    }
}

struct EventSource<'a, F, E> {
    scope: QueryScope,
    read: &'a ResidentRecallRead<'a>,
    operator: &'a EventOperator,
    after: Option<&'a EventDistinctKey>,
    admission: EventAdmission,
    visible: RefCell<F>,
    error: &'a RefCell<Option<E>>,
}

#[derive(Clone, Copy)]
enum EventAdmission {
    Presentation,
    Required,
}

impl<F, E> RowSource for EventSource<'_, F, E>
where
    F: FnMut(&EventPosting, Option<EventTimeSource>) -> Result<bool, E>,
{
    fn scope(&self) -> QueryScope {
        self.scope
    }

    fn open<'a>(
        &'a self,
        request: ReadRequest<'a, '_>,
        budget: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError> {
        let contract = request.contract();
        let occurrence = request.source().occurrence();
        let operand = self
            .operator
            .operands()
            .get(occurrence.0 as usize)
            .ok_or(QueryFault::SourceContract)?;
        let lookups = operand.lookups();
        let memory = budget.reserve(lookups.len() * size_of::<Prefix>())?;
        let projection = self.operator.projection().storage();
        let mut prefixes = Vec::with_capacity(lookups.len());
        for lookup in lookups {
            let mut prefix = Prefix {
                lookup,
                head: None,
                resume: None,
                complete: false,
            };
            prefix.advance(self.read, projection, self.after, budget)?;
            prefixes.push(prefix);
        }
        let mut refill: Option<usize> = None;
        Ok(Box::new(move |budget: &mut WorkBudget| loop {
            let _keep = &memory;
            if let Some(index) = refill.take() {
                prefixes[index].advance(self.read, projection, self.after, budget)?;
            }
            budget.charge(prefixes.len())?;
            let index = prefixes
                .iter()
                .enumerate()
                .filter_map(|(index, prefix)| prefix.head.as_ref().map(|(head, _)| (index, head)))
                .min_by(|(_, left), (_, right)| {
                    left.distinct()
                        .cmp(right.distinct())
                        .then_with(|| left.witness().cmp(&right.witness()))
                })
                .map(|(index, _)| index);
            let Some(index) = index else {
                return Ok(RowStep::Exhausted);
            };
            let (posting, _grant) = prefixes[index]
                .head
                .take()
                .expect("selected prefix has a head");
            refill = Some(index);

            budget.charge(posting.participants().len())?;
            let window = self.operator.window();
            let interval = if window.is_some() {
                posting.event_interval().map_err(storage_error)?
            } else {
                None
            };
            if !operand.matches(&posting)
                || window.is_some_and(|window| !interval.is_some_and(|time| time.overlaps(&window)))
            {
                continue;
            }
            if let EventDistinctProjection::Value {
                schema_type: Some(required),
            } = self.operator.projection()
            {
                let StatementObject::Entity(entity) = posting.object() else {
                    continue;
                };
                let admitted = self
                    .read
                    .scoped()
                    .entity(
                        IndexKey::Entity(*entity),
                        VersionRow::Entity(*entity),
                        &mut ReadGrant::new(budget)?,
                    )
                    .map_err(read_error)?;
                if !matches!(admitted, CursorItem::Entity(row) if row.row().entity_type() == required
                    && row.id().row() == VersionRow::Entity(*entity))
                {
                    continue;
                }
            }
            let time_source = if window.is_some() {
                posting
                    .resolved_time()
                    .map_err(storage_error)?
                    .map(|(_, _, source)| source)
            } else {
                None
            };
            // Current fact, source and posting are revalidated by the cursor lease.
            for _ in
                0..3 + time_source.map_or(0, |time| time.memories().into_iter().flatten().count())
            {
                budget.candidate()?;
            }
            let visible = (self.visible.borrow_mut())(&posting, time_source).map_err(|error| {
                self.error.replace(Some(error));
                QueryFault::SourceRead
            })?;
            if !visible {
                continue;
            }

            let address = posting.witness();
            let scoped = self.read.scoped();
            let mut work = ReadGrant::new(budget)?;
            let fact = scoped
                .visible_version(VersionRow::Statement(posting.fact_id()), &mut work)
                .map_err(read_error)?;
            let source = match self.admission {
                EventAdmission::Required => scoped
                    .required_source(address.memory(), &mut work)
                    .map_err(read_error)?
                    .map(|(version, _)| version),
                EventAdmission::Presentation => scoped
                    .admitted_source_version(address.memory(), &mut work)
                    .map_err(read_error)?,
            };
            let Some(source) = source else { continue };
            let Some(fact) = fact else {
                if matches!(self.admission, EventAdmission::Required) {
                    return Err(QueryFault::InvalidVersion.into());
                }
                continue;
            };
            let row = VersionedRow {
                scope: self.scope,
                kind: IdentityType::Claim,
                id: posting.fact_id().to_bytes(),
                recorded_from: fact.recorded_from(),
            };
            let source = VersionedRow {
                scope: self.scope,
                kind: IdentityType::Memory,
                id: address.memory().to_be_bytes(),
                recorded_from: source.recorded_from(),
            };
            let span = Span::new(address.start(), address.end())
                .map_err(|_| QueryFault::InvalidVersion)?;
            let mut projected = ProjectedRow::new(contract, budget)?;
            projected.bytes(&EventProjection::order_key(posting.distinct()))?;
            projected.push(&Scalar::Bool(true))?;
            let interval = interval
                .map(|time| {
                    TimeRange::new(
                        TimeAxis::Event,
                        Some(time.start_unix_nanos()),
                        Some(time.end_unix_nanos()),
                    )
                    .map(Scalar::Interval)
                })
                .transpose()?
                .unwrap_or(Scalar::Null(ScalarType::Interval(TimeAxis::Event)));
            projected.push(&interval)?;
            projected.witness(
                Witness::new(occurrence, row, source, span).map_err(QueryFault::from)?,
                budget,
            )?;
            return Ok(RowStep::Row(projected.finish(RowIdentity::Stored(row))?));
        }))
    }
}

impl<F, E> RequiredRowSource for EventSource<'_, F, E>
where
    F: FnMut(&EventPosting, Option<EventTimeSource>) -> Result<bool, E>,
{
    fn read_domain(&self) -> ReadDomain {
        ReadDomain::scoped(self.scope, self.read.scoped())
    }

    fn validate_witness(&self, witness: Witness, budget: &mut WorkBudget) -> Result<(), PullError> {
        validate_scoped_witness(self.read.scoped(), self.scope, witness, budget)
    }
}

/// Event postings cover the normalized distinct-key range of each bound operand.
struct EventCatalog {
    scope: QueryScope,
    publication: PrefixPublication,
}

impl RowStatistics for EventCatalog {
    fn scope(&self) -> QueryScope {
        self.scope
    }

    fn publication(&self) -> PrefixPublication {
        self.publication
    }

    fn indexes(&self, _: &ReadSource) -> &[ReadSource] {
        &[]
    }

    fn supports(&self, source: &ReadSource, bounds: RowAccessBounds<'_>) -> bool {
        // protocol-token: the logical relation enrolled by the event plan.
        source.name() == "event postings"
            && matches!(
                bounds,
                RowAccessBounds::Seek(Some(SeekConstraint::Range { .. }))
            )
    }

    fn next_key(&self, _: &ReadSource, _: Option<&SeekConstraint>) -> Option<Var> {
        None
    }

    fn prefix(
        &self,
        _: &ReadSource,
        _: Option<&SeekConstraint>,
        _: &mut dyn ReadWork,
    ) -> Option<ObservedPrefixCount> {
        None
    }
}

/// An event access declaration and the normalized proof plan derived from it.
pub struct BoundEventProof {
    operator: EventOperator,
    bound: BoundRecall,
}

impl BoundEventProof {
    pub fn new(
        scope: QueryScope,
        operator: EventOperator,
        record_as_of: Option<u64>,
    ) -> Result<Self, RowPlanError> {
        let bound = BoundRecall::declared(operator.bind_required(scope)?, record_as_of);
        Ok(Self { operator, bound })
    }
}

impl<'pin> ResidentRecallRead<'pin> {
    /// Use the event access adapter with the shared resident proof and page driver.
    pub fn execute_event_proof_recall<'read, 'plan, R>(
        &'read self,
        event: &'plan BoundEventProof,
        request: ResidentProofRequest,
        current_access: impl FnMut(&Self) -> Result<PageBinding, PageAccessError>,
        ranked: Option<ResidentRankedContext<'read, 'pin, R>>,
        mut visible: impl FnMut(&EventPosting, Option<EventTimeSource>) -> bool,
    ) -> ResidentProofResult<'read, 'pin, 'plan, R> {
        let pin = self.scoped();
        self.execute_proof_recall_with_root(
            &event.bound,
            request,
            current_access,
            ranked,
            |intent, declaration, coverage, budget, consume| {
                let scope = declaration.domain().scope();
                let catalog = EventCatalog {
                    scope,
                    publication: PrefixPublication {
                        selected: pin.record(),
                        applied: pin.coordinates().applied(),
                    },
                };
                let error = RefCell::new(None::<std::convert::Infallible>);
                self.execute_declared_required_read(
                    intent,
                    declaration,
                    &catalog,
                    coverage,
                    budget,
                    |_| {
                        required_event_pin(self)?;
                        Ok(EventSource {
                            scope,
                            read: self,
                            operator: &event.operator,
                            after: None,
                            admission: EventAdmission::Required,
                            visible: RefCell::new(move |posting: &EventPosting, time| {
                                Ok(visible(posting, time))
                            }),
                            error: &error,
                        })
                    },
                    consume,
                )
            },
        )
    }
}

fn required_event_pin(read: &ResidentRecallRead<'_>) -> Result<(), ReadFailure> {
    read.required_pin(ResidentReadFamily::Events)
        .map(|_| ())
        .map_err(|error| match error {
            RequiredResidentReadError::HistoryUnavailable(_) => ReadFailure::HistoryUnavailable,
            RequiredResidentReadError::PendingDerivations => {
                ReadFailure::Incomplete(IncompleteCause::PendingOverlay)
            }
            RequiredResidentReadError::Read(error) => ReadFailure::from(read_error(error)),
            _ => ReadFailure::Incomplete(IncompleteCause::UncoveredDomain),
        })
}

impl ResidentRecallRead<'_> {
    /// Execute the typed event root against the admitted publication. The ordered
    /// list projection can be retained by a generic page lease.
    pub fn execute_required_event<E>(
        &self,
        scope: QueryScope,
        operator: &EventOperator,
        coverage: RequiredCoverage,
        budget: &mut WorkBudget,
        visible: impl FnMut(&EventPosting, Option<EventTimeSource>) -> Result<bool, E>,
    ) -> Result<super::ExactSetRows, EventOperatorError<E>> {
        let intent = operator.bind_required(scope)?;
        let pin = self.scoped();
        let catalog = EventCatalog {
            scope,
            publication: PrefixPublication {
                selected: pin.record(),
                applied: pin.coordinates().applied(),
            },
        };
        let error = RefCell::new(None);
        let result = collect_exact_rows(budget, |budget, consume| {
            self.execute_required_read(
                &intent,
                &catalog,
                coverage,
                budget,
                |_| {
                    required_event_pin(self)?;
                    Ok(EventSource {
                        scope,
                        read: self,
                        operator,
                        after: None,
                        admission: EventAdmission::Required,
                        visible: RefCell::new(visible),
                        error: &error,
                    })
                },
                consume,
            )
        });
        match error.into_inner() {
            Some(error) => Err(EventOperatorError::Visibility(error)),
            None => Ok(result),
        }
    }
}

fn storage_error(error: brain_metadata::SpaceDerivationError) -> PullError {
    QueryFault::EventStorage(Box::new(error)).into()
}

fn address(witness: Witness) -> EventWitness {
    EventWitness::from_span(
        brain_core::MemoryId::from_be_bytes(
            witness
                .source()
                .expect("event posting provenance carries its source")
                .id,
        ),
        witness
            .span()
            .expect("event posting provenance carries its span"),
    )
}

fn push_unique(values: &mut Vec<EventWitness>, witness: EventWitness) {
    if values.len() < EVENT_MAX_WITNESSES && !values.contains(&witness) {
        values.push(witness);
    }
}

fn stopped<E>(stop: QueryStop) -> Result<EventOperatorOutcome, EventOperatorError<E>> {
    Ok(EventOperatorOutcome::Incomplete(match stop {
        QueryStop::Cancelled => {
            return Err(EventOperatorError::Interrupted(QueryInterrupted::Cancelled))
        }
        QueryStop::Deadline => EventIncompleteReason::DeadlineExceeded,
        QueryStop::Rows | QueryStop::Work | QueryStop::Frontier => {
            EventIncompleteReason::WorkBudgetExhausted
        }
    }))
}

pub fn execute_event_query<E>(
    pinned: &ResidentRecallRead<'_>,
    scope: QueryScope,
    operator: &EventOperator,
    after: Option<&EventDistinctKey>,
    grant: OperatorBudget,
    visible: impl FnMut(&EventPosting, Option<EventTimeSource>) -> Result<bool, E>,
    mut admit_row: impl FnMut(&EventPageValue) -> bool,
) -> Result<EventOperatorOutcome, EventOperatorError<E>> {
    if after.is_some_and(|key| operator.is_count() || !operator.projection().matches(key)) {
        return Err(EventOperatorError::InvalidContinuation);
    }
    if scope.identity().space() != pinned.scope().space() {
        return Err(EventOperatorError::Query(Rc::new(
            QueryFault::ScopeMismatch,
        )));
    }
    let logical = operator.bind(scope, after)?;
    let mut budget = match WorkBudget::new(
        grant.rows() as usize,
        EXACT_RECALL_BUDGET.ceiling().candidates() as usize,
        grant.bytes() as usize,
        pinned.deadline().clone(),
    ) {
        Ok(budget) => budget,
        Err(stop) => return stopped(stop),
    };
    let error = RefCell::new(None);
    let source = EventSource {
        scope,
        read: pinned,
        operator,
        after,
        admission: EventAdmission::Presentation,
        visible: RefCell::new(visible),
        error: &error,
    };
    let mut values: Vec<EventPageValue> = Vec::new();
    let mut count = None;
    let execution = present_row_plan(
        &logical,
        QueryBudget::new(grant),
        &source,
        &mut budget,
        |row, budget| {
            if operator.is_count() {
                let Some(Scalar::Unsigned(total)) = row.row().value(EVENT_COUNT) else {
                    return Err(QueryFault::SourceContract.into());
                };
                let mut witnesses = Vec::new();
                let omitted = row.visit_group_witnesses(EVENT_MAX_WITNESSES, budget, |witness| {
                    push_unique(&mut witnesses, address(witness))
                });
                count = Some(EventOperatorOutcome::CompleteCount {
                    total: *total,
                    witnesses,
                    more_witnesses: omitted || *total > EVENT_MAX_WITNESSES as u64,
                });
                return Ok(RowConsumption::Continue);
            }
            let Some(Scalar::Bytes(bytes)) = row.row().value(event_fields(0).0) else {
                return Err(QueryFault::SourceContract.into());
            };
            let key = operator
                .projection()
                .storage()
                .key_from_order(bytes)
                .ok_or(QueryFault::SourceContract)?;
            let mut first = [None; EVENT_MAX_INTERSECT_OPERANDS];
            row.visit_required_witnesses(budget, |witness| {
                let index = witness.occurrence().0 as usize;
                first[index] = Some(address(witness));
            });
            let mut smallest = Vec::new();
            row.visit_witnesses(budget, |witness| {
                let entry = &mut first[witness.occurrence().0 as usize];
                let witness = address(witness);
                if entry.is_none_or(|prior| witness < prior) {
                    *entry = Some(witness);
                }
                if let Err(position) = smallest.binary_search(&witness) {
                    if position < EVENT_MAX_WITNESSES {
                        if smallest.len() == EVENT_MAX_WITNESSES {
                            smallest.pop();
                        }
                        smallest.insert(position, witness);
                    }
                }
            });
            let mut witnesses = Vec::new();
            for witness in first.into_iter().flatten().chain(smallest) {
                push_unique(&mut witnesses, witness);
            }
            if witnesses.is_empty() || first[..operator.operands().len()].contains(&None) {
                return Err(budget.check().err().unwrap_or(QueryStop::Work).into());
            }
            let value = EventPageValue { key, witnesses };
            if !admit_row(&value) {
                return Ok(RowConsumption::PageFull);
            }
            values.push(value);
            Ok(RowConsumption::Continue)
        },
    );
    match execution {
        Ok(()) if !budget.incomplete().is_empty() => return stopped(QueryStop::Work),
        Ok(()) => {}
        Err(ReadFailure::Stopped(stop)) => return stopped(stop),
        Err(ReadFailure::Incomplete(IncompleteCause::ConsumerPage)) => {
            let Some(last) = values.last() else {
                return Ok(EventOperatorOutcome::Incomplete(
                    EventIncompleteReason::PageBudgetExhausted,
                ));
            };
            let next_after = Some(last.key.clone());
            return Ok(EventOperatorOutcome::CompletePage { values, next_after });
        }
        Err(ReadFailure::Faulted(fault)) => {
            return Err(error.into_inner().map_or_else(
                || match fault.as_ref() {
                    QueryFault::Lowering(error) => {
                        EventOperatorError::Lower(RowLoweringError::Plan(*error))
                    }
                    _ => EventOperatorError::Query(fault),
                },
                EventOperatorError::Visibility,
            ));
        }
        Err(_) => return stopped(QueryStop::Work),
    }
    Ok(count.unwrap_or(EventOperatorOutcome::CompletePage {
        values,
        next_after: None,
    }))
}
