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

use super::{QueryInterrupted, ResidentRecallRead};
use crate::plan::recall::{event_fields, EventDistinctProjection, EventOperator, EVENT_COUNT};
use crate::query::{
    execute_rows, read_error, Completion, FrontierReservation, IdentityType, OperatorBudget,
    PhysicalPlan, ProjectedRow, PullError, QueryBudget, QueryFault, QueryScope, QueryStop,
    ReadGrant, ReadRequest, RowIdentity, RowLoweringError, RowPlanError, RowPull, RowSource,
    RowStep, Scalar, ScalarType, TimeAxis, TimeRange, VersionedRow, Witness, WorkBudget,
    EXACT_RECALL_BUDGET,
};

#[path = "resident_read_page.rs"]
mod read_page;
pub use read_page::{
    execute_read_page, PageAccessError, PageAccessPhase, PageBinding, PageFault, PageIncomplete,
    PageOutcome, PageRequest, ReadContinuation, ReadPage,
};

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
    visible: RefCell<F>,
    error: RefCell<Option<E>>,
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
            let Some(fact) = scoped
                .visible_version(VersionRow::Statement(posting.fact_id()), &mut work)
                .map_err(read_error)?
            else {
                continue;
            };
            let Some(source) = scoped
                .visible_version(VersionRow::Memory(address.memory()), &mut work)
                .map_err(read_error)?
            else {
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
    let plan = match PhysicalPlan::lower_rows(
        &logical,
        None,
        QueryBudget::new(grant),
        pinned.deadline().expires_at(),
    ) {
        Ok(PhysicalPlan::Rows(plan)) => plan,
        Err(RowLoweringError::Deadline) => return stopped(QueryStop::Deadline),
        Err(error) => return Err(EventOperatorError::Lower(error)),
        Ok(_) => unreachable!("row lowering produces a row plan"),
    };
    let mut budget = match WorkBudget::new(
        grant.rows() as usize,
        EXACT_RECALL_BUDGET.ceiling().candidates() as usize,
        grant.bytes() as usize,
        pinned.deadline().clone(),
    ) {
        Ok(budget) => budget,
        Err(stop) => return stopped(stop),
    };
    let source = EventSource {
        scope,
        read: pinned,
        operator,
        after,
        visible: RefCell::new(visible),
        error: RefCell::default(),
    };
    let mut rows = match execute_rows(&plan, &source, &mut budget) {
        Ok(rows) => rows,
        Err(PullError::Stopped(stop)) => return stopped(stop),
        Err(PullError::Fault(fault)) => return Err(EventOperatorError::Query(Rc::new(fault))),
    };
    let mut values: Vec<EventPageValue> = Vec::new();
    let mut count = None;
    loop {
        let row = match rows.next() {
            Ok(RowStep::Row(row)) => row,
            Ok(RowStep::Exhausted) => break,
            Ok(RowStep::Stopped(stop)) => return stopped(stop),
            Err(fault) => {
                return Err(source.error.take().map_or(
                    EventOperatorError::Query(fault),
                    EventOperatorError::Visibility,
                ))
            }
        };
        if operator.is_count() {
            let Some(Scalar::Unsigned(total)) = row.row().value(EVENT_COUNT) else {
                return Err(EventOperatorError::Query(Rc::new(
                    QueryFault::SourceContract,
                )));
            };
            let mut witnesses = Vec::new();
            let omitted = rows.visit_group_witnesses(&row, EVENT_MAX_WITNESSES, |witness| {
                push_unique(&mut witnesses, address(witness))
            });
            count = Some(EventOperatorOutcome::CompleteCount {
                total: *total,
                witnesses,
                more_witnesses: omitted || *total > EVENT_MAX_WITNESSES as u64,
            });
            continue;
        }
        let Some(Scalar::Bytes(bytes)) = row.row().value(event_fields(0).0) else {
            return Err(EventOperatorError::Query(Rc::new(
                QueryFault::SourceContract,
            )));
        };
        let key = operator
            .projection()
            .storage()
            .key_from_order(bytes)
            .ok_or_else(|| EventOperatorError::Query(Rc::new(QueryFault::SourceContract)))?;
        let mut first = [None; EVENT_MAX_INTERSECT_OPERANDS];
        rows.visit_required_witnesses(&row, |witness| {
            let index = witness.occurrence().0 as usize;
            first[index] = Some(address(witness));
        });
        let mut smallest = Vec::new();
        rows.visit_witnesses(&row, |witness| {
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
            return stopped(rows.budget().check().err().unwrap_or(QueryStop::Work));
        }
        let value = EventPageValue { key, witnesses };
        if !admit_row(&value) {
            let Some(last) = values.last() else {
                return Ok(EventOperatorOutcome::Incomplete(
                    EventIncompleteReason::PageBudgetExhausted,
                ));
            };
            let next_after = Some(last.key.clone());
            return Ok(EventOperatorOutcome::CompletePage { values, next_after });
        }
        values.push(value);
    }
    if rows.completion() != Completion::Complete {
        return stopped(QueryStop::Work);
    }
    Ok(count.unwrap_or(EventOperatorOutcome::CompletePage {
        values,
        next_after: None,
    }))
}
