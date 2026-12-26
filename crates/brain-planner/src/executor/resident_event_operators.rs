use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;
use std::mem::{size_of, size_of_val};

use brain_core::nodes::{EventDistinctKey, EventInterval};
use brain_core::{EntityId, EntityTypeId, PredicateId, StatementObject, StatementValue};
use brain_metadata::tables::entity::ENTITIES_TABLE;
use brain_metadata::{
    event_postings, EventLookup, EventPosting, EventPostingCursor, EventPostingStart,
    EventProjection, EventTimeSource, EventWitness, RowScope, SpaceDerivationError,
};
use brain_protocol::ops::memory::{
    EVENT_MAX_FILTERS_PER_KIND, EVENT_MAX_INTERSECT_OPERANDS, EVENT_MAX_WITNESSES,
};
use redb::{ReadTransaction, ReadableTable, TableError};

use super::resident_space_records::ResidentRecallRead;
use super::{QueryDeadline, QueryInterrupted};
use crate::query::OperatorBudget;

const POSTING_BATCH_VISITS: usize = 16;

/// Each filter set accepts any of its IDs. An operand must match both sets.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct EventOperand {
    entities: Vec<EntityId>,
    predicates: Vec<PredicateId>,
}

impl EventOperand {
    pub fn new(
        mut entities: Vec<EntityId>,
        mut predicates: Vec<PredicateId>,
    ) -> Result<Self, brain_core::Error> {
        entities.sort_unstable();
        entities.dedup();
        predicates.sort_unstable();
        predicates.dedup();
        if entities.len().max(predicates.len()) > EVENT_MAX_FILTERS_PER_KIND {
            return Err(brain_core::Error::InvalidArgument(format!(
                "an event operand accepts at most {EVENT_MAX_FILTERS_PER_KIND} distinct filters per kind"
            )));
        }
        Ok(Self {
            entities,
            predicates,
        })
    }

    pub fn entities(&self) -> &[EntityId] {
        &self.entities
    }

    pub fn predicates(&self) -> &[PredicateId] {
        &self.predicates
    }

    fn lookups(&self) -> Vec<EventLookup> {
        match (self.entities.len(), self.predicates.len()) {
            (0, 0) => vec![EventLookup::All],
            (entities, predicates)
                if predicates == 0 || (entities > 0 && entities < predicates) =>
            {
                self.entities
                    .iter()
                    .map(|&entity| EventLookup::Participant(entity, None))
                    .collect()
            }
            _ => self
                .predicates
                .iter()
                .copied()
                .map(EventLookup::Predicate)
                .collect(),
        }
    }

    fn matches(&self, posting: &EventPosting) -> bool {
        (self.predicates.is_empty() || self.predicates.binary_search(&posting.predicate()).is_ok())
            && (self.entities.is_empty()
                || posting
                    .participants()
                    .iter()
                    .any(|(entity, _)| self.entities.binary_search(entity).is_ok()))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventDistinctProjection {
    EventId,
    Value { schema_type: Option<EntityTypeId> },
}

impl EventDistinctProjection {
    fn storage(self) -> EventProjection {
        match self {
            Self::EventId => EventProjection::Event,
            Self::Value { .. } => EventProjection::Value,
        }
    }

    fn matches(self, key: &EventDistinctKey) -> bool {
        matches!(
            (self, key),
            (Self::EventId, EventDistinctKey::EventId(_))
                | (Self::Value { .. }, EventDistinctKey::Value(_))
        )
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EventOperation {
    List(EventOperand),
    CountDistinct(EventOperand),
    Intersect(Vec<EventOperand>),
    TimeWindow {
        operand: EventOperand,
        interval: EventInterval,
    },
}

/// An explicit event operation with one projection shared by every operand.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct EventOperator {
    operation: EventOperation,
    projection: EventDistinctProjection,
}

impl EventOperator {
    pub fn new(
        operation: EventOperation,
        projection: EventDistinctProjection,
    ) -> Result<Self, brain_core::Error> {
        if let EventOperation::Intersect(operands) = &operation {
            if !(2..=EVENT_MAX_INTERSECT_OPERANDS).contains(&operands.len()) {
                return Err(brain_core::Error::InvalidArgument(format!(
                    "event intersection requires 2..={EVENT_MAX_INTERSECT_OPERANDS} operands"
                )));
            }
        }
        Ok(Self {
            operation,
            projection,
        })
    }

    pub fn operation(&self) -> &EventOperation {
        &self.operation
    }

    pub fn projection(&self) -> EventDistinctProjection {
        self.projection
    }

    fn operands(&self) -> &[EventOperand] {
        match &self.operation {
            EventOperation::List(operand)
            | EventOperation::CountDistinct(operand)
            | EventOperation::TimeWindow { operand, .. } => std::slice::from_ref(operand),
            EventOperation::Intersect(operands) => operands,
        }
    }

    fn window(&self) -> Option<EventInterval> {
        match &self.operation {
            EventOperation::TimeWindow { interval, .. } => Some(*interval),
            _ => None,
        }
    }

    fn is_count(&self) -> bool {
        matches!(self.operation, EventOperation::CountDistinct(_))
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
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
    Records(SpaceDerivationError),
    #[error("current event visibility could not be verified: {0}")]
    Visibility(#[source] E),
}

enum Stop<E> {
    Incomplete(EventIncompleteReason),
    Failed(EventOperatorError<E>),
}

impl<E> From<SpaceDerivationError> for Stop<E> {
    fn from(error: SpaceDerivationError) -> Self {
        Self::Failed(EventOperatorError::Records(error))
    }
}

impl<E> Stop<E> {
    fn exhausted() -> Self {
        Self::Incomplete(EventIncompleteReason::WorkBudgetExhausted)
    }
}

struct Work<'a> {
    deadline: &'a QueryDeadline,
    rows: u64,
    candidates: u64,
    bytes: u64,
    fanout: u64,
}

impl<'a> Work<'a> {
    fn new(budget: OperatorBudget, deadline: &'a QueryDeadline) -> Self {
        Self {
            deadline,
            rows: budget.rows(),
            candidates: budget.candidates(),
            bytes: budget.bytes(),
            fanout: budget.fanout(),
        }
    }

    fn check<E>(&self) -> Result<(), Stop<E>> {
        match self.deadline.check() {
            Ok(()) => Ok(()),
            Err(QueryInterrupted::Deadline(_)) => {
                Err(Stop::Incomplete(EventIncompleteReason::DeadlineExceeded))
            }
            Err(cancelled) => Err(Stop::Failed(EventOperatorError::Interrupted(cancelled))),
        }
    }

    fn charge<E>(remaining: &mut u64, amount: u64) -> Result<(), Stop<E>> {
        *remaining = remaining.checked_sub(amount).ok_or_else(Stop::exhausted)?;
        Ok(())
    }
}

struct PostingScan {
    lookup: EventLookup,
    operand: usize,
    page: std::vec::IntoIter<EventPosting>,
    resume: Option<EventPostingCursor>,
    complete: bool,
}

impl PostingScan {
    fn new(lookup: EventLookup, operand: usize) -> Self {
        Self {
            lookup,
            operand,
            page: Vec::new().into_iter(),
            resume: None,
            complete: false,
        }
    }

    fn next<E>(
        &mut self,
        txn: &ReadTransaction,
        projection: EventProjection,
        after: Option<&EventDistinctKey>,
        work: &mut Work<'_>,
    ) -> Result<Option<EventPosting>, Stop<E>> {
        work.check()?;
        if let Some(posting) = self.page.next() {
            return Ok(Some(posting));
        }
        if self.complete {
            return Ok(None);
        }

        let visits = work.rows.min(POSTING_BATCH_VISITS as u64) as usize;
        if visits == 0 {
            return Err(Stop::exhausted());
        }
        let start = match (&self.resume, after) {
            (Some(cursor), _) => EventPostingStart::Resume(cursor),
            (None, Some(key)) => EventPostingStart::AfterDistinct(key),
            (None, None) => EventPostingStart::First,
        };
        let batch = event_postings(txn, &self.lookup, projection, None, start, visits)?;
        Work::charge(&mut work.rows, batch.visited.max(1) as u64)?;
        work.check()?;
        if !batch.complete && batch.resume.is_none() {
            return Err(Stop::exhausted());
        }
        let payload_copies = match projection {
            EventProjection::Event => 1,
            EventProjection::Value => 4,
        };
        for posting in &batch.postings {
            let payload = match posting.object() {
                StatementObject::Value(StatementValue::Text(text)) => text.len(),
                StatementObject::Value(StatementValue::Blob(bytes)) => bytes.len(),
                StatementObject::Value(StatementValue::Time(time)) => time.as_str().len(),
                _ => 0,
            };
            let bytes = size_of::<EventPosting>()
                .saturating_add(size_of_val(posting.participants()))
                .saturating_add(payload.saturating_mul(payload_copies));
            Work::charge(&mut work.bytes, bytes as u64)?;
        }
        self.page = batch.postings.into_iter();
        self.resume = batch.resume;
        self.complete = batch.complete;
        Ok(self.page.next())
    }
}

struct Head {
    scan: usize,
    posting: EventPosting,
}

impl Ord for Head {
    fn cmp(&self, other: &Self) -> Ordering {
        self.posting
            .distinct()
            .cmp(other.posting.distinct())
            .then_with(|| self.scan.cmp(&other.scan))
    }
}

impl PartialOrd for Head {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl PartialEq for Head {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other).is_eq()
    }
}

impl Eq for Head {}

struct Witnesses {
    first: [Option<EventWitness>; EVENT_MAX_INTERSECT_OPERANDS],
    smallest: Vec<EventWitness>,
}

impl Witnesses {
    fn new() -> Self {
        Self {
            first: [None; EVENT_MAX_INTERSECT_OPERANDS],
            smallest: Vec::new(),
        }
    }

    fn insert(&mut self, operand: usize, witness: EventWitness) {
        let first = &mut self.first[operand];
        if first.is_none_or(|prior| witness < prior) {
            *first = Some(witness);
        }
        if let Err(index) = self.smallest.binary_search(&witness) {
            if index < EVENT_MAX_WITNESSES {
                if self.smallest.len() == EVENT_MAX_WITNESSES {
                    self.smallest.pop();
                }
                self.smallest.insert(index, witness);
            }
        }
    }

    fn complete(&self, operands: usize) -> bool {
        self.first[..operands].iter().all(Option::is_some)
    }

    fn page(self) -> Vec<EventWitness> {
        let mut witnesses = Vec::with_capacity(EVENT_MAX_WITNESSES);
        for witness in self.first.into_iter().flatten().chain(self.smallest) {
            if !witnesses.contains(&witness) {
                witnesses.push(witness);
            }
            if witnesses.len() == EVENT_MAX_WITNESSES {
                break;
            }
        }
        witnesses
    }
}

struct Scan<'a> {
    txn: &'a ReadTransaction,
    scope: RowScope,
    operator: &'a EventOperator,
    after: Option<&'a EventDistinctKey>,
    scans: Vec<PostingScan>,
    heads: BinaryHeap<Reverse<Head>>,
    live_prefixes: [usize; EVENT_MAX_INTERSECT_OPERANDS],
}

impl<'a> Scan<'a> {
    fn open<E>(
        (txn, scope): (&'a ReadTransaction, RowScope),
        operator: &'a EventOperator,
        after: Option<&'a EventDistinctKey>,
        work: &mut Work<'_>,
    ) -> Result<Self, Stop<E>> {
        work.check()?;
        let mut scan = Self {
            txn,
            scope,
            operator,
            after,
            scans: Vec::new(),
            heads: BinaryHeap::new(),
            live_prefixes: [0; EVENT_MAX_INTERSECT_OPERANDS],
        };
        for (operand, filters) in operator.operands().iter().enumerate() {
            for lookup in filters.lookups() {
                Work::charge(&mut work.fanout, 1)?;
                let index = scan.scans.len();
                scan.scans.push(PostingScan::new(lookup, operand));
                scan.live_prefixes[operand] += 1;
                scan.advance(index, work)?;
            }
            if scan.live_prefixes[operand] == 0 {
                break;
            }
        }
        Ok(scan)
    }

    fn advance<E>(&mut self, scan: usize, work: &mut Work<'_>) -> Result<(), Stop<E>> {
        if let Some(posting) = self.scans[scan].next(
            self.txn,
            self.operator.projection.storage(),
            self.after,
            work,
        )? {
            self.heads.push(Reverse(Head { scan, posting }));
        } else {
            self.live_prefixes[self.scans[scan].operand] -= 1;
        }
        Ok(())
    }

    fn matches_type<E>(
        &self,
        posting: &EventPosting,
        work: &mut Work<'_>,
    ) -> Result<bool, Stop<E>> {
        let EventDistinctProjection::Value {
            schema_type: Some(required),
        } = self.operator.projection
        else {
            return Ok(true);
        };
        let StatementObject::Entity(entity) = posting.object() else {
            return Ok(false);
        };
        Work::charge(&mut work.rows, 1)?;
        let entities = match self.txn.open_table(ENTITIES_TABLE) {
            Ok(entities) => entities,
            Err(TableError::TableDoesNotExist(_)) => return Ok(false),
            Err(error) => return Err(SpaceDerivationError::from(error).into()),
        };
        let row = entities
            .get(entity.to_bytes())
            .map_err(SpaceDerivationError::from)?;
        Ok(row.is_some_and(|row| {
            let row = row.value();
            row.scope() == self.scope
                && row.entity_type() == required
                && !row.is_tombstoned()
                && !row.is_orphaned()
                && row.merged_into().is_none()
        }))
    }

    fn witness<E>(
        &self,
        operand: usize,
        posting: &EventPosting,
        work: &mut Work<'_>,
        visible: &mut impl FnMut(&EventPosting, Option<EventTimeSource>) -> Result<bool, E>,
    ) -> Result<Option<EventWitness>, Stop<E>> {
        if !self.operator.operands()[operand].matches(posting) {
            return Ok(None);
        }
        let time_source = if let Some(window) = self.operator.window() {
            if !posting
                .event_interval()?
                .is_some_and(|interval| interval.overlaps(&window))
            {
                return Ok(None);
            }
            posting.resolved_time()?.map(|(_, _, source)| source)
        } else {
            None
        };

        work.check()?;
        let time_reads = match time_source {
            None => 0,
            Some(EventTimeSource::DeclaredTimestamp { .. }) => 1,
            Some(EventTimeSource::SourceExpression {
                expression, anchor, ..
            }) => 1 + u64::from(expression.memory() != anchor),
        };
        Work::charge(&mut work.rows, 3 + time_reads)?;
        let visible = visible(posting, time_source)
            .map_err(|error| Stop::Failed(EventOperatorError::Visibility(error)))?;
        Ok(visible.then(|| posting.witness()))
    }

    fn next<E>(
        &mut self,
        work: &mut Work<'_>,
        visible: &mut impl FnMut(&EventPosting, Option<EventTimeSource>) -> Result<bool, E>,
    ) -> Result<Option<(EventDistinctKey, Witnesses)>, Stop<E>> {
        let operands = self.operator.operands().len();
        while !self.live_prefixes[..operands].contains(&0) {
            let Reverse(mut head) = self.heads.pop().expect("a live prefix has a posting");
            let key = head.posting.distinct().clone();
            let matches_type = self.matches_type(&head.posting, work)?;
            let mut witnesses = Witnesses::new();
            loop {
                let operand = self.scans[head.scan].operand;
                if matches_type {
                    if let Some(witness) = self.witness(operand, &head.posting, work, visible)? {
                        witnesses.insert(operand, witness);
                    }
                }
                self.advance(head.scan, work)?;
                if !self
                    .heads
                    .peek()
                    .is_some_and(|Reverse(next)| next.posting.distinct() == &key)
                {
                    break;
                }
                head = self
                    .heads
                    .pop()
                    .expect("a posting for the current key was present")
                    .0;
            }
            if witnesses.complete(operands) {
                Work::charge(&mut work.candidates, 1)?;
                return Ok(Some((key, witnesses)));
            }
        }
        Ok(None)
    }
}

/// Execute using the scoped transaction of the admitted resident's pinned view.
/// The current visibility check covers the contribution, its witness and any
/// time sources. Page admission uses the response's shared row and byte limits.
pub fn execute_event_operator<E>(
    pinned: &ResidentRecallRead<'_>,
    operator: &EventOperator,
    after: Option<&EventDistinctKey>,
    budget: OperatorBudget,
    mut visible: impl FnMut(&EventPosting, Option<EventTimeSource>) -> Result<bool, E>,
    mut admit_row: impl FnMut(&EventPageValue) -> bool,
) -> Result<EventOperatorOutcome, EventOperatorError<E>> {
    if after.is_some_and(|key| operator.is_count() || !operator.projection.matches(key)) {
        return Err(EventOperatorError::InvalidContinuation);
    }

    let mut work = Work::new(budget, pinned.deadline());
    let result = (|| {
        let mut scan = Scan::open(
            (pinned.transaction(), pinned.scope()),
            operator,
            after,
            &mut work,
        )?;
        let outcome = if operator.is_count() {
            count(&mut scan, &mut work, &mut visible)?
        } else {
            page(&mut scan, &mut work, &mut visible, &mut admit_row)?
        };
        work.check()?;
        Ok(outcome)
    })();
    match result {
        Ok(outcome) => Ok(outcome),
        Err(Stop::Incomplete(reason)) => Ok(EventOperatorOutcome::Incomplete(reason)),
        Err(Stop::Failed(error)) => Err(error),
    }
}

fn count<E>(
    scan: &mut Scan<'_>,
    work: &mut Work<'_>,
    visible: &mut impl FnMut(&EventPosting, Option<EventTimeSource>) -> Result<bool, E>,
) -> Result<EventOperatorOutcome, Stop<E>> {
    let mut total = 0;
    let mut witnesses = Vec::new();
    while let Some((_, evidence)) = scan.next(work, visible)? {
        if total < EVENT_MAX_WITNESSES as u64 {
            let witness = evidence.first[0].expect("a counted key has evidence");
            if !witnesses.contains(&witness) {
                witnesses.push(witness);
            }
        }
        total += 1;
    }
    Ok(EventOperatorOutcome::CompleteCount {
        total,
        witnesses,
        more_witnesses: total > EVENT_MAX_WITNESSES as u64,
    })
}

fn page<E>(
    scan: &mut Scan<'_>,
    work: &mut Work<'_>,
    visible: &mut impl FnMut(&EventPosting, Option<EventTimeSource>) -> Result<bool, E>,
    admit_row: &mut impl FnMut(&EventPageValue) -> bool,
) -> Result<EventOperatorOutcome, Stop<E>> {
    let mut values: Vec<EventPageValue> = Vec::new();
    while let Some((key, witnesses)) = scan.next(work, visible)? {
        let value = EventPageValue {
            key,
            witnesses: witnesses.page(),
        };
        if !admit_row(&value) {
            let last = values
                .last()
                .ok_or(Stop::Incomplete(EventIncompleteReason::PageBudgetExhausted))?;
            return Ok(EventOperatorOutcome::CompletePage {
                next_after: Some(last.key.clone()),
                values,
            });
        }
        values.push(value);
    }
    Ok(EventOperatorOutcome::CompletePage {
        values,
        next_after: None,
    })
}
