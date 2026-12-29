use std::ops::Bound;

use brain_core::nodes::{EventDistinctKey, EventInterval};
use brain_core::{EntityId, EntityTypeId, PredicateId};
use brain_metadata::{EventLookup, EventPosting, EventProjection};
use brain_protocol::ops::memory::{EVENT_MAX_FILTERS_PER_KIND, EVENT_MAX_INTERSECT_OPERANDS};

use super::*;
use crate::plan::recall::{SetIntent, SetProjection};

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

    pub fn lookups(&self) -> Vec<EventLookup> {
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

    pub fn matches(&self, posting: &EventPosting) -> bool {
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
    pub fn storage(self) -> EventProjection {
        match self {
            Self::EventId => EventProjection::Event,
            Self::Value { .. } => EventProjection::Value,
        }
    }

    pub fn matches(self, key: &EventDistinctKey) -> bool {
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

    pub fn operands(&self) -> &[EventOperand] {
        match &self.operation {
            EventOperation::List(operand)
            | EventOperation::CountDistinct(operand)
            | EventOperation::TimeWindow { operand, .. } => std::slice::from_ref(operand),
            EventOperation::Intersect(operands) => operands,
        }
    }

    pub fn window(&self) -> Option<EventInterval> {
        match &self.operation {
            EventOperation::TimeWindow { interval, .. } => Some(*interval),
            _ => None,
        }
    }

    pub fn is_count(&self) -> bool {
        matches!(self.operation, EventOperation::CountDistinct(_))
    }
}

pub fn event_fields(operand: usize) -> (Var, Var, Var) {
    let slot = (operand * 3) as u32;
    (Var(slot), Var(slot + 1), Var(slot + 2))
}

pub const EVENT_COUNT: Var = Var((EVENT_MAX_INTERSECT_OPERANDS * 3) as u32);

impl EventOperator {
    pub fn bind(
        &self,
        scope: QueryScope,
        after: Option<&EventDistinctKey>,
    ) -> Result<RowPlan, RowPlanError> {
        self.bind_projection(scope, after, false)
    }

    /// A complete event projection can feed the generic exact lease.
    pub fn bind_exact(&self, scope: QueryScope) -> Result<RowPlan, RowPlanError> {
        self.bind_projection(scope, None, true)
    }

    pub fn bind_required(&self, scope: QueryScope) -> Result<RequiredIntent, RowPlanError> {
        let key = event_fields(0).0;
        let (cardinality, value) = if self.is_count() {
            (
                AnswerCardinality::Aggregate,
                AnswerValueSource::Row(EVENT_COUNT),
            )
        } else {
            (
                AnswerCardinality::Set,
                AnswerValueSource::EventKey {
                    field: key,
                    projection: self.projection,
                },
            )
        };
        let mut declaration = AnswerDeclaration::rows([], WitnessMultiplicity::All);
        declaration.values.push(value);
        for index in 0..self.operands().len() {
            let occurrence = RelationOccurrence(index as u32);
            declaration
                .roles
                .push((occurrence, AnswerRole::Member, event_fields(index).0));
            declaration
                .sources
                .push((occurrence, SourceRequirement::CitingSource));
        }
        Ok(RequiredIntent::checked(
            RequiredProjection::Event,
            cardinality,
            vec![(self.bind_exact(scope)?, declaration)],
        )?)
    }

    fn bind_projection(
        &self,
        scope: QueryScope,
        after: Option<&EventDistinctKey>,
        stable_order: bool,
    ) -> Result<RowPlan, RowPlanError> {
        let key = event_fields(0).0;
        let mut input = None;
        for (index, _) in self.operands().iter().enumerate() {
            let (value, qualifies, interval) = event_fields(index);
            let source = ReadSource::new(
                "event postings",
                RelationOccurrence(index as u32),
                RowShape::new(vec![
                    Field::required(value, ScalarType::Bytes),
                    Field::required(qualifies, ScalarType::Bool),
                    Field::time(
                        interval,
                        RelationOccurrence(index as u32),
                        TimeAxis::Event,
                        TimeForm::Interval,
                    ),
                ])?,
                vec![order(value)],
            )?;
            let constraint = match after {
                Some(after) => SeekConstraint::Range {
                    prefix: Box::new([]),
                    field: value,
                    lower: Bound::Excluded(Scalar::Bytes(
                        EventProjection::order_key(after).into_boxed_slice(),
                    )),
                    upper: Bound::Unbounded,
                },
                None => SeekConstraint::Range {
                    prefix: Box::new([]),
                    field: value,
                    lower: Bound::Included(Scalar::Bytes(Box::new([]))),
                    upper: Bound::Unbounded,
                },
            };
            let scan = RowPlan::new(scope, RowOperator::Seek { source, constraint }, vec![])?;
            let mut eligible = equal(qualifies, Scalar::Bool(true));
            if let Some(window) = self.window() {
                let range = TimeRange::new(
                    TimeAxis::Event,
                    Some(window.start_unix_nanos()),
                    Some(window.end_unix_nanos()),
                )?;
                eligible = Expr::And(Box::new([
                    eligible,
                    Expr::OccurrenceTime(
                        OccurrenceTimePredicate::new(
                            RelationOccurrence(index as u32),
                            range,
                            TimeForm::Interval,
                        )?,
                        interval,
                    ),
                ]));
            }
            let filtered = filter(scope, eligible, scan)?;
            let distinct = RowPlan::new(
                scope,
                RowOperator::Distinct(Box::new([value])),
                vec![filtered],
            )?;
            input = Some(if let Some(left) = input {
                RowPlan::new(
                    scope,
                    RowOperator::Join {
                        kind: JoinKind::Inner,
                        keys: Box::new([JoinKey {
                            left: key,
                            right: value,
                        }]),
                        residual: None,
                    },
                    vec![left, distinct],
                )?
            } else {
                distinct
            });
        }
        let input = input.expect("validated event operands are nonempty");
        let projection = if self.is_count() {
            SetProjection::Count {
                output: EVENT_COUNT,
                present: Some(key),
            }
        } else {
            SetProjection::List
        };
        let order = if stable_order && !self.is_count() {
            vec![order(key)]
        } else {
            vec![]
        };
        SetIntent::new(vec![input], vec![], vec![key], projection)?.into_plan(order)
    }
}
