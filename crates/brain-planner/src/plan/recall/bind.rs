//! Bind scoped recall evidence to row operators and existing response projections.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::time::Instant;

#[path = "bind_intent.rs"]
mod intent;
pub use intent::{
    DeclaredHop, DeclaredOccurrence, IntentError, RequiredIntent, RequiredProjection,
};

#[path = "bind_event.rs"]
mod event;
pub use event::{
    event_fields, EventDistinctProjection, EventOperand, EventOperation, EventOperator, EVENT_COUNT,
};

use brain_core::{EntityId, EntityTypeId, PredicateId};

use super::{
    AnswerTypeCandidate, BindingCandidates, BindingStop, BindingUnavailable, GroundedCell, LinkEnd,
    RecallSlotStatus, RecallSlots, RecallTimeConstraint, SaidAtWindow, SlotIntent, SlotResolution,
    SlotStop,
};
use crate::query::{
    AggregateExpr, CandidateCoverage, ClaimCell, Comparison, Depth, Direction, EvidenceProjection,
    Expansion, Expr, Field, IdentityType, JoinKey, JoinKind, NullOrder, OccurrenceTimePredicate,
    Operand, PathSemantics, Projection, QueryScope, ReadSource, RelationOccurrence, RowOperator,
    RowPlan, RowPlanError, RowPredicateSummary, RowShape, Scalar, ScalarType, SeekConstraint,
    SortDirection, SortKey, TimeAxis, TimeForm, TimeRange, UnknownTime, Var,
};

/// An inventory witness for one operand, vocabulary sense and stored endpoint.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct EndpointRole {
    entity: EntityId,
    predicate: PredicateId,
    end: LinkEnd,
    reaches_entity: bool,
}

impl EndpointRole {
    pub fn new(
        entity: EntityId,
        predicate: PredicateId,
        end: LinkEnd,
        reaches_entity: bool,
    ) -> Self {
        Self {
            entity,
            predicate,
            end,
            reaches_entity,
        }
    }
}

/// One cue occurrence. Its vocabulary senses are separate from its grounded roles.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct BoundSpan {
    position: usize,
    senses: Vec<PredicateId>,
    roles: Vec<EndpointRole>,
    stated_texts: Vec<(PredicateId, Box<str>)>,
    unresolved_text: bool,
}

impl BoundSpan {
    pub fn new(
        position: usize,
        mut senses: Vec<PredicateId>,
        mut roles: Vec<EndpointRole>,
        mut stated_texts: Vec<(PredicateId, Box<str>)>,
        unresolved_text: bool,
    ) -> Self {
        senses.sort_unstable();
        senses.dedup();
        roles.sort_unstable();
        roles.dedup();
        stated_texts.sort_unstable();
        stated_texts.dedup();
        Self {
            position,
            senses,
            roles,
            stated_texts,
            unresolved_text,
        }
    }

    fn literal_predicate(&self, fields: ClaimFields) -> Expr {
        any(self.stated_texts.iter().map(|(sense, text)| {
            Expr::And(Box::new([
                equal(fields.predicate, predicate_value(*sense)),
                equal(fields.text, Scalar::Text(text.clone())),
            ]))
        }))
    }
}

/// Row projections used by ranked discovery and its evidence lanes.
#[derive(Debug, Eq, PartialEq)]
pub enum CueProjection {
    Ranked,
    Claims(Box<[RowPlan]>),
    Paths(Box<[RowPlan]>),
}

#[derive(Debug, Eq, PartialEq)]
pub enum BindingOutcome {
    Bound(RequiredIntent),
    RankedDiscovery,
    Ambiguous(BindingCandidates),
    Stopped(BindingStop),
    Unavailable(BindingUnavailable),
}

#[derive(Debug, Eq, PartialEq)]
pub struct BoundRecall {
    cue: CueProjection,
    outcome: BindingOutcome,
    said_at: Option<RowPlan>,
    record_as_of: Option<u64>,
}

impl BoundRecall {
    pub fn ranked() -> Self {
        Self {
            cue: CueProjection::Ranked,
            outcome: BindingOutcome::RankedDiscovery,
            said_at: None,
            record_as_of: None,
        }
    }

    pub fn declared_cell(
        scope: QueryScope,
        cell: &ClaimCell,
        record_as_of: Option<u64>,
    ) -> Result<Self, RowPlanError> {
        Ok(Self::declared(
            RequiredIntent::one(RequiredProjection::Claims, bind_cell(scope, cell)?)?,
            record_as_of,
        ))
    }

    pub fn declared(intent: RequiredIntent, record_as_of: Option<u64>) -> Self {
        Self {
            outcome: BindingOutcome::Bound(intent),
            record_as_of,
            ..Self::ranked()
        }
    }

    pub fn outcome(&self) -> &BindingOutcome {
        &self.outcome
    }

    pub fn into_outcome(self) -> BindingOutcome {
        self.outcome
    }

    pub fn cue(&self) -> &CueProjection {
        &self.cue
    }

    /// An auxiliary ranking lane over the admitted ranked candidates.
    pub fn said_at(&self) -> Option<&RowPlan> {
        self.said_at.as_ref()
    }

    /// Record time selects the snapshot for every lane.
    pub fn record_as_of(&self) -> Option<u64> {
        self.record_as_of
    }
}

pub struct RecallInputs<'a> {
    pub slots: &'a RecallSlots,
    pub said_at: Option<&'a SaidAtWindow>,
    pub record_as_of: Option<u64>,
    pub paths: bool,
    pub work: usize,
    pub until: Instant,
}

impl RecallInputs<'_> {
    pub fn bind(self, scope: QueryScope) -> Result<BoundRecall, RowPlanError> {
        let time = self.slots.time().resolved().copied().unwrap_or_default();
        let eligible = self.slots.filter() != RowPredicateSummary::Contradictory;
        let record_as_of = self.record_as_of.or(time.record_as_of_unix_nanos);
        let mut binder = Binder {
            scope,
            time,
            work: self.work,
            until: self.until,
        };
        let outcome = if eligible {
            binder.required(self.slots.intent(scope)?, record_as_of)?
        } else {
            BindingOutcome::RankedDiscovery
        };
        binder.work = self.work;
        Ok(BoundRecall {
            outcome,
            cue: if eligible {
                binder.cue(self.slots, self.paths)?
            } else {
                CueProjection::Ranked
            },
            said_at: self
                .said_at
                .filter(|_| eligible)
                .map(|window| binder.said_at(window))
                .transpose()?,
            record_as_of,
        })
    }
}

pub fn bind_slot_intent(
    scope: QueryScope,
    time: RecallTimeConstraint,
    intent: &SlotIntent,
    work: usize,
    until: Instant,
) -> Result<BoundRecall, RowPlanError> {
    let record_as_of = time.record_as_of_unix_nanos;
    let outcome = Binder {
        scope,
        time,
        work,
        until,
    }
    .required(intent, record_as_of)?;
    Ok(BoundRecall {
        record_as_of,
        outcome,
        ..BoundRecall::ranked()
    })
}

/// A declared cell supplies both keys independently of any cue or inventory result.
pub fn bind_cell(scope: QueryScope, cell: &ClaimCell) -> Result<RowPlan, RowPlanError> {
    let fields = ClaimFields::at(0);
    let source = ReadSource::new(
        "claim cell",
        fields.occurrence,
        RowShape::new(vec![
            Field::required(fields.claim, ScalarType::Identity(IdentityType::Claim)),
            Field::required(fields.subject, ENTITY),
            Field::required(fields.label, ScalarType::Text),
        ])?,
        vec![order(fields.subject), order(fields.label)],
    )?;
    let seek = RowPlan::new(
        scope,
        RowOperator::Seek {
            source,
            constraint: SeekConstraint::Prefix(Box::new([
                (
                    fields.subject,
                    Scalar::Identity(IdentityType::Entity, *cell.subject()),
                ),
                (fields.label, Scalar::Text(cell.predicate().into())),
            ])),
        },
        vec![],
    )?;
    project(scope, seek, vec![fields.claim])
}

pub const MEMBER_TOTAL: Var = Var(u32::MAX);

pub fn member_field(span: usize) -> Var {
    Var(span as u32)
}

pub fn bind_members(
    scope: QueryScope,
    ranged: &[usize],
    member_ordered: bool,
    count: bool,
) -> Result<RowPlan, RowPlanError> {
    let first = member_field(*ranged.first().ok_or(RowPlanError::EmptyKey)?);
    let mut input = None;
    for &span in ranged {
        let member = member_field(span);
        let source = ReadSource::new(
            "member claims",
            RelationOccurrence(span as u32),
            RowShape::new(vec![Field::required(member, ScalarType::Bytes)])?,
            if member_ordered {
                vec![order(member)]
            } else {
                vec![]
            },
        )?;
        let access = if member_ordered {
            RowOperator::Seek {
                source,
                constraint: SeekConstraint::Range {
                    prefix: Box::new([]),
                    field: member,
                    lower: std::ops::Bound::Included(Scalar::Bytes(Box::new([]))),
                    upper: std::ops::Bound::Unbounded,
                },
            }
        } else {
            RowOperator::Scan(source)
        };
        let scan = RowPlan::new(scope, access, vec![])?;
        let mut span = RowPlan::new(scope, RowOperator::Distinct(Box::new([member])), vec![scan])?;
        if !member_ordered && ranged.len() > 1 {
            span = RowPlan::new(
                scope,
                RowOperator::Order(Box::new([order(member)])),
                vec![span],
            )?;
        }
        input = Some(if let Some(left) = input {
            RowPlan::new(
                scope,
                RowOperator::Join {
                    kind: JoinKind::Inner,
                    keys: Box::new([JoinKey {
                        left: first,
                        right: member,
                    }]),
                    residual: None,
                },
                vec![left, span],
            )?
        } else {
            span
        });
    }
    let input = input.expect("a member query has a ranged span");
    if count {
        let aggregate = RowPlan::new(
            scope,
            RowOperator::Aggregate {
                group: Box::new([]),
                values: Box::new([(MEMBER_TOTAL, AggregateExpr::Count { value: None })]),
            },
            vec![input],
        )?;
        project(scope, aggregate, vec![MEMBER_TOTAL])
    } else {
        project(scope, input, vec![first])
    }
}

#[derive(Clone, Copy)]
struct Hop {
    span: usize,
    end: LinkEnd,
}

struct Binder {
    scope: QueryScope,
    time: RecallTimeConstraint,
    work: usize,
    until: Instant,
}

impl Binder {
    fn required(
        &mut self,
        intent: &SlotIntent,
        record_as_of: Option<u64>,
    ) -> Result<BindingOutcome, RowPlanError> {
        Ok(match intent {
            SlotIntent::Grounded(_) if record_as_of.is_some() => {
                BindingOutcome::Unavailable(BindingUnavailable::HistoricalVocabulary)
            }
            SlotIntent::Grounded(cell) => {
                if cell.scope() != self.scope {
                    return Err(RowPlanError::ScopeMismatch);
                }
                let work = cell.senses().len();
                if Instant::now() >= self.until {
                    BindingOutcome::Stopped(BindingStop::Plan(SlotStop::Deadline))
                } else if !self.spend(work) {
                    let reason = if Instant::now() >= self.until {
                        SlotStop::Deadline
                    } else {
                        SlotStop::WorkLimit
                    };
                    BindingOutcome::Stopped(BindingStop::Plan(reason))
                } else {
                    let plan = self.grounded_cell(cell)?;
                    BindingOutcome::Bound(RequiredIntent::one(RequiredProjection::Claims, plan)?)
                }
            }
            SlotIntent::Discovery => BindingOutcome::RankedDiscovery,
            SlotIntent::Ambiguous(candidates) => BindingOutcome::Ambiguous(candidates.clone()),
            SlotIntent::Stopped(reason) => BindingOutcome::Stopped(*reason),
            SlotIntent::Unavailable(reason) => BindingOutcome::Unavailable(*reason),
        })
    }

    fn grounded_cell(&self, cell: &GroundedCell) -> Result<RowPlan, RowPlanError> {
        let fields = ClaimFields::at(cell.occurrence());
        let endpoints = cell.endpoints();
        let constraints = [
            (fields.subject, endpoints.subject()),
            (fields.object, endpoints.object()),
        ];
        let claims = filter(
            self.scope,
            senses_predicate(fields, cell.senses().iter().copied()),
            fields.scan(self.scope)?,
        )?;
        let claims =
            constraints
                .iter()
                .try_fold(claims, |input, (field, entity)| match entity {
                    Some(entity) => filter(self.scope, equal(*field, entity_value(*entity)), input),
                    None => Ok(input),
                })?;
        let claims = self.event_filter(fields, claims, UnknownTime::Exclude)?;
        let answer = if endpoints.subject().is_some() {
            fields.object
        } else {
            fields.subject
        };
        let claims = self.class_filter(answer, cell.class(), claims)?;
        project(self.scope, claims, vec![fields.claim, answer])
    }

    fn cue(&mut self, slots: &RecallSlots, paths: bool) -> Result<CueProjection, RowPlanError> {
        if slots.status() != RecallSlotStatus::Complete
            || slots
                .subjects()
                .iter()
                .any(|operand| matches!(operand.entity(), SlotResolution::Ambiguous(_)))
        {
            return Ok(CueProjection::Ranked);
        }
        let class = match slots.answer_type() {
            SlotResolution::Unknown => None,
            SlotResolution::Resolved(AnswerTypeCandidate::EntityType(class)) => Some(*class),
            SlotResolution::Resolved(AnswerTypeCandidate::Hierarchy(_))
            | SlotResolution::Ambiguous(_) => {
                return Ok(CueProjection::Ranked);
            }
        };
        let spans = slots.binding_spans(self.scope)?;
        if spans.iter().any(|span| span.unresolved_text) {
            return Ok(CueProjection::Ranked);
        }
        let graph = paths
            && (2..=brain_protocol::MAX_PATH_EDGES).contains(&spans.len())
            && spans
                .iter()
                .flat_map(|span| &span.roles)
                .any(|role| role.reaches_entity);
        let mut anchors = BTreeMap::<_, BTreeSet<_>>::new();
        for (index, span) in spans.iter().enumerate() {
            for role in &span.roles {
                if !graph || role.reaches_entity {
                    anchors
                        .entry((index, role.entity, role.end))
                        .or_default()
                        .insert(role.predicate);
                }
            }
        }

        let mut rows = Vec::new();
        for ((span, entity, end), senses) in anchors {
            let first = Hop { span, end };
            if graph {
                let mut path = PathBinding {
                    spans,
                    entity,
                    senses: &senses,
                    class,
                    hops: vec![first],
                    rows: &mut rows,
                };
                if !self.paths(&mut path, 1 << span)? {
                    return Ok(CueProjection::Ranked);
                }
            } else {
                if !self.spend(1) {
                    return Ok(CueProjection::Ranked);
                }
                rows.push(self.direct(first, Some((entity, &senses)), &spans[span], class)?);
            }
        }
        if !graph {
            for (index, span) in spans
                .iter()
                .enumerate()
                .filter(|(_, span)| !span.stated_texts.is_empty())
            {
                if !self.spend(1) {
                    return Ok(CueProjection::Ranked);
                }
                rows.push(self.direct(
                    Hop {
                        span: index,
                        end: LinkEnd::Object,
                    },
                    None,
                    span,
                    class,
                )?);
            }
        }

        Ok(if rows.is_empty() {
            CueProjection::Ranked
        } else if graph {
            CueProjection::Paths(rows.into_boxed_slice())
        } else {
            CueProjection::Claims(rows.into_boxed_slice())
        })
    }

    fn spend(&mut self, units: usize) -> bool {
        let Some(left) = self.work.checked_sub(units) else {
            return false;
        };
        self.work = left;
        Instant::now() < self.until
    }

    fn paths(&mut self, path: &mut PathBinding<'_>, used: u64) -> Result<bool, RowPlanError> {
        let remaining = path.spans.len() - path.hops.len();
        if remaining == 0 {
            if !self.spend(path.hops.len()) {
                return Ok(false);
            }
            let plan = self.path(path)?;
            path.rows.push(plan);
            return Ok(true);
        }
        if !self.spend(1) {
            return Ok(false);
        }
        for (index, span) in path.spans.iter().enumerate() {
            let bit = 1 << index;
            if used & bit != 0 {
                continue;
            }
            let ends: &[LinkEnd] = if span.stated_texts.is_empty() {
                &[LinkEnd::Subject, LinkEnd::Object]
            } else if remaining == 1 {
                &[LinkEnd::Subject]
            } else {
                &[]
            };
            for &end in ends {
                path.hops.push(Hop { span: index, end });
                let complete = self.paths(path, used | bit)?;
                path.hops.pop();
                if !complete {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }

    fn direct(
        &self,
        hop: Hop,
        anchor: Option<(EntityId, &BTreeSet<PredicateId>)>,
        span: &BoundSpan,
        class: Option<EntityTypeId>,
    ) -> Result<RowPlan, RowPlanError> {
        let fields = ClaimFields::at(span.position);
        let (entry, exit) = fields.ends(hop.end);
        let constraint = match anchor {
            Some((entity, senses)) => Expr::And(Box::new([
                equal(entry, entity_value(entity)),
                senses_predicate(fields, senses.iter().copied()),
            ])),
            None => span.literal_predicate(fields),
        };
        let claims = filter(self.scope, constraint, fields.scan(self.scope)?)?;
        let claims = self.event_filter(fields, claims, UnknownTime::Include)?;
        let claims = self.class_filter(exit, class, claims)?;
        project(self.scope, claims, vec![fields.claim, exit])
    }

    fn path(&self, path: &PathBinding<'_>) -> Result<RowPlan, RowPlanError> {
        let mut input = entity_seed(self.scope, path.entity)?;
        let mut visited = vec![Var(0)];
        let (&last, preceding) = path.hops.split_last().expect("anchored path");
        for (index, &hop) in preceding.iter().enumerate() {
            let span = &path.spans[hop.span];
            let fields = ClaimFields::at(span.position);
            let (_, exit) = fields.ends(hop.end);
            let predicate = if index == 0 {
                senses_predicate(fields, path.senses.iter().copied())
            } else {
                senses_predicate(fields, span.senses.iter().copied())
            };
            let edges = filter(
                self.scope,
                Expr::And(Box::new([
                    predicate,
                    Expr::Not(Box::new(Expr::IsNull(Operand::Field(fields.object)))),
                ])),
                fields.scan(self.scope)?,
            )?;
            input = RowPlan::new(
                self.scope,
                RowOperator::Expand(Expansion {
                    seed: *visited.last().expect("bound seed"),
                    from: fields.subject,
                    to: fields.object,
                    endpoint: exit,
                    direction: match hop.end {
                        LinkEnd::Subject => Direction::Forward,
                        LinkEnd::Object => Direction::Reverse,
                    },
                    depth: Depth::new(1, 1, NonZeroUsize::MIN)?,
                    paths: PathSemantics::Simple,
                }),
                vec![input, edges],
            )?;
            input = filter(self.scope, unvisited(exit, &visited), input)?;
            visited.push(exit);
        }
        let span = &path.spans[last.span];
        let fields = ClaimFields::at(span.position);
        let (entry, exit) = fields.ends(last.end);
        let predicate = if span.stated_texts.is_empty() {
            senses_predicate(fields, span.senses.iter().copied())
        } else {
            span.literal_predicate(fields)
        };
        let claims = filter(self.scope, predicate, fields.scan(self.scope)?)?;
        let claims = self.event_filter(fields, claims, UnknownTime::Include)?;
        let input = RowPlan::new(
            self.scope,
            RowOperator::Join {
                kind: JoinKind::Inner,
                keys: Box::new([JoinKey {
                    left: *visited.last().expect("bound endpoint"),
                    right: entry,
                }]),
                residual: Some(Expr::Or(Box::new([
                    Expr::IsNull(Operand::Field(exit)),
                    unvisited(exit, &visited),
                ]))),
            },
            vec![input, claims],
        )?;
        let class = if span.stated_texts.is_empty() {
            path.class
        } else {
            None
        };
        let input = self.class_filter(exit, class, input)?;
        project(self.scope, input, vec![fields.claim, exit])
    }

    fn event_filter(
        &self,
        fields: ClaimFields,
        input: RowPlan,
        unknown: UnknownTime,
    ) -> Result<RowPlan, RowPlanError> {
        let Some(from) = self.time.event_from_unix_nanos else {
            return Ok(input);
        };
        let range = TimeRange::new(TimeAxis::Event, Some(from), None)?;
        let predicate = OccurrenceTimePredicate::new(fields.occurrence, range, TimeForm::Point)?
            .with_unknown(unknown);
        filter(
            self.scope,
            Expr::OccurrenceTime(predicate, fields.event),
            input,
        )
    }

    fn class_filter(
        &self,
        entity: Var,
        class: Option<EntityTypeId>,
        input: RowPlan,
    ) -> Result<RowPlan, RowPlanError> {
        let Some(class) = class else {
            return Ok(input);
        };
        // The class source supplies declared types and tags as entity membership rows.
        let occurrence = input
            .contract()
            .occurrences()
            .iter()
            .map(|slot| slot.0)
            .max()
            .expect("the class filter follows a claim source");
        let member = Var(ClaimFields::WIDTH * occurrence + 1);
        let kind = Var(member.0 + 1);
        let source = ReadSource::new(
            "entity_classes",
            RelationOccurrence(occurrence + 1),
            RowShape::new(vec![
                Field::required(member, ENTITY),
                Field::required(kind, ScalarType::Unsigned),
            ])?,
            vec![order(kind), order(member)],
        )?;
        let classes = RowPlan::new(
            self.scope,
            RowOperator::Seek {
                source,
                constraint: SeekConstraint::Prefix(Box::new([(
                    kind,
                    Scalar::Unsigned(u64::from(class.raw())),
                )])),
            },
            Vec::new(),
        )?;
        RowPlan::new(
            self.scope,
            RowOperator::Join {
                kind: JoinKind::Semi,
                keys: Box::new([JoinKey {
                    left: entity,
                    right: member,
                }]),
                residual: None,
            },
            vec![input, classes],
        )
    }

    fn said_at(&self, window: &SaidAtWindow) -> Result<RowPlan, RowPlanError> {
        let [memory, said_at, position] = [Var(0), Var(1), Var(2)];
        let source = ReadSource::new(
            "ranked_memories",
            RelationOccurrence(0),
            RowShape::new(vec![
                Field::required(memory, ScalarType::Identity(IdentityType::Memory)),
                Field::optional(said_at, ScalarType::Time(TimeAxis::SaidAt)),
                Field::required(position, ScalarType::Unsigned),
            ])?,
            Vec::new(),
        )?;
        let scan = RowPlan::new(self.scope, RowOperator::Scan(source), Vec::new())?;
        let predicates = window
            .spans()
            .iter()
            .map(|span| {
                TimeRange::said_at(span.from(), span.until())
                    .map(|range| Expr::Contains(range, Operand::Field(said_at)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let matches = filter(self.scope, any(predicates), scan)?;
        RowPlan::new(
            self.scope,
            RowOperator::Rank {
                keys: Box::new([order(position)]),
                identity: Box::new([memory]),
                coverage: CandidateCoverage::Approximate,
            },
            vec![matches],
        )
    }
}

struct PathBinding<'a> {
    spans: &'a [BoundSpan],
    entity: EntityId,
    senses: &'a BTreeSet<PredicateId>,
    class: Option<EntityTypeId>,
    hops: Vec<Hop>,
    rows: &'a mut Vec<RowPlan>,
}

const ENTITY: ScalarType = ScalarType::Identity(IdentityType::Entity);

#[derive(Clone, Copy)]
struct ClaimFields {
    occurrence: RelationOccurrence,
    claim: Var,
    subject: Var,
    object: Var,
    predicate: Var,
    label: Var,
    text: Var,
    event: Var,
}

impl ClaimFields {
    const WIDTH: u32 = 7;

    fn at(span: usize) -> Self {
        let span = span as u32;
        let [claim, subject, object, predicate, label, text, event] =
            std::array::from_fn(|offset| Var(1 + span * Self::WIDTH + offset as u32));
        Self {
            occurrence: RelationOccurrence(1 + span),
            claim,
            subject,
            object,
            predicate,
            label,
            text,
            event,
        }
    }

    fn ends(self, end: LinkEnd) -> (Var, Var) {
        match end {
            LinkEnd::Subject => (self.subject, self.object),
            LinkEnd::Object => (self.object, self.subject),
        }
    }

    fn scan(self, scope: QueryScope) -> Result<RowPlan, RowPlanError> {
        let source = ReadSource::new(
            "claims",
            self.occurrence,
            RowShape::new(vec![
                Field::required(self.claim, ScalarType::Identity(IdentityType::Claim)),
                Field::required(self.subject, ENTITY),
                Field::optional(self.object, ENTITY),
                Field::required(self.predicate, ScalarType::Unsigned),
                Field::required(self.label, ScalarType::Text),
                Field::optional(self.text, ScalarType::Text),
                Field::time(
                    self.event,
                    self.occurrence,
                    TimeAxis::Event,
                    TimeForm::Point,
                ),
            ])?,
            Vec::new(),
        )?;
        RowPlan::new(scope, RowOperator::Scan(source), Vec::new())
    }
}

fn entity_seed(scope: QueryScope, entity: EntityId) -> Result<RowPlan, RowPlanError> {
    let key = Var(0);
    let source = ReadSource::new(
        "entities",
        RelationOccurrence(0),
        RowShape::new(vec![Field::required(key, ENTITY)])?,
        vec![order(key)],
    )?;
    RowPlan::new(
        scope,
        RowOperator::Seek {
            source,
            constraint: SeekConstraint::Prefix(Box::new([(key, entity_value(entity))])),
        },
        Vec::new(),
    )
}

fn predicate_value(id: PredicateId) -> Scalar {
    Scalar::Unsigned(u64::from(id.raw()))
}

fn entity_value(id: EntityId) -> Scalar {
    Scalar::Identity(IdentityType::Entity, id.to_bytes())
}

fn senses_predicate(fields: ClaimFields, senses: impl Iterator<Item = PredicateId>) -> Expr {
    any(senses.map(|sense| equal(fields.predicate, predicate_value(sense))))
}

fn any(predicates: impl IntoIterator<Item = Expr>) -> Expr {
    Expr::Or(predicates.into_iter().collect())
}

fn equal(field: Var, value: Scalar) -> Expr {
    Expr::Compare(
        Comparison::Equal,
        Operand::Field(field),
        Operand::Literal(value),
    )
}

fn unvisited(endpoint: Var, visited: &[Var]) -> Expr {
    Expr::And(
        visited
            .iter()
            .map(|&var| {
                Expr::Compare(
                    Comparison::NotEqual,
                    Operand::Field(endpoint),
                    Operand::Field(var),
                )
            })
            .collect(),
    )
}

fn order(var: Var) -> SortKey {
    SortKey {
        var,
        direction: SortDirection::Ascending,
        nulls: NullOrder::Last,
    }
}

fn filter(scope: QueryScope, expr: Expr, input: RowPlan) -> Result<RowPlan, RowPlanError> {
    RowPlan::new(scope, RowOperator::Filter(expr), vec![input])
}

fn project(scope: QueryScope, input: RowPlan, values: Vec<Var>) -> Result<RowPlan, RowPlanError> {
    RowPlan::new(
        scope,
        RowOperator::Project(Projection {
            values: values.into_boxed_slice(),
            premise: Box::new([]),
            evidence: EvidenceProjection::All,
        }),
        vec![input],
    )
}

#[cfg(test)]
#[path = "bind_tests.rs"]
mod tests;
