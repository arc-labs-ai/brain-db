//! Bind scoped recall evidence to row operators and existing response projections.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Instant;

#[path = "bind_intent.rs"]
mod intent;
pub use intent::{
    AnswerBranch, AnswerCardinality, AnswerDeclaration, AnswerNulls, AnswerRequirements,
    AnswerRole, AnswerType, AnswerValue, AnswerValueSource, DeclaredHop, DeclaredOccurrence,
    DeclaredPath, DerivationRequirement, IntentError, OccurrenceRequirement, PremiseModality,
    PremiseOperand, PremiseRequirement, ReductionRequirement, RequiredIntent, RequiredProjection,
    RoleBinding, SourceRequirement, WitnessMultiplicity,
};

#[path = "bind_event.rs"]
mod event;
pub use event::{
    event_fields, EventDistinctProjection, EventOperand, EventOperation, EventOperator, EVENT_COUNT,
};

use brain_core::{EntityId, EntityTypeId, PredicateId};

use super::slots::{GroundedChain, GroundedHop};
use super::{
    AnswerTypeCandidate, BindingCandidates, BindingStop, BindingUnavailable, GroundedCell, LinkEnd,
    RecallSlotStatus, RecallSlots, RecallTimeConstraint, SaidAtWindow, SlotIntent, SlotResolution,
    SlotStop,
};
use crate::query::{
    CandidateCoverage, ClaimCell, Comparison, Depth, Direction, EvidenceProjection, Expansion,
    Expr, Field, IdentityType, JoinKey, JoinKind, NullOrder, OccurrenceTimePredicate, Operand,
    PathSemantics, Projection, QueryScope, ReadSource, RelationOccurrence, RowOperator, RowPlan,
    RowPlanError, RowPredicateSummary, RowShape, Scalar, ScalarType, SeekConstraint, SortDirection,
    SortKey, TimeAxis, TimeForm, TimeRange, UnknownTime, Var,
};

pub const ASSERTION_RELATIONS: &str = "assertion_relations";
pub const PATH_LITERAL_CLAIMS: &str = "path_literal_claims";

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
    Paths(Box<[RowPlan]>),
}

#[derive(Debug, Eq, PartialEq)]
pub enum BindingOutcome {
    Bound(Arc<RequiredIntent>),
    RankedDiscovery,
    Ambiguous(BindingCandidates),
    Stopped(BindingStop),
    Unavailable(BindingUnavailable),
}

/// The result requested from a checked relationship interpretation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CheckedProjection {
    /// The value or existence result implied by the grounded operands.
    Value,
    /// The distinct typed endpoints of the grounded relationship.
    List,
    /// The number of distinct typed endpoints of the grounded relationship.
    Count,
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
        Ok(Self::declared(bind_cell_intent(scope, cell)?, record_as_of))
    }

    pub fn declared(intent: RequiredIntent, record_as_of: Option<u64>) -> Self {
        Self {
            outcome: BindingOutcome::Bound(Arc::new(intent)),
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
    pub fn bind(
        self,
        scope: QueryScope,
        projection: CheckedProjection,
    ) -> Result<BoundRecall, RowPlanError> {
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
            match self.slots.intent(scope)? {
                SlotIntent::Chain(_) if !self.paths => BindingOutcome::RankedDiscovery,
                intent => binder.required(intent, record_as_of, projection)?,
            }
        } else {
            BindingOutcome::RankedDiscovery
        };
        binder.work = self.work;
        let cue = if eligible && !matches!(outcome, BindingOutcome::Bound(_)) {
            binder.cue(self.slots, self.paths)?
        } else {
            CueProjection::Ranked
        };
        Ok(BoundRecall {
            outcome,
            cue,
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
    .required(intent, record_as_of, CheckedProjection::Value)?;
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

pub fn bind_cell_intent(
    scope: QueryScope,
    cell: &ClaimCell,
) -> Result<RequiredIntent, RowPlanError> {
    let fields = ClaimFields::at(0);
    let mut answer = AnswerDeclaration::rows([], WitnessMultiplicity::Canonical);
    answer.values.push(AnswerValueSource::ClaimObject {
        occurrence: fields.occurrence,
        claim: fields.claim,
    });
    answer.roles.extend([
        (fields.occurrence, AnswerRole::Subject, fields.subject),
        (fields.occurrence, AnswerRole::Predicate, fields.label),
    ]);
    answer
        .sources
        .push((fields.occurrence, SourceRequirement::CitingSource));
    answer.premise = Some(PremiseRequirement::new(
        fields.occurrence,
        fields.subject,
        PremiseOperand::new(fields.label, Scalar::Text(cell.predicate().into())),
        AnswerRole::Subject,
        Box::new([PremiseOperand::new(
            fields.subject,
            Scalar::Identity(IdentityType::Entity, *cell.subject()),
        )]),
        PremiseModality::Actual,
        Box::new([]),
    ));
    Ok(RequiredIntent::checked(
        RequiredProjection::Claims,
        AnswerCardinality::Single,
        vec![(bind_cell(scope, cell)?, answer)],
    )?)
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
    let projection = if count {
        super::SetProjection::Count {
            output: MEMBER_TOTAL,
            present: Some(first),
        }
    } else {
        super::SetProjection::List
    };
    super::SetIntent::new(vec![input], vec![], vec![first], projection)?.into_plan(vec![])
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
        projection: CheckedProjection,
    ) -> Result<BindingOutcome, RowPlanError> {
        Ok(match intent {
            SlotIntent::Grounded(_) | SlotIntent::Chain(_) if record_as_of.is_some() => {
                BindingOutcome::Unavailable(BindingUnavailable::HistoricalVocabulary)
            }
            SlotIntent::Grounded(cell)
                if projection != CheckedProjection::Value
                    && cell.endpoints().subject().is_some()
                    && cell.endpoints().object().is_some() =>
            {
                BindingOutcome::RankedDiscovery
            }
            SlotIntent::Grounded(cell) => self.admit(cell.scope(), 1, |binder| {
                binder.grounded_cell(cell, projection)
            })?,
            SlotIntent::Chain(chain) => {
                let inverse_sites = chain
                    .hops()
                    .iter()
                    .filter(|hop| hop.inverse.is_some())
                    .count();
                let arms = 1_usize.checked_shl(inverse_sites as u32);
                let reads = chain.hops().len() + usize::from(chain.terminal_class().is_some());
                match arms.and_then(|arms| arms.checked_mul(reads).map(|work| (arms, work))) {
                    Some((arms, work)) => self.admit(chain.scope(), work, |binder| {
                        binder.grounded_chain(chain, arms, projection)
                    })?,
                    None => BindingOutcome::Stopped(BindingStop::Plan(SlotStop::WorkLimit)),
                }
            }
            SlotIntent::Discovery => BindingOutcome::RankedDiscovery,
            SlotIntent::Ambiguous(candidates) => BindingOutcome::Ambiguous(candidates.clone()),
            SlotIntent::Stopped(reason) => BindingOutcome::Stopped(*reason),
            SlotIntent::Unavailable(reason) => BindingOutcome::Unavailable(*reason),
        })
    }

    fn admit(
        &mut self,
        scope: QueryScope,
        work: usize,
        bind: impl FnOnce(&Self) -> Result<RequiredIntent, RowPlanError>,
    ) -> Result<BindingOutcome, RowPlanError> {
        if scope != self.scope {
            return Err(RowPlanError::ScopeMismatch);
        }
        if !self.spend(work) {
            let reason = if Instant::now() >= self.until {
                SlotStop::Deadline
            } else {
                SlotStop::WorkLimit
            };
            return Ok(BindingOutcome::Stopped(BindingStop::Plan(reason)));
        }
        Ok(BindingOutcome::Bound(Arc::new(bind(self)?)))
    }

    fn grounded_chain(
        &self,
        chain: &GroundedChain,
        arms: usize,
        projection: CheckedProjection,
    ) -> Result<RequiredIntent, RowPlanError> {
        let mut paths = Vec::with_capacity(arms);
        let mut hops = Vec::with_capacity(chain.hops().len());
        for mut arm in 0..arms {
            hops.extend(chain.hops().iter().map(|hop| {
                let Some(inverse) = hop.inverse else {
                    return *hop;
                };
                let reversed = arm & 1 != 0;
                arm >>= 1;
                if reversed {
                    let entry = match hop.entry {
                        LinkEnd::Subject => LinkEnd::Object,
                        LinkEnd::Object => LinkEnd::Subject,
                    };
                    GroundedHop {
                        sense: inverse,
                        entry,
                        ..*hop
                    }
                } else {
                    *hop
                }
            }));
            paths.push(self.grounded_path(chain.anchor(), &hops, chain.terminal_class())?);
            hops.clear();
        }
        let entity_terminal = chain.hops().last().is_some_and(|hop| hop.entity_exit);
        Ok(RequiredIntent::checked_paths(
            paths,
            projection,
            entity_terminal,
        )?)
    }

    fn grounded_path(
        &self,
        anchor: EntityId,
        path: &[GroundedHop],
        terminal_class: Option<EntityTypeId>,
    ) -> Result<DeclaredPath, RowPlanError> {
        let first = path.first().expect("grounded chain has an anchor hop");
        let last = path.last().expect("grounded chain has a terminal hop");
        let start = ClaimFields::at(first.occurrence);
        let terminal = ClaimFields::at(last.occurrence);
        let (anchor_field, _) = start.ends(first.entry);
        let (_, output) = terminal.ends(last.entry);
        let mut hops = path.iter().map(|hop| {
            let fields = ClaimFields::at(hop.occurrence);
            let (entry, exit) = fields.ends(hop.entry);
            let mut operand = DeclaredOccurrence::new(fields.scan_claims(
                self.scope,
                Field::optional(fields.subject, ENTITY),
                Some(Field::required(fields.affirmed_actual, ScalarType::Bool)),
            )?)?
            .bind(fields.predicate, predicate_value(hop.sense))?
            .bind(fields.affirmed_actual, Scalar::Bool(true))?;
            if hop == first {
                operand = operand.bind(entry, entity_value(anchor))?;
            }
            if hop.entity_exit {
                operand =
                    operand.constrain(Expr::Not(Box::new(Expr::IsNull(Operand::Field(exit)))))?;
            }
            if hop == last {
                if let Some(from) = self.time.event_from_unix_nanos {
                    let range = TimeRange::new(TimeAxis::Event, Some(from), None)?;
                    operand = operand.time(
                        fields.event,
                        OccurrenceTimePredicate::new(fields.occurrence, range, TimeForm::Interval)?
                            .with_unknown(UnknownTime::Exclude),
                    )?;
                }
            }
            operand.orient(entry, exit)
        });
        let root = hops.next().expect("grounded chain")?;
        let mut declaration = DeclaredHop::declared_path_with_terminal(
            root,
            hops.collect::<Result<Vec<_>, _>>()?,
            PathSemantics::Simple,
            vec![output],
            |endpoint, rows| self.class_filter(endpoint, terminal_class, rows),
        )?;
        if !last.entity_exit {
            declaration = declaration.with_claim_object(terminal.occurrence, terminal.claim);
        }
        for hop in path {
            let fields = ClaimFields::at(hop.occurrence);
            declaration = declaration
                .with_role(fields.occurrence, AnswerRole::Subject, fields.subject)
                .with_role(fields.occurrence, AnswerRole::Object, fields.object)
                .with_role(fields.occurrence, AnswerRole::Predicate, fields.predicate)
                .with_source(fields.occurrence, SourceRequirement::CitingSource);
        }
        let declaration = declaration.with_premise(PremiseRequirement::new(
            start.occurrence,
            start.subject,
            PremiseOperand::new(start.predicate, predicate_value(first.sense)),
            AnswerRole::Entry,
            vec![PremiseOperand::new(anchor_field, entity_value(anchor))].into_boxed_slice(),
            PremiseModality::Actual,
            Box::new([]),
        ));
        Ok(declaration)
    }

    fn grounded_cell(
        &self,
        cell: &GroundedCell,
        projection: CheckedProjection,
    ) -> Result<RequiredIntent, RowPlanError> {
        let fields = ClaimFields::at(cell.occurrence());
        let endpoints = cell.endpoints();
        let constraints = [
            (fields.subject, endpoints.subject()),
            (fields.object, endpoints.object()),
        ];
        let predicate = equal(fields.predicate, predicate_value(cell.sense()));
        let claims = if projection == CheckedProjection::Value {
            filter(self.scope, predicate, fields.scan(self.scope)?)?
        } else {
            filter(
                self.scope,
                Expr::And(Box::new([
                    predicate,
                    equal(fields.affirmed_actual, Scalar::Bool(true)),
                ])),
                fields.scan_claims(
                    self.scope,
                    Field::required(fields.subject, ENTITY),
                    Some(Field::required(fields.affirmed_actual, ScalarType::Bool)),
                )?,
            )?
        };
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
        let both_bound = endpoints.subject().is_some() && endpoints.object().is_some();
        let cardinality = match projection {
            CheckedProjection::List | CheckedProjection::Count => AnswerCardinality::Set,
            CheckedProjection::Value if both_bound => AnswerCardinality::Exists,
            CheckedProjection::Value => AnswerCardinality::Single,
        };
        let mut declaration = AnswerDeclaration::rows([answer], WitnessMultiplicity::Canonical);
        if both_bound {
            declaration.values[0] = AnswerValueSource::Exists {
                witness: fields.claim,
            };
        } else if cell.class().is_none() && answer == fields.object {
            declaration.values[0] = AnswerValueSource::ClaimObject {
                occurrence: fields.occurrence,
                claim: fields.claim,
            };
        }
        declaration.roles.extend([
            (fields.occurrence, AnswerRole::Subject, fields.subject),
            (fields.occurrence, AnswerRole::Object, fields.object),
            (fields.occurrence, AnswerRole::Predicate, fields.predicate),
        ]);
        declaration
            .sources
            .push((fields.occurrence, SourceRequirement::CitingSource));
        declaration.premise = Some(PremiseRequirement::new(
            fields.occurrence,
            fields.subject,
            PremiseOperand::new(fields.predicate, predicate_value(cell.sense())),
            if endpoints.subject().is_some() {
                AnswerRole::Subject
            } else {
                AnswerRole::Object
            },
            constraints
                .into_iter()
                .filter_map(|(field, entity)| {
                    entity.map(|entity| PremiseOperand::new(field, entity_value(entity)))
                })
                .collect(),
            PremiseModality::Actual,
            Box::new([]),
        ));
        let entity_terminal = cell.class().is_some() || answer == fields.subject;
        if projection == CheckedProjection::Count && entity_terminal {
            return Ok(RequiredIntent::count_members(claims, answer, declaration)?);
        }
        let rows = project(self.scope, claims, vec![fields.claim, answer])?;
        let required = if cardinality == AnswerCardinality::Set {
            RequiredProjection::Set
        } else {
            RequiredProjection::Claims
        };
        Ok(RequiredIntent::checked(
            required,
            cardinality,
            vec![(rows, declaration)],
        )?)
    }

    fn cue(&mut self, slots: &RecallSlots, paths: bool) -> Result<CueProjection, RowPlanError> {
        if slots.status() != RecallSlotStatus::Complete
            || slots.subjects().iter().any(|operand| {
                operand.only_unresolved()
                    || matches!(operand.entity(), SlotResolution::Ambiguous(_))
            })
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
        if !paths || !(2..=brain_protocol::MAX_PATH_EDGES).contains(&spans.len()) {
            return Ok(CueProjection::Ranked);
        }
        let mut anchors = BTreeMap::<_, BTreeSet<_>>::new();
        for (index, span) in spans.iter().enumerate() {
            for role in span.roles.iter().filter(|role| role.reaches_entity) {
                anchors
                    .entry((index, role.entity, role.end))
                    .or_default()
                    .insert(role.predicate);
            }
        }

        let mut rows = Vec::new();
        for ((span, entity, end), senses) in anchors {
            let mut path = PathBinding {
                spans,
                entity,
                senses: &senses,
                class,
                hops: vec![Hop { span, end }],
                rows: &mut rows,
            };
            if !self.paths(&mut path, 1 << span)? {
                return Ok(CueProjection::Ranked);
            }
        }
        Ok(if rows.is_empty() {
            CueProjection::Ranked
        } else {
            CueProjection::Paths(rows.into_boxed_slice())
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
                fields.path_scan(self.scope, true)?,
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
        let claims = filter(
            self.scope,
            predicate,
            fields.path_scan(self.scope, span.stated_texts.is_empty())?,
        )?;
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
        let predicate = OccurrenceTimePredicate::new(fields.occurrence, range, TimeForm::Interval)?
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
    affirmed_actual: Var,
}

impl ClaimFields {
    const WIDTH: u32 = 8;

    fn at(span: usize) -> Self {
        let span = span as u32;
        let [claim, subject, object, predicate, label, text, event, affirmed_actual] =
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
            affirmed_actual,
        }
    }

    fn ends(self, end: LinkEnd) -> (Var, Var) {
        match end {
            LinkEnd::Subject => (self.subject, self.object),
            LinkEnd::Object => (self.object, self.subject),
        }
    }

    fn scan(self, scope: QueryScope) -> Result<RowPlan, RowPlanError> {
        self.scan_claims(scope, Field::required(self.subject, ENTITY), None)
    }

    fn path_scan(self, scope: QueryScope, typed: bool) -> Result<RowPlan, RowPlanError> {
        let kind = if typed {
            IdentityType::Relation
        } else {
            IdentityType::Claim
        };
        let source = ReadSource::new(
            if typed {
                ASSERTION_RELATIONS
            } else {
                PATH_LITERAL_CLAIMS
            },
            self.occurrence,
            RowShape::new(vec![
                Field::required(self.claim, ScalarType::Identity(kind)),
                Field::required(self.subject, ENTITY),
                Field::optional(self.object, ENTITY),
                Field::required(self.predicate, ScalarType::Unsigned),
                Field::required(self.label, ScalarType::Text),
                Field::optional(self.text, ScalarType::Text),
                Field::time(
                    self.event,
                    self.occurrence,
                    TimeAxis::Event,
                    TimeForm::Interval,
                ),
            ])?,
            Vec::new(),
        )?;
        RowPlan::new(scope, RowOperator::Scan(source), Vec::new())
    }

    fn scan_claims(
        self,
        scope: QueryScope,
        subject: Field,
        extra: Option<Field>,
    ) -> Result<RowPlan, RowPlanError> {
        let source = ReadSource::new(
            "claims",
            self.occurrence,
            RowShape::new(
                [
                    Field::required(self.claim, ScalarType::Identity(IdentityType::Claim)),
                    subject,
                    Field::optional(self.object, ENTITY),
                    Field::required(self.predicate, ScalarType::Unsigned),
                    Field::required(self.label, ScalarType::Text),
                    Field::optional(self.text, ScalarType::Text),
                    Field::time(
                        self.event,
                        self.occurrence,
                        TimeAxis::Event,
                        TimeForm::Interval,
                    ),
                ]
                .into_iter()
                .chain(extra)
                .collect(),
            )?,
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
