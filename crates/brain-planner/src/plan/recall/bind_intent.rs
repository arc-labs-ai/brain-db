//! Required reads contain checked row plans for one interpretation.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;

use crate::query::{
    AggregateExpr, BranchId, CandidateCoverage, EvidenceProjection, Expr, Field, IdentityType,
    JoinKey, JoinKind, OccurrenceTimePredicate, Operand, PathSemantics, Projection,
    RelationOccurrence, RowOperator, RowPlan, RowPlanError, RowStream, Scalar, ScalarType, Var,
};

use super::{equal, filter, unvisited, CheckedProjection, EventDistinctProjection};
use crate::plan::recall::{SetIntent, SetProjection, MEMBER_TOTAL};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RequiredProjection {
    Claims,
    Path,
    Set,
    Aggregate,
    Event,
}

/// Answer equality compares the typed value tuple, independently of witness identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnswerCardinality {
    Single,
    Exists,
    Set,
    Aggregate,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnswerType {
    Scalar(ScalarType),
    ClaimObject,
    EventKey(EventDistinctProjection),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnswerValueSource {
    Row(Var),
    Exists {
        witness: Var,
    },
    ClaimObject {
        occurrence: RelationOccurrence,
        claim: Var,
    },
    EventKey {
        field: Var,
        projection: EventDistinctProjection,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnswerNulls {
    Required,
    /// Equal typed nulls compare as one key.
    Equal,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AnswerValue {
    source: AnswerValueSource,
    kind: AnswerType,
    nulls: AnswerNulls,
}

impl AnswerValue {
    pub fn source(self) -> AnswerValueSource {
        self.source
    }

    pub fn kind(self) -> AnswerType {
        self.kind
    }

    pub fn nulls(self) -> AnswerNulls {
        self.nulls
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WitnessMultiplicity {
    Canonical,
    /// Distinct versioned witness bundles in canonical proof order.
    Corroborating(NonZeroUsize),
    All,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SourceRequirement {
    Version,
    CitingSource,
    CitingExcerpt,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum AnswerRole {
    Field(Var),
    Entry,
    Exit,
    Subject,
    Object,
    Predicate,
    Member,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct RoleBinding {
    role: AnswerRole,
    field: Field,
}

impl RoleBinding {
    pub fn role(self) -> AnswerRole {
        self.role
    }

    pub fn field(self) -> Field {
        self.field
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct OccurrenceRequirement {
    occurrence: RelationOccurrence,
    roles: Box<[RoleBinding]>,
    time: Box<[(Var, OccurrenceTimePredicate)]>,
    source: SourceRequirement,
}

impl OccurrenceRequirement {
    pub fn occurrence(&self) -> RelationOccurrence {
        self.occurrence
    }

    pub fn roles(&self) -> &[RoleBinding] {
        &self.roles
    }

    pub fn time(&self) -> &[(Var, OccurrenceTimePredicate)] {
        &self.time
    }

    pub fn source(&self) -> SourceRequirement {
        self.source
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PremiseOperand {
    field: Var,
    value: Scalar,
}

impl PremiseOperand {
    pub fn new(field: Var, value: Scalar) -> Self {
        Self { field, value }
    }

    pub fn field(&self) -> Var {
        self.field
    }

    pub fn value(&self) -> &Scalar {
        &self.value
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PremiseModality {
    Actual,
    Any,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PremiseRequirement {
    occurrence: RelationOccurrence,
    subject: Var,
    predicate: PremiseOperand,
    anchor: AnswerRole,
    operands: Box<[PremiseOperand]>,
    modality: PremiseModality,
    rivals: Box<[BranchId]>,
}

impl PremiseRequirement {
    pub fn new(
        occurrence: RelationOccurrence,
        subject: Var,
        predicate: PremiseOperand,
        anchor: AnswerRole,
        operands: Box<[PremiseOperand]>,
        modality: PremiseModality,
        rivals: Box<[BranchId]>,
    ) -> Self {
        Self {
            occurrence,
            subject,
            predicate,
            anchor,
            operands,
            modality,
            rivals,
        }
    }

    pub fn occurrence(&self) -> RelationOccurrence {
        self.occurrence
    }

    pub fn subject(&self) -> Var {
        self.subject
    }

    pub fn predicate(&self) -> &PremiseOperand {
        &self.predicate
    }

    pub fn anchor(&self) -> AnswerRole {
        self.anchor
    }

    pub fn operands(&self) -> &[PremiseOperand] {
        &self.operands
    }

    pub fn modality(&self) -> PremiseModality {
        self.modality
    }

    pub fn rivals(&self) -> &[BranchId] {
        &self.rivals
    }
}

/// The logical derivation admitted by a branch. An OR arm may exhaust empty.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum DerivationRequirement {
    Occurrence(RelationOccurrence),
    All(Box<[Self]>),
    Any(Box<[Self]>),
    Join {
        kind: JoinKind,
        keys: Box<[JoinKey]>,
        left: Box<Self>,
        right: Box<Self>,
    },
}

impl DerivationRequirement {
    pub fn satisfied<E>(
        &self,
        mut has: impl FnMut(RelationOccurrence) -> Result<bool, E>,
    ) -> Result<bool, E> {
        self.evaluate(&mut has)
    }

    fn evaluate<E>(
        &self,
        has: &mut impl FnMut(RelationOccurrence) -> Result<bool, E>,
    ) -> Result<bool, E> {
        match self {
            Self::Occurrence(id) => has(*id),
            Self::All(inputs) => {
                for input in inputs {
                    if !input.evaluate(has)? {
                        return Ok(false);
                    }
                }
                Ok(true)
            }
            Self::Any(inputs) => {
                for input in inputs {
                    if input.evaluate(has)? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            Self::Join { left, right, .. } => Ok(left.evaluate(has)? && right.evaluate(has)?),
        }
    }

    fn requires(&self, occurrence: RelationOccurrence) -> bool {
        match self {
            Self::Occurrence(id) => *id == occurrence,
            Self::All(inputs) => inputs.iter().any(|input| input.requires(occurrence)),
            Self::Any(inputs) => inputs.iter().all(|input| input.requires(occurrence)),
            Self::Join { left, right, .. } => {
                left.requires(occurrence) || right.requires(occurrence)
            }
        }
    }
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReductionRequirement {
    distinct: Box<[Field]>,
    group: Box<[Field]>,
    aggregates: Box<[(Var, AggregateExpr)]>,
}

impl ReductionRequirement {
    pub fn distinct(&self) -> &[Field] {
        &self.distinct
    }

    pub fn group(&self) -> &[Field] {
        &self.group
    }

    pub fn aggregates(&self) -> &[(Var, AggregateExpr)] {
        &self.aggregates
    }
}

#[derive(Debug, Eq, PartialEq)]
pub struct AnswerBranch {
    id: BranchId,
    values: Box<[AnswerValue]>,
    occurrences: Box<[OccurrenceRequirement]>,
    derivation: DerivationRequirement,
    reduction: ReductionRequirement,
    premise: Option<PremiseRequirement>,
    witnesses: WitnessMultiplicity,
}

impl AnswerBranch {
    pub fn id(&self) -> BranchId {
        self.id
    }

    pub fn values(&self) -> &[AnswerValue] {
        &self.values
    }

    pub fn occurrences(&self) -> &[OccurrenceRequirement] {
        &self.occurrences
    }

    pub fn derivation(&self) -> &DerivationRequirement {
        &self.derivation
    }

    pub fn reduction(&self) -> &ReductionRequirement {
        &self.reduction
    }

    pub fn premise(&self) -> Option<&PremiseRequirement> {
        self.premise.as_ref()
    }

    pub fn witnesses(&self) -> WitnessMultiplicity {
        self.witnesses
    }
}

#[derive(Debug, Eq, PartialEq)]
pub struct AnswerRequirements {
    cardinality: AnswerCardinality,
    branches: Box<[AnswerBranch]>,
}

impl AnswerRequirements {
    pub fn cardinality(&self) -> AnswerCardinality {
        self.cardinality
    }

    pub fn branches(&self) -> &[AnswerBranch] {
        &self.branches
    }

    pub fn branch(&self, id: BranchId) -> Option<&AnswerBranch> {
        self.branches.get(id.0 as usize)
    }
}

/// An unchecked logical answer arm. A required intent validates it against its row plan.
pub struct AnswerDeclaration {
    pub values: Vec<AnswerValueSource>,
    pub roles: Vec<(RelationOccurrence, AnswerRole, Var)>,
    pub sources: Vec<(RelationOccurrence, SourceRequirement)>,
    pub premise: Option<PremiseRequirement>,
    pub witnesses: WitnessMultiplicity,
}

impl AnswerDeclaration {
    pub fn rows(values: impl IntoIterator<Item = Var>, witnesses: WitnessMultiplicity) -> Self {
        Self {
            values: values.into_iter().map(AnswerValueSource::Row).collect(),
            roles: Vec::new(),
            sources: Vec::new(),
            premise: None,
            witnesses,
        }
    }
}

#[derive(Debug, Eq, PartialEq)]
pub struct RequiredIntent {
    projection: RequiredProjection,
    alternatives: Box<[RowPlan]>,
    answer: AnswerRequirements,
}

#[derive(Debug, thiserror::Error)]
pub enum IntentError {
    #[error(transparent)]
    Rows(#[from] RowPlanError),
    #[error("a required interpretation needs at least one alternative")]
    Empty,
    #[error("required alternatives must agree in scope, output and exact coverage")]
    AlternativeContract,
    #[error("a required answer must bind at least one value")]
    MissingAnswer,
    #[error("evidence must cover every occurrence in the required derivation")]
    EvidenceCoverage,
    #[error("the required cardinality does not match the row reduction")]
    Cardinality,
    #[error("unknown or repeated role {1:?} in occurrence {0:?}")]
    Role(RelationOccurrence, AnswerRole),
    #[error("invalid answer value source {0:?}")]
    Value(AnswerValueSource),
    #[error("invalid premise binding in occurrence {0:?}")]
    Premise(RelationOccurrence),
    #[error("union arms must be declared by the binding")]
    UndeclaredUnion,
    #[error("a declared operand must read exactly one relation occurrence")]
    OperandOccurrence,
    #[error("relation occurrence {0:?} is repeated in the ordered path")]
    RepeatedOccurrence(RelationOccurrence),
}

impl From<IntentError> for RowPlanError {
    fn from(error: IntentError) -> Self {
        match error {
            IntentError::Rows(error) => error,
            _ => Self::InvalidAnswerRequirements,
        }
    }
}

impl RequiredIntent {
    /// Each input is an explicitly declared disjunct of the same interpretation.
    pub fn new(
        projection: RequiredProjection,
        alternatives: Vec<RowPlan>,
    ) -> Result<Self, IntentError> {
        let cardinality = match projection {
            RequiredProjection::Claims => AnswerCardinality::Set,
            RequiredProjection::Path => AnswerCardinality::Single,
            RequiredProjection::Set | RequiredProjection::Event => AnswerCardinality::Set,
            RequiredProjection::Aggregate => AnswerCardinality::Aggregate,
        };
        let alternatives = alternatives
            .into_iter()
            .map(|plan| {
                let declaration = AnswerDeclaration::rows(
                    plan.contract()
                        .shape()
                        .fields()
                        .iter()
                        .map(|field| field.var()),
                    WitnessMultiplicity::All,
                );
                (plan, declaration)
            })
            .collect();
        Self::checked(projection, cardinality, alternatives)
    }

    pub fn one(projection: RequiredProjection, plan: RowPlan) -> Result<Self, RowPlanError> {
        Ok(Self::new(projection, vec![plan])?)
    }

    pub fn checked(
        projection: RequiredProjection,
        cardinality: AnswerCardinality,
        alternatives: Vec<(RowPlan, AnswerDeclaration)>,
    ) -> Result<Self, IntentError> {
        Self::build(projection, cardinality, alternatives, false)
    }

    /// Set and event binders own the declaration of disjunctions below semantic reduction.
    pub fn reduced(
        projection: RequiredProjection,
        cardinality: AnswerCardinality,
        plan: RowPlan,
        declaration: AnswerDeclaration,
    ) -> Result<Self, IntentError> {
        Self::build(projection, cardinality, vec![(plan, declaration)], true)
    }

    fn build(
        projection: RequiredProjection,
        cardinality: AnswerCardinality,
        alternatives: Vec<(RowPlan, AnswerDeclaration)>,
        declared_union: bool,
    ) -> Result<Self, IntentError> {
        let first = alternatives.first().ok_or(IntentError::Empty)?.0.contract();
        if (cardinality == AnswerCardinality::Aggregate && alternatives.len() != 1)
            || alternatives.iter().any(|(plan, _)| {
                let contract = plan.contract();
                contract.scope() != first.scope()
                    || contract.shape().fields().len() != first.shape().fields().len()
                    || contract.stream() != &RowStream::Projected
                    || contract.coverage() != CandidateCoverage::Exact
                    || contract.is_display_limited()
                    || contract.occurrences().is_empty()
            })
        {
            return Err(IntentError::AlternativeContract);
        }
        let mut branches = Vec::with_capacity(alternatives.len());
        for (id, (plan, declaration)) in alternatives.iter().enumerate() {
            let id = BranchId(u32::try_from(id).map_err(|_| IntentError::AlternativeContract)?);
            let branch = check_branch(id, plan, declaration, cardinality, declared_union)?;
            if let Some(first) = branches.first() {
                let first: &AnswerBranch = first;
                if !first
                    .values
                    .iter()
                    .map(|value| (value.kind, value.nulls))
                    .eq(branch.values.iter().map(|value| (value.kind, value.nulls)))
                {
                    return Err(IntentError::AlternativeContract);
                }
            }
            if branch.premise.as_ref().is_some_and(|premise| {
                premise
                    .rivals
                    .iter()
                    .any(|rival| *rival == id || rival.0 as usize >= alternatives.len())
            }) {
                return Err(IntentError::Premise(
                    branch.premise.as_ref().expect("checked premise").occurrence,
                ));
            }
            branches.push(branch);
        }
        Ok(Self {
            projection,
            alternatives: alternatives.into_iter().map(|(plan, _)| plan).collect(),
            answer: AnswerRequirements {
                cardinality,
                branches: branches.into_boxed_slice(),
            },
        })
    }

    pub fn projection(&self) -> RequiredProjection {
        self.projection
    }

    pub fn alternatives(&self) -> &[RowPlan] {
        &self.alternatives
    }

    pub fn answer_requirements(&self) -> &AnswerRequirements {
        &self.answer
    }

    pub fn into_alternatives(self) -> Box<[RowPlan]> {
        self.alternatives
    }

    /// Count the distinct entity endpoints of one complete population.
    pub fn count_members(
        rows: RowPlan,
        member: Var,
        mut declaration: AnswerDeclaration,
    ) -> Result<Self, IntentError> {
        let plan = SetIntent::new(
            vec![rows],
            vec![],
            vec![member],
            SetProjection::Count {
                output: MEMBER_TOTAL,
                present: Some(member),
            },
        )?
        .into_plan(vec![])?;
        declaration.values = vec![AnswerValueSource::Row(MEMBER_TOTAL)];
        Self::reduced(
            RequiredProjection::Aggregate,
            AnswerCardinality::Aggregate,
            plan,
            declaration,
        )
    }
}

fn check_branch(
    id: BranchId,
    plan: &RowPlan,
    declaration: &AnswerDeclaration,
    cardinality: AnswerCardinality,
    declared_union: bool,
) -> Result<AnswerBranch, IntentError> {
    let RowOperator::Project(projection) = plan.operator() else {
        return Err(IntentError::AlternativeContract);
    };
    let input = &plan.inputs()[0];
    let mut sources = BTreeMap::new();
    let derivation = inspect(input, &mut sources, declared_union)?;
    let order = match &projection.evidence {
        EvidenceProjection::All => input.contract().occurrences(),
        EvidenceProjection::Occurrences(order) => order,
        EvidenceProjection::None => return Err(IntentError::EvidenceCoverage),
    };
    if order.len() != sources.len()
        || order.iter().copied().collect::<BTreeSet<_>>().len() != sources.len()
    {
        return Err(IntentError::EvidenceCoverage);
    }
    let mut times = BTreeMap::new();
    collect_time(input, &mut times);
    let mut occurrences = Vec::with_capacity(order.len());
    for &occurrence in order {
        let source = sources
            .get(&occurrence)
            .ok_or(RowPlanError::UnboundOccurrence(occurrence))?;
        let mut roles = source
            .shape()
            .fields()
            .iter()
            .map(|&field| RoleBinding {
                role: AnswerRole::Field(field.var()),
                field,
            })
            .collect::<Vec<_>>();
        let mut names = BTreeSet::new();
        for &(_, role, var) in declaration
            .roles
            .iter()
            .filter(|binding| binding.0 == occurrence)
        {
            if matches!(role, AnswerRole::Field(_)) || !names.insert(role) {
                return Err(IntentError::Role(occurrence, role));
            }
            roles.push(RoleBinding {
                role,
                field: source
                    .shape()
                    .field(var)
                    .map_err(|_| IntentError::Role(occurrence, role))?,
            });
        }
        let time = times.remove(&occurrence).unwrap_or_default();
        let source = declaration
            .sources
            .iter()
            .find(|binding| binding.0 == occurrence)
            .map_or(SourceRequirement::Version, |binding| binding.1);
        occurrences.push(OccurrenceRequirement {
            occurrence,
            roles: roles.into_boxed_slice(),
            time: time.into_boxed_slice(),
            source,
        });
    }
    for &occurrence in declaration
        .roles
        .iter()
        .map(|binding| &binding.0)
        .chain(declaration.sources.iter().map(|binding| &binding.0))
    {
        if !sources.contains_key(&occurrence) {
            return Err(RowPlanError::UnboundOccurrence(occurrence).into());
        }
    }
    if declaration
        .sources
        .iter()
        .map(|binding| binding.0)
        .collect::<BTreeSet<_>>()
        .len()
        != declaration.sources.len()
    {
        return Err(IntentError::AlternativeContract);
    }
    let values = declaration
        .values
        .iter()
        .map(|&source| answer_value(plan, &sources, source))
        .collect::<Result<Box<_>, _>>()?;
    if values.is_empty() {
        return Err(IntentError::MissingAnswer);
    }
    let reduction = reduction(input)?;
    if (cardinality == AnswerCardinality::Aggregate) == reduction.aggregates.is_empty()
        || (cardinality == AnswerCardinality::Exists
            && !matches!(
                values.as_ref(),
                [AnswerValue {
                    source: AnswerValueSource::Exists { .. },
                    ..
                }]
            ))
        || (cardinality != AnswerCardinality::Exists
            && values
                .iter()
                .any(|value| matches!(value.source, AnswerValueSource::Exists { .. })))
        || (!reduction.aggregates.is_empty()
            && reduction.aggregates.iter().any(|(output, _)| {
                !values
                    .iter()
                    .any(|value| value.source == AnswerValueSource::Row(*output))
            }))
    {
        return Err(IntentError::Cardinality);
    }
    for value in values.iter() {
        if let AnswerValueSource::ClaimObject { occurrence, .. } = value.source {
            if !derivation.requires(occurrence) {
                return Err(IntentError::Value(value.source));
            }
        }
    }
    if let Some(premise) = &declaration.premise {
        if !derivation.requires(premise.occurrence) {
            return Err(IntentError::Premise(premise.occurrence));
        }
        check_premise(input, &occurrences, premise)?;
    }
    Ok(AnswerBranch {
        id,
        values,
        occurrences: occurrences.into_boxed_slice(),
        derivation,
        reduction,
        premise: declaration.premise.clone(),
        witnesses: declaration.witnesses,
    })
}

fn answer_value(
    plan: &RowPlan,
    sources: &BTreeMap<RelationOccurrence, &crate::query::ReadSource>,
    source: AnswerValueSource,
) -> Result<AnswerValue, IntentError> {
    let field = |var| {
        plan.contract()
            .shape()
            .field(var)
            .map_err(|_| IntentError::Value(source))
    };
    let (kind, nullable) = match source {
        AnswerValueSource::Row(var) => {
            let field = field(var)?;
            (AnswerType::Scalar(field.scalar_type()), field.nullable())
        }
        AnswerValueSource::Exists { witness } => {
            if field(witness)?.nullable() {
                return Err(IntentError::Value(source));
            }
            (AnswerType::Scalar(ScalarType::Bool), false)
        }
        AnswerValueSource::ClaimObject { occurrence, claim } => {
            let ty = ScalarType::Identity(IdentityType::Claim);
            let stored = sources
                .get(&occurrence)
                .and_then(|source| source.shape().field(claim).ok());
            if !stored.is_some_and(|stored| stored.scalar_type() == ty && !stored.nullable()) {
                return Err(IntentError::Value(source));
            }
            (AnswerType::ClaimObject, false)
        }
        AnswerValueSource::EventKey {
            field: var,
            projection,
        } => {
            let field = field(var)?;
            if field.scalar_type() != ScalarType::Bytes || field.nullable() {
                return Err(IntentError::Value(source));
            }
            (AnswerType::EventKey(projection), false)
        }
    };
    Ok(AnswerValue {
        source,
        kind,
        nulls: if nullable {
            AnswerNulls::Equal
        } else {
            AnswerNulls::Required
        },
    })
}

fn inspect<'a>(
    plan: &'a RowPlan,
    sources: &mut BTreeMap<RelationOccurrence, &'a crate::query::ReadSource>,
    declared_union: bool,
) -> Result<DerivationRequirement, IntentError> {
    match plan.operator() {
        RowOperator::Seek { source, .. } | RowOperator::Scan(source) => {
            let occurrence = source.occurrence();
            if sources.insert(occurrence, source).is_some() {
                return Err(IntentError::RepeatedOccurrence(occurrence));
            }
            Ok(DerivationRequirement::Occurrence(occurrence))
        }
        RowOperator::TopK { .. } | RowOperator::Rank { .. } | RowOperator::Fuse { .. } => {
            Err(IntentError::AlternativeContract)
        }
        RowOperator::UnionAll if !declared_union => Err(IntentError::UndeclaredUnion),
        RowOperator::UnionAll => {
            let mut arms = Vec::with_capacity(plan.inputs().len());
            for arm in plan.inputs() {
                arms.push(inspect(arm, sources, false)?);
            }
            Ok(DerivationRequirement::Any(arms.into_boxed_slice()))
        }
        RowOperator::Join { kind, keys, .. } => {
            let [left, right] = plan.inputs() else {
                return Err(RowPlanError::Arity.into());
            };
            Ok(DerivationRequirement::Join {
                kind: *kind,
                keys: keys.clone(),
                left: Box::new(inspect(left, sources, declared_union)?),
                right: Box::new(inspect(right, sources, declared_union)?),
            })
        }
        _ => match plan.inputs() {
            [input] => inspect(input, sources, declared_union),
            inputs => Ok(DerivationRequirement::All(
                inputs
                    .iter()
                    .map(|input| inspect(input, sources, declared_union))
                    .collect::<Result<_, _>>()?,
            )),
        },
    }
}

type OccurrenceTimes = BTreeMap<RelationOccurrence, Vec<(Var, OccurrenceTimePredicate)>>;

fn collect_time(plan: &RowPlan, times: &mut OccurrenceTimes) {
    fn collect(expr: &Expr, times: &mut OccurrenceTimes) {
        match expr {
            Expr::OccurrenceTime(predicate, var) => {
                times
                    .entry(predicate.occurrence())
                    .or_default()
                    .push((*var, *predicate));
            }
            Expr::And(expressions) => {
                for expr in expressions.iter() {
                    collect(expr, times);
                }
            }
            _ => {}
        }
    }
    match plan.operator() {
        RowOperator::Filter(expr)
        | RowOperator::Join {
            residual: Some(expr),
            ..
        } => collect(expr, times),
        _ => {}
    }
    for input in plan.inputs() {
        collect_time(input, times);
    }
}

fn reduction(mut plan: &RowPlan) -> Result<ReductionRequirement, RowPlanError> {
    let mut result = ReductionRequirement {
        distinct: Box::new([]),
        group: Box::new([]),
        aggregates: Box::new([]),
    };
    while let [input] = plan.inputs() {
        let fields = |vars: &[Var]| -> Result<Box<[Field]>, RowPlanError> {
            vars.iter()
                .map(|var| {
                    input
                        .contract()
                        .shape()
                        .field(*var)
                        .map_err(RowPlanError::from)
                })
                .collect()
        };
        match plan.operator() {
            RowOperator::Aggregate { group, values } if result.aggregates.is_empty() => {
                result.group = fields(group)?;
                result.aggregates = values.clone();
            }
            RowOperator::Distinct(keys) => {
                result.distinct = fields(keys)?;
                break;
            }
            RowOperator::Order(_) | RowOperator::Filter(_) => {}
            _ => break,
        }
        plan = input;
    }
    Ok(result)
}

fn check_premise(
    plan: &RowPlan,
    occurrences: &[OccurrenceRequirement],
    premise: &PremiseRequirement,
) -> Result<(), IntentError> {
    let error = || IntentError::Premise(premise.occurrence);
    let occurrence = occurrences
        .iter()
        .find(|occurrence| occurrence.occurrence == premise.occurrence)
        .ok_or_else(error)?;
    let role = |name| {
        occurrence
            .roles
            .iter()
            .find(|binding| binding.role == name)
            .map(|binding| binding.field)
    };
    let entity = ScalarType::Identity(IdentityType::Entity);
    let anchor = role(premise.anchor)
        .filter(|field| field.scalar_type() == entity)
        .ok_or_else(error)?;
    if occurrence.source == SourceRequirement::Version
        || !role(AnswerRole::Subject)
            .is_some_and(|field| field.var() == premise.subject && field.scalar_type() == entity)
        || !matches!(
            premise.anchor,
            AnswerRole::Subject | AnswerRole::Object | AnswerRole::Entry | AnswerRole::Exit
        )
        || !role(AnswerRole::Predicate).is_some_and(|field| {
            field.var() == premise.predicate.field
                && matches!(
                    field.scalar_type(),
                    ScalarType::Unsigned
                        | ScalarType::Text
                        | ScalarType::Identity(IdentityType::Relation)
                )
        })
        || !premise
            .operands
            .iter()
            .any(|operand| operand.field == anchor.var())
        || !std::iter::once(&premise.predicate)
            .chain(&premise.operands)
            .all(|operand| {
                role(AnswerRole::Field(operand.field))
                    .is_some_and(|field| field.scalar_type() == operand.value.scalar_type())
                    && !operand.value.is_null()
                    && constrains(plan, operand)
            })
    {
        return Err(error());
    }
    Ok(())
}

fn constrains(plan: &RowPlan, operand: &PremiseOperand) -> bool {
    fn matches_equality(expr: &Expr, operand: &PremiseOperand) -> bool {
        match expr {
            Expr::Compare(
                crate::query::Comparison::Equal,
                Operand::Field(var),
                Operand::Literal(value),
            )
            | Expr::Compare(
                crate::query::Comparison::Equal,
                Operand::Literal(value),
                Operand::Field(var),
            ) => (*var, value) == (operand.field, &operand.value),
            Expr::And(expressions) => expressions
                .iter()
                .any(|expr| matches_equality(expr, operand)),
            _ => false,
        }
    }
    let bound_key = |(var, value): &(Var, Scalar)| (*var, value) == (operand.field, &operand.value);
    match plan.operator() {
        RowOperator::Seek { constraint, .. } => match constraint {
            crate::query::SeekConstraint::Prefix(prefix)
            | crate::query::SeekConstraint::Range { prefix, .. } => prefix.iter().any(bound_key),
            _ => false,
        },
        RowOperator::Filter(expr) if matches_equality(expr, operand) => true,
        RowOperator::UnionAll => plan.inputs().iter().all(|input| constrains(input, operand)),
        _ => plan.inputs().iter().any(|input| constrains(input, operand)),
    }
}

/// The source and constraints of a single, explicitly identified relation occurrence.
pub struct DeclaredOccurrence {
    rows: RowPlan,
    id: RelationOccurrence,
}

impl DeclaredOccurrence {
    pub fn new(rows: RowPlan) -> Result<Self, IntentError> {
        let &[id] = rows.contract().occurrences() else {
            return Err(IntentError::OperandOccurrence);
        };
        if !matches!(
            rows.operator(),
            RowOperator::Scan(_) | RowOperator::Seek { .. }
        ) {
            return Err(IntentError::OperandOccurrence);
        }
        Ok(Self { rows, id })
    }

    pub fn constrain(mut self, predicate: Expr) -> Result<Self, RowPlanError> {
        self.rows = filter(self.rows.contract().scope(), predicate, self.rows)?;
        Ok(self)
    }

    /// Equality binds a declared endpoint, predicate, class, literal, polarity, or modality.
    pub fn bind(self, field: Var, value: Scalar) -> Result<Self, RowPlanError> {
        self.constrain(equal(field, value))
    }

    pub fn time(
        self,
        field: Var,
        predicate: OccurrenceTimePredicate,
    ) -> Result<Self, RowPlanError> {
        self.constrain(Expr::OccurrenceTime(predicate, field))
    }

    pub fn into_rows(self) -> RowPlan {
        self.rows
    }

    pub fn orient(self, entry: Var, exit: Var) -> Result<DeclaredHop, RowPlanError> {
        let shape = self.rows.contract().shape();
        let identity = ScalarType::Identity(IdentityType::Entity);
        identity.require(shape.field(entry)?.scalar_type())?;
        let exit_field = shape.field(exit)?;
        if entry == exit {
            return Err(RowPlanError::InvalidExpansion);
        }
        Ok(DeclaredHop {
            operand: self,
            entry,
            exit,
            exit_field,
        })
    }
}

/// Ordered path operands carry their own explicit entry and exit roles.
pub struct DeclaredHop {
    operand: DeclaredOccurrence,
    entry: Var,
    exit: Var,
    exit_field: Field,
}

/// An ordered path and its declared endpoint roles over the same row plan.
pub struct DeclaredPath {
    plan: RowPlan,
    answer: AnswerDeclaration,
}

impl DeclaredPath {
    pub fn into_rows(self) -> RowPlan {
        self.plan
    }

    pub fn with_source(
        mut self,
        occurrence: RelationOccurrence,
        source: SourceRequirement,
    ) -> Self {
        self.answer.sources.push((occurrence, source));
        self
    }

    pub fn with_role(
        mut self,
        occurrence: RelationOccurrence,
        role: AnswerRole,
        field: Var,
    ) -> Self {
        self.answer.roles.push((occurrence, role, field));
        self
    }

    pub fn with_claim_object(mut self, occurrence: RelationOccurrence, claim: Var) -> Self {
        self.answer.values = vec![AnswerValueSource::ClaimObject { occurrence, claim }];
        self
    }

    pub fn with_premise(mut self, premise: PremiseRequirement) -> Self {
        self.answer.premise = Some(premise);
        self
    }
}

impl RequiredIntent {
    pub fn checked_paths(
        mut paths: Vec<DeclaredPath>,
        projection: CheckedProjection,
        entity_terminal: bool,
    ) -> Result<Self, IntentError> {
        if projection == CheckedProjection::Value {
            return Self::paths(paths, WitnessMultiplicity::Canonical);
        }
        if projection == CheckedProjection::Count && entity_terminal && paths.len() == 1 {
            let path = paths.pop().expect("one declared path");
            let (operator, inputs) = path.plan.into_parts();
            let (RowOperator::Project(project), Ok(inputs)) =
                (operator, <Box<[RowPlan; 1]>>::try_from(inputs))
            else {
                return Err(IntentError::AlternativeContract);
            };
            let [member] = *project.values else {
                return Err(IntentError::AlternativeContract);
            };
            let [rows] = *inputs;
            return Self::count_members(rows, member, path.answer);
        }
        // The exact answer set deduplicates typed terminals across inverse
        // alternatives. Counts over that set must not sum per-arm counts.
        Self::checked(
            RequiredProjection::Set,
            AnswerCardinality::Set,
            paths
                .into_iter()
                .map(|path| (path.plan, path.answer))
                .collect(),
        )
    }

    pub fn paths(
        paths: impl IntoIterator<Item = DeclaredPath>,
        witnesses: WitnessMultiplicity,
    ) -> Result<Self, IntentError> {
        Self::checked(
            RequiredProjection::Path,
            AnswerCardinality::Single,
            paths
                .into_iter()
                .map(|path| {
                    let mut answer = path.answer;
                    answer.witnesses = witnesses;
                    (path.plan, answer)
                })
                .collect(),
        )
    }
}

impl DeclaredHop {
    pub fn path(
        first: Self,
        rest: impl IntoIterator<Item = Self>,
        semantics: PathSemantics,
        values: Vec<Var>,
    ) -> Result<RowPlan, IntentError> {
        Ok(Self::declared_path(first, rest, semantics, values)?.into_rows())
    }

    pub fn declared_path(
        first: Self,
        rest: impl IntoIterator<Item = Self>,
        semantics: PathSemantics,
        values: Vec<Var>,
    ) -> Result<DeclaredPath, IntentError> {
        Self::declared_path_with_terminal(first, rest, semantics, values, |_, rows| Ok(rows))
    }

    /// Apply a constraint to the joined terminal endpoint before projecting the path proof.
    pub fn declared_path_with_terminal(
        first: Self,
        rest: impl IntoIterator<Item = Self>,
        semantics: PathSemantics,
        values: Vec<Var>,
        qualify: impl FnOnce(Var, RowPlan) -> Result<RowPlan, RowPlanError>,
    ) -> Result<DeclaredPath, IntentError> {
        let mut answer =
            AnswerDeclaration::rows(values.iter().copied(), WitnessMultiplicity::Canonical);
        first.declare_roles(&mut answer);
        let scope = first.operand.rows.contract().scope();
        let mut seen = BTreeSet::from([first.operand.id]);
        let mut occurrences = vec![first.operand.id];
        let mut visited = vec![first.entry];
        let identity = ScalarType::Identity(IdentityType::Entity);
        let mut endpoint = first.exit;
        let mut endpoint_type = first.exit_field.scalar_type();
        let first_check = first.path_check(semantics, &visited);
        let mut rows = first.operand.rows;
        if let Some(check) = first_check {
            rows = filter(scope, check, rows)?;
        }
        visited.push(endpoint);
        for hop in rest {
            identity
                .require(endpoint_type)
                .map_err(RowPlanError::from)?;
            if !seen.insert(hop.operand.id) {
                return Err(IntentError::RepeatedOccurrence(hop.operand.id));
            }
            hop.declare_roles(&mut answer);
            occurrences.push(hop.operand.id);
            rows = RowPlan::new(
                scope,
                RowOperator::Join {
                    kind: JoinKind::Inner,
                    keys: Box::new([JoinKey {
                        left: endpoint,
                        right: hop.entry,
                    }]),
                    residual: hop.path_check(semantics, &visited),
                },
                vec![rows, hop.operand.rows],
            )?;
            endpoint = hop.exit;
            endpoint_type = hop.exit_field.scalar_type();
            visited.push(endpoint);
        }
        let rows = qualify(endpoint, rows)?;
        occurrences.extend(
            rows.contract()
                .occurrences()
                .iter()
                .copied()
                .filter(|occurrence| !seen.contains(occurrence)),
        );
        let plan = RowPlan::new(
            scope,
            RowOperator::Project(Projection {
                values: values.into_boxed_slice(),
                premise: Box::new([]),
                evidence: EvidenceProjection::Occurrences(occurrences.into_boxed_slice()),
            }),
            vec![rows],
        )?;
        Ok(DeclaredPath { plan, answer })
    }

    fn declare_roles(&self, answer: &mut AnswerDeclaration) {
        let occurrence = self.operand.id;
        answer.roles.extend([
            (occurrence, AnswerRole::Entry, self.entry),
            (occurrence, AnswerRole::Exit, self.exit),
        ]);
    }

    fn path_check(&self, semantics: PathSemantics, visited: &[Var]) -> Option<Expr> {
        if semantics != PathSemantics::Simple
            || self.exit_field.scalar_type() != ScalarType::Identity(IdentityType::Entity)
        {
            return None;
        }
        let fresh = unvisited(self.exit, visited);
        if self.exit_field.nullable() {
            Some(Expr::Or(Box::new([
                Expr::IsNull(Operand::Field(self.exit)),
                fresh,
            ])))
        } else {
            Some(fresh)
        }
    }
}
