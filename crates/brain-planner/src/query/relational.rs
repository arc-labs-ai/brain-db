use std::cmp::Ordering;
use std::collections::BTreeSet;
use std::num::{NonZeroU32, NonZeroUsize};
use std::ops::Bound;
use std::sync::Arc;

use super::super::scope::QueryScope;
use super::{BindingError, Expr, Field, RelationOccurrence, RowShape, Scalar, ScalarType, Var};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Direction {
    Forward,
    Reverse,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PathSemantics {
    Simple,
    Walk,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Depth {
    min: usize,
    max: usize,
}

impl Depth {
    pub fn new(min: usize, max: usize, grant: NonZeroUsize) -> Result<Self, RowPlanError> {
        if min > max || max > grant.get() {
            return Err(RowPlanError::InvalidDepth);
        }
        Ok(Self { min, max })
    }

    pub fn bounds(self) -> (usize, usize) {
        (self.min, self.max)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct JoinKey {
    pub left: Var,
    pub right: Var,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum JoinKind {
    Inner,
    Semi,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Expansion {
    pub seed: Var,
    pub from: Var,
    pub to: Var,
    pub endpoint: Var,
    pub direction: Direction,
    pub depth: Depth,
    pub paths: PathSemantics,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AggregateExpr {
    Count { value: Option<Var> },
    Min(Var),
    Max(Var),
}

impl AggregateExpr {
    fn field(self, shape: &RowShape, output: Var) -> Result<Field, BindingError> {
        match self {
            Self::Count { value } => {
                if let Some(var) = value {
                    shape.field(var)?;
                }
                Ok(Field::required(output, ScalarType::Unsigned))
            }
            Self::Min(var) | Self::Max(var) => {
                let kind = shape.field(var)?.scalar_type();
                kind.require_orderable()?;
                Ok(Field::optional(output, kind))
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SortDirection {
    Ascending,
    Descending,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum NullOrder {
    First,
    Last,
}

/// Rows equal on all declared keys are ordered by immutable row identity.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SortKey {
    pub var: Var,
    pub direction: SortDirection,
    pub nulls: NullOrder,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum EvidenceProjection {
    None,
    All,
    Occurrences(Box<[RelationOccurrence]>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Projection {
    pub values: Box<[Var]>,
    pub premise: Box<[Expr]>,
    pub evidence: EvidenceProjection,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SeekConstraint {
    Empty,
    Prefix(Box<[(Var, Scalar)]>),
    Range {
        prefix: Box<[(Var, Scalar)]>,
        field: Var,
        lower: Bound<Scalar>,
        upper: Bound<Scalar>,
    },
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ReadSource {
    name: Box<str>,
    occurrence: RelationOccurrence,
    shape: Arc<RowShape>,
    order: Arc<[SortKey]>,
}

impl ReadSource {
    pub fn new(
        name: impl Into<Box<str>>,
        occurrence: RelationOccurrence,
        shape: RowShape,
        order: Vec<SortKey>,
    ) -> Result<Self, RowPlanError> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(RowPlanError::UnnamedSource);
        }
        for field in shape.fields() {
            if field.occurrence().is_some_and(|owner| owner != occurrence) {
                return Err(BindingError::TimeFieldOccurrence {
                    field: field.var(),
                    occurrence,
                }
                .into());
            }
        }
        check_order(&shape, &order)?;
        Ok(Self {
            name,
            occurrence,
            shape: Arc::new(shape),
            order: order.into(),
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn occurrence(&self) -> RelationOccurrence {
        self.occurrence
    }

    pub fn shape(&self) -> &RowShape {
        &self.shape
    }

    pub fn order(&self) -> &[SortKey] {
        &self.order
    }

    fn check_seek(&self, constraint: &SeekConstraint) -> Result<(), RowPlanError> {
        let prefix = match constraint {
            SeekConstraint::Empty => return Ok(()),
            SeekConstraint::Prefix(prefix) if prefix.is_empty() => {
                return Err(RowPlanError::SeekKey);
            }
            SeekConstraint::Prefix(prefix) | SeekConstraint::Range { prefix, .. } => prefix,
        };
        for (position, (var, value)) in prefix.iter().enumerate() {
            self.check_key(position, *var, value)?;
        }
        if let SeekConstraint::Range {
            field,
            lower,
            upper,
            ..
        } = constraint
        {
            if self.order.get(prefix.len()).map(|key| key.var) != Some(*field) {
                return Err(RowPlanError::SeekKey);
            }
            for bound in [lower, upper] {
                if let Bound::Included(value) | Bound::Excluded(value) = bound {
                    self.check_key(prefix.len(), *field, value)?;
                }
            }
            match (lower, upper) {
                (Bound::Included(first), Bound::Included(last)) => {
                    if first.compare(last)? == Some(Ordering::Greater) {
                        return Err(BindingError::InvalidRange.into());
                    }
                }
                (
                    Bound::Included(first) | Bound::Excluded(first),
                    Bound::Included(last) | Bound::Excluded(last),
                ) => {
                    if first.compare(last)? != Some(Ordering::Less) {
                        return Err(BindingError::InvalidRange.into());
                    }
                }
                (Bound::Unbounded, Bound::Unbounded) if prefix.is_empty() => {
                    return Err(RowPlanError::SeekKey);
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn check_key(&self, position: usize, var: Var, value: &Scalar) -> Result<(), RowPlanError> {
        if self.order.get(position).map(|key| key.var) != Some(var) {
            return Err(RowPlanError::SeekKey);
        }
        let field = self.shape.field(var)?;
        field.scalar_type().require(value.scalar_type())?;
        value.require_derived()?;
        if value.is_null() {
            return Err(BindingError::NullBinding(var).into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CandidateCoverage {
    Exact,
    Approximate,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TopKScope {
    /// The limit is part of the query's relational semantics.
    Query,
    /// The limit is for output display and cannot feed complete-set operators.
    Display,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RowOperator {
    Scan(ReadSource),
    Seek {
        source: ReadSource,
        constraint: SeekConstraint,
    },
    Filter(Expr),
    Expand(Expansion),
    Join {
        kind: JoinKind,
        keys: Box<[JoinKey]>,
        residual: Option<Expr>,
    },
    UnionAll,
    Distinct(Box<[Var]>),
    Aggregate {
        group: Box<[Var]>,
        values: Box<[(Var, AggregateExpr)]>,
    },
    Order(Box<[SortKey]>),
    TopK {
        keys: Box<[SortKey]>,
        limit: NonZeroUsize,
        scope: TopKScope,
    },
    Rank {
        keys: Box<[SortKey]>,
        identity: Box<[Var]>,
        coverage: CandidateCoverage,
    },
    Fuse {
        rrf_k: NonZeroU32,
        candidate_limit: NonZeroUsize,
    },
    Project(Projection),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum RowStream {
    Rows,
    Ranked(Arc<[Var]>),
    Projected,
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Coverage {
    approximate: bool,
    display_limited: bool,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RowContract {
    name: &'static str,
    scope: QueryScope,
    shape: Arc<RowShape>,
    stream: RowStream,
    order: Arc<[SortKey]>,
    occurrences: Arc<[RelationOccurrence]>,
    coverage: Coverage,
}

impl RowContract {
    pub fn name(&self) -> &'static str {
        self.name
    }

    pub fn scope(&self) -> QueryScope {
        self.scope
    }

    pub fn shape(&self) -> &Arc<RowShape> {
        &self.shape
    }

    pub fn stream(&self) -> &RowStream {
        &self.stream
    }

    pub fn with_read_order(mut self, source: &ReadSource) -> Self {
        self.order = Arc::clone(&source.order);
        self
    }

    pub fn order(&self) -> &[SortKey] {
        &self.order
    }

    pub fn occurrences(&self) -> &[RelationOccurrence] {
        &self.occurrences
    }

    pub fn coverage(&self) -> CandidateCoverage {
        if self.coverage.approximate {
            CandidateCoverage::Approximate
        } else {
            CandidateCoverage::Exact
        }
    }

    pub fn is_display_limited(&self) -> bool {
        self.coverage.display_limited
    }

    fn require_complete_set(&self) -> Result<(), RowPlanError> {
        if self.coverage.display_limited || self.coverage.approximate {
            return Err(RowPlanError::IncompleteSetInput);
        }
        Ok(())
    }

    fn require_rows(&self) -> Result<(), RowPlanError> {
        if self.stream != RowStream::Rows {
            return Err(RowPlanError::ExpectedRows);
        }
        Ok(())
    }

    fn from_source(scope: QueryScope, source: &ReadSource) -> Self {
        Self {
            name: "",
            scope,
            shape: Arc::clone(&source.shape),
            stream: RowStream::Rows,
            order: Arc::clone(&source.order),
            occurrences: Arc::from([source.occurrence]),
            coverage: Coverage::default(),
        }
    }

    fn with_order(&mut self, keys: &[SortKey]) -> Result<(), RowPlanError> {
        check_order(&self.shape, keys)?;
        if keys.is_empty() {
            return Err(RowPlanError::EmptyKey);
        }
        self.order = Arc::from(keys);
        Ok(())
    }
}

impl RowOperator {
    /// Resolve the operator's bindings and stream contract for both plan stages.
    pub fn contract(
        &self,
        scope: QueryScope,
        inputs: &[&RowContract],
    ) -> Result<RowContract, RowPlanError> {
        for input in inputs {
            if input.scope != scope {
                return Err(RowPlanError::ScopeMismatch);
            }
            if input.stream == RowStream::Projected {
                return Err(RowPlanError::AfterProjection);
            }
        }

        let (name, mut output) = match (self, inputs) {
            (Self::Scan(source), []) => ("Scan", RowContract::from_source(scope, source)),
            (Self::Seek { source, constraint }, []) => {
                source.check_seek(constraint)?;
                ("Seek", RowContract::from_source(scope, source))
            }
            (Self::Filter(expr), [input]) => {
                expr.check(&input.shape)?;
                ("Filter", (*input).clone())
            }
            (Self::Expand(expansion), [seed, relation]) => {
                ("Expand", expand(seed, relation, *expansion)?)
            }
            (
                Self::Join {
                    kind,
                    keys,
                    residual,
                },
                [left, right],
            ) => ("Join", join(left, right, *kind, keys, residual.as_ref())?),
            (Self::UnionAll, [first, rest @ ..]) => ("UnionAll", union(first, rest)?),
            (Self::Distinct(keys), [input]) => {
                input.require_rows()?;
                input.require_complete_set()?;
                if keys.is_empty() {
                    return Err(RowPlanError::EmptyKey);
                }
                let mut output = (*input).clone();
                output.shape = Arc::new(select_fields(&input.shape, keys)?);
                output.order = order_prefix(input, keys);
                ("Distinct", output)
            }
            (Self::Aggregate { group, values }, [input]) => {
                ("Aggregate", aggregate(input, group, values)?)
            }
            (Self::Order(keys), [input]) => {
                let mut output = (*input).clone();
                output.with_order(keys)?;
                output.stream = RowStream::Rows;
                ("Order", output)
            }
            (Self::TopK { keys, scope, .. }, [input]) => {
                let mut output = (*input).clone();
                if !keys.is_empty() {
                    output.with_order(keys)?;
                    output.stream = RowStream::Rows;
                } else if output.order.is_empty() && !matches!(output.stream, RowStream::Ranked(_))
                {
                    return Err(RowPlanError::EmptyKey);
                }
                output.coverage.display_limited |= *scope == TopKScope::Display;
                ("TopK", output)
            }
            (
                Self::Rank {
                    keys,
                    identity,
                    coverage,
                },
                [input],
            ) => {
                let mut output = (*input).clone();
                output.with_order(keys)?;
                check_identity(&input.shape, identity)?;
                output.stream = RowStream::Ranked(Arc::from(identity.as_ref()));
                output.coverage.approximate |= *coverage == CandidateCoverage::Approximate;
                ("Rank", output)
            }
            (Self::Fuse { .. }, [first, rest @ ..]) => ("Fuse", fuse(first, rest)?),
            (Self::Project(projection), [input]) => ("Project", project(input, projection)?),
            (
                Self::Scan(_)
                | Self::Seek { .. }
                | Self::Filter(_)
                | Self::Expand(_)
                | Self::Join { .. }
                | Self::UnionAll
                | Self::Distinct(_)
                | Self::Aggregate { .. }
                | Self::Order(_)
                | Self::TopK { .. }
                | Self::Rank { .. }
                | Self::Fuse { .. }
                | Self::Project(_),
                _,
            ) => {
                return Err(RowPlanError::Arity);
            }
        };
        output.name = name;
        Ok(output)
    }
}

fn check_order(shape: &RowShape, keys: &[SortKey]) -> Result<(), BindingError> {
    let mut seen = BTreeSet::new();
    for key in keys {
        shape.field(key.var)?.scalar_type().require_orderable()?;
        if !seen.insert(key.var) {
            return Err(BindingError::DuplicateBinding(key.var));
        }
    }
    Ok(())
}

fn select_fields(shape: &RowShape, vars: &[Var]) -> Result<RowShape, BindingError> {
    RowShape::new(
        vars.iter()
            .map(|var| shape.field(*var))
            .collect::<Result<_, _>>()?,
    )
}

fn order_prefix(input: &RowContract, vars: &[Var]) -> Arc<[SortKey]> {
    input
        .order
        .iter()
        .take_while(|key| vars.contains(&key.var))
        .copied()
        .collect()
}

fn check_identity(shape: &RowShape, vars: &[Var]) -> Result<(), RowPlanError> {
    if vars.is_empty() {
        return Err(RowPlanError::EmptyKey);
    }
    for field in select_fields(shape, vars)?.fields() {
        if field.nullable() || !matches!(field.scalar_type(), ScalarType::Identity(_)) {
            return Err(RowPlanError::InvalidIdentity(field.var()));
        }
    }
    Ok(())
}

fn combine_occurrences(left: &RowContract, right: &RowContract) -> Arc<[RelationOccurrence]> {
    left.occurrences
        .iter()
        .chain(right.occurrences.iter())
        .copied()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

fn combine_coverage(left: &RowContract, right: &RowContract) -> Coverage {
    Coverage {
        approximate: left.coverage.approximate || right.coverage.approximate,
        display_limited: left.coverage.display_limited || right.coverage.display_limited,
    }
}

pub fn compatible_join_order(keys: &[JoinKey], left: &RowContract, right: &RowContract) -> bool {
    let len = keys.len();
    if left.order().len() < len || right.order().len() < len {
        return false;
    }
    left.order()[..len]
        .iter()
        .zip(&right.order()[..len])
        .all(|(left, right)| {
            let SortKey {
                var,
                direction,
                nulls,
            } = *left;
            direction == right.direction
                && nulls == right.nulls
                && keys.contains(&JoinKey {
                    left: var,
                    right: right.var,
                })
        })
}

fn join(
    left: &RowContract,
    right: &RowContract,
    kind: JoinKind,
    keys: &[JoinKey],
    residual: Option<&Expr>,
) -> Result<RowContract, RowPlanError> {
    left.require_rows()?;
    right.require_rows()?;
    if keys.is_empty() {
        return Err(RowPlanError::EmptyKey);
    }
    let mut pairs = BTreeSet::new();
    for key in keys {
        let left_field = left.shape.field(key.left)?;
        let right_field = right.shape.field(key.right)?;
        left_field
            .scalar_type()
            .require(right_field.scalar_type())?;
        if !pairs.insert((key.left, key.right)) {
            return Err(RowPlanError::DuplicateJoinKey);
        }
    }

    let mut fields = left.shape.fields().to_vec();
    for field in &mut fields {
        if pairs.contains(&(field.var(), field.var())) {
            *field = Field::required(field.var(), field.scalar_type());
        }
    }
    fields.extend(
        right
            .shape
            .fields()
            .iter()
            .copied()
            .filter(|field| !pairs.contains(&(field.var(), field.var()))),
    );
    let joined = RowShape::new(fields)?;
    if let Some(expr) = residual {
        expr.check(&joined)?;
    }
    let (shape, order) = match kind {
        JoinKind::Inner if compatible_join_order(keys, left, right) => {
            (Arc::new(joined), Arc::clone(&left.order))
        }
        JoinKind::Inner => (Arc::new(joined), Arc::from([])),
        JoinKind::Semi => (Arc::clone(&left.shape), Arc::clone(&left.order)),
    };
    Ok(RowContract {
        shape,
        order,
        occurrences: combine_occurrences(left, right),
        coverage: combine_coverage(left, right),
        ..left.clone()
    })
}

fn expand(
    seed: &RowContract,
    relation: &RowContract,
    expansion: Expansion,
) -> Result<RowContract, RowPlanError> {
    seed.require_rows()?;
    relation.require_rows()?;
    if expansion.from == expansion.to || relation.occurrences.is_empty() {
        return Err(RowPlanError::InvalidExpansion);
    }
    let (entry, exit) = match expansion.direction {
        Direction::Forward => (expansion.from, expansion.to),
        Direction::Reverse => (expansion.to, expansion.from),
    };
    let start = seed.shape.field(expansion.seed)?.scalar_type();
    let entry = relation.shape.field(entry)?.scalar_type();
    let exit_field = relation.shape.field(exit)?;
    let exit = exit_field.scalar_type();
    start.require(entry)?;
    if !matches!(entry, ScalarType::Identity(_)) {
        return Err(RowPlanError::InvalidExpansion);
    }
    let (min, max) = expansion.depth.bounds();
    if min == 0 || max > 1 {
        entry.require(exit)?;
    }

    let mut fields = seed.shape.fields().to_vec();
    fields.push(
        if exit_field.nullable() && !matches!(exit, ScalarType::Identity(_)) {
            Field::optional(expansion.endpoint, exit)
        } else {
            Field::required(expansion.endpoint, exit)
        },
    );
    Ok(RowContract {
        shape: Arc::new(RowShape::new(fields)?),
        order: Arc::from([]),
        occurrences: combine_occurrences(seed, relation),
        coverage: combine_coverage(seed, relation),
        ..seed.clone()
    })
}

fn aggregate(
    input: &RowContract,
    group: &[Var],
    values: &[(Var, AggregateExpr)],
) -> Result<RowContract, RowPlanError> {
    input.require_rows()?;
    input.require_complete_set()?;
    if values.is_empty() {
        return Err(RowPlanError::MissingAggregate);
    }
    let mut fields: Vec<_> = group
        .iter()
        .map(|var| input.shape.field(*var))
        .collect::<Result<_, _>>()?;
    for (output, aggregate) in values {
        fields.push(aggregate.field(&input.shape, *output)?);
    }
    Ok(RowContract {
        shape: Arc::new(RowShape::new(fields)?),
        order: if groups_are_contiguous(input.order(), group) {
            order_prefix(input, group)
        } else {
            Arc::from([])
        },
        ..input.clone()
    })
}

pub fn groups_are_contiguous(order: &[SortKey], keys: &[Var]) -> bool {
    order
        .get(..keys.len())
        .is_some_and(|prefix| prefix.iter().all(|key| keys.contains(&key.var)))
}

fn union(first: &RowContract, rest: &[&RowContract]) -> Result<RowContract, RowPlanError> {
    first.require_rows()?;
    let mut output = first.clone();
    if !rest.is_empty() {
        output.order = Arc::from([]);
    }
    for input in rest {
        input.require_rows()?;
        if input.shape != first.shape {
            return Err(RowPlanError::IncompatibleUnionInputs);
        }
        output.occurrences = combine_occurrences(&output, input);
        output.coverage = combine_coverage(&output, input);
    }
    Ok(output)
}

fn fuse(first: &RowContract, rest: &[&RowContract]) -> Result<RowContract, RowPlanError> {
    if !matches!(first.stream, RowStream::Ranked(_)) {
        return Err(RowPlanError::IncompatibleRankedInputs);
    }
    let mut output = RowContract {
        order: Arc::from([]),
        ..first.clone()
    };
    for input in rest {
        if input.stream != first.stream || input.shape != first.shape {
            return Err(RowPlanError::IncompatibleRankedInputs);
        }
        output.occurrences = combine_occurrences(&output, input);
        output.coverage = combine_coverage(&output, input);
    }
    Ok(output)
}

fn project(input: &RowContract, projection: &Projection) -> Result<RowContract, RowPlanError> {
    for expr in projection.premise.iter() {
        expr.check(&input.shape)?;
    }
    if let EvidenceProjection::Occurrences(slots) = &projection.evidence {
        for slot in slots.iter() {
            if !input.occurrences.contains(slot) {
                return Err(RowPlanError::UnboundOccurrence(*slot));
            }
        }
    }
    Ok(RowContract {
        shape: Arc::new(select_fields(&input.shape, &projection.values)?),
        stream: RowStream::Projected,
        order: order_prefix(input, &projection.values),
        ..input.clone()
    })
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RowPlanError {
    #[error(transparent)]
    Binding(#[from] BindingError),
    #[error("operator inputs must belong to the same space generation")]
    ScopeMismatch,
    #[error("projection must terminate a plan")]
    AfterProjection,
    #[error("wrong number of inputs for the operator")]
    Arity,
    #[error("operator requires a row stream")]
    ExpectedRows,
    #[error("operator requires an exact set before display limits")]
    IncompleteSetInput,
    #[error("required rows do not satisfy their answer declaration")]
    InvalidAnswerRequirements,
    #[error("operator requires a nonempty key")]
    EmptyKey,
    #[error("join key is repeated")]
    DuplicateJoinKey,
    #[error("rank identity {0:?} must be a non-null identity")]
    InvalidIdentity(Var),
    #[error("expansion depth does not fit its declared bounds and work grant")]
    InvalidDepth,
    #[error("expansion requires an identity entry and a relation occurrence")]
    InvalidExpansion,
    #[error("inputs must have the same ranked shape and identity key")]
    IncompatibleRankedInputs,
    #[error("union inputs must have the same row shape")]
    IncompatibleUnionInputs,
    #[error("a read needs a named relation or index")]
    UnnamedSource,
    #[error("seek keys must follow the source's ordered prefix")]
    SeekKey,
    #[error("aggregation requires an output expression")]
    MissingAggregate,
    #[error("relation occurrence {0:?} is unbound")]
    UnboundOccurrence(RelationOccurrence),
}
