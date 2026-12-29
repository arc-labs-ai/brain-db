use std::num::NonZeroUsize;

use super::scope::{BoundQuery, QueryScope, RowPredicateSummary};
use crate::recall_limits;

pub use super::expressions::*;

#[path = "relational.rs"]
mod relational;
pub use relational::*;

#[derive(Debug, Eq, PartialEq)]
pub struct RowPlan {
    operator: RowOperator,
    inputs: Box<[Self]>,
    contract: RowContract,
}

impl RowPlan {
    pub fn new(
        scope: QueryScope,
        operator: RowOperator,
        inputs: Vec<Self>,
    ) -> Result<Self, RowPlanError> {
        let contract = operator.contract(
            scope,
            &inputs.iter().map(Self::contract).collect::<Vec<_>>(),
        )?;
        Ok(Self {
            operator,
            inputs: inputs.into_boxed_slice(),
            contract,
        })
    }

    pub fn operator(&self) -> &RowOperator {
        &self.operator
    }

    pub fn inputs(&self) -> &[Self] {
        &self.inputs
    }

    pub fn contract(&self) -> &RowContract {
        &self.contract
    }

    pub fn into_parts(self) -> (RowOperator, Box<[Self]>) {
        (self.operator, self.inputs)
    }
}

/// Logical operators for a generation-scoped query.
#[derive(Debug, PartialEq, Eq)]
pub enum LogicalPlan {
    Empty(Empty),
    ScopeScan(ScopeScan),
    Filter(Filter),
    AnnTopK(AnnTopK),
    LexicalTopK(LexicalTopK),
    GraphExpand(GraphExpand),
    ClaimLookup(ClaimLookup),
    Fuse(Fuse),
    TxnOverlay(TxnOverlay),
    Rerank(Rerank),
    Diversify(Diversify),
    Hydrate(Hydrate),
    Limit(Limit),
    Rows(Box<RowPlan>),
}

#[derive(Debug, PartialEq, Eq)]
pub struct Empty {
    scope: QueryScope,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ScopeScan {
    scope: QueryScope,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Filter {
    input: Box<LogicalPlan>,
    predicate: RowPredicateSummary,
}

#[derive(Debug, PartialEq, Eq)]
pub struct AnnTopK {
    scope: QueryScope,
    vector_dimension: NonZeroUsize,
    k: NonZeroUsize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct LexicalTopK {
    scope: QueryScope,
    k: NonZeroUsize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct GraphExpand {
    input: Box<LogicalPlan>,
    depth: NonZeroUsize,
    fanout: NonZeroUsize,
}

/// The `(subject, predicate)` cell a caller declared for claim recall.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClaimCell {
    subject: [u8; 16],
    predicate: String,
}

/// Claim lane answer data: every row of one declared cell, outside ranked fusion.
#[derive(Debug, PartialEq, Eq)]
pub struct ClaimLookup {
    scope: QueryScope,
    cell: ClaimCell,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Fuse {
    scope: QueryScope,
    inputs: Box<[LogicalPlan]>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct TxnOverlay {
    input: Box<LogicalPlan>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Rerank {
    input: Box<LogicalPlan>,
    k: NonZeroUsize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Diversify {
    input: Box<LogicalPlan>,
    k: NonZeroUsize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Hydrate {
    input: Box<LogicalPlan>,
    include_edges: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Limit {
    input: Box<LogicalPlan>,
    limit: NonZeroUsize,
}

/// Maximum result width of a logical top-k or limit operator.
pub const MAX_LOGICAL_K: usize = 4096;

/// Maximum number of lanes in exact-space recall fusion.
pub const MAX_FUSE_INPUTS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum LogicalPlanError {
    #[error("logical result width must be positive")]
    ZeroK,
    #[error("logical result width {actual} exceeds {max}")]
    KTooLarge { actual: usize, max: usize },
    #[error("bound vector dimension must be positive")]
    ZeroBoundVectorDimension,
    #[error("ANN requires a bound vector dimension")]
    MissingBoundVector,
    #[error("query vector dimension {actual} differs from bound dimension {expected}")]
    VectorDimensionMismatch { expected: usize, actual: usize },
    #[error("lexical top-k requires a bound cue")]
    MissingCue,
    #[error("fusion requires at least one input")]
    EmptyFuse,
    #[error("fusion input count {actual} exceeds {max}")]
    FuseFanoutTooLarge { actual: usize, max: usize },
    #[error("fusion inputs must belong to the same space generation")]
    ScopeMismatch,
    #[error("{operator} cannot consume this input shape")]
    IncompatibleInput { operator: &'static str },
    #[error("logical operator is unsupported")]
    Unsupported,
    #[error("claim subject must not be nil")]
    NilClaimSubject,
    #[error("claim predicate must be a \"namespace:name\" qualified name")]
    MalformedClaimPredicate,
    #[error("claim cell holds more than {limit} rows")]
    ClaimCellOverCap { limit: usize },
    #[error("{parameter} must be positive")]
    ZeroBound { parameter: &'static str },
    #[error("{parameter} {actual} exceeds limit {limit}")]
    BoundTooLarge {
        parameter: &'static str,
        actual: usize,
        limit: usize,
    },
}

fn checked_k(k: usize) -> Result<NonZeroUsize, LogicalPlanError> {
    let width = NonZeroUsize::new(k).ok_or(LogicalPlanError::ZeroK)?;
    if k > MAX_LOGICAL_K {
        return Err(LogicalPlanError::KTooLarge {
            actual: k,
            max: MAX_LOGICAL_K,
        });
    }
    Ok(width)
}

fn bound_dimension(bound: &BoundQuery) -> Result<Option<NonZeroUsize>, LogicalPlanError> {
    bound
        .vector_dimension()
        .map(|dimension| {
            NonZeroUsize::new(dimension).ok_or(LogicalPlanError::ZeroBoundVectorDimension)
        })
        .transpose()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum OutputShape {
    Empty,
    Rows,
    Ranked,
    Claims,
    Hydrated,
    Typed,
}

impl LogicalPlan {
    pub fn scope(&self) -> QueryScope {
        self.properties().0
    }

    pub fn operator_name(&self) -> &'static str {
        self.properties().2
    }

    fn output_shape(&self) -> OutputShape {
        self.properties().1
    }

    fn properties(&self) -> (QueryScope, OutputShape, &'static str) {
        use OutputShape::{Claims, Hydrated, Ranked, Rows, Typed};
        match self {
            Self::Empty(node) => (node.scope, OutputShape::Empty, "Empty"),
            Self::ScopeScan(node) => (node.scope, Rows, "ScopeScan"),
            Self::Filter(node) => {
                let (scope, shape, _) = node.input.properties();
                (scope, shape, "Filter")
            }
            Self::AnnTopK(node) => (node.scope, Ranked, "AnnTopK"),
            Self::LexicalTopK(node) => (node.scope, Ranked, "LexicalTopK"),
            Self::GraphExpand(node) => (node.input.scope(), Ranked, "GraphExpand"),
            Self::ClaimLookup(node) => (node.scope, Claims, "ClaimLookup"),
            Self::Fuse(node) => (node.scope, Ranked, "Fuse"),
            Self::TxnOverlay(node) => {
                let (scope, shape, _) = node.input.properties();
                (scope, shape, "TxnOverlay")
            }
            Self::Rerank(node) => (node.input.scope(), Ranked, "Rerank"),
            Self::Diversify(node) => (node.input.scope(), Ranked, "Diversify"),
            Self::Hydrate(node) => (node.input.scope(), Hydrated, "Hydrate"),
            Self::Limit(node) => {
                let (scope, shape, _) = node.input.properties();
                (scope, shape, "Limit")
            }
            Self::Rows(node) => (node.contract().scope(), Typed, node.contract().name()),
        }
    }

    fn require_ranked(&self, operator: &'static str) -> Result<(), LogicalPlanError> {
        match self.output_shape() {
            OutputShape::Ranked | OutputShape::Empty => Ok(()),
            _ => Err(LogicalPlanError::IncompatibleInput { operator }),
        }
    }
}

impl ScopeScan {
    pub fn new(bound: &BoundQuery) -> Result<Self, LogicalPlanError> {
        bound_dimension(bound)?;
        Ok(Self {
            scope: bound.scope(),
        })
    }
}

impl Filter {
    pub fn new(
        input: LogicalPlan,
        predicate: RowPredicateSummary,
    ) -> Result<Self, LogicalPlanError> {
        if matches!(
            input.output_shape(),
            OutputShape::Hydrated | OutputShape::Claims | OutputShape::Typed
        ) {
            return Err(LogicalPlanError::IncompatibleInput { operator: "Filter" });
        }
        Ok(Self {
            input: Box::new(input),
            predicate,
        })
    }

    pub fn input(&self) -> &LogicalPlan {
        &self.input
    }

    pub fn predicate(&self) -> RowPredicateSummary {
        self.predicate
    }
}

impl AnnTopK {
    pub fn new(
        bound: &BoundQuery,
        vector_dimension: usize,
        k: usize,
    ) -> Result<Self, LogicalPlanError> {
        let dimension = bound_dimension(bound)?.ok_or(LogicalPlanError::MissingBoundVector)?;
        if vector_dimension != dimension.get() {
            return Err(LogicalPlanError::VectorDimensionMismatch {
                expected: dimension.get(),
                actual: vector_dimension,
            });
        }
        Ok(Self {
            scope: bound.scope(),
            vector_dimension: dimension,
            k: checked_k(k)?,
        })
    }

    pub fn vector_dimension(&self) -> NonZeroUsize {
        self.vector_dimension
    }

    pub fn k(&self) -> NonZeroUsize {
        self.k
    }
}

impl LexicalTopK {
    pub fn new(bound: &BoundQuery, k: usize) -> Result<Self, LogicalPlanError> {
        bound_dimension(bound)?;
        if !bound.has_cue() {
            return Err(LogicalPlanError::MissingCue);
        }
        Ok(Self {
            scope: bound.scope(),
            k: checked_k(k)?,
        })
    }

    pub fn k(&self) -> NonZeroUsize {
        self.k
    }
}

impl Fuse {
    pub fn new(inputs: Vec<LogicalPlan>) -> Result<Self, LogicalPlanError> {
        if inputs.len() > MAX_FUSE_INPUTS {
            return Err(LogicalPlanError::FuseFanoutTooLarge {
                actual: inputs.len(),
                max: MAX_FUSE_INPUTS,
            });
        }
        let scope = inputs.first().ok_or(LogicalPlanError::EmptyFuse)?.scope();
        for input in &inputs {
            if input.scope() != scope {
                return Err(LogicalPlanError::ScopeMismatch);
            }
            input.require_ranked("Fuse")?;
        }
        Ok(Self {
            scope,
            inputs: inputs.into_boxed_slice(),
        })
    }

    pub fn inputs(&self) -> &[LogicalPlan] {
        &self.inputs
    }
}

impl Limit {
    pub fn new(input: LogicalPlan, limit: usize) -> Result<Self, LogicalPlanError> {
        let limit = checked_k(limit)?;
        input.require_ranked("Limit")?;
        Ok(Self {
            input: Box::new(input),
            limit,
        })
    }

    pub fn input(&self) -> &LogicalPlan {
        &self.input
    }

    pub fn limit(&self) -> NonZeroUsize {
        self.limit
    }
}

impl Hydrate {
    pub fn new(input: LogicalPlan, include_edges: bool) -> Result<Self, LogicalPlanError> {
        input.require_ranked("Hydrate")?;
        Ok(Self {
            input: Box::new(input),
            include_edges,
        })
    }

    pub fn input(&self) -> &LogicalPlan {
        &self.input
    }

    pub fn include_edges(&self) -> bool {
        self.include_edges
    }
}

impl GraphExpand {
    pub fn new(input: LogicalPlan, depth: usize, fanout: usize) -> Result<Self, LogicalPlanError> {
        input.require_ranked("GraphExpand")?;
        let depth = checked_bound("depth", depth, recall_limits::GRAPH_DEPTH)?;
        let fanout = checked_bound("fanout", fanout, recall_limits::GRAPH_FANOUT)?;
        Ok(Self {
            input: Box::new(input),
            depth,
            fanout,
        })
    }

    /// Ranked hits the expansion seeds from.
    pub fn input(&self) -> &LogicalPlan {
        &self.input
    }

    /// Hops walked from each seed.
    pub fn depth(&self) -> NonZeroUsize {
        self.depth
    }

    /// Neighbours admitted per seed.
    pub fn fanout(&self) -> NonZeroUsize {
        self.fanout
    }
}

impl ClaimCell {
    pub fn new(subject: [u8; 16], predicate: &str) -> Result<Self, LogicalPlanError> {
        if subject == [0; 16] {
            return Err(LogicalPlanError::NilClaimSubject);
        }
        let well_formed = predicate.split_once(':').is_some_and(|(namespace, name)| {
            brain_core::validate_namespace_name(namespace).is_ok()
                && brain_protocol::schema::validator::validate_predicate_name(name).is_ok()
        });
        if !well_formed {
            return Err(LogicalPlanError::MalformedClaimPredicate);
        }
        Ok(Self {
            subject,
            predicate: predicate.to_owned(),
        })
    }

    pub fn subject(&self) -> &[u8; 16] {
        &self.subject
    }

    pub fn predicate(&self) -> &str {
        &self.predicate
    }
}

impl ClaimLookup {
    pub fn new(bound: &BoundQuery, cell: ClaimCell) -> Result<Self, LogicalPlanError> {
        Ok(Self {
            scope: bound.scope(),
            cell,
        })
    }

    pub fn cell(&self) -> &ClaimCell {
        &self.cell
    }

    pub fn scope(&self) -> QueryScope {
        self.scope
    }

    /// Admits one cell read: a read that hit the row cap is refused, never truncated.
    pub fn admit_cell_read(&self, truncated: bool) -> Result<(), LogicalPlanError> {
        if truncated {
            return Err(LogicalPlanError::ClaimCellOverCap {
                limit: recall_limits::CLAIM_ROWS,
            });
        }
        Ok(())
    }
}

impl TxnOverlay {
    pub fn input(&self) -> &LogicalPlan {
        &self.input
    }

    pub fn new(input: LogicalPlan) -> Result<Self, LogicalPlanError> {
        input.require_ranked("TxnOverlay")?;
        Ok(Self {
            input: Box::new(input),
        })
    }
}

fn checked_bound(
    parameter: &'static str,
    value: usize,
    limit: usize,
) -> Result<NonZeroUsize, LogicalPlanError> {
    let bound = NonZeroUsize::new(value).ok_or(LogicalPlanError::ZeroBound { parameter })?;
    if value > limit {
        return Err(LogicalPlanError::BoundTooLarge {
            parameter,
            actual: value,
            limit,
        });
    }
    Ok(bound)
}

#[path = "rewrite.rs"]
mod rewrite;
pub use rewrite::SeekConditions;

#[cfg(test)]
#[path = "logical_tests.rs"]
mod tests;
