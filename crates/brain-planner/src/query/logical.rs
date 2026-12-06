use std::num::NonZeroUsize;

use super::scope::{BoundQuery, QueryScope, RowPredicateSummary};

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

#[derive(Debug, PartialEq, Eq)]
pub struct ClaimLookup {
    scope: QueryScope,
    k: NonZeroUsize,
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
pub const MAX_FUSE_INPUTS: usize = 2;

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
    Hydrated,
}

impl LogicalPlan {
    pub fn scope(&self) -> QueryScope {
        match self {
            Self::Empty(node) => node.scope,
            Self::ScopeScan(node) => node.scope,
            Self::Filter(node) => node.input.scope(),
            Self::AnnTopK(node) => node.scope,
            Self::LexicalTopK(node) => node.scope,
            Self::GraphExpand(node) => node.input.scope(),
            Self::ClaimLookup(node) => node.scope,
            Self::Fuse(node) => node.scope,
            Self::TxnOverlay(node) => node.input.scope(),
            Self::Rerank(node) => node.input.scope(),
            Self::Diversify(node) => node.input.scope(),
            Self::Hydrate(node) => node.input.scope(),
            Self::Limit(node) => node.input.scope(),
        }
    }

    fn output_shape(&self) -> OutputShape {
        match self {
            Self::Empty(_) => OutputShape::Empty,
            Self::ScopeScan(_) => OutputShape::Rows,
            Self::Filter(node) => node.input.output_shape(),
            Self::TxnOverlay(node) => node.input.output_shape(),
            Self::AnnTopK(_)
            | Self::LexicalTopK(_)
            | Self::GraphExpand(_)
            | Self::ClaimLookup(_)
            | Self::Fuse(_)
            | Self::Rerank(_)
            | Self::Diversify(_) => OutputShape::Ranked,
            Self::Hydrate(_) => OutputShape::Hydrated,
            Self::Limit(node) => node.input.output_shape(),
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
        if input.output_shape() == OutputShape::Hydrated {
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
    pub fn new(
        _input: LogicalPlan,
        _depth: usize,
        _fanout: usize,
    ) -> Result<Self, LogicalPlanError> {
        Err(LogicalPlanError::Unsupported)
    }
}

impl ClaimLookup {
    pub fn new(_bound: &BoundQuery, _k: usize) -> Result<Self, LogicalPlanError> {
        Err(LogicalPlanError::Unsupported)
    }
}

impl TxnOverlay {
    pub fn new(_input: LogicalPlan) -> Result<Self, LogicalPlanError> {
        Err(LogicalPlanError::Unsupported)
    }
}

#[cfg(test)]
#[test]
fn exact_recall_lowering_refuses_reserved_operators() {
    use std::time::{Duration, Instant};

    use brain_core::SpaceId;
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use uuid::Uuid;

    use super::{ExactRecallLoweringError, PhysicalPlan};

    let namespace = NamespaceUuid::parse_dir_name("00000000-0000-0000-0000-000000000001").unwrap();
    let identity =
        SpaceIdentity::new(namespace, SpaceId(Uuid::from_u128(2)), Uuid::from_u128(3)).unwrap();
    let scope = QueryScope::from_authorized(identity);
    let bound = BoundQuery::new(
        scope,
        Some("cue"),
        None,
        RowPredicateSummary::Filtered,
        3,
        Instant::now() + Duration::from_secs(60),
    )
    .unwrap();
    let lexical = || LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, 1).unwrap());
    let one = NonZeroUsize::new(1).unwrap();
    for lane in [
        LogicalPlan::GraphExpand(GraphExpand {
            input: Box::new(lexical()),
            depth: one,
            fanout: one,
        }),
        LogicalPlan::ClaimLookup(ClaimLookup { scope, k: one }),
        LogicalPlan::TxnOverlay(TxnOverlay {
            input: Box::new(lexical()),
        }),
    ] {
        let limited = LogicalPlan::Limit(Limit::new(lane, 1).unwrap());
        let logical = LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap());
        assert_eq!(
            PhysicalPlan::lower_exact_recall(&bound, &logical),
            Err(ExactRecallLoweringError::InvalidShape),
        );
    }
}

#[path = "rewrite.rs"]
mod rewrite;

#[cfg(test)]
#[path = "logical_tests.rs"]
mod tests;
