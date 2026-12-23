use std::num::{NonZeroU32, NonZeroUsize};

use super::budget::{Estimate, OperatorBudget};
use super::scope::{BoundQuery, QueryScope, RowPredicateSummary};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AccessStrategy {
    ExactVectorScan { row_cap: u64 },
    GenerationPostings,
    StatementPostings,
    Ann,
    Graph,
    Claim,
}

/// Each input in a physical plan belongs to the same authorized generation.
#[derive(Debug, Eq, PartialEq)]
pub enum PhysicalPlan {
    Access(PhysicalAccess),
    Unary(PhysicalUnary),
    Fuse(PhysicalFuse),
}

#[derive(Debug, Eq, PartialEq)]
pub struct PhysicalAccess {
    scope: QueryScope,
    strategy: AccessStrategy,
    budget: OperatorBudget,
    estimate: Estimate,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum UnaryOperator {
    Filter(RowPredicateSummary),
    SingleLaneRrf { rrf_k: NonZeroU32 },
    Limit(NonZeroUsize),
    Hydrate { include_edges: bool },
    TxnOverlay,
}

#[derive(Debug, Eq, PartialEq)]
pub struct PhysicalUnary {
    input: Box<PhysicalPlan>,
    operator: UnaryOperator,
    budget: OperatorBudget,
    estimate: Estimate,
}

#[derive(Debug, Eq, PartialEq)]
pub struct PhysicalFuse {
    inputs: Box<[PhysicalPlan]>,
    rrf_k: NonZeroU32,
    budget: OperatorBudget,
    estimate: Estimate,
}

impl PhysicalPlan {
    pub fn leaf(
        bound: &BoundQuery,
        scope: QueryScope,
        strategy: AccessStrategy,
        budget: OperatorBudget,
        estimate: Estimate,
    ) -> Result<Self, PhysicalPlanError> {
        if scope != bound.scope() {
            return Err(PhysicalPlanError::ScopeMismatch);
        }
        match strategy {
            AccessStrategy::ExactVectorScan { row_cap } => {
                if row_cap == 0 || row_cap > budget.rows() {
                    return Err(PhysicalPlanError::InvalidRowCap);
                }
            }
            AccessStrategy::GenerationPostings
            | AccessStrategy::StatementPostings
            | AccessStrategy::Graph
            | AccessStrategy::Claim => {}
            AccessStrategy::Ann => {
                return Err(PhysicalPlanError::ReservedAccessStrategy(strategy));
            }
        }
        Ok(Self::Access(PhysicalAccess {
            scope,
            strategy,
            budget,
            estimate,
        }))
    }

    #[must_use]
    pub fn unary(
        input: Self,
        operator: UnaryOperator,
        budget: OperatorBudget,
        estimate: Estimate,
    ) -> Self {
        Self::Unary(PhysicalUnary {
            input: Box::new(input),
            operator,
            budget,
            estimate,
        })
    }

    pub fn fuse(
        inputs: Vec<Self>,
        rrf_k: NonZeroU32,
        budget: OperatorBudget,
        estimate: Estimate,
    ) -> Result<Self, PhysicalPlanError> {
        if !(2..=4).contains(&inputs.len()) {
            return Err(PhysicalPlanError::InvalidFuseInputCount);
        }
        let scope = inputs[0].scope();
        if inputs.iter().any(|input| input.scope() != scope) {
            return Err(PhysicalPlanError::ScopeMismatch);
        }
        Ok(Self::Fuse(PhysicalFuse {
            inputs: inputs.into_boxed_slice(),
            rrf_k,
            budget,
            estimate,
        }))
    }

    #[must_use]
    pub fn scope(&self) -> QueryScope {
        match self {
            Self::Access(node) => node.scope,
            Self::Unary(node) => node.input.scope(),
            Self::Fuse(node) => node.inputs[0].scope(),
        }
    }

    /// The reciprocal-rank constant the plan fuses its lanes at: the first
    /// fusion or single-lane rank below this node. `None` when nothing in the
    /// plan ranks by fusion.
    #[must_use]
    pub fn fusion_k(&self) -> Option<NonZeroU32> {
        match self {
            Self::Access(_) => None,
            Self::Unary(node) => match node.operator {
                UnaryOperator::SingleLaneRrf { rrf_k } => Some(rrf_k),
                _ => node.input.fusion_k(),
            },
            Self::Fuse(node) => Some(node.rrf_k),
        }
    }

    #[must_use]
    pub fn budget(&self) -> OperatorBudget {
        match self {
            Self::Access(node) => node.budget,
            Self::Unary(node) => node.budget,
            Self::Fuse(node) => node.budget,
        }
    }

    #[must_use]
    pub fn estimate(&self) -> Estimate {
        match self {
            Self::Access(node) => node.estimate,
            Self::Unary(node) => node.estimate,
            Self::Fuse(node) => node.estimate,
        }
    }
}

impl PhysicalAccess {
    #[must_use]
    pub fn strategy(&self) -> AccessStrategy {
        self.strategy
    }
}

impl PhysicalUnary {
    #[must_use]
    pub fn input(&self) -> &PhysicalPlan {
        &self.input
    }

    #[must_use]
    pub fn operator(&self) -> UnaryOperator {
        self.operator
    }
}

impl PhysicalFuse {
    #[must_use]
    pub fn inputs(&self) -> &[PhysicalPlan] {
        &self.inputs
    }

    #[must_use]
    pub fn rrf_k(&self) -> NonZeroU32 {
        self.rrf_k
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum PhysicalPlanError {
    #[error("physical operator scope differs from the query scope")]
    ScopeMismatch,
    #[error("physical fusion requires between two and four lanes")]
    InvalidFuseInputCount,
    #[error("exact vector scan row cap must be positive and within the operator row budget")]
    InvalidRowCap,
    #[error("access strategy {0:?} is reserved")]
    ReservedAccessStrategy(AccessStrategy),
}

#[cfg(test)]
#[path = "physical_tests.rs"]
mod tests;

#[path = "lower.rs"]
mod lower;
pub use lower::{
    ClaimLane, ClaimedRecall, ExactRecallLoweringError, ExactRecallPlan, PlannedRecall,
    UnsupportedShape, EXACT_RECALL_BUDGET,
};
