use std::num::{NonZeroU32, NonZeroUsize};

use super::budget::{Estimate, OperatorBudget};
use super::scope::{BoundQuery, QueryScope, RowPredicateSummary};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AccessStrategy {
    ExactVectorScan { row_cap: u64 },
    GenerationPostings,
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
    first: Box<PhysicalPlan>,
    second: Box<PhysicalPlan>,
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
            AccessStrategy::GenerationPostings => {}
            AccessStrategy::Ann | AccessStrategy::Graph | AccessStrategy::Claim => {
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
        first: Self,
        second: Self,
        rrf_k: NonZeroU32,
        budget: OperatorBudget,
        estimate: Estimate,
    ) -> Result<Self, PhysicalPlanError> {
        if first.scope() != second.scope() {
            return Err(PhysicalPlanError::ScopeMismatch);
        }
        Ok(Self::Fuse(PhysicalFuse {
            first: Box::new(first),
            second: Box::new(second),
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
            Self::Fuse(node) => node.first.scope(),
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
    pub fn inputs(&self) -> [&PhysicalPlan; 2] {
        [&self.first, &self.second]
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
pub use lower::{ExactRecallLoweringError, ExactRecallPlan};
