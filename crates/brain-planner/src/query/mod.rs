//! Query planning values for one authorized space generation.

mod budget;
mod explain;
mod logical;
mod physical;
mod scope;
mod stats;

pub use crate::recall_limits::{GRAPH_DEPTH, GRAPH_FANOUT, MAX_RECALL_RESULTS};
pub use budget::{Estimate, OperatorBudget, OperatorMetrics, QueryBudget, QueryBudgetError};
pub use logical::*;
pub use physical::UnsupportedShape;
pub use physical::{
    AccessStrategy, ClaimLane, ClaimedRecall, ExactRecallLoweringError, ExactRecallPlan,
    PhysicalAccess, PhysicalFuse, PhysicalPlan, PhysicalPlanError, PhysicalUnary, PlannedRecall,
    UnaryOperator, EXACT_RECALL_BUDGET,
};
pub use scope::*;
pub use stats::{
    LexicalState, SpaceCounts, SpacePlanContext, SpaceStats, SpaceStatsError, VectorResidency,
};

#[cfg(test)]
#[path = "lower_tests.rs"]
mod lower_tests;
