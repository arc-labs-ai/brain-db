//! Query planning values for one authorized space generation.

mod budget;
mod explain;
mod logical;
mod physical;
mod scope;

pub use budget::{Estimate, OperatorBudget, OperatorMetrics, QueryBudget, QueryBudgetError};
pub use logical::*;
pub use physical::UnsupportedShape;
pub use physical::{
    AccessStrategy, ClaimLane, ClaimedRecall, ExactRecallLoweringError, ExactRecallPlan,
    PhysicalAccess, PhysicalFuse, PhysicalPlan, PhysicalPlanError, PhysicalUnary, UnaryOperator,
};
pub use scope::*;
