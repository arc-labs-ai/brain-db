use std::num::NonZeroU32;

use crate::retrieval::fusion::DEFAULT_K;

use super::super::logical::LogicalPlan;
use super::{
    AccessStrategy, BoundQuery, Estimate, OperatorBudget, PhysicalPlan, PhysicalPlanError,
    UnaryOperator,
};

const SCAN_ROWS: u64 = 4096;
// Resident ceilings: executor/resident_space_search.rs:18-20.
const RESIDENT_BUDGET: OperatorBudget =
    OperatorBudget::new(SCAN_ROWS, SCAN_ROWS, 8 * 1024 * 1024, 4096);
const RRF_K: NonZeroU32 = NonZeroU32::new(DEFAULT_K).expect("positive default RRF constant");

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ExactRecallLoweringError {
    #[error(transparent)]
    Physical(#[from] PhysicalPlanError),
    #[error("exact recall cannot lower graph expansion")]
    GraphExpand,
    #[error("exact recall cannot lower claim lookup")]
    ClaimLookup,
    #[error("exact recall cannot lower a transaction overlay")]
    TxnOverlay,
    #[error("exact recall cannot lower {0}")]
    UnsupportedOperator(&'static str),
    #[error("vector lane dimension differs from the bound query")]
    VectorDimensionMismatch,
    #[error("postings lane requires a bound cue")]
    MissingCue,
    #[error("exact recall requires one or two fusion inputs")]
    InvalidFusionInputs,
}

impl PhysicalPlan {
    /// Lowers ranked lanes into generation-scoped access leaves.
    pub fn lower_exact_recall(
        bound: &BoundQuery,
        logical: &LogicalPlan,
    ) -> Result<Self, super::ExactRecallLoweringError> {
        if logical.scope() != bound.scope() {
            return Err(PhysicalPlanError::ScopeMismatch.into());
        }
        lower(bound, logical)
    }
}

fn lower(
    bound: &BoundQuery,
    logical: &LogicalPlan,
) -> Result<PhysicalPlan, ExactRecallLoweringError> {
    let operator = match logical {
        LogicalPlan::AnnTopK(node) => {
            if bound.vector_dimension() != Some(node.vector_dimension().get()) {
                return Err(ExactRecallLoweringError::VectorDimensionMismatch);
            }
            return Ok(PhysicalPlan::leaf(
                bound,
                logical.scope(),
                AccessStrategy::ExactVectorScan { row_cap: SCAN_ROWS },
                RESIDENT_BUDGET,
                Estimate::Unknown,
            )?);
        }
        LogicalPlan::LexicalTopK(_) => {
            if !bound.has_cue() {
                return Err(ExactRecallLoweringError::MissingCue);
            }
            return Ok(PhysicalPlan::leaf(
                bound,
                logical.scope(),
                AccessStrategy::GenerationPostings,
                RESIDENT_BUDGET,
                Estimate::Unknown,
            )?);
        }
        LogicalPlan::Fuse(node) => {
            return match node.inputs() {
                [only] => lower(bound, only),
                [first, second] => Ok(PhysicalPlan::fuse(
                    lower(bound, first)?,
                    lower(bound, second)?,
                    RRF_K,
                    RESIDENT_BUDGET,
                    Estimate::Unknown,
                )?),
                _ => Err(ExactRecallLoweringError::InvalidFusionInputs),
            };
        }
        LogicalPlan::Filter(node) => (node.input(), UnaryOperator::Filter(node.predicate())),
        LogicalPlan::Limit(node) => (node.input(), UnaryOperator::Limit(node.limit())),
        LogicalPlan::Hydrate(node) => (
            node.input(),
            UnaryOperator::Hydrate {
                include_edges: node.include_edges(),
            },
        ),
        LogicalPlan::GraphExpand(_) => return Err(ExactRecallLoweringError::GraphExpand),
        LogicalPlan::ClaimLookup(_) => return Err(ExactRecallLoweringError::ClaimLookup),
        LogicalPlan::TxnOverlay(_) => return Err(ExactRecallLoweringError::TxnOverlay),
        LogicalPlan::Empty(_) => {
            return Err(ExactRecallLoweringError::UnsupportedOperator("Empty"))
        }
        LogicalPlan::ScopeScan(_) => {
            return Err(ExactRecallLoweringError::UnsupportedOperator("ScopeScan"));
        }
        LogicalPlan::Rerank(_) => {
            return Err(ExactRecallLoweringError::UnsupportedOperator("Rerank"));
        }
        LogicalPlan::Diversify(_) => {
            return Err(ExactRecallLoweringError::UnsupportedOperator("Diversify"));
        }
    };

    let (input, operator) = operator;
    Ok(PhysicalPlan::unary(
        lower(bound, input)?,
        operator,
        RESIDENT_BUDGET,
        Estimate::Unknown,
    ))
}

#[cfg(test)]
#[path = "lower_tests.rs"]
mod tests;
