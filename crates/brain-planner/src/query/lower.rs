use std::num::NonZeroU32;

use crate::retrieval::fusion::DEFAULT_K;

use super::super::logical::LogicalPlan;
use super::{
    AccessStrategy, BoundQuery, Estimate, OperatorBudget, PhysicalPlan, PhysicalPlanError,
    QueryScope, UnaryOperator,
};

const SCAN_ROWS: u64 = 4096;
const LEXICAL_CANDIDATES: u64 = 65_536;
const HYDRATE_TEXT_BYTES: u64 = 8 * 1024 * 1024;
const HYDRATE_EDGES: u64 = 4096;
const RRF_K: NonZeroU32 = NonZeroU32::new(DEFAULT_K).expect("positive default RRF constant");

/// Result of lowering exact recall for one authorized generation.
#[derive(Debug, Eq, PartialEq)]
pub enum ExactRecallPlan {
    /// The query selects no rows and requires no access leaf.
    Empty(QueryScope),
    /// All access leaves read the same authorized generation.
    Pipeline(PhysicalPlan),
}

impl ExactRecallPlan {
    #[must_use]
    pub fn scope(&self) -> QueryScope {
        match self {
            Self::Empty(scope) => *scope,
            Self::Pipeline(plan) => plan.scope(),
        }
    }

    #[must_use]
    pub fn pipeline(&self) -> Option<&PhysicalPlan> {
        match self {
            Self::Empty(_) => None,
            Self::Pipeline(plan) => Some(plan),
        }
    }
}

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
    #[error("empty exact recall is only supported at the root or as a fusion lane")]
    UnexpectedEmpty,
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
    ) -> Result<ExactRecallPlan, ExactRecallLoweringError> {
        if logical.scope() != bound.scope() {
            return Err(PhysicalPlanError::ScopeMismatch.into());
        }
        let pipeline = match logical {
            LogicalPlan::Empty(_) => None,
            LogicalPlan::Fuse(node) => lower_fusion(bound, node.inputs())?,
            _ => Some(lower(bound, logical)?),
        };
        Ok(match pipeline {
            Some(plan) => ExactRecallPlan::Pipeline(plan),
            None => ExactRecallPlan::Empty(bound.scope()),
        })
    }
}

fn lower_fusion(
    bound: &BoundQuery,
    inputs: &[LogicalPlan],
) -> Result<Option<PhysicalPlan>, ExactRecallLoweringError> {
    let mut lanes = inputs
        .iter()
        .filter(|input| !matches!(input, LogicalPlan::Empty(_)));
    let first = lanes.next();
    let second = lanes.next();
    if lanes.next().is_some() {
        return Err(ExactRecallLoweringError::InvalidFusionInputs);
    }

    let Some(first) = first else {
        return Ok(None);
    };
    let first = lower(bound, first)?;
    let Some(second) = second else {
        return Ok(Some(first));
    };
    Ok(Some(PhysicalPlan::fuse(
        first,
        lower(bound, second)?,
        RRF_K,
        OperatorBudget::new(0, SCAN_ROWS + LEXICAL_CANDIDATES, 0, 0),
        Estimate::Unknown,
    )?))
}

fn lower(
    bound: &BoundQuery,
    logical: &LogicalPlan,
) -> Result<PhysicalPlan, ExactRecallLoweringError> {
    let (input, operator) = match logical {
        LogicalPlan::AnnTopK(node) => {
            if bound.vector_dimension() != Some(node.vector_dimension().get()) {
                return Err(ExactRecallLoweringError::VectorDimensionMismatch);
            }
            return Ok(PhysicalPlan::leaf(
                bound,
                logical.scope(),
                AccessStrategy::ExactVectorScan { row_cap: SCAN_ROWS },
                OperatorBudget::new(SCAN_ROWS, SCAN_ROWS, 0, 0),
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
                OperatorBudget::new(u64::MAX, LEXICAL_CANDIDATES, 0, 0),
                Estimate::Unknown,
            )?);
        }
        LogicalPlan::Fuse(node) => {
            return lower_fusion(bound, node.inputs())?
                .ok_or(ExactRecallLoweringError::UnexpectedEmpty);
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
        LogicalPlan::Empty(_) => return Err(ExactRecallLoweringError::UnexpectedEmpty),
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

    let input = lower(bound, input)?;
    let budget = match operator {
        UnaryOperator::Filter(_) => input.budget(),
        UnaryOperator::Limit(limit) => OperatorBudget::new(0, limit.get() as u64, 0, 0),
        UnaryOperator::Hydrate { .. } => {
            let candidates = input.budget().candidates();
            OperatorBudget::new(candidates, candidates, HYDRATE_TEXT_BYTES, HYDRATE_EDGES)
        }
    };
    Ok(PhysicalPlan::unary(
        input,
        operator,
        budget,
        Estimate::Unknown,
    ))
}

#[cfg(test)]
#[path = "lower_tests.rs"]
mod tests;
