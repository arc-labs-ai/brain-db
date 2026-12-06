use std::num::NonZeroU32;

use crate::retrieval::fusion::DEFAULT_K;

use super::super::logical::LogicalPlan;
use super::super::RowPredicateSummary;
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
    #[error("exact recall requires Hydrate over Limit over supported retrieval lanes")]
    InvalidShape,
    #[error("vector lane dimension differs from the bound query")]
    VectorDimensionMismatch,
    #[error("postings lane requires a bound cue")]
    MissingCue,
    #[error("exact recall requires at most one lane of each retrieval kind")]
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
        if matches!(logical, LogicalPlan::Empty(_)) {
            return Ok(ExactRecallPlan::Empty(bound.scope()));
        }
        let LogicalPlan::Hydrate(hydrate) = logical else {
            return Err(ExactRecallLoweringError::InvalidShape);
        };
        let LogicalPlan::Limit(limit) = hydrate.input() else {
            return Err(ExactRecallLoweringError::InvalidShape);
        };
        let ranked = match limit.input() {
            LogicalPlan::Fuse(fuse) => lower_fusion(bound, fuse.inputs())?,
            lane => Some(rank_single_lane(lower_lane(bound, lane)?.0)),
        };
        let Some(ranked) = ranked else {
            return Ok(ExactRecallPlan::Empty(bound.scope()));
        };
        let candidates = limit.limit().get() as u64;
        let limited = PhysicalPlan::unary(
            ranked,
            UnaryOperator::Limit(limit.limit()),
            OperatorBudget::new(0, candidates, 0, 0),
            Estimate::Unknown,
        );
        Ok(ExactRecallPlan::Pipeline(PhysicalPlan::unary(
            limited,
            UnaryOperator::Hydrate {
                include_edges: hydrate.include_edges(),
            },
            OperatorBudget::new(candidates, candidates, HYDRATE_TEXT_BYTES, HYDRATE_EDGES),
            Estimate::Unknown,
        )))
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
    let (first, first_strategy) = lower_lane(bound, first)?;
    let Some(second) = second else {
        return Ok(Some(rank_single_lane(first)));
    };
    let (second, second_strategy) = lower_lane(bound, second)?;
    if first_strategy == second_strategy {
        return Err(ExactRecallLoweringError::InvalidFusionInputs);
    }
    Ok(Some(PhysicalPlan::fuse(
        first,
        second,
        RRF_K,
        OperatorBudget::new(0, SCAN_ROWS + LEXICAL_CANDIDATES, 0, 0),
        Estimate::Unknown,
    )?))
}

fn rank_single_lane(lane: PhysicalPlan) -> PhysicalPlan {
    let budget = OperatorBudget::new(0, lane.budget().candidates(), 0, 0);
    PhysicalPlan::unary(
        lane,
        UnaryOperator::SingleLaneRrf { rrf_k: RRF_K },
        budget,
        Estimate::Unknown,
    )
}

fn lower_lane(
    bound: &BoundQuery,
    logical: &LogicalPlan,
) -> Result<(PhysicalPlan, AccessStrategy), ExactRecallLoweringError> {
    let (leaf, filter) = match logical {
        LogicalPlan::Filter(node) if node.predicate() == RowPredicateSummary::Filtered => {
            (node.input(), Some(node.predicate()))
        }
        _ => (logical, None),
    };
    let (strategy, budget) = match leaf {
        LogicalPlan::AnnTopK(node) => {
            if bound.vector_dimension() != Some(node.vector_dimension().get()) {
                return Err(ExactRecallLoweringError::VectorDimensionMismatch);
            }
            (
                AccessStrategy::ExactVectorScan { row_cap: SCAN_ROWS },
                OperatorBudget::new(SCAN_ROWS, SCAN_ROWS, 0, 0),
            )
        }
        LogicalPlan::LexicalTopK(_) => {
            if !bound.has_cue() {
                return Err(ExactRecallLoweringError::MissingCue);
            }
            (
                AccessStrategy::GenerationPostings,
                OperatorBudget::new(u64::MAX, LEXICAL_CANDIDATES, 0, 0),
            )
        }
        _ => return Err(ExactRecallLoweringError::InvalidShape),
    };

    let leaf = PhysicalPlan::leaf(bound, leaf.scope(), strategy, budget, Estimate::Unknown)?;
    let lane = match filter {
        Some(predicate) => PhysicalPlan::unary(
            leaf,
            UnaryOperator::Filter(predicate),
            budget,
            Estimate::Unknown,
        ),
        None => leaf,
    };
    Ok((lane, strategy))
}

#[cfg(test)]
#[path = "lower_tests.rs"]
mod tests;
