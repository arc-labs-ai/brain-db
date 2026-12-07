use std::num::NonZeroU32;

use crate::recall_limits::{
    CANDIDATES, CLAIM_ROWS, GRAPH_EDGE_ENTRIES, LEXICAL_CANDIDATES, RETURNED_EDGES, SCAN_ROWS,
    TEXT_BYTES, TXN_OVERLAY_ENTRIES,
};
use crate::retrieval::fusion::DEFAULT_K;

use super::super::logical::{ClaimCell, ClaimLookup, LogicalPlan};
use super::super::RowPredicateSummary;
use super::{
    AccessStrategy, BoundQuery, Estimate, OperatorBudget, PhysicalPlan, PhysicalPlanError,
    QueryScope, UnaryOperator,
};

const RRF_K: NonZeroU32 = NonZeroU32::new(DEFAULT_K).expect("positive default RRF constant");

/// Result of lowering exact recall for one authorized generation.
#[derive(Debug, Eq, PartialEq)]
pub enum ExactRecallPlan {
    /// The query selects no rows and requires no access leaf.
    Empty(QueryScope),
    /// All access leaves read the same authorized generation.
    Pipeline(PhysicalPlan),
    /// A declared claim cell answered beside the ranked pipeline, which may select no rows.
    Claimed(ClaimedRecall),
}

/// Ranked pipeline plus the claim lane, which is answer data and never a fusion input.
#[derive(Debug, Eq, PartialEq)]
pub struct ClaimedRecall {
    ranked: Option<PhysicalPlan>,
    claim: ClaimLane,
}

/// Claim access leaf and the cell it reads, bounded by the claim row cap.
#[derive(Debug, Eq, PartialEq)]
pub struct ClaimLane {
    leaf: PhysicalPlan,
    cell: ClaimCell,
}

impl ClaimLane {
    #[must_use]
    pub fn leaf(&self) -> &PhysicalPlan {
        &self.leaf
    }

    #[must_use]
    pub fn cell(&self) -> &ClaimCell {
        &self.cell
    }

    #[must_use]
    pub fn row_limit(&self) -> u64 {
        self.leaf.budget().rows()
    }
}

impl ClaimedRecall {
    #[must_use]
    pub fn ranked(&self) -> Option<&PhysicalPlan> {
        self.ranked.as_ref()
    }

    #[must_use]
    pub fn claim(&self) -> &ClaimLane {
        &self.claim
    }
}

impl ExactRecallPlan {
    #[must_use]
    pub fn scope(&self) -> QueryScope {
        match self {
            Self::Empty(scope) => *scope,
            Self::Pipeline(plan) => plan.scope(),
            Self::Claimed(claimed) => claimed.claim.leaf.scope(),
        }
    }

    #[must_use]
    pub fn pipeline(&self) -> Option<&PhysicalPlan> {
        match self {
            Self::Empty(_) => None,
            Self::Pipeline(plan) => Some(plan),
            Self::Claimed(claimed) => claimed.ranked(),
        }
    }

    #[must_use]
    pub fn claim(&self) -> Option<&ClaimLane> {
        match self {
            Self::Claimed(claimed) => Some(&claimed.claim),
            Self::Empty(_) | Self::Pipeline(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum ExactRecallLoweringError {
    #[error(transparent)]
    Physical(#[from] PhysicalPlanError),
    #[error("exact recall operator {operator} has an unsupported input shape: {cause}")]
    InvalidShape {
        operator: &'static str,
        cause: UnsupportedShape,
    },
    #[error("vector lane dimension differs from the bound query")]
    VectorDimensionMismatch,
    #[error("postings lane requires a bound cue")]
    MissingCue,
    #[error("exact recall requires at most one lane of each retrieval kind")]
    InvalidFusionInputs,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum UnsupportedShape {
    #[error("exact recall must be rooted at Hydrate")]
    ExpectedHydrate,
    #[error("Hydrate must consume Limit")]
    ExpectedLimit,
    #[error("filter predicate is not supported on a retrieval lane")]
    UnsupportedPredicate,
    #[error("operator is not a retrieval lane")]
    NotARetrievalLane,
    #[error("claim lookup is answer data beside the ranked pipeline, not a ranked lane")]
    ClaimInsideRanked,
    #[error("transaction overlay must cover the whole ranked pipeline, not one lane")]
    OverlayInsideLane,
    #[error("graph expansion must seed from the fusion of its sibling direct lanes")]
    GraphInputNotDirectLanes,
}

impl PhysicalPlan {
    /// Lowers ranked lanes into generation-scoped access leaves.
    pub fn lower_exact_recall(
        bound: &BoundQuery,
        logical: &LogicalPlan,
    ) -> Result<ExactRecallPlan, ExactRecallLoweringError> {
        Self::lower_exact_recall_with_claims(bound, logical, None)
    }

    /// Lowers the ranked pipeline and, beside it, the claim lane for a declared cell.
    pub fn lower_exact_recall_with_claims(
        bound: &BoundQuery,
        logical: &LogicalPlan,
        claim: Option<&ClaimLookup>,
    ) -> Result<ExactRecallPlan, ExactRecallLoweringError> {
        let ranked = lower_ranked(bound, logical)?;
        let Some(claim) = claim else {
            return Ok(match ranked {
                Some(plan) => ExactRecallPlan::Pipeline(plan),
                None => ExactRecallPlan::Empty(bound.scope()),
            });
        };
        if claim.scope() != bound.scope() {
            return Err(PhysicalPlanError::ScopeMismatch.into());
        }
        let leaf = PhysicalPlan::leaf(
            bound,
            bound.scope(),
            AccessStrategy::Claim,
            OperatorBudget::new(CLAIM_ROWS as u64, CLAIM_ROWS as u64, 0, 0),
            Estimate::Unknown,
        )?;
        Ok(ExactRecallPlan::Claimed(ClaimedRecall {
            ranked,
            claim: ClaimLane {
                leaf,
                cell: claim.cell().clone(),
            },
        }))
    }
}

fn lower_ranked(
    bound: &BoundQuery,
    logical: &LogicalPlan,
) -> Result<Option<PhysicalPlan>, ExactRecallLoweringError> {
    if logical.scope() != bound.scope() {
        return Err(PhysicalPlanError::ScopeMismatch.into());
    }
    if matches!(logical, LogicalPlan::Empty(_)) {
        return Ok(None);
    }
    let LogicalPlan::Hydrate(hydrate) = logical else {
        return Err(invalid_shape(logical, UnsupportedShape::ExpectedHydrate));
    };
    let LogicalPlan::Limit(limit) = hydrate.input() else {
        return Err(invalid_shape(
            hydrate.input(),
            UnsupportedShape::ExpectedLimit,
        ));
    };
    let (ranked_input, overlay) = match limit.input() {
        LogicalPlan::TxnOverlay(overlay) => (overlay.input(), true),
        ranked => (ranked, false),
    };
    let ranked = match ranked_input {
        LogicalPlan::Fuse(fuse) => lower_fusion(bound, fuse.inputs())?,
        lane => {
            if matches!(lane, LogicalPlan::TxnOverlay(_)) {
                return Err(invalid_shape(lane, UnsupportedShape::OverlayInsideLane));
            }
            Some(rank_single_lane(lower_lane(bound, lane, &[])?.0))
        }
    };
    let Some(ranked) = ranked else {
        return Ok(None);
    };
    let candidates = limit.limit().get() as u64;
    let ranked = if overlay {
        PhysicalPlan::unary(
            ranked,
            UnaryOperator::TxnOverlay,
            OperatorBudget::new(TXN_OVERLAY_ENTRIES as u64, TXN_OVERLAY_ENTRIES as u64, 0, 0),
            Estimate::Unknown,
        )
    } else {
        ranked
    };
    let limited = PhysicalPlan::unary(
        ranked,
        UnaryOperator::Limit(limit.limit()),
        OperatorBudget::new(0, candidates, 0, 0),
        Estimate::Unknown,
    );
    Ok(Some(PhysicalPlan::unary(
        limited,
        UnaryOperator::Hydrate {
            include_edges: hydrate.include_edges(),
        },
        OperatorBudget::new(candidates, candidates, TEXT_BYTES, RETURNED_EDGES),
        Estimate::Unknown,
    )))
}

fn lower_fusion(
    bound: &BoundQuery,
    inputs: &[LogicalPlan],
) -> Result<Option<PhysicalPlan>, ExactRecallLoweringError> {
    let lanes = inputs
        .iter()
        .filter(|input| !matches!(input, LogicalPlan::Empty(_)));
    let mut lowered = Vec::with_capacity(inputs.len());
    let mut strategies = Vec::with_capacity(inputs.len());
    for lane in lanes {
        if matches!(lane, LogicalPlan::Fuse(_)) {
            return Err(invalid_shape(lane, UnsupportedShape::NotARetrievalLane));
        }
        if matches!(lane, LogicalPlan::TxnOverlay(_)) {
            return Err(invalid_shape(lane, UnsupportedShape::OverlayInsideLane));
        }
        let (plan, strategy) = lower_lane(bound, lane, inputs)?;
        if strategies.contains(&strategy) {
            return Err(ExactRecallLoweringError::InvalidFusionInputs);
        }
        strategies.push(strategy);
        lowered.push(plan);
    }
    if lowered.is_empty() {
        return Ok(None);
    }
    if lowered.len() == 1 {
        return Ok(lowered.pop().map(rank_single_lane));
    }
    Ok(Some(PhysicalPlan::fuse(
        lowered,
        RRF_K,
        OperatorBudget::new(0, CANDIDATES, 0, 0),
        Estimate::Unknown,
    )?))
}

fn invalid_shape(logical: &LogicalPlan, cause: UnsupportedShape) -> ExactRecallLoweringError {
    ExactRecallLoweringError::InvalidShape {
        operator: operator_name(logical),
        cause,
    }
}

fn operator_name(plan: &LogicalPlan) -> &'static str {
    match plan {
        LogicalPlan::Empty(_) => "Empty",
        LogicalPlan::ScopeScan(_) => "ScopeScan",
        LogicalPlan::Filter(_) => "Filter",
        LogicalPlan::AnnTopK(_) => "AnnTopK",
        LogicalPlan::LexicalTopK(_) => "LexicalTopK",
        LogicalPlan::GraphExpand(_) => "GraphExpand",
        LogicalPlan::ClaimLookup(_) => "ClaimLookup",
        LogicalPlan::Fuse(_) => "Fuse",
        LogicalPlan::TxnOverlay(_) => "TxnOverlay",
        LogicalPlan::Rerank(_) => "Rerank",
        LogicalPlan::Diversify(_) => "Diversify",
        LogicalPlan::Hydrate(_) => "Hydrate",
        LogicalPlan::Limit(_) => "Limit",
    }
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

/// Lowers one ranked lane; `siblings` are the fusion inputs the lane belongs to.
fn lower_lane(
    bound: &BoundQuery,
    logical: &LogicalPlan,
    siblings: &[LogicalPlan],
) -> Result<(PhysicalPlan, AccessStrategy), ExactRecallLoweringError> {
    let (leaf, filter) = unfiltered_leaf(logical);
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
        LogicalPlan::GraphExpand(node) => {
            if !seeds_from_direct_lanes(node.input(), siblings) {
                return Err(invalid_shape(
                    leaf,
                    UnsupportedShape::GraphInputNotDirectLanes,
                ));
            }
            (
                AccessStrategy::Graph,
                OperatorBudget::new(
                    GRAPH_EDGE_ENTRIES as u64,
                    GRAPH_EDGE_ENTRIES as u64,
                    0,
                    node.fanout().get() as u64,
                ),
            )
        }
        LogicalPlan::Filter(_) => {
            return Err(invalid_shape(leaf, UnsupportedShape::UnsupportedPredicate));
        }
        LogicalPlan::ClaimLookup(_) => {
            return Err(invalid_shape(leaf, UnsupportedShape::ClaimInsideRanked));
        }
        _ => return Err(invalid_shape(leaf, UnsupportedShape::NotARetrievalLane)),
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

fn unfiltered_leaf(logical: &LogicalPlan) -> (&LogicalPlan, Option<RowPredicateSummary>) {
    match logical {
        LogicalPlan::Filter(node) if node.predicate() == RowPredicateSummary::Filtered => {
            (node.input(), Some(node.predicate()))
        }
        _ => (logical, None),
    }
}

/// The executor seeds a graph lane from the fused hits of every direct lane in the same
/// fusion, so the expansion input must be exactly that fusion, in any lane order.
fn seeds_from_direct_lanes(seeds: &LogicalPlan, siblings: &[LogicalPlan]) -> bool {
    let LogicalPlan::Fuse(seeds) = seeds else {
        return false;
    };
    let seeds: Vec<&LogicalPlan> = seeds
        .inputs()
        .iter()
        .filter(|lane| !is_empty(lane))
        .collect();
    let direct: Vec<&LogicalPlan> = siblings
        .iter()
        .filter(|lane| !is_empty(lane))
        .filter(|lane| !matches!(unfiltered_leaf(lane).0, LogicalPlan::GraphExpand(_)))
        .collect();
    seeds.len() == direct.len()
        && seeds.iter().all(|lane| direct.contains(lane))
        && direct.iter().all(|lane| seeds.contains(lane))
}

fn is_empty(lane: &LogicalPlan) -> bool {
    matches!(lane, LogicalPlan::Empty(_))
}

#[cfg(test)]
#[path = "lower_tests.rs"]
mod tests;
