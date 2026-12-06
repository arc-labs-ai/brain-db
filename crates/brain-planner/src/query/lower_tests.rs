use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::super::super::logical::{
    AnnTopK, ClaimLookup, Filter, Fuse, GraphExpand, Hydrate, LexicalTopK, Limit, LogicalPlanError,
    TxnOverlay,
};
use super::super::RowPredicateSummary;
use super::*;

fn bound(generation: u128, dimension: Option<usize>) -> BoundQuery {
    let namespace = NamespaceUuid::parse_dir_name("00000000-0000-0000-0000-000000000001").unwrap();
    let identity = SpaceIdentity::new(
        namespace,
        SpaceId(Uuid::from_u128(2)),
        Uuid::from_u128(generation),
    )
    .unwrap();
    BoundQuery::new(
        QueryScope::from_authorized(identity),
        Some("cue"),
        dimension,
        RowPredicateSummary::Filtered,
        3,
        Instant::now() + Duration::from_secs(60),
    )
    .unwrap()
}

fn lexical(bound: &BoundQuery) -> LogicalPlan {
    LogicalPlan::LexicalTopK(LexicalTopK::new(bound, 12).unwrap())
}

fn recall(bound: &BoundQuery, include_edges: bool) -> LogicalPlan {
    let mut lanes = Vec::new();
    if let Some(dimension) = bound.vector_dimension() {
        let vector = LogicalPlan::AnnTopK(AnnTopK::new(bound, dimension, 12).unwrap());
        lanes.push(LogicalPlan::Filter(
            Filter::new(vector, bound.row_predicate()).unwrap(),
        ));
    }
    lanes.push(LogicalPlan::Filter(
        Filter::new(lexical(bound), bound.row_predicate()).unwrap(),
    ));
    let fused = LogicalPlan::Fuse(Fuse::new(lanes).unwrap());
    let limited = LogicalPlan::Limit(Limit::new(fused, bound.limit().get()).unwrap());
    LogicalPlan::Hydrate(Hydrate::new(limited, include_edges).unwrap())
}

fn unary(plan: &PhysicalPlan, operator: UnaryOperator) -> &PhysicalPlan {
    let PhysicalPlan::Unary(node) = plan else {
        panic!("expected {operator:?}, got {plan:?}");
    };
    assert_eq!(node.operator(), operator);
    node.input()
}

fn access(plan: &PhysicalPlan, strategy: AccessStrategy) {
    let PhysicalPlan::Access(node) = plan else {
        panic!("expected {strategy:?}, got {plan:?}");
    };
    assert_eq!(node.strategy(), strategy);
}

fn visit(plan: &PhysicalPlan, check: &mut impl FnMut(&PhysicalPlan)) {
    check(plan);
    match plan {
        PhysicalPlan::Access(_) => {}
        PhysicalPlan::Unary(node) => visit(node.input(), check),
        PhysicalPlan::Fuse(node) => {
            for input in node.inputs() {
                visit(input, check);
            }
        }
    }
}

#[test]
fn exact_recall_lowers_to_current_pipeline() {
    let bound = bound(3, Some(384));
    let outcome = PhysicalPlan::lower_exact_recall(&bound, &recall(&bound, true)).unwrap();
    let physical = outcome.pipeline().unwrap();
    let limited = unary(
        physical,
        UnaryOperator::Hydrate {
            include_edges: true,
        },
    );
    let PhysicalPlan::Fuse(fuse) = unary(limited, UnaryOperator::Limit(bound.limit())) else {
        panic!("expected two-lane fusion");
    };
    assert_eq!(fuse.rrf_k().get(), DEFAULT_K);
    let [vector, lexical] = fuse.inputs();
    let filter = UnaryOperator::Filter(bound.row_predicate());
    access(
        unary(vector, filter),
        AccessStrategy::ExactVectorScan { row_cap: 4096 },
    );
    access(unary(lexical, filter), AccessStrategy::GenerationPostings);
}

#[test]
fn lowering_preserves_scope_on_every_leaf() {
    let authorized = bound(3, Some(384));
    let other_generation = bound(4, Some(384));
    let logical = recall(&authorized, true);
    let outcome = PhysicalPlan::lower_exact_recall(&authorized, &logical).unwrap();
    let physical = outcome.pipeline().unwrap();

    let mut leaves = 0;
    visit(physical, &mut |node| {
        if let PhysicalPlan::Access(_) = node {
            assert_eq!(node.scope(), authorized.scope());
            leaves += 1;
        }
    });
    assert_eq!(leaves, 2);
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&other_generation, &logical),
        Err(ExactRecallLoweringError::Physical(
            PhysicalPlanError::ScopeMismatch
        ))
    );
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&bound(3, None), &logical),
        Err(ExactRecallLoweringError::VectorDimensionMismatch)
    );
}

#[test]
fn logical_constructors_refuse_graph_claim_txn() {
    let bound = bound(3, None);
    assert_eq!(
        GraphExpand::new(lexical(&bound), 1, 1),
        Err(LogicalPlanError::Unsupported)
    );
    assert_eq!(
        ClaimLookup::new(&bound, 1),
        Err(LogicalPlanError::Unsupported)
    );
    assert_eq!(
        TxnOverlay::new(lexical(&bound)),
        Err(LogicalPlanError::Unsupported)
    );
}

#[test]
fn lowered_budget_matches_resident_limits() {
    let bound = bound(3, Some(384));
    let outcome = PhysicalPlan::lower_exact_recall(&bound, &recall(&bound, true)).unwrap();
    let physical = outcome.pipeline().unwrap();
    assert_eq!(
        physical.budget(),
        OperatorBudget::new(3, 3, 8 * 1024 * 1024, 4096)
    );
    let limited = unary(
        physical,
        UnaryOperator::Hydrate {
            include_edges: true,
        },
    );
    assert_eq!(limited.budget(), OperatorBudget::new(0, 3, 0, 0));
    let fused = unary(limited, UnaryOperator::Limit(bound.limit()));
    assert_eq!(fused.budget(), OperatorBudget::new(0, 69_632, 0, 0));
    let PhysicalPlan::Fuse(fuse) = fused else {
        panic!("expected two-lane fusion");
    };
    let [vector, lexical] = fuse.inputs();
    let filter = UnaryOperator::Filter(bound.row_predicate());
    for (filtered, strategy, budget) in [
        (
            vector,
            AccessStrategy::ExactVectorScan { row_cap: 4096 },
            OperatorBudget::new(4096, 4096, 0, 0),
        ),
        (
            lexical,
            AccessStrategy::GenerationPostings,
            OperatorBudget::new(u64::MAX, 65_536, 0, 0),
        ),
    ] {
        assert_eq!(filtered.budget(), budget);
        let leaf = unary(filtered, filter);
        assert_eq!(leaf.budget(), budget);
        access(leaf, strategy);
    }
}

#[test]
fn cue_only_recall_omits_vector_lane() {
    let bound = bound(3, None);
    let outcome = PhysicalPlan::lower_exact_recall(&bound, &recall(&bound, false)).unwrap();
    let physical = outcome.pipeline().unwrap();
    let limited = unary(
        physical,
        UnaryOperator::Hydrate {
            include_edges: false,
        },
    );
    let ranked = unary(limited, UnaryOperator::Limit(bound.limit()));
    let filtered = unary(ranked, UnaryOperator::SingleLaneRrf { rrf_k: RRF_K });
    access(
        unary(filtered, UnaryOperator::Filter(bound.row_predicate())),
        AccessStrategy::GenerationPostings,
    );

    let no_cue = BoundQuery::new(
        bound.scope(),
        None,
        None,
        bound.row_predicate(),
        bound.limit().get(),
        bound.deadline(),
    )
    .unwrap();
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&no_cue, &recall(&bound, false)),
        Err(ExactRecallLoweringError::MissingCue)
    );
}

#[test]
fn rewritten_k_preserves_complete_exact_recall_lanes() {
    let bound = bound(3, Some(384));
    let logical = recall(&bound, true);
    let original = PhysicalPlan::lower_exact_recall(&bound, &logical).unwrap();
    let rewritten = logical.rewrite(NonZeroUsize::new(2).unwrap());
    let lowered = PhysicalPlan::lower_exact_recall(&bound, &rewritten).unwrap();
    assert_eq!(lowered, original);
}

fn hydrate_ranked(bound: &BoundQuery, ranked: LogicalPlan) -> LogicalPlan {
    let limited = LogicalPlan::Limit(Limit::new(ranked, bound.limit().get()).unwrap());
    LogicalPlan::Hydrate(Hydrate::new(limited, true).unwrap())
}

#[test]
fn rewritten_pruned_recall_preserves_surviving_lane_ranking() {
    let authorized = bound(3, Some(384));
    let contradictory = RowPredicateSummary::Contradictory;
    let filtered = authorized.row_predicate();
    let rewritten_recall = |vector_predicate, lexical_predicate| {
        let vector = LogicalPlan::AnnTopK(AnnTopK::new(&authorized, 384, 12).unwrap());
        let lanes = vec![
            LogicalPlan::Filter(Filter::new(vector, vector_predicate).unwrap()),
            LogicalPlan::Filter(Filter::new(lexical(&authorized), lexical_predicate).unwrap()),
        ];
        let fused = LogicalPlan::Fuse(Fuse::new(lanes).unwrap());
        hydrate_ranked(&authorized, fused).rewrite(NonZeroUsize::new(2).unwrap())
    };

    let empty = rewritten_recall(contradictory, contradictory);
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&authorized, &empty),
        Ok(ExactRecallPlan::Empty(authorized.scope()))
    );
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&bound(4, Some(384)), &empty),
        Err(ExactRecallLoweringError::Physical(
            PhysicalPlanError::ScopeMismatch
        ))
    );
    let fused_empty = LogicalPlan::Fuse(Fuse::new(vec![empty]).unwrap());
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&authorized, &hydrate_ranked(&authorized, fused_empty)),
        Ok(ExactRecallPlan::Empty(authorized.scope()))
    );

    for (logical, strategy, candidates, has_filter) in [
        (
            rewritten_recall(contradictory, filtered),
            AccessStrategy::GenerationPostings,
            LEXICAL_CANDIDATES,
            true,
        ),
        (
            rewritten_recall(filtered, contradictory),
            AccessStrategy::ExactVectorScan { row_cap: SCAN_ROWS },
            SCAN_ROWS,
            true,
        ),
        (
            hydrate_ranked(&authorized, lexical(&authorized)),
            AccessStrategy::GenerationPostings,
            LEXICAL_CANDIDATES,
            false,
        ),
    ] {
        let outcome = PhysicalPlan::lower_exact_recall(&authorized, &logical).unwrap();
        assert_eq!(outcome.scope(), authorized.scope());
        let plan = outcome.pipeline().unwrap();
        let limited = unary(
            plan,
            UnaryOperator::Hydrate {
                include_edges: true,
            },
        );
        let ranked = unary(limited, UnaryOperator::Limit(authorized.limit()));
        assert_eq!(ranked.budget(), OperatorBudget::new(0, candidates, 0, 0));
        let lane = unary(ranked, UnaryOperator::SingleLaneRrf { rrf_k: RRF_K });
        let leaf = if has_filter {
            unary(lane, UnaryOperator::Filter(filtered))
        } else {
            lane
        };
        access(leaf, strategy);
        assert!(plan
            .explain()
            .contains(&format!("SingleLaneRrf rrf_k={RRF_K}")));
    }
}

#[test]
fn lowering_refuses_incomplete_or_noncanonical_recall() {
    let bound = bound(3, Some(384));
    let fused = || LogicalPlan::Fuse(Fuse::new(vec![lexical(&bound)]).unwrap());
    let limited = || LogicalPlan::Limit(Limit::new(lexical(&bound), bound.limit().get()).unwrap());
    for logical in [
        lexical(&bound),
        fused(),
        limited(),
        LogicalPlan::Hydrate(Hydrate::new(lexical(&bound), false).unwrap()),
        hydrate_ranked(&bound, limited()),
        hydrate_ranked(&bound, LogicalPlan::Fuse(Fuse::new(vec![fused()]).unwrap())),
    ] {
        assert_eq!(
            PhysicalPlan::lower_exact_recall(&bound, &logical),
            Err(ExactRecallLoweringError::InvalidShape)
        );
    }
    let duplicate = LogicalPlan::Fuse(Fuse::new(vec![lexical(&bound), lexical(&bound)]).unwrap());
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&bound, &hydrate_ranked(&bound, duplicate)),
        Err(ExactRecallLoweringError::InvalidFusionInputs)
    );
}
