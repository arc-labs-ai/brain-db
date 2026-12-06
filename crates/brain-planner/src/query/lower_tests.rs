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
fn lowering_refuses_graph_claim_txn() {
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
    let filtered = unary(limited, UnaryOperator::Limit(bound.limit()));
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

#[test]
fn rewritten_empty_plan_lowers_to_empty() {
    let authorized = bound(3, Some(384));
    let contradictory = RowPredicateSummary::Contradictory;
    let rewritten_recall = |lexical_predicate| {
        let vector = LogicalPlan::AnnTopK(AnnTopK::new(&authorized, 384, 12).unwrap());
        let lanes = vec![
            LogicalPlan::Filter(Filter::new(vector, contradictory).unwrap()),
            LogicalPlan::Filter(Filter::new(lexical(&authorized), lexical_predicate).unwrap()),
        ];
        let fused = LogicalPlan::Fuse(Fuse::new(lanes).unwrap());
        let limited = LogicalPlan::Limit(Limit::new(fused, authorized.limit().get()).unwrap());
        LogicalPlan::Hydrate(Hydrate::new(limited, true).unwrap())
            .rewrite(NonZeroUsize::new(2).unwrap())
    };

    let empty = rewritten_recall(contradictory);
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
    let fused_empty = LogicalPlan::Fuse(Fuse::new(vec![rewritten_recall(contradictory)]).unwrap());
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&authorized, &fused_empty),
        Ok(ExactRecallPlan::Empty(authorized.scope()))
    );
    let nested_empty = LogicalPlan::Limit(Limit::new(empty, authorized.limit().get()).unwrap());
    assert_eq!(
        PhysicalPlan::lower_exact_recall(&authorized, &nested_empty),
        Err(ExactRecallLoweringError::UnexpectedEmpty)
    );

    let partial = rewritten_recall(authorized.row_predicate());
    let outcome = PhysicalPlan::lower_exact_recall(&authorized, &partial).unwrap();
    assert_eq!(outcome.scope(), authorized.scope());
    let limited = unary(
        outcome.pipeline().unwrap(),
        UnaryOperator::Hydrate {
            include_edges: true,
        },
    );
    let filtered = unary(limited, UnaryOperator::Limit(authorized.limit()));
    access(
        unary(filtered, UnaryOperator::Filter(authorized.row_predicate())),
        AccessStrategy::GenerationPostings,
    );
}
