use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::super::super::logical::{
    AnnTopK, ClaimLookup, Filter, Fuse, GraphExpand, Hydrate, LexicalTopK, Limit, LogicalPlanError,
    TxnOverlay,
};
use super::super::{QueryScope, RowPredicateSummary};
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
    let physical = PhysicalPlan::lower_exact_recall(&bound, &recall(&bound, true)).unwrap();
    let limited = unary(
        &physical,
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
    let physical = PhysicalPlan::lower_exact_recall(&authorized, &logical).unwrap();

    let mut leaves = 0;
    visit(&physical, &mut |node| {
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
    let physical = PhysicalPlan::lower_exact_recall(&bound, &recall(&bound, true)).unwrap();
    let expected = OperatorBudget::new(4096, 4096, 8 * 1024 * 1024, 4096);
    visit(&physical, &mut |node| assert_eq!(node.budget(), expected));

    let resident = include_str!("../executor/resident_space_search.rs");
    for (name, value) in [
        ("MAX_SCAN_ROWS", "4096"),
        ("MAX_SCAN_TEXT_BYTES", "8 * 1024 * 1024"),
        ("MAX_RETURNED_EDGES", "4096"),
    ] {
        let declaration = format!("const {name}: u64 = {value};");
        assert!(
            resident.lines().any(|line| line == declaration),
            "{name} drifted"
        );
    }
}

#[test]
fn cue_only_recall_omits_vector_lane() {
    let bound = bound(3, None);
    let physical = PhysicalPlan::lower_exact_recall(&bound, &recall(&bound, false)).unwrap();
    let limited = unary(
        &physical,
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
