use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::*;

fn scope(namespace: NamespaceUuid, space: u128, generation: u128) -> QueryScope {
    let identity = SpaceIdentity::new(
        namespace,
        SpaceId(Uuid::from_u128(space)),
        Uuid::from_u128(generation),
    )
    .expect("valid test identity");
    QueryScope::from_authorized(identity)
}

fn bound(scope: QueryScope) -> BoundQuery {
    BoundQuery::new(
        scope,
        Some("cue"),
        Some(384),
        RowPredicateSummary::Unfiltered,
        1,
        Instant::now() + Duration::from_secs(60),
    )
    .expect("valid bound query")
}

#[test]
fn leaf_cannot_change_scope() {
    let namespace = NamespaceUuid::allocate();
    let authorized = scope(namespace, 1, 2);
    let budget = OperatorBudget::new(4, 0, 0, 0);
    let estimate = Estimate::Unknown;

    for different in [
        scope(NamespaceUuid::allocate(), 1, 2),
        scope(namespace, 3, 2),
        scope(namespace, 1, 3),
    ] {
        let strategy = AccessStrategy::GenerationPostings;
        assert_eq!(
            PhysicalPlan::leaf(&bound(authorized), different, strategy, budget, estimate),
            Err(PhysicalPlanError::ScopeMismatch)
        );

        let first = PhysicalPlan::leaf(&bound(authorized), authorized, strategy, budget, estimate)
            .expect("authorized leaf");
        let second = PhysicalPlan::leaf(&bound(different), different, strategy, budget, estimate)
            .expect("separately authorized leaf");
        assert_eq!(first.scope(), authorized);
        assert_eq!(
            PhysicalPlan::fuse(vec![first, second], NonZeroU32::MIN, budget, estimate),
            Err(PhysicalPlanError::ScopeMismatch)
        );
    }
}

#[test]
fn physical_graph_claim_strategies_accepted() {
    let authorized = scope(NamespaceUuid::allocate(), 1, 2);
    let authorized_query = bound(authorized);
    let budget = OperatorBudget::new(4, 0, 0, 0);
    let build = |strategy| {
        PhysicalPlan::leaf(
            &authorized_query,
            authorized,
            strategy,
            budget,
            Estimate::Unknown,
        )
    };

    for strategy in [AccessStrategy::Graph, AccessStrategy::Claim] {
        let plan = build(strategy).expect("graph and claim leaves are accepted");
        assert_eq!(plan.scope(), authorized);
    }
    assert_eq!(
        build(AccessStrategy::Ann),
        Err(PhysicalPlanError::ReservedAccessStrategy(
            AccessStrategy::Ann
        ))
    );

    for row_cap in [0, 5] {
        assert_eq!(
            build(AccessStrategy::ExactVectorScan { row_cap }),
            Err(PhysicalPlanError::InvalidRowCap)
        );
    }
    let strategy = AccessStrategy::ExactVectorScan { row_cap: 4 };
    let plan = build(strategy).expect("scan at row ceiling");
    let PhysicalPlan::Access(access) = &plan else {
        panic!("expected an access leaf");
    };
    assert_eq!(access.strategy(), strategy);
    assert_eq!(plan.scope(), authorized);
    assert_eq!(plan.budget(), budget);
}

#[test]
fn physical_fuse_accepts_two_to_four_lanes() {
    let authorized = scope(NamespaceUuid::allocate(), 1, 2);
    let authorized_query = bound(authorized);
    let budget = OperatorBudget::new(4, 0, 0, 0);
    let lane = || {
        PhysicalPlan::leaf(
            &authorized_query,
            authorized,
            AccessStrategy::GenerationPostings,
            budget,
            Estimate::Unknown,
        )
        .unwrap()
    };
    for count in 2..=4 {
        let plan = PhysicalPlan::fuse(
            (0..count).map(|_| lane()).collect(),
            NonZeroU32::MIN,
            budget,
            Estimate::Unknown,
        )
        .unwrap();
        let PhysicalPlan::Fuse(fuse) = plan else {
            panic!("expected fuse")
        };
        assert_eq!(fuse.inputs().len(), count);
    }
}

#[test]
fn physical_fuse_txn_overlay_keeps_scope() {
    let authorized = scope(NamespaceUuid::allocate(), 1, 2);
    let authorized_query = bound(authorized);
    let budget = OperatorBudget::new(4, 0, 0, 0);
    let lane = |strategy| {
        PhysicalPlan::leaf(
            &authorized_query,
            authorized,
            strategy,
            budget,
            Estimate::Unknown,
        )
        .expect("authorized lane")
    };
    let fused = PhysicalPlan::fuse(
        vec![
            lane(AccessStrategy::GenerationPostings),
            lane(AccessStrategy::Graph),
            lane(AccessStrategy::Claim),
        ],
        NonZeroU32::MIN,
        budget,
        Estimate::Unknown,
    )
    .expect("three same-scope lanes");
    let overlaid = PhysicalPlan::unary(fused, UnaryOperator::TxnOverlay, budget, Estimate::Unknown);
    assert_eq!(overlaid.scope(), authorized);
}

#[test]
fn physical_fuse_refuses_bad_lane_count_and_scope() {
    let authorized = scope(NamespaceUuid::allocate(), 1, 2);
    let authorized_query = bound(authorized);
    let budget = OperatorBudget::new(4, 0, 0, 0);
    let lane = || {
        PhysicalPlan::leaf(
            &authorized_query,
            authorized,
            AccessStrategy::GenerationPostings,
            budget,
            Estimate::Unknown,
        )
        .unwrap()
    };
    for count in [1, 5] {
        assert_eq!(
            PhysicalPlan::fuse(
                (0..count).map(|_| lane()).collect(),
                NonZeroU32::MIN,
                budget,
                Estimate::Unknown
            ),
            Err(PhysicalPlanError::InvalidFuseInputCount)
        );
    }
    let other = scope(NamespaceUuid::allocate(), 3, 2);
    let other_lane = PhysicalPlan::leaf(
        &bound(other),
        other,
        AccessStrategy::GenerationPostings,
        budget,
        Estimate::Unknown,
    )
    .unwrap();
    assert_eq!(
        PhysicalPlan::fuse(
            vec![lane(), other_lane],
            NonZeroU32::MIN,
            budget,
            Estimate::Unknown
        ),
        Err(PhysicalPlanError::ScopeMismatch)
    );
}
