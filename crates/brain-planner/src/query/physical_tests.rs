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
            PhysicalPlan::fuse(first, second, NonZeroU32::MIN, budget, estimate),
            Err(PhysicalPlanError::ScopeMismatch)
        );
    }
}

#[test]
fn reserved_access_strategies_refuse() {
    let authorized = scope(NamespaceUuid::allocate(), 1, 2);
    let bound = bound(authorized);
    let budget = OperatorBudget::new(4, 0, 0, 0);
    let build =
        |strategy| PhysicalPlan::leaf(&bound, authorized, strategy, budget, Estimate::Unknown);

    for strategy in [
        AccessStrategy::Ann,
        AccessStrategy::Graph,
        AccessStrategy::Claim,
    ] {
        assert_eq!(
            build(strategy),
            Err(PhysicalPlanError::ReservedAccessStrategy(strategy))
        );
    }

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
