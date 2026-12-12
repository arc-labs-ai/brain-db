use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

use super::*;

fn bound(generation: u128, cue: Option<&str>, dimension: Option<usize>) -> BoundQuery {
    let identity = SpaceIdentity::new(
        NamespaceUuid::parse_dir_name("00000000-0000-0000-0000-000000000001")
            .expect("valid test namespace"),
        SpaceId(Uuid::from_u128(1)),
        Uuid::from_u128(generation),
    )
    .expect("valid test identity");
    BoundQuery::new(
        QueryScope::from_authorized(identity),
        cue,
        dimension,
        RowPredicateSummary::Unfiltered,
        1,
        Instant::now() + Duration::from_secs(60),
    )
    .expect("valid bound query")
}

fn scan(query: &BoundQuery) -> LogicalPlan {
    LogicalPlan::ScopeScan(ScopeScan::new(query).unwrap())
}

fn lexical(query: &BoundQuery) -> LogicalPlan {
    LogicalPlan::LexicalTopK(LexicalTopK::new(query, 1).unwrap())
}

#[test]
fn ann_topk_rejects_zero_or_oversized_k() {
    let query = bound(1, Some("cue"), Some(384));
    let max = MAX_LOGICAL_K;
    assert_eq!(AnnTopK::new(&query, 384, 0), Err(LogicalPlanError::ZeroK));
    assert_eq!(LexicalTopK::new(&query, 0), Err(LogicalPlanError::ZeroK));
    let actual = max + 1;
    let error = LogicalPlanError::KTooLarge { actual, max };
    assert_eq!(AnnTopK::new(&query, 384, actual), Err(error));
    assert_eq!(LexicalTopK::new(&query, actual), Err(error));
    assert_eq!(AnnTopK::new(&query, 384, max).unwrap().k().get(), max);
    assert_eq!(LexicalTopK::new(&query, max).unwrap().k().get(), max);
}

#[test]
fn ann_topk_rejects_wrong_vector_dim() {
    let query = bound(1, Some("cue"), Some(384));
    for actual in [0, 383, 385] {
        assert_eq!(
            AnnTopK::new(&query, actual, 1),
            Err(LogicalPlanError::VectorDimensionMismatch {
                expected: 384,
                actual,
            })
        );
    }
    let zero = bound(1, Some("cue"), Some(0));
    assert_eq!(
        ScopeScan::new(&zero),
        Err(LogicalPlanError::ZeroBoundVectorDimension)
    );
    assert_eq!(
        AnnTopK::new(&zero, 0, 1),
        Err(LogicalPlanError::ZeroBoundVectorDimension)
    );
    assert_eq!(
        LexicalTopK::new(&zero, 1),
        Err(LogicalPlanError::ZeroBoundVectorDimension)
    );
    let no_vector = bound(1, Some("cue"), None);
    assert_eq!(
        AnnTopK::new(&no_vector, 384, 1),
        Err(LogicalPlanError::MissingBoundVector)
    );
    let no_cue = bound(1, None, Some(384));
    assert_eq!(
        LexicalTopK::new(&no_cue, 1),
        Err(LogicalPlanError::MissingCue)
    );
    assert_eq!(
        AnnTopK::new(&no_cue, 384, 1)
            .unwrap()
            .vector_dimension()
            .get(),
        384
    );
}

#[test]
fn fuse_rejects_children_from_different_scopes() {
    let first = bound(1, Some("cue"), Some(384));
    let second = bound(2, Some("cue"), None);
    assert_eq!(
        Fuse::new(vec![lexical(&first), lexical(&second)]),
        Err(LogicalPlanError::ScopeMismatch)
    );
    let fused = Fuse::new(vec![
        LogicalPlan::AnnTopK(AnnTopK::new(&first, 384, 1).unwrap()),
        lexical(&first),
    ])
    .unwrap();
    assert_eq!(fused.inputs().len(), 2);
    assert_eq!(LogicalPlan::Fuse(fused).scope(), first.scope());
    assert_eq!(Fuse::new(vec![]), Err(LogicalPlanError::EmptyFuse));
    assert_eq!(
        Fuse::new((0..=MAX_FUSE_INPUTS).map(|_| lexical(&first)).collect()),
        Err(LogicalPlanError::FuseFanoutTooLarge {
            actual: MAX_FUSE_INPUTS + 1,
            max: MAX_FUSE_INPUTS,
        })
    );
    assert_eq!(
        Fuse::new(vec![scan(&first)]),
        Err(LogicalPlanError::IncompatibleInput { operator: "Fuse" })
    );
}

#[test]
fn logical_constructors_accept_valid_graph_claim_txn() {
    let query = bound(1, Some("cue"), None);
    assert!(GraphExpand::new(lexical(&query), 1, 1).is_ok());
    assert!(ClaimLookup::new(&query, ClaimCell::new([1; 16], "ns:name").unwrap()).is_ok());
    assert!(TxnOverlay::new(lexical(&query)).is_ok());
}

#[test]
fn claim_lookup_requires_declared_cell() {
    assert_eq!(
        ClaimCell::new([0; 16], "ns:name"),
        Err(LogicalPlanError::NilClaimSubject)
    );
    for predicate in ["", "name", ":name", "ns:", "ns:na me", "ns:a:b", "ns name"] {
        assert_eq!(
            ClaimCell::new([1; 16], predicate),
            Err(LogicalPlanError::MalformedClaimPredicate),
            "{predicate:?}"
        );
    }
    let cell = ClaimCell::new([1; 16], "ns:name").unwrap();
    assert_eq!(cell.subject(), &[1; 16]);
    assert_eq!(cell.predicate(), "ns:name");
    let query = bound(1, None, None);
    let lookup = ClaimLookup::new(&query, cell).unwrap();
    assert_eq!(lookup.scope(), query.scope());
}

#[test]
fn claim_cap_refuses_over_limit() {
    assert_eq!(
        crate::recall_limits::CLAIM_ROWS,
        crate::resolution::CELL_ROW_CAP
    );
    let query = bound(1, None, None);
    let lookup = ClaimLookup::new(&query, ClaimCell::new([1; 16], "ns:name").unwrap()).unwrap();
    assert_eq!(lookup.admit_cell_read(false), Ok(()));
    assert_eq!(
        lookup.admit_cell_read(true),
        Err(LogicalPlanError::ClaimCellOverCap {
            limit: crate::recall_limits::CLAIM_ROWS
        })
    );
}

#[test]
fn graph_expand_refuses_zero_or_over_limit_bounds() {
    let query = bound(1, Some("cue"), None);
    for (parameter, actual) in [("depth", 0), ("fanout", 0)] {
        let (depth, fanout) = if parameter == "depth" {
            (actual, 1)
        } else {
            (1, actual)
        };
        assert_eq!(
            GraphExpand::new(lexical(&query), depth, fanout),
            Err(LogicalPlanError::ZeroBound { parameter })
        );
    }
    for (parameter, limit) in [
        ("depth", crate::recall_limits::GRAPH_DEPTH),
        ("fanout", crate::recall_limits::GRAPH_FANOUT),
    ] {
        let (depth, fanout) = if parameter == "depth" {
            (limit + 1, 1)
        } else {
            (1, limit + 1)
        };
        assert_eq!(
            GraphExpand::new(lexical(&query), depth, fanout),
            Err(LogicalPlanError::BoundTooLarge {
                parameter,
                actual: limit + 1,
                limit,
            })
        );
    }
}

#[test]
fn fuse_refuses_more_than_four_inputs() {
    let query = bound(1, Some("cue"), None);
    assert_eq!(
        Fuse::new((0..=MAX_FUSE_INPUTS).map(|_| lexical(&query)).collect()),
        Err(LogicalPlanError::FuseFanoutTooLarge {
            actual: MAX_FUSE_INPUTS + 1,
            max: MAX_FUSE_INPUTS,
        })
    );
}

#[test]
fn limit_rejects_zero() {
    let query = bound(1, Some("cue"), None);
    assert_eq!(Limit::new(lexical(&query), 0), Err(LogicalPlanError::ZeroK));
    let max = MAX_LOGICAL_K;
    assert_eq!(
        Limit::new(lexical(&query), max + 1),
        Err(LogicalPlanError::KTooLarge {
            actual: max + 1,
            max,
        })
    );
    assert_eq!(
        Limit::new(scan(&query), 1),
        Err(LogicalPlanError::IncompatibleInput { operator: "Limit" })
    );
    assert_eq!(
        Hydrate::new(scan(&query), false),
        Err(LogicalPlanError::IncompatibleInput {
            operator: "Hydrate",
        })
    );
    let predicate = RowPredicateSummary::Filtered;
    let filter = Filter::new(lexical(&query), predicate).unwrap();
    assert_eq!(filter.predicate(), predicate);
    assert_eq!(filter.input().scope(), query.scope());
    let limit = Limit::new(LogicalPlan::Filter(filter), max).unwrap();
    assert_eq!(limit.limit().get(), max);
    assert_eq!(limit.input().scope(), query.scope());
    let hydrated = Hydrate::new(LogicalPlan::Limit(limit), true).unwrap();
    assert!(hydrated.include_edges());
    assert_eq!(hydrated.input().scope(), query.scope());
    let hydrated = LogicalPlan::Hydrate(hydrated);
    assert_eq!(hydrated.scope(), query.scope());
    assert_eq!(
        Filter::new(hydrated, predicate),
        Err(LogicalPlanError::IncompatibleInput { operator: "Filter" })
    );
}
