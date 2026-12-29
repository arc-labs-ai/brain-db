use super::super::{AnnTopK, BoundQuery, Fuse, Hydrate, LexicalTopK, Limit, QueryScope};
use super::*;
use std::time::{Duration, Instant};

use brain_core::SpaceId;
use brain_storage::{NamespaceUuid, SpaceIdentity};
use uuid::Uuid;

fn bound(generation: u128) -> BoundQuery {
    let scope = QueryScope::from_authorized(
        SpaceIdentity::new(
            NamespaceUuid::parse_dir_name("00000000-0000-0000-0000-000000000001").unwrap(),
            SpaceId(Uuid::from_u128(2)),
            Uuid::from_u128(generation),
        )
        .unwrap(),
    );
    BoundQuery::new(
        scope,
        Some("cue"),
        Some(384),
        RowPredicateSummary::Unfiltered,
        3,
        Instant::now() + Duration::from_secs(60),
    )
    .unwrap()
}

fn window(value: usize) -> NonZeroUsize {
    NonZeroUsize::new(value).unwrap()
}

fn ann(query: &BoundQuery) -> LogicalPlan {
    LogicalPlan::AnnTopK(AnnTopK::new(query, 384, 1).unwrap())
}

fn lexical(query: &BoundQuery) -> LogicalPlan {
    LogicalPlan::LexicalTopK(LexicalTopK::new(query, 1).unwrap())
}

fn limit(input: LogicalPlan, width: usize) -> LogicalPlan {
    LogicalPlan::Limit(Limit::new(input, width).unwrap())
}

fn fuse(inputs: Vec<LogicalPlan>) -> LogicalPlan {
    LogicalPlan::Fuse(Fuse::new(inputs).unwrap())
}

fn filtered(input: LogicalPlan, predicate: RowPredicateSummary) -> LogicalPlan {
    LogicalPlan::Filter(Filter::new(input, predicate).unwrap())
}

fn mixed_plan(query: &BoundQuery) -> LogicalPlan {
    let fused = fuse(vec![ann(query), limit(lexical(query), 2)]);
    let ranked = limit(filtered(fused, RowPredicateSummary::Filtered), 3);
    LogicalPlan::Hydrate(Hydrate::new(ranked, true).unwrap())
}

#[test]
fn filter_pushdown_preserves_results_shape() {
    let query = bound(1);
    let predicate = RowPredicateSummary::Filtered;
    let fused = fuse(vec![ann(&query), lexical(&query)]);
    assert_eq!(
        filtered(fused, predicate).rewrite(window(2)),
        fuse(vec![
            filtered(ann(&query), predicate),
            filtered(lexical(&query), predicate),
        ]),
    );

    let plan = mixed_plan(&query);
    let expected_fuse = fuse(vec![
        filtered(
            LogicalPlan::AnnTopK(AnnTopK::new(&query, 384, 6).unwrap()),
            predicate,
        ),
        limit(
            LogicalPlan::LexicalTopK(LexicalTopK::new(&query, 4).unwrap()),
            2,
        ),
    ]);
    let expected = LogicalPlan::Hydrate(
        Hydrate::new(limit(filtered(expected_fuse, predicate), 3), true).unwrap(),
    );
    assert_eq!(plan.rewrite(window(2)), expected);
}

#[test]
fn contradictory_filter_eliminates_probes() {
    let query = bound(1);
    let contradiction = |input| filtered(input, RowPredicateSummary::Contradictory);
    for ranked in [
        contradiction(fuse(vec![ann(&query), lexical(&query)])),
        fuse(vec![
            contradiction(ann(&query)),
            contradiction(lexical(&query)),
        ]),
    ] {
        let plan = LogicalPlan::Hydrate(Hydrate::new(limit(ranked, 3), true).unwrap());
        let rewritten = plan.rewrite(window(2));
        assert!(matches!(rewritten, LogicalPlan::Empty(_)));
        assert_eq!(rewritten.scope(), query.scope());
    }
}

#[test]
fn candidate_window_derives_lane_k() {
    let query = bound(1);
    for (factor, expected_k) in [(1, 3), (7, 21), (usize::MAX, MAX_LOGICAL_K)] {
        let input = limit(fuse(vec![ann(&query), lexical(&query)]), 3);
        let expected = limit(
            fuse(vec![
                LogicalPlan::AnnTopK(AnnTopK::new(&query, 384, expected_k).unwrap()),
                LogicalPlan::LexicalTopK(LexicalTopK::new(&query, expected_k).unwrap()),
            ]),
            3,
        );
        assert_eq!(input.rewrite(window(factor)), expected);
    }
}

#[test]
fn rewrite_is_idempotent() {
    let query = bound(1);
    let once = mixed_plan(&query).rewrite(window(2));
    let twice = mixed_plan(&query).rewrite(window(2)).rewrite(window(2));
    assert_eq!(once, twice);

    let ranked = || limit(fuse(vec![ann(&query), lexical(&query)]), 3);
    let unfiltered = filtered(ranked(), RowPredicateSummary::Unfiltered);
    assert_eq!(unfiltered.rewrite(window(2)), ranked().rewrite(window(2)));
}

#[test]
fn rewrite_never_changes_scope() {
    fn assert_scope(plan: &LogicalPlan, expected: QueryScope) {
        assert_eq!(plan.scope(), expected);
        match plan {
            LogicalPlan::Hydrate(node) => assert_scope(node.input(), expected),
            LogicalPlan::Limit(node) => assert_scope(node.input(), expected),
            LogicalPlan::Filter(node) => assert_scope(node.input(), expected),
            LogicalPlan::Fuse(node) => {
                for lane in node.inputs() {
                    assert_scope(lane, expected);
                }
            }
            LogicalPlan::AnnTopK(_) | LogicalPlan::LexicalTopK(_) => {}
            _ => panic!("unexpected node: {plan:?}"),
        }
    }

    let query = bound(42);
    let rewritten = mixed_plan(&query).rewrite(window(3));
    assert_scope(&rewritten, query.scope());
}
