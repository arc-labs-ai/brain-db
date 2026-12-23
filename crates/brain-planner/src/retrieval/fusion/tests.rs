//! Unit tests for recall's reciprocal rank fusion.

use brain_core::{MemoryId, StatementId};
use brain_index::{RankedItem, RankedItemId};

use super::{fuse_recall_rrf, FusedItem, DEFAULT_K};
use crate::retrieval::router::Retriever;

// ---------------------------------------------------------------------------
// Fixtures.
// ---------------------------------------------------------------------------

fn memory_item(slot: u64, rank: u32, score: f32) -> RankedItem {
    RankedItem {
        id: RankedItemId::Memory(MemoryId::pack(0, slot, 0)),
        rank,
        score,
        snippet: None,
    }
}

fn statement_item(byte: u8, rank: u32, score: f32) -> RankedItem {
    RankedItem {
        id: RankedItemId::Statement(StatementId::from([byte; 16])),
        rank,
        score,
        snippet: None,
    }
}

fn find<'a>(out: &'a [FusedItem], id: &RankedItemId) -> Option<&'a FusedItem> {
    out.iter().find(|i| &i.id == id)
}

fn approx_eq(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

fn semantic_only(items: &[RankedItem], k: u32) -> Vec<FusedItem> {
    fuse_recall_rrf(items, &[], &[], &[], k)
}

// ---------------------------------------------------------------------------
// The formula.
// ---------------------------------------------------------------------------

#[test]
fn one_ranking_scores_each_item_by_its_rank_alone() {
    let items = [
        memory_item(1, 1, 0.9),
        memory_item(2, 2, 0.7),
        memory_item(3, 10, 0.5),
    ];
    let fused = semantic_only(&items, DEFAULT_K);
    assert_eq!(fused.len(), 3);
    assert!(approx_eq(fused[0].fused_score, 1.0 / 31.0));
    assert!(approx_eq(fused[1].fused_score, 1.0 / 32.0));
    assert!(approx_eq(fused[2].fused_score, 1.0 / 40.0));
}

#[test]
fn an_item_in_two_lanes_sums_both_votes() {
    let semantic = [memory_item(7, 1, 0.9)];
    let lexical = [memory_item(7, 2, 5.5)];
    let fused = fuse_recall_rrf(&semantic, &lexical, &[], &[], DEFAULT_K);
    assert_eq!(fused.len(), 1);
    assert!(approx_eq(fused[0].fused_score, 1.0 / 31.0 + 1.0 / 32.0));
    let lanes: Vec<Retriever> = fused[0].contributing.iter().map(|c| c.retriever).collect();
    assert_eq!(lanes, vec![Retriever::Semantic, Retriever::Lexical]);
}

#[test]
fn raw_lane_scores_never_change_the_fused_order() {
    let semantic = [memory_item(1, 1, 0.99), memory_item(2, 2, 0.95)];
    let small = [memory_item(1, 1, 0.01), memory_item(3, 2, 0.005)];
    let huge = [memory_item(1, 1, 999.0), memory_item(3, 2, 500.0)];
    let a = fuse_recall_rrf(&semantic, &small, &[], &[], DEFAULT_K);
    let b = fuse_recall_rrf(&semantic, &huge, &[], &[], DEFAULT_K);
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b.iter()) {
        assert_eq!(x.id, y.id);
        assert!(approx_eq(x.fused_score, y.fused_score));
    }
}

#[test]
fn a_smaller_k_widens_the_top_rank_advantage() {
    let items = [memory_item(1, 1, 1.0), memory_item(2, 10, 1.0)];
    let low = semantic_only(&items, 30);
    let high = semantic_only(&items, 120);
    let ratio_low = low[0].fused_score / low[1].fused_score;
    let ratio_high = high[0].fused_score / high[1].fused_score;
    assert!(
        ratio_low > ratio_high,
        "lower k must widen the top-rank advantage; got low={ratio_low} high={ratio_high}",
    );
}

// ---------------------------------------------------------------------------
// Lane families.
// ---------------------------------------------------------------------------

#[test]
fn an_item_takes_at_most_one_lexical_vote() {
    let lexical = [memory_item(1, 1, 0.9), memory_item(1, 3, 0.4)];
    let fused = fuse_recall_rrf(&[], &lexical, &[], &[], DEFAULT_K);
    assert_eq!(fused.len(), 1);
    assert_eq!(fused[0].contributing.len(), 1);
    assert!(approx_eq(fused[0].fused_score, 1.0 / 31.0));
}

#[test]
fn each_statement_scorer_and_the_reverse_witnesses_vote_separately() {
    let first = vec![statement_item(1, 1, 0.9)];
    let second = vec![statement_item(1, 2, 0.8)];
    let reverse = [statement_item(1, 1, 0.5)];
    let fused = fuse_recall_rrf(&[], &[], &[first, second], &reverse, DEFAULT_K);
    assert_eq!(fused.len(), 1);
    assert_eq!(fused[0].contributing.len(), 3);
    assert!(fused[0]
        .contributing
        .iter()
        .all(|c| c.retriever == Retriever::Statement));
    assert!(approx_eq(fused[0].fused_score, 2.0 / 31.0 + 1.0 / 32.0));
}

// ---------------------------------------------------------------------------
// Ordering.
// ---------------------------------------------------------------------------

#[test]
fn equal_scores_break_by_id_ascending() {
    // Equal ranks summed and equal semantic cosines leave only the id.
    let semantic = [memory_item(2, 1, 0.8), memory_item(1, 2, 0.8)];
    let lexical = [memory_item(1, 1, 0.9), memory_item(2, 2, 0.8)];
    let fused = fuse_recall_rrf(&semantic, &lexical, &[], &[], DEFAULT_K);
    assert_eq!(fused.len(), 2);
    assert!(approx_eq(fused[0].fused_score, fused[1].fused_score));
    assert_eq!(fused[0].id, memory_item(1, 1, 0.0).id);
}

#[test]
fn equal_scores_put_the_semantically_scored_hit_first() {
    let semantic = [memory_item(9, 1, 0.9)];
    let lexical = [memory_item(1, 1, 0.9)];
    let fused = fuse_recall_rrf(&semantic, &lexical, &[], &[], DEFAULT_K);
    assert!(approx_eq(fused[0].fused_score, fused[1].fused_score));
    assert_eq!(fused[0].id, memory_item(9, 1, 0.0).id);
}

#[test]
fn no_lanes_fuse_to_nothing() {
    assert!(fuse_recall_rrf(&[], &[], &[], &[], DEFAULT_K).is_empty());
}

#[test]
fn memory_and_statement_ids_never_collide() {
    let semantic = [memory_item(1, 1, 0.9)];
    let statements = vec![vec![statement_item(1, 1, 0.9)]];
    let fused = fuse_recall_rrf(&semantic, &[], &statements, &[], DEFAULT_K);
    assert_eq!(fused.len(), 2);
    assert!(find(&fused, &memory_item(1, 1, 0.0).id).is_some());
    assert!(find(&fused, &statement_item(1, 1, 0.0).id).is_some());
}

// ---------------------------------------------------------------------------
// Properties.
// ---------------------------------------------------------------------------

mod rrf_properties {
    use super::*;

    use proptest::collection::vec as pvec;
    use proptest::prelude::*;

    /// Ids drawn from a small pool so they overlap across lanes; scores span
    /// negatives because fusion ignores magnitude.
    fn lane_strategy() -> impl Strategy<Value = Vec<RankedItem>> {
        pvec(
            (0u64..8u64, 1u32..1000u32, -5.0f32..5.0f32)
                .prop_map(|(slot, rank, score)| memory_item(slot, rank, score)),
            0..15,
        )
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 128,
            ..ProptestConfig::default()
        })]

        /// Arbitrary lanes never produce a non-finite score and always come
        /// back best first.
        #[test]
        fn fused_scores_are_finite_and_sorted(
            semantic in lane_strategy(),
            lexical in lane_strategy(),
            statements in pvec(lane_strategy(), 0..3),
            reverse in lane_strategy(),
        ) {
            let fused = fuse_recall_rrf(&semantic, &lexical, &statements, &reverse, DEFAULT_K);
            for f in &fused {
                prop_assert!(f.fused_score.is_finite(), "non-finite score {}", f.fused_score);
            }
            for w in fused.windows(2) {
                prop_assert!(w[0].fused_score >= w[1].fused_score - 1e-12);
            }
        }

        /// The statement scorers are interchangeable votes: their order never
        /// changes the fused result.
        #[test]
        fn statement_scorer_order_never_changes_the_result(
            statements in pvec(lane_strategy(), 0..4),
        ) {
            let mut reversed = statements.clone();
            reversed.reverse();
            let a = fuse_recall_rrf(&[], &[], &statements, &[], DEFAULT_K);
            let b = fuse_recall_rrf(&[], &[], &reversed, &[], DEFAULT_K);
            prop_assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b.iter()) {
                prop_assert_eq!(x.id, y.id);
                prop_assert!((x.fused_score - y.fused_score).abs() < 1e-12);
            }
        }

        /// Within one lane a better rank scores strictly higher.
        #[test]
        fn better_rank_scores_higher(r1 in 1u32..500u32, delta in 1u32..500u32) {
            let a = memory_item(1, r1, 0.5);
            let b = memory_item(2, r1 + delta, 0.5);
            let fused = semantic_only(&[a.clone(), b.clone()], DEFAULT_K);
            let sa = find(&fused, &a.id).unwrap().fused_score;
            let sb = find(&fused, &b.id).unwrap().fused_score;
            prop_assert!(sa > sb);
        }

        /// A single lane in rank order comes back in exactly that order.
        #[test]
        fn single_lane_preserves_rank_order(count in 1usize..12usize) {
            let items: Vec<RankedItem> = (0..count)
                .map(|i| memory_item(i as u64, (i as u32) + 1, 0.5))
                .collect();
            let want: Vec<RankedItemId> = items.iter().map(|it| it.id).collect();
            let got: Vec<RankedItemId> =
                semantic_only(&items, DEFAULT_K).iter().map(|f| f.id).collect();
            prop_assert_eq!(got, want);
        }
    }
}
