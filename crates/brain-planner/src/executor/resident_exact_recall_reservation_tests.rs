use brain_core::MemoryId;
use brain_index::{RankedItem, RankedItemId};

use super::super::relevance::CosineScale;
use super::PageReservation;
use crate::retrieval::fusion::{fuse_recall_rrf, FusedItem, DEFAULT_K};

const PAGE: usize = 10;

fn memory(slot: u64) -> MemoryId {
    MemoryId::from_raw(u128::from(slot))
}

fn item(slot: u64, rank: u32, score: f32) -> RankedItem {
    RankedItem {
        id: RankedItemId::Memory(memory(slot)),
        rank,
        score,
        snippet: None,
    }
}

/// A broad lane ranking `slots` in order with falling scores.
fn lane(slots: impl IntoIterator<Item = u64>) -> Vec<RankedItem> {
    slots
        .into_iter()
        .enumerate()
        .map(|(at, slot)| item(slot, at as u32 + 1, 1.0 - at as f32 / 100.0))
        .collect()
}

/// Question pairs that answer sit near 0.8; pairs that do not, near 0.2.
fn question_scale() -> CosineScale {
    CosineScale::new(
        vec![0.78, 0.80, 0.82, 0.79, 0.81, 0.83],
        vec![0.18, 0.20, 0.22, 0.19, 0.21, 0.17, 0.23],
    )
    .expect("both populations hold a cosine")
}

fn slots(ranks: &[FusedItem]) -> Vec<u64> {
    ranks
        .iter()
        .map(|item| match item.id {
            RankedItemId::Memory(id) => u64::try_from(id.raw()).expect("test slot"),
            _ => unreachable!("memory items only"),
        })
        .collect()
}

fn position(ranks: &[FusedItem], slot: u64) -> Option<usize> {
    slots(ranks).iter().position(|&held| held == slot)
}

/// Twenty memories both broad lanes agree on, and memory 100 that only the
/// answered-question lane holds, with the cue's question cosine `cosine`.
fn buried(cosine: f32) -> (Vec<FusedItem>, Vec<RankedItem>) {
    let broad = lane(1..=20);
    let questions = vec![item(100, 1, cosine)];
    let ranks = fuse_recall_rrf(&broad, &broad, &questions, &[], DEFAULT_K);
    (ranks, questions)
}

#[test]
fn a_confident_question_head_buried_by_the_broad_lanes_takes_the_last_page_place() {
    let (mut ranks, questions) = buried(0.82);
    let before = slots(&ranks);
    assert!(
        position(&ranks, 100).expect("fused") >= PAGE,
        "the broad lanes bury it: {before:?}"
    );

    let reservation = PageReservation::of_question_lane(&questions, Some(&question_scale()));
    let placed = reservation.place(&mut ranks, PAGE);

    assert_eq!(placed, vec![memory(100)]);
    let after = slots(&ranks);
    assert_eq!(after.len(), before.len(), "nothing is dropped");
    assert_eq!(
        after[..PAGE - 1],
        before[..PAGE - 1],
        "the page above it keeps its order"
    );
    assert_eq!(after[PAGE - 1], 100, "it takes the page's last place");
    assert_eq!(
        after[PAGE],
        before[PAGE - 1],
        "the displaced hit leads the rest"
    );
    let rest: Vec<u64> = before[PAGE..]
        .iter()
        .copied()
        .filter(|&slot| slot != 100)
        .collect();
    assert_eq!(
        after[PAGE + 1..],
        rest[..],
        "the rest keep their fused order"
    );
}

#[test]
fn a_head_already_on_the_page_uses_no_place_and_is_never_displaced() {
    let mut ranks = fuse_recall_rrf(&lane(1..=20), &lane(1..=20), &[], &[], DEFAULT_K);
    let on_page = slots(&ranks)[PAGE - 1];
    let questions = vec![item(on_page, 1, 0.82), item(15, 2, 0.81)];

    let placed = PageReservation::of_question_lane(&questions, Some(&question_scale()))
        .place(&mut ranks, PAGE);

    assert_eq!(
        placed,
        vec![memory(15)],
        "the on-page head leaves the place to the next"
    );
    let page = &slots(&ranks)[..PAGE];
    assert!(page.contains(&on_page), "the on-page head stays: {page:?}");
    assert_eq!(page[PAGE - 1], 15);
}

#[test]
fn a_head_weighing_removed_is_not_brought_back() {
    let (mut ranks, questions) = buried(0.82);
    ranks.retain(|item| item.id != RankedItemId::Memory(memory(100)));
    let before = slots(&ranks);

    let placed = PageReservation::of_question_lane(&questions, Some(&question_scale()))
        .place(&mut ranks, PAGE);

    assert!(placed.is_empty());
    assert_eq!(slots(&ranks), before);
}

#[test]
fn a_page_of_no_places_reserves_nothing() {
    let (mut ranks, questions) = buried(0.82);
    let before = slots(&ranks);

    let placed =
        PageReservation::of_question_lane(&questions, Some(&question_scale())).place(&mut ranks, 0);

    assert!(placed.is_empty());
    assert_eq!(slots(&ranks), before);
}

/// Twenty memories both broad lanes rank in order, with no question head.
fn lanes_only() -> Vec<FusedItem> {
    let broad = lane(1..=20);
    fuse_recall_rrf(&broad, &broad, &[], &[], DEFAULT_K)
}

fn lane_order(ranks: &[FusedItem], walk: &[u64]) -> Vec<u64> {
    slots(ranks)
        .into_iter()
        .filter(|slot| !walk.contains(slot))
        .collect()
}

#[test]
fn a_walk_answer_takes_a_reserved_place_without_reordering_lane_hits() {
    let mut ranks = lanes_only();
    let lanes = slots(&ranks);
    let reservation = PageReservation::default().with_walk(vec![memory(200), memory(15)]);

    assert_eq!(
        reservation.admit_walk(&mut ranks),
        1,
        "only the memory no lane found enters"
    );
    let admitted = ranks
        .iter()
        .find(|item| item.id == RankedItemId::Memory(memory(200)))
        .expect("admitted");
    assert!(
        admitted.contributing.is_empty(),
        "a walk memory casts no lane vote"
    );
    assert_eq!(
        position(&ranks, 200),
        Some(lanes.len()),
        "below every lane candidate"
    );

    let placed = reservation.place(&mut ranks, PAGE);

    assert_eq!(placed, vec![memory(200), memory(15)]);
    let after = slots(&ranks);
    assert_eq!(
        after[PAGE - 2..PAGE],
        [200, 15],
        "the last edge's memory first"
    );
    assert_eq!(
        after[..PAGE - 2],
        lanes[..PAGE - 2],
        "the lane page above keeps its order"
    );
    assert_eq!(
        lane_order(&ranks, &[200, 15]),
        lanes
            .iter()
            .copied()
            .filter(|&slot| slot != 15)
            .collect::<Vec<_>>(),
        "every lane hit keeps its relative order"
    );
}

#[test]
fn walk_places_leave_one_page_place_with_the_lanes() {
    let mut ranks = lanes_only();
    let walk: Vec<MemoryId> = (201..=205).map(memory).collect();
    let reservation = PageReservation::default().with_walk(walk);
    reservation.admit_walk(&mut ranks);

    let placed = reservation.place(&mut ranks, 3);

    assert_eq!(placed, vec![memory(201), memory(202)]);
    assert_eq!(
        slots(&ranks)[..3],
        [1, 201, 202],
        "the lanes keep the first place"
    );
}

#[test]
fn walk_places_go_ahead_of_the_question_head() {
    let (mut ranks, questions) = buried(0.82);
    let reservation = PageReservation::of_question_lane(&questions, Some(&question_scale()))
        .with_walk(vec![memory(200)]);
    reservation.admit_walk(&mut ranks);

    assert_eq!(reservation.place(&mut ranks.clone(), 2), vec![memory(200)]);
    let placed = reservation.place(&mut ranks, PAGE);

    assert_eq!(placed, vec![memory(200), memory(100)]);
    assert_eq!(slots(&ranks)[PAGE - 2..PAGE], [200, 100]);
}

#[test]
fn a_walk_memory_weighing_removed_is_not_brought_back() {
    let mut ranks = lanes_only();
    let reservation = PageReservation::default().with_walk(vec![memory(200)]);
    reservation.admit_walk(&mut ranks);
    ranks.retain(|item| item.id != RankedItemId::Memory(memory(200)));
    let before = slots(&ranks);

    assert!(reservation.place(&mut ranks, PAGE).is_empty());
    assert_eq!(slots(&ranks), before);
}

#[test]
fn an_edgeless_space_leaves_the_page_unchanged() {
    let mut ranks = lanes_only();
    let before = slots(&ranks);
    let reservation = PageReservation::default().with_walk(Vec::new());

    assert_eq!(reservation.admit_walk(&mut ranks), 0);
    assert!(reservation.place(&mut ranks, PAGE).is_empty());
    assert_eq!(slots(&ranks), before);
}

/// Page reservation guarantees over generated candidate lists.
mod properties {
    use brain_index::{RankedItem, RankedItemId};
    use proptest::collection::vec as pvec;
    use proptest::prelude::*;

    use super::{item, lane, memory, slots, CosineScale, PageReservation};
    use crate::retrieval::fusion::{fuse_recall_rrf, FusedItem, DEFAULT_K};

    fn ranks(lane: &[u64]) -> Vec<FusedItem> {
        let lane = super::lane(lane.iter().copied());
        fuse_recall_rrf(&lane, &lane, &[], &[], DEFAULT_K)
    }

    fn question_scales() -> impl Strategy<Value = CosineScale> {
        let population = || pvec(-1.0f32..=1.0, 1..12);
        (population(), population()).prop_map(|(answering, other)| {
            CosineScale::new(answering, other).expect("nonempty cosine populations")
        })
    }

    fn question_candidates(mut scores: Vec<f32>) -> (Vec<FusedItem>, Vec<RankedItem>) {
        scores.sort_by(|a, b| b.total_cmp(a));
        let questions: Vec<_> = scores
            .into_iter()
            .enumerate()
            .map(|(at, score)| item((2 * at + 1) as u64, at as u32 + 1, score))
            .collect();
        let broad = lane(1..=questions.len() as u64);
        let ranks = fuse_recall_rrf(&broad, &broad, &questions, &[], DEFAULT_K);
        (ranks, questions)
    }

    proptest! {
        #![proptest_config(ProptestConfig { cases: 256, ..ProptestConfig::default() })]

        #[test]
        fn a_head_below_the_scales_half_confidence_is_never_reserved(
            scale in question_scales(),
            scores in pvec(-1.0f32..=1.0, 0..24),
            page in 0usize..36,
        ) {
            let (mut ranks, questions) = question_candidates(scores);
            let reservation = PageReservation::of_question_lane(&questions, Some(&scale));

            for id in reservation.place(&mut ranks, page) {
                let head = questions.iter().find(|head| head.id == RankedItemId::Memory(id))
                    .expect("placement came from the question lane");
                prop_assert!(scale.confidence(head.score) >= 0.5);
            }
        }

        #[test]
        fn reserved_places_leave_one_page_place_for_the_lanes(
            scale in question_scales(),
            scores in pvec(-1.0f32..=1.0, 0..24),
            limit in 0usize..36,
        ) {
            let (mut ranks, mut questions) = question_candidates(scores);
            let page = limit.min(ranks.len());
            let room = page.saturating_sub(1);
            let (held, below): (Vec<_>, Vec<_>) = questions.iter()
                .filter(|head| scale.answers(head.score))
                .partition(|head| ranks[..page].iter().any(|hit| hit.id == head.id));
            let expected: Vec<_> = below.iter().take(room.saturating_sub(held.len()))
                .map(|head| head.id).collect();

            questions.reverse();
            let placed = PageReservation::of_question_lane(&questions, Some(&scale))
                .place(&mut ranks, limit);

            prop_assert!(placed.len() <= room);
            prop_assert_eq!(placed.into_iter().map(RankedItemId::Memory).collect::<Vec<_>>(), expected);
        }

        #[test]
        fn lane_order_is_kept_among_hits_not_reserved(
            scale in question_scales(),
            scores in pvec(-1.0f32..=1.0, 0..24),
            limit in 0usize..36,
        ) {
            let (mut ranks, questions) = question_candidates(scores);
            let before: Vec<_> = ranks.iter().map(|hit| hit.id).collect();
            let mut reserved: Vec<_> = before.iter().take(limit).copied().filter(|id| {
                questions.iter().any(|head| head.id == *id && scale.answers(head.score))
            }).collect();
            let placed = PageReservation::of_question_lane(&questions, Some(&scale))
                .place(&mut ranks, limit);
            reserved.extend(placed.into_iter().map(RankedItemId::Memory));

            let after = ranks.iter().map(|hit| hit.id).filter(|id| !reserved.contains(id));
            let expected = before.into_iter().filter(|id| !reserved.contains(id));
            prop_assert!(after.eq(expected));
        }

        #[test]
        fn a_space_without_a_question_scale_reserves_nothing(
            scores in pvec(-1.0f32..=1.0, 0..24),
            page in 0usize..36,
        ) {
            let (mut ranks, questions) = question_candidates(scores);
            let before = slots(&ranks);

            let placed = PageReservation::of_question_lane(&questions, None).place(&mut ranks, page);

            prop_assert!(placed.is_empty());
            prop_assert_eq!(slots(&ranks), before);
        }

        /// Whatever the lanes found and the walk answered, lane hits keep
        /// their relative order, at most one fewer than the page is reserved,
        /// a page always keeps a place it holds without reservation, and no
        /// walk answer means no change at all.
        #[test]
        fn walk_places_never_reorder_lane_hits_and_leave_the_lanes_a_place(
            lane in proptest::sample::subsequence((1u64..=40).collect::<Vec<_>>(), 0..=40),
            walk in pvec(1u64..=60, 0..9),
            page in 0usize..12,
        ) {
            let mut ranks = ranks(&lane);
            let before = slots(&ranks);
            let walk: Vec<u64> = walk.into_iter().fold(Vec::new(), |mut kept, slot| {
                if !kept.contains(&slot) { kept.push(slot); }
                kept
            });
            let reservation = PageReservation::default()
                .with_walk(walk.iter().copied().map(memory).collect());
            reservation.admit_walk(&mut ranks);
            let placed = reservation.place(&mut ranks, page);
            let after = slots(&ranks);
            let lane_order: Vec<u64> = after.iter().copied().filter(|slot| before.contains(slot) && !walk.contains(slot)).collect();
            let expected: Vec<u64> = before.iter().copied().filter(|slot| !walk.contains(slot)).collect();
            prop_assert_eq!(lane_order, expected);
            prop_assert!(placed.len() <= page.saturating_sub(1));
            let page_now = page.min(after.len());
            let placed: Vec<u64> = placed
                .iter()
                .map(|id| u64::try_from(id.raw()).expect("test slot"))
                .collect();
            if page_now > 0 {
                prop_assert!(after[..page_now].iter().any(|slot| !placed.contains(slot)));
            }
            if walk.is_empty() {
                prop_assert_eq!(after, before);
            }
        }
    }
}
