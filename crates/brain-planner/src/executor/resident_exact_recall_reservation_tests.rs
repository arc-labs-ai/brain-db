use brain_core::MemoryId;
use brain_index::{RankedItem, RankedItemId};

use super::super::relevance::CosineScale;
use super::{PageReservation, QUESTION_HEADS, RESERVED_PLACES};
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
/// answered-question lane holds, at `rank` with the cue's question cosine
/// `cosine`; memory 101 is the lane's other head when `second` is set.
fn buried(rank: u32, cosine: f32, second: Option<(u32, f32)>) -> (Vec<FusedItem>, Vec<RankedItem>) {
    let broad = lane(1..=20);
    let mut questions = vec![item(100, rank, cosine)];
    if let Some((rank, cosine)) = second {
        questions.push(item(101, rank, cosine));
    }
    let ranks = fuse_recall_rrf(
        &broad,
        &broad,
        std::slice::from_ref(&questions),
        &[],
        DEFAULT_K,
    );
    (ranks, questions)
}

#[test]
fn a_confident_question_head_buried_by_the_broad_lanes_takes_the_last_page_place() {
    let (mut ranks, questions) = buried(1, 0.82, None);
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
fn a_head_the_question_scale_does_not_judge_answering_keeps_its_fused_place() {
    let (mut ranks, questions) = buried(1, 0.2, None);
    let before = slots(&ranks);
    let scale = question_scale();
    assert!(!scale.answers(0.2));

    let placed =
        PageReservation::of_question_lane(&questions, Some(&scale)).place(&mut ranks, PAGE);

    assert!(placed.is_empty());
    assert_eq!(slots(&ranks), before);
}

#[test]
fn one_page_place_is_reserved_however_many_heads_are_confident() {
    assert_eq!(RESERVED_PLACES, 1);
    let (mut ranks, questions) = buried(1, 0.82, Some((2, 0.81)));
    let before = slots(&ranks);
    assert!(position(&ranks, 101).expect("fused") >= PAGE);

    let placed = PageReservation::of_question_lane(&questions, Some(&question_scale()))
        .place(&mut ranks, PAGE);

    assert_eq!(placed, vec![memory(100)], "the lane's first head, only");
    assert_eq!(position(&ranks, 100), Some(PAGE - 1));
    assert!(position(&ranks, 101).expect("kept") >= PAGE);
    assert_eq!(ranks.len(), before.len());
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
fn a_head_deeper_than_the_lane_heads_is_not_reserved() {
    let depth = QUESTION_HEADS as u32 + 1;
    let (mut ranks, questions) = buried(depth, 0.82, None);
    let before = slots(&ranks);

    let placed = PageReservation::of_question_lane(&questions, Some(&question_scale()))
        .place(&mut ranks, PAGE);

    assert!(placed.is_empty());
    assert_eq!(slots(&ranks), before);
}

#[test]
fn without_a_measured_question_scale_the_page_is_the_fused_order() {
    let (mut ranks, questions) = buried(1, 0.99, None);
    let before = slots(&ranks);

    let placed = PageReservation::of_question_lane(&questions, None).place(&mut ranks, PAGE);

    assert!(placed.is_empty());
    assert_eq!(slots(&ranks), before);
}

#[test]
fn a_head_weighing_removed_is_not_brought_back() {
    let (mut ranks, questions) = buried(1, 0.82, None);
    ranks.retain(|item| item.id != RankedItemId::Memory(memory(100)));
    let before = slots(&ranks);

    let placed = PageReservation::of_question_lane(&questions, Some(&question_scale()))
        .place(&mut ranks, PAGE);

    assert!(placed.is_empty());
    assert_eq!(slots(&ranks), before);
}

#[test]
fn a_page_of_no_places_reserves_nothing() {
    let (mut ranks, questions) = buried(1, 0.82, None);
    let before = slots(&ranks);

    let placed =
        PageReservation::of_question_lane(&questions, Some(&question_scale())).place(&mut ranks, 0);

    assert!(placed.is_empty());
    assert_eq!(slots(&ranks), before);
}
