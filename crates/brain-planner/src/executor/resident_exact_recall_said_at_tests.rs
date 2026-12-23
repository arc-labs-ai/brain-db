use std::collections::HashSet;

use brain_core::MemoryId;
use brain_index::RankedItemId;

use super::raise_said_in_window;
use crate::retrieval::fusion::FusedItem;

fn memory(n: u128) -> MemoryId {
    MemoryId::from_be_bytes(n.to_be_bytes())
}

fn fused(scores: &[(u128, f64)]) -> Vec<FusedItem> {
    scores
        .iter()
        .map(|&(id, score)| FusedItem {
            id: RankedItemId::Memory(memory(id)),
            fused_score: score,
            contributing: Vec::new(),
            rerank_score: None,
        })
        .collect()
}

fn order(ranks: &[FusedItem]) -> Vec<RankedItemId> {
    ranks.iter().map(|item| item.id).collect()
}

#[test]
fn memories_said_in_the_window_rank_above_close_ones_said_outside_it() {
    let mut ranks = fused(&[(1, 0.040), (2, 0.039), (3, 0.038), (4, 0.020)]);
    let inside: HashSet<MemoryId> = [memory(3), memory(4)].into();
    raise_said_in_window(&mut ranks, 30, &inside);
    assert_eq!(
        order(&ranks),
        order(&fused(&[(3, 0.0), (4, 0.0), (1, 0.0), (2, 0.0)]))
    );
}

#[test]
fn the_window_raises_and_never_removes_a_memory() {
    let mut ranks = fused(&[(1, 0.9), (2, 0.5)]);
    let inside: HashSet<MemoryId> = [memory(2)].into();
    raise_said_in_window(&mut ranks, 30, &inside);
    assert_eq!(ranks.len(), 2);
    assert!(ranks.iter().all(|item| item.fused_score > 0.4));
    assert_eq!(order(&ranks)[0], RankedItemId::Memory(memory(1)));
}

#[test]
fn no_memory_in_the_window_leaves_the_ranking_unchanged() {
    let before = fused(&[(1, 0.04), (2, 0.03), (3, 0.03), (4, 0.01)]);
    let mut ranks = before.clone();
    raise_said_in_window(&mut ranks, 30, &HashSet::new());
    assert_eq!(order(&ranks), order(&before));
    for (after, before) in ranks.iter().zip(&before) {
        assert_eq!(after.fused_score.to_bits(), before.fused_score.to_bits());
    }
}
