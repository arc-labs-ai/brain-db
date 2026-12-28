//! Confident heads of the answered-question lane keep places on the page.
//!
//! Rank fusion adds every lane's vote, so a memory that one precise lane
//! ranks first but the broad passage lanes rank low can fall below the page.
//! The answered-question lane matches the cue against questions the memory
//! was written to answer, and its score is the cue's cosine to the closest
//! one: the cosine the relevance judgement reads against the space's question
//! scale. Every head that the scale judges answering (confidence at least
//! one half) is eligible. Heads below the page are placed at its end in lane
//! rank order while the page keeps one lane place. Each displaces the lowest
//! page hit that is not reserved, which moves to just below the page. A head
//! already on the page stays on the page. Without a measured question scale
//! no heads are reserved. A memory weighing removed (forgotten, refused,
//! below the salience floor, withheld behind its summary) is never brought back.
//!
//! A graph walk's complete, kind-matching answer path reserves places the
//! same way, ahead of the question heads: the first admitted evidence memory
//! of each of its edges, last edge first. A walk memory no lane found enters
//! the candidates below every lane candidate with no lane vote, so it never
//! reorders lane evidence, and weighing judges it like any other. However
//! many places are reserved, at least one page place stays with the lanes.
//!
//! Recall members lead the page. A walk memory takes only a page place no
//! member holds; an answering question head may displace the lowest member,
//! which stays listed among the recall's member sets.

use brain_core::MemoryId;
use brain_index::{RankedItem, RankedItemId};

use super::relevance::CosineScale;
use crate::retrieval::fusion::FusedItem;

/// The walk's answer memories, then the answered-question lane's confident
/// heads, in lane rank order.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PageReservation {
    walk: Vec<MemoryId>,
    heads: Vec<MemoryId>,
}

impl PageReservation {
    /// Every head of `ranked` (the answered-question lane) whose cosine
    /// `scale` judges answering, in rank order. No heads are reserved without
    /// a scale.
    pub fn of_question_lane(ranked: &[RankedItem], scale: Option<&CosineScale>) -> Self {
        let Some(scale) = scale else {
            return Self::default();
        };
        let mut heads: Vec<(u32, MemoryId)> = ranked
            .iter()
            .filter(|item| scale.answers(item.score))
            .filter_map(|item| match item.id {
                RankedItemId::Memory(id) => Some((item.rank, id)),
                _ => None,
            })
            .collect();
        heads.sort_unstable();
        Self {
            walk: Vec::new(),
            heads: heads.into_iter().map(|(_, id)| id).collect(),
        }
    }

    /// This reservation with `memories`, a walk answer's evidence in the
    /// order it reserves places, ahead of every question head.
    #[must_use]
    pub fn with_walk(mut self, memories: Vec<MemoryId>) -> Self {
        self.walk = memories;
        self
    }

    /// The walk memories this reservation holds, in place order.
    pub fn walk(&self) -> &[MemoryId] {
        &self.walk
    }

    /// Every memory this reservation may place: the walk's, then the heads.
    pub fn memories(&self) -> impl Iterator<Item = MemoryId> + '_ {
        self.walk.iter().chain(&self.heads).copied()
    }

    /// Adds each walk memory `ranks` does not hold below every candidate in
    /// it, in place order, with no lane vote. Returns how many were added.
    pub fn admit_walk(&self, ranks: &mut Vec<FusedItem>) -> usize {
        let mut floor = ranks
            .iter()
            .map(|item| item.fused_score)
            .reduce(f64::min)
            .unwrap_or_else(|| 1.0 / (f64::from(crate::retrieval::fusion::DEFAULT_K) + 1.0));
        let mut added = 0;
        for memory in &self.walk {
            let id = RankedItemId::Memory(*memory);
            if ranks.iter().any(|item| item.id == id) {
                continue;
            }
            floor /= 2.0;
            ranks.push(FusedItem {
                id,
                fused_score: floor,
                contributing: Vec::new(),
                rerank_score: None,
            });
            added += 1;
        }
        added
    }

    /// Places the reserved memories that `ranks` holds below its first
    /// `limit` at the end of the page, with walk memories first and then
    /// answering question heads in lane rank order. The page budget leaves
    /// one lane place and counts reserved memories already on the page.
    /// Each placed memory displaces the lowest page hit that is not itself
    /// reserved, which moves, in its order, to just below the page.
    /// Returns the memories placed.
    pub fn place(&self, ranks: &mut Vec<FusedItem>, limit: usize) -> Vec<MemoryId> {
        self.place_after(ranks, 0, limit)
    }

    /// [`Self::place`] on a page whose first `led` candidates are recall
    /// members. A walk memory takes only a page place no member holds, so
    /// members filling the page hold it against every walk answer. An
    /// answering question head may displace the lowest member on the page,
    /// one member per head, while the page keeps at least one place for
    /// members or lanes. With `led` zero this is exactly [`Self::place`].
    /// Returns the memories placed.
    pub fn place_after(
        &self,
        ranks: &mut Vec<FusedItem>,
        led: usize,
        limit: usize,
    ) -> Vec<MemoryId> {
        let page = limit.min(ranks.len());
        let room = page.saturating_sub(1);
        let position = |memory: MemoryId| {
            let target = RankedItemId::Memory(memory);
            ranks.iter().position(|item| item.id == target)
        };
        let held: Vec<usize> = self
            .memories()
            .filter_map(position)
            .filter(|&at| at < page)
            .collect();
        let mut walk_room = (led.min(page)..page)
            .filter(|at| !held.contains(at))
            .count();
        let mut below: Vec<(usize, MemoryId)> = Vec::new();
        let reserved = self
            .walk
            .iter()
            .map(|&memory| (memory, true))
            .chain(self.heads.iter().map(|&memory| (memory, false)));
        for (memory, walk) in reserved {
            let Some(at) = position(memory) else {
                continue;
            };
            if at < page
                || below.len() >= room
                || below.iter().any(|&(placed, _)| placed == at)
                || (walk && walk_room == 0)
            {
                continue;
            }
            if walk {
                walk_room -= 1;
            }
            below.push((at, memory));
        }
        below.truncate(room.saturating_sub(held.len()));
        let displaced: Vec<usize> = (0..page)
            .rev()
            .filter(|at| !held.contains(at))
            .take(below.len())
            .collect();
        below.truncate(displaced.len());
        if below.is_empty() {
            return Vec::new();
        }
        let order: Vec<usize> = (0..page)
            .filter(|at| !displaced.contains(at))
            .chain(below.iter().map(|&(at, _)| at))
            .chain(displaced.iter().rev().copied())
            .chain((page..ranks.len()).filter(|at| below.iter().all(|&(head, _)| head != *at)))
            .collect();
        let mut items: Vec<Option<FusedItem>> = ranks.drain(..).map(Some).collect();
        ranks.extend(order.into_iter().filter_map(|at| items[at].take()));
        below.into_iter().map(|(_, head)| head).collect()
    }
}

#[cfg(test)]
#[path = "resident_exact_recall_reservation_tests.rs"]
mod tests;
