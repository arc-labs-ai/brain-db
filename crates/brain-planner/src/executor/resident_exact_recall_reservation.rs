//! A confident head of the answered-question lane keeps a place on the page.
//!
//! Rank fusion adds every lane's vote, so a memory that one precise lane
//! ranks first but the broad passage lanes rank low can fall below the page.
//! The answered-question lane matches the cue against questions the memory
//! was written to answer, and its score is the cue's cosine to the closest
//! one: the cosine the relevance judgement reads against the space's question
//! scale. A head of that lane ([`QUESTION_HEADS`] places deep) whose cosine
//! that scale judges answering (confidence at least one half) is reserved a
//! place: when weighing left it below the page, it takes the page's last
//! place, and the lowest page hit that is not a reserved head moves to just
//! below the page. At most
//! [`RESERVED_PLACES`] hits are placed this way, in lane rank order; a head
//! already on the page uses no reserved place. Without a measured question
//! scale nothing is reserved and the page is the fused order. A memory
//! weighing removed (forgotten, refused, below the salience floor, withheld
//! behind its summary) is never brought back.
//!
//! A graph walk's complete, kind-matching answer path reserves places the
//! same way, ahead of the question heads: the first admitted evidence memory
//! of each of its edges, last edge first. A walk memory no lane found enters
//! the candidates below every lane candidate with no lane vote, so it never
//! reorders lane evidence, and weighing judges it like any other. However
//! many places are reserved, at least one page place stays with the lanes.

use brain_core::MemoryId;
use brain_index::{RankedItem, RankedItemId};

use super::relevance::CosineScale;
use crate::retrieval::fusion::FusedItem;

/// How deep in the answered-question lane a head may be reserved.
pub const QUESTION_HEADS: usize = 2;
/// The most hits one page holds by reservation.
pub const RESERVED_PLACES: usize = 1;

/// The walk's answer memories, then the answered-question lane's confident
/// heads, in lane rank order.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PageReservation {
    walk: Vec<MemoryId>,
    heads: Vec<MemoryId>,
}

impl PageReservation {
    /// The heads of `ranked` (the answered-question lane, scored by the cue's
    /// question cosine, ranked from one) at most [`QUESTION_HEADS`] deep whose
    /// cosine `scale` judges answering, in rank order; none without a scale.
    pub fn of_question_lane(ranked: &[RankedItem], scale: Option<&CosineScale>) -> Self {
        let Some(scale) = scale else {
            return Self::default();
        };
        let mut heads: Vec<(u32, MemoryId)> = ranked
            .iter()
            .filter(|item| item.rank as usize <= QUESTION_HEADS && scale.answers(item.score))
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

    /// Adds each walk memory `ranks` does not hold below every candidate in
    /// it, in place order, with no lane vote. Returns how many were added.
    pub fn admit_walk(&self, ranks: &mut Vec<FusedItem>) -> usize {
        // With no lane candidate the floor is one rank-one vote's fused
        // score under the fusion constant, the most any single vote adds.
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
            // Halving keeps each admitted memory above zero and strictly
            // below the one before it, in place order, with no scale of its own.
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
    /// `limit` at the end of the page: walk memories first, then at most
    /// [`RESERVED_PLACES`] question heads; the reserved memories already on
    /// the page and those placed number at most one fewer than the page
    /// holds. Each placed memory displaces the lowest page hit that is not
    /// itself reserved, which moves, in its order, to just below the page.
    /// Returns the memories placed.
    pub fn place(&self, ranks: &mut Vec<FusedItem>, limit: usize) -> Vec<MemoryId> {
        let page = limit.min(ranks.len());
        let room = page.saturating_sub(1);
        let mut held = Vec::new();
        let mut below: Vec<(usize, MemoryId)> = Vec::new();
        let mut heads_below = 0;
        let reserved = self
            .walk
            .iter()
            .map(|memory| (*memory, true))
            .chain(self.heads.iter().map(|memory| (*memory, false)));
        for (memory, walked) in reserved {
            let target = RankedItemId::Memory(memory);
            match ranks.iter().position(|item| item.id == target) {
                Some(at) if at < page => held.push(at),
                Some(at)
                    if below.len() < room
                        && (walked || heads_below < RESERVED_PLACES)
                        && below.iter().all(|&(placed, _)| placed != at) =>
                {
                    heads_below += usize::from(!walked);
                    below.push((at, memory));
                }
                _ => {}
            }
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
