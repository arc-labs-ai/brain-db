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

use brain_core::MemoryId;
use brain_index::{RankedItem, RankedItemId};

use super::relevance::CosineScale;
use crate::retrieval::fusion::FusedItem;

/// How deep in the answered-question lane a head may be reserved.
pub const QUESTION_HEADS: usize = 2;
/// The most hits one page holds by reservation.
pub const RESERVED_PLACES: usize = 1;

/// The answered-question lane's confident heads, in lane rank order.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PageReservation {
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
            heads: heads.into_iter().map(|(_, id)| id).collect(),
        }
    }

    /// Places the reserved heads that `ranks` holds below its first `limit`
    /// at the end of the page, in lane order. Each displaces the lowest page
    /// hit that is not itself a reserved head, which moves, in its order,
    /// to just below the page. Returns the memories placed.
    pub fn place(&self, ranks: &mut Vec<FusedItem>, limit: usize) -> Vec<MemoryId> {
        let page = limit.min(ranks.len());
        let mut held = Vec::new();
        let mut below = Vec::new();
        for head in &self.heads {
            let target = RankedItemId::Memory(*head);
            match ranks.iter().position(|item| item.id == target) {
                Some(at) if at < page => held.push(at),
                Some(at) if below.len() < RESERVED_PLACES => below.push((at, *head)),
                _ => {}
            }
        }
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
