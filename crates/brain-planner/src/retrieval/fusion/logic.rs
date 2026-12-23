//! Reciprocal Rank Fusion with a configured smoothing constant.
//!
//! Combines the recall lanes' ranked outputs into one ranked list
//! using score-scale-invariant rank fusion:
//!
//! ```text
//! RRF_score(d) = Σ_i  1 / (k + rank_i(d))
//! ```
//!
//! Where `i` iterates the rankings that returned `d` and `k` is the
//! smoothing constant configured in the plan, defaulting to [`DEFAULT_K`]
//! when the caller supplies no `k`.
//!
//! A lane's own score magnitude is discarded: only its rank enters the sum.

use std::cmp::Ordering;
use std::collections::HashMap;

use brain_index::{RankedItem, RankedItemId};

use crate::retrieval::router::Retriever;

/// RRF smoothing constant when the caller supplies no `k`.
/// The value 30 is the only smoothing constant exercised by real traffic.
pub const DEFAULT_K: u32 = 30;

/// One fused result.
#[derive(Debug, Clone)]
pub struct FusedItem {
    pub id: RankedItemId,
    pub fused_score: f64,
    pub contributing: Vec<RetrieverContribution>,
    /// Cross-encoder relevance score. Recall runs no cross-encoder, so it
    /// is always `None` and `fused_score` is the rank key.
    pub rerank_score: Option<f32>,
}

impl FusedItem {
    /// The semantic lane's cosine for this item; `None` when the semantic
    /// lane did not score it.
    #[must_use]
    pub fn semantic_cosine(&self) -> Option<f32> {
        self.contributing
            .iter()
            .find(|c| matches!(c.retriever, Retriever::Semantic))
            .map(|c| c.raw_score)
    }

    /// This item's place in a best-first order keyed on `score`.
    #[must_use]
    pub fn recall_rank(&self, score: f64) -> RecallRank<[u8; 17]> {
        RecallRank::new(score, self.semantic_cosine(), id_sort_key(&self.id))
    }
}

/// The key a final recall order is decided on: the ranking score, then the
/// semantic cosine, then the id.
///
/// Equal scores put the higher semantic cosine first, and a hit the semantic
/// lane did not score after every hit it did; equal cosines fall back to the
/// ascending id, so the order is deterministic.
#[derive(Debug, Clone, Copy)]
pub struct RecallRank<I> {
    score: f64,
    cosine: Option<f32>,
    id: I,
}

impl<I: Ord> RecallRank<I> {
    #[must_use]
    pub fn new(score: f64, cosine: Option<f32>, id: I) -> Self {
        Self { score, cosine, id }
    }

    /// `Less` when `self` ranks ahead of `other`.
    #[must_use]
    pub fn best_first(&self, other: &Self) -> Ordering {
        other
            .score
            .partial_cmp(&self.score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| match (self.cosine, other.cosine) {
                (Some(left), Some(right)) => right.total_cmp(&left),
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (None, None) => Ordering::Equal,
            })
            .then_with(|| self.id.cmp(&other.id))
    }
}

/// Per-retriever contribution to a fused item — surfaces in
/// EXPLAIN/TRACE so clients can see which retriever brought this item
/// into the result.
#[derive(Debug, Clone, Copy)]
pub struct RetrieverContribution {
    pub retriever: Retriever,
    pub rank: u32,
    pub raw_score: f32,
}

/// Exact recall fuses the semantic lane, one merged passage lexical ranking,
/// each statement scorer's ranking as its own vote, and one independent ranking
/// of reverse-index witnesses. The statement scorers and the reverse witnesses
/// use the Statement contribution family on the wire. An item receives at most
/// one lexical vote. Returns the fused items in [`RecallRank`] order on
/// `fused_score`.
#[must_use]
pub fn fuse_recall_rrf(
    semantic: &[RankedItem],
    lexical: &[RankedItem],
    statements: &[Vec<RankedItem>],
    reverse: &[RankedItem],
    k: u32,
) -> Vec<FusedItem> {
    fuse_ranked(
        [
            (Retriever::Semantic, semantic),
            (Retriever::Lexical, lexical),
        ]
        .into_iter()
        .chain(
            statements
                .iter()
                .map(|scorer| (Retriever::Statement, scorer.as_slice())),
        )
        .chain([(Retriever::Statement, reverse)]),
        k,
    )
}

fn fuse_ranked<'a>(
    outputs: impl IntoIterator<Item = (Retriever, &'a [RankedItem])>,
    k: u32,
) -> Vec<FusedItem> {
    let k_f = f64::from(k);
    let mut accum: HashMap<RankedItemId, FusedItem> = HashMap::new();

    for (retriever, items) in outputs {
        for item in items {
            let contribution = 1.0 / (k_f + f64::from(item.rank));
            let entry = accum.entry(item.id).or_insert_with(|| FusedItem {
                id: item.id,
                fused_score: 0.0,
                contributing: Vec::new(),
                rerank_score: None,
            });
            if retriever == Retriever::Lexical
                && entry
                    .contributing
                    .iter()
                    .any(|vote| vote.retriever == retriever)
            {
                continue;
            }
            entry.fused_score += contribution;
            entry.contributing.push(RetrieverContribution {
                retriever,
                rank: item.rank,
                raw_score: item.score,
            });
        }
    }

    let mut out: Vec<FusedItem> = accum.into_values().collect();
    sort_by_fused_score(&mut out);
    out
}

/// Sort a fused list into [`RecallRank`] order on `fused_score`. A
/// post-fusion scoring pass calls this to re-establish the canonical
/// order after changing `fused_score`.
pub fn sort_by_fused_score(items: &mut [FusedItem]) {
    items.sort_by(|a, b| {
        a.recall_rank(a.fused_score)
            .best_first(&b.recall_rank(b.fused_score))
    });
}

/// Deterministic 17-byte sort key for `RankedItemId`. Tag
/// byte distinguishes variants; the trailing 16 bytes are the
/// inner id's big-endian representation. Matches the
/// `BrainGraphRetriever`'s tie-break convention.
fn id_sort_key(id: &RankedItemId) -> [u8; 17] {
    let mut key = [0u8; 17];
    match id {
        RankedItemId::Memory(m) => {
            key[0] = 0;
            key[1..].copy_from_slice(&m.raw().to_be_bytes());
        }
        RankedItemId::Statement(s) => {
            key[0] = 1;
            key[1..].copy_from_slice(&s.to_bytes());
        }
        RankedItemId::Entity(e) => {
            key[0] = 2;
            key[1..].copy_from_slice(&e.to_bytes());
        }
        RankedItemId::Relation(r) => {
            key[0] = 3;
            key[1..].copy_from_slice(&r.to_bytes());
        }
    }
    key
}

#[cfg(test)]
#[path = "tests.rs"]
mod tests;
