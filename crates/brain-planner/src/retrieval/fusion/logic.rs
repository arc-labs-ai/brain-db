//! Reciprocal Rank Fusion with a configured smoothing constant.
//!
//! Combines multiple retrievers' ranked outputs into one ranked list
//! using score-scale-invariant rank fusion:
//!
//! ```text
//! RRF_score(d) = Σ_i  w_i / (k + rank_i(d))
//! ```
//!
//! Where `i` iterates the retrievers that returned `d`, `w_i` is the
//! per-retriever weight (default 1.0), and `k` is the smoothing
//! constant configured in the plan, defaulting to [`DEFAULT_K`] when
//! the caller supplies no `k`.
//!
//! A lane's own score magnitude is discarded: only its rank enters the sum.

use std::collections::HashMap;

use brain_index::{RankedItem, RankedItemId};

use crate::retrieval::router::{PerRetrieverWeights, Retriever};

/// RRF smoothing constant when the caller supplies no `k`.
/// The value 30 is the only smoothing constant exercised by real traffic.
pub const DEFAULT_K: u32 = 30;

/// One fused result.
#[derive(Debug, Clone)]
pub struct FusedItem {
    pub id: RankedItemId,
    pub fused_score: f64,
    pub contributing: Vec<RetrieverContribution>,
    /// Cross-encoder relevance score, set by the rerank stage iff
    /// this item fell inside the rerank window and the encoder
    /// scored it. `None` means RRF-only — `fused_score` is the rank
    /// key. When `Some`, the list was re-sorted by this score.
    pub rerank_score: Option<f32>,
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

/// Fuse multiple ranked lists into a single ranked list.
///
/// `outputs`: one `(Retriever, ranked_items)` pair per
/// retriever. The same retriever should not appear twice —
/// duplicates silently sum their contributions (caller bug;
/// the planner won't construct such inputs).
///
/// `k`: configured smoothing constant, defaulting to [`DEFAULT_K`] (30)
/// when the caller supplies no `k`; smaller values
/// emphasise top results, larger values flatten the curve.
///
/// `weights`: per-retriever weights, defaulting to 1.0. The planner
/// resolves them by taking the **maximum** of the caller's
/// `fusion_config.weights`, the router's rule-derived weights and the
/// query class's profile weights, per retriever. A caller can therefore
/// raise a retriever's weight but never lower it below what the router
/// or the profile asked for. Only the semantic, lexical and graph
/// weights are read here.
///
/// Returns a `Vec<FusedItem>` sorted by `fused_score`
/// descending; ties broken by `(id-discriminant, id-bytes)`
/// ascending for deterministic output.
#[must_use]
pub fn fuse_rrf(
    outputs: &[(Retriever, Vec<RankedItem>)],
    k: u32,
    weights: &PerRetrieverWeights,
) -> Vec<FusedItem> {
    let k_f = f64::from(k);
    let mut accum: HashMap<RankedItemId, FusedItem> = HashMap::new();

    for (retriever, items) in outputs {
        let w = f64::from(weight_for(*retriever, weights));
        for item in items {
            let rank = f64::from(item.rank);
            let contribution = w / (k_f + rank);
            let entry = accum.entry(item.id).or_insert_with(|| FusedItem {
                id: item.id,
                fused_score: 0.0,
                contributing: Vec::new(),
                rerank_score: None,
            });
            entry.fused_score += contribution;
            entry.contributing.push(RetrieverContribution {
                retriever: *retriever,
                rank: item.rank,
                raw_score: item.score,
            });
        }
    }

    let mut out: Vec<FusedItem> = accum.into_values().collect();
    sort_by_fused_score(&mut out);
    out
}

fn weight_for(r: Retriever, w: &PerRetrieverWeights) -> f32 {
    match r {
        Retriever::Semantic => w.semantic,
        Retriever::Lexical => w.lexical,
        Retriever::Graph => w.graph,
    }
}

/// Re-sort a fused list by `fused_score` descending, breaking ties by
/// the same deterministic id key the fusion stage uses. Exposed so a
/// post-fusion scoring pass (e.g. the recency boost) can re-establish
/// the canonical order after mutating `fused_score`.
pub fn sort_by_fused_score(items: &mut [FusedItem]) {
    items.sort_by(|a, b| {
        b.fused_score
            .partial_cmp(&a.fused_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| id_sort_key(&a.id).cmp(&id_sort_key(&b.id)))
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
