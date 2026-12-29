//! The merge policy every lexical writer in this process is built with.
//!
//! Segments are tiered by their real document count on a grid anchored at the
//! smallest live segment. A writer commits one segment per commit and a merge
//! output holds at least `FAN_IN` segments, so the smallest live segment is the
//! size of the most recent commit: the bottom tier is the commit size measured
//! from the index itself. Tier `L` holds segments of
//! `[floor · FAN_IN^L, floor · FAN_IN^(L+1))` documents, and a tier holding
//! `FAN_IN` or more segments is merged whole.
//!
//! Guarantees, for an index of `N` live documents and `k = FAN_IN`:
//! - after merges settle, the index holds at most `(k − 1) · (⌊log_k N⌋ + 1)`
//!   segments, because every tier holds fewer than `k` and tiers span
//!   `[1, N]` documents;
//! - each merge grows the segment holding a document by a factor above
//!   `(2k − 1) / k`, because every other member of its tier holds more than
//!   `1/k` of its documents, so a document is rewritten fewer than
//!   `log_{(2k−1)/k} N` times and the total documents merged stay below
//!   `N · log_{(2k−1)/k} N`, whatever the commit sizes are.
//!
//! A segment whose live documents are all deleted counts as one document, so
//! the grid is defined for every index. Deleted documents leave a segment when
//! its tier merges, as they do under tantivy's default policy.
//!
//! tantivy asks the policy for candidates on its segment updater thread every
//! time the segment list changes, and expects the call to return quickly
//! (<https://docs.rs/tantivy/0.27.0/tantivy/indexer/trait.MergePolicy.html>).
//! Planning sorts the live segments, which number `O(log N)`.

use tantivy::merge_policy::{MergeCandidate, MergePolicy};
use tantivy::SegmentMeta;

/// The number of segments merged together, and the size ratio between two
/// tiers. It is tantivy 0.27's own default merge fan-in
/// (`DEFAULT_MIN_NUM_SEGMENTS_IN_MERGE` in `indexer/log_merge_policy.rs`,
/// applied by `LogMergePolicy::set_min_num_segments`,
/// <https://docs.rs/tantivy/0.27.0/tantivy/indexer/struct.LogMergePolicy.html>).
/// The tiers here are that same factor apart, so one merge of a tier always
/// lifts its output at least one tier.
pub const FAN_IN: usize = 8;

/// Tiers segments by document count from the commit size up; see the module
/// documentation for the bounds it keeps.
#[derive(Debug, Default, Clone, Copy)]
pub struct CommitSizedTiers;

impl MergePolicy for CommitSizedTiers {
    fn compute_merge_candidates(&self, segments: &[SegmentMeta]) -> Vec<MergeCandidate> {
        let sized: Vec<_> = segments
            .iter()
            .map(|segment| (segment.id(), segment.num_docs()))
            .collect();
        plan(&sized).into_iter().map(MergeCandidate).collect()
    }
}

/// The policy a lexical writer is built with.
#[must_use]
pub fn policy() -> Box<dyn MergePolicy> {
    Box::new(CommitSizedTiers)
}

/// The tiers to merge, each listed whole, from `(segment, live documents)`.
fn plan<T: Copy>(segments: &[(T, u32)]) -> Vec<Vec<T>> {
    let Some(floor) = segments.iter().map(|&(_, docs)| docs.max(1)).min() else {
        return Vec::new();
    };
    let fan_in = u32::try_from(FAN_IN).unwrap_or(u32::MAX);
    let mut tiered: Vec<(u32, T)> = segments
        .iter()
        .map(|&(id, docs)| ((docs.max(1) / floor).ilog(fan_in), id))
        .collect();
    tiered.sort_by_key(|&(tier, _)| tier);
    tiered
        .chunk_by(|left, right| left.0 == right.0)
        .filter(|tier| tier.len() >= FAN_IN)
        .map(|tier| tier.iter().map(|&(_, id)| id).collect())
        .collect()
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Arc;

    use proptest::prelude::*;
    use tantivy::schema::{Schema, INDEXED};
    use tantivy::{doc, Index};

    use super::*;

    /// The most segments a settled index of `docs` live documents may hold.
    fn segment_bound(docs: u64) -> u64 {
        let k = FAN_IN as u64;
        (k - 1) * (u64::from(docs.max(1).ilog(k)) + 1)
    }

    /// The most documents merging may rewrite while `docs` documents arrive:
    /// `N · log_{(2k−1)/k} N`. For `k = 8` the base is 15/8, so the constant
    /// relative to `N · log2 N` is `c = 1 / log2(15/8) ≈ 1.10`.
    fn merged_bound(docs: u64) -> f64 {
        let k = FAN_IN as f64;
        let n = docs as f64;
        n * n.log2() / ((2.0 * k - 1.0) / k).log2()
    }

    /// Drives the policy as tantivy would with merges that finish at once:
    /// one segment per commit, then every candidate merged until none
    /// remain. Returns the settled segments and the documents merged.
    fn simulate(commits: &[u32]) -> (Vec<(u64, u32)>, u64) {
        let mut segments: Vec<(u64, u32)> = Vec::new();
        let mut next_id = 0_u64;
        let mut merged = 0_u64;
        for &docs in commits {
            segments.push((next_id, docs));
            next_id += 1;
            loop {
                let candidates = plan(&segments);
                if candidates.is_empty() {
                    break;
                }
                for candidate in candidates {
                    let total: u32 = segments
                        .iter()
                        .filter(|(id, _)| candidate.contains(id))
                        .map(|&(_, docs)| docs)
                        .sum();
                    segments.retain(|(id, _)| !candidate.contains(id));
                    segments.push((next_id, total));
                    next_id += 1;
                    merged += u64::from(total);
                }
            }
        }
        (segments, merged)
    }

    /// Counts the live documents of every merge the wrapped policy starts.
    #[derive(Debug)]
    struct Recording {
        merged: Arc<AtomicU64>,
    }

    impl MergePolicy for Recording {
        fn compute_merge_candidates(&self, segments: &[SegmentMeta]) -> Vec<MergeCandidate> {
            let candidates = CommitSizedTiers.compute_merge_candidates(segments);
            let merged: u64 = candidates
                .iter()
                .flat_map(|candidate| candidate.0.iter())
                .filter_map(|id| segments.iter().find(|segment| segment.id() == *id))
                .map(|segment| u64::from(segment.num_docs()))
                .sum();
            self.merged.fetch_add(merged, Ordering::Relaxed);
            candidates
        }
    }

    #[test]
    fn segment_count_stays_logarithmic_in_documents_under_small_commits() {
        let mut schema = Schema::builder();
        let field = schema.add_u64_field("n", INDEXED);
        let index = Index::create_in_ram(schema.build());
        let mut writer = index
            .writer_with_num_threads::<tantivy::TantivyDocument>(
                1,
                super::super::writer_heap::bytes(),
            )
            .expect("writer");
        let merged = Arc::new(AtomicU64::new(0));
        writer.set_merge_policy(Box::new(Recording {
            merged: Arc::clone(&merged),
        }));
        // Commits of one to thirteen documents: far below tantivy's default
        // bottom level of 10,000, where every commit used to rewrite the
        // accumulated segment.
        let mut docs = 0_u64;
        for commit in 0..400_u64 {
            for _ in 0..=commit % 13 {
                writer.add_document(doc!(field => docs)).expect("add");
                docs += 1;
            }
            writer.commit().expect("commit");
        }
        writer.wait_merging_threads().expect("merges finish");
        let segments = index.searchable_segment_ids().expect("segments").len() as u64;
        assert!(
            segments <= segment_bound(docs),
            "{segments} segments for {docs} documents, bound {}",
            segment_bound(docs)
        );
        let merged = merged.load(Ordering::Relaxed);
        assert!(
            (merged as f64) <= merged_bound(docs),
            "{merged} documents merged for {docs} written, bound {}",
            merged_bound(docs)
        );
        let reader = index.reader().expect("reader");
        assert_eq!(reader.searcher().num_docs(), docs);
    }

    #[test]
    fn a_tier_below_the_fan_in_is_left_alone() {
        let segments: Vec<(u64, u32)> = (0..FAN_IN as u64 - 1).map(|id| (id, 12)).collect();
        assert!(plan(&segments).is_empty());
    }

    #[test]
    fn a_full_tier_merges_whole_and_leaves_larger_tiers_alone() {
        let mut segments: Vec<(u64, u32)> = (0..FAN_IN as u64).map(|id| (id, 12)).collect();
        segments.push((100, 12 * FAN_IN as u32));
        let candidates = plan(&segments);
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].len(), FAN_IN);
        assert!(!candidates[0].contains(&100));
    }

    #[test]
    fn a_fully_deleted_segment_tiers_as_one_document() {
        let segments: Vec<(u64, u32)> = (0..FAN_IN as u64).map(|id| (id, 0)).collect();
        assert_eq!(plan(&segments).len(), 1);
    }

    proptest! {
        #![proptest_config(ProptestConfig {
            cases: 128,
            ..ProptestConfig::default()
        })]

        /// Merge work is what a write pays after its ack. It must grow as
        /// `N log N` in the documents written, never as `N²`, for any mix of
        /// commit sizes, and the settled index must stay at a logarithmic
        /// segment count so a read opens few segments.
        #[test]
        fn total_merged_documents_stay_within_n_log_n_over_random_commit_sizes(
            commits in proptest::collection::vec(1_u32..=256, 1..1_500),
        ) {
            let docs: u64 = commits.iter().map(|&docs| u64::from(docs)).sum();
            let (segments, merged) = simulate(&commits);
            prop_assert!(
                (merged as f64) <= merged_bound(docs),
                "{merged} documents merged for {docs} written, bound {}",
                merged_bound(docs)
            );
            prop_assert!(segments.len() as u64 <= segment_bound(docs));
            prop_assert_eq!(segments.iter().map(|&(_, d)| u64::from(d)).sum::<u64>(), docs);
        }
    }
}
