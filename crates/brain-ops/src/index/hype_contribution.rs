//! Account for the distinct recall added by the HyPE question pool.
//!
//! Pool ranks describe its own hits, not the fused order. Only memories absent
//! from the direct lane count as added recall.

use std::collections::HashSet;

/// What the question pool added to one read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Contribution {
    /// Question hits the probe returned, including repeated memory ids.
    pub question_hits: u64,
    /// Distinct memories those reduced to.
    pub memories: u64,
    /// Memories the direct lane had not found.
    pub novel: u64,
    /// Memories already in the direct hits, regardless of pool rank.
    pub redundant: u64,
}

impl Contribution {
    /// Novel memories as a share of the direct hit count, in hundredths of a
    /// percent, rounded down and capped at 10_000. No direct hits reports zero.
    #[must_use]
    pub fn novel_share_hundredths(&self, direct: u64) -> u32 {
        share_hundredths(self.novel, direct)
    }

    /// Whether the pool added no memories beyond the direct lane.
    #[must_use]
    pub fn was_inert(&self) -> bool {
        self.novel == 0
    }
}

/// Account for one probe, given the direct lane's ids and the pool's hits.
///
/// Each distinct pool memory is classified once as novel or redundant.
/// Full-width memory ids preserve namespace and slot identity. Counts saturate
/// at `u64::MAX`.
#[must_use]
pub fn account(direct: &[u128], question_hits: &[u128]) -> Contribution {
    let direct_memories: HashSet<u128> = direct.iter().copied().collect();
    let mut seen = HashSet::new();
    let mut contribution = Contribution::default();
    for &memory in question_hits {
        contribution.question_hits = contribution.question_hits.saturating_add(1);
        if !seen.insert(memory) {
            continue;
        }
        contribution.memories = contribution.memories.saturating_add(1);
        if direct_memories.contains(&memory) {
            contribution.redundant = contribution.redundant.saturating_add(1);
        } else {
            contribution.novel = contribution.novel.saturating_add(1);
        }
    }
    contribution
}

/// Running totals across reads for judging the question pool's aid budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PoolVerdict {
    pub reads: u64,
    pub inert_reads: u64,
    pub total_novel: u64,
    pub total_redundant: u64,
}

impl PoolVerdict {
    /// Record one read. All running totals saturate at `u64::MAX`.
    pub fn observe(&mut self, contribution: Contribution) {
        self.reads = self.reads.saturating_add(1);
        if contribution.was_inert() {
            self.inert_reads = self.inert_reads.saturating_add(1);
        }
        self.total_novel = self.total_novel.saturating_add(contribution.novel);
        self.total_redundant = self.total_redundant.saturating_add(contribution.redundant);
    }

    /// Share of reads with no novel memories, in hundredths of a percent,
    /// rounded down and capped at 10_000.
    /// No observed reads reports zero.
    #[must_use]
    pub fn inert_share_hundredths(&self) -> u32 {
        share_hundredths(self.inert_reads, self.reads)
    }
}

#[must_use]
fn share_hundredths(count: u64, total: u64) -> u32 {
    match u128::from(count)
        .saturating_mul(10_000)
        .checked_div(u128::from(total))
    {
        Some(share) => share.min(10_000) as u32,
        None => 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_memories_are_entirely_redundant() {
        let contribution = account(&[10, 20, 30], &[10, 20, 30]);
        assert_eq!(
            contribution,
            Contribution {
                question_hits: 3,
                memories: 3,
                novel: 0,
                redundant: 3,
            },
        );
        assert!(contribution.was_inert());
    }

    #[test]
    fn an_absent_memory_adds_recall() {
        let contribution = account(&[10, 20], &[30]);
        assert_eq!(contribution.novel, 1);
        assert_eq!(contribution.redundant, 0);
        assert!(!contribution.was_inert());
    }

    #[test]
    fn first_pool_hit_already_in_direct_is_redundant() {
        let contribution = account(&[10, 20, 30], &[30]);
        assert_eq!(contribution.redundant, 1);
        assert_eq!(contribution.novel, 0);
        assert!(contribution.was_inert());
    }

    #[test]
    fn reversed_pool_order_does_not_add_recall() {
        let contribution = account(&[10, 20, 30], &[30, 20, 10]);
        assert_eq!(contribution.redundant, 3);
        assert_eq!(contribution.novel, 0);
        assert_eq!(account(&[10], &[20, 10]).redundant, 1);
    }

    #[test]
    fn question_hits_reduce_to_distinct_memories() {
        let contribution = account(&[], &[10, 10, 10]);
        assert_eq!(contribution.question_hits, 3);
        assert_eq!(contribution.memories, 1);
        assert_eq!(contribution.novel, 1);
        assert_eq!(contribution.redundant, 0);
    }

    #[test]
    fn repeated_memories_are_classified_once() {
        let contribution = account(&[10, 10, 20], &[20, 20, 10]);
        assert_eq!(contribution.question_hits, 3);
        assert_eq!(contribution.memories, 2);
        assert_eq!(contribution.novel, 0);
        assert_eq!(contribution.redundant, 2);

        let repeated_hits = account(&[10, 20], &[10, 10, 20]);
        assert_eq!(repeated_hits.redundant, 2);
        assert!(repeated_hits.was_inert());
    }

    #[test]
    fn empty_pool_is_inert_and_has_zero_counts() {
        let contribution = account(&[10, 20], &[]);
        assert_eq!(contribution, Contribution::default());
        assert!(contribution.was_inert());
        assert_eq!(account(&[], &[]), Contribution::default());
    }

    #[test]
    fn empty_direct_makes_every_pool_memory_novel() {
        let contribution = account(&[], &[10, 20, 10, 30]);
        assert_eq!(contribution.question_hits, 4);
        assert_eq!(contribution.memories, 3);
        assert_eq!(contribution.novel, 3);
        assert_eq!(contribution.redundant, 0);
        assert!(!contribution.was_inert());
    }

    #[test]
    fn novel_share_handles_zero_rounding_and_extreme_counts() {
        let contribution = Contribution {
            novel: 1,
            ..Contribution::default()
        };
        assert_eq!(contribution.novel_share_hundredths(0), 0);
        assert_eq!(contribution.novel_share_hundredths(3), 3_333);
        assert_eq!(contribution.novel_share_hundredths(4), 2_500);
        assert_eq!(contribution.novel_share_hundredths(1), 10_000);
        let maximum = Contribution {
            novel: u64::MAX,
            ..Contribution::default()
        };
        assert_eq!(maximum.novel_share_hundredths(1), 10_000);
        assert_eq!(maximum.novel_share_hundredths(u64::MAX), 10_000);
        assert_eq!(Contribution::default().novel_share_hundredths(1), 0);
    }

    #[test]
    fn verdict_counts_only_added_recall_as_non_inert() {
        let mut verdict = PoolVerdict::default();
        assert_eq!(verdict.inert_share_hundredths(), 0);
        verdict.observe(account(&[10, 20], &[10, 20]));
        verdict.observe(account(&[10, 20], &[30, 40, 10]));
        verdict.observe(account(&[10, 20], &[20]));
        assert_eq!(
            verdict,
            PoolVerdict {
                reads: 3,
                inert_reads: 2,
                total_novel: 2,
                total_redundant: 4
            },
        );
        assert_eq!(verdict.inert_share_hundredths(), 6_666);
        verdict.observe(account(&[10], &[]));
        assert_eq!(verdict.reads, 4);
        assert_eq!(verdict.inert_reads, 3);
        assert_eq!(verdict.inert_share_hundredths(), 7_500);
    }

    #[test]
    fn memories_with_matching_low_bits_keep_their_namespace_and_slot() {
        let direct_memory = (1_u128 << 96) | (2_u128 << 64) | 7;
        let other_namespace = (3_u128 << 96) | (2_u128 << 64) | 7;
        let other_slot = (1_u128 << 96) | (4_u128 << 64) | 7;
        let contribution = account(
            &[direct_memory],
            &[direct_memory, other_namespace, other_slot, other_namespace],
        );
        assert_eq!(
            contribution,
            Contribution {
                question_hits: 4,
                memories: 3,
                novel: 2,
                redundant: 1
            },
        );
        assert!(!contribution.was_inert());
    }

    #[test]
    fn verdict_totals_saturate() {
        let mut verdict = PoolVerdict {
            reads: u64::MAX.saturating_sub(1),
            inert_reads: u64::MAX.saturating_sub(1),
            total_novel: u64::MAX.saturating_sub(1),
            total_redundant: u64::MAX.saturating_sub(1),
        };
        verdict.observe(account(&[10], &[10]));
        verdict.observe(account(&[], &[20]));
        assert_eq!(
            verdict,
            PoolVerdict {
                reads: u64::MAX,
                inert_reads: u64::MAX,
                total_novel: u64::MAX,
                total_redundant: u64::MAX,
            },
        );
        assert_eq!(verdict.inert_share_hundredths(), 10_000);
    }

    #[test]
    fn inert_share_is_bounded_even_for_externally_supplied_totals() {
        let mut verdict = PoolVerdict {
            inert_reads: u64::MAX,
            ..PoolVerdict::default()
        };
        assert_eq!(verdict.inert_share_hundredths(), 0);
        verdict.reads = 1;
        assert_eq!(verdict.inert_share_hundredths(), 10_000);
        verdict.reads = u64::MAX;
        assert_eq!(verdict.inert_share_hundredths(), 10_000);
    }
}
