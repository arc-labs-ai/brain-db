//! Answers remain reusable only while every space's authoritative tip matches.
//!
//! Tip changes, including regressions, remove cached answers. FORGET and erasure
//! require explicit space invalidation even when the tip remains unchanged.

use std::collections::HashMap;
use std::rc::Rc;

use brain_storage::frames::Tip;

/// Digest of the cue vector's little-endian lanes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CueDigest(pub [u8; 32]);

/// Digest of the restrictions applied to a read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FilterDigest(pub [u8; 32]);

/// What a cached answer was computed against.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ResultKey {
    /// Hash of the cue vector, independent of its source text.
    pub cue: CueDigest,
    pub namespace_id: u32,
    /// The distinct spaces read, in ascending order.
    spaces: Vec<[u8; 16]>,
    pub top_k: u32,
    /// Hash of all other restrictions on the read.
    pub filters: FilterDigest,
}

impl ResultKey {
    /// Sorts and deduplicates spaces so equivalent space sets share an entry.
    /// Cue and filter digests occupy distinct, non-interchangeable positions.
    ///
    /// ```compile_fail
    /// use brain_ops::cache::result::{CueDigest, FilterDigest, ResultKey};
    /// let cue = CueDigest([1; 32]);
    /// let filters = FilterDigest([2; 32]);
    /// let _ = ResultKey::new(filters, 7, vec![], 10, cue);
    /// ```
    #[must_use]
    pub fn new(
        cue: CueDigest,
        namespace_id: u32,
        mut spaces: Vec<[u8; 16]>,
        top_k: u32,
        filters: FilterDigest,
    ) -> Self {
        spaces.sort_unstable();
        spaces.dedup();
        Self {
            cue,
            namespace_id,
            spaces,
            top_k,
            filters,
        }
    }
}

/// Exactly one tip per named space, ordered by space id.
#[derive(PartialEq, Eq)]
struct SpaceTips(Vec<([u8; 16], Tip)>);

impl SpaceTips {
    fn parse(spaces: &[[u8; 16]], mut tips: Vec<([u8; 16], Tip)>) -> Option<Self> {
        tips.sort_unstable_by_key(|(space, _)| *space);
        if tips.len() != spaces.len() || !spaces.iter().eq(tips.iter().map(|(space, _)| space)) {
            return None;
        }
        Some(Self(tips))
    }
}

struct CachedResult {
    tips: SpaceTips,
    ids: Vec<u128>,
    previous: Option<Rc<ResultKey>>,
    next: Option<Rc<ResultKey>>,
}

/// An entry-bounded cache whose successful reads and writes refresh LRU order.
///
/// Capacity zero disables storage. Counters saturate and survive clearing;
/// `evictions` counts only removals needed to admit a new entry at capacity.
/// Recency changes update a fixed number of links without copying key spaces.
pub struct ResultCache {
    capacity: usize,
    entries: HashMap<Rc<ResultKey>, CachedResult>,
    oldest: Option<Rc<ResultKey>>,
    newest: Option<Rc<ResultKey>>,
    stats: CacheStats,
}

impl ResultCache {
    #[must_use]
    pub fn with_capacity(entries: usize) -> Self {
        Self {
            capacity: entries,
            entries: HashMap::new(),
            oldest: None,
            newest: None,
            stats: CacheStats::default(),
        }
    }

    /// Returns the answer only when every named space still has the same tip.
    ///
    /// Supply exactly one current tip for each space in the key, in any order.
    /// Missing, additional, duplicate, or changed tips remove a resident entry
    /// and count as both a miss and a stale eviction. Absent keys count as misses.
    pub fn get(&mut self, key: &ResultKey, tips: &[([u8; 16], Tip)]) -> Option<Vec<u128>> {
        let Some((resident, entry)) = self.entries.get_key_value(key) else {
            self.stats.misses = self.stats.misses.saturating_add(1);
            return None;
        };
        let current = SpaceTips::parse(&key.spaces, tips.to_vec());
        if current.as_ref() != Some(&entry.tips) {
            self.remove(key);
            self.stats.misses = self.stats.misses.saturating_add(1);
            self.stats.stale = self.stats.stale.saturating_add(1);
            return None;
        }

        let ids = entry.ids.clone();
        let resident = Rc::clone(resident);
        self.mark_recent(&resident);
        self.stats.hits = self.stats.hits.saturating_add(1);
        Some(ids)
    }

    /// Records an answer against exactly one tip for each space in the key.
    ///
    /// Tip order is immaterial. Incomplete or ambiguous coverage refuses the
    /// answer and removes any previous answer for this key. Replacing a key
    /// refreshes its recency without counting a capacity eviction.
    /// Tip coverage refusals increment `rejected`, including while disabled.
    pub fn put(&mut self, key: ResultKey, tips: Vec<([u8; 16], Tip)>, ids: Vec<u128>) {
        self.remove(&key);
        let Some(tips) = SpaceTips::parse(&key.spaces, tips) else {
            self.stats.rejected = self.stats.rejected.saturating_add(1);
            return;
        };
        if self.capacity == 0 {
            return;
        }

        while self.entries.len() >= self.capacity {
            let Some(oldest) = self.oldest.clone() else {
                return;
            };
            self.remove(&oldest);
            self.stats.evictions = self.stats.evictions.saturating_add(1);
        }
        let key = Rc::new(key);
        self.entries.insert(
            Rc::clone(&key),
            CachedResult {
                tips,
                ids,
                previous: None,
                next: None,
            },
        );
        self.append_recent(&key);
    }

    /// Drops all answers touching a space after FORGET or erasure.
    pub fn invalidate_space(&mut self, space: [u8; 16]) -> usize {
        let removed: Vec<_> = self
            .entries
            .keys()
            .filter(|key| key.spaces.contains(&space))
            .map(Rc::clone)
            .collect();
        for key in &removed {
            self.remove(key);
        }
        removed.len()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Drops every answer while preserving capacity and lifetime counters.
    pub fn clear(&mut self) {
        self.entries.clear();
        self.oldest = None;
        self.newest = None;
    }

    /// Lifetime hit, miss, stale-removal, capacity-eviction, and refusal counts.
    #[must_use]
    pub fn stats(&self) -> CacheStats {
        self.stats
    }

    fn remove(&mut self, key: &ResultKey) {
        if let Some(entry) = self.entries.remove(key) {
            self.unlink(entry.previous, entry.next);
        }
    }

    fn unlink(&mut self, previous: Option<Rc<ResultKey>>, next: Option<Rc<ResultKey>>) {
        if let Some(previous) = &previous {
            if let Some(entry) = self.entries.get_mut(previous) {
                entry.next = next.clone();
            }
        } else {
            self.oldest = next.clone();
        }
        if let Some(next) = &next {
            if let Some(entry) = self.entries.get_mut(next) {
                entry.previous = previous;
            }
        } else {
            self.newest = previous;
        }
    }

    fn append_recent(&mut self, key: &Rc<ResultKey>) {
        if let Some(newest) = &self.newest {
            if let Some(entry) = self.entries.get_mut(newest) {
                entry.next = Some(Rc::clone(key));
            }
        } else {
            self.oldest = Some(Rc::clone(key));
        }
        if let Some(entry) = self.entries.get_mut(key) {
            entry.previous = self.newest.take();
            entry.next = None;
        }
        self.newest = Some(Rc::clone(key));
    }

    fn mark_recent(&mut self, key: &Rc<ResultKey>) {
        if let Some(entry) = self.entries.get_mut(key) {
            let previous = entry.previous.take();
            let next = entry.next.take();
            self.unlink(previous, next);
            self.append_recent(key);
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub stale: u64,
    pub evictions: u64,
    /// Writes refused because tips do not cover exactly the key's spaces.
    pub rejected: u64,
}

#[cfg(test)]
mod tests {
    use super::{CacheStats, CueDigest, FilterDigest, ResultCache, ResultKey};
    use brain_storage::frames::Tip;

    const A: [u8; 16] = [1; 16];
    const B: [u8; 16] = [2; 16];
    const C: [u8; 16] = [3; 16];
    const TIP: Tip = Tip { frames: 2, rows: 8 };

    fn key(cue: u8, spaces: Vec<[u8; 16]>) -> ResultKey {
        ResultKey::new(CueDigest([cue; 32]), 7, spaces, 10, FilterDigest([4; 32]))
    }

    #[test]
    fn same_tips_return_ids_unchanged_and_owned() {
        let mut cache = ResultCache::with_capacity(2);
        let key = key(1, vec![A, B]);
        let ids = vec![u128::MAX, 17, 17, 0];
        cache.put(key.clone(), vec![(B, TIP), (A, TIP)], ids.clone());
        let mut answer = cache.get(&key, &[(A, TIP), (B, TIP)]).unwrap();
        assert_eq!(answer, ids);
        answer.clear();
        assert_eq!(cache.get(&key, &[(B, TIP), (A, TIP)]), Some(ids));
        assert_eq!(cache.len(), 1);
        assert_eq!(
            cache.stats(),
            CacheStats {
                hits: 2,
                ..CacheStats::default()
            }
        );
    }

    #[test]
    fn any_changed_space_tip_removes_the_entry() {
        for space in [A, B] {
            for changed in [Tip { frames: 3, rows: 8 }, Tip { frames: 2, rows: 9 }] {
                let mut cache = ResultCache::with_capacity(2);
                let key = key(1, vec![A, B]);
                cache.put(key.clone(), vec![(A, TIP), (B, TIP)], vec![11]);
                let current = [
                    (A, if space == A { changed } else { TIP }),
                    (B, if space == B { changed } else { TIP }),
                ];
                assert_eq!(cache.get(&key, &current), None);
                assert_eq!(cache.len(), 0);
                assert_eq!(
                    cache.stats(),
                    CacheStats {
                        misses: 1,
                        stale: 1,
                        ..CacheStats::default()
                    }
                );
                assert_eq!(cache.get(&key, &[(A, TIP), (B, TIP)]), None);
                assert_eq!(cache.stats().misses, 2);
                assert_eq!(cache.stats().stale, 1);
            }
        }
    }

    #[test]
    fn different_space_sets_do_not_share_answers() {
        let mut cache = ResultCache::with_capacity(2);
        let original = key(1, vec![A]);
        cache.put(original.clone(), vec![(A, TIP)], vec![11]);
        for spaces in [vec![B], vec![A, B], vec![]] {
            assert_eq!(cache.get(&key(1, spaces), &[(A, TIP), (B, TIP)]), None);
        }
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(&original, &[(A, TIP)]), Some(vec![11]));
        assert_eq!(cache.stats().misses, 3);
        assert_eq!(cache.stats().stale, 0);
    }

    #[test]
    fn space_order_and_repeated_space_names_are_canonical() {
        let forward = key(1, vec![A, B]);
        let reverse = key(1, vec![B, A]);
        assert_eq!(forward, reverse);
        assert_eq!(forward, key(1, vec![B, A, B]));
        assert_eq!(reverse.spaces, vec![A, B]);
        let mut cache = ResultCache::with_capacity(1);
        cache.put(forward, vec![(A, TIP), (B, TIP)], vec![11]);
        assert_eq!(cache.get(&reverse, &[(B, TIP), (A, TIP)]), Some(vec![11]));
    }

    #[test]
    fn invalidate_space_removes_exactly_its_answers() {
        let mut cache = ResultCache::with_capacity(4);
        let a = key(1, vec![A]);
        let ab = key(2, vec![A, B]);
        let b = key(3, vec![B]);
        let empty = key(4, vec![]);
        cache.put(a.clone(), vec![(A, TIP)], vec![1]);
        cache.put(ab.clone(), vec![(A, TIP), (B, TIP)], vec![2]);
        cache.put(b.clone(), vec![(B, TIP)], vec![3]);
        cache.put(empty.clone(), vec![], vec![4]);
        assert_eq!(cache.invalidate_space(A), 2);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get(&a, &[(A, TIP)]), None);
        assert_eq!(cache.get(&ab, &[(A, TIP), (B, TIP)]), None);
        assert_eq!(cache.get(&b, &[(B, TIP)]), Some(vec![3]));
        assert_eq!(cache.get(&empty, &[]), Some(vec![4]));
        assert_eq!(cache.invalidate_space(A), 0);
        assert_eq!(cache.invalidate_space(C), 0);
        assert_eq!(cache.stats().evictions, 0);
        assert_eq!(cache.stats().stale, 0);
    }

    #[test]
    fn get_refreshes_lru_before_capacity_eviction() {
        let mut cache = ResultCache::with_capacity(2);
        let oldest = key(1, vec![A]);
        let second = key(2, vec![A]);
        let newest = key(3, vec![A]);
        cache.put(oldest.clone(), vec![(A, TIP)], vec![1]);
        cache.put(second.clone(), vec![(A, TIP)], vec![2]);
        assert_eq!(cache.get(&oldest, &[(A, TIP)]), Some(vec![1]));
        cache.put(newest.clone(), vec![(A, TIP)], vec![3]);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get(&oldest, &[(A, TIP)]), Some(vec![1]));
        assert_eq!(cache.get(&second, &[(A, TIP)]), None);
        assert_eq!(cache.get(&newest, &[(A, TIP)]), Some(vec![3]));
        assert_eq!(cache.stats().evictions, 1);
    }

    #[test]
    fn empty_space_keys_and_empty_answers_are_cached() {
        let mut cache = ResultCache::with_capacity(1);
        let key = key(1, vec![]);
        assert_eq!(cache.get(&key, &[]), None);
        cache.put(key.clone(), vec![], vec![]);
        assert_eq!(cache.get(&key, &[]), Some(vec![]));
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.stats().hits, 1);
    }

    #[test]
    fn incomplete_or_ambiguous_tip_coverage_is_refused() {
        let invalid = [
            vec![],
            vec![(A, TIP)],
            vec![(A, TIP), (C, TIP)],
            vec![(A, TIP), (A, TIP)],
            vec![(A, TIP), (B, TIP), (C, TIP)],
        ];
        for tips in invalid {
            let mut cache = ResultCache::with_capacity(1);
            let key = key(1, vec![A, B]);
            cache.put(key.clone(), tips.clone(), vec![99]);
            assert!(cache.is_empty());
            assert_eq!(cache.stats().rejected, 1);
            cache.put(key.clone(), vec![(A, TIP), (B, TIP)], vec![11]);
            assert_eq!(cache.get(&key, &tips), None);
            assert!(cache.is_empty());
            assert_eq!(cache.stats().stale, 1);
        }
    }

    #[test]
    fn invalid_replacement_removes_previous_answer() {
        let mut cache = ResultCache::with_capacity(1);
        let key = key(1, vec![A]);
        cache.put(key.clone(), vec![(A, TIP)], vec![11]);
        cache.put(key.clone(), vec![], vec![99]);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.get(&key, &[(A, TIP)]), None);
        assert_eq!(cache.stats().evictions, 0);
        assert_eq!(cache.stats().rejected, 1);
    }

    #[test]
    fn replacement_refreshes_recency_without_evicting_another_key() {
        let mut cache = ResultCache::with_capacity(2);
        let first = key(1, vec![A]);
        let second = key(2, vec![A]);
        let third = key(3, vec![A]);
        cache.put(first.clone(), vec![(A, TIP)], vec![1]);
        cache.put(second.clone(), vec![(A, TIP)], vec![2]);
        cache.put(first.clone(), vec![(A, TIP)], vec![10]);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.stats().evictions, 0);
        cache.put(third.clone(), vec![(A, TIP)], vec![3]);
        assert_eq!(cache.get(&first, &[(A, TIP)]), Some(vec![10]));
        assert_eq!(cache.get(&second, &[(A, TIP)]), None);
        assert_eq!(cache.get(&third, &[(A, TIP)]), Some(vec![3]));
        assert_eq!(cache.stats().evictions, 1);
    }

    #[test]
    fn zero_capacity_never_stores_answers() {
        let mut cache = ResultCache::with_capacity(0);
        let key = key(1, vec![]);
        cache.put(key.clone(), vec![], vec![11]);
        assert!(cache.is_empty());
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.get(&key, &[]), None);
        assert_eq!(cache.invalidate_space(A), 0);
        assert_eq!(
            cache.stats(),
            CacheStats {
                misses: 1,
                ..CacheStats::default()
            }
        );
    }

    #[test]
    fn clear_preserves_counters_and_resets_recency() {
        let mut cache = ResultCache::with_capacity(1);
        let first = key(1, vec![A]);
        cache.put(first.clone(), vec![(A, TIP)], vec![11]);
        assert_eq!(cache.get(&first, &[(A, TIP)]), Some(vec![11]));
        let stats = cache.stats();
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.stats(), stats);
        let second = key(2, vec![B]);
        cache.put(second.clone(), vec![(B, TIP)], vec![22]);
        assert_eq!(cache.get(&first, &[(A, TIP)]), None);
        assert_eq!(cache.get(&second, &[(B, TIP)]), Some(vec![22]));
        assert_eq!(cache.stats().evictions, 0);
    }

    #[test]
    fn all_read_restrictions_participate_in_the_key() {
        let original = key(1, vec![A]);
        let mut changed_cue = original.clone();
        changed_cue.cue = CueDigest([9; 32]);
        let mut changed_namespace = original.clone();
        changed_namespace.namespace_id = 8;
        let mut changed_top_k = original.clone();
        changed_top_k.top_k = 11;
        let mut changed_filters = original.clone();
        changed_filters.filters = FilterDigest([9; 32]);
        let mut cache = ResultCache::with_capacity(1);
        cache.put(original.clone(), vec![(A, TIP)], vec![11]);
        for changed in [
            changed_cue,
            changed_namespace,
            changed_top_k,
            changed_filters,
        ] {
            assert_ne!(changed, original);
            assert_eq!(cache.get(&changed, &[(A, TIP)]), None);
        }
        assert_eq!(cache.get(&original, &[(A, TIP)]), Some(vec![11]));
    }

    #[test]
    fn regressed_tips_are_stale_too() {
        let mut cache = ResultCache::with_capacity(1);
        let key = key(1, vec![A]);
        cache.put(key.clone(), vec![(A, TIP)], vec![11]);
        assert_eq!(cache.get(&key, &[(A, Tip { frames: 1, rows: 4 })]), None);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.stats().stale, 1);
    }

    #[test]
    fn cue_and_filter_digests_are_distinct_types_and_keep_their_values() {
        use std::any::TypeId;

        assert_ne!(TypeId::of::<CueDigest>(), TypeId::of::<FilterDigest>());
        let key = ResultKey::new(CueDigest([1; 32]), 7, vec![A], 10, FilterDigest([2; 32]));
        assert_eq!(key.cue, CueDigest([1; 32]));
        assert_eq!(key.filters, FilterDigest([2; 32]));
    }

    #[test]
    fn reduced_capacity_evicts_until_the_new_answer_fits() {
        let mut cache = ResultCache::with_capacity(3);
        for cue in 1..=3 {
            cache.put(key(cue, vec![A]), vec![(A, TIP)], vec![u128::from(cue)]);
        }
        cache.capacity = 1;
        cache.put(key(4, vec![A]), vec![(A, TIP)], vec![4]);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(&key(4, vec![A]), &[(A, TIP)]), Some(vec![4]));
        assert_eq!(cache.stats().evictions, 3);
    }

    #[test]
    fn rejection_counter_saturates_and_counts_disabled_writes() {
        let mut cache = ResultCache::with_capacity(0);
        cache.put(key(1, vec![A]), vec![], vec![1]);
        assert_eq!(cache.stats().rejected, 1);
        cache.stats.rejected = u64::MAX;
        cache.put(key(1, vec![A]), vec![], vec![2]);
        assert_eq!(cache.stats().rejected, u64::MAX);
        assert_eq!(cache.len(), 0);
    }
}
