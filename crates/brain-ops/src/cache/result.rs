//! Answers remain reusable only while every space's read state matches.
//!
//! A space owns its tombstones and generation. Appends, tombstones, and rebuilds
//! change that generation as part of the mutation, without an invalidation hook.

use std::collections::HashMap;
use std::rc::Rc;

use brain_index::tombstones::TombstoneBitmap;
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

/// A space's authoritative frame tip and tombstones for cached reads.
///
/// Mutation changes a private generation identity. Cached generations keep their
/// allocation alive, so identity cannot wrap, reset, saturate, or be reused while
/// an answer still refers to it. Reopening a space creates a distinct generation.
/// Tombstones are exposed read-only; changing them requires a state mutation.
#[derive(Debug)]
pub struct SpaceState {
    tip: Tip,
    tombstones: TombstoneBitmap,
    generation: Rc<()>,
}

impl SpaceState {
    #[must_use]
    pub fn new(tip: Tip, tombstones: TombstoneBitmap) -> Self {
        Self {
            tip,
            tombstones,
            generation: Rc::new(()),
        }
    }

    #[must_use]
    pub fn tip(&self) -> Tip {
        self.tip
    }

    #[must_use]
    pub fn tombstones(&self) -> &TombstoneBitmap {
        &self.tombstones
    }

    /// Records an appended or regressed frame tip; either change stales answers.
    pub fn set_tip(&mut self, tip: Tip) {
        if self.tip != tip {
            self.tip = tip;
            self.generation = Rc::new(());
        }
    }

    /// Removes a row from reads and stales answers in the same mutation.
    /// Repeating a tombstone leaves the read state unchanged.
    pub fn tombstone(&mut self, row_id: u32) {
        if !self.tombstones.is_set(row_id) {
            self.tombstones.set(row_id);
            self.generation = Rc::new(());
        }
    }

    /// Installs rebuilt or recovered state, always refusing earlier answers.
    /// Resetting the tombstone count or restoring a tip cannot restore a generation.
    pub fn replace(&mut self, tip: Tip, tombstones: TombstoneBitmap) {
        *self = Self::new(tip, tombstones);
    }
}

struct SpaceVersion {
    tip: Tip,
    generation: Rc<()>,
}

impl PartialEq for SpaceVersion {
    fn eq(&self, other: &Self) -> bool {
        self.tip == other.tip && Rc::ptr_eq(&self.generation, &other.generation)
    }
}

impl Eq for SpaceVersion {}

/// Exactly one generation per named space, ordered by space id.
#[derive(PartialEq, Eq)]
struct SpaceVersions(Vec<([u8; 16], SpaceVersion)>);

impl SpaceVersions {
    fn parse(spaces: &[[u8; 16]], states: &[([u8; 16], &SpaceState)]) -> Option<Self> {
        let mut versions: Vec<_> = states
            .iter()
            .map(|(space, state)| {
                (
                    *space,
                    SpaceVersion {
                        tip: state.tip,
                        generation: Rc::clone(&state.generation),
                    },
                )
            })
            .collect();
        versions.sort_unstable_by_key(|(space, _)| *space);
        if versions.len() != spaces.len()
            || !spaces.iter().eq(versions.iter().map(|(space, _)| space))
        {
            return None;
        }
        Some(Self(versions))
    }
}

struct CachedResult {
    versions: SpaceVersions,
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

    /// Returns an answer only while every space has its recorded read state.
    ///
    /// Supply exactly one current state owner per space in the key, in any order.
    /// Missing, additional, duplicate, or changed states remove a resident entry
    /// and count as both a miss and a stale eviction. Absent keys count as misses.
    pub fn get(
        &mut self,
        key: &ResultKey,
        states: &[([u8; 16], &SpaceState)],
    ) -> Option<Vec<u128>> {
        let Some((resident, entry)) = self.entries.get_key_value(key) else {
            self.stats.misses = self.stats.misses.saturating_add(1);
            return None;
        };
        let current = SpaceVersions::parse(&key.spaces, states);
        if current.as_ref() != Some(&entry.versions) {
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

    /// Records an answer against exactly one current state per space in the key.
    ///
    /// The states must remain stable from search through storage. Incomplete or
    /// ambiguous coverage refuses storage and removes a previous answer for this
    /// key. Replacing a key refreshes recency without a capacity eviction.
    /// Coverage refusals increment `rejected`, including while disabled.
    pub fn put(&mut self, key: ResultKey, states: Vec<([u8; 16], &SpaceState)>, ids: Vec<u128>) {
        self.remove(&key);
        let Some(versions) = SpaceVersions::parse(&key.spaces, &states) else {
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
                versions,
                ids,
                previous: None,
                next: None,
            },
        );
        self.append_recent(&key);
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
    /// Writes refused because states do not cover exactly the key's spaces.
    pub rejected: u64,
}

#[cfg(test)]
mod tests {
    use super::{CacheStats, CueDigest, FilterDigest, ResultCache, ResultKey, SpaceState};
    use brain_index::tombstones::TombstoneBitmap;
    use brain_storage::frames::Tip;

    const A: [u8; 16] = [1; 16];
    const B: [u8; 16] = [2; 16];
    const C: [u8; 16] = [3; 16];
    const TIP: Tip = Tip {
        sequence: 0,
        frames: 2,
        rows: 8,
    };

    fn key(cue: u8, spaces: Vec<[u8; 16]>) -> ResultKey {
        ResultKey::new(CueDigest([cue; 32]), 7, spaces, 10, FilterDigest([4; 32]))
    }

    #[test]
    fn a_tombstone_must_refuse_an_answer_even_when_the_tip_is_unchanged() {
        let mut cache = ResultCache::with_capacity(1);
        let key = key(1, vec![A]);
        let mut space = SpaceState::new(TIP, TombstoneBitmap::new());
        cache.put(key.clone(), vec![(A, &space)], vec![11]);
        assert_eq!(cache.get(&key, &[(A, &space)]), Some(vec![11]));

        space.tombstone(11);
        assert_eq!(space.tip(), TIP);
        assert!(space.tombstones().is_set(11));
        let answer = cache.get(&key, &[(A, &space)]);
        assert!(
            answer.is_none(),
            "a cached answer contains row 11 after its tombstone: {answer:?}",
        );
        assert_eq!(cache.stats().stale, 1);
    }

    #[test]
    fn a_reset_or_same_count_with_different_tombstones_cannot_restore_a_generation() {
        let mut cache = ResultCache::with_capacity(1);
        let key = key(1, vec![A]);
        let mut bitmap = TombstoneBitmap::new();
        bitmap.set(10);
        let mut space = SpaceState::new(TIP, bitmap);
        cache.put(key.clone(), vec![(A, &space)], vec![11]);

        let mut replacement = TombstoneBitmap::new();
        replacement.set(11);
        assert_eq!(replacement.count(), space.tombstones().count());
        space.replace(TIP, replacement);
        assert_eq!(cache.get(&key, &[(A, &space)]), None);

        cache.put(key.clone(), vec![(A, &space)], vec![12]);
        space.replace(TIP, TombstoneBitmap::new());
        space.tombstone(11);
        assert_eq!(space.tombstones().count(), 1);
        assert_eq!(cache.get(&key, &[(A, &space)]), None);
        assert_eq!(cache.stats().stale, 2);
    }

    #[test]
    fn an_unobserved_tip_round_trip_cannot_revive_an_answer() {
        let mut cache = ResultCache::with_capacity(1);
        let key = key(1, vec![A]);
        let mut space = SpaceState::new(TIP, TombstoneBitmap::new());
        cache.put(key.clone(), vec![(A, &space)], vec![11]);
        space.set_tip(Tip::empty());
        space.set_tip(TIP);
        assert_eq!(cache.get(&key, &[(A, &space)]), None);
    }

    #[test]
    fn reopening_identical_space_state_cannot_revive_an_answer() {
        let mut cache = ResultCache::with_capacity(1);
        let key = key(1, vec![A]);
        let space = SpaceState::new(TIP, TombstoneBitmap::new());
        cache.put(key.clone(), vec![(A, &space)], vec![11]);
        drop(space);
        let reopened = SpaceState::new(TIP, TombstoneBitmap::new());
        assert_eq!(cache.get(&key, &[(A, &reopened)]), None);
    }

    #[test]
    fn repeated_tombstones_preserve_answers_computed_after_the_first_tombstone() {
        let mut cache = ResultCache::with_capacity(1);
        let key = key(1, vec![A]);
        let mut space = SpaceState::new(TIP, TombstoneBitmap::new());
        space.tombstone(11);
        cache.put(key.clone(), vec![(A, &space)], vec![12]);
        space.tombstone(11);
        space.set_tip(TIP);
        assert_eq!(cache.get(&key, &[(A, &space)]), Some(vec![12]));
    }

    #[test]
    fn same_states_return_ids_unchanged_and_owned() {
        let a = SpaceState::new(TIP, TombstoneBitmap::new());
        let b = SpaceState::new(TIP, TombstoneBitmap::new());
        let mut cache = ResultCache::with_capacity(2);
        let key = key(1, vec![A, B]);
        let ids = vec![u128::MAX, 17, 17, 0];
        cache.put(key.clone(), vec![(B, &b), (A, &a)], ids.clone());
        let mut answer = cache.get(&key, &[(A, &a), (B, &b)]).unwrap();
        assert_eq!(answer, ids);
        answer.clear();
        assert_eq!(cache.get(&key, &[(B, &b), (A, &a)]), Some(ids));
        assert_eq!(cache.len(), 1);
        assert_eq!(
            cache.stats(),
            CacheStats {
                hits: 2,
                ..CacheStats::default()
            },
        );
    }

    #[test]
    fn any_changed_space_tip_removes_the_entry() {
        let mut a = SpaceState::new(TIP, TombstoneBitmap::new());
        let mut b = SpaceState::new(TIP, TombstoneBitmap::new());
        for space in [A, B] {
            for changed in [
                Tip {
                    sequence: 0,
                    frames: 3,
                    rows: 8,
                },
                Tip {
                    sequence: 0,
                    frames: 2,
                    rows: 9,
                },
            ] {
                let mut cache = ResultCache::with_capacity(2);
                let key = key(1, vec![A, B]);
                cache.put(key.clone(), vec![(A, &a), (B, &b)], vec![11]);
                if space == A {
                    a.set_tip(changed);
                } else {
                    b.set_tip(changed);
                }
                let current = [(A, &a), (B, &b)];
                assert_eq!(cache.get(&key, &current), None);
                assert_eq!(cache.len(), 0);
                assert_eq!(
                    cache.stats(),
                    CacheStats {
                        misses: 1,
                        stale: 1,
                        ..CacheStats::default()
                    },
                );
                assert_eq!(cache.get(&key, &[(A, &a), (B, &b)]), None);
                assert_eq!(cache.stats().misses, 2);
                assert_eq!(cache.stats().stale, 1);
            }
        }
    }

    #[test]
    fn different_space_sets_do_not_share_answers() {
        let a = SpaceState::new(TIP, TombstoneBitmap::new());
        let b = SpaceState::new(TIP, TombstoneBitmap::new());
        let mut cache = ResultCache::with_capacity(2);
        let original = key(1, vec![A]);
        cache.put(original.clone(), vec![(A, &a)], vec![11]);
        for spaces in [vec![B], vec![A, B], vec![]] {
            assert_eq!(cache.get(&key(1, spaces), &[(A, &a), (B, &b)]), None);
        }
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(&original, &[(A, &a)]), Some(vec![11]));
        assert_eq!(cache.stats().misses, 3);
        assert_eq!(cache.stats().stale, 0);
    }

    #[test]
    fn space_order_and_repeated_space_names_are_canonical() {
        let a = SpaceState::new(TIP, TombstoneBitmap::new());
        let b = SpaceState::new(TIP, TombstoneBitmap::new());
        let forward = key(1, vec![A, B]);
        let reverse = key(1, vec![B, A]);
        assert_eq!(forward, reverse);
        assert_eq!(forward, key(1, vec![B, A, B]));
        assert_eq!(reverse.spaces, vec![A, B]);
        let mut cache = ResultCache::with_capacity(1);
        cache.put(forward, vec![(A, &a), (B, &b)], vec![11]);
        assert_eq!(cache.get(&reverse, &[(B, &b), (A, &a)]), Some(vec![11]));
    }

    #[test]
    fn tombstones_stale_exactly_the_answers_touching_their_space() {
        let mut cache = ResultCache::with_capacity(4);
        let mut a = SpaceState::new(TIP, TombstoneBitmap::new());
        let b = SpaceState::new(TIP, TombstoneBitmap::new());
        let only_a = key(1, vec![A]);
        let ab = key(2, vec![A, B]);
        let only_b = key(3, vec![B]);
        let empty = key(4, vec![]);
        cache.put(only_a.clone(), vec![(A, &a)], vec![1]);
        cache.put(ab.clone(), vec![(A, &a), (B, &b)], vec![2]);
        cache.put(only_b.clone(), vec![(B, &b)], vec![3]);
        cache.put(empty.clone(), vec![], vec![4]);
        a.tombstone(1);
        assert_eq!(cache.get(&only_a, &[(A, &a)]), None);
        assert_eq!(cache.get(&ab, &[(A, &a), (B, &b)]), None);
        assert_eq!(cache.get(&only_b, &[(B, &b)]), Some(vec![3]));
        assert_eq!(cache.get(&empty, &[]), Some(vec![4]));
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.stats().evictions, 0);
        assert_eq!(cache.stats().stale, 2);
    }

    #[test]
    fn get_refreshes_lru_before_capacity_eviction() {
        let a = SpaceState::new(TIP, TombstoneBitmap::new());
        let mut cache = ResultCache::with_capacity(2);
        let oldest = key(1, vec![A]);
        let second = key(2, vec![A]);
        let newest = key(3, vec![A]);
        cache.put(oldest.clone(), vec![(A, &a)], vec![1]);
        cache.put(second.clone(), vec![(A, &a)], vec![2]);
        assert_eq!(cache.get(&oldest, &[(A, &a)]), Some(vec![1]));
        cache.put(newest.clone(), vec![(A, &a)], vec![3]);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.get(&oldest, &[(A, &a)]), Some(vec![1]));
        assert_eq!(cache.get(&second, &[(A, &a)]), None);
        assert_eq!(cache.get(&newest, &[(A, &a)]), Some(vec![3]));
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
    fn incomplete_or_ambiguous_state_coverage_is_refused() {
        let a = SpaceState::new(TIP, TombstoneBitmap::new());
        let b = SpaceState::new(TIP, TombstoneBitmap::new());
        let c = SpaceState::new(TIP, TombstoneBitmap::new());
        let invalid = [
            vec![],
            vec![(A, &a)],
            vec![(A, &a), (C, &c)],
            vec![(A, &a), (A, &a)],
            vec![(A, &a), (B, &b), (C, &c)],
        ];
        for states in invalid {
            let mut cache = ResultCache::with_capacity(1);
            let key = key(1, vec![A, B]);
            cache.put(key.clone(), states.clone(), vec![99]);
            assert!(cache.is_empty());
            assert_eq!(cache.stats().rejected, 1);
            cache.put(key.clone(), vec![(A, &a), (B, &b)], vec![11]);
            assert_eq!(cache.get(&key, &states), None);
            assert!(cache.is_empty());
            assert_eq!(cache.stats().stale, 1);
        }
    }

    #[test]
    fn invalid_replacement_removes_previous_answer() {
        let a = SpaceState::new(TIP, TombstoneBitmap::new());
        let mut cache = ResultCache::with_capacity(1);
        let key = key(1, vec![A]);
        cache.put(key.clone(), vec![(A, &a)], vec![11]);
        cache.put(key.clone(), vec![], vec![99]);
        assert_eq!(cache.len(), 0);
        assert_eq!(cache.get(&key, &[(A, &a)]), None);
        assert_eq!(cache.stats().evictions, 0);
        assert_eq!(cache.stats().rejected, 1);
    }

    #[test]
    fn replacement_refreshes_recency_without_evicting_another_key() {
        let a = SpaceState::new(TIP, TombstoneBitmap::new());
        let mut cache = ResultCache::with_capacity(2);
        let first = key(1, vec![A]);
        let second = key(2, vec![A]);
        let third = key(3, vec![A]);
        cache.put(first.clone(), vec![(A, &a)], vec![1]);
        cache.put(second.clone(), vec![(A, &a)], vec![2]);
        cache.put(first.clone(), vec![(A, &a)], vec![10]);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.stats().evictions, 0);
        cache.put(third.clone(), vec![(A, &a)], vec![3]);
        assert_eq!(cache.get(&first, &[(A, &a)]), Some(vec![10]));
        assert_eq!(cache.get(&second, &[(A, &a)]), None);
        assert_eq!(cache.get(&third, &[(A, &a)]), Some(vec![3]));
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
        assert_eq!(
            cache.stats(),
            CacheStats {
                misses: 1,
                ..CacheStats::default()
            },
        );
    }

    #[test]
    fn clear_preserves_counters_and_resets_recency() {
        let a = SpaceState::new(TIP, TombstoneBitmap::new());
        let b = SpaceState::new(TIP, TombstoneBitmap::new());
        let mut cache = ResultCache::with_capacity(1);
        let first = key(1, vec![A]);
        cache.put(first.clone(), vec![(A, &a)], vec![11]);
        assert_eq!(cache.get(&first, &[(A, &a)]), Some(vec![11]));
        let stats = cache.stats();
        cache.clear();
        assert!(cache.is_empty());
        assert_eq!(cache.stats(), stats);
        let second = key(2, vec![B]);
        cache.put(second.clone(), vec![(B, &b)], vec![22]);
        assert_eq!(cache.get(&first, &[(A, &a)]), None);
        assert_eq!(cache.get(&second, &[(B, &b)]), Some(vec![22]));
        assert_eq!(cache.stats().evictions, 0);
    }

    #[test]
    fn all_read_restrictions_participate_in_the_key() {
        let a = SpaceState::new(TIP, TombstoneBitmap::new());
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
        cache.put(original.clone(), vec![(A, &a)], vec![11]);
        for changed in [
            changed_cue,
            changed_namespace,
            changed_top_k,
            changed_filters,
        ] {
            assert_ne!(changed, original);
            assert_eq!(cache.get(&changed, &[(A, &a)]), None);
        }
        assert_eq!(cache.get(&original, &[(A, &a)]), Some(vec![11]));
    }

    #[test]
    fn regressed_tips_are_stale_too() {
        let mut a = SpaceState::new(TIP, TombstoneBitmap::new());
        let mut cache = ResultCache::with_capacity(1);
        let key = key(1, vec![A]);
        cache.put(key.clone(), vec![(A, &a)], vec![11]);
        a.set_tip(Tip {
            sequence: 0,
            frames: 1,
            rows: 4,
        });
        assert_eq!(cache.get(&key, &[(A, &a)]), None);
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
        let a = SpaceState::new(TIP, TombstoneBitmap::new());
        let mut cache = ResultCache::with_capacity(3);
        for cue in 1..=3 {
            cache.put(key(cue, vec![A]), vec![(A, &a)], vec![u128::from(cue)]);
        }
        cache.capacity = 1;
        cache.put(key(4, vec![A]), vec![(A, &a)], vec![4]);
        assert_eq!(cache.len(), 1);
        assert_eq!(cache.get(&key(4, vec![A]), &[(A, &a)]), Some(vec![4]));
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
