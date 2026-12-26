//! Bounded counts of current memories. Overflow answers are upper bounds.

use std::collections::HashMap;
use std::hash::Hash;
use std::mem::size_of;

use brain_core::EntityId;
use brain_metadata::tables::lexical_postings::LexicalTermKey;

use super::{MatchFacet, SpeakerFacet};
use crate::query::PredicateMatches;

#[cfg(test)]
mod tests;

/// One hash bucket costs its key/value pair and one control byte.
const CONTROL_BYTES: usize = 1;
// Four buckets cover the 7/8 load limit and both power-of-two allocations
// at a growth boundary. Maps allocate only after the first counted value.
const BUCKETS_PER_ENTRY: usize = 4;
// SwissTable's trailing SIMD control group.
const CONTROL_GROUP_BYTES: usize = 16;

const fn exact_entry_bytes<K>() -> usize {
    size_of::<(K, u64)>() + CONTROL_BYTES
}

const fn overflow_entry_bytes<K>() -> usize {
    size_of::<(K, usize)>() + CONTROL_BYTES + size_of::<(K, u64)>()
}

#[derive(Clone, Copy, Default)]
pub struct FacetTotals {
    pub current: Option<u64>,
    pub speaker_postings: Option<u64>,
}

pub struct FacetSet {
    speakers: Option<FacetCounts<[u8; 32]>>,
    sessions: Option<FacetCounts<u64>>,
    days: Option<FacetCounts<u32>>,
    entities: EntityCounts,
    speaker_key: Option<LexicalTermKey>,
    other_speaker_postings: u64,
    rebuild: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct CurrentFacets {
    session: u64,
    day: u32,
}

impl CurrentFacets {
    pub const fn new(session: u64, day: u32) -> Self {
        Self { session, day }
    }
}

impl FacetSet {
    pub fn new(budget: usize, speaker_key: Option<LexicalTermKey>) -> Self {
        // Speaker, session, day and entity receive equal shares of one facet set.
        let share = budget.saturating_sub(size_of::<Self>()) / 4;
        Self {
            speakers: Some(FacetCounts::new(share)),
            sessions: Some(FacetCounts::new(share)),
            days: Some(FacetCounts::new(share)),
            entities: EntityCounts::new(share),
            speaker_key,
            other_speaker_postings: 0,
            rebuild: false,
        }
    }

    pub fn speaker_facet(&self, normalized: &str) -> Option<MatchFacet> {
        self.speakers.as_ref()?;
        self.speaker_key
            .as_ref()
            .map(|key| MatchFacet::Speaker(SpeakerFacet::new(key, normalized)))
    }

    pub fn speaker_key_id(&self) -> Option<[u8; 16]> {
        self.speaker_key.as_ref().map(LexicalTermKey::id)
    }

    pub fn wants_build(&self) -> bool {
        self.rebuild
    }

    pub fn predicate_matches(&self, facet: MatchFacet) -> PredicateMatches {
        match facet {
            MatchFacet::Speaker(speaker) if self.speaker_key_id() == Some(speaker.key_id()) => self
                .speakers
                .as_ref()
                .map(|counts| counts.matches(*speaker.digest().as_bytes())),
            MatchFacet::Session(session) => {
                self.sessions.as_ref().map(|c| c.matches(session.raw()))
            }
            MatchFacet::Day(day) => self.days.as_ref().map(|c| c.matches(day)),
            _ => None,
        }
        .unwrap_or_else(PredicateMatches::unknown)
    }

    pub fn row_change(&mut self, before: Option<CurrentFacets>, after: Option<CurrentFacets>) {
        if let Some(counts) = &mut self.sessions {
            counts.replace(before.map(|row| row.session), after.map(|row| row.session));
        }
        if let Some(counts) = &mut self.days {
            counts.replace(before.map(|row| row.day), after.map(|row| row.day));
        }
    }

    pub fn set_entity_total(&mut self, entity: EntityId, total: u64) {
        self.entities.set_total(entity, total);
    }

    pub fn entity_matches(&self, entity: EntityId) -> PredicateMatches {
        self.entities.matches(entity)
    }

    pub fn speaker_change(&mut self, digest: [u8; 32], current: bool, add: bool) {
        if current {
            if let Some(counts) = &mut self.speakers {
                if add {
                    counts.add(digest);
                } else {
                    counts.remove(digest);
                }
            }
        } else if add {
            self.other_speaker_postings += 1;
        } else {
            self.other_speaker_postings = self.other_speaker_postings.saturating_sub(1);
        }
    }

    pub fn reconcile(&mut self, totals: FacetTotals, key_id: Option<[u8; 16]>) {
        reconcile(&mut self.sessions, 0, totals.current);
        reconcile(&mut self.days, 0, totals.current);
        if self.speaker_key_id() != key_id {
            self.speakers = None;
        }
        reconcile(
            &mut self.speakers,
            self.other_speaker_postings,
            totals.speaker_postings,
        );
        self.rebuild = totals.current.is_some()
            && (self.sessions.as_ref().is_none_or(FacetCounts::demoted)
                || self.days.as_ref().is_none_or(FacetCounts::demoted))
            || totals.speaker_postings.is_some()
                && self.speakers.as_ref().is_none_or(FacetCounts::demoted);
    }

    pub fn installable(&self) -> bool {
        self.speakers.is_some() || self.sessions.is_some() || self.days.is_some()
    }
}

struct EntityCounts {
    exact: HashMap<EntityId, u64>,
    exact_cap: usize,
    uncached_upper: u64,
}

impl EntityCounts {
    fn new(bytes: usize) -> Self {
        let usable = bytes.saturating_sub(2 * CONTROL_GROUP_BYTES);
        Self {
            exact: HashMap::new(),
            exact_cap: usable / (BUCKETS_PER_ENTRY * exact_entry_bytes::<EntityId>()),
            uncached_upper: 0,
        }
    }

    fn set_total(&mut self, entity: EntityId, total: u64) {
        if total == 0 {
            self.exact.remove(&entity);
        } else if let Some(held) = self.exact.get_mut(&entity) {
            *held = total;
        } else if self.exact.len() < self.exact_cap {
            self.exact.insert(entity, total);
        } else {
            self.uncached_upper = self.uncached_upper.max(total);
        }
    }

    fn matches(&self, entity: EntityId) -> PredicateMatches {
        // Archived citations count toward the durable total and bound Current.
        PredicateMatches::at_most(
            self.exact
                .get(&entity)
                .copied()
                .unwrap_or(self.uncached_upper),
        )
    }
}

fn reconcile<K>(counts: &mut Option<FacetCounts<K>>, complement: u64, durable: Option<u64>) {
    if let Some(observed) = counts.as_mut() {
        let held = observed.total.saturating_add(complement);
        match durable {
            Some(durable) if held >= durable => observed.upper_only |= held > durable,
            _ => *counts = None,
        }
    }
}

struct FacetCounts<K> {
    exact: HashMap<K, u64>,
    exact_cap: usize,
    overflow: SpaceSaving<K>,
    upper_only: bool,
    total: u64,
}

impl<K: Copy + Eq + Hash> FacetCounts<K> {
    fn new(bytes: usize) -> Self {
        // Exact and overflow allocations receive equal shares.
        let usable = (bytes / 2).saturating_sub(2 * CONTROL_GROUP_BYTES);
        Self {
            exact: HashMap::new(),
            exact_cap: usable / (BUCKETS_PER_ENTRY * exact_entry_bytes::<K>()),
            overflow: SpaceSaving::new(usable / (BUCKETS_PER_ENTRY * overflow_entry_bytes::<K>())),
            upper_only: false,
            total: 0,
        }
    }

    fn add(&mut self, key: K) {
        self.total += 1;
        if let Some(count) = self.exact.get_mut(&key) {
            *count += 1;
        } else if self.exact.len() < self.exact_cap && self.overflow.upper(key) == 0 {
            // Only a value with no possible overflow history may become exact.
            self.exact.insert(key, 1);
        } else {
            self.overflow.add(key);
        }
    }

    fn remove(&mut self, key: K) {
        self.total = self.total.saturating_sub(1);
        if let Some(count) = self.exact.get_mut(&key) {
            *count -= 1;
            if *count == 0 {
                self.exact.remove(&key);
            }
        }
    }

    fn replace(&mut self, before: Option<K>, after: Option<K>) {
        if before != after {
            if let Some(key) = before {
                self.remove(key);
            }
            if let Some(key) = after {
                self.add(key);
            }
        }
    }

    fn matches(&self, key: K) -> PredicateMatches {
        match self.exact.get(&key).copied() {
            Some(count) if !self.upper_only => PredicateMatches::exactly(count),
            Some(count) => PredicateMatches::at_most(count),
            None => PredicateMatches::at_most(self.overflow.upper(key)),
        }
    }

    fn demoted(&self) -> bool {
        self.upper_only
    }
}

/// An indexed min-heap implements Space-Saving replacement. Counts are
/// monotonic, so eviction preserves the upper bound of every removed key.
struct SpaceSaving<K> {
    positions: HashMap<K, usize>,
    counters: Vec<(K, u64)>,
    capacity: usize,
    untracked: u64,
}

impl<K: Copy + Eq + Hash> SpaceSaving<K> {
    fn new(capacity: usize) -> Self {
        Self {
            positions: HashMap::new(),
            counters: Vec::new(),
            capacity,
            untracked: 0,
        }
    }

    fn upper(&self, key: K) -> u64 {
        self.positions
            .get(&key)
            .map_or(self.untracked, |&index| self.counters[index].1)
    }

    fn add(&mut self, key: K) {
        if let Some(&at) = self.positions.get(&key) {
            self.counters[at].1 = self.counters[at].1.saturating_add(1);
            self.sift_down(at);
        } else if self.counters.len() < self.capacity {
            let at = self.counters.len();
            self.positions.insert(key, at);
            self.counters.push((key, 1));
            self.sift_up(at);
        } else if self.capacity == 0 {
            self.untracked = self.untracked.saturating_add(1);
        } else {
            let (evicted, minimum) = self.counters[0];
            self.positions.remove(&evicted);
            self.positions.insert(key, 0);
            self.counters[0] = (key, minimum.saturating_add(1));
            self.sift_down(0);
        }
        if self.capacity != 0 && self.counters.len() == self.capacity {
            self.untracked = self.counters[0].1;
        }
    }

    fn swap(&mut self, a: usize, b: usize) {
        self.counters.swap(a, b);
        *self.positions.get_mut(&self.counters[a].0).unwrap() = a;
        *self.positions.get_mut(&self.counters[b].0).unwrap() = b;
    }

    fn sift_up(&mut self, mut at: usize) {
        while at > 0 {
            let parent = (at - 1) / 2;
            if self.counters[parent].1 <= self.counters[at].1 {
                break;
            }
            self.swap(at, parent);
            at = parent;
        }
    }

    fn sift_down(&mut self, mut at: usize) {
        while let Some(left) = (2 * at + 1 < self.counters.len()).then_some(2 * at + 1) {
            let right = left + 1;
            let child =
                if right < self.counters.len() && self.counters[right].1 < self.counters[left].1 {
                    right
                } else {
                    left
                };
            if self.counters[at].1 <= self.counters[child].1 {
                break;
            }
            self.swap(at, child);
            at = child;
        }
    }
}
