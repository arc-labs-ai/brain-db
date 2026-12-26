//! Budgeted document-frequency bounds for one lexical generation.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::mem::size_of;
use std::num::NonZeroUsize;
use std::ops::Bound::{Excluded, Unbounded};
use std::sync::atomic::{AtomicU64, Ordering};

use brain_storage::wal::Lsn;
use parking_lot::RwLock;
use redb::{ReadTransaction, ReadableMultimapTable, ReadableTableMetadata};

use crate::space_stats::PublishedCount;
use crate::tables::lexical_postings::{
    indexed_documents, lexical_key_id, postings_totals, LexicalPostingsError, LexicalTermKey,
    PostingsTotals, TermDigest, LEXICAL_KEY_ID_LEN, LEXICAL_POSTINGS_TABLE,
};
use crate::LexicalAnalyzer;

/// Space-Saving (Metwally, Agrawal and El Abbadi, ICDT 2005) over keyed term
/// digests. Each tracked prefix count bounds its true count from above.
/// Each untracked prefix's true count is at most the minimum counter once
/// all counters are in use, and zero until then.
pub struct TermSummary {
    key: LexicalTermKey,
    state: RwLock<SpaceSaving>,
    slack: u64,
    basis: BuildBasis,
    filings: AtomicU64,
}

impl TermSummary {
    /// Bound the number of documents matching any distinct cue term at the
    /// publication for which the owner verified the summary's filing coverage.
    pub fn document_frequency_bound(
        &self,
        cue: &str,
        analyzer: &dyn LexicalAnalyzer,
        through: Lsn,
    ) -> PublishedCount<Lsn> {
        let mut terms = Vec::new();
        analyzer.terms(cue, &mut terms);
        terms.sort_unstable();
        terms.dedup();

        let state = self.state.read();
        let rows = terms.iter().fold(0u64, |sum, term| {
            let digest = self.digest(term);
            let frequency = state
                .estimate(prefix(digest.as_bytes()))
                .saturating_add(self.slack);
            sum.saturating_add(frequency)
        });
        PublishedCount::new(rows, through)
    }

    /// Bounds the term's DF in snapshots committed before this read, provided
    /// the caller applies filings before commit, covers build races with
    /// slack, and discards the summary on a bypass or restore.
    pub fn estimate(&self, digest: &TermDigest) -> u64 {
        self.state
            .read()
            .estimate(prefix(digest.as_bytes()))
            .saturating_add(self.slack)
    }

    /// Digest a term using the summary's generation key.
    pub fn digest(&self, term: &str) -> TermDigest {
        self.key.digest(term)
    }

    pub fn key_id(&self) -> [u8; LEXICAL_KEY_ID_LEN] {
        self.key.id()
    }

    /// Minimum counter when all counters are in use, or zero.
    pub fn min_count(&self) -> u64 {
        self.state.read().min_count()
    }

    pub fn slack(&self) -> u64 {
        self.slack
    }

    /// Set the bound on filings the build never saw, before sharing.
    #[must_use]
    pub fn with_slack(mut self, slack: u64) -> Self {
        self.slack = slack;
        self
    }

    pub fn capacity(&self) -> usize {
        self.state.read().capacity()
    }

    pub fn tracked(&self) -> usize {
        self.state.read().counters.len()
    }

    /// Inline size plus the exact reserved storage of the three vectors.
    pub fn bytes(&self) -> usize {
        let state = self.state.read();
        size_of::<Self>()
            + state.counters.capacity() * size_of::<Counter>()
            + (state.heap.capacity() + state.slots.capacity()) * size_of::<u32>()
    }

    pub fn basis(&self) -> BuildBasis {
        self.basis
    }

    /// Nonempty filings since the build, including aborted writes.
    pub fn filings(&self) -> u64 {
        self.filings.load(Ordering::Relaxed)
    }

    /// Count one memory's newly posted distinct digests before commit.
    /// An aborted write leaves an overestimate.
    pub fn file(&self, new_postings: &[TermDigest]) {
        if new_postings.is_empty() {
            return;
        }
        let mut state = self.state.write();
        for digest in new_postings {
            state.increment(prefix(digest.as_bytes()));
        }
        // One filing per nonempty call. The write lock serializes increments.
        self.filings
            .store(self.filings().saturating_add(1), Ordering::Relaxed);
    }

    /// Filings plus the build's documents minus today's documents, with a floor of zero.
    pub fn drift(&self, documents_now: u64) -> u64 {
        let built = self.basis.documents;
        let filings = self.filings();
        if documents_now >= built {
            filings.saturating_sub(documents_now - built)
        } else {
            filings.saturating_add(built - documents_now)
        }
    }

    /// Rebuild when drift reaches the build's document count (amortised doubling).
    pub fn wants_rebuild(&self, documents_now: u64) -> bool {
        // An empty build has no document work to amortise.
        self.basis.documents != 0 && self.drift(documents_now) >= self.basis.documents
    }
}

/// The posting counters from the build's pinned snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildBasis {
    documents: u64,
    filed: u64,
    restored: u64,
}

impl BuildBasis {
    pub const fn documents(self) -> u64 {
        self.documents
    }

    pub const fn filed(self) -> u64 {
        self.filed
    }

    pub const fn restored(self) -> u64 {
        self.restored
    }

    /// Detect a restore or a filing that bypassed the summary since the build.
    /// `committed_files` sums `LexicalIndexing::filed()` only from committed
    /// writes that reached a summary. Aborts move neither side.
    pub fn missed_postings(
        &self,
        now: PostingsTotals,
        committed_files: u64,
    ) -> Option<MissedPostings> {
        let filed = now.filed();
        let filed_gap = match filed.checked_sub(self.filed) {
            Some(delta) => delta.abs_diff(committed_files),
            None => (self.filed - filed).saturating_add(committed_files),
        };
        let restored_gap = now.restored().abs_diff(self.restored);
        // The counters agree only when neither differs.
        (filed_gap != 0 || restored_gap != 0).then_some(MissedPostings {
            filed_gap,
            restored_gap,
        })
    }
}

/// Differences between committed postings and the summary's build and filings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MissedPostings {
    filed_gap: u64,
    restored_gap: u64,
}

impl MissedPostings {
    pub const fn filed_gap(self) -> u64 {
        self.filed_gap
    }

    pub const fn restored_gap(self) -> u64 {
        self.restored_gap
    }
}

#[derive(Debug, thiserror::Error)]
pub enum TermSummaryError {
    #[error("term summary budget of {bytes} bytes cannot hold one counter")]
    BudgetTooSmall { bytes: usize },
    #[error("term summary build has not finished scanning")]
    NotFinished,
    #[error(transparent)]
    Postings(#[from] LexicalPostingsError),
    #[error("storage: {0}")]
    Storage(String),
}

/// Progress through the pinned snapshot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BuildStep {
    More,
    Done,
}

/// A resumable build that owns its snapshot and keeps at most K completed
/// prefixes plus the prefix currently being scanned.
pub struct TermSummaryBuild {
    snapshot: ReadTransaction,
    key: LexicalTermKey,
    basis: BuildBasis,
    capacity: usize,
    top: BinaryHeap<Reverse<(u64, u64)>>,
    cursor: Option<BuildCursor>,
}

#[derive(Default)]
struct BuildCursor {
    last: Option<[u8; 32]>,
    pending: Option<(u64, u64)>,
}

impl TermSummaryBuild {
    /// Pin the generation's postings and refuse a mismatched key.
    pub fn start(
        snapshot: ReadTransaction,
        key: LexicalTermKey,
        budget_bytes: usize,
    ) -> Result<Self, TermSummaryError> {
        let capacity = SpaceSaving::capacity_for(budget_bytes)?;
        let totals = postings_totals(&snapshot)?;
        let basis = BuildBasis {
            documents: indexed_documents(&snapshot)?,
            filed: totals.filed(),
            restored: totals.restored(),
        };
        match lexical_key_id(&snapshot)? {
            Some(id) if id == key.id() => {}
            None if postings_are_empty(&snapshot)? => {}
            _ => return Err(LexicalPostingsError::KeyIdentityMismatch.into()),
        }
        Ok(Self {
            snapshot,
            key,
            basis,
            capacity,
            top: BinaryHeap::with_capacity(capacity),
            cursor: Some(BuildCursor::default()),
        })
    }

    /// Visit at most `keys` postings keys after the last visited one.
    /// The posting-list length supplies DF without iterating the values.
    pub fn step(&mut self, keys: NonZeroUsize) -> Result<BuildStep, TermSummaryError> {
        let Some(cursor) = &mut self.cursor else {
            return Ok(BuildStep::Done);
        };
        let table = match self.snapshot.open_multimap_table(LEXICAL_POSTINGS_TABLE) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => {
                self.cursor = None;
                return Ok(BuildStep::Done);
            }
            Err(error) => return Err(storage(error)),
        };
        let lower = cursor.last.map_or(Unbounded, Excluded);
        let mut entries = table.range((lower, Unbounded)).map_err(storage)?;
        for _ in 0..keys.get() {
            let Some(entry) = entries.next() else {
                if let Some(candidate) = cursor.pending.take() {
                    keep(&mut self.top, self.capacity, candidate);
                }
                self.cursor = None;
                return Ok(BuildStep::Done);
            };
            let (digest, postings) = entry.map_err(storage)?;
            let digest = digest.value();
            let key = prefix(&digest);
            let candidate = match cursor.pending.as_mut() {
                Some((count, pending_key)) if *pending_key == key => {
                    *count = count.saturating_add(postings.len());
                    None
                }
                _ => cursor.pending.replace((postings.len(), key)),
            };
            cursor.last = Some(digest);
            // Once the prefix changes, its full count is eligible for the top K.
            if let Some(candidate) = candidate {
                keep(&mut self.top, self.capacity, candidate);
            }
        }
        Ok(BuildStep::More)
    }

    /// Produce the resident summary after the scan has reached Done.
    pub fn finish(self) -> Result<TermSummary, TermSummaryError> {
        if self.cursor.is_some() {
            return Err(TermSummaryError::NotFinished);
        }
        let mut state = SpaceSaving::new(self.capacity);
        for Reverse((count, key)) in self.top {
            state.add_counter(key, u32::try_from(count).unwrap_or(u32::MAX));
        }
        Ok(TermSummary {
            key: self.key,
            state: RwLock::new(state),
            // The caller installs build-race slack. No post-build filings have arrived.
            slack: 0,
            basis: self.basis,
            filings: AtomicU64::new(0),
        })
    }
}

/// A dropped prefix's count never exceeds the smallest kept count.
fn keep(top: &mut BinaryHeap<Reverse<(u64, u64)>>, capacity: usize, candidate: (u64, u64)) {
    if top.len() < capacity {
        top.push(Reverse(candidate));
    } else if let Some(mut min) = top.peek_mut() {
        if candidate > min.0 {
            *min = Reverse(candidate);
        }
    }
}

fn postings_are_empty(snapshot: &ReadTransaction) -> Result<bool, TermSummaryError> {
    match snapshot.open_multimap_table(LEXICAL_POSTINGS_TABLE) {
        Ok(table) => table.is_empty().map_err(storage),
        Err(redb::TableError::TableDoesNotExist(_)) => Ok(true),
        Err(error) => Err(storage(error)),
    }
}

fn storage(error: impl std::fmt::Display) -> TermSummaryError {
    TermSummaryError::Storage(error.to_string())
}

// One big-endian u64 from the 32-byte keyed BLAKE3 output. Its uniform bytes
// need no further hash. Colliding prefixes merge counts and only raise estimates.
fn prefix(digest: &[u8; 32]) -> u64 {
    u64::from_be_bytes(digest[..size_of::<u64>()].try_into().expect("u64 width"))
}

/// The C layout is 16 bytes (u64 key, u32 count, u32 heap position).
#[repr(C)]
struct Counter {
    key: u64,
    count: u32,
    heap: u32,
}

struct SpaceSaving {
    counters: Vec<Counter>,
    // Counter ids in a binary min-heap ordered by count.
    heap: Vec<u32>,
    // Counter ids in a linear-probe table with backward-shift deletion.
    slots: Vec<u32>,
}

// The largest u32 is reserved for an empty slot. The largest counter
// capacity is one less than the sentinel.
const EMPTY: u32 = u32::MAX;
const MAX_COUNTERS: usize = (u32::MAX - 1) as usize;
// The children of a binary heap node occupy two consecutive positions.
const HEAP_FANOUT: usize = 2;

impl SpaceSaving {
    fn slot_count(counters: usize) -> usize {
        // Allocate ceil(K * 8/7) slots to cap load at hashbrown's 87.5%.
        // https://github.com/rust-lang/hashbrown
        (counters * 8).div_ceil(7)
    }

    fn capacity_for(budget: usize) -> Result<usize, TermSummaryError> {
        let payload = budget.saturating_sub(size_of::<TermSummary>());
        let counter_and_heap = size_of::<Counter>() + size_of::<u32>();
        // Zero counters fit without allocations. Bisect up to the limit
        // excluding slots, then require the rounded slot allocation to fit.
        let mut low = 0;
        let mut high = (payload / counter_and_heap).min(MAX_COUNTERS);
        while low < high {
            // Round up to split the inclusive range and advance past low.
            let middle = low + (high - low).div_ceil(2);
            let slots = Self::slot_count(middle);
            if slots <= (payload - middle * counter_and_heap) / size_of::<u32>() {
                low = middle;
            } else {
                // The first failing capacity and all larger ones are excluded.
                high = middle - 1;
            }
        }
        // Space-Saving needs at least one counter.
        if low == 0 {
            return Err(TermSummaryError::BudgetTooSmall { bytes: budget });
        }
        Ok(low)
    }

    fn new(capacity: usize) -> Self {
        let slots = Self::slot_count(capacity);
        let mut table = Vec::with_capacity(slots);
        table.resize(slots, EMPTY);
        Self {
            counters: Vec::with_capacity(capacity),
            heap: Vec::with_capacity(capacity),
            slots: table,
        }
    }

    fn capacity(&self) -> usize {
        self.counters.capacity()
    }

    fn min_count(&self) -> u64 {
        if self.counters.len() < self.capacity() {
            // An untracked prefix has zero observations before the table fills.
            0
        } else {
            // The first heap element is the minimum.
            Self::bound(self.counters[self.heap[0] as usize].count)
        }
    }

    fn bound(count: u32) -> u64 {
        if count == u32::MAX {
            // A saturated counter has no known finite bound below u64::MAX.
            u64::MAX
        } else {
            u64::from(count)
        }
    }

    fn estimate(&self, key: u64) -> u64 {
        let (_, id) = self.probe(key);
        id.map_or_else(
            || self.min_count(),
            |id| Self::bound(self.counters[id].count),
        )
    }

    fn increment(&mut self, key: u64) {
        let (slot, id) = self.probe(key);
        match id {
            Some(id) => self.increment_counter(id),
            // The first observation of a prefix starts its count at one.
            None if self.counters.len() < self.capacity() => self.add_at(slot, key, 1),
            None => {
                // The heap root is the counter with the smallest bound.
                let id = self.heap[0] as usize;
                let (old, _) = self.probe(self.counters[id].key);
                self.delete_slot(old);
                let (slot, _) = self.probe(key);
                self.counters[id].key = key;
                self.slots[slot] = id as u32;
                self.increment_counter(id);
            }
        }
    }

    fn increment_counter(&mut self, id: usize) {
        let counter = &mut self.counters[id];
        // Each observation adds one to the previous bound.
        counter.count = counter.count.saturating_add(1);
        let heap = counter.heap as usize;
        self.sift_down(heap);
    }

    fn add_counter(&mut self, key: u64, count: u32) {
        let (slot, _) = self.probe(key);
        self.add_at(slot, key, count);
    }

    fn add_at(&mut self, slot: usize, key: u64, count: u32) {
        let id = self.counters.len() as u32;
        let heap = self.heap.len();
        self.counters.push(Counter {
            key,
            count,
            heap: heap as u32,
        });
        self.slots[slot] = id;
        self.heap.push(id);
        self.sift_up(heap);
    }

    fn home(&self, key: u64) -> usize {
        // Fastrange uses the high half of the 64-bit key times the slot count.
        ((u128::from(key) * self.slots.len() as u128) >> u64::BITS) as usize
    }

    fn probe(&self, key: u64) -> (usize, Option<usize>) {
        let mut slot = self.home(key);
        loop {
            let id = self.slots[slot];
            if id == EMPTY {
                return (slot, None);
            }
            if self.counters[id as usize].key == key {
                return (slot, Some(id as usize));
            }
            slot = self.next_slot(slot);
        }
    }

    fn next_slot(&self, slot: usize) -> usize {
        // Linear probing advances one slot, wrapping at the end of the table.
        (slot + 1) % self.slots.len()
    }

    fn delete_slot(&mut self, mut hole: usize) {
        let mut slot = self.next_slot(hole);
        while self.slots[slot] != EMPTY {
            let id = self.slots[slot];
            let home = self.home(self.counters[id as usize].key);
            // Move entries whose probe from home crosses the hole.
            let capacity = self.slots.len();
            let to_hole = (hole + capacity - home) % capacity;
            let to_slot = (slot + capacity - home) % capacity;
            if to_hole < to_slot {
                self.slots[hole] = id;
                hole = slot;
            }
            slot = self.next_slot(slot);
        }
        self.slots[hole] = EMPTY;
    }

    fn heap_count(&self, at: usize) -> u32 {
        self.counters[self.heap[at] as usize].count
    }

    fn swap_heap(&mut self, a: usize, b: usize) {
        self.heap.swap(a, b);
        self.counters[self.heap[a] as usize].heap = a as u32;
        self.counters[self.heap[b] as usize].heap = b as u32;
    }

    fn sift_up(&mut self, mut at: usize) {
        // The zero-based root has no parent. Each node owns two children.
        while at != 0 {
            let parent = (at - 1) / HEAP_FANOUT;
            if self.heap_count(parent) <= self.heap_count(at) {
                break;
            }
            self.swap_heap(at, parent);
            at = parent;
        }
    }

    fn sift_down(&mut self, mut at: usize) {
        // The two children of zero-based node i are at 2i + 1 and 2i + 2.
        let mut left = at * HEAP_FANOUT + 1;
        while left < self.heap.len() {
            let right = left + 1;
            let child = if right < self.heap.len() && self.heap_count(right) < self.heap_count(left)
            {
                right
            } else {
                left
            };
            if self.heap_count(at) <= self.heap_count(child) {
                break;
            }
            self.swap_heap(at, child);
            at = child;
            // Follow the smaller child to its left child.
            left = at * HEAP_FANOUT + 1;
        }
    }
}

#[cfg(test)]
mod tests;
