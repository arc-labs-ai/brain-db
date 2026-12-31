//! Bit-packed tombstone bitmap.
//!
//! HNSW doesn't support efficient
//! eager deletion, so forgotten memories are *tombstoned*: their node
//! stays in the graph and is filtered out at search time. This module
//! owns the filter state; the search wiring lives in `hnsw.rs`.
//!
//! ## Representation
//!
//! `Vec<u64>` — 64 bits per word. At the per-shard ceiling of
//! 10M memories, this is ~1.25 MB; a `Vec<bool>` would be 10 MB.
//! Grows lazily — fresh bitmaps allocate nothing.
//!
//! Operates on internal `u32` ids (the type hnsw_rs returns). The
//! `MemoryId → u32` translation lives on `HnswIndex` via the id_map;
//! this module stays MemoryId-free.
//!
//! ## Count is tracked incrementally
//!
//! `count()` returns an O(1) running counter — set/clear update it
//! only on actual bit transitions's `tombstone_ratio`
//! metric is exposed at the request handler; a per-call O(N/64) sum
//! would be wasteful.

/// Bit-packed tombstone state.
///
/// All operations are idempotent: setting an already-set bit (or
/// clearing an already-clear one) is a no-op and doesn't perturb the
/// count.
#[derive(Clone, Default, Debug)]
pub struct TombstoneBitmap {
    bits: Vec<u64>,
    count: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum TombstoneSnapshotError {
    #[error("tombstone outside the allocated range 0..{next_id}")]
    UnallocatedId { next_id: u32 },
    #[error("tombstone count {count} disagrees with bitmap population {population}")]
    CountMismatch { count: u32, population: u64 },
}

impl TombstoneBitmap {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Tombstone `id`. No-op if already tombstoned. Grows the underlying
    /// `Vec<u64>` on demand.
    pub fn set(&mut self, id: u32) {
        let (word, bit) = word_bit(id);
        if word >= self.bits.len() {
            self.bits.resize(word + 1, 0);
        }
        let mask = 1u64 << bit;
        if self.bits[word] & mask == 0 {
            self.bits[word] |= mask;
            self.count += 1;
        }
    }

    /// Un-tombstone `id`. No-op if not currently tombstoned.
    pub fn clear_one(&mut self, id: u32) {
        let (word, bit) = word_bit(id);
        if word >= self.bits.len() {
            return;
        }
        let mask = 1u64 << bit;
        if self.bits[word] & mask != 0 {
            self.bits[word] &= !mask;
            self.count -= 1;
        }
    }

    /// Clear all tombstones. Used by [`crate::hnsw::HnswIndex`] during
    /// rebuild: a fresh post-rebuild index skips the
    /// previously-tombstoned memories, so the new bitmap starts empty.
    pub fn clear(&mut self) {
        self.bits.fill(0);
        self.count = 0;
    }

    /// Is `id` currently tombstoned?
    #[must_use]
    pub fn is_set(&self, id: u32) -> bool {
        let (word, bit) = word_bit(id);
        match self.bits.get(word) {
            Some(w) => (w & (1u64 << bit)) != 0,
            None => false,
        }
    }

    /// Running count of tombstoned ids. O(1).
    #[must_use]
    pub fn count(&self) -> usize {
        self.count
    }

    /// Raw bitmap words. Used by snapshot persistence
    /// to serialise the bitmap byte-for-byte.
    #[must_use]
    pub fn raw_words(&self) -> &[u64] {
        &self.bits
    }

    /// Restore a bitmap whose set bits precede the allocator cursor and match the recorded count.
    pub fn from_snapshot(
        words: Vec<u64>,
        count: u32,
        next_id: u32,
    ) -> Result<Self, TombstoneSnapshotError> {
        let (boundary_word, boundary_bit) = word_bit(next_id);
        let mut population = 0;
        for (index, &word) in words.iter().enumerate() {
            if word != 0
                && (index > boundary_word || (index == boundary_word && word >> boundary_bit != 0))
            {
                return Err(TombstoneSnapshotError::UnallocatedId { next_id });
            }
            population += u64::from(word.count_ones());
        }
        if population != u64::from(count) {
            return Err(TombstoneSnapshotError::CountMismatch { count, population });
        }
        Ok(Self {
            bits: words,
            count: count as usize,
        })
    }
}

/// Split `id` into `(word_index, bit_index_within_word)`.
const fn word_bit(id: u32) -> (usize, u32) {
    ((id / 64) as usize, id % 64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snapshot_rejects_bits_at_and_after_cursor() {
        for words in [vec![1 << 5], vec![0, 1]] {
            assert!(matches!(
                TombstoneBitmap::from_snapshot(words, 1, 5),
                Err(TombstoneSnapshotError::UnallocatedId { next_id: 5 })
            ));
        }
    }

    #[test]
    fn snapshot_rejects_population_mismatch() {
        assert!(matches!(
            TombstoneBitmap::from_snapshot(vec![1 << 4], 2, 5),
            Err(TombstoneSnapshotError::CountMismatch {
                count: 2,
                population: 1
            })
        ));
    }

    #[test]
    fn snapshot_accepts_last_allocated_bit_and_zero_padding() {
        let bitmap = TombstoneBitmap::from_snapshot(vec![1 << 4, 0, 0], 1, 5).unwrap();
        assert!(bitmap.is_set(4));
        assert_eq!(bitmap.count(), 1);
    }

    #[test]
    fn new_is_empty() {
        let b = TombstoneBitmap::new();
        assert_eq!(b.count(), 0);
        assert!(!b.is_set(0));
        assert!(!b.is_set(100));
    }

    #[test]
    fn set_and_query() {
        let mut b = TombstoneBitmap::new();
        b.set(5);
        assert!(b.is_set(5));
        assert_eq!(b.count(), 1);
    }

    #[test]
    fn unmarked_returns_false() {
        let mut b = TombstoneBitmap::new();
        b.set(5);
        assert!(!b.is_set(100));
        assert!(!b.is_set(4));
        assert!(!b.is_set(6));
    }

    #[test]
    fn set_grows_lazily() {
        let mut b = TombstoneBitmap::new();
        // Fresh bitmap allocates nothing.
        assert_eq!(b.bits.len(), 0);
        b.set(1000);
        // 1000 / 64 = 15, so we need word index 15 → length 16.
        assert_eq!(b.bits.len(), 16);
        assert!(b.is_set(1000));
        assert_eq!(b.count(), 1);
    }

    #[test]
    fn set_is_idempotent() {
        let mut b = TombstoneBitmap::new();
        b.set(5);
        b.set(5);
        b.set(5);
        assert_eq!(b.count(), 1);
        assert!(b.is_set(5));
    }

    #[test]
    fn clear_one_resets_bit() {
        let mut b = TombstoneBitmap::new();
        b.set(5);
        assert_eq!(b.count(), 1);
        b.clear_one(5);
        assert!(!b.is_set(5));
        assert_eq!(b.count(), 0);
    }

    #[test]
    fn clear_one_idempotent_on_unset() {
        // Both clearing a bit that was never set AND clearing one that
        // was already cleared must not underflow the count.
        let mut b = TombstoneBitmap::new();
        b.clear_one(5);
        assert_eq!(b.count(), 0);

        b.set(7);
        b.clear_one(7);
        b.clear_one(7);
        assert_eq!(b.count(), 0);

        // Clear far above current bitmap length — should not allocate
        // or panic.
        b.clear_one(10_000);
        assert_eq!(b.count(), 0);
    }

    #[test]
    fn clear_resets_all() {
        let mut b = TombstoneBitmap::new();
        b.set(1);
        b.set(63);
        b.set(64);
        b.set(1000);
        b.set(10_000);
        assert_eq!(b.count(), 5);

        b.clear();
        assert_eq!(b.count(), 0);
        for id in [1u32, 63, 64, 1000, 10_000] {
            assert!(!b.is_set(id), "bit {id} should be cleared");
        }
    }
}
