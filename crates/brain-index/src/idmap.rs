//! Bidirectional `MemoryId ↔ u32` map for the HNSW index.
//!
//! Duplicate-MemoryId is a bug — we detect and reject rather than
//! letting hnsw_rs silently overwrite.
//!
//! ## Type choices
//!
//! - **Internal id is `u32`**. Saves ~80 MB at the
//!   10M-memory per-shard ceiling vs `usize`. Cast to `usize`
//!   at the hnsw_rs API boundary; overflow at `u32::MAX` returns
//!   [`IdMapError::Exhausted`] (sibling of `AlreadyInserted`).
//! - **Forward key is `[u8; 16]`** (the MemoryId's wire-form bytes),
//!   matching brain-metadata's table-key convention. Avoids any
//!   coupling to MemoryId's internal `u128` hashing.
//! - **No atomic counter.** Brain's `HnswIndex::insert(&mut self, ...)`
//!   borrow discipline rules out concurrent inserts at compile time;
//!   an `AtomicU32::fetch_add` approach assumes a
//!   multi-writer path Brain doesn't have.

use brain_core::MemoryId;
use std::collections::HashMap;
use thiserror::Error;

/// `MemoryId ↔ u32` bidirectional map plus a sequential allocator.
///
/// Insert-only at this layer. Removal of stale entries (slot reclamation)
/// lives in the maintenance worker.
#[derive(Default)]
pub struct IdMap {
    forward: HashMap<[u8; 16], u32>,
    reverse: HashMap<u32, [u8; 16]>,
    next_id: u32,
}

/// Errors from [`IdMap::insert`].
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum IdMapError {
    /// `memory_id` was already inserted. Per this is a
    /// caller bug; the counter is not advanced.
    #[error("memory_id already inserted: {memory_id_bytes:?}")]
    AlreadyInserted { memory_id_bytes: [u8; 16] },

    /// `u32::MAX` internal IDs have been allocated. At the 10M
    /// per-shard ceiling this is unreachable; the check is defensive.
    #[error("id_map exhausted: u32::MAX internal ids allocated")]
    Exhausted,
}

#[derive(Debug, Error)]
pub enum IdMapSnapshotError {
    #[error("id map contains {entries} entries for {next_id} allocated internal ids")]
    CountMismatch { entries: usize, next_id: u32 },
    #[error("internal id {id} is outside the allocated range 0..{next_id}")]
    IdOutOfRange { id: u32, next_id: u32 },
    #[error("duplicate internal id {0}")]
    DuplicateInternalId(u32),
    #[error("duplicate memory id")]
    DuplicateMemoryId,
}

impl IdMap {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Test-only constructor that seeds the next-id counter. Used to
    /// exercise the `u32::MAX` overflow guard without performing
    /// billions of inserts.
    #[cfg(test)]
    fn with_next_id(next_id: u32) -> Self {
        Self {
            forward: HashMap::new(),
            reverse: HashMap::new(),
            next_id,
        }
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.forward.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.forward.is_empty()
    }

    /// Does `memory_id` have an internal id assigned?
    #[must_use]
    pub fn contains(&self, memory_id: MemoryId) -> bool {
        self.forward.contains_key(&memory_id.to_be_bytes())
    }

    /// Allocate the next internal id and bind it to `memory_id`.
    ///
    /// On duplicate, returns [`IdMapError::AlreadyInserted`] and **does
    /// not** advance the counter — a caller's mistake shouldn't burn
    /// IDs.
    pub fn insert(&mut self, memory_id: MemoryId) -> Result<u32, IdMapError> {
        let key = memory_id.to_be_bytes();
        if self.forward.contains_key(&key) {
            return Err(IdMapError::AlreadyInserted {
                memory_id_bytes: key,
            });
        }
        if self.next_id == u32::MAX {
            return Err(IdMapError::Exhausted);
        }
        let id = self.next_id;
        self.next_id += 1;
        self.forward.insert(key, id);
        self.reverse.insert(id, key);
        Ok(id)
    }

    #[must_use]
    pub fn lookup_forward(&self, memory_id: MemoryId) -> Option<u32> {
        self.forward.get(&memory_id.to_be_bytes()).copied()
    }

    #[must_use]
    pub fn lookup_reverse(&self, internal_id: u32) -> Option<MemoryId> {
        self.reverse
            .get(&internal_id)
            .map(|bytes| MemoryId::from_be_bytes(*bytes))
    }

    /// Iterate the forward mapping as `([u8; 16], u32)` pairs. Used by
    /// snapshot persistence to serialise the map.
    /// Order is unspecified — callers must not depend on it.
    pub fn iter_forward(&self) -> impl Iterator<Item = ([u8; 16], u32)> + '_ {
        self.forward.iter().map(|(k, v)| (*k, *v))
    }

    /// The internal allocator's next-id value. Used by snapshot
    /// persistence to restore the counter on load.
    #[must_use]
    pub fn next_id(&self) -> u32 {
        self.next_id
    }

    /// Every allocated internal id names a graph node. The restored map
    /// pairs distinct memories with exactly the internal ids in `0..next_id`.
    pub fn from_snapshot(
        entries: Vec<([u8; 16], u32)>,
        next_id: u32,
    ) -> Result<Self, IdMapSnapshotError> {
        if entries.len() != next_id as usize {
            return Err(IdMapSnapshotError::CountMismatch {
                entries: entries.len(),
                next_id,
            });
        }
        let mut forward = HashMap::with_capacity(entries.len());
        let mut reverse = HashMap::with_capacity(entries.len());
        for (key, id) in entries {
            if id >= next_id {
                return Err(IdMapSnapshotError::IdOutOfRange { id, next_id });
            }
            if forward.insert(key, id).is_some() {
                return Err(IdMapSnapshotError::DuplicateMemoryId);
            }
            if reverse.insert(id, key).is_some() {
                return Err(IdMapSnapshotError::DuplicateInternalId(id));
            }
        }
        Ok(Self {
            forward,
            reverse,
            next_id,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mid(slot: u64) -> MemoryId {
        MemoryId::pack(1, slot, 1)
    }

    #[test]
    fn snapshot_rejects_duplicate_memory_id() {
        let key = mid(1).to_be_bytes();
        assert!(matches!(
            IdMap::from_snapshot(vec![(key, 0), (key, 1)], 2),
            Err(IdMapSnapshotError::DuplicateMemoryId)
        ));
    }

    #[test]
    fn snapshot_rejects_id_at_cursor() {
        assert!(matches!(
            IdMap::from_snapshot(vec![(mid(1).to_be_bytes(), 1)], 1),
            Err(IdMapSnapshotError::IdOutOfRange { id: 1, next_id: 1 })
        ));
    }

    #[test]
    fn snapshot_rejects_duplicate_internal_id() {
        assert!(matches!(
            IdMap::from_snapshot(
                vec![(mid(1).to_be_bytes(), 0), (mid(2).to_be_bytes(), 0)],
                2
            ),
            Err(IdMapSnapshotError::DuplicateInternalId(0))
        ));
    }

    #[test]
    fn snapshot_rejects_missing_allocated_ids() {
        assert!(matches!(
            IdMap::from_snapshot(vec![], u32::MAX),
            Err(IdMapSnapshotError::CountMismatch {
                entries: 0,
                next_id: u32::MAX
            })
        ));
    }

    #[test]
    fn snapshot_restores_dense_shuffled_map() {
        let entries = vec![(mid(2).to_be_bytes(), 1), (mid(1).to_be_bytes(), 0)];
        let map = IdMap::from_snapshot(entries, 2).unwrap();
        assert_eq!(map.next_id(), 2);
        for (memory, id) in [(mid(1), 0), (mid(2), 1)] {
            assert_eq!(map.lookup_forward(memory), Some(id));
            assert_eq!(map.lookup_reverse(id), Some(memory));
        }
    }

    #[test]
    fn new_is_empty() {
        let m = IdMap::new();
        assert_eq!(m.len(), 0);
        assert!(m.is_empty());
    }

    #[test]
    fn insert_allocates_sequential_ids() {
        let mut m = IdMap::new();
        assert_eq!(m.insert(mid(1)).unwrap(), 0);
        assert_eq!(m.insert(mid(2)).unwrap(), 1);
        assert_eq!(m.insert(mid(3)).unwrap(), 2);
        assert_eq!(m.len(), 3);
    }

    #[test]
    fn insert_populates_both_directions() {
        let mut m = IdMap::new();
        let id = m.insert(mid(42)).unwrap();
        assert_eq!(m.lookup_forward(mid(42)), Some(id));
        assert_eq!(m.lookup_reverse(id), Some(mid(42)));
        // A different MemoryId not present.
        assert_eq!(m.lookup_forward(mid(43)), None);
        assert_eq!(m.lookup_reverse(id + 1), None);
    }

    #[test]
    fn duplicate_insert_rejects_and_does_not_advance_id() {
        let mut m = IdMap::new();
        assert_eq!(m.insert(mid(1)).unwrap(), 0);
        // Second insert of the same MemoryId rejects.
        match m.insert(mid(1)) {
            Err(IdMapError::AlreadyInserted { memory_id_bytes }) => {
                assert_eq!(memory_id_bytes, mid(1).to_be_bytes());
            }
            other => panic!("expected AlreadyInserted, got {other:?}"),
        }
        assert_eq!(m.len(), 1);
        // Counter was not burned — next insert is id=1, not id=2.
        assert_eq!(m.insert(mid(2)).unwrap(), 1);
    }

    #[test]
    fn contains_reports_membership_only_for_inserted_ids() {
        let mut m = IdMap::new();
        assert!(!m.contains(mid(7)));
        m.insert(mid(7)).unwrap();
        assert!(m.contains(mid(7)));
        assert!(!m.contains(mid(8)));
    }

    #[test]
    fn u32_overflow_returns_exhausted() {
        let mut m = IdMap::with_next_id(u32::MAX);
        match m.insert(mid(1)) {
            Err(IdMapError::Exhausted) => {}
            other => panic!("expected Exhausted, got {other:?}"),
        }
        assert_eq!(m.len(), 0);
    }
}
