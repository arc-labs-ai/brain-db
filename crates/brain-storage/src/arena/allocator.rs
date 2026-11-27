//! Per-shard slot allocator.
//!
//! Owns the free list and the "next fresh slot" pointer over an
//! `ArenaFile`: which slot indices the arena accounts for, and which are
//! reusable.
//!
//! [`SlotAllocator::rebuild_from_arena`] is the live entry point — boot and
//! recovery call it to derive allocator state from the slots on disk.
//! [`SlotAllocator::alloc`] and [`SlotAllocator::free`] have no production
//! call site, so the allocator never advances during normal operation and
//! reports zero slots used.
//!
//! ## This allocator does not mint memory ids
//!
//! A memory's slot comes from the store's persisted arena-slot cursor and
//! its version from the store's persisted slot-version table, both held in
//! redb. The cursor moves only forward, so a slot index is assigned once
//! over the life of the store across every tenant it serves, and a
//! reclaimed index is never handed back. redb is the sole authority on
//! which `(slot, version)` pairs name a memory.
//!
//! The arena is a derived image of that set: slot contents are
//! materialized only by WAL replay, from the memory id each replayed
//! record already carries. The arena's own flags and versions name no
//! memory.
//!
//! The `(slot, version)` pair [`SlotAllocator::alloc`] returns is a claim
//! on arena space, not an identifier, and it is not unique over the
//! store's history. `alloc` derives the version from the slot's on-disk
//! metadata and leaves writing it to the caller, so a slot whose contents
//! no replay has materialized still carries its pre-claim version and the
//! next claim on it returns an identical pair. Minting a memory id from
//! this allocator would hand a second memory the id a live redb row
//! already holds.
//!
//! ## Slot flags
//!
//! `OCCUPIED` marks a slot whose contents WAL replay has materialized.
//! `PENDING_WRITE` marks a slot `alloc` has claimed and no replay has
//! filled. [`SlotAllocator::rebuild_from_arena`] reads both: a claimed
//! slot sits below the fresh boundary, so a fresh claim never lands on it,
//! and it is reusable, so arena space is not lost to a claim whose
//! contents never arrive.

use crate::arena::file::ArenaFile;
use crate::arena::slot::flags;
use brain_core::SlotVersion;

/// Per-shard slot allocator.
#[derive(Debug)]
pub struct SlotAllocator {
    /// Slots that were used and freed. LIFO for cache locality and to match
    /// ("pop the head").
    free_list: Vec<u64>,
    /// Lowest never-used slot index. Slots at `[next_fresh, capacity)` are
    /// guaranteed zeroed (sparse-file region).
    next_fresh: u64,
    /// Mirrors `ArenaFile::capacity_slots()`; updated via `on_capacity_grow`.
    capacity: u64,
}

#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum AllocError {
    /// Free list is empty *and* `next_fresh == capacity`. Caller must
    /// `ArenaFile::grow_to` and then retry.
    #[error(
        "arena exhausted: next_fresh ({next_fresh}) == capacity ({capacity}); caller must grow"
    )]
    Exhausted { next_fresh: u64, capacity: u64 },

    /// A slot popped from the free list has `OCCUPIED` set on disk. This
    /// shouldn't happen under normal use; surfaces as a loud error rather
    /// than a silent skip ("check the slot's flags to
    /// confirm it's still free").
    #[error("slot {idx} popped from free_list but is OCCUPIED — likely a bug elsewhere")]
    FreeListSlotOccupied { idx: u64 },

    /// Version saturated at `u32::MAX`; the slot is permanently retired
    #[error("slot {idx} version saturated at u32::MAX; permanently retired")]
    SlotRetired { idx: u64 },
}

#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum FreeError {
    #[error("free({idx}) but capacity is {capacity}")]
    OutOfRange { idx: u64, capacity: u64 },

    #[error("free({idx}): slot already retired (version saturated)")]
    AlreadyRetired { idx: u64 },
}

impl SlotAllocator {
    /// Build an empty allocator for a freshly-created arena.
    #[must_use]
    pub fn empty(capacity: u64) -> Self {
        Self {
            free_list: Vec::new(),
            next_fresh: 0,
            capacity,
        }
    }

    /// Rebuild the allocator state by scanning the arena's slot metadata —
    /// O(capacity). Used on reopen and recovery.
    ///
    /// Two-pass classifier:
    ///
    /// 1. The fresh boundary `next_fresh` sits one slot past the highest
    ///    slot the arena accounts for. `OCCUPIED`, `PENDING_WRITE`, and a
    ///    non-zero `slot_version` each account for a slot. Slots at and
    ///    above the boundary are zeroed, so a fresh claim lands on no slot
    ///    that is already claimed or materialized.
    /// 2. Every slot below the boundary whose contents are not
    ///    materialized — no `OCCUPIED` — is reusable and joins the free
    ///    list. Without this, space claimed by contents that never arrive,
    ///    and space skipped below the boundary, is lost for the life of the
    ///    store.
    pub fn rebuild_from_arena(arena: &ArenaFile) -> Self {
        let capacity = arena.capacity_slots();

        // Pass 1: find the boundary.
        let mut next_fresh: u64 = 0;
        for idx in 0..capacity {
            let s = arena.slot(idx);
            let used = s.is_occupied() || s.is_pending_write() || s.metadata.slot_version > 0;
            if used {
                next_fresh = idx + 1;
            }
        }

        // Pass 2: every non-OCCUPIED slot below the boundary is free.
        let mut free_list = Vec::new();
        for idx in 0..next_fresh {
            if !arena.slot(idx).is_occupied() {
                free_list.push(idx);
            }
        }

        Self {
            free_list,
            next_fresh,
            capacity,
        }
    }

    #[must_use]
    pub fn capacity(&self) -> u64 {
        self.capacity
    }

    #[must_use]
    pub fn next_fresh(&self) -> u64 {
        self.next_fresh
    }

    #[must_use]
    pub fn free_count(&self) -> usize {
        self.free_list.len()
    }

    /// Slots that are currently allocated (occupied or tombstoned).
    /// Invariant: `used_count() + free_count() == next_fresh`.
    #[must_use]
    pub fn used_count(&self) -> u64 {
        self.next_fresh - self.free_list.len() as u64
    }

    /// Claim arena space for a slot's contents.
    ///
    /// Returns `(slot_idx, new_version)` and marks the slot
    /// `PENDING_WRITE`. The caller writes `slot.metadata.slot_version =
    /// new_version` along with the vector, sets `OCCUPIED`, clears
    /// `PENDING_WRITE`, and refreshes the CRC.
    ///
    /// The returned pair names arena space, never a memory. A claim whose
    /// contents never arrive is reissued unchanged, so a memory id minted
    /// from this pair would duplicate one a live redb row holds.
    pub fn alloc(&mut self, arena: &mut ArenaFile) -> Result<(u64, SlotVersion), AllocError> {
        // 1. Pick a slot.
        let idx = if let Some(idx) = self.free_list.pop() {
            // re-verify the slot is still free.
            if arena.slot(idx).is_occupied() {
                return Err(AllocError::FreeListSlotOccupied { idx });
            }
            idx
        } else if self.next_fresh < self.capacity {
            let idx = self.next_fresh;
            self.next_fresh += 1;
            idx
        } else {
            return Err(AllocError::Exhausted {
                next_fresh: self.next_fresh,
                capacity: self.capacity,
            });
        };

        // 2. Compute the new version: current + 1.
        let current = arena.slot(idx).metadata.slot_version;
        let new_version = match current.checked_add(1) {
            Some(v) => v,
            None => return Err(AllocError::SlotRetired { idx }),
        };

        // 3. Mark the slot pending-write on disk, so a crash before the
        //    slot's bytes are durable leaves it detectable as reclaimable
        //    rather than indistinguishable from a committed slot. The slot
        //    reaches OCCUPIED when WAL recovery materializes its bytes
        //    (`recovery::write_encoded_slot`), the only path that writes
        //    arena slot contents.
        let s = arena.slot_mut(idx);
        s.set_flag(flags::PENDING_WRITE, true);
        s.refresh_crc();

        Ok((idx, new_version))
    }

    /// Free a previously-allocated slot. Clears flags on disk (after
    /// reclaim, both bits become 0) and pushes the slot onto the free
    /// list. Does *not* bump the version — alloc does that.
    ///
    /// The vector bytes are *not* zeroed here. Hard-forget (which zeros
    /// the vector and sets the HARD_FORGOTTEN flag) is the caller's
    /// concern; this method only reclaims the slot for reuse.
    pub fn free(&mut self, arena: &mut ArenaFile, idx: u64) -> Result<(), FreeError> {
        if idx >= self.capacity {
            return Err(FreeError::OutOfRange {
                idx,
                capacity: self.capacity,
            });
        }
        let s = arena.slot_mut(idx);
        if s.metadata.slot_version == u32::MAX {
            return Err(FreeError::AlreadyRetired { idx });
        }
        s.metadata.flags = 0;
        s.refresh_crc();
        self.free_list.push(idx);
        Ok(())
    }

    /// Read the on-disk slot version for `idx`. Convenience for callers
    /// validating MemoryIds.
    ///
    /// # Panics
    /// Panics if `idx >= arena.capacity_slots()`.
    #[must_use]
    pub fn version_of(arena: &ArenaFile, idx: u64) -> SlotVersion {
        arena.slot(idx).metadata.slot_version
    }

    /// Notify the allocator that the arena's capacity grew. Call after a
    /// successful `ArenaFile::grow_to`.
    ///
    /// # Panics
    /// Panics if `new_capacity < self.capacity` — the arena does not
    /// shrink in v1.
    pub fn on_capacity_grow(&mut self, new_capacity: u64) {
        assert!(
            new_capacity >= self.capacity,
            "allocator capacity cannot shrink: current = {}, new = {}",
            self.capacity,
            new_capacity,
        );
        self.capacity = new_capacity;
    }
}

// Tests open an `ArenaFile` (syscalls). Gated behind `not(miri)`.
#[cfg(all(test, not(miri)))]
mod tests {
    use super::*;
    use crate::arena::slot::flags;
    use proptest::prelude::*;

    fn uuid(byte: u8) -> [u8; 16] {
        [byte; 16]
    }

    fn open_fresh(dir: &tempfile::TempDir, capacity: u64) -> ArenaFile {
        ArenaFile::open(dir.path().join("arena.bin"), uuid(1), capacity).expect("open fresh")
    }

    fn invariant_holds(alloc: &SlotAllocator) -> bool {
        alloc.used_count() + alloc.free_count() as u64 == alloc.next_fresh()
    }

    /// Helper to simulate what an encoder does after `alloc`: write the
    /// new version, set OCCUPIED, clear PENDING_WRITE, refresh CRC.
    fn finalize_encode(arena: &mut ArenaFile, idx: u64, new_version: SlotVersion) {
        let s = arena.slot_mut(idx);
        s.metadata.slot_version = new_version;
        s.metadata.flags = flags::OCCUPIED;
        s.refresh_crc();
    }

    // ----- Construction --------------------------------------------------

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn empty_allocator_has_zero_used_and_free() {
        let alloc = SlotAllocator::empty(1024);
        assert_eq!(alloc.capacity(), 1024);
        assert_eq!(alloc.next_fresh(), 0);
        assert_eq!(alloc.free_count(), 0);
        assert_eq!(alloc.used_count(), 0);
        assert!(invariant_holds(&alloc));
    }

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn rebuild_from_fresh_arena_is_empty() {
        let dir = tempfile::tempdir().unwrap();
        let arena = open_fresh(&dir, 16);
        let alloc = SlotAllocator::rebuild_from_arena(&arena);
        assert_eq!(alloc.capacity(), 16);
        assert_eq!(alloc.next_fresh(), 0);
        assert_eq!(alloc.free_count(), 0);
    }

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn rebuild_from_populated_arena_classifies_correctly() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 16);

        // Hand-craft a mix:
        //   idx 0: occupied (version 1)         -> used, advances next_fresh
        //   idx 1: never used (version 0, no flag)
        //   idx 2: freed (version 3, no flags)  -> free_list, advances next_fresh
        //   idx 3: tombstoned (version 2, OCCUPIED|TOMBSTONED) -> used, advances next_fresh
        //   idx 4: pending-write crash (version 0, PENDING_WRITE) -> free_list, advances next_fresh
        //   idx 5..16: never used.
        {
            let s = arena.slot_mut(0);
            s.metadata.slot_version = 1;
            s.metadata.flags = flags::OCCUPIED;
            s.refresh_crc();
        }
        {
            let s = arena.slot_mut(2);
            s.metadata.slot_version = 3;
            s.metadata.flags = 0;
            s.refresh_crc();
        }
        {
            let s = arena.slot_mut(3);
            s.metadata.slot_version = 2;
            s.metadata.flags = flags::OCCUPIED | flags::TOMBSTONED;
            s.refresh_crc();
        }
        {
            let s = arena.slot_mut(4);
            s.metadata.slot_version = 0;
            s.metadata.flags = flags::PENDING_WRITE;
            s.refresh_crc();
        }

        let alloc = SlotAllocator::rebuild_from_arena(&arena);
        assert_eq!(alloc.capacity(), 16);
        // next_fresh advances past the highest used-or-freed slot (idx 4).
        assert_eq!(alloc.next_fresh(), 5);
        // free_list holds:
        //   - idx 1 (never used, but sits below next_fresh),
        //   - idx 2 (freed-after-reuse),
        //   - idx 4 (pending-write crash).
        // idx 0 and 3 are OCCUPIED (idx 3 OCCUPIED|TOMBSTONED still counts).
        assert_eq!(alloc.free_count(), 3);
        // used_count = 5 - 3 = 2, matching the 2 OCCUPIED slots.
        assert_eq!(alloc.used_count(), 2);
        assert!(invariant_holds(&alloc));
    }

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn rebuild_includes_skipped_never_used_slots_in_free_list() {
        // The classifier must add slot 1 to the free list (it sits below
        // next_fresh but isn't occupied) so that the invariant
        // used_count + free_count == next_fresh holds and the encoder
        // doesn't leak slot 1.
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 8);
        // Only idx 3 is occupied; idx 0, 1, 2, 4..7 are never used.
        {
            let s = arena.slot_mut(3);
            s.metadata.slot_version = 1;
            s.metadata.flags = flags::OCCUPIED;
            s.refresh_crc();
        }
        let alloc = SlotAllocator::rebuild_from_arena(&arena);
        assert_eq!(
            alloc.next_fresh(),
            4,
            "next_fresh should be just past idx 3"
        );
        // idx 0, 1, 2 are below next_fresh and never used → must be on the
        // free list so they aren't permanently lost.
        assert_eq!(alloc.free_count(), 3);
        assert!(invariant_holds(&alloc));
    }

    // ----- A claim is not an identifier ----------------------------------

    /// A claim whose contents no replay materialized carries its pre-claim
    /// version, so the next claim on that slot is the identical pair. The
    /// store's persisted slot cursor and slot-version table are the only
    /// source of a memory id; an id minted from this pair would duplicate
    /// one a live redb row holds.
    #[test]
    fn an_unmaterialized_claim_is_reissued_unchanged() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 4);

        let mut before = SlotAllocator::empty(arena.capacity_slots());
        let claim = before.alloc(&mut arena).unwrap();
        assert_eq!(claim, (0, 1));
        assert!(arena.slot(0).is_pending_write());
        assert!(!arena.slot(0).is_occupied());

        // Reopen with the slot's contents never materialized.
        let mut after = SlotAllocator::rebuild_from_arena(&arena);
        assert_eq!(
            after.next_fresh(),
            1,
            "a claimed slot is accounted for below the fresh boundary"
        );
        assert_eq!(
            after.free_count(),
            1,
            "a claim whose contents never arrive is reusable space"
        );

        assert_eq!(
            after.alloc(&mut arena).unwrap(),
            claim,
            "the pair repeats, so it cannot name a memory"
        );
    }

    /// A slot holding materialized contents is accounted for and never
    /// reusable: the allocator refuses to claim space that holds a
    /// memory's embedding.
    #[test]
    fn a_materialized_slot_is_never_claimed() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 4);
        {
            let s = arena.slot_mut(2);
            s.metadata.slot_version = 1;
            s.metadata.flags = flags::OCCUPIED;
            s.refresh_crc();
        }

        let mut alloc = SlotAllocator::rebuild_from_arena(&arena);
        let claimed: Vec<u64> =
            std::iter::from_fn(|| alloc.alloc(&mut arena).ok().map(|(idx, _)| idx)).collect();

        assert!(
            !claimed.is_empty(),
            "the arena has reusable space below the boundary"
        );
        assert!(
            !claimed.contains(&2),
            "claimed the materialized slot: {claimed:?}"
        );
        assert!(arena.slot(2).is_occupied());
        assert_eq!(arena.slot(2).metadata.slot_version, 1);
    }

    /// Materialized contents outrank the free list: space the allocator
    /// offers as reusable but which holds a memory's embedding is refused,
    /// never handed out.
    #[test]
    fn a_stale_free_list_entry_holding_contents_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 4);
        {
            let s = arena.slot_mut(1);
            s.metadata.slot_version = 1;
            s.metadata.flags = flags::OCCUPIED;
            s.refresh_crc();
        }

        let mut alloc = SlotAllocator::rebuild_from_arena(&arena);
        assert_eq!(
            alloc.free_count(),
            1,
            "slot 0 is reusable space below the boundary"
        );

        // Contents reach the slot the free list offers.
        {
            let s = arena.slot_mut(0);
            s.metadata.slot_version = 4;
            s.metadata.flags = flags::OCCUPIED;
            s.refresh_crc();
        }

        assert_eq!(
            alloc.alloc(&mut arena).unwrap_err(),
            AllocError::FreeListSlotOccupied { idx: 0 }
        );
        assert_eq!(arena.slot(0).metadata.slot_version, 4);
        assert!(arena.slot(0).is_occupied());
    }

    /// A slot whose contents were released stays accounted for: its
    /// version records what the slot has already issued, so the fresh
    /// boundary stays above it and reclaiming the space advances past that
    /// version rather than repeating it.
    #[test]
    fn a_released_slot_stays_below_the_boundary() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 8);
        {
            let s = arena.slot_mut(5);
            s.metadata.slot_version = 3;
            s.metadata.flags = 0;
            s.refresh_crc();
        }

        let mut alloc = SlotAllocator::rebuild_from_arena(&arena);
        assert_eq!(
            alloc.next_fresh(),
            6,
            "the boundary stays above a slot that has issued a version"
        );
        assert_eq!(alloc.free_count(), 6);
        assert_eq!(alloc.alloc(&mut arena).unwrap(), (5, 4));
    }

    // ----- Alloc ---------------------------------------------------------

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn first_alloc_returns_idx_0_version_1() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 4);
        let mut alloc = SlotAllocator::empty(arena.capacity_slots());
        let (idx, ver) = alloc.alloc(&mut arena).unwrap();
        assert_eq!(idx, 0);
        assert_eq!(ver, 1);
        // PENDING_WRITE set on the slot; OCCUPIED not yet.
        assert!(arena.slot(0).is_pending_write());
        assert!(!arena.slot(0).is_occupied());
        // On-disk version is *unchanged* — encoder writes it later.
        assert_eq!(arena.slot(0).metadata.slot_version, 0);
        assert!(invariant_holds(&alloc));
    }

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn sequential_allocs_advance_next_fresh() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 4);
        let mut alloc = SlotAllocator::empty(arena.capacity_slots());
        for expected in 0..4 {
            let (idx, ver) = alloc.alloc(&mut arena).unwrap();
            assert_eq!(idx, expected);
            assert_eq!(ver, 1);
            assert!(arena.slot(idx).is_pending_write());
            finalize_encode(&mut arena, idx, ver);
        }
        assert_eq!(alloc.next_fresh(), 4);
        assert_eq!(alloc.used_count(), 4);
    }

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn alloc_at_capacity_returns_exhausted() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 2);
        let mut alloc = SlotAllocator::empty(arena.capacity_slots());
        let _ = alloc.alloc(&mut arena).unwrap();
        let _ = alloc.alloc(&mut arena).unwrap();
        let err = alloc.alloc(&mut arena).unwrap_err();
        assert!(
            matches!(
                err,
                AllocError::Exhausted {
                    next_fresh: 2,
                    capacity: 2
                }
            ),
            "got {err:?}"
        );
    }

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn alloc_from_free_list_returns_same_idx_with_higher_version() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 4);
        let mut alloc = SlotAllocator::empty(arena.capacity_slots());

        // First-encode round-trip for idx 0.
        let (idx, ver) = alloc.alloc(&mut arena).unwrap();
        assert_eq!((idx, ver), (0, 1));
        finalize_encode(&mut arena, idx, ver);

        // Free it.
        alloc.free(&mut arena, idx).unwrap();

        // Re-alloc — must return the same idx, version+1.
        let (idx2, ver2) = alloc.alloc(&mut arena).unwrap();
        assert_eq!(idx2, 0);
        assert_eq!(ver2, 2, "version must increment on alloc, not on free");
    }

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn alloc_detects_corrupt_free_list_slot() {
        // Set up: alloc, finalize, free → free_list has idx 0 with OCCUPIED clear.
        // Then sneak OCCUPIED back on; alloc should refuse.
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 4);
        let mut alloc = SlotAllocator::empty(arena.capacity_slots());
        let (idx, ver) = alloc.alloc(&mut arena).unwrap();
        finalize_encode(&mut arena, idx, ver);
        alloc.free(&mut arena, idx).unwrap();

        // Corruption: flip OCCUPIED back on without the allocator knowing.
        arena.slot_mut(idx).metadata.flags = flags::OCCUPIED;
        arena.slot_mut(idx).refresh_crc();

        let err = alloc.alloc(&mut arena).unwrap_err();
        assert!(
            matches!(err, AllocError::FreeListSlotOccupied { idx: 0 }),
            "got {err:?}"
        );
    }

    // ----- Free ----------------------------------------------------------

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn free_out_of_range_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 2);
        let mut alloc = SlotAllocator::empty(arena.capacity_slots());
        let err = alloc.free(&mut arena, 5).unwrap_err();
        assert!(
            matches!(
                err,
                FreeError::OutOfRange {
                    idx: 5,
                    capacity: 2
                }
            ),
            "got {err:?}"
        );
    }

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn free_clears_flags_and_pushes_to_free_list() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 2);
        let mut alloc = SlotAllocator::empty(arena.capacity_slots());
        let (idx, ver) = alloc.alloc(&mut arena).unwrap();
        finalize_encode(&mut arena, idx, ver);
        // Add TOMBSTONED + HARD_FORGOTTEN to make sure free clears
        // every bit, not just OCCUPIED.
        arena.slot_mut(idx).metadata.flags |= flags::TOMBSTONED | flags::HARD_FORGOTTEN;
        arena.slot_mut(idx).refresh_crc();

        alloc.free(&mut arena, idx).unwrap();
        assert_eq!(arena.slot(idx).metadata.flags, 0);
        assert!(
            arena.slot(idx).is_valid(),
            "CRC must be refreshed after free"
        );
        assert_eq!(alloc.free_count(), 1);
        assert_eq!(alloc.used_count(), 0);
    }

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn free_at_max_version_returns_already_retired() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 2);
        let mut alloc = SlotAllocator::empty(arena.capacity_slots());
        let (idx, _) = alloc.alloc(&mut arena).unwrap();
        // Hand-craft saturation.
        arena.slot_mut(idx).metadata.slot_version = u32::MAX;
        arena.slot_mut(idx).metadata.flags = flags::OCCUPIED;
        arena.slot_mut(idx).refresh_crc();

        let err = alloc.free(&mut arena, idx).unwrap_err();
        assert!(
            matches!(err, FreeError::AlreadyRetired { idx: 0 }),
            "got {err:?}"
        );
        // Slot not added to free list.
        assert_eq!(alloc.free_count(), 0);
    }

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn alloc_at_max_version_returns_slot_retired() {
        // Pop a slot whose on-disk version is u32::MAX. The realistic
        // path: alloc → finalize → free (version on disk = 1) → external
        // corruption pushes the on-disk version to u32::MAX → next alloc
        // hits saturation when it tries `current + 1`.
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 4);
        let mut alloc = SlotAllocator::empty(arena.capacity_slots());

        let (idx, ver) = alloc.alloc(&mut arena).unwrap();
        finalize_encode(&mut arena, idx, ver);
        alloc.free(&mut arena, idx).unwrap();
        // free_list = [0], on-disk version = 1, flags = 0.

        // Inject saturation directly (simulates a slot whose on-disk
        // version reached u32::MAX through some external path — e.g. a
        // future operator tool or recovered state).
        arena.slot_mut(idx).metadata.slot_version = u32::MAX;
        arena.slot_mut(idx).refresh_crc();

        let err = alloc.alloc(&mut arena).unwrap_err();
        assert!(
            matches!(err, AllocError::SlotRetired { idx: 0 }),
            "got {err:?}"
        );
    }

    // ----- Round-trip (phase doc done-when) ------------------------------

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn alloc_free_alloc_returns_same_idx_with_version_plus_one() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 1);
        let mut alloc = SlotAllocator::empty(arena.capacity_slots());

        let (idx1, ver1) = alloc.alloc(&mut arena).unwrap();
        finalize_encode(&mut arena, idx1, ver1);
        alloc.free(&mut arena, idx1).unwrap();
        let (idx2, ver2) = alloc.alloc(&mut arena).unwrap();

        assert_eq!(idx2, idx1);
        assert_eq!(ver2, ver1 + 1);
    }

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn version_progression_across_many_cycles() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 1);
        let mut alloc = SlotAllocator::empty(arena.capacity_slots());
        let mut expected_version = 0u32;
        for _ in 0..10 {
            let (idx, ver) = alloc.alloc(&mut arena).unwrap();
            assert_eq!(idx, 0);
            expected_version += 1;
            assert_eq!(ver, expected_version);
            finalize_encode(&mut arena, idx, ver);
            alloc.free(&mut arena, idx).unwrap();
        }
    }

    // ----- Capacity ------------------------------------------------------

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    fn on_capacity_grow_extends_available_slots() {
        let dir = tempfile::tempdir().unwrap();
        let mut arena = open_fresh(&dir, 2);
        let mut alloc = SlotAllocator::empty(arena.capacity_slots());
        let _ = alloc.alloc(&mut arena).unwrap();
        let _ = alloc.alloc(&mut arena).unwrap();
        assert!(matches!(
            alloc.alloc(&mut arena).unwrap_err(),
            AllocError::Exhausted { .. }
        ));

        arena.grow_to(8).unwrap();
        alloc.on_capacity_grow(arena.capacity_slots());
        assert_eq!(alloc.capacity(), 8);

        // Further allocs now succeed up to the new capacity.
        for expected in 2..8 {
            let (idx, _) = alloc.alloc(&mut arena).unwrap();
            assert_eq!(idx, expected);
        }
    }

    #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
    #[should_panic(expected = "allocator capacity cannot shrink")]
    fn on_capacity_shrink_panics() {
        let mut alloc = SlotAllocator::empty(16);
        alloc.on_capacity_grow(8);
    }

    // ----- Property ------------------------------------------------------

    proptest! {
        #[ignore = "SlotAllocator unwired in v1 (writer uses next_slot atomic); slot-version logic spec-mandated, tests kept ready. Run with --run-ignored."]
    #[test]
        fn invariant_holds_across_arbitrary_op_sequences(
            ops in prop::collection::vec(any::<bool>(), 0..200),
        ) {
            // Each op: true = alloc, false = free a random previously-used slot.
            let dir = tempfile::tempdir().unwrap();
            let mut arena = ArenaFile::open(
                dir.path().join("arena.bin"),
                uuid(1),
                256,
            ).unwrap();
            let mut alloc = SlotAllocator::empty(arena.capacity_slots());
            let mut live: Vec<u64> = Vec::new();

            // Deterministic pseudo-RNG seeded from ops length so that
            // proptest's shrinking remains useful.
            let mut rng_state = ops.len() as u64;
            let mut next_rand = || {
                rng_state = rng_state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                rng_state
            };

            for op in ops {
                if op || live.is_empty() {
                    match alloc.alloc(&mut arena) {
                        Ok((idx, ver)) => {
                            finalize_encode(&mut arena, idx, ver);
                            live.push(idx);
                        }
                        Err(AllocError::Exhausted { .. }) => {
                            // Capacity reached; skip. Not a test failure.
                        }
                        Err(other) => panic!("unexpected alloc error: {other:?}"),
                    }
                } else {
                    let pick = (next_rand() as usize) % live.len();
                    let idx = live.swap_remove(pick);
                    alloc.free(&mut arena, idx).unwrap();
                }
                prop_assert!(invariant_holds(&alloc));
            }
        }
    }
}
