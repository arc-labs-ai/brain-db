//! Metadata-only arena slots: one 64-byte cache line per slot.
//!
//! Embeddings remain sealed in redb during live writes and replay; the arena
//! is part of the snapshot set and has no vector or payload region.
//!
//! ```text
//!  0..4   slot_version              u32 LE
//!  4..8   flags                     u32 LE
//!  8..24  embedding_model_fp_short  [u8; 16]
//! 24..32  created_at_unix_nanos     u64 LE
//! 32..40  last_modified_at_unix_ns  u64 LE
//! 40..44  metadata_crc32c           u32 LE
//! 44..64  reserved                  [u8; 20]
//! ```
//!
//! CRC32C covers bytes 0..40, excluding itself and reserved bytes.
//! Production reads currently do not verify the slot CRC.

use core::mem::{align_of, offset_of, size_of};

/// Embedding dimension asserted by the arena header, independent of slot width.
pub const VECTOR_DIM: usize = brain_core::VECTOR_DIM;

/// Slot metadata size in bytes.
pub const META_BYTES: usize = 64;

/// Total slot size in bytes.
pub const SLOT_SIZE: usize = META_BYTES;

/// Slot alignment in bytes (— cache-line aligned).
pub const SLOT_ALIGN: usize = 64;

/// Byte offset of the metadata block within a slot.
pub const META_OFFSET_IN_SLOT: usize = 0;

/// End of the CRC-covered region within metadata.
///
/// CRC32C covers metadata bytes `[0..META_CRC_COVERAGE_END]` — every
/// field before `metadata_crc32c` itself, and none of the
/// reserved tail.
pub const META_CRC_COVERAGE_END: usize = 40;

/// Bit-flag definitions for `SlotMeta::flags`.
pub mod flags {
    /// Slot occupies a memory (1 = occupied, 0 = free).
    pub const OCCUPIED: u32 = 1 << 0;
    /// Memory has been forgotten and is awaiting reclamation.
    pub const TOMBSTONED: u32 = 1 << 1;
    /// Write is in progress (transient).
    pub const PENDING_WRITE: u32 = 1 << 2;
    /// A hard forget has run against this slot. Set together with
    /// `TOMBSTONED` by `ArenaFile::hard_forget_slot`. Payload deletion happens
    /// in the sealed row store; the arena carries only this marker.
    pub const HARD_FORGOTTEN: u32 = 1 << 3;

    /// Mask of bits that v1 leaves reserved (must be zero on write,
    /// ignored on read).
    pub const RESERVED_MASK: u32 = !(OCCUPIED | TOMBSTONED | PENDING_WRITE | HARD_FORGOTTEN);
}

/// Per-slot metadata. 64 bytes, `#[repr(C)]`, no implicit padding.
///
/// All multi-byte scalars are little-endian on disk; we rely on native-order
/// memory access (the crate is gated to LE Linux at the lib root).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotMeta {
    pub slot_version: u32,
    pub flags: u32,
    pub embedding_model_fp_short: [u8; 16],
    pub created_at_unix_nanos: u64,
    pub last_modified_at_unix_nanos: u64,
    pub metadata_crc32c: u32,
    pub reserved: [u8; 20],
}

// SAFETY: SlotMeta is `#[repr(C)]`, contains only `Pod` fields (integers and
// byte arrays), and has no implicit padding (verified by the static_assert!
// of `size_of` below). All bit patterns of every field are valid values.
unsafe impl bytemuck::Zeroable for SlotMeta {}
unsafe impl bytemuck::Pod for SlotMeta {}

/// One metadata-only slot, exactly 64 bytes and 64-byte aligned.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Slot {
    pub metadata: SlotMeta,
}

// SAFETY: SlotMeta is Pod, has size 64, and fills the entire aligned Slot
// without implicit padding. Every field admits all bit patterns.
unsafe impl bytemuck::Zeroable for Slot {}
unsafe impl bytemuck::Pod for Slot {}

// Compile-time invariants.
const _: () = {
    assert!(size_of::<SlotMeta>() == META_BYTES);
    assert!(align_of::<SlotMeta>() == 8);
    assert!(size_of::<Slot>() == SLOT_SIZE);
    assert!(align_of::<Slot>() == SLOT_ALIGN);
    assert!(offset_of!(Slot, metadata) == META_OFFSET_IN_SLOT);
    assert!(offset_of!(SlotMeta, metadata_crc32c) == META_CRC_COVERAGE_END);
};

impl Slot {
    /// All-zero slot. Equivalent to `bytemuck::Zeroable::zeroed()`; provided
    /// as an inherent method for ergonomics.
    #[must_use]
    pub fn zeroed() -> Self {
        bytemuck::Zeroable::zeroed()
    }

    #[must_use]
    pub fn is_occupied(&self) -> bool {
        self.metadata.flags & flags::OCCUPIED != 0
    }

    #[must_use]
    pub fn is_tombstoned(&self) -> bool {
        self.metadata.flags & flags::TOMBSTONED != 0
    }

    #[must_use]
    pub fn is_pending_write(&self) -> bool {
        self.metadata.flags & flags::PENDING_WRITE != 0
    }

    #[must_use]
    pub fn is_hard_forgotten(&self) -> bool {
        self.metadata.flags & flags::HARD_FORGOTTEN != 0
    }

    /// Set or clear a single flag bit (or a combination via `|`).
    pub fn set_flag(&mut self, mask: u32, on: bool) {
        if on {
            self.metadata.flags |= mask;
        } else {
            self.metadata.flags &= !mask;
        }
    }

    /// Compute the CRC32C of this slot's covered region.
    ///
    /// Coverage: metadata bytes `[0..40]`, excluding the CRC and reserved tail.
    #[must_use]
    pub fn compute_crc(&self) -> u32 {
        crc32c::crc32c(&bytemuck::bytes_of(self)[..META_CRC_COVERAGE_END])
    }

    /// Recompute and store `metadata.metadata_crc32c`. Call after every
    /// write that mutates a CRC-covered field.
    pub fn refresh_crc(&mut self) {
        self.metadata.metadata_crc32c = self.compute_crc();
    }

    /// Check whether the stored CRC matches the computed one. `true` for a
    /// freshly-`refresh_crc`'d slot; `false` if any covered byte was
    /// mutated without refreshing.
    ///
    /// No production call site. The arena's production readers are the
    /// allocator's free-list rebuild and its alloc-time re-verification,
    /// which read `flags` and `slot_version` without verifying the CRC, so
    /// a corrupt slot is served, not rejected. Only tests call this.
    #[must_use]
    pub fn is_valid(&self) -> bool {
        self.metadata.metadata_crc32c == self.compute_crc()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    // ----- Layout invariants -----------------------------------------------

    #[test]
    fn meta_size_is_64() {
        assert_eq!(size_of::<SlotMeta>(), META_BYTES);
    }

    #[test]
    fn slot_fits_one_cache_line() {
        assert_eq!(size_of::<Slot>(), SLOT_SIZE);
    }

    #[test]
    fn slot_alignment_is_64() {
        assert_eq!(align_of::<Slot>(), SLOT_ALIGN);
    }

    #[test]
    fn metadata_starts_at_byte_zero() {
        assert_eq!(offset_of!(Slot, metadata), 0);
    }

    #[test]
    fn metadata_crc_field_at_offset_40() {
        assert_eq!(offset_of!(SlotMeta, metadata_crc32c), META_CRC_COVERAGE_END);
    }

    #[test]
    fn reserved_mask_covers_high_bits() {
        // Bits 0..=3 are defined; bits 4..=31 are reserved.
        assert_eq!(flags::RESERVED_MASK & 0xFu32, 0);
        assert_eq!(flags::RESERVED_MASK | 0xFu32, u32::MAX);
    }

    // ----- CRC behavior ----------------------------------------------------

    fn populated_slot() -> Slot {
        let mut s = Slot::zeroed();
        s.metadata.slot_version = 7;
        s.metadata.flags = flags::OCCUPIED;
        s.metadata.embedding_model_fp_short = [0xAA; 16];
        s.metadata.created_at_unix_nanos = 1_700_000_000_000_000_000;
        s.metadata.last_modified_at_unix_nanos = 1_700_000_000_000_000_001;
        s.refresh_crc();
        s
    }

    #[test]
    fn round_trip_is_valid() {
        let s = populated_slot();
        assert!(s.is_valid());
    }

    #[test]
    fn metadata_corruption_in_covered_range_invalidates() {
        let mut s = populated_slot();
        // Flip the low byte of slot_version (covered by CRC).
        let bytes = bytemuck::bytes_of_mut(&mut s);
        bytes[META_OFFSET_IN_SLOT] ^= 0x01;
        assert!(!s.is_valid());
    }

    #[test]
    fn metadata_corruption_in_reserved_does_not_invalidate() {
        let mut s = populated_slot();
        // Reserved spans metadata bytes 44..64 (slot bytes 44..64).
        let bytes = bytemuck::bytes_of_mut(&mut s);
        bytes[META_OFFSET_IN_SLOT + 50] ^= 0xFF;
        bytes[SLOT_SIZE - 1] ^= 0xFF;
        assert!(s.is_valid(), "CRC must exclude reserved bytes");
    }

    #[test]
    fn crc_excludes_itself() {
        // Mutating metadata_crc32c must not change `compute_crc`'s output.
        let s = populated_slot();
        let crc_before = s.compute_crc();
        let mut s2 = s;
        s2.metadata.metadata_crc32c = !s.metadata.metadata_crc32c;
        let crc_after = s2.compute_crc();
        assert_eq!(crc_before, crc_after);
    }

    // ----- Flag accessors --------------------------------------------------

    #[test]
    fn zeroed_slot_has_no_flags_set() {
        let s = Slot::zeroed();
        assert!(!s.is_occupied());
        assert!(!s.is_tombstoned());
        assert!(!s.is_pending_write());
        assert!(!s.is_hard_forgotten());
    }

    #[test]
    fn set_flag_sets_only_target_bit() {
        let mut s = Slot::zeroed();
        s.set_flag(flags::OCCUPIED, true);
        assert!(s.is_occupied());
        assert!(!s.is_tombstoned());
        assert!(!s.is_pending_write());
        assert!(!s.is_hard_forgotten());
        assert_eq!(s.metadata.flags, flags::OCCUPIED);
    }

    #[test]
    fn set_flag_off_is_idempotent() {
        let mut s = Slot::zeroed();
        s.set_flag(flags::TOMBSTONED, true);
        s.set_flag(flags::TOMBSTONED, false);
        s.set_flag(flags::TOMBSTONED, false);
        assert!(!s.is_tombstoned());
        assert_eq!(s.metadata.flags, 0);
    }

    #[test]
    fn occupied_and_tombstoned_coexist() {
        // 2: "bit 0 = 1, bit 1 = 1" is the active-but-tombstoned state.
        let mut s = Slot::zeroed();
        s.set_flag(flags::OCCUPIED | flags::TOMBSTONED, true);
        assert!(s.is_occupied());
        assert!(s.is_tombstoned());
    }

    // ----- Endianness sanity ----------------------------------------------

    #[test]
    fn slot_version_is_stored_little_endian() {
        let mut s = Slot::zeroed();
        s.metadata.slot_version = 0x0102_0304;
        let bytes = bytemuck::bytes_of(&s);
        // slot_version is at metadata-offset 0 = slot-offset 0.
        assert_eq!(
            &bytes[META_OFFSET_IN_SLOT..META_OFFSET_IN_SLOT + 4],
            &[0x04, 0x03, 0x02, 0x01],
            "must be stored little-endian",
        );
    }

    // ----- Property test: CRC stability under uncovered-region mutation ---

    // proptest's failure-persistence loader calls `std::env::current_dir`,
    // which miri's default isolation mode disallows. Gate the proptest
    // block (the rest of this module's tests are pure-data and run under
    // miri).
    #[cfg(not(miri))]
    proptest! {
        #[test]
        fn crc_invariant_under_uncovered_mutations(
            // Mutate any of the 24 bytes in slot bytes 40..64
            // (metadata_crc32c + reserved). `compute_crc` must not change.
            crc_field in any::<u32>(),
            reserved in any::<[u8; 20]>(),
        ) {
            let s = populated_slot();
            let crc_baseline = s.compute_crc();

            let mut s2 = s;
            s2.metadata.metadata_crc32c = crc_field;
            s2.metadata.reserved = reserved;
            prop_assert_eq!(s2.compute_crc(), crc_baseline);
        }
    }
}
