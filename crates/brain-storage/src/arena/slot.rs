//! Arena slot byte layout.
//!
//! ```text
//! Slot (4160 bytes, 64-byte aligned):
//!    0..4096    vector region   1024 × f32 LE, holds no embedding
//! 4096..4160    metadata        SlotMeta (64 bytes)
//!
//! SlotMeta (64 bytes, offsets within metadata):
//!    0..4       slot_version              u32 LE
//!    4..8       flags                     u32 LE
//!    8..24      embedding_model_fp_short  [u8; 16]
//!   24..32      created_at_unix_nanos     u64 LE
//!   32..40      last_modified_at_unix_ns  u64 LE
//!   40..44      metadata_crc32c           u32 LE
//!   44..64      reserved                  [u8; 20]
//! ```
//!
//! ## The vector region carries no embedding
//!
//! No path writes an embedding into bytes `0..4096`. A WAL record's
//! embedding is sealed and the arena is an mmap inside the snapshot set,
//! so a decrypted copy here would put a plaintext payload in every
//! snapshot of every Active space, and a ciphertext copy in a fixed-width
//! `f32` run would put the same payload there in a shape nothing could
//! read. An embedding's one durable home is the sealed by-id row in the
//! metadata store.
//!
//! Replay materializes slot metadata only: `recovery::write_encoded_slot`
//! and `recovery::write_consolidated_slot` set occupancy, slot version,
//! fingerprint and timestamps, and copy no vector. The one path that
//! writes the region is `ArenaFile::hard_forget_slot`, which zero-fills
//! it. A slot's vector region is therefore whatever the file was created
//! with, which is zero.
//!
//! No reader consumes the region: [`Slot::compute_crc`] hashes its bytes
//! on every write, and nothing else looks at them. The HNSW rebuild
//! enumerates live vectors from the metadata store, and the per-space
//! brute-force lane takes its arena handle as a read-path presence marker
//! and resolves vectors from the same place — `SpaceVectorSource::vector_at`
//! returns `None` rather than a zero vector, which would score against
//! every cue.
//!
//! The region's **width** is load-bearing and must not change. `SLOT_SIZE`
//! is the arena's addressing stride, and an arena file records `vector_dim`
//! and `slot_size` in its header and refuses to open against a mismatch.
//!
//! ## CRC coverage
//!
//! Byte 36 would split the `last_modified_at` u64 (which spans 32..40),
//! so we cover `[0..40]` of the metadata — every field before
//! `metadata_crc32c` itself — plus the 4096 vector bytes. This follows
//! the general "CRC excludes only itself + reserved" pattern used
//! elsewhere (arena header, WAL record footer). The vector region is
//! covered, so `hard_forget_slot`'s zero-fill must refresh the CRC.
//!
//! ## What's *not* in SlotMeta
//!
//! `space_id`, `session_id`, `kind`, `salience`, and `text` live in the
//! metadata store (redb), not the arena. A slot carries occupancy, a slot
//! version, an embedding-model fingerprint, timestamps and the CRC, and
//! nothing else.
//!
//! ## What's *not* enforced here
//!
//! - **Vector finiteness / L2 norm.** There is nothing to enforce: no
//!   path hands the arena an embedding, so the region's bit patterns are
//!   never a reader's concern.
//! - **CRC freshness on read.** The CRC is refreshed on every write and
//!   verified on none. No production path calls [`Slot::is_valid`], so
//!   slot corruption is not detected at read time.

use core::mem::{align_of, offset_of, size_of};

/// Lanes in a slot's vector region, from [`brain_core::VECTOR_DIM`]. The
/// slot stride is derived from it, and an arena file records the resulting
/// `vector_dim` and `slot_size` in its header and refuses to open against a
/// mismatch, so changing it is a stored-format change.
pub const VECTOR_DIM: usize = brain_core::VECTOR_DIM;

/// Width of a slot's vector region in bytes (`VECTOR_DIM * 4`).
pub const VECTOR_BYTES: usize = VECTOR_DIM * size_of::<f32>();

/// Slot metadata size in bytes.
pub const META_BYTES: usize = 64;

/// Total slot size in bytes.
pub const SLOT_SIZE: usize = VECTOR_BYTES + META_BYTES;

/// Slot alignment in bytes (— cache-line aligned).
pub const SLOT_ALIGN: usize = 64;

/// Byte offset of the metadata block within a slot.
pub const META_OFFSET_IN_SLOT: usize = VECTOR_BYTES;

/// End of the CRC-covered region within metadata.
///
/// CRC32C covers metadata bytes `[0..META_CRC_COVERAGE_END]` plus the full
/// vector — every field before `metadata_crc32c` itself, and none of the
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
    /// `TOMBSTONED` by `ArenaFile::hard_forget_slot`, which zero-fills the
    /// slot's vector region. Nothing reads it back outside tests.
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

/// One arena slot. 4160 bytes, 64-byte aligned, `#[repr(C)]`, no implicit
/// padding.
#[repr(C, align(64))]
#[derive(Clone, Copy)]
pub struct Slot {
    /// Carries no embedding — see the module docs. It is part of the slot
    /// because `SLOT_SIZE`, the arena's addressing stride and a header
    /// field every arena file is validated against, is derived from its
    /// width.
    pub vector: [f32; VECTOR_DIM],
    pub metadata: SlotMeta,
}

// SAFETY: Slot is `#[repr(C, align(64))]`, contains only `Pod` fields
// (`[f32; VECTOR_DIM]` and `SlotMeta`), and has no implicit padding (vector is
// 4096 bytes = 512·8, then SlotMeta starts at an 8-aligned offset; total
// 4160 = 65·64 is a multiple of the 64-byte alignment). All bit patterns
// of every field are valid values (f32 admits NaN/Inf/subnormals as
// representable bit patterns).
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
    /// Coverage: vector bytes (4096) + metadata bytes `[0..40]`. Excludes
    /// `metadata_crc32c` itself and the 20-byte `reserved` tail. See module
    /// docs for the rationale.
    #[must_use]
    pub fn compute_crc(&self) -> u32 {
        let bytes: &[u8] = bytemuck::bytes_of(self);
        // First the vector, then the metadata prefix that the CRC covers.
        // We chain via `crc32c_append` so the bytes are hashed contiguously
        // from the hasher's perspective — same result as concatenating into
        // one buffer, but without the allocation.
        let crc_vec = crc32c::crc32c(&bytes[0..VECTOR_BYTES]);
        crc32c::crc32c_append(
            crc_vec,
            &bytes[META_OFFSET_IN_SLOT..META_OFFSET_IN_SLOT + META_CRC_COVERAGE_END],
        )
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
    fn slot_size_is_4160() {
        assert_eq!(size_of::<Slot>(), SLOT_SIZE);
    }

    #[test]
    fn slot_alignment_is_64() {
        assert_eq!(align_of::<Slot>(), SLOT_ALIGN);
    }

    #[test]
    fn metadata_starts_at_byte_4096() {
        assert_eq!(offset_of!(Slot, metadata), VECTOR_BYTES);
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
        // Fill the vector with a recognizable ramp.
        for (i, x) in s.vector.iter_mut().enumerate() {
            *x = (i as f32) * 0.001;
        }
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
    fn vector_corruption_invalidates_crc() {
        let mut s = populated_slot();
        // Flip a bit in vector element 0's f32 representation.
        let bytes = bytemuck::bytes_of_mut(&mut s);
        bytes[0] ^= 0x01;
        assert!(!s.is_valid());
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
        // Reserved spans metadata bytes 44..64 (slot bytes 4140..4160).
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
        // slot_version is at metadata-offset 0 = slot-offset 4096.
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
            // Mutate any of the 24 bytes in slot bytes 4136..4160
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
