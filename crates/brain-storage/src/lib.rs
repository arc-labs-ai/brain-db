//! # brain-storage
//!
//! The durable storage layer: a memory-mapped vector arena and a
//! write-ahead log (WAL).
//!
//! - **Arena**: 1600-byte slots (1536 vector + 64 metadata), 64-byte
//!   aligned, behind a 4096-byte header. Per-slot CRC32C, refreshed on
//!   every write and never verified on read. The arena is populated only
//!   by WAL recovery — the live write path keeps a memory's vector in the
//!   metadata store — and is read once per restart to rebuild the index.
//!   A hard FORGET is the one live arena write: it zeroes the slot.
//!   The allocator keeps a per-shard free list and bumps a slot's version
//!   at allocation, not at free.
//! - **WAL**: per-shard, 256 MiB segments over `glommio::io::BufferedFile`
//!   (io_uring, buffered — not `O_DIRECT`), group commit via `write_at` +
//!   `fdatasync`. Records carry CRC32C and an LSN.
//!
//! This crate is the only place in the workspace allowed to use `unsafe`,
//! and only for memory-mapping operations.
//!
//! # Platform
//!
//! This crate targets Linux exclusively. The runtime relies on
//! `mmap`/`mremap`, `fallocate`, `FICLONE`, and `io_uring` — none of
//! which have a sane cross-platform substitute. Building on
//! macOS, Windows, or BSD intentionally fails at compile time so the
//! breakage is loud, not a silent fallback.
//!
//! See `README.md` → "Development environment" for the dev container.

#![allow(
    clippy::module_name_repetitions,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
// `unsafe` allowed only here — needed for mmap. Keep its blast radius minimal.

#[cfg(not(target_os = "linux"))]
compile_error!(
    "brain-storage requires Linux (mmap/mremap, O_DIRECT, pwritev2(RWF_DSYNC), io_uring). \
     Build inside the dev container — see README.md \"Development environment\"."
);

#[cfg(not(target_endian = "little"))]
compile_error!(
    "brain-storage requires a little-endian target. Storage on disk is LE \
; we rely on native-order memory access through \
     bytemuck::Pod, which would silently produce wrong files on a BE host."
);

pub mod arena;
pub mod layout;
pub mod recovery;
pub mod reflink;
pub mod wal;

pub use layout::{ensure_dirs, wal_segment_stats, ShardPaths};
pub use reflink::reflink_or_copy;

/// Slot size in bytes.
pub const SLOT_SIZE_BYTES: usize = 1600;

/// Default WAL segment size (256 MiB).
pub const WAL_SEGMENT_SIZE_BYTES: usize = 256 * 1024 * 1024;

#[cfg(test)]
mod tests {
    use super::*;

    /// The reported slot size is the layout the arena actually writes.
    #[test]
    fn reported_slot_size_is_the_arena_layout() {
        assert_eq!(SLOT_SIZE_BYTES, crate::arena::slot::SLOT_SIZE);
    }
}
