//! # brain-storage
//!
//! The durable storage layer: memory-mapped slot arenas and a write-ahead
//! log (WAL).
//!
//! - **Arena**: one `vectors.arena` per space (§2), 64-byte metadata-only
//!   slots, 64-byte aligned, behind a 4096-byte header. Per-slot CRC32C,
//!   refreshed on every write and never verified on read. A space's arena is
//!   populated by WAL replay — the live write path keeps a memory's vector in
//!   the space's row store — and a hard FORGET is the one live arena write:
//!   it stamps the slot. Slot numbers come from each space's own cursor in
//!   its row store, so two spaces use the same slot numbers independently.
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
pub mod namespace_catalog;
pub mod recovery;
pub mod reflink;
pub mod wal;

pub use layout::{
    ensure_dirs, ensure_namespace_dirs, wal_segment_stats, NamespacePaths, ShardPaths, SpaceOrd,
    SpacePaths, NAMESPACE_CATALOG_FILE, NS_DIR, NS_META_FILE, ROWS_DB_FILE,
};
pub use namespace_catalog::{
    load_catalog, write_catalog, NamespaceCatalogEntry, NamespaceCatalogError,
};
pub use reflink::reflink_or_copy;

/// Slot size in bytes: one vector at the width this build addresses,
/// followed by the slot's metadata block.
pub const SLOT_SIZE_BYTES: usize = arena::slot::SLOT_SIZE;

/// Default WAL segment size (256 MiB).
pub const WAL_SEGMENT_SIZE_BYTES: usize = 256 * 1024 * 1024;

#[cfg(test)]
mod tests {
    use super::*;

    /// The reported slot size is the layout the arena actually writes, and is
    /// the stride an on-disk arena file is laid out at.
    #[test]
    fn reported_slot_size_is_the_arena_layout() {
        assert_eq!(SLOT_SIZE_BYTES, crate::arena::slot::SLOT_SIZE);
        assert_eq!(SLOT_SIZE_BYTES, 64);
    }
}
