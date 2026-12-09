//! # brain-storage
//!
//! The durable storage layer: a memory-mapped vector arena and a
//! write-ahead log (WAL).
//!
//! - **Arena**: 64-byte metadata-only slots, 64-byte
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
pub mod frames;
mod io_metrics;
pub mod layout;
pub mod namespace_catalog;
pub mod recovery;
pub mod reflink;
mod space_catalog;
mod space_generation_io;
mod space_stage;
pub mod wal;

pub use io_metrics::{
    record_commit, record_read, record_sync, record_write, snapshot as io_metrics_snapshot,
    timed_commit, timed_sync, CommitClass, DiskClass, IoDurationSnapshot, IoMetricsSnapshot,
    COMMIT_CLASS_LABELS, DISK_CLASS_LABELS, DISK_DIRECTION_LABELS, IO_DURATION_BUCKETS_MS,
};
pub use layout::{
    ensure_dirs, ensure_namespace_dirs_at, wal_segment_stats, NamespacePaths, ShardPaths,
    SpaceGenerationPaths, SpaceIdentity, SpaceLayoutError, NAMESPACE_CATALOG_FILE, NS_DIR,
};
pub use namespace_catalog::{
    load_catalog, NamespaceCatalog, NamespaceCatalogEntry, NamespaceCatalogError, NamespaceUuid,
};
pub use reflink::reflink_or_copy;
pub use space_catalog::{SpaceCatalogError, SpacePublication, SpacePublicationRecord};
pub use space_generation_io::{
    publish_space_generation, remove_retired_generation, GenerationFileIdentity, GenerationIoError,
    GenerationPublication, PinnedSpaceGeneration, RemovedGeneration,
};
pub use space_stage::{NewSpaceRecords, NewSpaceStage, SpaceStage};

/// Slot size in bytes: one vector at the width this build addresses,
/// followed by the slot's metadata block.
pub const SLOT_SIZE_BYTES: usize = arena::slot::SLOT_SIZE;

/// Default WAL segment size (256 MiB).
///
/// The rollover threshold: a segment at or past this is full and the next
/// append opens a new one. It is not what a new segment reserves on disk —
/// see [`WAL_SEGMENT_PREALLOCATE_BYTES`].
pub const WAL_SEGMENT_SIZE_BYTES: usize = 256 * 1024 * 1024;

/// Blocks a new WAL segment reserves on disk up front (4 MiB).
///
/// A shard holding a few megabytes of records occupies a few megabytes,
/// whatever the rollover threshold is: reserving the whole threshold charges
/// every store for records it has not written, and charges a shard holding
/// none of a tenant's data the same as the shard holding all of it. Later
/// appends past this reservation extend the file's extents as they go, which
/// is the same path a filesystem that cannot pre-allocate at all already
/// takes.
pub const WAL_SEGMENT_PREALLOCATE_BYTES: usize = 4 * 1024 * 1024;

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
