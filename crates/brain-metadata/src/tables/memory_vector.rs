//! `memory_vectors` table: one memory's embedding, **sealed**, under the
//! same key the memory's text and its write-artifact bundle are under.
//!
//! ## Why this is a payload and not a byte run
//!
//! This is the full-precision embedding's durable home, and the only one:
//! the single-space brute-force lane resolves a vector *per candidate* from
//! here, consolidation clusters from here, and the post-restart index
//! rebuild reads from here. §14 states the physics that makes it a payload
//! class rather than an index artifact — *a stored embedding reconstructs an
//! approximation of its source text* — so an unsealed embedding of erased
//! text is the erasure leaking through a side door, and §9a names "vector
//! bytes" among the classes a destroyed subject key must reach.
//!
//! The vector therefore goes through the one per-memory payload primitive
//! ([`crate::tables::memory_payload`]): sealed under the row's subject data
//! key when the memory names a subject, under the space-level payload key
//! when it names none, bound to the scope-qualified row id and to the
//! payload class, so a vector does not open as the same memory's text.
//!
//! ## What lives here
//!
//! - [`MEMORY_VECTORS_TABLE`] — `MemoryId` → a [`MemoryPayload`] whose
//!   plaintext is `VECTOR_DIM` little-endian `f32`s, concatenated. The
//!   little-endian run is the *plaintext* shape, not the stored shape: the
//!   encode and decode live in `brain_ops::memory_artifact`, which is the
//!   only crate that knows `VECTOR_DIM`.
//!
//! ## What does NOT live here
//!
//! - **The vector's other homes** — the in-RAM HNSW (search index) and,
//!   post-restart, the mmap'd `vectors.arena` (a recovery image, populated
//!   only by WAL recovery, whose per-vector accessor has no production
//!   caller). This table is the durable by-id lookup the live path resolves
//!   from, and it is the copy a read actually reads.
//! - **Alignment guarantees** — an AEAD open hands back an owned `Vec<u8>`
//!   with no alignment promise, so a reader decodes via `f32::from_le_bytes`
//!   over four-byte chunks rather than a zero-copy cast.

use redb::TableDefinition;

use super::memory_payload::MemoryPayload;

/// The `memory_vectors` table. Key is the `MemoryId`'s 16-byte raw form
/// (`MemoryId::to_be_bytes()`); value is the sealed embedding.
///
/// Materialized at open (`crate::tables::materialize_all_tables`) so the
/// sealed-payload format gate can ask this table whether the store already
/// holds a seal without a `TableDoesNotExist` arm deciding the answer.
pub const MEMORY_VECTORS_TABLE: TableDefinition<'static, [u8; 16], MemoryPayload> =
    TableDefinition::new("memory_vectors");
