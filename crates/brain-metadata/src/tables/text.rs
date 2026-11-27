//! `texts` table: one memory's own text, sealed beneath the subject's
//! data key.
//!
//! ## What lives here
//!
//! - [`TEXTS_TABLE`] — `MemoryId` → [`MemoryPayload`].
//!
//! The value is a sealed payload, never raw UTF-8. §9a names memory text
//! among the classes a destroyed subject data key must reach, so the bytes at
//! rest are ciphertext bound to the scope-qualified row id and the class
//! `brain:memory-text:v1`. The only way in or out is
//! [`crate::tables::memory_payload`]: a caller holds a key source or it reads
//! nothing.
//!
//! An unattributed memory's text is [`MemoryPayload::Unattributed`] —
//! plaintext, because §3c leaves no erasable key for a write that names no
//! end user, and that class is registered in **I4** rather than hidden. Which
//! variant a row may hold is decided by the memory row's subject column, so
//! there is no fallback to read a sealed row as plaintext.
//!
//! ## What does NOT live here
//!
//! - **UTF-8 validation** — wire layer.
//! - **`max_text_bytes` size limit** — wire layer.
//! - **Immutability enforcement** — application-level
//!   invariant; ENCODE is the only insert path and writes each
//!   MemoryId once.
//! - **Hard-forget secure-erase** — the zero-then-delete
//!   pattern needs `FALLOC_FL_PUNCH_HOLE` on the redb file to actually
//!   evict pages, which is below redb's API. Maintenance-worker
//!   territory. A subject erasure does not need it: the key is gone.
//! - **Same-transaction coupling with `memories`** —
//!   composed inside `MetadataDb`, which opens both tables inside one
//!   `begin_write()`.
//! - **Compression** — out of scope.

use redb::TableDefinition;

use super::memory_payload::MemoryPayload;

/// The `texts` table. Key is the `MemoryId`'s 16-byte raw form
/// (`MemoryId::to_be_bytes()`); value is the memory's text as a sealed
/// payload.
///
/// Read and written only through [`crate::tables::memory_payload`], which is
/// what makes the seal an invariant of the table rather than a convention a
/// later caller can skip.
pub const TEXTS_TABLE: TableDefinition<'static, [u8; 16], MemoryPayload> =
    TableDefinition::new("texts");
