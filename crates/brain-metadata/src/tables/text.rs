//! `texts` table: one memory's own text, sealed at rest.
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
//! Which key seals a row is decided by the memory row's subject column. A
//! memory that names a subject is [`MemoryPayload::Subject`], sealed under
//! that subject's data key and reached by that subject's erasure. A memory
//! that names no end user is [`MemoryPayload::Space`], sealed under the
//! space-level payload key, because §3c refuses every candidate attribution
//! for such a write. That is cover rather than erasure: a space purge
//! destroys the space key it is wrapped under and every such payload becomes
//! unreadable with it, but no subject erasure reaches it, so the class sits
//! in **I4**'s not-reached column. Neither variant is plaintext, so a reader
//! has no unsealed form to fall back to.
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
