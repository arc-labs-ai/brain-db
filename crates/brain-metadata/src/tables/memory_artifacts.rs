//! `memory_artifacts` table — the durable per-memory write-artifact bundle,
//! sealed beneath the subject's data key.
//!
//! When a memory is written, the concrete outputs of each write stage — the
//! persisted metadata row, the write-time HyPE questions, the analyzed
//! keyword terms, and the extracted knowledge graph — are captured and stored
//! here so **any** memory can be inspected later (the `MEMORY_INSPECT` op),
//! not only in the transient ENCODE trace. This is the only place the HyPE
//! question *text* and the analyzed keyword terms are persisted (elsewhere
//! only their embeddings survive).
//!
//! ## Why it is sealed, and sealed with the text
//!
//! The bundle holds, for one memory: the **analyzed term list** for its text
//! and for every statement extracted from it — the tokens the lexical index
//! matches on — the only persisted copy of the aid question text, and node
//! display names, which for an entity node *are* the entity name §9a counts
//! as sealed and for a literal node are the statement object value.
//!
//! So sealing memory text without sealing this row would be cosmetic: the
//! analyzed tokens of that same text would sit beside it in the clear, in the
//! same file, inside **I2**'s snapshot set. The two land together.
//!
//! The embedding itself is **not** here: it lives once, in
//! [`memory_vectors`](super::memory_vector), as a flat byte run. A copy in
//! this bundle would put a 1024-float JSON array on the write path for a
//! reader that is better served by a point lookup. The bundle uses
//! `brain_protocol::EncodeStageArtifact` as its serialized shape.
//!
//! ## Key
//!
//! `MemoryId.to_be_bytes()` (16 bytes) — one row per memory. A FORGET cascade
//! deletes the row by this exact key when the memory is hard-forgotten.
//!
//! ## Value
//!
//! The bundle serialized as JSON text, then sealed: a
//! [`MemoryPayload`] bound to the scope-qualified row id and the class
//! `brain:memory-artifacts:v1`, so it does not open as the same memory's
//! text. Read and written only through [`crate::tables::memory_payload`].
//!
//! ## Population — incremental
//!
//! The row fills in over the write's own sync→async timeline: the synchronous
//! phases write the record + analyzed terms at persist; the async workers
//! (extractor, HyPE) read-merge-write their outputs as they settle. A reader
//! inspecting a just-written memory therefore sees it filling in, matching the
//! real pipeline. Each merge re-seals the whole bundle, because a partial
//! rewrite of a ciphertext is not a thing.

use redb::TableDefinition;

use super::memory_payload::MemoryPayload;

/// `MemoryId.to_be_bytes()` (16 bytes) → the memory's write-artifact bundle,
/// serialized as JSON text and sealed. See the module docs for the shape and
/// lifecycle.
pub const MEMORY_ARTIFACTS_TABLE: TableDefinition<'static, [u8; 16], MemoryPayload> =
    TableDefinition::new("memory_artifacts");
