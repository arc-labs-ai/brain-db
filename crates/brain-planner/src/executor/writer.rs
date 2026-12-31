//! Per-shard write surface: a channel-fed writer task that batches
//! encodes, group-commits to the WAL, and acks via a return channel.
//! This module ships only the **trait** — the real writer lands with
//! the workers and server.
//!
//! Tests use a `FakeWriterHandle` that drives the test `MetadataDb` and
//! `SharedHnsw` synchronously without WAL — enough to exercise the
//! interface but not the durability story.

use std::future::Future;
use std::pin::Pin;

use brain_core::{EdgeKind, MemoryId, MemoryKind, RequestId, SessionId};
use brain_protocol::envelope::request::ForgetMode;
use thiserror::Error;

/// Per-shard write surface.
///
/// Object-safe via `Pin<Box<dyn Future>>` — `Rc<dyn WriterHandle>`
/// is what the per-shard executor holds. Bare `async fn` in traits in
/// Rust 1.95 can't yet be used through `dyn`, so we hand-roll the return
/// type.
///
/// **`!Send + !Sync`.** Single-writer-per-shard is enforced by living
/// on one Glommio executor — no cross-thread sharing — so `Send + Sync` on
/// the trait would be misleading + over-constraining for concrete impls.
pub trait WriterHandle {
    /// Reserve a fresh `MemoryId` for its owning tenant and arena slot.
    /// The caller must pass the namespace that owns the memory because the
    /// tenant is part of the identifier and cannot be corrected later.
    fn reserve_memory_id<'a>(
        &'a self,
        namespace: brain_core::NamespaceId,
    ) -> Pin<Box<dyn Future<Output = Result<MemoryId, WriterError>> + 'a>>;

    /// Space the writer stamps on every memory it creates. Surfaced
    /// to handlers so the wire response can echo the bound space
    /// without threading it through the request. Default is `nil`
    /// (`SpaceId::default`) for impls that don't bind an space.
    fn space_id(&self) -> brain_core::SpaceId {
        brain_core::SpaceId::default()
    }

    /// Push `(memory_id, text)` onto the per-shard ExtractorWorker
    /// channel for out-of-band re-extraction. Returns `true` iff the
    /// enqueue landed (writer has a wired extractor channel and the
    /// queue accepted the payload), `false` otherwise.
    ///
    /// Used by the admin `EXTRACT_BACKFILL` op — operators replay
    /// existing memories through the three-tier extractor pipeline
    /// after enabling the worker or uploading a new schema. The
    /// default implementation drops on the floor so test fakes and
    /// writers without an extractor channel wired keep working
    /// without overriding.
    fn enqueue_for_extraction(&self, _memory_id: MemoryId, _text: &str) -> bool {
        false
    }

    /// Downcast hook for the unified write path. Handlers that want
    /// to call the concrete `RealWriterHandle::submit` (which takes
    /// the brain-ops `Write` value type that brain-planner cannot
    /// import without a dep cycle) do so via
    /// `ctx.executor.writer.as_any().downcast_ref::<RealWriterHandle>()`.
    ///
    /// Default implementation is a no-op (`&()`) — sufficient for
    /// test fakes that don't exercise the unified path. The real
    /// production impl returns `self`.
    fn as_any(&self) -> &dyn std::any::Any {
        &()
    }
}

/// Encode operation payload submitted to the writer. Carries
/// everything the writer needs to:
///
/// 1. Look up idempotency by `request_id`.
/// 2. Allocate a slot, append a WAL record, fsync.
/// 3. Write vector to arena, metadata row to redb, vector to HNSW
/// 4. Insert edge rows.
/// 5. Cache the response in the idempotency table (same write txn).
#[derive(Debug, Clone)]
pub struct EncodeOp {
    pub request_id: RequestId,
    pub session_id: SessionId,
    pub kind: MemoryKind,
    pub text: String,
    pub vector: [f32; brain_embed::VECTOR_DIM],
    pub salience_initial: f32,
    /// Embedding-model fingerprint stamped on the stored row. Wired
    /// from the live dispatcher later; for now the executor passes
    /// `Dispatcher::fingerprint()` through.
    pub fingerprint: [u8; 16],
    pub edges: Vec<EncodeOpEdge>,
    /// The write-time lookup decision, `false` for an `allow_duplicates`
    /// write. When `true`, the writer consults the per-shard
    /// `fingerprints` index within the caller's space and creator and, on
    /// a hit, returns the newest existing `MemoryId` for that text without
    /// allocating a new slot. It never decides whether the fingerprint is
    /// stored.
    pub deduplicate: bool,
    /// BLAKE3 over the canonical UTF-8 text, computed by the executor for
    /// every encode. The stored memory enters the fingerprint index under
    /// it whether or not the lookup ran.
    pub content_hash: [u8; 32],
    /// **The caller's authenticated space.** Stamped by the
    /// dispatcher from `ConnPhase::Established.space` — not from
    /// the wire request. Used by the writer to populate the
    /// memory row, the WAL payload, and the published event so the
    /// subscribe `spaces` filter can isolate per-tenant on a
    /// shared shard. Defaults to `SpaceId::default()` in tests
    /// that bypass the dispatcher.
    pub space_id: brain_core::SpaceId,
}

#[derive(Debug, Clone, Copy)]
pub struct EncodeOpEdge {
    pub target: MemoryId,
    pub kind: EdgeKind,
    pub weight: f32,
}

/// Per-edge outcome: edges with missing targets are
/// rejected; the encode proceeds without them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeOutcome {
    Inserted,
    TargetMissing,
}

/// A write refused by a domain rule. Details are safe to return to callers
/// and must omit key IDs.
#[derive(Debug, Error)]
pub enum WriteRefusal {
    /// The requested merge or unmerge conflicts with entity merge state.
    #[error("{0}")]
    EntityMergeConflict(String),
    /// The entity's type does not satisfy the operation.
    #[error("{0}")]
    EntityTypeMismatch(String),
    /// An entity of the same type already holds the name.
    #[error("{0}")]
    NameTaken(String),
    /// The statement object does not satisfy the predicate's object type.
    #[error("{0}")]
    StatementObjectTypeMismatch(String),
    /// The statement contradicts an existing assertion.
    #[error("{0}")]
    StatementContradictsExisting(String),
    /// The requested change is incompatible with committed state.
    #[error("{0}")]
    StateConflict(String),
}

#[derive(Debug, Error)]
pub enum WriterError {
    /// The write referenced a row that does not exist. `what` names the
    /// kind of row — `"memory"`, `"entity"`, `"subject entity"`,
    /// `"statement"`, `"predicate"` — and the wire layer routes on it to
    /// pick the precise not-found error code.
    #[error("{what} not found: {detail}")]
    NotFound { what: &'static str, detail: String },
    /// The request ID was already used with a different request hash.
    #[error("conflict: {0}")]
    Conflict(String),
    /// The write was rejected by a domain rule.
    #[error(transparent)]
    Refused(WriteRefusal),
    /// The write asks for something the engine refuses on its own terms: a
    /// relation type the active schema does not declare, an endpoint whose
    /// entity type the relation type forbids, or a supersede whose type or
    /// endpoints do not match the row it replaces. The caller fixes it by
    /// changing the request; the identical bytes are refused every time, so
    /// the wire layer must mark it non-retryable rather than as a fault of
    /// ours.
    #[error("invalid request: {0}")]
    InvalidRequest(String),
    /// The write's deadline passed before its space's publication turn
    /// came; nothing was logged.
    #[error("overloaded: the space's write order cannot meet the write's deadline")]
    PublicationTurnDeadline,
    #[error("memory index pending capacity: requested {requested}, available {available}")]
    PendingIndexFull { requested: usize, available: usize },
    #[error(transparent)]
    StoreAdmission(brain_metadata::db::StoreAdmission),
    #[error("namespace metadata store could not be opened")]
    MetadataOpen(#[source] Box<brain_metadata::MetadataDbError>),
    #[error("writer internal error: {0}")]
    Internal(String),
    #[error("metadata transaction could not be committed")]
    MetadataCommit(#[source] redb::CommitError),
    #[error("write idempotency state could not be read")]
    IdempotencyLookup(#[source] Box<dyn std::error::Error + Send + Sync>),
    #[error("namespace metadata storage requires an operator to reopen the database")]
    MetadataReopenRequired(#[source] brain_metadata::db::MetadataReopenCause),
    /// The shard's write-ahead log is in its terminal broken state: a
    /// durability failure has latched for the life of the process, so this
    /// write and every later one fails until an operator restarts the shard.
    /// Separate from `Internal` because the wire marks this one non-retryable.
    /// `detail` carries the underlying failure for the server log and is
    /// deliberately kept out of the `Display` the client sees.
    #[error("shard storage is terminally faulted: this shard's write-ahead log can no longer be written, so every write will fail until an operator restarts the shard process; retrying will not help")]
    StorageFaulted { detail: String },
}

/// Forget operation payload.
#[derive(Debug, Clone, Copy)]
pub struct ForgetOp {
    pub request_id: RequestId,
    pub memory_id: MemoryId,
    pub mode: ForgetMode,
    /// Caller's authenticated space (see [`EncodeOp::space_id`]).
    pub space_id: brain_core::SpaceId,
}

/// Per-memory outcome's per-memory error tolerance:
/// missing / already-tombstoned memories aren't errors — they're
/// reported and life goes on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ForgetOutcome {
    /// The memory was active; we set the tombstone.
    Tombstoned,
    /// The memory was already tombstoned by an earlier FORGET. No-op.
    AlreadyTombstoned,
    /// The memory_id has no live row in metadata
    /// logs and returns this; not an error.
    MemoryNotFound,
}

/// LINK operation payload.
#[derive(Debug, Clone, Copy)]
pub struct LinkOp {
    pub request_id: RequestId,
    pub source: MemoryId,
    pub target: MemoryId,
    pub kind: EdgeKind,
    /// `[0, 1]` for most kinds; `[-1, 1]` for `Contradicts`.
    pub weight: f32,
    /// Caller's authenticated space (see [`EncodeOp::space_id`]).
    pub space_id: brain_core::SpaceId,
}

/// UNLINK operation payload.
#[derive(Debug, Clone, Copy)]
pub struct UnlinkOp {
    pub request_id: RequestId,
    pub source: MemoryId,
    pub target: MemoryId,
    pub kind: EdgeKind,
    /// Caller's authenticated space (see [`EncodeOp::space_id`]).
    pub space_id: brain_core::SpaceId,
}
