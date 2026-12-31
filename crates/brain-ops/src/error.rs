//! error taxonomy.
//!
//! `OpError` is brain-ops's runtime error type. Every variant maps to a
//! stable wire `ErrorCode` through `error_code()`, and that mapping is the
//! single classification this crate owns. Retryability is not decided
//! here: the dispatcher turns the `ErrorCode` into a `brain_protocol::ErrorCode`,
//! and clients read it from that code's `ErrorCategory`.
//!
//! `#[from]` conversions wrap `brain_planner::PlanError` and
//! `brain_planner::ExecError` so handlers can `?` upstream errors
//! through without manual mapping. The `error_code()` mapping
//! collapses the inner variants to the right wire code.

use std::num::NonZeroU32;

use thiserror::Error;

use brain_core::provider_status::ProviderRefusal;
use brain_core::{MemoryId, NamespaceId};
use brain_embed::{BatchFailure, EmbedError};
use brain_planner::executor::writer::WriteRefusal;
use brain_planner::executor::{QueryExecutionError, QueryInterrupted, ResidentSpaceRecordsError};
use brain_planner::query::ExactRecallLoweringError;
use brain_planner::{ExecError, PlanError, WriterError};
use brain_protocol::error::MemoryLifecycleReason;
use brain_storage::SpaceIdentity;

use crate::native_route::ExactSpaceRefusal;

pub const CONTESTED_STATEMENT_DETAIL: &str = "a contested statement requires conflict resolution";

/// Why a space refused a write as backpressure. Every cause answers
/// [`ErrorCode::Overloaded`] with a retry hint.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BackpressureCause {
    /// The space's write queue holds as many writes as it admits.
    QueueFull,
    /// The write would not reach the head of the space's queue before its
    /// deadline.
    QueueDeadline,
    /// No space can be made resident until another is evicted.
    ResidencyFull,
    /// The space owner's admission lanes are full or draining.
    Busy,
    /// The space's unprocessed writes stayed above its budget until the
    /// write's deadline.
    ProcessingLag,
}

impl BackpressureCause {
    /// The stable name of this cause, for the server log.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::QueueFull => "queue_full",
            Self::QueueDeadline => "queue_deadline",
            Self::ResidencyFull => "residency_full",
            Self::Busy => "busy",
            Self::ProcessingLag => "processing_lag",
        }
    }

    /// The sentence a client receives for this cause.
    #[must_use]
    fn client_message(self) -> &'static str {
        match self {
            Self::QueueFull => "overloaded: space write queue is full",
            Self::QueueDeadline => "overloaded: space write queue cannot meet the deadline",
            Self::ResidencyFull => "overloaded: no space residency is free",
            Self::Busy => "overloaded: space owner is busy",
            Self::ProcessingLag => "overloaded: space processing lag exceeds its budget",
        }
    }
}

/// The retry hint for an Overloaded answer that carries no measured estimate.
const DEFAULT_RETRY_AFTER_MS: u32 = 1000;

/// The retry hint for a space owner whose admission lanes are busy.
const SPACE_BUSY_RETRY_AFTER: NonZeroU32 = NonZeroU32::new(DEFAULT_RETRY_AFTER_MS).unwrap();

#[derive(Debug, Error)]
pub enum OpError {
    /// — malformed or invalid request.
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    #[error("inspect cursor is invalid for {}", collection.field())]
    InvalidInspectCursor {
        collection: brain_protocol::ops::assertion_read::InspectCollection,
    },

    #[error("inspect cursor is stale for {}", collection.field())]
    StaleInspectCursor {
        collection: brain_protocol::ops::assertion_read::InspectCollection,
    },

    #[error("inspect row exceeds the page byte budget for {}", collection.field())]
    InspectRowTooLarge {
        collection: brain_protocol::ops::assertion_read::InspectCollection,
    },

    /// The request has no effective space.
    #[error("request requires a space")]
    SpaceRequired,

    /// — a request no exact generation answers, refused before any store is
    /// read or written. The client fixes it by not sending it for an exact
    /// space.
    #[error("invalid request: {0}")]
    ExactSpaceUnsupported(ExactSpaceRefusal),

    /// — an invalid request whose offending input is known by name.
    ///
    /// Carries the same client-facing sentence as `InvalidRequest` plus the
    /// parts the wire `ErrorDetails` block is made of, so a client can branch
    /// on which input it got wrong instead of parsing the message. `expected`
    /// and `actual` hold the constraint and the value that broke it when the
    /// check knows them; a check that only knows the field leaves them unset.
    #[error("invalid request: {reason}")]
    InvalidField {
        field: String,
        expected: Option<String>,
        actual: Option<String>,
        reason: String,
    },

    /// — referenced entity does not exist.
    #[error("{what} not found: {detail}")]
    NotFound { what: &'static str, detail: String },

    /// — a supersession chain does not terminate.
    ///
    /// A read that follows `superseded_by` gives up after a bounded number of
    /// hops. Only corrupt or mis-replayed state can produce a chain that long,
    /// so this is the substrate's fault, not the caller's: the walk stops and
    /// says so rather than spinning inside a read that never yields.
    #[error("{what} supersession chain does not terminate: {detail}")]
    SupersessionChainCycle { what: &'static str, detail: String },

    /// — the write's namespace has no usable LLM provider credential (BYOK).
    ///
    /// Terminal: retrying will not conjure a key. Raised synchronously on
    /// ENCODE rather than letting the write ack and derivation fail quietly,
    /// which would store the memory ungrounded with nothing telling the
    /// caller why recall degraded.
    #[error("no LLM provider credential for namespace {namespace}: {detail}")]
    LlmCredentialMissing { namespace: String, detail: String },

    #[error("a new API key is required to register or change the credential provider or Base URL")]
    LlmCredentialBaseUrlKeyRequired,

    /// This shard's write-ahead log is terminally broken. Terminal for the
    /// life of the process: the fault latches and nothing clears it, so the
    /// client must stop rather than retry. `detail` holds the underlying
    /// failure for the server log and stays out of the `Display` that reaches
    /// the client.
    #[error("shard storage is terminally faulted: this shard's write-ahead log can no longer be written, so every write will fail until an operator restarts the shard process; retrying will not help")]
    ShardStorageFaulted { detail: String },

    /// One namespace's metadata store could not be opened.
    ///
    /// Scoped to that namespace: other tenants are unaffected, and the request
    /// is never answered out of a different namespace's store — refusing is the
    /// only correct outcome. Unlike [`Self::ShardStorageFaulted`] nothing
    /// latches, so a retry can succeed. `detail` holds the underlying failure
    /// for the server log and stays out of the `Display` that reaches the
    /// client.
    #[error("storage for this namespace is temporarily unavailable; retry")]
    NamespaceStorageUnavailable { detail: String },

    /// The space's records failed their repair check when they were opened.
    /// The space refuses every operation until its shard restarts and
    /// replays the WAL, so no retry before then can succeed. `detail` holds
    /// the failed check for the server log and stays out of the `Display`
    /// that reaches the client.
    #[error(
        "this space's storage failed its repair check; every operation in it is refused until an operator restarts its shard; retrying will not help"
    )]
    SpaceRepairFaulted { detail: String },

    /// The namespace's key custody log requires an operator re-anchor.
    /// The storage address is public. Diagnostic detail stays in server logs.
    #[error(
        "namespace {namespace}: its key custody log is lost; every operation in it is refused until an operator re-anchors it with POST /v1/admin/namespaces/{namespace}/custody/re-anchor; retrying will not help"
    )]
    NamespaceCustodyLost { namespace: String, detail: String },

    #[error("{0}")]
    RecallInterrupted(#[source] QueryInterrupted),

    #[error("internal error: resident RECALL invariant failed: {source}")]
    RecallInvariant {
        scope: Box<SpaceIdentity>,
        #[source]
        source: QueryExecutionError,
    },

    #[error("internal error: {0}")]
    RecallPlan(#[source] QueryExecutionError),

    #[error("internal error: {0}")]
    RecallLowering(#[source] ExactRecallLoweringError),

    #[error("quota exceeded: {0}")]
    RecallQuota(#[source] ResidentSpaceRecordsError),

    #[error("storage for this namespace is temporarily unavailable; retry")]
    RecallRecords(#[source] ResidentSpaceRecordsError),

    /// The request conflicts with committed state. Two causes: an
    /// idempotency mismatch on a duplicate `request_id` ("same RequestId
    /// returns same response within 24h; different params → Conflict"), and a
    /// write refused by a uniqueness invariant such as a duplicate canonical
    /// name. Neither succeeds on a retry.
    ///
    /// The display stays neutral so the second cause is not mislabelled as
    /// the first; the detail each call site passes names it.
    #[error("conflict: {0}")]
    Conflict(String),

    /// The scoped memory's current lifecycle state precludes the operation.
    #[error("{}", memory_lifecycle_message(*.0))]
    MemoryLifecycle(MemoryLifecycleReason),

    /// A write rejected by a domain rule.
    #[error(transparent)]
    Refused(WriteRefusal),

    /// — space limits exceeded.
    #[error("quota exceeded: {0}")]
    QuotaExceeded(String),

    /// — credentials don't allow this operation.
    #[error("unauthorized: {0}")]
    Unauthorized(String),

    /// — maps to wire `Overloaded` (`Unavailable`), which clients retry.
    #[error("overloaded: {0}")]
    Overloaded(String),

    /// A space write was refused before it was admitted: nothing was read or
    /// written, and the same request can be admitted after `retry_after_ms`.
    #[error("{}", cause.client_message())]
    SpaceWriteBackpressure {
        cause: BackpressureCause,
        retry_after_ms: NonZeroU32,
    },

    #[error("overloaded: transaction store capacity reached")]
    TxnStoreFull,

    #[error("overloaded: namespace open-transaction quota ({limit}) reached")]
    NamespaceTxnQuota { namespace: NamespaceId, limit: u32 },

    /// — single FORGET targets > 100 000 memories.
    #[error("too many memories targeted by one request")]
    TooManyMemories,

    /// Transaction buffer would exceed the per-transaction op cap.
    /// The cap is fixed at 1000 buffered ops (ENCODE +
    /// FORGET + LINK + UNLINK). Surfaced at append-time so an space
    /// learns immediately when the 1001st op is buffered, and again at
    /// commit-time as defense-in-depth. The client should split the
    /// work into multiple transactions.
    #[error("transaction too large: {ops} ops exceeds cap of {cap}")]
    TransactionTooLarge { ops: u32, cap: u32 },

    /// The encoded transaction payload exceeds the limit for one WAL record.
    #[error("transaction too large: {bytes} bytes exceeds WAL payload limit of {limit} bytes")]
    TransactionWalPayloadTooLarge { bytes: usize, limit: u32 },

    /// Schema-strict mode: STATEMENT_CREATE / QUERY referenced a
    /// predicate qname that the active schema version doesn't
    /// declare. Schemaless deployments never raise this — unknown
    /// qnames are interned on first use. Maps to wire
    /// `PredicateNotInSchema`.
    #[error(
        "predicate {predicate:?} is not declared in schema namespace {namespace:?} v{version}"
    )]
    PredicateNotInSchema {
        predicate: String,
        namespace: String,
        version: u32,
    },

    /// `SCHEMA_UPLOAD` carried a declaration that conflicts with an
    /// already-active row for the same name in the same namespace —
    /// e.g. a `predicate` whose `kind` constraint differs from the
    /// existing row, or a `relation_type` whose cardinality changed.
    /// `kind` names the schema item kind (`"entity_type"`,
    /// `"predicate"`, `"relation_type"`, `"extractor"`); `conflict`
    /// is a human-readable summary of which fields diverged. The
    /// whole upload is aborted — no half-merged state lands.
    ///
    /// Maps to wire `InvalidRequest`: existing wire codes don't have
    /// a precise slot for "schema merge would conflict," and adding
    /// new codes is out of scope. Clients distinguish this from a
    /// parse / validate failure by inspecting the error message.
    #[error("schema conflict: {kind} {name:?} in namespace {namespace:?}: {conflict}")]
    SchemaConflict {
        kind: &'static str,
        name: String,
        namespace: String,
        conflict: String,
    },

    /// Schema-strict mode: RELATION_CREATE referenced a relation type
    /// qname that the active schema version doesn't declare. Maps to
    /// wire `RelationTypeNotInSchema`.
    #[error(
        "relation type {type_name:?} is not declared in schema namespace {namespace:?} v{version}"
    )]
    RelationTypeNotInSchema {
        type_name: String,
        namespace: String,
        version: u32,
    },

    /// Schema-strict mode: RELATION_CREATE would have exceeded the
    /// declared cardinality (OneToOne / OneToMany / ManyToOne).
    /// Maps to wire `CardinalityViolation`. Implicit-from-write
    /// relation types behave as ManyToMany and never trigger this.
    #[error(
        "cardinality {kind} on relation_type {relation_type:?} violated: {existing} existing current row(s) exceed limit {limit}"
    )]
    CardinalityViolation {
        relation_type: String,
        kind: &'static str,
        existing: u32,
        limit: u32,
    },

    /// Transaction was Active and either ran past its deadline (the
    /// sweeper marked it Expired), or has already moved past Active
    /// (Committed / Aborted). Distinct from `TxnNotFound` — the id
    /// still has a retained entry.
    #[error("transaction expired")]
    TxnExpired,

    /// The transaction id is unknown, its terminal entry was evicted after
    /// retention or under capacity pressure, or it belongs to another connection.
    /// `TxnExpired` identifies a retained entry that is no longer Active.
    #[error("transaction not found")]
    TxnNotFound,

    /// Returned for the two request shapes this crate deliberately does
    /// not serve: the connection-lifecycle ops the network layer owns,
    /// and SUBSCRIBE on a non-Linux build, where the Glommio timer the
    /// poll loop races against does not exist.
    #[error("not yet implemented: {0}")]
    NotYetImplemented(&'static str),

    /// Planner-side failure (plan validation, query-too-expensive,
    /// unsupported request shape). `error_code()` maps each inner
    /// variant to the right wire code.
    #[error(transparent)]
    PlanError(#[from] PlanError),

    /// Executor-side failure (embed, index, metadata read, missing
    /// memory, writer error). `error_code()` collapses.
    #[error(transparent)]
    ExecError(#[from] ExecError),

    /// Client requested a capability the operator explicitly turned
    /// off in config (`rerank.enabled = false`, an extractor tier
    /// disabled, etc.). The client can either drop the opt-in flag
    /// (e.g. set `rerank = false` on the recall request) or talk to a
    /// shard where the capability is enabled.
    #[error("capability \"{capability}\" is not enabled on this shard")]
    CapabilityNotEnabled { capability: &'static str },

    /// Catch-all for internal bookkeeping: maps to wire `InternalError`, whose
    /// protocol category is `Internal`, so clients may retry it. A shard whose
    /// write-ahead log is terminally broken is routed to
    /// `ShardStorageFaulted`, because an operator restart is what recovers it;
    /// a broken engine invariant or unreadable stored row is routed to
    /// `PermanentFault`, because no restart touches that.
    #[error("internal error: {0}")]
    Internal(String),

    /// A stored row or engine invariant is permanently broken; retrying
    /// cannot change the fault and it needs investigation.
    #[error("permanent fault: the request cannot succeed on a retry; the fault needs investigation: {0}")]
    PermanentFault(String),

    /// The operator's embedding endpoint answers in `measured`, and the
    /// deployment's vectors live in `bound`. A semantic read is refused
    /// rather than comparing vectors from two spaces; it succeeds again only
    /// after an operator points the deployment at an endpoint serving
    /// `bound` and restarts it.
    #[error(
        "the embedding endpoint answers in vector space `{measured}` and this deployment's \
         vectors live in `{bound}`; semantic reads are refused until an operator restores an \
         endpoint serving `{bound}`"
    )]
    VectorSpaceMismatch { bound: String, measured: String },
}

/// — stable wire error codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ErrorCode {
    InvalidRequest,
    InvalidInspectCursor,
    StaleInspectCursor,
    InspectRowTooLarge,
    SpaceRequired,
    ExactSpaceUnsupported,
    NotFound,
    MemoryNotFound,
    EntityNotFound,
    StatementNotFound,
    SubscriptionNotFound,
    EntityMergeConflict,
    EntityTypeMismatch,
    StatementObjectTypeMismatch,
    StatementContradictsExisting,
    StateConflict,
    QuotaExceeded,
    Unauthorized,
    Conflict,
    /// Txn was real at some point but is no longer Active (timed out,
    /// committed, or aborted). Split from `Conflict` so the
    /// dispatcher maps it to the right wire code and the client can
    /// detect it programmatically.
    TxnExpired,
    /// Txn id never existed on this server.
    TxnNotFound,
    /// A transaction exceeds the operation cap or the byte limit for one
    /// WAL record. The client can split the work into multiple transactions.
    TransactionTooLarge,
    /// Schema-strict mode rejected the request because the predicate
    /// qname isn't in the active schema's vocabulary.
    PredicateNotInSchema,
    /// Schema-strict mode rejected the request because the relation
    /// type qname isn't in the active schema's vocabulary.
    RelationTypeNotInSchema,
    /// Schema-declared cardinality constraint would be violated.
    /// Distinct from generic `Conflict` so clients can recognise
    /// the constraint failure and surface a domain-specific message.
    CardinalityViolation,
    /// The write's namespace has no usable LLM provider credential (BYOK).
    /// Maps to wire `LlmCredentialMissing` (0x0066, category Conflict).
    /// Terminal — clients must not retry it.
    LlmCredentialMissing,
    LlmCredentialBaseUrlKeyRequired,
    Overloaded,
    /// This shard's WAL is terminally broken. Maps to wire
    /// `ShardStorageFaulted` (0x00A0, category `OperatorIntervention`).
    /// Terminal — clients must not retry it; an operator must restart the shard.
    ShardStorageFaulted,
    /// Engine state is permanently inconsistent and a retry cannot clear it.
    PermanentFault,
    /// The embedding endpoint serves another vector space than the one the
    /// deployment's vectors live in. Maps to wire `VectorSpaceMismatch`
    /// (0x00A2, category `OperatorIntervention`). Terminal for the process.
    VectorSpaceMismatch,
    QueryTimeout,
    Cancelled,
    InternalError,
}

/// A space that was never created is refused as an invalid argument: the caller
/// fixes it with SPACE_CREATE, and no not-found code names a space.
fn not_found_code(what: &str) -> ErrorCode {
    match what {
        "space" => ErrorCode::InvalidRequest, // protocol-token: not-found subject label
        "memory" => ErrorCode::MemoryNotFound, // protocol-token: not-found subject label
        "entity" | "subject entity" => ErrorCode::EntityNotFound,
        "statement" => ErrorCode::StatementNotFound, // protocol-token: not-found subject label
        // protocol-token: not-found subject label
        "subscription" => ErrorCode::SubscriptionNotFound,
        _ => ErrorCode::NotFound,
    }
}

fn memory_lifecycle_message(reason: MemoryLifecycleReason) -> &'static str {
    match reason {
        MemoryLifecycleReason::AlreadySuperseded => "the memory already has a replacement",
        MemoryLifecycleReason::Forgotten => "the memory has been forgotten",
        MemoryLifecycleReason::HardForgotten => "the memory was permanently forgotten",
        MemoryLifecycleReason::RestoreWindowClosed => {
            "the time allowed to restore the memory has expired"
        }
    }
}

fn refusal_code(refusal: &WriteRefusal) -> ErrorCode {
    match refusal {
        WriteRefusal::EntityMergeConflict(_) => ErrorCode::EntityMergeConflict,
        WriteRefusal::EntityTypeMismatch(_) => ErrorCode::EntityTypeMismatch,
        WriteRefusal::NameTaken(_) | WriteRefusal::StateConflict(_) => ErrorCode::StateConflict,
        WriteRefusal::StatementObjectTypeMismatch(_) => ErrorCode::StatementObjectTypeMismatch,
        WriteRefusal::StatementContradictsExisting(_) => ErrorCode::StatementContradictsExisting,
    }
}

impl OpError {
    /// A cited evidence memory that is not active in the writing space.
    ///
    /// The caller named the evidence, so this is a refusal of its input on the
    /// `evidence` field, never a not-found of the write's own target.
    #[must_use]
    pub fn evidence_not_found(memory: MemoryId) -> OpError {
        OpError::InvalidField {
            field: "evidence".into(),
            expected: Some("an active memory of this space".into()),
            actual: Some(memory.raw().to_string()),
            reason: format!(
                "evidence memory not found: memory {} is not active in this space",
                memory.raw()
            ),
        }
    }

    /// A resident generation's refusal: [`OpError::SpaceWriteBackpressure`]
    /// with cause [`BackpressureCause::Busy`] when its admission lanes are
    /// full or draining, otherwise what `other` makes of it.
    #[must_use]
    pub fn space_records(
        error: ResidentSpaceRecordsError,
        other: impl FnOnce(ResidentSpaceRecordsError) -> OpError,
    ) -> OpError {
        if error.is_admission_busy() {
            OpError::SpaceWriteBackpressure {
                cause: BackpressureCause::Busy,
                retry_after_ms: SPACE_BUSY_RETRY_AFTER,
            }
        } else {
            other(error)
        }
    }

    /// How long a client should wait before retrying, in milliseconds: the
    /// space's estimate for write backpressure, the provider's wait for rate
    /// limits (capped at `u32::MAX`), and the default hint for throttles
    /// without a stated wait and other overloads. All other errors return `None`.
    #[must_use]
    pub fn retry_after_ms(&self) -> Option<u32> {
        match self {
            Self::SpaceWriteBackpressure { retry_after_ms, .. } => Some(retry_after_ms.get()),
            Self::ExecError(ExecError::EmbedFailed(error)) => embed_wire_error(error).1,
            other if other.error_code() == ErrorCode::Overloaded => Some(DEFAULT_RETRY_AFTER_MS),
            _ => None,
        }
    }

    /// Map this error to its wire `ErrorCode`.
    #[must_use]
    pub fn error_code(&self) -> ErrorCode {
        match self {
            Self::InvalidRequest(_)
            | Self::InvalidField { .. }
            | Self::TooManyMemories
            | Self::SchemaConflict { .. } => ErrorCode::InvalidRequest,
            Self::InvalidInspectCursor { .. } => ErrorCode::InvalidInspectCursor,
            Self::StaleInspectCursor { .. } => ErrorCode::StaleInspectCursor,
            Self::InspectRowTooLarge { .. } => ErrorCode::InspectRowTooLarge,
            Self::SpaceRequired => ErrorCode::SpaceRequired,
            Self::ExactSpaceUnsupported(_) => ErrorCode::ExactSpaceUnsupported,
            Self::NotFound { what, .. } => not_found_code(what),
            Self::Refused(refusal) => refusal_code(refusal),
            Self::Conflict(_) => ErrorCode::Conflict,
            Self::MemoryLifecycle(_) => ErrorCode::StateConflict,
            Self::LlmCredentialMissing { .. } => ErrorCode::LlmCredentialMissing,
            Self::LlmCredentialBaseUrlKeyRequired => ErrorCode::LlmCredentialBaseUrlKeyRequired,
            Self::ShardStorageFaulted { .. } => ErrorCode::ShardStorageFaulted,
            Self::VectorSpaceMismatch { .. } => ErrorCode::VectorSpaceMismatch,
            Self::NamespaceCustodyLost { .. } | Self::SpaceRepairFaulted { .. } => {
                ErrorCode::PermanentFault
            }
            // One namespace's store, not the shard's log: retryable, so it
            // takes the `Internal` category rather than the terminal
            // operator-intervention code above.
            Self::NamespaceStorageUnavailable { .. }
            | Self::RecallRecords(_)
            | Self::RecallInvariant { .. }
            | Self::RecallPlan(_)
            | Self::RecallLowering(_) => ErrorCode::InternalError,
            Self::RecallInterrupted(QueryInterrupted::Deadline(_)) => ErrorCode::QueryTimeout,
            Self::RecallInterrupted(QueryInterrupted::Cancelled) => ErrorCode::Cancelled,
            Self::TxnExpired => ErrorCode::TxnExpired,
            Self::TxnNotFound => ErrorCode::TxnNotFound,
            Self::TransactionTooLarge { .. } | Self::TransactionWalPayloadTooLarge { .. } => {
                ErrorCode::TransactionTooLarge
            }
            Self::PredicateNotInSchema { .. } => ErrorCode::PredicateNotInSchema,
            Self::RelationTypeNotInSchema { .. } => ErrorCode::RelationTypeNotInSchema,
            Self::CardinalityViolation { .. } => ErrorCode::CardinalityViolation,
            Self::QuotaExceeded(_) | Self::RecallQuota(_) => ErrorCode::QuotaExceeded,
            Self::Unauthorized(_) => ErrorCode::Unauthorized,
            Self::Overloaded(_)
            | Self::SpaceWriteBackpressure { .. }
            | Self::TxnStoreFull
            | Self::NamespaceTxnQuota { .. } => ErrorCode::Overloaded,
            // Operator opted out of this capability — surfaces as an
            // invalid request because the client can fix it without
            // server-side intervention by dropping the opt-in flag.
            Self::CapabilityNotEnabled { .. } => ErrorCode::InvalidRequest,
            Self::NotYetImplemented(_) | Self::Internal(_) => ErrorCode::InternalError,
            Self::PermanentFault(_) | Self::SupersessionChainCycle { .. } => {
                ErrorCode::PermanentFault
            }
            Self::PlanError(p) => match p {
                PlanError::QueryTooExpensive { .. } | PlanError::InvalidParameters { .. } => {
                    ErrorCode::InvalidRequest
                }
                PlanError::Unsupported(_) => ErrorCode::InvalidRequest,
            },
            Self::ExecError(e) => match e {
                ExecError::EmbedFailed(error) => embed_wire_error(error).0,
                ExecError::ReasoningBudget
                | ExecError::ReasoningInterrupted(_)
                | ExecError::IndexSearchFailed(_)
                | ExecError::MetadataReadFailed(_)
                | ExecError::Unsupported(_)
                | ExecError::QueryCueMissing { .. }
                | ExecError::QueryCueModelMismatch { .. }
                | ExecError::QueryCueInvalid { .. }
                | ExecError::Internal(_) => ErrorCode::InternalError,
                ExecError::MemoryNotFound { .. } => ErrorCode::MemoryNotFound,
                ExecError::WriterFailed(WriterError::NotFound { what, .. }) => not_found_code(what),
                ExecError::WriterFailed(WriterError::Refused(refusal)) => refusal_code(refusal),
                ExecError::WriterFailed(WriterError::Conflict(_)) => ErrorCode::Conflict,
                ExecError::WriterFailed(WriterError::InvalidRequest(_)) => {
                    ErrorCode::InvalidRequest
                }
                ExecError::StoreAdmission(_)
                | ExecError::WriterFailed(
                    WriterError::PendingIndexFull { .. }
                    | WriterError::StoreAdmission(_)
                    | WriterError::PublicationTurnDeadline,
                ) => ErrorCode::Overloaded,
                ExecError::WriterFailed(
                    WriterError::Internal(_)
                    | WriterError::MetadataOpen(_)
                    | WriterError::MetadataCommit(_)
                    | WriterError::IdempotencyLookup(_),
                ) => ErrorCode::InternalError,
                ExecError::WriterFailed(
                    WriterError::StorageFaulted { .. } | WriterError::MetadataReopenRequired(_),
                ) => ErrorCode::ShardStorageFaulted,
            },
        }
    }

    /// The cause this error holds but keeps out of the `Display` a client
    /// receives, for the server log only. `None` when the `Display` already
    /// is the whole failure.
    ///
    /// The detail may name storage paths, scopes and redb or WAL faults. No
    /// cause reaching these variants carries key material: keystore and
    /// credential errors render only their failure kind.
    #[must_use]
    pub fn server_detail(&self) -> Option<String> {
        match self {
            Self::ShardStorageFaulted { detail }
            | Self::NamespaceStorageUnavailable { detail }
            | Self::SpaceRepairFaulted { detail } => Some(detail.clone()),
            Self::NamespaceCustodyLost { detail, .. } => Some(detail.clone()),
            Self::RecallRecords(source) => Some(source.to_string()),
            Self::SpaceWriteBackpressure {
                cause,
                retry_after_ms,
            } => Some(format!(
                "space write backpressure: cause {}, retry_after_ms {retry_after_ms}",
                cause.as_str()
            )),
            Self::ExecError(ExecError::StoreAdmission(cause)) => Some(cause.to_string()),
            Self::ExecError(ExecError::WriterFailed(writer)) => writer_server_detail(writer),
            Self::InvalidRequest(_)
            | Self::InvalidInspectCursor { .. }
            | Self::StaleInspectCursor { .. }
            | Self::InspectRowTooLarge { .. }
            | Self::SpaceRequired
            | Self::ExactSpaceUnsupported(_)
            | Self::InvalidField { .. }
            | Self::NotFound { .. }
            | Self::SupersessionChainCycle { .. }
            | Self::LlmCredentialMissing { .. }
            | Self::LlmCredentialBaseUrlKeyRequired
            | Self::VectorSpaceMismatch { .. }
            | Self::RecallInterrupted(_)
            | Self::RecallInvariant { .. }
            | Self::RecallPlan(_)
            | Self::RecallLowering(_)
            | Self::RecallQuota(_)
            | Self::Conflict(_)
            | Self::MemoryLifecycle(_)
            | Self::Refused(_)
            | Self::QuotaExceeded(_)
            | Self::Unauthorized(_)
            | Self::Overloaded(_)
            | Self::TxnStoreFull
            | Self::NamespaceTxnQuota { .. }
            | Self::TooManyMemories
            | Self::TransactionTooLarge { .. }
            | Self::TransactionWalPayloadTooLarge { .. }
            | Self::PredicateNotInSchema { .. }
            | Self::SchemaConflict { .. }
            | Self::RelationTypeNotInSchema { .. }
            | Self::CardinalityViolation { .. }
            | Self::TxnExpired
            | Self::TxnNotFound
            | Self::NotYetImplemented(_)
            | Self::PlanError(_)
            | Self::ExecError(_)
            | Self::CapabilityNotEnabled { .. }
            | Self::Internal(_)
            | Self::PermanentFault(_) => None,
        }
    }
}

/// The writer faults whose `Display` names the failure but not its cause.
fn writer_server_detail(error: &WriterError) -> Option<String> {
    match error {
        WriterError::StorageFaulted { detail } => Some(detail.clone()),
        WriterError::StoreAdmission(cause) => Some(cause.to_string()),
        WriterError::MetadataOpen(source) => Some(source.to_string()),
        WriterError::MetadataCommit(source) => Some(source.to_string()),
        WriterError::IdempotencyLookup(source) => Some(source.to_string()),
        WriterError::MetadataReopenRequired(source) => Some(source.to_string()),
        WriterError::NotFound { .. }
        | WriterError::PublicationTurnDeadline
        | WriterError::Conflict(_)
        | WriterError::Refused(_)
        | WriterError::InvalidRequest(_)
        | WriterError::PendingIndexFull { .. }
        | WriterError::Internal(_) => None,
    }
}

/// Shared passes answer as their cause does: capacity failures and provider
/// statuses a resend can change yield Overloaded with a retry hint, and other
/// causes keep their code.
fn embed_wire_error(mut error: &EmbedError) -> (ErrorCode, Option<u32>) {
    while let EmbedError::BatchFailed(BatchFailure::Pass(cause)) = error {
        error = cause;
    }
    match error {
        EmbedError::ProviderRateLimit { retry_after_ms, .. } => {
            let wait_ms = u32::try_from(*retry_after_ms).unwrap_or(u32::MAX);
            let wait_ms = NonZeroU32::new(wait_ms).map_or(DEFAULT_RETRY_AFTER_MS, NonZeroU32::get);
            (ErrorCode::Overloaded, Some(wait_ms))
        }
        EmbedError::ProviderError { status, .. }
            if ProviderRefusal::of(*status) == Some(ProviderRefusal::Transient) =>
        {
            (ErrorCode::Overloaded, Some(DEFAULT_RETRY_AFTER_MS))
        }
        EmbedError::ProviderTimeout { .. }
        | EmbedError::ProviderTransport { .. }
        | EmbedError::EmbedderUnavailable { .. } => {
            (ErrorCode::Overloaded, Some(DEFAULT_RETRY_AFTER_MS))
        }
        EmbedError::VectorSpaceMismatch { .. } => (ErrorCode::VectorSpaceMismatch, None),
        _ => (ErrorCode::InternalError, None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::MemoryId;
    use brain_metadata::statement::StatementOpError;
    use brain_planner::ExecError;

    #[test]
    fn contested_statement_keeps_invalid_request_wire_code() {
        let invalid = OpError::from(StatementOpError::InvalidArgument(
            CONTESTED_STATEMENT_DETAIL,
        ));
        for contest in [Some(brain_core::AuditId::from_bytes([7; 16])), None] {
            let contested = OpError::from(StatementOpError::Contested {
                statement: brain_core::StatementId::new(),
                contest,
            });
            assert_eq!(contested.error_code(), invalid.error_code());
        }
    }

    #[test]
    fn transaction_too_large_error_contract() {
        let error = OpError::TransactionWalPayloadTooLarge {
            bytes: 16_777_300,
            limit: 16_777_216,
        };
        assert_eq!(error.error_code(), ErrorCode::TransactionTooLarge);
        assert_eq!(error.retry_after_ms(), None);
        let message = error.to_string();
        assert!(message.contains("16777300"), "{message}");
        assert!(message.contains("16777216"), "{message}");

        assert_eq!(
            OpError::TransactionTooLarge {
                ops: 1001,
                cap: 1000,
            }
            .to_string(),
            "transaction too large: 1001 ops exceeds cap of 1000"
        );
    }

    #[test]
    fn provider_rate_limit_retry_hint_defaults_and_saturates() {
        for (retry_after_ms, expected_wait_ms) in [(0, 1000), (u64::from(u32::MAX) + 1, u32::MAX)] {
            let error = OpError::ExecError(ExecError::EmbedFailed(EmbedError::ProviderRateLimit {
                provider: "test",
                retry_after_ms,
            }));
            assert_eq!(error.error_code(), ErrorCode::Overloaded);
            assert_eq!(error.retry_after_ms(), Some(expected_wait_ms));
        }
    }

    #[test]
    fn shared_pass_failures_keep_their_causes_wire_classification() {
        let provider = "test";
        let retryable = (ErrorCode::Overloaded, Some(DEFAULT_RETRY_AFTER_MS));
        let internal = (ErrorCode::InternalError, None);
        let wire_error = |error: &OpError| (error.error_code(), error.retry_after_ms());
        let check_cause = |cause: EmbedError, expected| {
            let direct = OpError::ExecError(ExecError::EmbedFailed(cause));
            assert_eq!(wire_error(&direct), expected, "{direct:?}");
            let OpError::ExecError(ExecError::EmbedFailed(cause)) = direct else {
                unreachable!("the direct error wraps the cause");
            };
            let wrapped = OpError::ExecError(ExecError::EmbedFailed(EmbedError::BatchFailed(
                BatchFailure::Pass(std::sync::Arc::new(cause)),
            )));
            assert_eq!(wire_error(&wrapped), expected, "{wrapped:?}");
        };

        for (status, expected) in [
            (408, retryable),
            (429, retryable),
            (500, retryable),
            (502, retryable),
            (503, retryable),
            (504, retryable),
            (400, internal),
            (402, internal),
            (501, internal),
            (505, internal),
        ] {
            check_cause(
                EmbedError::ProviderError {
                    provider,
                    status,
                    message: "provider failure".into(),
                },
                expected,
            );
        }
        for (cause, expected) in [
            (
                EmbedError::ProviderRateLimit {
                    provider,
                    retry_after_ms: 3000,
                },
                (ErrorCode::Overloaded, Some(3000)),
            ),
            (EmbedError::ProviderTimeout { provider }, retryable),
            (
                EmbedError::ProviderTransport {
                    provider,
                    detail: "connection refused".into(),
                },
                retryable,
            ),
            (
                EmbedError::EmbedderUnavailable {
                    cause: "probe pending".into(),
                },
                retryable,
            ),
            (
                EmbedError::VectorSpaceMismatch {
                    bound: "bound".into(),
                    measured: "measured".into(),
                },
                (ErrorCode::VectorSpaceMismatch, None),
            ),
            (EmbedError::ProviderAuth { provider }, internal),
            (
                EmbedError::ProviderDecode {
                    provider,
                    detail: "invalid response".into(),
                },
                internal,
            ),
            (
                EmbedError::ProviderRowCountMismatch {
                    provider,
                    expected: 2,
                    got: 1,
                },
                internal,
            ),
            (
                EmbedError::NumericFailure("non-finite vector".into()),
                internal,
            ),
        ] {
            check_cause(cause, expected);
        }
        assert_eq!(
            wire_error(&OpError::ExecError(ExecError::EmbedFailed(
                EmbedError::BatchFailed(BatchFailure::Coordinator("collector unavailable".into())),
            ))),
            internal,
        );
    }

    #[test]
    fn memories_lifecycle_error_reasons() {
        use ciborium::value::Value;

        for (reason, wire_name) in [
            (
                MemoryLifecycleReason::AlreadySuperseded,
                "already_superseded",
            ),
            (MemoryLifecycleReason::Forgotten, "forgotten"),
            (MemoryLifecycleReason::HardForgotten, "hard_forgotten"),
            (
                MemoryLifecycleReason::RestoreWindowClosed,
                "restore_window_closed",
            ),
        ] {
            let error = OpError::MemoryLifecycle(reason);
            assert_eq!(error.error_code(), ErrorCode::StateConflict);
            assert_eq!(error.retry_after_ms(), None);
            assert_eq!(error.server_detail(), None);

            let mut cbor = Vec::new();
            ciborium::into_writer(&reason, &mut cbor).unwrap();
            assert_eq!(
                ciborium::from_reader::<Value, _>(cbor.as_slice()).unwrap(),
                Value::Text(wire_name.into()),
            );
            assert_eq!(
                ciborium::from_reader::<MemoryLifecycleReason, _>(cbor.as_slice()).unwrap(),
                reason,
            );
        }

        assert_eq!(not_found_code("memory"), ErrorCode::MemoryNotFound);
        assert_eq!(not_found_code("space"), ErrorCode::InvalidRequest);
    }

    /// An apply-side refusal of the caller's input must keep its
    /// invalid-request classification all the way to the wire. Collapsing it
    /// into `InternalError` puts it in a category clients retry, so a client
    /// spins against a write the engine refuses every time.
    #[test]
    fn a_writer_invalid_request_reaches_the_wire_as_an_invalid_request() {
        let err = OpError::ExecError(ExecError::WriterFailed(WriterError::InvalidRequest(
            "relation_create: entity type violation on from".into(),
        )));
        assert_eq!(err.error_code(), ErrorCode::InvalidRequest);
    }

    /// The writer's three caller-facing classifications must stay apart: a
    /// client routes on the difference between "fix the request", "the row is
    /// gone" and "you raced committed state".
    #[test]
    fn writer_faults_keep_their_classifications_apart() {
        let invalid = OpError::ExecError(ExecError::WriterFailed(WriterError::InvalidRequest(
            "bad endpoint".into(),
        )));
        let conflict =
            OpError::ExecError(ExecError::WriterFailed(WriterError::Conflict("dup".into())));
        let internal =
            OpError::ExecError(ExecError::WriterFailed(WriterError::Internal("io".into())));
        assert_eq!(invalid.error_code(), ErrorCode::InvalidRequest);
        assert_eq!(conflict.error_code(), ErrorCode::Conflict);
        assert_eq!(internal.error_code(), ErrorCode::InternalError);
    }

    #[test]
    fn handler_and_writer_not_found_use_the_same_codes() {
        for (what, expected) in [
            ("memory", ErrorCode::MemoryNotFound),
            ("entity", ErrorCode::EntityNotFound),
            ("subject entity", ErrorCode::EntityNotFound),
            ("statement", ErrorCode::StatementNotFound),
            ("subscription", ErrorCode::SubscriptionNotFound),
            ("relation", ErrorCode::NotFound),
            ("schema", ErrorCode::NotFound),
            ("space", ErrorCode::InvalidRequest),
        ] {
            let handler = OpError::NotFound {
                what,
                detail: "missing row".into(),
            };
            let writer = OpError::from(ExecError::WriterFailed(WriterError::NotFound {
                what,
                detail: "missing row".into(),
            }));
            assert_eq!(handler.error_code(), expected, "{what}");
            assert_eq!(writer.error_code(), expected, "{what}");
        }
    }

    #[test]
    fn handler_and_writer_name_taken_are_state_conflicts() {
        let handler = OpError::from(
            brain_metadata::entity::ops::EntityOpError::DuplicateNameTag {
                type_id: brain_core::EntityTypeId::from(1),
                existing: brain_core::EntityId::new(),
            },
        );
        assert!(matches!(
            &handler,
            OpError::Refused(WriteRefusal::NameTaken(_))
        ));
        let writer = OpError::from(ExecError::WriterFailed(WriterError::Refused(
            WriteRefusal::NameTaken("duplicate name".into()),
        )));
        assert_eq!(handler.error_code(), ErrorCode::StateConflict);
        assert_eq!(writer.error_code(), ErrorCode::StateConflict);
    }

    #[test]
    fn executor_missing_memory_and_unsupported_plan_have_client_codes() {
        let memory = OpError::from(ExecError::MemoryNotFound {
            memory_id: MemoryId::from_raw(41),
        });
        let plan = OpError::from(PlanError::Unsupported("plan shape"));
        assert_eq!(memory.error_code(), ErrorCode::MemoryNotFound);
        assert_eq!(plan.error_code(), ErrorCode::InvalidRequest);
    }

    #[test]
    fn over_budget_recall_lowering_is_a_plan_refusal() {
        let over = || PlanError::QueryTooExpensive {
            estimated_ms: 1400.0,
            budget_ms: 1000.0,
        };
        let refused = OpError::from(ExactRecallLoweringError::Cost(over()));
        assert!(matches!(&refused, OpError::PlanError(plan) if *plan == over()));
        assert_eq!(refused.error_code(), ErrorCode::InvalidRequest);
        let message = refused.to_string();
        assert!(message.contains("1400.0"), "{message}");
        assert!(message.contains("1000.0"), "{message}");

        let fault = OpError::from(ExactRecallLoweringError::MissingCue);
        assert!(matches!(
            &fault,
            OpError::RecallLowering(ExactRecallLoweringError::MissingCue)
        ));
        assert_eq!(fault.error_code(), ErrorCode::InternalError);
    }

    #[test]
    fn pending_index_full_reaches_wire_as_overloaded() {
        let saturation = || WriterError::PendingIndexFull {
            requested: 2,
            available: 1,
        };
        let executor_error = OpError::ExecError(ExecError::WriterFailed(saturation()));
        let handler_error = crate::handlers::schema_scope::map_writer_err(saturation());

        assert_eq!(executor_error.error_code(), ErrorCode::Overloaded);
        assert_eq!(handler_error.error_code(), ErrorCode::Overloaded);
    }

    #[test]
    fn store_admission_refusal_is_typed_on_the_wire() {
        use brain_core::{CacheConsumer, MemoryBudget};
        use brain_metadata::{db::StoreAdmission, MetadataDbError};
        use std::num::NonZeroUsize;

        type AdmissionCase = (fn() -> StoreAdmission, &'static str);
        let cases: [AdmissionCase; 3] = [
            (
                || StoreAdmission::Saturated {
                    capacity: NonZeroUsize::new(17).unwrap(),
                },
                "namespace store capacity of 17 is saturated",
            ),
            (
                || StoreAdmission::Deadline {
                    capacity: NonZeroUsize::new(17).unwrap(),
                },
                "no namespace store slot of 17 was released before the request deadline",
            ),
            (
                || {
                    let budget = MemoryBudget::from_sensed(Some(23));
                    StoreAdmission::Budget(
                        budget
                            .reserve(CacheConsumer::AidsPageCaches, 41)
                            .unwrap_err(),
                    )
                },
                "aids_page_caches asked for 41 bytes and the memory budget has 23 left",
            ),
        ];
        for (cause, detail) in cases {
            let metadata = || MetadataDbError::Admission(cause());
            let exec = ExecError::from(metadata());
            assert!(matches!(exec, ExecError::StoreAdmission(_)));
            for error in [
                OpError::from(exec),
                OpError::from(metadata()),
                OpError::from(ExecError::WriterFailed(
                    WriterError::StoreAdmission(cause()),
                )),
            ] {
                assert_eq!(error.error_code(), ErrorCode::Overloaded);
                assert_eq!(error.retry_after_ms(), Some(1000));
                assert_eq!(error.server_detail().as_deref(), Some(detail));
            }
        }
        let protocol = brain_protocol::ErrorCode::Overloaded;
        assert_eq!(
            protocol.category(),
            brain_protocol::ErrorCategory::Unavailable
        );
        assert!(protocol.category().is_retryable());
    }

    /// A full or draining generation, or one whose lexical index was
    /// withdrawn on every open of a read, answers Overloaded, which the wire
    /// sends with a retry hint; any other records refusal keeps its own code.
    #[test]
    fn space_admission_refusal_is_backpressure() {
        use brain_planner::executor::SpaceAccessError;

        let withdrawn = brain_index::LexicalError::Withdrawn {
            space: brain_index::SpaceAddress::new(
                brain_core::NamespaceId::from(1),
                brain_core::SpaceId::from([3u8; 16]),
            ),
            attempts: 3,
        };
        for busy in [
            ResidentSpaceRecordsError::Access(SpaceAccessError::ReadersAtCapacity),
            ResidentSpaceRecordsError::Access(SpaceAccessError::WriterHeld),
            ResidentSpaceRecordsError::Access(SpaceAccessError::Draining),
            ResidentSpaceRecordsError::SearchWithdrawn(withdrawn),
        ] {
            let error = OpError::space_records(busy, OpError::RecallRecords);
            assert!(
                matches!(
                    error,
                    OpError::SpaceWriteBackpressure {
                        cause: BackpressureCause::Busy,
                        retry_after_ms,
                    } if retry_after_ms.get() == 1000
                ),
                "{error:?}"
            );
            assert_eq!(error.error_code(), ErrorCode::Overloaded);
            assert_eq!(error.to_string(), "overloaded: space owner is busy");
        }
        let fault = OpError::space_records(
            ResidentSpaceRecordsError::Access(SpaceAccessError::WrongGeneration),
            OpError::RecallRecords,
        );
        assert!(matches!(fault, OpError::RecallRecords(_)), "{fault:?}");
        assert_eq!(fault.error_code(), ErrorCode::InternalError);
    }

    /// Every space backpressure cause answers Overloaded with its own retry
    /// hint and wording, and the server log names the cause.
    #[test]
    fn space_write_backpressure() {
        let cases = [
            (
                BackpressureCause::QueueFull,
                250,
                "overloaded: space write queue is full",
                "queue_full",
            ),
            (
                BackpressureCause::QueueDeadline,
                40,
                "overloaded: space write queue cannot meet the deadline",
                "queue_deadline",
            ),
            (
                BackpressureCause::ResidencyFull,
                1,
                "overloaded: no space residency is free",
                "residency_full",
            ),
            (
                BackpressureCause::Busy,
                1000,
                "overloaded: space owner is busy",
                "busy",
            ),
        ];
        for (cause, retry, message, name) in cases {
            let error = OpError::SpaceWriteBackpressure {
                cause,
                retry_after_ms: NonZeroU32::new(retry).unwrap(),
            };
            assert_eq!(error.error_code(), ErrorCode::Overloaded, "{cause:?}");
            assert_eq!(error.retry_after_ms(), Some(retry), "{cause:?}");
            assert_eq!(error.to_string(), message);
            assert_eq!(
                error.server_detail(),
                Some(format!(
                    "space write backpressure: cause {name}, retry_after_ms {retry}"
                ))
            );
        }
        let messages: std::collections::HashSet<String> = cases
            .iter()
            .map(|(cause, ..)| {
                OpError::SpaceWriteBackpressure {
                    cause: *cause,
                    retry_after_ms: NonZeroU32::MIN,
                }
                .to_string()
            })
            .collect();
        assert_eq!(messages.len(), cases.len());

        for overloaded in [
            OpError::Overloaded("namespace create queue is full".into()),
            OpError::TxnStoreFull,
            OpError::NamespaceTxnQuota {
                namespace: NamespaceId::SYSTEM,
                limit: 4,
            },
        ] {
            assert_eq!(overloaded.retry_after_ms(), Some(1000), "{overloaded}");
        }
        for other in [
            OpError::Internal("io".into()),
            OpError::InvalidRequest("bad".into()),
            OpError::QuotaExceeded("limit".into()),
        ] {
            assert_eq!(other.retry_after_ms(), None, "{other}");
        }
    }

    #[test]
    fn exec_error_query_cue_variants_map_to_codes() {
        let variants = [
            ExecError::QueryCueMissing { text_bytes: 1 },
            ExecError::QueryCueModelMismatch {
                text_bytes: 1,
                cue: [1; 16],
                space: [2; 16],
            },
            ExecError::QueryCueInvalid {
                reason: "empty text".into(),
            },
        ];
        for variant in variants {
            let error = OpError::from(variant);
            assert_eq!(error.error_code(), ErrorCode::InternalError, "{error}");
            assert_eq!(error.server_detail(), None, "{error}");
        }
    }

    #[test]
    fn server_detail_returns_the_cause_the_client_text_withholds() {
        let private = "/owned-private/records.redb: missing";
        let storage = OpError::NamespaceStorageUnavailable {
            detail: private.into(),
        };
        assert!(!storage.to_string().contains(private));
        assert_eq!(storage.server_detail().as_deref(), Some(private));

        let faulted = OpError::ShardStorageFaulted {
            detail: "wal fsync failed".into(),
        };
        assert!(!faulted.to_string().contains("fsync"));
        assert_eq!(faulted.server_detail().as_deref(), Some("wal fsync failed"));

        let cause = ResidentSpaceRecordsError::InvalidWalCursor;
        let records = OpError::RecallRecords(ResidentSpaceRecordsError::InvalidWalCursor);
        assert!(!records.to_string().contains(&cause.to_string()));
        assert_eq!(records.server_detail(), Some(cause.to_string()));
    }

    #[test]
    fn server_detail_names_the_writer_cause_behind_a_generic_writer_fault() {
        let commit = OpError::from(ExecError::WriterFailed(WriterError::MetadataCommit(
            redb::CommitError::Storage(redb::StorageError::Io(std::io::Error::other(
                "disk detached",
            ))),
        )));
        assert!(!commit.to_string().contains("disk detached"));
        assert!(commit.server_detail().unwrap().contains("disk detached"));

        let lookup = OpError::from(ExecError::WriterFailed(WriterError::IdempotencyLookup(
            Box::new(std::io::Error::other("receipt table unreadable")),
        )));
        assert!(!lookup.to_string().contains("receipt table unreadable"));
        assert_eq!(
            lookup.server_detail().as_deref(),
            Some("receipt table unreadable")
        );

        let faulted = OpError::from(ExecError::WriterFailed(WriterError::StorageFaulted {
            detail: "wal latched".into(),
        }));
        assert!(!faulted.to_string().contains("wal latched"));
        assert_eq!(faulted.server_detail().as_deref(), Some("wal latched"));
    }

    #[test]
    fn server_detail_is_absent_when_the_client_text_is_the_whole_failure() {
        for error in [
            OpError::Internal("read failed".into()),
            OpError::PermanentFault("corrupt row".into()),
            OpError::NotFound {
                what: "space",
                detail: "missing".into(),
            },
            OpError::RecallQuota(ResidentSpaceRecordsError::InvalidWalCursor),
            OpError::from(ExecError::WriterFailed(WriterError::Internal("io".into()))),
            OpError::from(ExecError::MetadataReadFailed("redb".into())),
        ] {
            assert_eq!(error.server_detail(), None, "{error}");
        }
    }

    #[test]
    fn unknown_evidence_memory_surfaces_only_the_supplied_memory_id() {
        let id = MemoryId::from_raw(41);
        let error = OpError::from(StatementOpError::UnknownEvidenceMemory(id));
        assert_eq!(error.error_code(), ErrorCode::InvalidRequest);
        assert_eq!(
            error.to_string(),
            "invalid request: evidence memory not found: memory 41 is not active in this space"
        );
        assert!(!error.to_string().contains("statement not found"));
        match error {
            OpError::InvalidField {
                field,
                expected,
                actual,
                reason,
            } => {
                assert_eq!(field, "evidence");
                assert_eq!(expected.as_deref(), Some("an active memory of this space"));
                assert_eq!(actual.as_deref(), Some("41"));
                assert_eq!(
                    reason,
                    "evidence memory not found: memory 41 is not active in this space"
                );
            }
            other => panic!("expected an invalid evidence field, got {other:?}"),
        }
    }
}

// ---------------------------------------------------------------------------
// Domain-error → OpError conversions.
//
// One place each metadata error type is classified into the wire taxonomy,
// so handlers `?` them through. Per-handler `map_*_op_error` copies diverge:
// a copy that silently downgrades everything to `Internal` (500) loses the
// NotFound/Conflict classification a client routes on, and nothing catches it
// because each copy is only ever read on its own.
// ---------------------------------------------------------------------------

/// redb already records whether a failure is deterministic; stringifying it
/// before classification loses the only evidence of whether a retry can work.
fn storage_op_error<E: crate::apply::RedbFault>(e: &E, message: String) -> OpError {
    if e.storage_fault().is_deterministic() {
        OpError::PermanentFault(message)
    } else {
        OpError::Internal(message)
    }
}

impl From<brain_metadata::schema::predicate::PredicateOpError> for OpError {
    fn from(err: brain_metadata::schema::predicate::PredicateOpError) -> Self {
        use brain_metadata::schema::predicate::PredicateOpError as E;
        match err {
            E::InvalidIdentifier { reason } => {
                OpError::InvalidRequest(format!("predicate identifier: {reason}"))
            }
            E::AlreadyExists { qname, existing_id } => OpError::Conflict(format!(
                "predicate {qname:?} already exists with id {existing_id:?}"
            )),
            E::NotFound(id) => OpError::NotFound {
                what: "predicate",
                detail: format!("{id:?}"),
            },
            E::Storage(e) => storage_op_error(&e, format!("redb storage: {e}")),
            E::Table(e) => storage_op_error(&e, format!("redb table: {e}")),
            // A neighbouring subsystem failed underneath a predicate op; the
            // caller did nothing wrong, so this is ours, not theirs.
            E::Dependency(detail) => OpError::Internal(format!("predicate dependency: {detail}")),
            // The store lost the record of which predicate ids it issued.
            E::IdMarkLost => OpError::Internal(err.to_string()),
        }
    }
}

impl From<brain_metadata::statement::StatementOpError> for OpError {
    fn from(err: brain_metadata::statement::StatementOpError) -> Self {
        use brain_metadata::statement::StatementOpError as E;
        match err {
            E::NotFound(id) => OpError::NotFound {
                what: "statement",
                detail: format!("{id:?}"),
            },
            E::AlreadyExists(id) => OpError::Conflict(format!("statement {id:?} already exists")),
            E::UnknownPredicate(p) => OpError::NotFound {
                what: "predicate",
                detail: format!("id={p}"),
            },
            E::UnknownSubject(id) => OpError::NotFound {
                what: "subject entity",
                detail: format!("{id:?}"),
            },
            E::UnknownEvidenceMemory(id) => OpError::evidence_not_found(id),
            E::UnknownObjectEntity(id) => OpError::NotFound {
                what: "entity",
                detail: format!("{id:?}"),
            },
            // A declared `object: Entity<Type>` range the write
            // violated — the client can fix it by pointing at an
            // entity of the declared type.
            e @ E::ObjectEntityTypeMismatch { .. } => OpError::InvalidRequest(e.to_string()),
            // Same, on the subject side: the predicate declares
            // `subject: Entity<Type>` and the write hung it off a
            // different kind of thing. Client-fixable, so InvalidRequest
            // rather than a server fault.
            e @ E::SubjectEntityTypeMismatch { .. } => OpError::InvalidRequest(e.to_string()),
            E::InvalidArgument(s) => OpError::InvalidRequest(s.to_string()),
            E::Contested { .. } => OpError::InvalidRequest(CONTESTED_STATEMENT_DETAIL.into()),
            E::AlreadySuperseded(id, by) => {
                OpError::Conflict(format!("statement {id:?} already superseded by {by:?}"))
            }
            E::AlreadyTombstoned(id) => {
                OpError::Conflict(format!("statement {id:?} is tombstoned"))
            }
            E::EventCannotSupersede => OpError::Conflict("events cannot be superseded".into()),
            E::KindMismatch { old, new } => OpError::InvalidRequest(format!(
                "kind mismatch on supersede: old={old:?} new={new:?}"
            )),
            E::SubjectMismatch => OpError::InvalidRequest("subject must match on supersede".into()),
            E::PredicateMismatch => {
                OpError::InvalidRequest("predicate must match on supersede".into())
            }
            E::DecodeFailed => {
                OpError::PermanentFault("statement row decode failed — possible corruption".into())
            }
            E::Storage(e) => storage_op_error(&e, format!("redb storage: {e}")),
            E::Table(e) => storage_op_error(&e, format!("redb table: {e}")),
            E::Kind(e) => OpError::Internal(format!("kind registry: {e}")),
            E::PredicateOp(e) => OpError::from(e),
            E::EntityOp(brain_metadata::entity::ops::EntityOpError::MentionStorage(
                brain_metadata::tables::entity_mention::MentionStorageError::Storage(e),
            )) => storage_op_error(&e, format!("entity mention storage: {e}")),
            E::EntityOp(brain_metadata::entity::ops::EntityOpError::MentionStorage(
                brain_metadata::tables::entity_mention::MentionStorageError::Table(e),
            )) => storage_op_error(&e, format!("entity mention table: {e}")),
            E::EntityOp(brain_metadata::entity::ops::EntityOpError::MentionStorage(e)) => {
                OpError::PermanentFault(format!("entity mention invariant: {e}"))
            }
            E::EntityOp(brain_metadata::entity::ops::EntityOpError::MentionIndexCorrupt) => {
                OpError::PermanentFault("entity mention citation index is corrupt".into())
            }
            E::EntityOp(
                e @ (brain_metadata::entity::ops::EntityOpError::NotFound(_)
                | brain_metadata::entity::ops::EntityOpError::Tombstoned(_)
                | brain_metadata::entity::ops::EntityOpError::Merged { .. }),
            ) => OpError::from(e),
            E::EntityOp(e) => {
                OpError::Internal(format!("entity op forwarded from statement_ops: {e}"))
            }
        }
    }
}

pub fn mention_cap_reason(max: usize) -> String {
    format!("entity has the maximum number of mentions ({max})")
}

impl From<brain_metadata::entity::ops::EntityOpError> for OpError {
    fn from(err: brain_metadata::entity::ops::EntityOpError) -> Self {
        use brain_metadata::entity::duplicates::MergeProposalError;
        use brain_metadata::entity::ops::EntityOpError as E;
        match err {
            E::NotFound(id) | E::Tombstoned(id) => OpError::NotFound {
                what: "entity",
                detail: format!("{id:?}"),
            },
            e @ E::Merged { .. } => {
                OpError::Refused(WriteRefusal::EntityMergeConflict(e.to_string()))
            }
            E::UnknownEntityType(t) => {
                OpError::InvalidRequest(format!("unknown entity_type {t:?}"))
            }
            // The §6b uniqueness constraint, refused over the name tag.
            // The offending spelling is NOT in the message: a tag is
            // engine-internal, and a refusal is not a surface for the
            // name either. The caller resolves to `existing`.
            E::DuplicateNameTag { type_id, existing } => OpError::Refused(WriteRefusal::NameTaken(
                format!("an entity of type {type_id:?} already carries this name: {existing:?}"),
            )),
            E::MentionCap { max, .. } => OpError::InvalidField {
                field: "canonical_name".into(),
                expected: None,
                actual: None,
                reason: mention_cap_reason(max),
            },
            E::MentionStorage(
                brain_metadata::tables::entity_mention::MentionStorageError::Storage(e),
            ) => storage_op_error(&e, format!("entity mention storage: {e}")),
            E::MentionStorage(
                brain_metadata::tables::entity_mention::MentionStorageError::Table(e),
            ) => storage_op_error(&e, format!("entity mention table: {e}")),
            E::MentionStorage(e) => {
                OpError::PermanentFault(format!("entity mention invariant: {e}"))
            }
            E::MentionIndexCorrupt => {
                OpError::PermanentFault("entity mention citation index is corrupt".into())
            }
            E::Key(e) => OpError::Internal(format!("entity key: {e}")),
            E::Storage(e) => storage_op_error(&e, format!("redb storage: {e}")),
            E::Table(e) => storage_op_error(&e, format!("redb table: {e}")),
            E::TrigramOp(e) => OpError::Internal(format!("trigram op: {e}")),
            E::MergeProposal(MergeProposalError::Storage(e)) => {
                storage_op_error(&e, format!("merge proposal storage: {e}"))
            }
            E::MergeProposal(MergeProposalError::Table(e)) => {
                storage_op_error(&e, format!("merge proposal table: {e}"))
            }
            E::MergeProposal(e @ MergeProposalError::UnknownRule(_)) => {
                OpError::PermanentFault(format!("merge proposal: {e}"))
            }
            E::MergeRedirectCycle(id) => {
                OpError::PermanentFault(format!("entity {id:?} merge-redirect chain is a cycle"))
            }
            // No request path builds an unnamed entity for a write: every
            // write carries the spelling it files. Meeting one is an engine
            // bug, not a malformed request.
            E::Unnamed(id) => OpError::Internal(format!("entity {id:?} reached a write unnamed")),
        }
    }
}

impl From<brain_metadata::relation::types::RelationTypeOpError> for OpError {
    fn from(err: brain_metadata::relation::types::RelationTypeOpError) -> Self {
        use brain_metadata::relation::types::RelationTypeOpError as E;
        match err {
            E::InvalidIdentifier { reason } => {
                OpError::InvalidRequest(format!("relation_type identifier: {reason}"))
            }
            E::AlreadyExists { qname, existing_id } => OpError::Conflict(format!(
                "relation_type {qname:?} already exists with id {existing_id:?}"
            )),
            E::Storage(e) => storage_op_error(&e, format!("redb storage: {e}")),
            E::Table(e) => storage_op_error(&e, format!("redb table: {e}")),
            // The store lost the record of which relation-type ids it issued.
            E::IdMarkLost => OpError::Internal(err.to_string()),
        }
    }
}

/// Decode a tombstone reason byte that arrived on a request.
///
/// The range check lives on
/// [`brain_core::TombstoneReason::from_caller_byte`] — the two server-stamped
/// reasons mean "reclaim this row", so a request may not name them. This
/// wrapper only turns the rejection into the wire error, and is shared so the
/// statement and relation tombstone paths cannot drift into accepting
/// different sets.
pub fn caller_tombstone_reason(byte: u8) -> Result<brain_core::TombstoneReason, OpError> {
    brain_core::TombstoneReason::from_caller_byte(byte).ok_or_else(|| {
        OpError::InvalidRequest(format!(
            "unknown tombstone_reason byte {byte}; expected 1..=4"
        ))
    })
}

#[cfg(test)]
mod permanent_fault_tests {
    use super::*;

    /// A permanent fault must remain non-retryable through the protocol
    /// category selected for it.
    #[test]
    fn permanent_fault_is_non_retryable_end_to_end() {
        let error = OpError::PermanentFault("chain dangling at 7".into());
        assert_eq!(error.error_code(), ErrorCode::PermanentFault);
        assert_eq!(
            brain_protocol::error::ErrorCode::UnrecoverableInternal.category(),
            brain_protocol::error::ErrorCategory::OperatorIntervention
        );
        assert!(!brain_protocol::error::ErrorCategory::OperatorIntervention.is_retryable());
    }

    /// Collapsing the two directions is the bug this split prevents: a
    /// permanent fault makes a client spin, while a transient one must not
    /// abandon work that could succeed.
    #[test]
    fn internal_fault_remains_retryable() {
        assert_eq!(
            OpError::Internal("busy".into()).error_code(),
            ErrorCode::InternalError
        );
        assert_eq!(
            brain_protocol::error::ErrorCode::Internal.category(),
            brain_protocol::error::ErrorCategory::Internal
        );
    }

    /// A restart recovers a faulted WAL and does nothing for a corrupt row, so
    /// borrowing that instruction would send an operator down the wrong path.
    #[test]
    fn permanent_fault_message_does_not_instruct_restart() {
        assert!(!OpError::PermanentFault("corrupt row".into())
            .to_string()
            .contains("restart"));
    }

    #[test]
    fn deterministic_redb_failure_becomes_permanent() {
        let error = brain_metadata::statement::StatementOpError::Table(
            redb::TableError::TableDoesNotExist("x".into()),
        );
        assert!(matches!(OpError::from(error), OpError::PermanentFault(_)));
    }
}

/// A plan over the cost budget is the caller's to narrow, so it reaches the wire as
/// an invalid request naming the estimate and the budget. Every other lowering
/// failure is an internal fault.
impl From<ExactRecallLoweringError> for OpError {
    fn from(error: ExactRecallLoweringError) -> Self {
        match error {
            ExactRecallLoweringError::Cost(plan) => OpError::PlanError(plan),
            other => OpError::RecallLowering(other),
        }
    }
}

impl From<brain_metadata::llm_credential::LlmCredentialError> for OpError {
    fn from(error: brain_metadata::llm_credential::LlmCredentialError) -> Self {
        use brain_metadata::llm_credential::LlmCredentialError;
        match error {
            LlmCredentialError::BaseUrlKeyRequired => Self::LlmCredentialBaseUrlKeyRequired,
            LlmCredentialError::StoresBusy | LlmCredentialError::CacheBudget(_) => {
                Self::Overloaded("credential store is temporarily unavailable; retry".into())
            }
            other => Self::Internal(format!("credential store: {other}")),
        }
    }
}

impl From<brain_metadata::MetadataDbError> for OpError {
    fn from(error: brain_metadata::MetadataDbError) -> Self {
        match error {
            admission @ brain_metadata::MetadataDbError::Admission(_) => {
                Self::from(ExecError::from(admission))
            }
            brain_metadata::MetadataDbError::KeyCustodyLost { namespace, detail } => {
                Self::NamespaceCustodyLost { namespace, detail }
            }
            other => Self::NamespaceStorageUnavailable {
                detail: other.to_string(),
            },
        }
    }
}

/// A namespace that cannot be admitted refuses the request: an unnamed or
/// reserved scope is unauthorized, a registry failure is internal, and an
/// address or directory failure leaves the namespace's storage unavailable.
impl From<brain_planner::executor::context::NamespaceAdmissionError> for OpError {
    fn from(error: brain_planner::executor::context::NamespaceAdmissionError) -> Self {
        use brain_planner::executor::context::NamespaceAdmissionError as E;
        match error {
            E::Unnamed => Self::Unauthorized(
                "authenticated connection has no namespace; the API key must be bound to one"
                    .into(),
            ),
            E::Reserved => Self::Unauthorized(
                "namespace resolved to the reserved system namespace; user data requires a real \
                 namespace"
                    .into(),
            ),
            error @ (E::Transaction(_) | E::Registry(_)) => Self::Internal(error.to_string()),
            error @ E::Address(_) => Self::NamespaceStorageUnavailable {
                detail: error.to_string(),
            },
        }
    }
}
