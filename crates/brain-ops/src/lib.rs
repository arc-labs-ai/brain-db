//! # brain-ops
//!
//! Every data-plane verb's handler: the cognitive primitives
//! (ENCODE / RECALL / FORGET / PLAN / REASON), LINK / UNLINK,
//! transactions, the typed graph (entity / statement / relation /
//! schema), the registries (space / session), the enumeration and
//! introspection reads, and the LLM-credential ops. Wires together the
//! planner, storage, metadata, embedder and index. Idempotency lives at
//! this layer.
//!
//! ## Surface
//!
//! - [`OpsContext`] — the per-shard handle bag every handler takes.
//! - [`OpError`] + [`ErrorCode`] error taxonomy
//!   with `error_code()` mappings.
//! - [`dispatch()`] — top-level async entry; exhaustive `match` over
//!   `RequestBody`.

#![allow(
    clippy::module_name_repetitions,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
#![forbid(unsafe_code)]

pub mod apply;
pub mod cache;
pub mod clock;
pub mod context;
pub mod dispatch;
pub mod embed_credential;
pub mod embedding;
pub mod error;
pub mod handlers;
pub mod index;
pub mod memory_artifact;
pub mod metrics;
mod native_edit;
mod native_feedback;
mod native_route;
mod native_space_read;
mod native_write;
pub mod query_cues;
mod query_hedge;
pub mod resolution;
pub mod state;
pub mod subject_recall;
#[doc(hidden)]
pub mod test_support;
pub mod write;
pub mod writer;

// Shared ground for callers in more than one public module; none of it is
// part of the crate's surface.
mod event_payload;
mod graph_enrichment;
mod graph_literal;
mod upsert_phase;

// Module-level re-exports so external callers (brain-server, brain-planner)
// can write `brain_ops::encode::*` rather than `brain_ops::handlers::encode::*`.
pub use handlers::query::MAX_SESSION_FILTER;
pub use handlers::restore::AdminRestoreOutcome;
pub use handlers::{
    encode, entity, extractor_admin, forget, link, plan, query, reason, recall, relation, restore,
    schema, statement, subscribe, txn,
};

pub use brain_planner::PlannerContext;
pub use context::{CrossEncoderSlot, OpsContext};
pub use dispatch::{dispatch, DispatchOutcome, RequestCaller};
pub use error::{BackpressureCause, ErrorCode, OpError};
pub use handlers::subscribe::{
    parse_filter, EventBus, EventEnvelope, LsnAllocator, ParsedFilter, SimilarityMatch,
    SubscriptionHandle, SubscriptionRegistry, DEFAULT_EVENT_CHANNEL_CAPACITY,
};
pub use handlers::txn::{TxnId, TxnState, TxnStore};
pub use metrics::{
    AmbiguityResolverMetrics, AmbiguityResolverMetricsSnapshot, ApplyErrorSnapshot,
    AutoEdgeMetrics, AutoEdgeMetricsSnapshot, CausalEdgeMetrics, CausalEdgeMetricsSnapshot,
    CausalSkipReason, ConfidenceSweepMetrics, ConfidenceSweepMetricsSnapshot, ExtractorItemKind,
    ExtractorMetrics, ExtractorMetricsSnapshot, ForgetCascadeMetrics, ForgetCascadeMetricsSnapshot,
    IdempotencyOutcome, LlmCacheSweepMetrics, LlmCacheSweepMetricsSnapshot, PerPhaseSnapshot,
    QueryMetrics, QueryMetricsSnapshot, QueryOutcome, ResolverOutcome, RetrieverKind,
    RetrieverMetrics, RetrieverMetricsSnapshot, SchemaMigrationMetrics,
    SchemaMigrationMetricsSnapshot, SubmitOutcome, TemporalEdgeMetrics,
    TemporalEdgeMetricsSnapshot, TemporalSkipReason, TierKind, TierStatus, WorkerBucketSnapshot,
    WorkerHistogram, WorkerHistogramSnapshot, WriteStage, WriteStageMetrics,
    WriteStageMetricsSnapshot, WriterMetrics, WriterMetricsSnapshot, ITEM_KIND_LABELS,
    QUERY_OUTCOME_LABELS, RESOLVER_OUTCOME_LABELS, RETRIEVER_LABELS, TIER_LABELS,
    TIER_STATUS_LABELS, WRITE_STAGE_LABELS,
};
pub use native_edit::{edit_refusal, EditTarget, EditView, NativeSpaceEdit};
pub use native_feedback::{check_feedback, commit_feedback, FeedbackCommit, NativeFeedback};
pub use native_route::{ExactSpaceRefusal, ExactSpaceRefusalReason, NativeRoute, OwnerRequest};
pub use native_space_read::NativeSpaceRead;
pub use native_write::{NativeSingleOperation, SingleOperationMember, SingleOperationPreview};
pub use query_hedge::{
    embed_query_hedged, HedgeDelayTooLong, HedgeOutcome, HedgedEmbed, QueryEmbedHedge,
    DEFAULT_QUERY_EMBED_HEDGE_MS, HEDGE_OUTCOME_LABELS, MAX_QUERY_EMBED_HEDGE_MS,
};
pub use state::access_buffer::{AccessBuffer, DEFAULT_ACCESS_BUFFER_CAPACITY};
pub use write::{
    AllocatedId, EvidenceRefPhase, IdKind, Phase, PhaseAck, SupersedeReplacement,
    SupersedeReplacementId, SupersedeTarget, TombstoneTarget, Write, WriteAck, WriteId,
};
pub use writer::{
    AutoEdgeEnqueue, CausalEdgeEnqueue, ExtractorEnqueue, ForgetCascadeJob, ForgetCascadeMode,
    RealWriterHandle, RedbCommittedWatermark, SchemaFlagSweepJob, TemporalEdgeEnqueue,
};

#[cfg(test)]
mod tests {
    use super::*;
    use brain_planner::{ExecError, PlanError, WriterError};

    // -----------------------------------------------------------------
    // OpError + ErrorCode mapping.
    // -----------------------------------------------------------------

    #[test]
    fn error_code_maps_each_variant() {
        let cases: Vec<(OpError, ErrorCode)> = vec![
            (
                OpError::InvalidRequest("bad".into()),
                ErrorCode::InvalidRequest,
            ),
            (
                OpError::NotFound {
                    what: "memory",
                    detail: "nope".into(),
                },
                ErrorCode::MemoryNotFound,
            ),
            (OpError::Conflict("dup".into()), ErrorCode::Conflict),
            (
                OpError::QuotaExceeded("limit".into()),
                ErrorCode::QuotaExceeded,
            ),
            (
                OpError::Unauthorized("nope".into()),
                ErrorCode::Unauthorized,
            ),
            (OpError::Overloaded("busy".into()), ErrorCode::Overloaded),
            (OpError::TooManyMemories, ErrorCode::InvalidRequest),
            (OpError::TxnExpired, ErrorCode::TxnExpired),
            (OpError::TxnNotFound, ErrorCode::TxnNotFound),
            (
                OpError::PredicateNotInSchema {
                    predicate: "acme:x".into(),
                    namespace: "acme".into(),
                    version: 1,
                },
                ErrorCode::PredicateNotInSchema,
            ),
            (
                OpError::RelationTypeNotInSchema {
                    type_name: "acme:knows".into(),
                    namespace: "acme".into(),
                    version: 1,
                },
                ErrorCode::RelationTypeNotInSchema,
            ),
            (
                OpError::CardinalityViolation {
                    relation_type: "acme:knows".into(),
                    kind: "OneToOne",
                    existing: 2,
                    limit: 1,
                },
                ErrorCode::CardinalityViolation,
            ),
            (
                OpError::NotYetImplemented("anything"),
                ErrorCode::InternalError,
            ),
            (OpError::Internal("oops".into()), ErrorCode::InternalError),
            (
                OpError::PlanError(PlanError::QueryTooExpensive {
                    estimated_ms: 2000.0,
                    budget_ms: 1000.0,
                }),
                ErrorCode::InvalidRequest,
            ),
            (
                OpError::PlanError(PlanError::Unsupported("xshard")),
                ErrorCode::InvalidRequest,
            ),
            (
                OpError::ExecError(ExecError::MemoryNotFound {
                    memory_id: brain_core::MemoryId::from(7u128),
                }),
                ErrorCode::MemoryNotFound,
            ),
        ];
        for (err, expected) in cases {
            assert_eq!(err.error_code(), expected, "for {err:?}");
        }
    }

    /// A latched WAL fault and an ordinary writer fault carry different wire
    /// codes. The distinction is what stops a client retrying a dead disk: the
    /// ordinary fault is `InternalError`, whose protocol category is retryable,
    /// and the latched one is `ShardStorageFaulted`, whose category is not.
    #[test]
    fn a_faulted_shard_is_distinguishable_from_an_ordinary_writer_fault() {
        let faulted = OpError::ExecError(ExecError::WriterFailed(WriterError::StorageFaulted {
            detail: "fsync failed: Input/output error".into(),
        }));
        assert_eq!(faulted.error_code(), ErrorCode::ShardStorageFaulted);
        let ordinary = OpError::ExecError(ExecError::WriterFailed(WriterError::Internal(
            "hnsw insert: NoCapacity".into(),
        )));
        assert_eq!(ordinary.error_code(), ErrorCode::InternalError);
        assert_ne!(faulted.error_code(), ordinary.error_code());
    }

    /// A `WalBroken` commit failure is non-retryable from the storage layer to
    /// the wire. Every hop is exercised: the WAL error's classification into
    /// `WalSinkError`, the writer's classification of that, the op error code,
    /// and the protocol category clients read their retry policy from.
    #[test]
    fn a_wal_broken_commit_failure_is_non_retryable_end_to_end() {
        let wal_err = brain_storage::wal::WalError::Commit(
            brain_storage::wal::CommitError::WalBroken("fsync failed: Input/output error".into()),
        );

        let sink_err = crate::writer::wal_sink::WalSinkError::from(wal_err);
        assert!(matches!(
            &sink_err,
            crate::writer::wal_sink::WalSinkError::StorageFaulted { .. }
        ));

        let writer_err = crate::writer::submit::writer_error_from_wal_sink(sink_err);
        assert!(matches!(&writer_err, WriterError::StorageFaulted { .. }));

        let op_err = OpError::ExecError(ExecError::WriterFailed(writer_err));
        assert_eq!(op_err.error_code(), ErrorCode::ShardStorageFaulted);

        let category = brain_protocol::error::ErrorCode::ShardStorageFaulted.category();
        assert_eq!(
            category,
            brain_protocol::error::ErrorCategory::OperatorIntervention
        );
        assert!(!category.is_retryable());

        let message = op_err.to_string();
        assert!(message.contains("restarts the shard process"));
        assert!(!message.contains("Input/output error"));
    }

    /// A writer not-found reaches the wire as a not-found code, routed on
    /// the structured `what` tag. The detail string deliberately carries
    /// none of the words a text matcher would key on — the classification
    /// has to come from the variant, not from the prose.
    #[test]
    fn a_writer_not_found_maps_to_the_precise_not_found_wire_code() {
        let cases = [
            ("memory", ErrorCode::MemoryNotFound),
            ("entity", ErrorCode::EntityNotFound),
            ("subject entity", ErrorCode::EntityNotFound),
            ("statement", ErrorCode::StatementNotFound),
            ("predicate", ErrorCode::NotFound),
        ];
        for (what, expected) in cases {
            let err = OpError::ExecError(ExecError::WriterFailed(WriterError::NotFound {
                what,
                detail: "id=7".into(),
            }));
            assert_eq!(err.error_code(), expected, "for what={what}");
        }
    }

    #[test]
    fn op_error_displays_readably() {
        let e = OpError::Conflict("request_id replay with different params".into());
        let s = format!("{e}");
        assert!(s.contains("conflict"));
        assert!(s.contains("request_id replay"));
    }
}
