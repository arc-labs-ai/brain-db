//! Telemetry for data-plane operations and background workers.
//!
//! Brain ops owns the domain metric families, label enums, and bucket
//! definitions. Metric state lives in `brain_telemetry` primitives.
//! Snapshots expose the measurements for scraping.

pub mod ambiguity_resolver;
pub mod auto_edge;
mod busy_work;
pub mod causal_edge;
pub mod confidence_sweep;
mod encode_stage;
pub mod extractor;
pub mod forget_cascade;
mod histograms;
pub mod llm_cache;
pub mod query;
pub mod read_degrade;
mod recall_stage;
mod refusals;
pub mod retriever;
pub mod schema_migration;
pub mod statement_embed;
pub mod temporal_edge;
pub mod write_stage;
pub mod writer;

pub use ambiguity_resolver::{AmbiguityResolverMetrics, AmbiguityResolverMetricsSnapshot};
pub use auto_edge::{AutoEdgeMetrics, AutoEdgeMetricsSnapshot};
pub use busy_work::{
    BusyTimed, BusyWork, BusyWorkMetrics, BusyWorkMetricsSnapshot, WorkerBusyIndex,
    BUSY_WORKER_COUNT,
};
pub use causal_edge::{CausalEdgeMetrics, CausalEdgeMetricsSnapshot, CausalSkipReason};
pub use confidence_sweep::{ConfidenceSweepMetrics, ConfidenceSweepMetricsSnapshot};
pub use encode_stage::{
    EncodeStage, EncodeStageMetrics, EncodeStageMetricsSnapshot, EncodeStageTimer,
    ENCODE_STAGE_LABELS,
};
pub use extractor::{
    ExtractorItemKind, ExtractorMetrics, ExtractorMetricsSnapshot, ResolverOutcome, TierKind,
    TierStatus,
};
pub use forget_cascade::{ForgetCascadeMetrics, ForgetCascadeMetricsSnapshot};
pub use histograms::{
    DEFAULT_CYCLE_BUCKETS_SECONDS, DEFAULT_NEIGHBOURS_BUCKETS, ITEM_KIND_LABELS,
    RESOLVER_OUTCOME_LABELS, TIER_LABELS, TIER_STATUS_LABELS,
};
pub use llm_cache::{LlmCacheSweepMetrics, LlmCacheSweepMetricsSnapshot};
pub use query::{
    QueryMetrics, QueryMetricsSnapshot, QueryOutcome, QUERY_FUSION_K_BUCKETS,
    QUERY_LATENCY_MS_BUCKETS, QUERY_OUTCOME_LABELS,
};
pub use read_degrade::{
    ReadDegradeMetrics, ReadDegradeMetricsSnapshot, ReadDegradeReason, READ_DEGRADE_REASON_COUNT,
    READ_DEGRADE_REASON_LABELS,
};
pub use recall_stage::{
    RecallStage, RecallStageMetrics, RecallStageMetricsSnapshot, RecallStageTimer,
    RECALL_STAGE_LABELS,
};
pub use refusals::{
    RefusalMetrics, RefusalMetricsSnapshot, RefusalOp, RefusalReason, REFUSAL_OP_LABELS,
    REFUSAL_REASON_LABELS,
};
pub use retriever::{
    RetrieverKind, RetrieverMetrics, RetrieverMetricsSnapshot, RETRIEVER_LABELS,
    RETRIEVER_LATENCY_MS_BUCKETS,
};
pub use schema_migration::{SchemaMigrationMetrics, SchemaMigrationMetricsSnapshot};
pub use statement_embed::{StatementEmbedMetrics, StatementEmbedMetricsSnapshot};
pub use temporal_edge::{TemporalEdgeMetrics, TemporalEdgeMetricsSnapshot, TemporalSkipReason};
pub use write_stage::{
    WriteStage, WriteStageMetrics, WriteStageMetricsSnapshot, HNSW_INSERT_MS_BUCKETS,
    REDB_COMMIT_MS_BUCKETS, TANTIVY_INDEX_MS_BUCKETS, WAL_APPEND_MS_BUCKETS, WRITE_STAGE_LABELS,
};
pub use writer::{
    ApplyErrorSnapshot, IdempotencyOutcome, PerPhaseSnapshot, SubmitOutcome, WriterMetrics,
    WriterMetricsSnapshot,
};
