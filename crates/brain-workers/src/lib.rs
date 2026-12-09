//! # brain-workers
//!
//! Background-worker infrastructure plus the concrete workers.
//!
//! Every worker runs inside a Glommio executor — one scheduler per
//! shard, one `spawn_local` task per worker. A worker body is therefore
//! single-threaded and must not block the shard's reactor.
//!
//! [`WorkerKind`] is the authoritative list of workers;
//! [`WorkerConfig::defaults_for`] decides which of them run without
//! operator configuration.
//!
//! The infrastructure consists of:
//! - [`Worker`] trait + [`WorkerKind`].
//! - [`WorkerConfig`] with defaults.
//! - [`WorkerContext`] (handle bag + shutdown signal).
//! - [`WorkerMetrics`].
//! - [`WorkerScheduler`] + [`WorkerHandle`].
//! - [`drive_batch`] helper for cycle structure.

#![allow(
    clippy::module_name_repetitions,
    clippy::missing_errors_doc,
    clippy::missing_panics_doc
)]
#![forbid(unsafe_code)]

pub mod classifier_offload;
pub mod config;
pub mod context;
pub mod derivation_probe;
pub mod error;
pub mod metrics;
pub mod scheduler;
pub mod summarizer;
pub mod test_support;
pub mod worker;
pub mod workers;

pub use classifier_offload::GlommioClassifierOffload;
pub use config::{WorkerConfig, WorkerKind};
pub use context::WorkerContext;
pub use error::WorkerError;
pub use metrics::{MetricsSnapshot, WorkerMetrics};
pub use scheduler::{
    LiveWorkerIntervalPublisher, LiveWorkerIntervals, WorkerHandle, WorkerScheduler,
};
pub use summarizer::{DisabledSummarizer, Summarizer, SummarizerError};
pub use worker::{drive_batch, Worker};

// Each worker module is re-exported at the crate root, so a worker type
// is reachable as `brain_workers::<worker>::<Type>`.
pub use workers::{
    access_boost, ambiguity_resolver, auto_edge, cache_evict, causal_edge, confidence_sweep,
    consolidation, counter_reconcile, decay, edge_scrub, extractor, hnsw_maint,
    idempotency_cleanup, slot_reclaim, snapshot, space_graph_warm, space_link, statement_embed,
    temporal_edge, wal_retention,
};

pub use workers::ambiguity_resolver::{AmbiguityResolverConfig, AmbiguityResolverWorker};

pub use workers::access_boost::{
    boosted_salience, AccessBoostWorker, DEFAULT_BOOST_FACTOR, MAX_SALIENCE,
};
pub use workers::auto_edge::{
    AutoEdgeKnobs, AutoEdgeWorker, DEFAULT_AUTO_EDGE_SIMILARITY_THRESHOLD, DEFAULT_EF_SEARCH,
    DEFAULT_TOP_K,
};
pub use workers::cache_evict::{
    CacheEvictionError, CacheEvictionSource, CacheEvictionWorker, DisabledCacheEvictionSource,
    PruneFuture, DEFAULT_CACHE_MAX_AGE,
};
pub use workers::causal_edge::{
    CausalEdgeKnobs, CausalEdgeWorker, DEFAULT_MAX_CAUSE_MEMORIES, DEFAULT_MAX_EFFECT_MEMORIES,
    DEFAULT_MAX_RELATED_STATEMENTS, DEFAULT_WHITELIST_QNAMES,
};
pub use workers::confidence_sweep::{ConfidenceSweepKnobs, ConfidenceSweepWorker};
pub use workers::consolidation::{
    cluster_by_similarity, cosine, deterministic_request_id, ClusterCandidate, ConsolidationWorker,
    DEFAULT_CONSOLIDATION_SIMILARITY_THRESHOLD, DEFAULT_INITIAL_SALIENCE, DEFAULT_MIN_CLUSTER_SIZE,
    DEFAULT_RECENCY_WINDOW,
};
pub use workers::counter_reconcile::CounterReconcileWorker;
pub use workers::decay::{
    decayed_salience, half_life_days, DecayWorker, CONSOLIDATED_HALF_LIFE_DAYS,
    EPISODIC_HALF_LIFE_DAYS, MIN_DELTA_FOR_WRITE, SALIENCE_FLOOR, SEMANTIC_HALF_LIFE_DAYS,
};
pub use workers::edge_scrub::EdgeScrubWorker;
pub use workers::entity_collect::{
    erasure_phase2_pass, forget_grace_expire_pass, EntityCollectWorker, GracePassReport,
    LastPasses, OverdueScope, Phase2Report, DEFAULT_ERASURE_PHASE2_DEADLINE,
};
pub use workers::extractor::{
    ExtractorKnobs, ExtractorWorker, DEFAULT_EXTRACTOR_DRAIN_PER_CYCLE,
    DEFAULT_EXTRACTOR_HYPE_REFRESH_PER_CYCLE, DEFAULT_EXTRACTOR_SKIP_AUDITED,
};
pub use workers::frame_reclaim::FrameReclaimWorker;
pub use workers::hnsw_maint::{
    decide_action, rebuild_memory_index, Action, DisabledRebuildSource, HnswMaintenanceWorker,
    IndexStats, RebuildError, RebuildOutcome, RebuildSource, RebuildSourceError, RebuildThresholds,
};
pub use workers::idempotency_cleanup::{IdempotencyCleanupWorker, DEFAULT_IDEMPOTENCY_TTL};
pub use workers::llm_cache_sweeper::LlmCacheSweeper;
pub use workers::slot_reclaim::{SlotReclamationWorker, DEFAULT_FORGET_GRACE};
pub use workers::snapshot::{
    decide_retention, DisabledSnapshotSource, RetentionPolicy, SnapshotDesc, SnapshotId,
    SnapshotSource, SnapshotSourceError, SnapshotWorker,
};
pub use workers::space_graph_warm::SpaceGraphWarmWorker;
pub use workers::space_link::{
    LinkSettled, SpaceLinkPort, SpaceLinkProposal, SpaceLinkWorker, SPACE_LINK_TARGETS_PER_CYCLE,
    SPACE_LINK_WARM_STEPS_PER_CYCLE,
};
pub use workers::statement_embed::{StatementEmbedKnobs, StatementEmbedWorker};
pub use workers::temporal_edge::{
    TemporalEdgeKnobs, TemporalEdgeWorker, DEFAULT_CROSS_SESSION,
    DEFAULT_TEMPORAL_EDGE_TOPICAL_THRESHOLD, DEFAULT_WEIGHT_MIN, DEFAULT_WINDOW_SECONDS,
};
pub use workers::wal_retention::{
    decide_deletions, CheckpointDesc, CheckpointFuture, DeleteFuture, DisabledWalRetentionSource,
    SegmentDesc, SegmentListFuture, WalRetentionSource, WalRetentionSourceError,
    WalRetentionWorker,
};
pub use workers::{
    DisabledResidencySource, HypeGenOutcome, HypeGenerator, ResidencyPass, ResidencyPassError,
    ResidencyPassFuture, ResidencySource, ResidencyWorker,
};
