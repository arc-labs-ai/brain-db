//! Worker configuration.
//!
//! `WorkerKind` enumerates every shipped worker — one variant per
//! scheduler registry key. `WorkerConfig` is the bag of knobs every
//! worker shares; per-worker configs add their own fields on top.
//!
//! [`WorkerConfig::defaults_for`] is the single source of truth for
//! which workers run without operator configuration. Three ship
//! disabled — [`WorkerKind::StatementReclaim`],
//! [`WorkerKind::PredicateGc`] and [`WorkerKind::EntityGc`], the
//! reclaimers an operator opts into. A fourth,
//! [`WorkerKind::SupersessionSweeper`], is scheduled but inert until a
//! non-zero retention is configured.

use std::time::Duration;

/// One variant per shipped worker. [`WorkerKind::name`] is the
/// scheduler's registry key, so two workers can never share a name.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum WorkerKind {
    Decay,
    AccessBoost,
    Consolidation,
    HnswMaintenance,
    IdempotencyCleanup,
    SlotReclamation,
    WalRetention,
    EdgeScrub,
    CounterReconcile,
    EmbedderCacheEvict,
    Snapshot,
    // Typed-graph workers.
    Backfill,
    ForgetCascade,
    SchemaMigration,
    /// Hard-deletes superseded statements past the configured retention.
    /// Scheduled by default but inert: retention defaults to 0, which
    /// means keep superseded statements forever. It sweeps nothing until
    /// an operator sets a non-zero retention.
    SupersessionSweeper,
    /// Physically reclaims retracted statement rows (and their
    /// secondary-index + evidence-overflow entries) once the retract
    /// grace period elapses. **Off by default** — enabled via the
    /// worker's `[workers.<w>].enabled` TOML knob. Closes the
    /// tombstone-grace-then-reclaim loop on the statement side, the way
    /// slot reclamation does for memories.
    StatementReclaim,
    /// Reclaims dead memory-frame bytes. Enabled by default in server configuration.
    FrameReclaim,
    /// Reclaims coined (`ImplicitFromWrite`) predicates that no live
    /// statement references any more. **Off by default** — enabled via
    /// `[workers.predicate_gc] enabled`. Closes the vocabulary side of the
    /// reclaim story: statements are hard-deleted by StatementReclaim and
    /// FORGET cascades, and the names coined for them outlived them.
    PredicateGc,
    AuditLogSweeper,
    LlmCacheSweeper,
    StaleExtractionDetector,
    /// Tombstones entities with no inbound references once a grace
    /// period elapses, and writes an audit row. It never deletes a row:
    /// physical reclamation rides the shared tombstone-grace-then-reclaim
    /// flow. **Off by default** — enabled via
    /// `[workers.entity_gc] enabled`.
    EntityGc,
    /// Drives §9's entity lifecycle on a schedule: expires a `FORGET`'s
    /// grace window — range-deleting the archived mentions and relation
    /// rows and collecting the entity rows that then qualify — and runs
    /// erasure phase 2's collection pass against the deadline the receipt
    /// named. **On by default**, unlike the other reclaimers: one pass is
    /// the only thing that ever removes an archived mention, and the other
    /// is the second half of an erasure guarantee, so a disabled default
    /// would mean the deadline is never met anywhere.
    EntityCollect,
    /// Derives `SimilarTo` edges from HNSW knn after each successful
    /// ENCODE. Turns the substrate's static vector store into a graph
    /// the planner can traverse without forcing clients to LINK manually.
    AutoEdge,
    /// Runs the three-tier extractor pipeline (pattern + classifier +
    /// LLM) after each ENCODE, then writes the resolved entities /
    /// statements / relations / mention edges back through brain-metadata.
    Extractor,
    /// Derives `FollowedBy` edges by walking the per-space timeline
    /// index after each ENCODE. Connects each new memory to the
    /// space's previous memory in the same context, weighted by
    /// elapsed time. The substrate's narrative spine.
    TemporalEdge,
    /// Derives `Caused` edges from extractor-produced causal
    /// statements (predicates `caused_by`, `triggered`, `led_to`, …).
    /// Walks the statement-by-subject index to find the cause-side
    /// memories anchoring the statement's object entity, and writes
    /// memory→memory edges from cause to effect. Typed-graph only:
    /// no-schema deployments resolve an empty whitelist and the
    /// worker no-ops.
    CausalEdge,
    /// Drains the per-shard `STATEMENT_EMBED_QUEUE` redb table,
    /// embeds each pending statement's `subject + predicate + object`
    /// text via the shared embedder dispatcher, and inserts the resulting
    /// 1024-d vector into the per-shard `StatementHnswIndex`. Without
    /// this worker the statement HNSW stays empty forever and the
    /// retrieval query path's statement-corpus semantic retriever returns
    /// zero hits — retrieval recall over statements degenerates to
    /// BM25 + graph only.
    StatementEmbed,
    /// Walks active Statement rows and re-aggregates their stored
    /// confidence via noisy-OR with kind-specific decay. Without this
    /// worker long-running deployments accumulate overly-high
    /// confidence on Facts/Preferences whose evidence has aged out,
    /// because confidence is snapshotted at write/touch time and never
    /// lazily recomputed at read.
    ConfidenceSweep,
    /// Sweeps the `merge_review_queue` re-evaluating Pending entity-
    /// merge proposals that the resolver filed in the
    /// `[0.7, 0.78)` partial-match band. As the entity HNSW absorbs
    /// new aliases and paraphrases, the cosine between a queued
    /// `source` and its `candidate` shifts; this worker promotes
    /// proposals whose recomputed cosine clears the auto-apply
    /// threshold (default 0.95), rejects ones that have dropped below
    /// the partial-match floor (default 0.7), and expires proposals
    /// older than `expire_after_secs` (default 30 days).
    AmbiguityResolver,
    /// Builds the per-space HNSW graphs the read path asked for. A read
    /// scoped to one tenant too large for an exact scan walks that tenant's
    /// own graph, and no query builds one — a query marks the space and takes
    /// the shared path — so without this worker the per-space lane never
    /// becomes available and every large tenant stays on the shared graph.
    /// Its own cadence, not the rebuild decision's: construction is bursty
    /// and finite, a rebuild decision periodic forever.
    SpaceGraphWarm,
    /// Runs §8c's eviction pass: reconciles each namespace's resident budget
    /// against its `spaces` rows, then evicts coldest-first in any namespace
    /// over a ceiling. **Off by default** — inert without a residency source,
    /// and a namespace with no provisioned budget refuses every pass.
    Residency,
    /// Settles derived similarity and temporal edges for the memories queued
    /// in exact spaces, through the space owner, and reports both stages for
    /// every settled memory. Runs whenever the shard holds space generations;
    /// a disabled edge stage still settles and reports `Empty`.
    SpaceLink,
    /// Consolidates the near-duplicate memories queued in exact spaces into
    /// `Consolidated` memories, through the space owner.
    SpaceConsolidation,
}

impl WorkerKind {
    /// Stable name used as the scheduler registry key and in metrics.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Decay => "decay",
            Self::AccessBoost => "access_boost",
            Self::Consolidation => "consolidation",
            Self::HnswMaintenance => "hnsw_maintenance",
            Self::IdempotencyCleanup => "idempotency_cleanup",
            Self::SlotReclamation => "slot_reclamation",
            Self::WalRetention => "wal_retention",
            Self::EdgeScrub => "edge_scrub",
            Self::CounterReconcile => "counter_reconcile",
            Self::EmbedderCacheEvict => "embedder_cache_evict",
            Self::Snapshot => "snapshot",
            Self::Backfill => "backfill",
            Self::ForgetCascade => "forget_cascade",
            Self::SchemaMigration => "schema_migration",
            Self::SupersessionSweeper => "supersession_sweeper",
            Self::StatementReclaim => "statement_reclaim",
            Self::FrameReclaim => "frame_reclaim",
            Self::PredicateGc => "predicate_gc",
            Self::AuditLogSweeper => "audit_log_sweeper",
            Self::LlmCacheSweeper => "llm_cache_sweeper",
            Self::StaleExtractionDetector => "stale_extraction_detector",
            Self::EntityGc => "entity_gc",
            Self::EntityCollect => "entity_collect",
            Self::AutoEdge => "auto_edge",
            Self::Extractor => "extractor",
            Self::TemporalEdge => "temporal_edge",
            Self::CausalEdge => "causal_edge",
            Self::StatementEmbed => "statement_embed",
            Self::ConfidenceSweep => "confidence_sweep",
            Self::AmbiguityResolver => "ambiguity_resolver",
            Self::SpaceGraphWarm => "space_graph_warm",
            Self::Residency => "residency",
            Self::SpaceLink => "space_link",
            Self::SpaceConsolidation => "space_consolidation",
        }
    }
}

/// — knobs every worker shares.
#[derive(Clone, Debug)]
pub struct WorkerConfig {
    /// Disabled workers stay registered (for introspection) but their
    /// loop never calls `run_cycle`: operator command
    /// `ADMIN_WORKER_STOP` flips this to `false`.
    pub enabled: bool,
    /// Sleep between cycles.
    pub interval: Duration,
    /// Soft cap on units of work per cycle.
    pub batch_size: usize,
    /// Soft cap on wall-clock time per cycle.
    pub max_runtime: Duration,
}

impl WorkerConfig {
    /// Default cadence table. Per-worker configs may tune (e.g., HNSW
    /// maintenance bumps `max_runtime` for the rebuild).
    #[must_use]
    pub fn defaults_for(kind: WorkerKind) -> Self {
        let (enabled, interval, batch_size, max_runtime_ms) = match kind {
            WorkerKind::Decay => (true, Duration::from_secs(3600), 10_000, 5_000),
            WorkerKind::AccessBoost => (true, Duration::from_secs(10), 1_000, 500),
            WorkerKind::Consolidation => (true, Duration::from_secs(300), 100, 10_000),
            WorkerKind::HnswMaintenance => (true, Duration::from_secs(300), 1, 60_000),
            WorkerKind::IdempotencyCleanup => (true, Duration::from_secs(3600), 10_000, 5_000),
            WorkerKind::SlotReclamation => (true, Duration::from_secs(600), 1_000, 5_000),
            WorkerKind::WalRetention => (true, Duration::from_secs(60), 100, 2_000),
            WorkerKind::EdgeScrub => (true, Duration::from_secs(1800), 5_000, 5_000),
            WorkerKind::CounterReconcile => (true, Duration::from_secs(3600), 43_000, 30_000),
            WorkerKind::EmbedderCacheEvict => (true, Duration::from_secs(60), 5_000, 2_000),
            // On by default: an hourly snapshot bounds the next restart's
            // WAL replay. `do_snapshot_cycle` skips empty-HNSW shards to
            // avoid writing redundant CHECKPOINT records.
            WorkerKind::Snapshot => (true, Duration::from_secs(3600), 1, 300_000),
            // Typed-graph workers.
            // Backfill is admin-triggered; the loop ticks fast when work is pending.
            WorkerKind::Backfill => (true, Duration::from_secs(1), 256, 20_000),
            WorkerKind::ForgetCascade => (true, Duration::from_secs(1), 256, 10_000),
            WorkerKind::SchemaMigration => (true, Duration::from_secs(1), 128, 30_000),
            WorkerKind::SupersessionSweeper => (true, Duration::from_secs(86400), 256, 30_000),
            // Off by default — like EntityGc, the operator opts in. Daily
            // cadence, bounded batch keeps each reclamation wtxn small.
            WorkerKind::StatementReclaim => (false, Duration::from_secs(86400), 256, 30_000),
            WorkerKind::FrameReclaim => (false, Duration::from_secs(86400), 16, 30_000),
            // Off by default like the other reclaimers. The pass scans the
            // predicate table and probes the statement index per candidate,
            // so the batch is small and the cadence daily — vocabulary
            // drifts slowly.
            WorkerKind::PredicateGc => (false, Duration::from_secs(86400), 128, 30_000),
            WorkerKind::AuditLogSweeper => (true, Duration::from_secs(86400), 1024, 30_000),
            WorkerKind::LlmCacheSweeper => (true, Duration::from_secs(3600), 1024, 10_000),
            WorkerKind::StaleExtractionDetector => (true, Duration::from_secs(3600), 512, 10_000),
            WorkerKind::EntityGc => (false, Duration::from_secs(86400), 256, 30_000),
            // Paired with slot reclamation's 600s cadence, because the
            // two expire the same grace window: the memory row and the
            // entity rows it named must stop being restorable together.
            // batch_size caps distinct memories per grace pass and
            // scopes per phase-2 pass; max_runtime caps a pathological
            // orphan scan.
            WorkerKind::EntityCollect => (true, Duration::from_secs(600), 256, 10_000),
            // 100ms tick keeps encode→edge latency tight; batch=256 caps
            // how much HNSW + redb work one cycle can do.
            WorkerKind::AutoEdge => (true, Duration::from_millis(100), 256, 5_000),
            // Extraction is heavier than HNSW knn (pattern + classifier
            // inference + LLM round-trip). 1s tick + 32-memory batch
            // gives the pipeline room to amortise LLM latency without
            // blocking the scheduler. The 5s cycle budget bounds HyPE
            // provider calls and stops new batches from launching.
            WorkerKind::Extractor => (true, Duration::from_secs(1), 32, 5_000),
            // Temporal-edge derivation is one redb point-lookup per
            // enqueue. Cheap; tick at 100ms to keep encode→edge
            // latency tight, same shape as AutoEdge.
            WorkerKind::TemporalEdge => (true, Duration::from_millis(100), 256, 5_000),
            // Causal-edge derivation runs after statement-create, which
            // is already latency-tolerant (LLM in the loop). 200ms tick
            // + 64-statement batch trades a small extra latency for
            // less wakeup churn. max_runtime=5s caps any pathological
            // statement-by-subject scan.
            WorkerKind::CausalEdge => (true, Duration::from_millis(200), 64, 5_000),
            // Statement-embed drains a redb queue, embeds in batches,
            // and inserts into HNSW. 1s tick is more than enough to
            // keep up with extractor throughput (statements/sec is
            // bounded by LLM cost); batch_size=256 caps the per-cycle
            // queue scan; max_runtime=5s stops the cycle between
            // embedding requests once its runtime budget is exhausted.
            WorkerKind::StatementEmbed => (true, Duration::from_secs(1), 256, 5_000),
            // Confidence sweep is a heavy-ish scan (each row touches
            // STATEMENTS_TABLE) but the per-row cost is small. 1 h tick
            // matches the decay worker; batch_size=256 paces the read
            // phase so a single cycle never holds the metadata lock
            // long enough to block a writer; max_runtime=10s caps the
            // pathological "huge predicate bucket" case.
            WorkerKind::ConfidenceSweep => (true, Duration::from_secs(3600), 256, 10_000),
            // Ambiguity resolver re-checks merge-review-queue rows.
            // 1 h tick: a proposal's confidence
            // shifts only as the HNSW absorbs new aliases (hours, not
            // seconds). batch_size=64 caps per-cycle wall-clock at
            // 64 * (1 embed + 1 HNSW knn + 1 possible merge_entity) ≈
            // ~ low seconds; max_runtime=10s defends against a stuck
            // embedder.
            WorkerKind::AmbiguityResolver => (true, Duration::from_secs(3600), 64, 10_000),
            // A marked space waits at most one interval for its graph, so
            // the interval is the degraded window a cold large tenant sees.
            // 30s keeps that window short; a cycle with nothing marked is one
            // read txn and one lock, so a shard with no large spaces pays
            // almost nothing for it. max_runtime=120s lets a space of ~100k
            // vectors finish in a single cycle at the measured fold rate
            // rather than spanning several. batch_size is unread: the fold
            // chunk is SPACE_GRAPH_WARM_BUDGET, sized to bound how long one
            // chunk holds the executor between yields.
            WorkerKind::SpaceGraphWarm => (true, Duration::from_secs(30), 1, 120_000),
            // Disabled deliberately: the only residency source that exists is
            // the inert one, and a live source would evict against budgets
            // nobody has provisioned yet.
            WorkerKind::Residency => (false, Duration::from_secs(60), 16, 30_000),
            // Same cadence as the namespace edge workers: a 100ms tick keeps
            // encode-to-edge latency tight, 256 sources cap one cycle's
            // commits, and 5s caps its runtime.
            WorkerKind::SpaceLink => (true, Duration::from_millis(100), 256, 5_000),
            // Each consolidation is a summariser and an embedding call, so the
            // cadence is slow: a pass every 60s loads at most 64 queued
            // memories and its 30s runtime caps the provider calls.
            WorkerKind::SpaceConsolidation => (true, Duration::from_secs(60), 64, 30_000),
        };
        Self {
            enabled,
            interval,
            batch_size,
            max_runtime: Duration::from_millis(max_runtime_ms),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{workers::decay::DecayWorker, Worker};

    #[test]
    fn shared_config_literal_configures_decay_worker() {
        let config = WorkerConfig {
            enabled: true,
            interval: Duration::from_secs(17),
            batch_size: 3,
            max_runtime: Duration::from_millis(250),
        };
        let worker = DecayWorker::new().with_config(config);
        let received = worker.config();
        assert_eq!(worker.kind(), WorkerKind::Decay);
        assert!(received.enabled);
        assert_eq!(received.interval, Duration::from_secs(17));
        assert_eq!(received.batch_size, 3);
        assert_eq!(received.max_runtime, Duration::from_millis(250));
    }

    #[test]
    fn space_link_runs_by_default_on_the_edge_cadence() {
        let config = WorkerConfig::defaults_for(WorkerKind::SpaceLink);
        assert!(config.enabled);
        assert_eq!(config.interval, Duration::from_millis(100));
        assert_eq!(config.batch_size, 256);
        assert_eq!(config.max_runtime, Duration::from_secs(5));
        assert_eq!(WorkerKind::SpaceLink.name(), "space_link");
    }

    #[test]
    fn space_consolidation_runs_by_default_on_a_slow_cadence() {
        let config = WorkerConfig::defaults_for(WorkerKind::SpaceConsolidation);
        assert!(config.enabled);
        assert_eq!(config.interval, Duration::from_secs(60));
        assert_eq!(config.batch_size, 64);
        assert_eq!(config.max_runtime, Duration::from_secs(30));
        assert_eq!(WorkerKind::SpaceConsolidation.name(), "space_consolidation");
    }
}
