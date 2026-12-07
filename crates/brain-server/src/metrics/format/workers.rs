use brain_telemetry::prometheus::{Exposition, Family, Kind};

use tracing::warn;

use crate::shard::ShardHandle;

const WORKER_CYCLES_TOTAL: Family = Family {
    name: "brain_worker_cycles_total",
    help: "Worker cycles completed.",
    kind: Kind::Counter,
};

const WORKER_PROCESSED_TOTAL: Family = Family {
    name: "brain_worker_processed_total",
    help: "Items processed by the worker.",
    kind: Kind::Counter,
};

const WORKER_ERRORS_TOTAL: Family = Family {
    name: "brain_worker_errors_total",
    help: "Worker cycle errors.",
    kind: Kind::Counter,
};

const WORKER_LAST_RUN_UNIXTIME: Family = Family {
    name: "brain_worker_last_run_unixtime",
    help: "Unix-time of the worker's last attempted cycle (success, error, or caught panic).",
    kind: Kind::Gauge,
};

const WORKER_PANICS_TOTAL: Family = Family {
    name: "brain_worker_panics_total",
    help: "Worker cycles that panicked (a subset of errors_total). Nonzero is worth alerting on.",
    kind: Kind::Counter,
};

const WORKER_PENDING_WORK: Family = Family {
    name: "brain_worker_pending_work",
    help: "Worker's last-observed estimate of outstanding work items.",
    kind: Kind::Gauge,
};

const WORKER_CYCLE_DURATION_MS: Family = Family {
    name: "brain_worker_cycle_duration_ms",
    help: "Duration of the worker's most recent successful cycle, in milliseconds.",
    kind: Kind::Gauge,
};

const EXTRACTION_QUEUE_DEPTH: Family = Family {
    name: "brain_extraction_queue_depth",
    help: "Memories durably queued for derivation, awaiting the extractor worker.",
    kind: Kind::Gauge,
};

const EXTRACTION_QUEUE_OLDEST_AGE_SECONDS: Family = Family {
    name: "brain_extraction_queue_oldest_age_seconds",
    help: "Seconds the oldest memory in the derivation queue has been waiting.",
    kind: Kind::Gauge,
};

const AUTO_EDGE_DROPS_TOTAL: Family = Family {
    name: "brain_auto_edge_drops_total",
    help: "Encode-side enqueues dropped because the auto-edge channel was full.",
    kind: Kind::Counter,
};

const AUTO_EDGE_EDGES_WRITTEN_TOTAL: Family = Family {
    name: "brain_auto_edge_edges_written_total",
    help: "Logical SimilarTo edges persisted by the AutoEdgeWorker.",
    kind: Kind::Counter,
};

const AUTO_EDGE_CYCLE_DURATION_SECONDS: Family = Family {
    name: "brain_auto_edge_cycle_duration_seconds",
    help: "Wall-clock duration of one AutoEdgeWorker cycle.",
    kind: Kind::Histogram,
};

const AUTO_EDGE_NEIGHBOURS_FOUND_PER_CYCLE: Family = Family {
    name: "brain_auto_edge_neighbours_found_per_cycle",
    help: "Above-threshold neighbours collected per AutoEdgeWorker cycle.",
    kind: Kind::Histogram,
};

const TEMPORAL_EDGE_DROPS_TOTAL: Family = Family {
    name: "brain_temporal_edge_drops_total",
    help: "Encode-side enqueues dropped because the temporal-edge channel was full.",
    kind: Kind::Counter,
};

const TEMPORAL_EDGE_EDGES_WRITTEN_TOTAL: Family = Family {
    name: "brain_temporal_edge_edges_written_total",
    help: "Logical FollowedBy edges persisted by the TemporalEdgeWorker.",
    kind: Kind::Counter,
};

const TEMPORAL_EDGE_SKIPPED_TOTAL: Family = Family {
    name: "brain_temporal_edge_skipped_total",
    help: "TemporalEdgeWorker enqueues that produced no edge, broken out by reason.",
    kind: Kind::Counter,
};

const TEMPORAL_EDGE_CYCLE_DURATION_SECONDS: Family = Family {
    name: "brain_temporal_edge_cycle_duration_seconds",
    help: "Wall-clock duration of one TemporalEdgeWorker cycle.",
    kind: Kind::Histogram,
};

const TEMPORAL_EDGE_GAP_SECONDS: Family = Family {
    name: "brain_temporal_edge_gap_seconds",
    help: "Observed predecessor→memory gap distribution for FollowedBy edges.",
    kind: Kind::Histogram,
};

const CAUSAL_EDGE_DROPS_TOTAL: Family = Family {
    name: "brain_causal_edge_drops_total",
    help: "Extractor-side enqueues dropped because the causal-edge channel was full.",
    kind: Kind::Counter,
};

const CAUSAL_EDGE_EDGES_WRITTEN_TOTAL: Family = Family {
    name: "brain_causal_edge_edges_written_total",
    help: "Logical Caused edges persisted by the CausalEdgeWorker.",
    kind: Kind::Counter,
};

const CAUSAL_EDGE_SKIPPED_TOTAL: Family = Family {
    name: "brain_causal_edge_skipped_total",
    help: "CausalEdgeWorker enqueues that produced no edge, broken out by reason.",
    kind: Kind::Counter,
};

const CAUSAL_EDGE_PREDICATE_WHITELIST_RESOLVED: Family = Family {
    name: "brain_causal_edge_predicate_whitelist_resolved",
    help: "Count of causal predicates actually resolved against the active schema on this shard. \
         0 means the worker has no causal vocabulary and every drained enqueue no-ops.",
    kind: Kind::Gauge,
};

const CAUSAL_EDGE_CYCLE_DURATION_SECONDS: Family = Family {
    name: "brain_causal_edge_cycle_duration_seconds",
    help: "Wall-clock duration of one CausalEdgeWorker cycle.",
    kind: Kind::Histogram,
};

const STATEMENT_EMBED_CYCLES_TOTAL: Family = Family {
    name: "brain_statement_embed_cycles_total",
    help: "StatementEmbedWorker cycles executed (one per tick).",
    kind: Kind::Counter,
};

const STATEMENT_EMBED_ROWS_EMBEDDED_TOTAL: Family = Family {
    name: "brain_statement_embed_rows_embedded_total",
    help: "Statements successfully inserted into the Statement HNSW.",
    kind: Kind::Counter,
};

const STATEMENT_EMBED_ROWS_SKIPPED_TOTAL: Family = Family {
    name: "brain_statement_embed_rows_skipped_total",
    help:
        "Queue rows the worker dropped without embedding (tombstoned, superseded, already in HNSW).",
    kind: Kind::Counter,
};

const STATEMENT_EMBED_ERRORS_TOTAL: Family = Family {
    name: "brain_statement_embed_errors_total",
    help: "Embedder batch failures during StatementEmbedWorker cycles.",
    kind: Kind::Counter,
};

const STATEMENT_EMBED_BATCH_DURATION_SECONDS: Family = Family {
    name: "brain_statement_embed_batch_duration_seconds",
    help: "Wall-clock duration of one StatementEmbedWorker tick.",
    kind: Kind::Histogram,
};

const CONFIDENCE_SWEEP_CYCLES_TOTAL: Family = Family {
    name: "brain_confidence_sweep_cycles_total",
    help: "ConfidenceSweepWorker cycles executed (one per tick).",
    kind: Kind::Counter,
};

const CONFIDENCE_SWEEP_ROWS_SWEPT_TOTAL: Family = Family {
    name: "brain_confidence_sweep_rows_swept_total",
    help: "Active statements visited by the confidence sweep's read scan.",
    kind: Kind::Counter,
};

const CONFIDENCE_SWEEP_ROWS_UPDATED_TOTAL: Family = Family {
    name: "brain_confidence_sweep_rows_updated_total",
    help: "Statements whose recomputed confidence was written back.",
    kind: Kind::Counter,
};

const CONFIDENCE_SWEEP_LAST_AVG_DRIFT: Family = Family {
    name: "brain_confidence_sweep_last_avg_drift",
    help: "Mean absolute confidence change applied on the most recent cycle. 0 when the last cycle wrote nothing.",
    kind: Kind::Gauge,
};

const CONFIDENCE_SWEEP_CYCLE_DURATION_SECONDS: Family = Family {
    name: "brain_confidence_sweep_cycle_duration_seconds",
    help: "Wall-clock duration of one ConfidenceSweepWorker cycle.",
    kind: Kind::Histogram,
};

const LLM_CACHE_SWEEPS_TOTAL: Family = Family {
    name: "brain_llm_cache_sweeps_total",
    help: "LlmCacheSweeper ticks executed, whether or not rows expired.",
    kind: Kind::Counter,
};

const LLM_CACHE_ROWS_REMOVED_TOTAL: Family = Family {
    name: "brain_llm_cache_rows_removed_total",
    help: "Expired extractor-response rows deleted from the per-shard LLM cache.",
    kind: Kind::Counter,
};

const LLM_CACHE_SWEEP_DURATION_SECONDS: Family = Family {
    name: "brain_llm_cache_sweep_duration_seconds",
    help: "Wall-clock duration of one LlmCacheSweeper tick.",
    kind: Kind::Histogram,
};

const EXTRACTOR_DROPS_TOTAL: Family = Family {
    name: "brain_extractor_drops_total",
    help: "Extractor wakeup hints dropped because the extractor channel was full.",
    kind: Kind::Counter,
};

const EXTRACTOR_HINTS_SENT_TOTAL: Family = Family {
    name: "brain_extractor_hints_sent_total",
    help: "Extractor wakeup hints delivered to the extractor channel.",
    kind: Kind::Counter,
};

const EXTRACTOR_HYPE_DEADLINE_DEFERRALS_TOTAL: Family = Family {
    name: "brain_extractor_hype_deadline_deferrals_total",
    help: "HyPE calls deferred because the remaining extractor cycle budget was below the minimum.",
    kind: Kind::Counter,
};

const EXTRACTOR_HYPE_DEADLINE_TIMEOUTS_TOTAL: Family = Family {
    name: "brain_extractor_hype_deadline_timeouts_total",
    help: "HyPE calls timed out by the extractor cycle deadline.",
    kind: Kind::Counter,
};

const EXTRACTOR_APPLY_DROPPED_TOTAL: Family = Family {
    name: "brain_extractor_apply_dropped_total",
    help: "Real extracted items the apply pass could not persist, by reason. Any nonzero value is signal loss.",
    kind: Kind::Counter,
};

const EXTRACTOR_PREDICATE_CONSOLIDATED_TOTAL: Family = Family {
    name: "brain_extractor_predicate_consolidated_total",
    help: "Open-vocab predicate surface forms folded onto an existing near-synonym predicate id by embedding consolidation.",
    kind: Kind::Counter,
};

const EXTRACTOR_ITEMS_WRITTEN_TOTAL: Family = Family {
    name: "brain_extractor_items_written_total",
    help: "Typed-graph rows persisted by the extractor worker, by item kind.",
    kind: Kind::Counter,
};

const EXTRACTOR_LLM_MICRO_USD_SPENT_TOTAL: Family = Family {
    name: "brain_extractor_llm_micro_usd_spent_total",
    help: "LLM-tier spend reported by extractors, in dollar-micro-units (1e-6 USD).",
    kind: Kind::Counter,
};

const EXTRACTOR_CYCLE_DURATION_SECONDS: Family = Family {
    name: "brain_extractor_cycle_duration_seconds",
    help: "Wall-clock duration of one ExtractorWorker cycle.",
    kind: Kind::Histogram,
};

const EXTRACTOR_TIER_RUNS_TOTAL: Family = Family {
    name: "brain_extractor_tier_runs_total",
    help: "Per-tier outcome for each memory the extractor processed.",
    kind: Kind::Counter,
};

const EXTRACTOR_RESOLVER_OUTCOME_TOTAL: Family = Family {
    name: "brain_extractor_resolver_outcome_total",
    help: "Resolver tier that satisfied each entity mention.",
    kind: Kind::Counter,
};

pub async fn emit_worker_counters(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&WORKER_CYCLES_TOTAL);
    out.family(&WORKER_PROCESSED_TOTAL);
    out.family(&WORKER_ERRORS_TOTAL);
    out.family(&WORKER_LAST_RUN_UNIXTIME);
    out.family(&WORKER_PANICS_TOTAL);
    out.family(&WORKER_PENDING_WORK);
    out.family(&WORKER_CYCLE_DURATION_MS);

    for shard in shards.iter() {
        let shard_id = shard.shard_id();
        let shard_label = shard_id.to_string();
        match shard.scheduler_snapshot().await {
            Ok(snapshot) => {
                let mut workers = snapshot;
                workers.sort_by_key(|(name, _, _)| *name);
                for (name, _kind, snap) in workers {
                    let labels = [("shard", shard_label.as_str()), ("worker", name)];
                    out.counter(&WORKER_CYCLES_TOTAL, &labels, snap.cycles_total);
                    out.counter(&WORKER_PROCESSED_TOTAL, &labels, snap.processed_total);
                    out.counter(&WORKER_ERRORS_TOTAL, &labels, snap.errors_total);
                    out.gauge_u64(&WORKER_LAST_RUN_UNIXTIME, &labels, snap.last_run_unix_secs);
                    out.counter(&WORKER_PANICS_TOTAL, &labels, snap.panics_total);
                    out.gauge_u64(&WORKER_PENDING_WORK, &labels, snap.pending_work_estimate);
                    out.gauge_u64(
                        &WORKER_CYCLE_DURATION_MS,
                        &labels,
                        snap.last_cycle_duration_ms,
                    );
                }
            }
            Err(e) => {
                warn!(shard_id, error = %e, "scheduler_snapshot failed");
            }
        }
    }
}

/// Per-shard derivation backlog — the durable extraction queue, which
/// is where writes wait to become statements, entities and relations.
///
/// Separate family from `brain_extractor_*`: those are worker counters
/// that vanish when the worker is off, while the queue is a table on
/// disk that keeps growing exactly then. Depth is the leading indicator
/// (writes arrive far faster than derivation drains); age says how far
/// a workspace has already drifted from its own data.
///
/// A shard whose metadata read failed emits no rows rather than zeros —
/// `absent()` is a legible gap, a fabricated `0` is a silent all-clear.
pub async fn emit_extraction_queue_gauges(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&EXTRACTION_QUEUE_DEPTH);
    out.family(&EXTRACTION_QUEUE_OLDEST_AGE_SECONDS);
    for shard in shards.iter() {
        let shard_id = shard.shard_id();
        let shard_label = shard_id.to_string();
        match shard.extraction_backlog().await {
            Ok(Some(backlog)) => {
                out.gauge_u64(
                    &EXTRACTION_QUEUE_DEPTH,
                    &[("shard", &shard_label)],
                    backlog.depth,
                );
                out.gauge_u64(
                    &EXTRACTION_QUEUE_OLDEST_AGE_SECONDS,
                    &[("shard", &shard_label)],
                    backlog.oldest_age_secs,
                );
            }
            Ok(None) => {
                warn!(
                    shard_id,
                    "extraction backlog unavailable; emitting no series"
                );
            }
            Err(e) => {
                warn!(shard_id, error = %e, "extraction_backlog failed");
            }
        }
    }
}

/// Per-shard AutoEdgeWorker metric family. Reads through
/// the metric handle attached to each `ShardHandle`. Shards with the
/// worker disabled emit no rows for that shard (no `0` placeholder —
/// PromQL distinguishes `absent()` from `0`).
pub fn emit_auto_edge_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&AUTO_EDGE_DROPS_TOTAL);
    for shard in shards {
        if let Some(m) = shard.auto_edge_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(&AUTO_EDGE_DROPS_TOTAL, &labels, m.snapshot().drops_total);
        }
    }

    out.family(&AUTO_EDGE_EDGES_WRITTEN_TOTAL);
    for shard in shards {
        if let Some(m) = shard.auto_edge_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(
                &AUTO_EDGE_EDGES_WRITTEN_TOTAL,
                &labels,
                m.snapshot().edges_written_total,
            );
        }
    }

    out.family(&AUTO_EDGE_CYCLE_DURATION_SECONDS);
    for shard in shards {
        if let Some(m) = shard.auto_edge_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.histogram(
                &AUTO_EDGE_CYCLE_DURATION_SECONDS,
                &labels,
                &m.snapshot().cycle_duration_seconds,
            );
        }
    }

    out.family(&AUTO_EDGE_NEIGHBOURS_FOUND_PER_CYCLE);
    for shard in shards {
        if let Some(m) = shard.auto_edge_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.histogram(
                &AUTO_EDGE_NEIGHBOURS_FOUND_PER_CYCLE,
                &labels,
                &m.snapshot().neighbours_found_per_cycle,
            );
        }
    }
}

/// Per-shard TemporalEdgeWorker metric family. Mirrors the
/// AutoEdge emitter's shape.
pub fn emit_temporal_edge_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&TEMPORAL_EDGE_DROPS_TOTAL);
    for shard in shards {
        if let Some(m) = shard.temporal_edge_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(
                &TEMPORAL_EDGE_DROPS_TOTAL,
                &labels,
                m.snapshot().drops_total,
            );
        }
    }

    out.family(&TEMPORAL_EDGE_EDGES_WRITTEN_TOTAL);
    for shard in shards {
        if let Some(m) = shard.temporal_edge_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(
                &TEMPORAL_EDGE_EDGES_WRITTEN_TOTAL,
                &labels,
                m.snapshot().edges_written_total,
            );
        }
    }

    out.family(&TEMPORAL_EDGE_SKIPPED_TOTAL);
    for shard in shards {
        if let Some(m) = shard.temporal_edge_metrics() {
            let snap = m.snapshot();
            for (reason, value) in [
                ("no_prev", snap.skipped_no_prev),
                ("out_of_order", snap.skipped_out_of_order),
                ("tombstoned", snap.skipped_tombstoned),
                ("cross_session", snap.skipped_cross_session),
                ("window_exceeded", snap.skipped_window_exceeded),
            ] {
                let shard_id = shard.shard_id().to_string();
                let labels = [("shard", shard_id.as_str()), ("reason", reason)];
                out.counter(&TEMPORAL_EDGE_SKIPPED_TOTAL, &labels, value);
            }
        }
    }

    out.family(&TEMPORAL_EDGE_CYCLE_DURATION_SECONDS);
    for shard in shards {
        if let Some(m) = shard.temporal_edge_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.histogram(
                &TEMPORAL_EDGE_CYCLE_DURATION_SECONDS,
                &labels,
                &m.snapshot().cycle_duration_seconds,
            );
        }
    }

    out.family(&TEMPORAL_EDGE_GAP_SECONDS);
    for shard in shards {
        if let Some(m) = shard.temporal_edge_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.histogram(
                &TEMPORAL_EDGE_GAP_SECONDS,
                &labels,
                &m.snapshot().gap_seconds,
            );
        }
    }
}

/// Per-shard CausalEdgeWorker metric family. Mirrors the
/// temporal-edge emitter; adds a `predicate_whitelist_resolved` gauge
/// for operator triage on no-schema deployments where the worker
/// runs but never finds a causal predicate.
pub fn emit_causal_edge_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&CAUSAL_EDGE_DROPS_TOTAL);
    for shard in shards {
        if let Some(m) = shard.causal_edge_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(&CAUSAL_EDGE_DROPS_TOTAL, &labels, m.snapshot().drops_total);
        }
    }

    out.family(&CAUSAL_EDGE_EDGES_WRITTEN_TOTAL);
    for shard in shards {
        if let Some(m) = shard.causal_edge_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(
                &CAUSAL_EDGE_EDGES_WRITTEN_TOTAL,
                &labels,
                m.snapshot().edges_written_total,
            );
        }
    }

    out.family(&CAUSAL_EDGE_SKIPPED_TOTAL);
    for shard in shards {
        if let Some(m) = shard.causal_edge_metrics() {
            let snap = m.snapshot();
            for (reason, value) in [
                ("non_causal_predicate", snap.skipped_non_causal_predicate),
                ("low_confidence", snap.skipped_low_confidence),
                ("no_evidence", snap.skipped_no_evidence),
                ("object_not_entity", snap.skipped_object_not_entity),
                ("no_related_statement", snap.skipped_no_related_statement),
                ("statement_missing", snap.skipped_statement_missing),
            ] {
                let shard_id = shard.shard_id().to_string();
                let labels = [("shard", shard_id.as_str()), ("reason", reason)];
                out.counter(&CAUSAL_EDGE_SKIPPED_TOTAL, &labels, value);
            }
        }
    }

    out.family(&CAUSAL_EDGE_PREDICATE_WHITELIST_RESOLVED);
    for shard in shards {
        if let Some(m) = shard.causal_edge_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.gauge_u64(
                &CAUSAL_EDGE_PREDICATE_WHITELIST_RESOLVED,
                &labels,
                m.snapshot().predicate_whitelist_resolved,
            );
        }
    }

    out.family(&CAUSAL_EDGE_CYCLE_DURATION_SECONDS);
    for shard in shards {
        if let Some(m) = shard.causal_edge_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.histogram(
                &CAUSAL_EDGE_CYCLE_DURATION_SECONDS,
                &labels,
                &m.snapshot().cycle_duration_seconds,
            );
        }
    }
}

/// Per-shard StatementEmbedWorker metric family. The worker is
/// unconditional, so every shard contributes a row (no `Option`
/// dispatch like the channel-driven workers).
pub fn emit_statement_embed_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&STATEMENT_EMBED_CYCLES_TOTAL);
    for shard in shards {
        let snap = shard.statement_embed_metrics().snapshot();
        let shard_id = shard.shard_id().to_string();
        let labels = [("shard", shard_id.as_str())];
        out.counter(&STATEMENT_EMBED_CYCLES_TOTAL, &labels, snap.cycles_total);
    }

    out.family(&STATEMENT_EMBED_ROWS_EMBEDDED_TOTAL);
    for shard in shards {
        let snap = shard.statement_embed_metrics().snapshot();
        let shard_id = shard.shard_id().to_string();
        let labels = [("shard", shard_id.as_str())];
        out.counter(
            &STATEMENT_EMBED_ROWS_EMBEDDED_TOTAL,
            &labels,
            snap.rows_embedded_total,
        );
    }

    out.family(&STATEMENT_EMBED_ROWS_SKIPPED_TOTAL);
    for shard in shards {
        let snap = shard.statement_embed_metrics().snapshot();
        let shard_id = shard.shard_id().to_string();
        let labels = [("shard", shard_id.as_str())];
        out.counter(
            &STATEMENT_EMBED_ROWS_SKIPPED_TOTAL,
            &labels,
            snap.rows_skipped_total,
        );
    }

    out.family(&STATEMENT_EMBED_ERRORS_TOTAL);
    for shard in shards {
        let snap = shard.statement_embed_metrics().snapshot();
        let shard_id = shard.shard_id().to_string();
        let labels = [("shard", shard_id.as_str())];
        out.counter(
            &STATEMENT_EMBED_ERRORS_TOTAL,
            &labels,
            snap.embed_errors_total,
        );
    }

    out.family(&STATEMENT_EMBED_BATCH_DURATION_SECONDS);
    for shard in shards {
        let snap = shard.statement_embed_metrics().snapshot();
        let shard_id = shard.shard_id().to_string();
        let labels = [("shard", shard_id.as_str())];
        out.histogram(
            &STATEMENT_EMBED_BATCH_DURATION_SECONDS,
            &labels,
            &snap.batch_duration_seconds,
        );
    }
}

/// Per-shard ConfidenceSweepWorker metric family. The handle is wired on
/// every shard (no `Option` dispatch like the channel-driven workers), so a
/// family sitting at zero means the sweep found no drift to write or the
/// operator disabled the worker — not that the shard is missing.
///
/// `last_avg_drift` is the lever for the sweep's own cost: a drift that stays
/// high while `rows_updated_total` climbs is evidence the sweep is chasing
/// confidence it cannot converge on.
pub fn emit_confidence_sweep_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&CONFIDENCE_SWEEP_CYCLES_TOTAL);
    for shard in shards {
        let snap = shard.confidence_sweep_metrics().snapshot();
        let shard_id = shard.shard_id().to_string();
        let labels = [("shard", shard_id.as_str())];
        out.counter(&CONFIDENCE_SWEEP_CYCLES_TOTAL, &labels, snap.cycles_total);
    }

    out.family(&CONFIDENCE_SWEEP_ROWS_SWEPT_TOTAL);
    for shard in shards {
        let snap = shard.confidence_sweep_metrics().snapshot();
        let shard_id = shard.shard_id().to_string();
        let labels = [("shard", shard_id.as_str())];
        out.counter(
            &CONFIDENCE_SWEEP_ROWS_SWEPT_TOTAL,
            &labels,
            snap.rows_swept_total,
        );
    }

    out.family(&CONFIDENCE_SWEEP_ROWS_UPDATED_TOTAL);
    for shard in shards {
        let snap = shard.confidence_sweep_metrics().snapshot();
        let shard_id = shard.shard_id().to_string();
        let labels = [("shard", shard_id.as_str())];
        out.counter(
            &CONFIDENCE_SWEEP_ROWS_UPDATED_TOTAL,
            &labels,
            snap.rows_updated_total,
        );
    }

    out.family(&CONFIDENCE_SWEEP_LAST_AVG_DRIFT);
    for shard in shards {
        let snap = shard.confidence_sweep_metrics().snapshot();
        let shard_id = shard.shard_id().to_string();
        let labels = [("shard", shard_id.as_str())];
        out.gauge_f64(
            &CONFIDENCE_SWEEP_LAST_AVG_DRIFT,
            &labels,
            f64::from(snap.last_avg_drift),
        );
    }

    out.family(&CONFIDENCE_SWEEP_CYCLE_DURATION_SECONDS);
    for shard in shards {
        let snap = shard.confidence_sweep_metrics().snapshot();
        let shard_id = shard.shard_id().to_string();
        let labels = [("shard", shard_id.as_str())];
        out.histogram(
            &CONFIDENCE_SWEEP_CYCLE_DURATION_SECONDS,
            &labels,
            &snap.duration_seconds,
        );
    }
}

/// Per-shard LLM extractor-cache sweeper metric family. The sweeper is
/// registered only on a shard that opened an LLM cache and has the worker
/// enabled, so `sweeps_total` standing still is a sweeper that is not running
/// and `rows_removed_total` standing still under a rising `sweeps_total` is a
/// cache with nothing expired. Same `Option` dispatch as the channel-driven
/// workers: a handle with no family emits no rows.
pub fn emit_llm_cache_sweep_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&LLM_CACHE_SWEEPS_TOTAL);
    for shard in shards {
        if let Some(m) = shard.llm_cache_sweep_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(&LLM_CACHE_SWEEPS_TOTAL, &labels, m.snapshot().sweeps_total);
        }
    }

    out.family(&LLM_CACHE_ROWS_REMOVED_TOTAL);
    for shard in shards {
        if let Some(m) = shard.llm_cache_sweep_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(
                &LLM_CACHE_ROWS_REMOVED_TOTAL,
                &labels,
                m.snapshot().rows_removed_total,
            );
        }
    }

    out.family(&LLM_CACHE_SWEEP_DURATION_SECONDS);
    for shard in shards {
        if let Some(m) = shard.llm_cache_sweep_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.histogram(
                &LLM_CACHE_SWEEP_DURATION_SECONDS,
                &labels,
                &m.snapshot().sweep_duration_seconds,
            );
        }
    }
}

/// Per-shard ExtractorWorker metric family. Same dispatch
/// shape as [`emit_auto_edge_metrics`].
pub fn emit_extractor_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&EXTRACTOR_DROPS_TOTAL);
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(&EXTRACTOR_DROPS_TOTAL, &labels, m.snapshot().drops_total);
        }
    }

    out.family(&EXTRACTOR_HINTS_SENT_TOTAL);
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(
                &EXTRACTOR_HINTS_SENT_TOTAL,
                &labels,
                m.snapshot().hints_sent_total,
            );
        }
    }

    out.family(&EXTRACTOR_HYPE_DEADLINE_DEFERRALS_TOTAL);
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(
                &EXTRACTOR_HYPE_DEADLINE_DEFERRALS_TOTAL,
                &labels,
                m.snapshot().hype_deadline_deferrals_total,
            );
        }
    }

    out.family(&EXTRACTOR_HYPE_DEADLINE_TIMEOUTS_TOTAL);
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(
                &EXTRACTOR_HYPE_DEADLINE_TIMEOUTS_TOTAL,
                &labels,
                m.snapshot().hype_deadline_timeouts_total,
            );
        }
    }

    out.family(&EXTRACTOR_APPLY_DROPPED_TOTAL);
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let snap = m.snapshot();
            for (reason, count) in snap.apply_dropped_total {
                let shard_id = shard.shard_id().to_string();
                let labels = [("shard", shard_id.as_str()), ("reason", reason.as_str())];
                out.counter(&EXTRACTOR_APPLY_DROPPED_TOTAL, &labels, count);
            }
        }
    }

    out.family(&EXTRACTOR_PREDICATE_CONSOLIDATED_TOTAL);
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let snap = m.snapshot();
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(
                &EXTRACTOR_PREDICATE_CONSOLIDATED_TOTAL,
                &labels,
                snap.predicate_consolidated_total,
            );
        }
    }

    out.family(&EXTRACTOR_ITEMS_WRITTEN_TOTAL);
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let snap = m.snapshot();
            for (i, &label) in brain_ops::ITEM_KIND_LABELS.iter().enumerate() {
                let shard_id = shard.shard_id().to_string();
                let labels = [("shard", shard_id.as_str()), ("item_kind", label)];
                out.counter(
                    &EXTRACTOR_ITEMS_WRITTEN_TOTAL,
                    &labels,
                    snap.items_written_total[i],
                );
            }
        }
    }

    out.family(&EXTRACTOR_LLM_MICRO_USD_SPENT_TOTAL);
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.counter(
                &EXTRACTOR_LLM_MICRO_USD_SPENT_TOTAL,
                &labels,
                m.snapshot().llm_micro_usd_spent_total,
            );
        }
    }

    out.family(&EXTRACTOR_CYCLE_DURATION_SECONDS);
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let shard_id = shard.shard_id().to_string();
            let labels = [("shard", shard_id.as_str())];
            out.histogram(
                &EXTRACTOR_CYCLE_DURATION_SECONDS,
                &labels,
                &m.snapshot().cycle_duration_seconds,
            );
        }
    }

    out.family(&EXTRACTOR_TIER_RUNS_TOTAL);
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let snap = m.snapshot();
            for (tier_idx, &tier) in brain_ops::TIER_LABELS.iter().enumerate() {
                for (status_idx, &status) in brain_ops::TIER_STATUS_LABELS.iter().enumerate() {
                    let shard_id = shard.shard_id().to_string();
                    let labels = [
                        ("shard", shard_id.as_str()),
                        ("tier", tier),
                        ("status", status),
                    ];
                    let idx = tier_idx * brain_ops::TIER_STATUS_LABELS.len() + status_idx;
                    out.counter(
                        &EXTRACTOR_TIER_RUNS_TOTAL,
                        &labels,
                        snap.tier_runs_total[idx],
                    );
                }
            }
        }
    }

    out.family(&EXTRACTOR_RESOLVER_OUTCOME_TOTAL);
    for shard in shards {
        if let Some(m) = shard.extractor_metrics() {
            let snap = m.snapshot();
            for (i, &tier) in brain_ops::RESOLVER_OUTCOME_LABELS.iter().enumerate() {
                let shard_id = shard.shard_id().to_string();
                let labels = [("shard", shard_id.as_str()), ("tier", tier)];
                out.counter(
                    &EXTRACTOR_RESOLVER_OUTCOME_TOTAL,
                    &labels,
                    snap.resolver_outcome_total[i],
                );
            }
        }
    }
}
