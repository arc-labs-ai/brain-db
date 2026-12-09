use brain_core::ShardId;
use brain_ops::metrics::{
    RecallStageMetricsSnapshot, RefusalReason, ENCODE_STAGE_LABELS, RECALL_STAGE_LABELS,
    REFUSAL_OP_LABELS, REFUSAL_REASON_LABELS,
};
use brain_telemetry::prometheus::{Exposition, Family, Kind};

use crate::connection::ConnectionMetrics;
use crate::shard::{RegistrySample, ShardHandle};
use tracing::warn;

const SPACE_SLOTS: Family = Family {
    name: "brain_space_slots",
    help: "Space registry slots by state.",
    kind: Kind::Gauge,
};

const SPACE_RESIDENT_RESERVED_BYTES: Family = Family {
    name: "brain_space_resident_reserved_bytes",
    help: "Bytes the space residency ledger holds for resident and draining spaces.",
    kind: Kind::Gauge,
};

const SPACE_WRITE_QUEUE_DEPTH_MAX: Family = Family {
    name: "brain_space_write_queue_depth_max",
    help: "Admitted, unanswered jobs on the shard's deepest space write lane.",
    kind: Kind::Gauge,
};

const SPACE_COLD_OPENS_TOTAL: Family = Family {
    name: "brain_space_cold_opens_total",
    help: "Spaces opened from cold into the registry.",
    kind: Kind::Counter,
};

const SPACE_EVICTIONS_TOTAL: Family = Family {
    name: "brain_space_evictions_total",
    help: "Idle spaces evicted from the registry to make room.",
    kind: Kind::Counter,
};

const SPACE_SLOT_FAULTS_TOTAL: Family = Family {
    name: "brain_space_slot_faults_total",
    help: "Space slots faulted until restart replays them.",
    kind: Kind::Counter,
};

const SPACE_WRITE_BACKPRESSURE_TOTAL: Family = Family {
    name: "brain_space_write_backpressure_total",
    help: "Space operations refused with backpressure, by cause.",
    kind: Kind::Counter,
};

const SPACE_RETIREMENTS_TOTAL: Family = Family {
    name: "brain_space_retirements_total",
    help: "Space retirements by SPACE_DELETE, by how they ended.",
    kind: Kind::Counter,
};

const SPACE_WRITE_WAIT_SECONDS: Family = Family {
    name: "brain_space_write_wait_seconds",
    help: "Seconds a space write lane job waited between admission and its start.",
    kind: Kind::Histogram,
};

const SPACE_WRITE_SERVICE_SECONDS: Family = Family {
    name: "brain_space_write_service_seconds",
    help: "Seconds a space write lane job ran, from its start to its answer.",
    kind: Kind::Histogram,
};

const SPACE_WRITE_APPEND_SECONDS: Family = Family {
    name: "brain_space_write_append_seconds",
    help: "Seconds of one space write lane WAL append, fsync included.",
    kind: Kind::Histogram,
};

const SPACE_RETIRE_SECONDS: Family = Family {
    name: "brain_space_retire_seconds",
    help: "Seconds from a SPACE_DELETE's durable record to its space leaving the registry.",
    kind: Kind::Histogram,
};

const RETRIEVER_INVOCATIONS_TOTAL: Family = Family {
    name: "brain_retriever_invocations_total",
    help: "Times each retriever lane was invoked while serving a recall.",
    kind: Kind::Counter,
};

const RETRIEVER_CANDIDATES_TOTAL: Family = Family {
    name: "brain_retriever_candidates_total",
    help: "Candidates each retriever lane returned across served recalls.",
    kind: Kind::Counter,
};

const RETRIEVER_LATENCY_MS: Family = Family {
    name: "brain_retriever_latency_ms",
    help: "Per-retriever lane wall-clock latency histogram (milliseconds).",
    kind: Kind::Histogram,
};

const WRITER_SUBMIT_TOTAL: Family = Family {
    name: "brain_writer_submit_total",
    help: "Phases submitted through the unified write path, by outcome.",
    kind: Kind::Counter,
};

const WRITER_WAL_SKIP_TOTAL: Family = Family {
    name: "brain_writer_wal_skip_total",
    help: "Phases elided from the WAL append because they map to no WAL payload (durability via redb only).",
    kind: Kind::Counter,
};

const WRITER_APPLY_ERRORS_TOTAL: Family = Family {
    name: "brain_writer_apply_errors_total",
    help: "Phase apply failures, by phase and error kind.",
    kind: Kind::Counter,
};

const WRITER_IDEMPOTENCY_TOTAL: Family = Family {
    name: "brain_writer_idempotency_total",
    help: "Idempotency-cache lookups on the write path, by outcome.",
    kind: Kind::Counter,
};

const WRITER_SUBMIT_DURATION_SECONDS: Family = Family {
    name: "brain_writer_submit_duration_seconds",
    help: "End-to-end submit duration observed once per phase in the write.",
    kind: Kind::Histogram,
};

const WRITER_STAGE_DURATION_MS: Family = Family {
    name: "brain_writer_stage_duration_ms",
    help: "Per-stage wall-clock latency of the synchronous write (ack) path, in milliseconds.",
    kind: Kind::Histogram,
};

const ENCODE_STAGE_DURATION_MS: Family = Family {
    name: "brain_encode_stage_duration_ms",
    help: "Native ENCODE stage duration in milliseconds.",
    kind: Kind::Histogram,
};

const RECALL_STAGE_DURATION_MS: Family = Family {
    name: "brain_recall_stage_duration_ms",
    help: "Native RECALL stage duration in milliseconds.",
    kind: Kind::Histogram,
};

const RECALL_ROWS_SCANNED_TOTAL: Family = Family {
    name: "brain_recall_rows_scanned_total",
    help: "Rows scanned by native RECALL.",
    kind: Kind::Counter,
};

const POSTINGS_REBUILD_TOTAL: Family = Family {
    name: "brain_postings_rebuild_total",
    help: "Postings rebuilds during native RECALL.",
    kind: Kind::Counter,
};

const POSTINGS_REBUILD_DURATION_MS: Family = Family {
    name: "brain_postings_rebuild_duration_ms",
    help: "Postings rebuild duration in milliseconds.",
    kind: Kind::Histogram,
};

const REFUSALS_TOTAL: Family = Family {
    name: "brain_refusals_total",
    help: "Shard refusals by reason and operation.",
    kind: Kind::Counter,
};

const CONNECTION_REFUSALS_TOTAL: Family = Family {
    name: "brain_connection_refusals_total",
    help: "Connection refusals by reason and operation.",
    kind: Kind::Counter,
};

const SHARD_QUEUE_DEPTH: Family = Family {
    name: "brain_shard_queue_depth",
    help: "Requests queued for shard dispatch.",
    kind: Kind::Gauge,
};

const SHARD_ACTIVE_TASKS: Family = Family {
    name: "brain_shard_active_tasks",
    help: "Admitted shard tasks holding a dispatch permit.",
    kind: Kind::Gauge,
};

const SHARD_DISPATCH_WAIT_MS: Family = Family {
    name: "brain_shard_dispatch_wait_ms",
    help: "Wait to send a request into the shard dispatch queue, in milliseconds.",
    kind: Kind::Histogram,
};

const SHARD_ADMISSION_WAIT_MS: Family = Family {
    name: "brain_shard_admission_wait_ms",
    help: "Wait for a shard dispatch permit, in milliseconds.",
    kind: Kind::Histogram,
};

const QUERY_TOTAL: Family = Family {
    name: "brain_query_total",
    help: "Recalls served.",
    kind: Kind::Counter,
};

const QUERY_RERANK_INVOKED_TOTAL: Family = Family {
    name: "brain_query_rerank_invoked_total",
    help: "Recalls where the cross-encoder rerank stage reordered the fused list.",
    kind: Kind::Counter,
};

const QUERY_OUTCOME_TOTAL: Family = Family {
    name: "brain_query_outcome_total",
    help: "Served recalls by answer shape (single / many / none).",
    kind: Kind::Counter,
};

const QUERY_LATENCY_MS: Family = Family {
    name: "brain_query_latency_ms",
    help: "End-to-end recall latency histogram (milliseconds).",
    kind: Kind::Histogram,
};

const QUERY_FUSION_K: Family = Family {
    name: "brain_query_fusion_k",
    help: "Effective adaptive fusion-k the engine fused at, per served recall (histogram).",
    kind: Kind::Histogram,
};

const READ_DEGRADED_ROWS_TOTAL: Family = Family {
    name: "brain_read_degraded_rows_total",
    help: "Rows a read path returned with a part it could not resolve, by reason.",
    kind: Kind::Counter,
};

/// Emits per-shard retriever counters and latency histograms in label order.
pub fn emit_retriever_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&RETRIEVER_INVOCATIONS_TOTAL);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let snap = shard.retriever_metrics().snapshot();
        for (idx, retriever) in brain_ops::RETRIEVER_LABELS.iter().enumerate() {
            out.counter(
                &RETRIEVER_INVOCATIONS_TOTAL,
                &[("shard", &shard_id), ("retriever", retriever)],
                snap.invocations_total[idx],
            );
        }
    }

    out.family(&RETRIEVER_CANDIDATES_TOTAL);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let snap = shard.retriever_metrics().snapshot();
        for (idx, retriever) in brain_ops::RETRIEVER_LABELS.iter().enumerate() {
            out.counter(
                &RETRIEVER_CANDIDATES_TOTAL,
                &[("shard", &shard_id), ("retriever", retriever)],
                snap.candidates_total[idx],
            );
        }
    }

    out.family(&RETRIEVER_LATENCY_MS);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let snap = shard.retriever_metrics().snapshot();
        for (idx, retriever) in brain_ops::RETRIEVER_LABELS.iter().enumerate() {
            out.histogram(
                &RETRIEVER_LATENCY_MS,
                &[("shard", &shard_id), ("retriever", retriever)],
                &snap.latency_ms[idx],
            );
        }
    }
}

/// Emits writer counters and histograms from one snapshot per shard.
pub fn emit_writer_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    let snaps: Vec<_> = shards
        .iter()
        .map(|s| (s.shard_id(), s.writer_metrics().snapshot()))
        .collect();

    out.family(&WRITER_SUBMIT_TOTAL);
    for (shard_id, snap) in &snaps {
        let shard_id = shard_id.to_string();
        for phase in &snap.by_phase {
            for (outcome, count) in [
                ("ok", phase.submit_ok),
                ("err", phase.submit_err),
                ("conflict", phase.submit_conflict),
            ] {
                out.counter(
                    &WRITER_SUBMIT_TOTAL,
                    &[
                        ("shard", &shard_id),
                        ("phase", phase.phase),
                        ("outcome", outcome),
                    ],
                    count,
                );
            }
        }
    }

    out.family(&WRITER_WAL_SKIP_TOTAL);
    for (shard_id, snap) in &snaps {
        let shard_id = shard_id.to_string();
        for phase in &snap.by_phase {
            out.counter(
                &WRITER_WAL_SKIP_TOTAL,
                &[("shard", &shard_id), ("phase", phase.phase)],
                phase.wal_skip,
            );
        }
    }

    out.family(&WRITER_APPLY_ERRORS_TOTAL);
    for (shard_id, snap) in &snaps {
        let shard_id = shard_id.to_string();
        for err in &snap.apply_errors {
            out.counter(
                &WRITER_APPLY_ERRORS_TOTAL,
                &[
                    ("shard", &shard_id),
                    ("phase", err.phase),
                    ("error", err.error),
                ],
                err.count,
            );
        }
    }

    out.family(&WRITER_IDEMPOTENCY_TOTAL);
    for (shard_id, snap) in &snaps {
        let shard_id = shard_id.to_string();
        for (outcome, count) in [
            ("hit", snap.idempotency_hit),
            ("miss", snap.idempotency_miss),
            ("conflict", snap.idempotency_conflict),
        ] {
            out.counter(
                &WRITER_IDEMPOTENCY_TOTAL,
                &[("shard", &shard_id), ("outcome", outcome)],
                count,
            );
        }
    }

    out.family(&WRITER_SUBMIT_DURATION_SECONDS);
    for (shard_id, snap) in &snaps {
        let shard_id = shard_id.to_string();
        for phase in &snap.by_phase {
            out.histogram(
                &WRITER_SUBMIT_DURATION_SECONDS,
                &[("shard", &shard_id), ("phase", phase.phase)],
                &phase.submit_duration_seconds,
            );
        }
    }
}

/// Emits a latency histogram for each synchronous write stage on each shard.
pub fn emit_write_stage_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&WRITER_STAGE_DURATION_MS);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let snap = shard.writer_metrics().snapshot();
        for (idx, stage) in brain_ops::WRITE_STAGE_LABELS.iter().enumerate() {
            out.histogram(
                &WRITER_STAGE_DURATION_MS,
                &[("shard", &shard_id), ("stage", stage)],
                &snap.stages.latency_ms[idx],
            );
        }
    }
}

/// Emits ENCODE stage latency histograms per shard.
pub fn emit_encode_stage_duration_ms(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&ENCODE_STAGE_DURATION_MS);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let snap = shard.encode_stage_metrics().snapshot();
        for (stage, latency) in ENCODE_STAGE_LABELS.iter().zip(&snap.latency_ms) {
            out.histogram(
                &ENCODE_STAGE_DURATION_MS,
                &[("shard", &shard_id), ("stage", stage)],
                latency,
            );
        }
    }
}

/// Emits RECALL stage latency histograms from the supplied shard snapshots.
pub fn emit_recall_stage_duration_ms(
    out: &mut Exposition,
    snapshots: &[(ShardId, RecallStageMetricsSnapshot)],
) {
    out.family(&RECALL_STAGE_DURATION_MS);
    for (shard_id, snap) in snapshots {
        let shard_id = shard_id.to_string();
        for (stage, latency) in RECALL_STAGE_LABELS.iter().zip(&snap.latency_ms) {
            out.histogram(
                &RECALL_STAGE_DURATION_MS,
                &[("shard", &shard_id), ("stage", stage)],
                latency,
            );
        }
    }
}

/// Emits RECALL scan counters from the supplied shard snapshots.
pub fn emit_recall_rows_scanned_total(
    out: &mut Exposition,
    snapshots: &[(ShardId, RecallStageMetricsSnapshot)],
) {
    out.family(&RECALL_ROWS_SCANNED_TOTAL);
    for (shard_id, snap) in snapshots {
        let shard_id = shard_id.to_string();
        out.counter(
            &RECALL_ROWS_SCANNED_TOTAL,
            &[("shard", &shard_id)],
            snap.rows_scanned_total,
        );
    }
}

/// Emits postings rebuild counters from the supplied shard snapshots.
pub fn emit_postings_rebuild_total(
    out: &mut Exposition,
    snapshots: &[(ShardId, RecallStageMetricsSnapshot)],
) {
    out.family(&POSTINGS_REBUILD_TOTAL);
    for (shard_id, snap) in snapshots {
        let shard_id = shard_id.to_string();
        out.counter(
            &POSTINGS_REBUILD_TOTAL,
            &[("shard", &shard_id)],
            snap.postings_rebuild_total,
        );
    }
}

/// Emits postings rebuild latency histograms from the supplied shard snapshots.
pub fn emit_postings_rebuild_duration_ms(
    out: &mut Exposition,
    snapshots: &[(ShardId, RecallStageMetricsSnapshot)],
) {
    out.family(&POSTINGS_REBUILD_DURATION_MS);
    for (shard_id, snap) in snapshots {
        let shard_id = shard_id.to_string();
        out.histogram(
            &POSTINGS_REBUILD_DURATION_MS,
            &[("shard", &shard_id)],
            &snap.postings_rebuild_duration,
        );
    }
}

/// Emits shard refusal counters by reason and operation.
pub fn emit_refusals_total(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&REFUSALS_TOTAL);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let snap = shard.refusal_metrics().snapshot();
        for reason in [RefusalReason::OwnerBusy, RefusalReason::ScanBudget] {
            let reason_idx = reason as usize;
            let reason = REFUSAL_REASON_LABELS[reason_idx];
            for (op, total) in REFUSAL_OP_LABELS.iter().zip(snap.totals[reason_idx]) {
                out.counter(
                    &REFUSALS_TOTAL,
                    &[("shard", &shard_id), ("reason", reason), ("op", op)],
                    total,
                );
            }
        }
    }
}

/// Emits connection refusal counters by operation.
pub fn emit_connection_refusals_total(out: &mut Exposition, connections: &ConnectionMetrics) {
    out.family(&CONNECTION_REFUSALS_TOTAL);
    let reason_idx = RefusalReason::StreamLimit as usize;
    let reason = REFUSAL_REASON_LABELS[reason_idx];
    let totals = connections
        .refusal_metrics()
        .map_or([0; REFUSAL_OP_LABELS.len()], |metrics| {
            metrics.snapshot().totals[reason_idx]
        });
    for (op, total) in REFUSAL_OP_LABELS.iter().zip(totals) {
        out.counter(
            &CONNECTION_REFUSALS_TOTAL,
            &[("reason", reason), ("op", op)],
            total,
        );
    }
}

/// Emits the dispatch queue depth for each shard.
pub fn emit_shard_queue_depth(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&SHARD_QUEUE_DEPTH);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        out.gauge_u64(
            &SHARD_QUEUE_DEPTH,
            &[("shard", &shard_id)],
            shard.queue_depth() as u64,
        );
    }
}

/// Emits the active task count for each shard.
pub fn emit_shard_active_tasks(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&SHARD_ACTIVE_TASKS);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        out.gauge_u64(
            &SHARD_ACTIVE_TASKS,
            &[("shard", &shard_id)],
            shard.active_tasks() as u64,
        );
    }
}

/// Emits dispatch queue wait histograms per shard.
pub fn emit_shard_dispatch_wait_ms(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&SHARD_DISPATCH_WAIT_MS);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        out.histogram(
            &SHARD_DISPATCH_WAIT_MS,
            &[("shard", &shard_id)],
            &shard.dispatch_wait().snapshot(),
        );
    }
}

/// Emits dispatch permit wait histograms per shard.
pub fn emit_shard_admission_wait_ms(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&SHARD_ADMISSION_WAIT_MS);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        out.histogram(
            &SHARD_ADMISSION_WAIT_MS,
            &[("shard", &shard_id)],
            &shard.admission_wait().snapshot(),
        );
    }
}

/// Emits per-shard recall counters and histograms.
pub fn emit_query_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&QUERY_TOTAL);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let snap = shard.query_metrics().snapshot();
        out.counter(&QUERY_TOTAL, &[("shard", &shard_id)], snap.total);
    }

    out.family(&QUERY_RERANK_INVOKED_TOTAL);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let snap = shard.query_metrics().snapshot();
        out.counter(
            &QUERY_RERANK_INVOKED_TOTAL,
            &[("shard", &shard_id)],
            snap.rerank_invoked_total,
        );
    }

    out.family(&QUERY_OUTCOME_TOTAL);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let snap = shard.query_metrics().snapshot();
        for (idx, outcome) in brain_ops::QUERY_OUTCOME_LABELS.iter().enumerate() {
            out.counter(
                &QUERY_OUTCOME_TOTAL,
                &[("shard", &shard_id), ("outcome", outcome)],
                snap.outcome_total[idx],
            );
        }
    }

    out.family(&QUERY_LATENCY_MS);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let snap = shard.query_metrics().snapshot();
        out.histogram(&QUERY_LATENCY_MS, &[("shard", &shard_id)], &snap.latency_ms);
    }

    out.family(&QUERY_FUSION_K);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let snap = shard.query_metrics().snapshot();
        out.histogram(&QUERY_FUSION_K, &[("shard", &shard_id)], &snap.fusion_k);
    }
}

/// Emits process-wide degraded-row counts by reason.
pub fn emit_read_degrade_metrics(out: &mut Exposition) {
    let snap = brain_ops::metrics::read_degrade::global().snapshot();
    out.family(&READ_DEGRADED_ROWS_TOTAL);
    for (idx, reason) in brain_ops::metrics::read_degrade::READ_DEGRADE_REASON_LABELS
        .iter()
        .enumerate()
    {
        out.counter(
            &READ_DEGRADED_ROWS_TOTAL,
            &[("reason", reason)],
            snap.rows_total[idx],
        );
    }
}

/// Per-shard space registry families: slots by state, the residency
/// ledger's reserved bytes, the deepest write lane, the registry's counters
/// and its lane and retirement timings. Labels are `shard` plus a bounded
/// enum (`state`, `cause`, `outcome`); no series names a space.
///
/// A shard that does not answer emits no rows rather than zeros.
pub async fn emit_space_registry_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    let mut samples = Vec::with_capacity(shards.len());
    for shard in shards {
        let shard_id = shard.shard_id();
        match shard.space_registry_sample().await {
            Ok(sample) => samples.push((shard_id.to_string(), sample)),
            Err(e) => warn!(shard_id, error = %e, "space_registry_sample failed"),
        }
    }
    render_space_registry_metrics(out, &samples);
}

fn render_space_registry_metrics(out: &mut Exposition, samples: &[(String, RegistrySample)]) {
    out.family(&SPACE_SLOTS);
    for (shard, sample) in samples {
        for (state, count) in sample.slots() {
            out.gauge_u64(
                &SPACE_SLOTS,
                &[("shard", shard.as_str()), ("state", state)],
                count,
            );
        }
    }

    out.family(&SPACE_RESIDENT_RESERVED_BYTES);
    for (shard, sample) in samples {
        out.gauge_u64(
            &SPACE_RESIDENT_RESERVED_BYTES,
            &[("shard", shard.as_str())],
            sample.reserved_bytes(),
        );
    }

    out.family(&SPACE_WRITE_QUEUE_DEPTH_MAX);
    for (shard, sample) in samples {
        out.gauge_u64(
            &SPACE_WRITE_QUEUE_DEPTH_MAX,
            &[("shard", shard.as_str())],
            sample.max_lane_depth(),
        );
    }

    out.family(&SPACE_COLD_OPENS_TOTAL);
    for (shard, sample) in samples {
        out.counter(
            &SPACE_COLD_OPENS_TOTAL,
            &[("shard", shard.as_str())],
            sample.cold_opens(),
        );
    }

    out.family(&SPACE_EVICTIONS_TOTAL);
    for (shard, sample) in samples {
        out.counter(
            &SPACE_EVICTIONS_TOTAL,
            &[("shard", shard.as_str())],
            sample.evictions(),
        );
    }

    out.family(&SPACE_SLOT_FAULTS_TOTAL);
    for (shard, sample) in samples {
        out.counter(
            &SPACE_SLOT_FAULTS_TOTAL,
            &[("shard", shard.as_str())],
            sample.slot_faults(),
        );
    }

    out.family(&SPACE_WRITE_BACKPRESSURE_TOTAL);
    for (shard, sample) in samples {
        for (cause, count) in sample.backpressure() {
            out.counter(
                &SPACE_WRITE_BACKPRESSURE_TOTAL,
                &[("shard", shard.as_str()), ("cause", cause)],
                count,
            );
        }
    }

    out.family(&SPACE_RETIREMENTS_TOTAL);
    for (shard, sample) in samples {
        for (outcome, count) in sample.retirements() {
            out.counter(
                &SPACE_RETIREMENTS_TOTAL,
                &[("shard", shard.as_str()), ("outcome", outcome)],
                count,
            );
        }
    }

    out.family(&SPACE_WRITE_WAIT_SECONDS);
    for (shard, sample) in samples {
        out.histogram(
            &SPACE_WRITE_WAIT_SECONDS,
            &[("shard", shard.as_str())],
            sample.write_wait(),
        );
    }

    out.family(&SPACE_WRITE_SERVICE_SECONDS);
    for (shard, sample) in samples {
        out.histogram(
            &SPACE_WRITE_SERVICE_SECONDS,
            &[("shard", shard.as_str())],
            sample.write_service(),
        );
    }

    out.family(&SPACE_WRITE_APPEND_SECONDS);
    for (shard, sample) in samples {
        out.histogram(
            &SPACE_WRITE_APPEND_SECONDS,
            &[("shard", shard.as_str())],
            sample.write_append(),
        );
    }

    out.family(&SPACE_RETIRE_SECONDS);
    for (shard, sample) in samples {
        out.histogram(
            &SPACE_RETIRE_SECONDS,
            &[("shard", shard.as_str())],
            sample.retire(),
        );
    }
}
