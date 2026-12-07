//! Top-level Prometheus body assembler.
//!
//! [`format()`] is the single entry point. Walks the supplied
//! [`Snapshot`] and produces the full `/metrics` body in a stable
//! order so dashboards / regex-based smoke tests stay deterministic.
//!
//! `Snapshot` is constructed by `admin::AdminState::metrics_snapshot`.
//! The indirection keeps `metrics::*` from depending on `admin::*`,
//! which matters for integration tests that mount metrics but not
//! admin (e.g. dispatch / connection / subscribe).

use std::sync::atomic::Ordering;
use std::time::Instant;

use brain_llm::call_metrics;
use brain_storage::io_metrics_snapshot;
use brain_telemetry::prometheus::{Exposition, Family, Kind};

use super::process::ProcessSnapshot;
use super::request::{RequestMetrics, OP_LABELS, STATUS_LABELS};
use crate::config::Config;
use crate::connection::ConnectionMetrics;
use crate::shard::ShardHandle;

mod pipeline;
mod resources;
mod workers;

use pipeline::{
    emit_connection_refusals_total, emit_encode_stage_duration_ms,
    emit_postings_rebuild_duration_ms, emit_postings_rebuild_total, emit_query_metrics,
    emit_read_degrade_metrics, emit_recall_rows_scanned_total, emit_recall_stage_duration_ms,
    emit_refusals_total, emit_retriever_metrics, emit_shard_active_tasks,
    emit_shard_admission_wait_ms, emit_shard_dispatch_wait_ms, emit_shard_queue_depth,
    emit_write_stage_metrics, emit_writer_metrics,
};
use resources::{
    emit_disk_bytes_total, emit_disk_page_bytes_total, emit_embed_cache_metrics,
    emit_fsync_duration_ms, emit_fsync_total, emit_hnsw_counts, emit_memory_bytes,
    emit_provider_bytes_total, emit_provider_call_duration_ms, emit_provider_calls_total,
    emit_provider_tokens_total, emit_shard_runtime_metrics, emit_storage_commit_duration_ms,
    emit_storage_gauges,
};
use workers::{
    emit_auto_edge_metrics, emit_causal_edge_metrics, emit_confidence_sweep_metrics,
    emit_extraction_queue_gauges, emit_extractor_metrics, emit_llm_cache_sweep_metrics,
    emit_statement_embed_metrics, emit_temporal_edge_metrics, emit_worker_counters,
};

const TRACING_SPANS_DROPPED_TOTAL: Family = Family {
    name: "brain_tracing_spans_dropped_total",
    help: "Spans dropped because the OTLP export buffer was full.",
    kind: Kind::Counter,
};

const TRACING_EXPORT_ERRORS_TOTAL: Family = Family {
    name: "brain_tracing_export_errors_total",
    help: "OTLP export attempts that failed or timed out.",
    kind: Kind::Counter,
};

const BUILD_INFO: Family = Family {
    name: "brain_build_info",
    help: "Build information.",
    kind: Kind::Info,
};

const CONFIG_INFO: Family = Family {
    name: "brain_config_info",
    help: "Loaded config — knobs that affect runtime behaviour.",
    kind: Kind::Info,
};

const UP: Family = Family {
    name: "brain_up",
    help: "Server liveness; 1 if accepting requests.",
    kind: Kind::Gauge,
};

const SHARDS_TOTAL: Family = Family {
    name: "brain_shards_total",
    help: "Number of configured shards.",
    kind: Kind::Gauge,
};

const LLM_CALLS_IN_FLIGHT: Family = Family {
    name: "brain_llm_calls_in_flight",
    help: "Provider calls currently outstanding.",
    kind: Kind::Gauge,
};

const LLM_BYTES_IN_FLIGHT: Family = Family {
    name: "brain_llm_bytes_in_flight",
    help: "Request payload bytes currently outstanding across provider calls.",
    kind: Kind::Gauge,
};

const LLM_PEAK_CALLS_IN_FLIGHT: Family = Family {
    name: "brain_llm_peak_calls_in_flight",
    help: "Most provider calls ever outstanding at once, since start.",
    kind: Kind::Gauge,
};

const DERIVATION_ADMISSION_BUDGET_BYTES: Family = Family {
    name: "brain_derivation_admission_budget_bytes",
    help: "Bytes derivation may hold at once, across BOTH in-flight provider payloads and prepared context.",
    kind: Kind::Gauge,
};

const DERIVATION_ADMISSION_AVAILABLE_BYTES: Family = Family {
    name: "brain_derivation_admission_available_bytes",
    help:
        "Budget still admittable right now; sustained zero means derivation is waiting on memory.",
    kind: Kind::Gauge,
};

const LLM_PEAK_BYTES_IN_FLIGHT: Family = Family {
    name: "brain_llm_peak_bytes_in_flight",
    help: "Most request payload bytes ever outstanding at once, since start.",
    kind: Kind::Gauge,
};

const DERIVATION_PREP_HOLDS_IN_FLIGHT: Family = Family {
    name: "brain_derivation_prep_holds_in_flight",
    help: "Prepared-context reservations currently outstanding.",
    kind: Kind::Gauge,
};

const DERIVATION_PREP_BYTES_IN_FLIGHT: Family = Family {
    name: "brain_derivation_prep_bytes_in_flight",
    help: "Bytes of prepared context (neighbour texts, candidate embeddings) currently held.",
    kind: Kind::Gauge,
};

const DERIVATION_PREP_PEAK_BYTES_IN_FLIGHT: Family = Family {
    name: "brain_derivation_prep_peak_bytes_in_flight",
    help: "Most prepared-context bytes ever held at once, since start.",
    kind: Kind::Gauge,
};

const DERIVATION_BYTES_IN_FLIGHT: Family = Family {
    name: "brain_derivation_bytes_in_flight",
    help: "Payload plus prepared-context bytes held together; this is what the admission budget bounds.",
    kind: Kind::Gauge,
};

const CONNECTIONS_ACTIVE: Family = Family {
    name: "brain_connections_active",
    help: "Currently in-flight client connections.",
    kind: Kind::Gauge,
};

const CONNECTIONS_TOTAL: Family = Family {
    name: "brain_connections_total",
    help: "Total accepted client connections since startup.",
    kind: Kind::Counter,
};

const CONNECTIONS_REJECTED_TOTAL: Family = Family {
    name: "brain_connections_rejected_total",
    help: "Connections shed at accept time by the admission gate (global or per-IP cap).",
    kind: Kind::Counter,
};

const CONNECTIONS_CLOSED_TOTAL: Family = Family {
    name: "brain_connections_closed_total",
    help: "Connections closed by reason.",
    kind: Kind::Counter,
};

const FRAME_SEND_TOTAL: Family = Family {
    name: "brain_frame_send_total",
    help: "Total outbound frames since startup.",
    kind: Kind::Counter,
};

const FRAME_RECV_TOTAL: Family = Family {
    name: "brain_frame_recv_total",
    help: "Total inbound frames since startup.",
    kind: Kind::Counter,
};

const FRAME_SIZE_BYTES: Family = Family {
    name: "brain_frame_size_bytes",
    help: "Per-frame wire size in bytes (header + payload), by direction.",
    kind: Kind::Histogram,
};

const PROCESS_CPU_SECONDS_TOTAL: Family = Family {
    name: "process_cpu_seconds_total",
    help: "Total process CPU time (user + system).",
    kind: Kind::Counter,
};

const PROCESS_MEMORY_RESIDENT_BYTES: Family = Family {
    name: "process_memory_resident_bytes",
    help: "Resident set size (RSS) of the process.",
    kind: Kind::Gauge,
};

const PROCESS_MEMORY_VIRTUAL_BYTES: Family = Family {
    name: "process_memory_virtual_bytes",
    help: "Virtual memory size of the process.",
    kind: Kind::Gauge,
};

const PROCESS_OPEN_FDS: Family = Family {
    name: "process_open_fds",
    help: "Open file descriptors.",
    kind: Kind::Gauge,
};

const PROCESS_MEMORY_RSS_ANON_BYTES: Family = Family {
    name: "process_memory_rss_anon_bytes",
    help: "Anonymous resident memory in bytes.",
    kind: Kind::Gauge,
};

const PROCESS_MEMORY_RSS_FILE_BYTES: Family = Family {
    name: "process_memory_rss_file_bytes",
    help: "File-backed resident memory in bytes.",
    kind: Kind::Gauge,
};

const PROCESS_MEMORY_RSS_SHMEM_BYTES: Family = Family {
    name: "process_memory_rss_shmem_bytes",
    help: "Shared resident memory in bytes.",
    kind: Kind::Gauge,
};

const PROCESS_UPTIME_SECONDS: Family = Family {
    name: "process_uptime_seconds",
    help: "Process uptime since admin server start.",
    kind: Kind::Counter,
};

const PROCESS_START_TIME_SECONDS: Family = Family {
    name: "process_start_time_seconds",
    help: "Unix timestamp of process start (seconds).",
    kind: Kind::Gauge,
};

const REQUEST_TOTAL: Family = Family {
    name: "brain_request_total",
    help: "Total requests by operation and terminal status.",
    kind: Kind::Counter,
};

const REQUEST_ACTIVE: Family = Family {
    name: "brain_request_active",
    help: "Requests currently in flight by operation.",
    kind: Kind::Gauge,
};

const REQUEST_DURATION_MS: Family = Family {
    name: "brain_request_duration_ms",
    help: "Request duration histogram (milliseconds) by operation.",
    kind: Kind::Histogram,
};

/// Compile-time build identifiers exposed via `brain_build_info`.
#[derive(Clone, Copy, Debug)]
pub struct BuildInfo {
    pub version: &'static str,
    pub git_commit: &'static str,
}

/// Loose-reference snapshot of everything the exposition reads.
/// Built by callers (e.g. `admin::AdminState::metrics_snapshot`) and
/// handed to [`format()`]. Borrows everything to avoid clones on the
/// scrape path.
pub struct Snapshot<'a> {
    pub build_info: BuildInfo,
    pub started_at: Instant,
    pub started_at_unix_secs: u64,
    pub shards: &'a [ShardHandle],
    pub connections: &'a ConnectionMetrics,
    pub request_metrics: &'a RequestMetrics,
    /// Read-only borrow of the loaded config, surfaces as
    /// `brain_config_info` labels.
    pub config: &'a Config,
}

/// Render the full `/metrics` body. Async because per-shard
/// scheduler snapshots are awaited via the same flume request-channel
/// the rest of the admin layer uses.
pub async fn format(snap: &Snapshot<'_>) -> String {
    let mut s = Exposition::with_capacity(4096);

    emit_build_info(&mut s, snap.build_info);
    emit_config_info(&mut s, snap.config);
    emit_up(&mut s);
    emit_shards_total(&mut s, snap.shards);
    emit_derivation_admission(&mut s);
    emit_connection_basic(&mut s, snap.connections);
    emit_process_uptime(&mut s, snap.started_at, snap.started_at_unix_secs);
    emit_process_resource(&mut s);
    emit_worker_counters(&mut s, snap.shards).await;
    let hnsw_counts = emit_hnsw_counts(&mut s, snap.shards).await;
    let redb_cache_bytes = emit_storage_gauges(&mut s, snap.shards).await;
    let embed_cache = brain_embed::cache_meter();
    emit_embed_cache_metrics(&mut s, &embed_cache);
    emit_memory_bytes(
        &mut s,
        embed_cache.bytes(),
        redb_cache_bytes,
        crate::classifier_weight_bytes(),
        brain_rerank::CrossEncoder::weight_bytes(),
        hnsw_counts,
    );
    emit_extraction_queue_gauges(&mut s, snap.shards).await;
    emit_request_metrics(&mut s, snap.request_metrics);
    emit_auto_edge_metrics(&mut s, snap.shards);
    emit_extractor_metrics(&mut s, snap.shards);
    emit_temporal_edge_metrics(&mut s, snap.shards);
    emit_causal_edge_metrics(&mut s, snap.shards);
    emit_statement_embed_metrics(&mut s, snap.shards);
    emit_confidence_sweep_metrics(&mut s, snap.shards);
    emit_llm_cache_sweep_metrics(&mut s, snap.shards);
    emit_retriever_metrics(&mut s, snap.shards);
    emit_query_metrics(&mut s, snap.shards);
    emit_read_degrade_metrics(&mut s);
    emit_writer_metrics(&mut s, snap.shards);
    emit_write_stage_metrics(&mut s, snap.shards);
    let recall_snapshots: Vec<_> = snap
        .shards
        .iter()
        .map(|shard| (shard.shard_id(), shard.recall_stage_metrics().snapshot()))
        .collect();
    emit_encode_stage_duration_ms(&mut s, snap.shards);
    emit_recall_stage_duration_ms(&mut s, &recall_snapshots);
    emit_recall_rows_scanned_total(&mut s, &recall_snapshots);
    emit_postings_rebuild_total(&mut s, &recall_snapshots);
    emit_postings_rebuild_duration_ms(&mut s, &recall_snapshots);
    emit_refusals_total(&mut s, snap.shards);
    emit_connection_refusals_total(&mut s, snap.connections);
    emit_shard_queue_depth(&mut s, snap.shards);
    emit_shard_active_tasks(&mut s, snap.shards);
    emit_shard_dispatch_wait_ms(&mut s, snap.shards);
    emit_shard_admission_wait_ms(&mut s, snap.shards);
    emit_tracing_metrics(&mut s);
    emit_shard_runtime_metrics(&mut s, snap.shards);
    let io = io_metrics_snapshot();
    emit_disk_bytes_total(&mut s, &io);
    emit_disk_page_bytes_total(&mut s, &io);
    emit_fsync_total(&mut s, &io);
    emit_fsync_duration_ms(&mut s, &io);
    emit_storage_commit_duration_ms(&mut s, &io);
    let provider = call_metrics::global().snapshot();
    emit_provider_calls_total(&mut s, &provider);
    emit_provider_call_duration_ms(&mut s, &provider);
    emit_provider_tokens_total(&mut s, &provider);
    emit_provider_bytes_total(&mut s, &provider);

    s.into_string()
}

fn emit_tracing_metrics(out: &mut Exposition) {
    let m = super::otel::global();
    out.family(&TRACING_SPANS_DROPPED_TOTAL);
    out.counter(&TRACING_SPANS_DROPPED_TOTAL, &[], m.spans_dropped.get());

    out.family(&TRACING_EXPORT_ERRORS_TOTAL);
    out.counter(&TRACING_EXPORT_ERRORS_TOTAL, &[], m.export_errors.get());
}

fn emit_build_info(out: &mut Exposition, info: BuildInfo) {
    out.family(&BUILD_INFO);
    out.info(
        &BUILD_INFO,
        &[("version", info.version), ("git_commit", info.git_commit)],
    );
}

fn emit_config_info(out: &mut Exposition, cfg: &Config) {
    out.family(&CONFIG_INFO);
    let shard_count = cfg.storage.shards().to_string();
    let arena_capacity_bytes = cfg.shard.arena_capacity_bytes.to_string();
    let hnsw_m = cfg.hnsw.m.to_string();
    out.info(
        &CONFIG_INFO,
        &[
            ("shard_count", &shard_count),
            ("arena_capacity_bytes", &arena_capacity_bytes),
            ("hnsw_m", &hnsw_m),
            ("embedder_model", cfg.embedder.model()),
        ],
    );
}

fn emit_up(out: &mut Exposition) {
    out.family(&UP);
    out.gauge_u64(&UP, &[], 1);
}

fn emit_shards_total(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&SHARDS_TOTAL);
    out.gauge_u64(&SHARDS_TOTAL, &[], shards.len() as u64);
}

/// Provider payload and prepared-context occupancy.
fn emit_derivation_admission(out: &mut Exposition) {
    let meter = brain_llm::inflight::global();
    out.family(&LLM_CALLS_IN_FLIGHT);
    out.gauge_u64(&LLM_CALLS_IN_FLIGHT, &[], meter.llm().holds() as u64);
    out.family(&LLM_BYTES_IN_FLIGHT);
    out.gauge_u64(&LLM_BYTES_IN_FLIGHT, &[], meter.llm().bytes());
    out.family(&LLM_PEAK_CALLS_IN_FLIGHT);
    out.gauge_u64(
        &LLM_PEAK_CALLS_IN_FLIGHT,
        &[],
        meter.llm().peak_holds() as u64,
    );
    let admission = brain_llm::admission::global();
    out.family(&DERIVATION_ADMISSION_BUDGET_BYTES);
    out.gauge_u64(
        &DERIVATION_ADMISSION_BUDGET_BYTES,
        &[],
        admission.budget_bytes(),
    );
    out.family(&DERIVATION_ADMISSION_AVAILABLE_BYTES);
    out.gauge_u64(
        &DERIVATION_ADMISSION_AVAILABLE_BYTES,
        &[],
        admission.available_bytes(),
    );
    out.family(&LLM_PEAK_BYTES_IN_FLIGHT);
    out.gauge_u64(&LLM_PEAK_BYTES_IN_FLIGHT, &[], meter.llm().peak_bytes());

    out.family(&DERIVATION_PREP_HOLDS_IN_FLIGHT);
    out.gauge_u64(
        &DERIVATION_PREP_HOLDS_IN_FLIGHT,
        &[],
        meter.prep().holds() as u64,
    );
    out.family(&DERIVATION_PREP_BYTES_IN_FLIGHT);
    out.gauge_u64(&DERIVATION_PREP_BYTES_IN_FLIGHT, &[], meter.prep().bytes());
    out.family(&DERIVATION_PREP_PEAK_BYTES_IN_FLIGHT);
    out.gauge_u64(
        &DERIVATION_PREP_PEAK_BYTES_IN_FLIGHT,
        &[],
        meter.prep().peak_bytes(),
    );
    out.family(&DERIVATION_BYTES_IN_FLIGHT);
    out.gauge_u64(&DERIVATION_BYTES_IN_FLIGHT, &[], meter.bytes());
}

fn emit_connection_basic(out: &mut Exposition, connections: &ConnectionMetrics) {
    // Connection counters are independent and a scrape accepts different read instants.
    out.family(&CONNECTIONS_ACTIVE);
    out.gauge_u64(
        &CONNECTIONS_ACTIVE,
        &[],
        connections.active.load(Ordering::Relaxed),
    );

    out.family(&CONNECTIONS_TOTAL);
    out.counter(
        &CONNECTIONS_TOTAL,
        &[],
        connections.total.load(Ordering::Relaxed),
    );

    out.family(&CONNECTIONS_REJECTED_TOTAL);
    out.counter(
        &CONNECTIONS_REJECTED_TOTAL,
        &[],
        connections.rejected.load(Ordering::Relaxed),
    );

    out.family(&CONNECTIONS_CLOSED_TOTAL);
    for (i, reason) in crate::connection::CLOSE_REASONS.iter().enumerate() {
        let v = connections.closed_by_reason[i].load(Ordering::Relaxed);
        out.counter(&CONNECTIONS_CLOSED_TOTAL, &[("reason", reason)], v);
    }

    out.family(&FRAME_SEND_TOTAL);
    out.counter(
        &FRAME_SEND_TOTAL,
        &[],
        connections.frame_send_total.load(Ordering::Relaxed),
    );

    out.family(&FRAME_RECV_TOTAL);
    out.counter(
        &FRAME_RECV_TOTAL,
        &[],
        connections.frame_recv_total.load(Ordering::Relaxed),
    );

    // Frame size histograms (raw-mode; `_sum` is the true byte
    // total).
    out.family(&FRAME_SIZE_BYTES);
    out.histogram(
        &FRAME_SIZE_BYTES,
        &[("direction", "send")],
        &connections.frame_send_bytes.snapshot(),
    );
    out.histogram(
        &FRAME_SIZE_BYTES,
        &[("direction", "recv")],
        &connections.frame_recv_bytes.snapshot(),
    );
}

/// `/proc/self`-derived resource metrics.
/// Sampled fresh on every scrape; missing fields are skipped so a
/// `/proc` access failure doesn't pollute dashboards with zeros.
fn emit_process_resource(out: &mut Exposition) {
    let snap = ProcessSnapshot::capture();

    if let Some(secs) = snap.cpu_seconds {
        out.family(&PROCESS_CPU_SECONDS_TOTAL);
        // Sub-second precision: write as decimal.
        out.gauge_f64(&PROCESS_CPU_SECONDS_TOTAL, &[], secs);
    }
    if let Some(bytes) = snap.memory_resident_bytes {
        out.family(&PROCESS_MEMORY_RESIDENT_BYTES);
        out.gauge_u64(&PROCESS_MEMORY_RESIDENT_BYTES, &[], bytes);
    }
    if let Some(bytes) = snap.memory_virtual_bytes {
        out.family(&PROCESS_MEMORY_VIRTUAL_BYTES);
        out.gauge_u64(&PROCESS_MEMORY_VIRTUAL_BYTES, &[], bytes);
    }
    if let Some(count) = snap.open_fds {
        out.family(&PROCESS_OPEN_FDS);
        out.gauge_u64(&PROCESS_OPEN_FDS, &[], count);
    }
    emit_process_rss_split(out, &snap);
}

fn emit_process_rss_split(out: &mut Exposition, snap: &ProcessSnapshot) {
    if let Some(bytes) = snap.memory_rss_anon_bytes {
        out.family(&PROCESS_MEMORY_RSS_ANON_BYTES);
        out.gauge_u64(&PROCESS_MEMORY_RSS_ANON_BYTES, &[], bytes);
    }
    if let Some(bytes) = snap.memory_rss_file_bytes {
        out.family(&PROCESS_MEMORY_RSS_FILE_BYTES);
        out.gauge_u64(&PROCESS_MEMORY_RSS_FILE_BYTES, &[], bytes);
    }
    if let Some(bytes) = snap.memory_rss_shmem_bytes {
        out.family(&PROCESS_MEMORY_RSS_SHMEM_BYTES);
        out.gauge_u64(&PROCESS_MEMORY_RSS_SHMEM_BYTES, &[], bytes);
    }
}

fn emit_process_uptime(out: &mut Exposition, started_at: Instant, started_at_unix_secs: u64) {
    let uptime_secs = started_at.elapsed().as_secs();
    out.family(&PROCESS_UPTIME_SECONDS);
    out.counter(&PROCESS_UPTIME_SECONDS, &[], uptime_secs);

    out.family(&PROCESS_START_TIME_SECONDS);
    out.gauge_u64(&PROCESS_START_TIME_SECONDS, &[], started_at_unix_secs);
}

/// Per-op request counters / in-flight gauge / duration
/// histogram. Cross-references `crate::metrics::request`.
fn emit_request_metrics(out: &mut Exposition, m: &RequestMetrics) {
    out.family(&REQUEST_TOTAL);
    for (op_idx, op) in OP_LABELS.iter().enumerate() {
        for (status_idx, status) in STATUS_LABELS.iter().enumerate() {
            out.counter(
                &REQUEST_TOTAL,
                &[("op", op), ("status", status)],
                m.total(op_idx, status_idx).get(),
            );
        }
    }

    out.family(&REQUEST_ACTIVE);
    for (op_idx, op) in OP_LABELS.iter().enumerate() {
        out.gauge_i64(&REQUEST_ACTIVE, &[("op", op)], m.active_gauge(op_idx).get());
    }

    out.family(&REQUEST_DURATION_MS);
    for (op_idx, op) in OP_LABELS.iter().enumerate() {
        out.histogram(
            &REQUEST_DURATION_MS,
            &[("op", op)],
            &m.duration(op_idx).snapshot(),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shard::ShardRequest;
    use brain_ops::{SubmitOutcome, WriteStage};
    use std::time::Duration;

    #[tokio::test]
    async fn disconnected_hnsw_shard_returns_zero_counts() {
        let (tx, rx) = flume::unbounded::<ShardRequest>();
        drop(rx);
        let shards = [ShardHandle::new_for_test(0, tx)];
        let mut out = Exposition::with_capacity(4096);
        let totals = emit_hnsw_counts(&mut out, &shards).await;

        assert_eq!(totals.node_count, 0);
        assert_eq!(totals.tombstone_count, 0);
        assert_eq!(totals.entity_node_count, 0);
        assert_eq!(totals.statement_node_count, 0);
        assert_eq!(totals.hype_node_count, 0);
        assert_eq!(totals.question_node_count, 0);
        assert_eq!(totals.space_graph_node_count, 0);
    }

    #[test]
    fn unavailable_rss_fields_are_omitted() {
        let mut out = Exposition::with_capacity(4096);
        emit_process_rss_split(
            &mut out,
            &ProcessSnapshot {
                memory_rss_file_bytes: Some(0),
                ..ProcessSnapshot::default()
            },
        );
        let out = out.into_string();
        assert!(out
            .lines()
            .any(|line| line == "process_memory_rss_file_bytes 0"));
        assert!(!out.contains("process_memory_rss_anon_bytes"));
        assert!(!out.contains("process_memory_rss_shmem_bytes"));
    }

    #[test]
    fn resource_metric_families_have_one_help_and_type_header() {
        let (tx, _rx) = flume::unbounded::<ShardRequest>();
        let shards = [ShardHandle::new_for_test(0, tx)];
        let mut out = Exposition::with_capacity(4096);
        emit_shard_runtime_metrics(&mut out, &shards);
        let io = io_metrics_snapshot();
        emit_disk_bytes_total(&mut out, &io);
        emit_disk_page_bytes_total(&mut out, &io);
        emit_fsync_total(&mut out, &io);
        emit_fsync_duration_ms(&mut out, &io);
        emit_storage_commit_duration_ms(&mut out, &io);
        let provider = call_metrics::global().snapshot();
        emit_provider_calls_total(&mut out, &provider);
        emit_provider_call_duration_ms(&mut out, &provider);
        emit_provider_tokens_total(&mut out, &provider);
        emit_provider_bytes_total(&mut out, &provider);
        let out = out.into_string();

        for (family, kind) in [
            ("brain_busy_seconds_total", "counter"),
            ("brain_executor_busy_seconds_total", "counter"),
            ("brain_executor_scheduler_runs_total", "counter"),
            ("brain_executor_tasks_executed_total", "counter"),
            ("brain_task_queue_runtime_seconds_total", "counter"),
            ("brain_disk_bytes_total", "counter"),
            ("brain_disk_page_bytes_total", "counter"),
            ("brain_fsync_total", "counter"),
            ("brain_fsync_duration_ms", "histogram"),
            ("brain_storage_commit_duration_ms", "histogram"),
            ("brain_provider_calls_total", "counter"),
            ("brain_provider_call_duration_ms", "histogram"),
            ("brain_provider_tokens_total", "counter"),
            ("brain_provider_bytes_total", "counter"),
        ] {
            let help = format!("# HELP {family} ");
            let type_prefix = format!("# TYPE {family} ");
            let mut type_lines = out.lines().filter(|line| line.starts_with(&type_prefix));
            assert_eq!(
                out.lines().filter(|line| line.starts_with(&help)).count(),
                1,
                "{family}"
            );
            let expected_type = format!("{type_prefix}{kind}");
            assert_eq!(type_lines.next(), Some(expected_type.as_str()));
            assert_eq!(type_lines.next(), None, "{family}");
        }

        assert!(out
            .lines()
            .any(|line| line == "brain_busy_seconds_total{shard=\"0\",work=\"op:encode\"} 0"));
    }

    /// Build a handle whose writer family already carries one of
    /// everything the ack path records, so the exposition has real
    /// numbers to render rather than an all-zero skeleton.
    fn shard_with_recorded_write() -> (ShardHandle, flume::Receiver<ShardRequest>) {
        let (tx, rx) = flume::unbounded::<ShardRequest>();
        let handle = ShardHandle::new_for_test(0, tx);
        let m = handle.writer_metrics();
        m.record_idempotency(brain_ops::IdempotencyOutcome::Miss);
        m.record_submit("upsert_memory", SubmitOutcome::Ok, Duration::from_millis(3));
        m.record_wal_skip("update_kind");
        m.record_apply_error("link", "not_found");
        m.stages()
            .record(WriteStage::WalAppend, Duration::from_micros(400));
        m.stages()
            .record(WriteStage::RedbCommit, Duration::from_micros(1_500));
        m.stages()
            .record(WriteStage::HnswInsert, Duration::from_micros(120));
        m.stages()
            .record(WriteStage::TantivyIndex, Duration::from_micros(3));
        m.stages()
            .record(WriteStage::RedbApply, Duration::from_micros(3_400));
        // The receiver rides back out so the request channel stays
        // connected for as long as the handle under test lives.
        (handle, rx)
    }

    #[test]
    fn confidence_sweep_family_renders_every_recorded_value() {
        let (tx, _rx) = flume::unbounded::<ShardRequest>();
        let handle = ShardHandle::new_for_test(0, tx);
        let m = handle.confidence_sweep_metrics();
        m.inc_cycles();
        m.add_rows_swept(9);
        m.add_rows_updated(4);
        m.set_last_avg_drift(0.25);
        m.observe_duration(0.002);
        let shards = vec![handle];
        let mut out = Exposition::with_capacity(4096);
        emit_confidence_sweep_metrics(&mut out, &shards);
        let out = out.into_string();

        for line in [
            "brain_confidence_sweep_cycles_total{shard=\"0\"} 1",
            "brain_confidence_sweep_rows_swept_total{shard=\"0\"} 9",
            "brain_confidence_sweep_rows_updated_total{shard=\"0\"} 4",
            "brain_confidence_sweep_last_avg_drift{shard=\"0\"} 0.25",
            "brain_confidence_sweep_cycle_duration_seconds_sum{shard=\"0\"} 0.002",
            "brain_confidence_sweep_cycle_duration_seconds_count{shard=\"0\"} 1",
        ] {
            assert!(
                out.lines().any(|actual| actual == line),
                "missing {line} in:\n{out}"
            );
        }
    }

    #[test]
    fn an_llm_cache_handle_without_the_family_emits_only_headers() {
        let (tx, _rx) = flume::unbounded::<ShardRequest>();
        let shards = vec![ShardHandle::new_for_test(0, tx)];
        let mut out = Exposition::with_capacity(4096);
        emit_llm_cache_sweep_metrics(&mut out, &shards);
        let out = out.into_string();

        for header in [
            "# HELP brain_llm_cache_sweeps_total LlmCacheSweeper ticks executed, whether or not rows expired.",
            "# TYPE brain_llm_cache_sweeps_total counter",
            "# HELP brain_llm_cache_rows_removed_total Expired extractor-response rows deleted from the per-shard LLM cache.",
            "# TYPE brain_llm_cache_rows_removed_total counter",
            "# HELP brain_llm_cache_sweep_duration_seconds Wall-clock duration of one LlmCacheSweeper tick.",
            "# TYPE brain_llm_cache_sweep_duration_seconds histogram",
        ] {
            assert!(
                out.lines().any(|line| line == header),
                "missing {header} in:\n{out}"
            );
        }
        assert!(!out.contains("brain_llm_cache_sweeps_total{"));
        assert!(out
            .lines()
            .all(|line| line.is_empty() || line.starts_with('#')));
    }

    #[test]
    fn writer_family_exposes_every_recorded_axis() {
        let (handle, _rx) = shard_with_recorded_write();
        let shards = vec![handle];
        let mut out = Exposition::with_capacity(4096);
        emit_writer_metrics(&mut out, &shards);
        let out = out.into_string();

        for header in [
            "# HELP brain_writer_submit_total",
            "# TYPE brain_writer_submit_total counter",
            "# TYPE brain_writer_wal_skip_total counter",
            "# TYPE brain_writer_apply_errors_total counter",
            "# TYPE brain_writer_idempotency_total counter",
            "# TYPE brain_writer_submit_duration_seconds histogram",
        ] {
            assert!(out.contains(header), "missing {header} in:\n{out}");
        }

        assert!(out.contains(
            "brain_writer_submit_total{shard=\"0\",phase=\"upsert_memory\",outcome=\"ok\"} 1"
        ));
        assert!(out.contains(
            "brain_writer_submit_total{shard=\"0\",phase=\"upsert_memory\",outcome=\"err\"} 0"
        ));
        assert!(out.contains("brain_writer_wal_skip_total{shard=\"0\",phase=\"update_kind\"} 1"));
        assert!(out.contains(
            "brain_writer_apply_errors_total{shard=\"0\",phase=\"link\",error=\"not_found\"} 1"
        ));
        assert!(out.contains("brain_writer_idempotency_total{shard=\"0\",outcome=\"miss\"} 1"));
        assert!(out.contains(
            "brain_writer_submit_duration_seconds_count{shard=\"0\",phase=\"upsert_memory\"} 1"
        ));
    }

    /// Every degradation reason has to reach the scrape, or an operator
    /// cannot tell which kind of corruption they are looking at.
    #[test]
    fn read_degrade_family_exposes_every_reason() {
        use brain_ops::metrics::read_degrade::{global, ReadDegradeReason};

        global().inc(ReadDegradeReason::PredicateQnameMissing);
        global().inc(ReadDegradeReason::RelationTypeQnameMissing);
        global().inc(ReadDegradeReason::EvidenceOverflowMissing);

        let mut out = Exposition::with_capacity(4096);
        emit_read_degrade_metrics(&mut out);
        let out = out.into_string();

        assert!(out.contains("# HELP brain_read_degraded_rows_total"));
        assert!(out.contains("# TYPE brain_read_degraded_rows_total counter"));
        for reason in brain_ops::metrics::read_degrade::READ_DEGRADE_REASON_LABELS {
            let needle = format!("brain_read_degraded_rows_total{{reason=\"{reason}\"}} ");
            assert!(out.contains(&needle), "missing {needle} in:\n{out}");
        }
    }

    #[test]
    fn write_stage_family_exposes_one_series_per_stage() {
        let (handle, _rx) = shard_with_recorded_write();
        let shards = vec![handle];
        let mut out = Exposition::with_capacity(4096);
        emit_write_stage_metrics(&mut out, &shards);
        let out = out.into_string();

        assert!(out.contains(
            "# HELP brain_writer_stage_duration_ms Per-stage wall-clock latency of the synchronous write (ack) path, in milliseconds."
        ));
        assert!(out.contains("# TYPE brain_writer_stage_duration_ms histogram"));
        // Exactly one header pair for the whole family — Prometheus
        // rejects a repeated HELP line for the same metric name.
        assert_eq!(
            out.matches("# TYPE brain_writer_stage_duration_ms").count(),
            1
        );

        for stage in brain_ops::WRITE_STAGE_LABELS {
            assert!(
                out.contains(&format!(
                    "brain_writer_stage_duration_ms_count{{shard=\"0\",stage=\"{stage}\"}} 1"
                )),
                "stage {stage} missing a count line in:\n{out}"
            );
            assert!(
                out.contains(&format!(
                    "brain_writer_stage_duration_ms_bucket{{shard=\"0\",stage=\"{stage}\",le=\"+Inf\"}} 1"
                )),
                "stage {stage} missing its +Inf bucket in:\n{out}"
            );
        }

        // Observations are milliseconds: a 1.5 ms redb commit must
        // render as 1.5, not 0.0015 or 1500.
        assert!(
            out.contains(
                "brain_writer_stage_duration_ms_sum{shard=\"0\",stage=\"redb_commit\"} 1.5"
            ),
            "redb_commit sum not in milliseconds:\n{out}"
        );
    }

    #[test]
    fn write_stage_series_are_emitted_before_any_write_lands() {
        let (tx, _rx) = flume::unbounded::<ShardRequest>();
        let shards = vec![ShardHandle::new_for_test(0, tx)];
        let mut out = Exposition::with_capacity(4096);
        emit_write_stage_metrics(&mut out, &shards);
        let out = out.into_string();
        for stage in brain_ops::WRITE_STAGE_LABELS {
            assert!(out.contains(&format!(
                "brain_writer_stage_duration_ms_count{{shard=\"0\",stage=\"{stage}\"}} 0"
            )));
        }
    }
}
