use brain_llm::call_metrics::{
    CallMetricsSnapshot, BYTE_DIR_LABELS, CALL_KIND_LABELS, CALL_OUTCOME_LABELS, PROVIDER_LABELS,
    TOKEN_DIR_LABELS,
};
use brain_storage::{
    IoDurationSnapshot, IoMetricsSnapshot, COMMIT_CLASS_LABELS, DISK_CLASS_LABELS,
    DISK_DIRECTION_LABELS, IO_DURATION_BUCKETS_MS,
};
use brain_telemetry::prometheus::{Exposition, Family, Kind};
use brain_telemetry::{HistogramSnapshot, Unit};
use tracing::warn;

use crate::residency::cost::BYTES_PER_RESIDENT_VECTOR;
use crate::shard::{HnswCounts, ShardHandle, StorageStatsSnapshot};

const HNSW_NODE_COUNT: Family = Family {
    name: "brain_hnsw_node_count",
    help: "Active HNSW node count.",
    kind: Kind::Gauge,
};
const HNSW_TOMBSTONE_COUNT: Family = Family {
    name: "brain_hnsw_tombstone_count",
    help: "Tombstoned HNSW node count.",
    kind: Kind::Gauge,
};
const HNSW_TOMBSTONE_RATIO: Family = Family {
    name: "brain_hnsw_tombstone_ratio",
    help: "Tombstoned / active+tombstoned ratio (0..1).",
    kind: Kind::Gauge,
};
const WAL_SIZE_BYTES: Family = Family {
    name: "brain_wal_size_bytes",
    help: "Total bytes across the shard's WAL segment files.",
    kind: Kind::Gauge,
};
const WAL_SEGMENTS: Family = Family {
    name: "brain_wal_segments",
    help: "Number of WAL segment files on disk.",
    kind: Kind::Gauge,
};
const METADATA_SIZE_BYTES: Family = Family {
    name: "brain_metadata_size_bytes",
    help: "Byte size of the shard's metadata.redb file.",
    kind: Kind::Gauge,
};
const ARENA_CAPACITY_BYTES: Family = Family {
    name: "brain_arena_capacity_bytes",
    help: "Addressable arena capacity in bytes.",
    kind: Kind::Gauge,
};
const ARENA_USED_BYTES: Family = Family {
    name: "brain_arena_used_bytes",
    help: "Bytes backing allocated arena slots (occupied + tombstoned).",
    kind: Kind::Gauge,
};
const ARENA_SLOTS_USED: Family = Family {
    name: "brain_arena_slots_used",
    help: "Allocated arena slots (occupied + tombstoned).",
    kind: Kind::Gauge,
};
const ARENA_SLOTS_FREE: Family = Family {
    name: "brain_arena_slots_free",
    help: "Reclaimed arena slots on the free list, ready to reuse.",
    kind: Kind::Gauge,
};
const REDB_CACHE_HITS_TOTAL: Family = Family {
    name: "brain_redb_cache_hits_total",
    help: "Redb page-cache read hits across sampled stores.",
    kind: Kind::Counter,
};
const REDB_CACHE_MISSES_TOTAL: Family = Family {
    name: "brain_redb_cache_misses_total",
    help: "Redb page-cache read misses across sampled stores.",
    kind: Kind::Counter,
};
const REDB_CACHE_EVICTIONS_TOTAL: Family = Family {
    name: "brain_redb_cache_evictions_total",
    help: "Redb page-cache evictions across sampled stores.",
    kind: Kind::Counter,
};
const LEXICAL_RESIDENT_SPACES: Family = Family {
    name: "brain_lexical_resident_spaces",
    help: "Spaces with resident lexical indexes.",
    kind: Kind::Gauge,
};
const LEXICAL_WRITERS_IN_USE: Family = Family {
    name: "brain_lexical_writers_in_use",
    help: "Lexical writer permits currently checked out.",
    kind: Kind::Gauge,
};
const EMBED_CACHE_ENTRIES: Family = Family {
    name: "brain_embed_cache_entries",
    help: "Entries in the shared embedding cache.",
    kind: Kind::Gauge,
};
const EMBED_CACHE_HITS_TOTAL: Family = Family {
    name: "brain_embed_cache_hits_total",
    help: "Shared embedding cache hits.",
    kind: Kind::Counter,
};
const EMBED_CACHE_MISSES_TOTAL: Family = Family {
    name: "brain_embed_cache_misses_total",
    help: "Shared embedding cache misses.",
    kind: Kind::Counter,
};
const EMBED_CACHE_EVICTIONS_TOTAL: Family = Family {
    name: "brain_embed_cache_evictions_total",
    help: "Shared embedding cache evictions.",
    kind: Kind::Counter,
};
const MEMORY_BYTES: Family = Family {
    name: "brain_memory_bytes",
    help: "Memory attributed to Brain structures in bytes.",
    kind: Kind::Gauge,
};
const DISK_BYTES_TOTAL: Family = Family {
    name: "brain_disk_bytes_total",
    help: "Logical disk I/O bytes by file class and direction.",
    kind: Kind::Counter,
};
const DISK_PAGE_BYTES_TOTAL: Family = Family {
    name: "brain_disk_page_bytes_total",
    help: "Disk I/O bytes rounded up to 4096-byte pages per operation.",
    kind: Kind::Counter,
};
const PROVIDER_TOKENS_TOTAL: Family = Family {
    name: "brain_provider_tokens_total",
    help: "Provider tokens by call kind and direction.",
    kind: Kind::Counter,
};
const PROVIDER_BYTES_TOTAL: Family = Family {
    name: "brain_provider_bytes_total",
    help: "Provider payload bytes by call kind and direction.",
    kind: Kind::Counter,
};
const FSYNC_TOTAL: Family = Family {
    name: "brain_fsync_total",
    help: "Successful file sync operations by file class.",
    kind: Kind::Counter,
};
const FSYNC_DURATION_MS: Family = Family {
    name: "brain_fsync_duration_ms",
    help: "Successful file sync duration in milliseconds by file class.",
    kind: Kind::Histogram,
};
const STORAGE_COMMIT_DURATION_MS: Family = Family {
    name: "brain_storage_commit_duration_ms",
    help: "Successful storage commit duration in milliseconds by commit class.",
    kind: Kind::Histogram,
};
const PROVIDER_CALLS_TOTAL: Family = Family {
    name: "brain_provider_calls_total",
    help: "Provider calls by call kind, provider and outcome.",
    kind: Kind::Counter,
};
const PROVIDER_CALL_DURATION_MS: Family = Family {
    name: "brain_provider_call_duration_ms",
    help: "Provider call duration in milliseconds by call kind and provider.",
    kind: Kind::Histogram,
};
const BUSY_SECONDS_TOTAL: Family = Family {
    name: "brain_busy_seconds_total",
    help: "Wall-clock seconds inside polls, counted only at telemetry level detailed.",
    kind: Kind::Counter,
};
const EXECUTOR_BUSY_SECONDS_TOTAL: Family = Family {
    name: "brain_executor_busy_seconds_total",
    help: "Wall-clock seconds spent running executor task queues.",
    kind: Kind::Counter,
};
const EXECUTOR_SCHEDULER_RUNS_TOTAL: Family = Family {
    name: "brain_executor_scheduler_runs_total",
    help: "Executor scheduler runs.",
    kind: Kind::Counter,
};
const EXECUTOR_TASKS_EXECUTED_TOTAL: Family = Family {
    name: "brain_executor_tasks_executed_total",
    help: "Tasks executed by the shard executor.",
    kind: Kind::Counter,
};
const TASK_QUEUE_RUNTIME_SECONDS_TOTAL: Family = Family {
    name: "brain_task_queue_runtime_seconds_total",
    help: "Wall-clock seconds spent running a shard executor task queue.",
    kind: Kind::Counter,
};

/// HNSW basic counters (node_count, tombstone_count,
/// tombstone_ratio). Sampled per-shard via
/// `ShardHandle::hnsw_snapshot`. The richer families
/// (search_visits, recall_estimate, rebuild_*) stay deferred.
pub async fn emit_hnsw_counts(out: &mut Exposition, shards: &[ShardHandle]) -> HnswCounts {
    out.family(&HNSW_NODE_COUNT);
    out.family(&HNSW_TOMBSTONE_COUNT);
    out.family(&HNSW_TOMBSTONE_RATIO);
    let mut totals = HnswCounts::default();
    for shard in shards.iter() {
        let shard_id = shard.shard_id();
        let shard_label = shard_id.to_string();
        match shard.hnsw_snapshot().await {
            Ok(c) => {
                out.gauge_u64(&HNSW_NODE_COUNT, &[("shard", &shard_label)], c.node_count);
                out.gauge_u64(
                    &HNSW_TOMBSTONE_COUNT,
                    &[("shard", &shard_label)],
                    c.tombstone_count,
                );
                out.gauge_f64(
                    &HNSW_TOMBSTONE_RATIO,
                    &[("shard", &shard_label)],
                    c.tombstone_ratio(),
                );
                totals = HnswCounts {
                    node_count: totals.node_count.saturating_add(c.node_count),
                    tombstone_count: totals.tombstone_count.saturating_add(c.tombstone_count),
                    entity_node_count: totals.entity_node_count.saturating_add(c.entity_node_count),
                    statement_node_count: totals
                        .statement_node_count
                        .saturating_add(c.statement_node_count),
                    hype_node_count: totals.hype_node_count.saturating_add(c.hype_node_count),
                    question_node_count: totals
                        .question_node_count
                        .saturating_add(c.question_node_count),
                    space_graph_node_count: totals
                        .space_graph_node_count
                        .saturating_add(c.space_graph_node_count),
                };
            }
            Err(e) => {
                warn!(shard_id, error = %e, "hnsw_snapshot failed");
            }
        }
    }
    totals
}

/// Per-shard storage-footprint gauges. Sampled per-shard via
/// [`ShardHandle::storage_stats`], which stats the WAL directory and
/// `metadata.redb` and reads the live arena occupancy. Operators watch
/// these for "approaching capacity".
pub async fn emit_storage_gauges(out: &mut Exposition, shards: &[ShardHandle]) -> u64 {
    out.family(&WAL_SIZE_BYTES);
    out.family(&WAL_SEGMENTS);
    out.family(&METADATA_SIZE_BYTES);
    out.family(&ARENA_CAPACITY_BYTES);
    out.family(&ARENA_USED_BYTES);
    out.family(&ARENA_SLOTS_USED);
    out.family(&ARENA_SLOTS_FREE);
    emit_storage_memory_headers(out);
    let mut redb_cache_bytes = 0_u64;
    for shard in shards.iter() {
        let shard_id = shard.shard_id();
        let shard_label = shard_id.to_string();
        match shard.storage_stats().await {
            Ok(st) => {
                out.gauge_u64(
                    &WAL_SIZE_BYTES,
                    &[("shard", &shard_label)],
                    st.wal_size_bytes,
                );
                out.gauge_u64(&WAL_SEGMENTS, &[("shard", &shard_label)], st.wal_segments);
                out.gauge_u64(
                    &METADATA_SIZE_BYTES,
                    &[("shard", &shard_label)],
                    st.metadata_size_bytes,
                );
                out.gauge_u64(
                    &ARENA_CAPACITY_BYTES,
                    &[("shard", &shard_label)],
                    st.arena_capacity_bytes,
                );
                out.gauge_u64(
                    &ARENA_USED_BYTES,
                    &[("shard", &shard_label)],
                    st.arena_used_bytes,
                );
                out.gauge_u64(
                    &ARENA_SLOTS_USED,
                    &[("shard", &shard_label)],
                    st.arena_slots_used,
                );
                out.gauge_u64(
                    &ARENA_SLOTS_FREE,
                    &[("shard", &shard_label)],
                    st.arena_slots_free,
                );
                redb_cache_bytes = redb_cache_bytes.saturating_add(st.redb_cache_used_bytes);
                emit_storage_memory_samples(out, &shard_label, &st);
            }
            Err(e) => {
                warn!(shard_id, error = %e, "storage_stats failed");
            }
        }
    }
    redb_cache_bytes
}

fn emit_storage_memory_headers(out: &mut Exposition) {
    out.family(&REDB_CACHE_HITS_TOTAL);
    out.family(&REDB_CACHE_MISSES_TOTAL);
    out.family(&REDB_CACHE_EVICTIONS_TOTAL);
    out.family(&LEXICAL_RESIDENT_SPACES);
    out.family(&LEXICAL_WRITERS_IN_USE);
}

fn emit_storage_memory_samples(
    out: &mut Exposition,
    shard_label: &str,
    stats: &StorageStatsSnapshot,
) {
    out.counter(
        &REDB_CACHE_HITS_TOTAL,
        &[("shard", shard_label)],
        stats.redb_cache_read_hits,
    );
    out.counter(
        &REDB_CACHE_MISSES_TOTAL,
        &[("shard", shard_label)],
        stats.redb_cache_read_misses,
    );
    out.counter(
        &REDB_CACHE_EVICTIONS_TOTAL,
        &[("shard", shard_label)],
        stats.redb_cache_evictions,
    );
    out.gauge_u64(
        &LEXICAL_RESIDENT_SPACES,
        &[("shard", shard_label)],
        stats.lexical_resident_spaces as u64,
    );
    out.gauge_u64(
        &LEXICAL_WRITERS_IN_USE,
        &[("shard", shard_label)],
        stats.lexical_writers_in_use as u64,
    );
}

/// Append the process-wide embedding cache entries and counters.
pub fn emit_embed_cache_metrics(out: &mut Exposition, cache: &brain_embed::CacheMeterSnapshot) {
    out.family(&EMBED_CACHE_ENTRIES);
    out.gauge_u64(&EMBED_CACHE_ENTRIES, &[], cache.entries());
    out.family(&EMBED_CACHE_HITS_TOTAL);
    out.counter(&EMBED_CACHE_HITS_TOTAL, &[], cache.hits());
    out.family(&EMBED_CACHE_MISSES_TOTAL);
    out.counter(&EMBED_CACHE_MISSES_TOTAL, &[], cache.misses());
    out.family(&EMBED_CACHE_EVICTIONS_TOTAL);
    out.counter(&EMBED_CACHE_EVICTIONS_TOTAL, &[], cache.evictions());
}

/// Append byte totals attributed to each Brain structure.
pub fn emit_memory_bytes(
    out: &mut Exposition,
    embed_cache: u64,
    redb_cache: u64,
    classifier_weights: u64,
    rerank_weights: u64,
    hnsw_counts: HnswCounts,
) {
    out.family(&MEMORY_BYTES);
    for (structure, bytes) in [
        ("embed_cache", embed_cache),
        ("redb_cache", redb_cache),
        ("classifier_weights", classifier_weights),
        ("rerank_weights", rerank_weights),
    ] {
        out.gauge_u64(&MEMORY_BYTES, &[("structure", structure)], bytes);
    }
    for (structure, nodes) in [
        ("hnsw_memory", hnsw_counts.node_count),
        ("hnsw_entity", hnsw_counts.entity_node_count),
        ("hnsw_statement", hnsw_counts.statement_node_count),
        ("hnsw_hype", hnsw_counts.hype_node_count),
        ("hnsw_question", hnsw_counts.question_node_count),
        ("space_graphs", hnsw_counts.space_graph_node_count),
    ] {
        let bytes = nodes.saturating_mul(BYTES_PER_RESIDENT_VECTOR);
        out.gauge_u64(&MEMORY_BYTES, &[("structure", structure)], bytes);
    }
}

/// Append per-shard poll and executor counters to the scrape.
pub fn emit_shard_runtime_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&BUSY_SECONDS_TOTAL);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let snap = shard.busy_work_metrics().snapshot();
        for (work, seconds) in snap.iter() {
            out.gauge_f64(
                &BUSY_SECONDS_TOTAL,
                &[("shard", &shard_id), ("work", &work.to_string())],
                seconds,
            );
        }
    }
    emit_executor_metrics(out, shards);
}

fn emit_executor_metrics(out: &mut Exposition, shards: &[ShardHandle]) {
    out.family(&EXECUTOR_BUSY_SECONDS_TOTAL);
    out.family(&EXECUTOR_SCHEDULER_RUNS_TOTAL);
    out.family(&EXECUTOR_TASKS_EXECUTED_TOTAL);
    out.family(&TASK_QUEUE_RUNTIME_SECONDS_TOTAL);
    for shard in shards {
        let shard_id = shard.shard_id().to_string();
        let labels = [("shard", shard_id.as_str())];
        let metrics = shard.executor_metrics();
        out.gauge_f64(
            &EXECUTOR_BUSY_SECONDS_TOTAL,
            &labels,
            metrics.busy_ns() as f64 / 1e9,
        );
        out.counter(
            &EXECUTOR_SCHEDULER_RUNS_TOTAL,
            &labels,
            metrics.scheduler_runs(),
        );
        out.counter(
            &EXECUTOR_TASKS_EXECUTED_TOTAL,
            &labels,
            metrics.tasks_executed(),
        );
        for (queue, ns) in metrics.queue_runtime_ns() {
            out.gauge_f64(
                &TASK_QUEUE_RUNTIME_SECONDS_TOTAL,
                &[("shard", &shard_id), ("queue", queue)],
                ns as f64 / 1e9,
            );
        }
    }
}

/// Append logical I/O bytes by file class and direction.
pub fn emit_disk_bytes_total(out: &mut Exposition, snap: &IoMetricsSnapshot) {
    out.family(&DISK_BYTES_TOTAL);
    for (class, totals) in DISK_CLASS_LABELS.into_iter().zip(snap.bytes()) {
        for (dir, total) in DISK_DIRECTION_LABELS.into_iter().zip(totals) {
            out.counter(&DISK_BYTES_TOTAL, &[("class", class), ("dir", dir)], *total);
        }
    }
}

/// Append page-rounded I/O bytes by file class and direction.
pub fn emit_disk_page_bytes_total(out: &mut Exposition, snap: &IoMetricsSnapshot) {
    out.family(&DISK_PAGE_BYTES_TOTAL);
    for (class, totals) in DISK_CLASS_LABELS.into_iter().zip(snap.page_bytes()) {
        for (dir, total) in DISK_DIRECTION_LABELS.into_iter().zip(totals) {
            out.counter(
                &DISK_PAGE_BYTES_TOTAL,
                &[("class", class), ("dir", dir)],
                *total,
            );
        }
    }
}

/// Append provider token totals by call kind and direction.
pub fn emit_provider_tokens_total(out: &mut Exposition, snap: &CallMetricsSnapshot) {
    out.family(&PROVIDER_TOKENS_TOTAL);
    for (kind, totals) in CALL_KIND_LABELS.into_iter().zip(snap.tokens()) {
        for (dir, total) in TOKEN_DIR_LABELS.into_iter().zip(totals) {
            out.counter(
                &PROVIDER_TOKENS_TOTAL,
                &[("kind", kind), ("dir", dir)],
                *total,
            );
        }
    }
}

/// Append provider byte totals by call kind and direction.
pub fn emit_provider_bytes_total(out: &mut Exposition, snap: &CallMetricsSnapshot) {
    out.family(&PROVIDER_BYTES_TOTAL);
    for (kind, totals) in CALL_KIND_LABELS.into_iter().zip(snap.bytes()) {
        for (dir, total) in BYTE_DIR_LABELS.into_iter().zip(totals) {
            out.counter(
                &PROVIDER_BYTES_TOTAL,
                &[("kind", kind), ("dir", dir)],
                *total,
            );
        }
    }
}

/// Append successful sync totals by file class.
pub fn emit_fsync_total(out: &mut Exposition, snap: &IoMetricsSnapshot) {
    out.family(&FSYNC_TOTAL);
    for (class, &total) in DISK_CLASS_LABELS.into_iter().zip(snap.fsync_counts()) {
        out.counter(&FSYNC_TOTAL, &[("class", class)], total);
    }
}

/// Append sampled sync durations, copying finite bucket counts for each file class.
pub fn emit_fsync_duration_ms(out: &mut Exposition, snap: &IoMetricsSnapshot) {
    out.family(&FSYNC_DURATION_MS);
    for (class, duration) in DISK_CLASS_LABELS.into_iter().zip(snap.fsync_duration()) {
        out.histogram(
            &FSYNC_DURATION_MS,
            &[("class", class)],
            &io_duration_histogram(duration),
        );
    }
}

/// Append sampled commit durations, copying finite bucket counts for each commit class.
pub fn emit_storage_commit_duration_ms(out: &mut Exposition, snap: &IoMetricsSnapshot) {
    out.family(&STORAGE_COMMIT_DURATION_MS);
    for (class, duration) in COMMIT_CLASS_LABELS.into_iter().zip(snap.commit_duration()) {
        out.histogram(
            &STORAGE_COMMIT_DURATION_MS,
            &[("class", class)],
            &io_duration_histogram(duration),
        );
    }
}

/// Append provider calls by kind, provider, and outcome.
pub fn emit_provider_calls_total(out: &mut Exposition, snap: &CallMetricsSnapshot) {
    out.family(&PROVIDER_CALLS_TOTAL);
    for (kind, providers) in CALL_KIND_LABELS.into_iter().zip(snap.calls()) {
        for (provider, totals) in PROVIDER_LABELS.into_iter().zip(providers) {
            for (outcome, total) in CALL_OUTCOME_LABELS.into_iter().zip(totals) {
                out.counter(
                    &PROVIDER_CALLS_TOTAL,
                    &[("kind", kind), ("provider", provider), ("outcome", outcome)],
                    *total,
                );
            }
        }
    }
}

/// Append sampled provider durations from the borrowed histograms.
pub fn emit_provider_call_duration_ms(out: &mut Exposition, snap: &CallMetricsSnapshot) {
    out.family(&PROVIDER_CALL_DURATION_MS);
    for (kind, providers) in CALL_KIND_LABELS.into_iter().zip(snap.durations()) {
        for (provider, duration) in PROVIDER_LABELS.into_iter().zip(providers) {
            out.histogram(
                &PROVIDER_CALL_DURATION_MS,
                &[("kind", kind), ("provider", provider)],
                duration,
            );
        }
    }
}

fn io_duration_histogram(duration: &IoDurationSnapshot) -> HistogramSnapshot {
    HistogramSnapshot {
        le: &IO_DURATION_BUCKETS_MS,
        unit: Unit::Millis,
        cumulative: duration.buckets().to_vec(),
        count: duration.count(),
        sum: duration.sum_ms(),
    }
}

#[cfg(test)]
mod tests {
    use super::super::emit_process_rss_split;
    use super::*;
    use crate::metrics::process::ProcessSnapshot;

    #[test]
    fn executor_metric_families_render_before_the_first_sample() {
        let (tx, _rx) = flume::unbounded::<crate::shard::ShardRequest>();
        let shards = [ShardHandle::new_for_test(7, tx)];
        let mut out = Exposition::with_capacity(1024);
        emit_shard_runtime_metrics(&mut out, &shards);
        let out = out.into_string();

        for family in [
            "brain_executor_busy_seconds_total",
            "brain_executor_scheduler_runs_total",
            "brain_executor_tasks_executed_total",
            "brain_task_queue_runtime_seconds_total",
        ] {
            let header = format!("# TYPE {family} counter");
            assert_eq!(out.lines().filter(|line| *line == header).count(), 1);
        }
        for sample in [
            "brain_executor_busy_seconds_total{shard=\"7\"} 0",
            "brain_executor_scheduler_runs_total{shard=\"7\"} 0",
            "brain_executor_tasks_executed_total{shard=\"7\"} 0",
        ] {
            assert!(out.lines().any(|line| line == sample), "{sample}");
        }
    }

    #[test]
    fn memory_metric_families_render_sample_values() {
        let mut out = Exposition::with_capacity(4096);
        let process = ProcessSnapshot {
            memory_rss_anon_bytes: Some(8_192),
            memory_rss_file_bytes: Some(4_096),
            memory_rss_shmem_bytes: Some(0),
            ..ProcessSnapshot::default()
        };
        emit_process_rss_split(&mut out, &process);
        emit_storage_memory_headers(&mut out);
        emit_storage_memory_samples(
            &mut out,
            "7",
            &StorageStatsSnapshot {
                redb_cache_read_hits: 11,
                redb_cache_read_misses: 2,
                lexical_resident_spaces: 3,
                lexical_writers_in_use: 1,
                ..StorageStatsSnapshot::default()
            },
        );
        let embed_cache = brain_embed::cache_meter();
        emit_embed_cache_metrics(&mut out, &embed_cache);
        emit_memory_bytes(
            &mut out,
            embed_cache.bytes(),
            16_384,
            32_768,
            0,
            HnswCounts {
                node_count: 2,
                entity_node_count: 3,
                statement_node_count: 5,
                hype_node_count: 7,
                question_node_count: 11,
                space_graph_node_count: 13,
                ..HnswCounts::default()
            },
        );

        let out = out.into_string();
        for (family, kind) in [
            ("process_memory_rss_anon_bytes", "gauge"),
            ("process_memory_rss_file_bytes", "gauge"),
            ("process_memory_rss_shmem_bytes", "gauge"),
            ("brain_redb_cache_hits_total", "counter"),
            ("brain_redb_cache_misses_total", "counter"),
            ("brain_redb_cache_evictions_total", "counter"),
            ("brain_lexical_resident_spaces", "gauge"),
            ("brain_lexical_writers_in_use", "gauge"),
            ("brain_embed_cache_entries", "gauge"),
            ("brain_embed_cache_hits_total", "counter"),
            ("brain_embed_cache_misses_total", "counter"),
            ("brain_embed_cache_evictions_total", "counter"),
            ("brain_memory_bytes", "gauge"),
        ] {
            let help = format!("# HELP {family} ");
            assert_eq!(
                out.lines().filter(|line| line.starts_with(&help)).count(),
                1
            );
            let type_line = format!("# TYPE {family} {kind}");
            assert_eq!(out.lines().filter(|line| *line == type_line).count(), 1);
        }
        for sample in [
            "process_memory_rss_anon_bytes 8192",
            "process_memory_rss_file_bytes 4096",
            "process_memory_rss_shmem_bytes 0",
            "brain_redb_cache_hits_total{shard=\"7\"} 11",
            "brain_redb_cache_misses_total{shard=\"7\"} 2",
            "brain_redb_cache_evictions_total{shard=\"7\"} 0",
            "brain_lexical_resident_spaces{shard=\"7\"} 3",
            "brain_lexical_writers_in_use{shard=\"7\"} 1",
            "brain_memory_bytes{structure=\"redb_cache\"} 16384",
            "brain_memory_bytes{structure=\"classifier_weights\"} 32768",
            "brain_memory_bytes{structure=\"rerank_weights\"} 0",
        ] {
            assert!(out.lines().any(|line| line == sample), "{sample}");
        }
        for (family, value) in [
            ("brain_embed_cache_entries", embed_cache.entries()),
            ("brain_embed_cache_hits_total", embed_cache.hits()),
            ("brain_embed_cache_misses_total", embed_cache.misses()),
            ("brain_embed_cache_evictions_total", embed_cache.evictions()),
            (
                "brain_memory_bytes{structure=\"embed_cache\"}",
                embed_cache.bytes(),
            ),
        ] {
            let sample = format!("{family} {value}");
            assert!(out.lines().any(|line| line == sample), "{sample}");
        }
        for (structure, nodes) in [
            ("hnsw_memory", 2),
            ("hnsw_entity", 3),
            ("hnsw_statement", 5),
            ("hnsw_hype", 7),
            ("hnsw_question", 11),
            ("space_graphs", 13),
        ] {
            let bytes = nodes * BYTES_PER_RESIDENT_VECTOR;
            let sample = format!("brain_memory_bytes{{structure=\"{structure}\"}} {bytes}");
            assert!(out.lines().any(|line| line == sample), "{sample}");
        }
        assert_eq!(
            out.lines()
                .filter(|line| line.starts_with("brain_memory_bytes{"))
                .count(),
            10
        );
    }
}
