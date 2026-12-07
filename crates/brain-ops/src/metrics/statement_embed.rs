//! `StatementEmbedWorker` metric family.
//!
//! Lives in `brain-ops` (not `brain-workers`) so `/metrics` exposition
//! in `brain-server` can read snapshots without forming a
//! `brain-server -> brain-workers` dependency edge — mirrors the other
//! background-worker families (`auto_edge`, `extractor`, `llm_cache`).

use brain_telemetry::{at_least, Counter, Histogram, HistogramSnapshot, Level};

use super::histograms::DEFAULT_CYCLE_BUCKETS_SECONDS;

/// Counters + histogram for the Statement-HNSW embedding worker.
/// One per shard; shared by `Arc` between the worker (the producer)
/// and the metrics exposition path (the consumer).
pub struct StatementEmbedMetrics {
    /// One per `tick()` call, regardless of work done.
    cycles_total: Counter,
    /// Statements actually inserted into the Statement HNSW.
    rows_embedded_total: Counter,
    /// Statements peeked from the queue but skipped — tombstoned,
    /// superseded, decoded-bad, or already present in the HNSW.
    rows_skipped_total: Counter,
    /// Embedder failures (per-text or per-batch). Bumped once per
    /// failed batch; the worker logs a warn and leaves the row in the
    /// queue for the next tick.
    embed_errors_total: Counter,
    /// Wall-clock per batch (one observe per `cycle`).
    batch_duration_seconds: Histogram,
}

impl StatementEmbedMetrics {
    #[must_use]
    pub fn new() -> Self {
        Self {
            cycles_total: Counter::new(),
            rows_embedded_total: Counter::new(),
            rows_skipped_total: Counter::new(),
            embed_errors_total: Counter::new(),
            batch_duration_seconds: Histogram::new(&DEFAULT_CYCLE_BUCKETS_SECONDS),
        }
    }

    #[inline]
    pub fn inc_cycles(&self) {
        self.cycles_total.inc();
    }

    #[inline]
    pub fn add_rows_embedded(&self, n: u64) {
        self.rows_embedded_total.add(n);
    }

    #[inline]
    pub fn add_rows_skipped(&self, n: u64) {
        self.rows_skipped_total.add(n);
    }

    #[inline]
    pub fn inc_embed_errors(&self) {
        self.embed_errors_total.inc();
    }

    #[inline]
    pub fn observe_batch_duration(&self, seconds: f64) {
        if at_least(Level::Timers) {
            self.batch_duration_seconds
                .observe_ns((seconds * 1_000_000_000.0).round() as u64);
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> StatementEmbedMetricsSnapshot {
        StatementEmbedMetricsSnapshot {
            cycles_total: self.cycles_total.get(),
            rows_embedded_total: self.rows_embedded_total.get(),
            rows_skipped_total: self.rows_skipped_total.get(),
            embed_errors_total: self.embed_errors_total.get(),
            batch_duration_seconds: self.batch_duration_seconds.snapshot(),
        }
    }
}

impl std::fmt::Debug for StatementEmbedMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("StatementEmbedMetrics")
            .field(&self.snapshot())
            .finish()
    }
}

impl Default for StatementEmbedMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot of [`StatementEmbedMetrics`]. Crosses the shard
/// boundary via `flume` like the other worker snapshots.
#[derive(Debug, Clone)]
pub struct StatementEmbedMetricsSnapshot {
    pub cycles_total: u64,
    pub rows_embedded_total: u64,
    pub rows_skipped_total: u64,
    pub embed_errors_total: u64,
    pub batch_duration_seconds: HistogramSnapshot,
}
