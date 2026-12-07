//! `SchemaMigrationWorker` metric family.
//!
//! Mirrors `ForgetCascadeMetrics`: the writer bumps `drops_total` on a
//! full channel; the worker bumps everything else from inside its cycle
//! loop. Both ends hold the same `Arc<SchemaMigrationMetrics>` so a
//! `/metrics` snapshot covers them in one read.
//!
//! The "sweep" here is the post-`SCHEMA_UPLOAD` flagging pass that walks
//! `STATEMENTS_TABLE` and re-aligns the `OUTSIDE_ACTIVE_SCHEMA` flag bit
//! against the just-committed schema vocabulary. Moving the sweep out
//! of the upload transaction keeps upload-commit latency bounded —
//! observability of the deferred work lives in this family.

use brain_telemetry::{at_least, Counter, Histogram, HistogramSnapshot, Level};

use super::histograms::DEFAULT_CYCLE_BUCKETS_SECONDS;

/// Per-shard counters surfacing the schema flag-sweep's behaviour. All
/// fields are monotonic — `snapshot()` is a point-in-time read suitable
/// for Prometheus exposition.
pub struct SchemaMigrationMetrics {
    drops_total: Counter,
    sweeps_completed_total: Counter,
    rows_flagged_total: Counter,
    rows_cleared_total: Counter,
    errors_total: Counter,
    sweep_duration_seconds: Histogram,
}

impl SchemaMigrationMetrics {
    /// Construct a zeroed instance. One per shard at startup, shared
    /// by `Arc` between the writer's enqueue path and the worker's
    /// cycle loop.
    #[must_use]
    pub fn new() -> Self {
        Self {
            drops_total: Counter::new(),
            sweeps_completed_total: Counter::new(),
            rows_flagged_total: Counter::new(),
            rows_cleared_total: Counter::new(),
            errors_total: Counter::new(),
            sweep_duration_seconds: Histogram::new(&DEFAULT_CYCLE_BUCKETS_SECONDS),
        }
    }

    /// Bumped by the writer's `try_send` path when the bounded
    /// sweep channel is full. The SCHEMA_UPLOAD itself still succeeded
    /// — the deferred sweep is just missed for this commit. The worker
    /// will catch up on a later trigger (or via the periodic
    /// reconciliation tick).
    #[inline]
    pub fn inc_drop(&self) {
        self.drops_total.inc();
    }

    /// Bumped once per successful sweep after the commit.
    #[inline]
    pub fn add_sweep_completed(&self) {
        self.sweeps_completed_total.inc();
    }

    #[inline]
    pub fn add_rows_flagged(&self, n: u64) {
        self.rows_flagged_total.add(n);
    }

    #[inline]
    pub fn add_rows_cleared(&self, n: u64) {
        self.rows_cleared_total.add(n);
    }

    #[inline]
    pub fn inc_error(&self) {
        self.errors_total.inc();
    }

    #[inline]
    pub fn observe_sweep_duration_seconds(&self, seconds: f64) {
        if at_least(Level::Timers) {
            self.sweep_duration_seconds
                .observe_ns((seconds * 1_000_000_000.0).round() as u64);
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> SchemaMigrationMetricsSnapshot {
        SchemaMigrationMetricsSnapshot {
            drops_total: self.drops_total.get(),
            sweeps_completed_total: self.sweeps_completed_total.get(),
            rows_flagged_total: self.rows_flagged_total.get(),
            rows_cleared_total: self.rows_cleared_total.get(),
            errors_total: self.errors_total.get(),
            sweep_duration_seconds: self.sweep_duration_seconds.snapshot(),
        }
    }
}

impl std::fmt::Debug for SchemaMigrationMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("SchemaMigrationMetrics")
            .field(&self.snapshot())
            .finish()
    }
}

impl Default for SchemaMigrationMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot of [`SchemaMigrationMetrics`].
#[derive(Debug, Clone)]
pub struct SchemaMigrationMetricsSnapshot {
    pub drops_total: u64,
    pub sweeps_completed_total: u64,
    pub rows_flagged_total: u64,
    pub rows_cleared_total: u64,
    pub errors_total: u64,
    pub sweep_duration_seconds: HistogramSnapshot,
}
