//! `ConfidenceSweepWorker` metric family.
//!
//! Lives in `brain-ops` (not `brain-workers`) so `/metrics` exposition
//! in `brain-server` can read snapshots without forming a
//! `brain-server -> brain-workers` dependency edge — mirrors the other
//! background-worker families (`statement_embed`, `llm_cache`, ...).

use brain_telemetry::{at_least, Counter, Gauge, Histogram, HistogramSnapshot, Level, ENABLED};

use super::histograms::DEFAULT_CYCLE_BUCKETS_SECONDS;

/// Counters, gauge, and histogram for the periodic Statement confidence
/// re-aggregation worker. One per shard; shared by `Arc` between the
/// worker (producer) and the `/metrics` exposition path (consumer).
///
/// The confidence sweep walks active statements, recomputes their
/// confidence via noisy-OR with kind-specific decay, and writes back
/// the new value when it moved beyond a small floor. The metrics
/// surface lets operators see how much drift the system is absorbing
/// per cycle and how long the sweep itself takes.
pub struct ConfidenceSweepMetrics {
    /// One per tick, regardless of work done.
    cycles_total: Counter,
    /// Statements visited during the read scan.
    rows_swept_total: Counter,
    /// Statements whose confidence was written back to redb.
    rows_updated_total: Counter,
    /// Last cycle's average absolute drift × 1e6 (six decimal places of
    /// `f32` precision). Exposed as an `f32` gauge in
    /// [`ConfidenceSweepMetricsSnapshot::last_avg_drift`].
    last_avg_drift_micro: Gauge,
    /// Wall-clock per cycle (one observe per tick).
    duration_seconds: Histogram,
}

impl ConfidenceSweepMetrics {
    /// Create zeroed metrics and allocate storage for the fixed histogram buckets when enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            cycles_total: Counter::new(),
            rows_swept_total: Counter::new(),
            rows_updated_total: Counter::new(),
            last_avg_drift_micro: Gauge::new(),
            duration_seconds: Histogram::new(&DEFAULT_CYCLE_BUCKETS_SECONDS),
        }
    }

    /// Count a sweep cycle without allocating.
    #[inline]
    pub fn inc_cycles(&self) {
        self.cycles_total.inc();
    }

    /// Count scanned statements without allocating.
    #[inline]
    pub fn add_rows_swept(&self, n: u64) {
        self.rows_swept_total.add(n);
    }

    /// Count updated statements without allocating.
    #[inline]
    pub fn add_rows_updated(&self, n: u64) {
        self.rows_updated_total.add(n);
    }

    /// most recent cycle. `0.0` when no rows were updated.
    #[inline]
    pub fn set_last_avg_drift(&self, drift: f32) {
        if ENABLED {
            let scaled = (drift * 1_000_000.0) as u64;
            self.last_avg_drift_micro.set(scaled as i64);
        }
    }

    /// Record sweep wall time at the Timers tier or above without allocating.
    #[inline]
    pub fn observe_duration(&self, seconds: f64) {
        if at_least(Level::Timers) {
            self.duration_seconds
                .observe_ns((seconds * 1_000_000_000.0).round() as u64);
        }
    }

    /// Read metric values and allocate the enabled cumulative bucket counts for enabled histograms.
    #[must_use]
    pub fn snapshot(&self) -> ConfidenceSweepMetricsSnapshot {
        let drift_micro = self.last_avg_drift_micro.get() as u64;
        ConfidenceSweepMetricsSnapshot {
            cycles_total: self.cycles_total.get(),
            rows_swept_total: self.rows_swept_total.get(),
            rows_updated_total: self.rows_updated_total.get(),
            last_avg_drift: (drift_micro as f32) / 1_000_000.0,
            duration_seconds: self.duration_seconds.snapshot(),
        }
    }
}

impl std::fmt::Debug for ConfidenceSweepMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ConfidenceSweepMetrics")
            .field(&self.snapshot())
            .finish()
    }
}

impl Default for ConfidenceSweepMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot. Crosses the shard boundary via `flume` like the
/// other worker snapshots.
#[derive(Debug, Clone)]
pub struct ConfidenceSweepMetricsSnapshot {
    pub cycles_total: u64,
    pub rows_swept_total: u64,
    pub rows_updated_total: u64,
    pub last_avg_drift: f32,
    pub duration_seconds: HistogramSnapshot,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drift_gauge_clamps_negative_to_zero() {
        let m = ConfidenceSweepMetrics::new();
        m.set_last_avg_drift(-1.0);
        assert_eq!(m.snapshot().last_avg_drift, 0.0);
    }
}
