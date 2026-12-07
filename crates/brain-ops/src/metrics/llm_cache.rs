//! `LlmCacheSweeper` metric family.
//!
//! Counts every sweep tick + the rows the sweeper deleted, plus a
//! histogram of per-tick wall-clock duration. Lives here rather than
//! inside `brain-workers` so `/metrics` exposition (in `brain-server`)
//! can read the snapshot without forming a `brain-server →
//! brain-workers` dependency edge.

use brain_telemetry::{Counter, Histogram, HistogramSnapshot};

use super::histograms::DEFAULT_CYCLE_BUCKETS_SECONDS;

/// Metric family for the LLM-cache sweeper worker. One per shard,
/// shared by `Arc` between the worker (the producer) and the metrics
/// exposition path (the consumer).
pub struct LlmCacheSweepMetrics {
    sweeps_total: Counter,
    rows_removed_total: Counter,
    sweep_duration_seconds: Histogram,
}

impl LlmCacheSweepMetrics {
    /// Construct a zeroed instance.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sweeps_total: Counter::new(),
            rows_removed_total: Counter::new(),
            sweep_duration_seconds: Histogram::new(&DEFAULT_CYCLE_BUCKETS_SECONDS),
        }
    }

    /// Bumped once per sweep tick, regardless of whether any rows
    /// were removed. Pairs with `sweep_duration_seconds.count` for
    /// sanity checking under PromQL.
    #[inline]
    pub fn inc_sweeps(&self) {
        self.sweeps_total.inc();
    }

    /// Bumped by the worker once per tick with the count of rows the
    /// underlying `sweep_expired` call removed. Passing zero is fine
    /// — the counter advances by zero and `sweeps_total` still ticks
    /// so empty cycles are visible.
    #[inline]
    pub fn add_rows_removed(&self, n: u64) {
        self.rows_removed_total.add(n);
    }

    /// Observed by the worker at the end of every tick (wall-clock).
    #[inline]
    pub fn observe_sweep_duration(&self, seconds: f64) {
        if brain_telemetry::ENABLED {
            self.sweep_duration_seconds
                .observe_ns((seconds * 1_000_000_000.0).round() as u64);
        }
    }

    /// Read-only snapshot for `/metrics`.
    #[must_use]
    pub fn snapshot(&self) -> LlmCacheSweepMetricsSnapshot {
        LlmCacheSweepMetricsSnapshot {
            sweeps_total: self.sweeps_total.get(),
            rows_removed_total: self.rows_removed_total.get(),
            sweep_duration_seconds: self.sweep_duration_seconds.snapshot(),
        }
    }
}

impl std::fmt::Debug for LlmCacheSweepMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LlmCacheSweepMetrics")
            .finish_non_exhaustive()
    }
}

impl Default for LlmCacheSweepMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot of [`LlmCacheSweepMetrics`]. Crosses the shard
/// boundary via `flume` like the other worker snapshots.
#[derive(Debug, Clone)]
pub struct LlmCacheSweepMetricsSnapshot {
    pub sweeps_total: u64,
    pub rows_removed_total: u64,
    pub sweep_duration_seconds: HistogramSnapshot,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_row_observe_is_idempotent_per_tick() {
        let m = LlmCacheSweepMetrics::new();
        m.inc_sweeps();
        m.add_rows_removed(0);
        m.observe_sweep_duration(0.0001);
        let s = m.snapshot();
        if !brain_telemetry::ENABLED {
            assert_eq!(s.sweeps_total, 0);
            assert_eq!(s.sweep_duration_seconds.count, 0);
            return;
        }
        assert_eq!(s.sweeps_total, 1);
        assert_eq!(s.rows_removed_total, 0);
        assert_eq!(s.sweep_duration_seconds.count, 1);
    }
}
