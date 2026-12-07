//! `AutoEdgeWorker` metric family.

use brain_telemetry::{at_least, Counter, Histogram, HistogramSnapshot, Level};

use super::histograms::{DEFAULT_CYCLE_BUCKETS_SECONDS, DEFAULT_NEIGHBOURS_BUCKETS};

/// Metric family for `AutoEdgeWorker`. Shared between the writer
/// (drops counter on `try_send` overflow) and the worker (everything
/// else).
pub struct AutoEdgeMetrics {
    drops_total: Counter,
    edges_written_total: Counter,
    cycle_duration_seconds: Histogram,
    neighbours_found_per_cycle: Histogram,
}

impl AutoEdgeMetrics {
    /// Construct a zeroed instance. One per shard at startup, shared
    /// by `Arc` between the writer's enqueue path and the worker's
    /// cycle loop.
    #[must_use]
    pub fn new() -> Self {
        Self {
            drops_total: Counter::new(),
            edges_written_total: Counter::new(),
            cycle_duration_seconds: Histogram::new(&DEFAULT_CYCLE_BUCKETS_SECONDS),
            neighbours_found_per_cycle: Histogram::new(&DEFAULT_NEIGHBOURS_BUCKETS),
        }
    }

    /// Count a dropped enqueue without allocating.
    #[inline]
    pub fn inc_drop(&self) {
        self.drops_total.inc();
    }

    /// Count persisted edges without allocating.
    #[inline]
    pub fn add_edges_written(&self, n: u64) {
        self.edges_written_total.add(n);
    }

    /// Record cycle wall time at the Timers tier or above without allocating.
    #[inline]
    pub fn observe_cycle_duration(&self, seconds: f64) {
        if at_least(Level::Timers) {
            self.cycle_duration_seconds
                .observe_ns((seconds * 1_000_000_000.0).round() as u64);
        }
    }

    /// matches `brain_worker_cycles_total` for this worker.
    #[inline]
    pub fn observe_neighbours_found(&self, n: u64) {
        self.neighbours_found_per_cycle.observe_count(n);
    }

    /// Read metric values and allocate the enabled cumulative bucket counts for enabled histograms.
    #[must_use]
    pub fn snapshot(&self) -> AutoEdgeMetricsSnapshot {
        AutoEdgeMetricsSnapshot {
            drops_total: self.drops_total.get(),
            edges_written_total: self.edges_written_total.get(),
            cycle_duration_seconds: self.cycle_duration_seconds.snapshot(),
            neighbours_found_per_cycle: self.neighbours_found_per_cycle.snapshot(),
        }
    }
}

impl std::fmt::Debug for AutoEdgeMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("AutoEdgeMetrics")
            .field(&self.snapshot())
            .finish()
    }
}

impl Default for AutoEdgeMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot of [`AutoEdgeMetrics`]. Crosses the shard
/// boundary via `flume` like the existing worker `Snapshot`.
#[derive(Debug, Clone)]
pub struct AutoEdgeMetricsSnapshot {
    pub drops_total: u64,
    pub edges_written_total: u64,
    pub cycle_duration_seconds: HistogramSnapshot,
    pub neighbours_found_per_cycle: HistogramSnapshot,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbours_histogram_counts_empty_cycles_and_overflow() {
        let metrics = AutoEdgeMetrics::new();
        metrics.observe_neighbours_found(0);
        metrics.observe_neighbours_found(1_001);
        let snapshot = metrics.snapshot().neighbours_found_per_cycle;

        if brain_telemetry::ENABLED {
            assert_eq!(snapshot.count, 2);
            assert_eq!(snapshot.sum, 1_001.0);
            assert_eq!(snapshot.le, DEFAULT_NEIGHBOURS_BUCKETS.le);
            assert_eq!(snapshot.cumulative, vec![1; snapshot.le.len()]);
        } else {
            assert_eq!(snapshot.count, 0);
            assert_eq!(snapshot.sum, 0.0);
            assert!(snapshot.cumulative.is_empty());
        }
    }
}
