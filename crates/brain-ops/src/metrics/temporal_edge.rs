//! `TemporalEdgeWorker` metric family.

use brain_telemetry::{
    label_enum, Buckets, Counter, CounterVec, Histogram, HistogramSnapshot, Unit,
};

use super::histograms::DEFAULT_CYCLE_BUCKETS_SECONDS;

/// Bucket boundaries in seconds for gaps within the temporal window.
static TEMPORAL_GAP_BUCKETS: Buckets = Buckets {
    le: &[
        0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
    ],
    unit: Unit::Seconds,
};

label_enum! {
    pub enum TemporalSkipReason {
        NoPrev => "no_prev",
        OutOfOrder => "out_of_order",
        Tombstoned => "tombstoned",
        CrossContext => "cross_session",
        WindowExceeded => "window_exceeded",
        BelowTopical => "below_topical",
    }
}

/// Counters and histograms shared by the writer and temporal-edge worker.
pub struct TemporalEdgeMetrics {
    drops_total: Counter,
    edges_written_total: Counter,
    skipped: CounterVec<TemporalSkipReason>,
    cycle_duration_seconds: Histogram,
    gap_seconds: Histogram,
}

impl std::fmt::Debug for TemporalEdgeMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TemporalEdgeMetrics")
            .finish_non_exhaustive()
    }
}

impl TemporalEdgeMetrics {
    /// Allocates the fixed set of skip counters and histogram buckets when enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            drops_total: Counter::new(),
            edges_written_total: Counter::new(),
            skipped: CounterVec::new(),
            cycle_duration_seconds: Histogram::new(&DEFAULT_CYCLE_BUCKETS_SECONDS),
            gap_seconds: Histogram::new(&TEMPORAL_GAP_BUCKETS),
        }
    }

    /// Counts one dropped enqueue without allocating.
    #[inline]
    pub fn inc_drop(&self) {
        self.drops_total.inc();
    }

    /// Counts written edges without allocating.
    #[inline]
    pub fn add_edges_written(&self, n: u64) {
        self.edges_written_total.add(n);
    }

    /// Counts one skipped edge for the supplied reason without allocating.
    #[inline]
    pub fn inc_skip(&self, reason: TemporalSkipReason) {
        self.skipped.inc(reason);
    }

    /// Records cycle duration in seconds without allocating.
    #[inline]
    pub fn observe_cycle_duration(&self, seconds: f64) {
        if brain_telemetry::ENABLED {
            self.cycle_duration_seconds
                .observe_ns((seconds * 1_000_000_000.0).round() as u64);
        }
    }

    /// Records an edge gap in seconds without allocating.
    #[inline]
    pub fn observe_gap_seconds(&self, seconds: f64) {
        if brain_telemetry::ENABLED {
            self.gap_seconds
                .observe_ns((seconds * 1_000_000_000.0).round() as u64);
        }
    }

    /// Copies counters and allocates histogram snapshots for exposition.
    #[must_use]
    pub fn snapshot(&self) -> TemporalEdgeMetricsSnapshot {
        TemporalEdgeMetricsSnapshot {
            drops_total: self.drops_total.get(),
            edges_written_total: self.edges_written_total.get(),
            skipped_no_prev: self.skipped.get(TemporalSkipReason::NoPrev),
            skipped_out_of_order: self.skipped.get(TemporalSkipReason::OutOfOrder),
            skipped_tombstoned: self.skipped.get(TemporalSkipReason::Tombstoned),
            skipped_cross_session: self.skipped.get(TemporalSkipReason::CrossContext),
            skipped_window_exceeded: self.skipped.get(TemporalSkipReason::WindowExceeded),
            skipped_below_topical: self.skipped.get(TemporalSkipReason::BelowTopical),
            cycle_duration_seconds: self.cycle_duration_seconds.snapshot(),
            gap_seconds: self.gap_seconds.snapshot(),
        }
    }
}

impl Default for TemporalEdgeMetrics {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct TemporalEdgeMetricsSnapshot {
    pub drops_total: u64,
    pub edges_written_total: u64,
    pub skipped_no_prev: u64,
    pub skipped_out_of_order: u64,
    pub skipped_tombstoned: u64,
    pub skipped_cross_session: u64,
    pub skipped_window_exceeded: u64,
    pub skipped_below_topical: u64,
    pub cycle_duration_seconds: HistogramSnapshot,
    pub gap_seconds: HistogramSnapshot,
}
