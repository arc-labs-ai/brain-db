use std::time::Duration;

use brain_telemetry::{
    Buckets, Counter, Histogram, HistogramSnapshot, HistogramVec, Labels, StageTimer, Unit,
};

static RECALL_STAGE_BUCKETS: Buckets = Buckets {
    unit: Unit::Millis,
    le: &[
        0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0,
        1000.0, 2500.0, 5000.0, 10000.0,
    ],
};

brain_telemetry::label_enum! {
    pub enum RecallStage {
        Embed => "embed",
        OwnerWait => "owner_wait",
        Bind => "bind",
        Postings => "postings",
        Lexical => "lexical",
        Semantic => "semantic",
        Fuse => "fuse",
        Hydrate => "hydrate",
        Answer => "answer",
    }
}

/// Stage label values in declaration order.
pub const RECALL_STAGE_LABELS: &[&str] = RecallStage::NAMES;

/// Stage metrics with storage sized by the fixed RECALL stage set.
pub struct RecallStageMetrics {
    latency_ms: HistogramVec<RecallStage>,
    postings_rebuild_total: Counter,
    postings_rebuild_duration: Histogram,
    rows_scanned_total: Counter,
}

impl RecallStageMetrics {
    /// Creates one histogram per stage when telemetry is enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            latency_ms: HistogramVec::new(&RECALL_STAGE_BUCKETS),
            postings_rebuild_total: Counter::new(),
            postings_rebuild_duration: Histogram::new(&RECALL_STAGE_BUCKETS),
            rows_scanned_total: Counter::new(),
        }
    }

    /// Records a supplied duration with no allocation or clock read.
    #[inline]
    pub fn record(&self, stage: RecallStage, elapsed: Duration) {
        self.latency_ms.observe_duration(stage, elapsed);
    }

    /// Starts an allocation-free guard that records on drop at the Timers tier or above.
    #[must_use]
    #[inline]
    pub fn start(&self, stage: RecallStage) -> RecallStageTimer<'_> {
        RecallStageTimer {
            _timer: self.latency_ms.start(stage),
        }
    }

    /// Records a rebuild and its supplied duration without reading a clock.
    #[inline]
    pub fn record_postings_rebuild(&self, elapsed: Duration) {
        self.postings_rebuild_total.inc();
        self.postings_rebuild_duration.observe_duration(elapsed);
    }

    /// Adds scanned rows to the counter without allocating.
    #[inline]
    pub fn record_rows_scanned(&self, rows: u64) {
        self.rows_scanned_total.add(rows);
    }

    /// Collects histograms in stage order, allocating their bucket counts when enabled.
    #[must_use]
    pub fn snapshot(&self) -> RecallStageMetricsSnapshot {
        // Disabled telemetry supplies no entries. Keep one empty snapshot per stage.
        let mut snapshots = self.latency_ms.iter().map(|(_, snapshot)| snapshot);
        RecallStageMetricsSnapshot {
            latency_ms: std::array::from_fn(|_| {
                snapshots
                    .next()
                    .unwrap_or_else(|| Histogram::new(&RECALL_STAGE_BUCKETS).snapshot())
            }),
            postings_rebuild_total: self.postings_rebuild_total.get(),
            postings_rebuild_duration: self.postings_rebuild_duration.snapshot(),
            rows_scanned_total: self.rows_scanned_total.get(),
        }
    }
}

impl std::fmt::Debug for RecallStageMetrics {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RecallStageMetrics")
            .field("latency_ms", &self.latency_ms)
            .field("postings_rebuild_total", &self.postings_rebuild_total.get())
            .field("postings_rebuild_duration", &self.postings_rebuild_duration)
            .field("rows_scanned_total", &self.rows_scanned_total.get())
            .finish()
    }
}

impl Default for RecallStageMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Allocation-free drop guard for a single stage.
pub struct RecallStageTimer<'a> {
    _timer: StageTimer<'a>,
}

/// Stage latency snapshots in milliseconds.
#[derive(Debug, Clone)]
pub struct RecallStageMetricsSnapshot {
    /// Histograms in [`RECALL_STAGE_LABELS`] order.
    pub latency_ms: [HistogramSnapshot; RECALL_STAGE_LABELS.len()],
    /// Number of observed postings rebuilds.
    pub postings_rebuild_total: u64,
    /// Rebuild duration in milliseconds.
    pub postings_rebuild_duration: HistogramSnapshot,
    /// Total rows scanned by the recall planner.
    pub rows_scanned_total: u64,
}

impl RecallStageMetricsSnapshot {
    /// Returns a stage's observation count by index.
    #[must_use]
    pub fn count(&self, stage: RecallStage) -> u64 {
        self.latency_ms[stage.index()].count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_snapshot_is_zeroed() {
        let snapshot = RecallStageMetrics::new().snapshot();
        for histogram in snapshot
            .latency_ms
            .iter()
            .chain([&snapshot.postings_rebuild_duration])
        {
            assert_eq!(histogram.count, 0);
            assert_eq!(histogram.sum, 0.0);
            assert!(histogram.cumulative.iter().all(|&count| count == 0));
        }
        assert_eq!(snapshot.postings_rebuild_total, 0);
        assert_eq!(snapshot.rows_scanned_total, 0);
    }

    #[test]
    fn record_observes_only_the_selected_stage() {
        let metrics = RecallStageMetrics::new();
        metrics.record(RecallStage::OwnerWait, Duration::from_micros(500));

        let snapshot = metrics.snapshot();
        for (label, histogram) in RECALL_STAGE_LABELS.iter().zip(&snapshot.latency_ms) {
            let selected = brain_telemetry::ENABLED && *label == "owner_wait";
            assert_eq!(histogram.count, u64::from(selected));
            assert_eq!(histogram.sum, if selected { 0.5 } else { 0.0 });
            assert_eq!(
                histogram.cumulative.last().copied().unwrap_or_default(),
                u64::from(selected)
            );
        }
    }

    #[test]
    fn guard_observes_once_on_drop() {
        let metrics = RecallStageMetrics::new();
        let expected = u64::from(brain_telemetry::at_least(brain_telemetry::Level::Timers));
        let timer = metrics.start(RecallStage::Embed);
        assert_eq!(metrics.snapshot().count(RecallStage::Embed), 0);
        drop(timer);

        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.count(RecallStage::Embed), expected);
        assert_eq!(
            snapshot
                .latency_ms
                .iter()
                .map(|stage| stage.count)
                .sum::<u64>(),
            expected
        );
    }

    #[test]
    fn planner_observations_update_their_own_metrics() {
        let metrics = RecallStageMetrics::new();
        let enabled = brain_telemetry::ENABLED;
        let rebuild_count = u64::from(enabled);
        metrics.record_postings_rebuild(Duration::from_micros(500));
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.postings_rebuild_total, rebuild_count);
        assert_eq!(snapshot.postings_rebuild_duration.count, rebuild_count);
        assert_eq!(
            snapshot.postings_rebuild_duration.sum,
            if enabled { 0.5 } else { 0.0 }
        );
        assert_eq!(snapshot.rows_scanned_total, 0);

        metrics.record_rows_scanned(3);
        metrics.record_rows_scanned(4);
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.rows_scanned_total, if enabled { 7 } else { 0 });
        assert_eq!(snapshot.postings_rebuild_total, rebuild_count);
        assert_eq!(snapshot.postings_rebuild_duration.count, rebuild_count);
        assert!(snapshot.latency_ms.iter().all(|stage| stage.count == 0));
    }
}
