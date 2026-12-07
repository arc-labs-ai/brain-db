use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use super::histograms::{WorkerHistogram, WorkerHistogramSnapshot};

const RECALL_STAGE_BUCKETS_MS: &[f64] = &[
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0,
    1000.0, 2500.0, 5000.0, 10000.0,
];

/// Stages have append-only indices into [`RECALL_STAGE_LABELS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecallStage {
    Embed = 0,
    OwnerWait = 1,
    Bind = 2,
    Postings = 3,
    Lexical = 4,
    Semantic = 5,
    Fuse = 6,
    Hydrate = 7,
    Answer = 8,
}

pub const RECALL_STAGE_LABELS: &[&str; RecallStage::Answer as usize + 1] = &[
    "embed",
    "owner_wait",
    "bind",
    "postings",
    "lexical",
    "semantic",
    "fuse",
    "hydrate",
    "answer",
];

#[derive(Debug)]
pub struct RecallStageMetrics {
    latency_ms: [WorkerHistogram; RECALL_STAGE_LABELS.len()],
    postings_rebuild_total: AtomicU64,
    postings_rebuild_duration: WorkerHistogram,
    rows_scanned_total: AtomicU64,
}

impl RecallStageMetrics {
    #[must_use]
    pub fn new() -> Self {
        Self {
            latency_ms: std::array::from_fn(|_| WorkerHistogram::new(RECALL_STAGE_BUCKETS_MS)),
            postings_rebuild_total: AtomicU64::new(0),
            postings_rebuild_duration: WorkerHistogram::new(RECALL_STAGE_BUCKETS_MS),
            rows_scanned_total: AtomicU64::new(0),
        }
    }

    pub fn record(&self, stage: RecallStage, elapsed: Duration) {
        self.latency_ms[stage as usize].observe(elapsed.as_secs_f64() * 1_000.0);
    }

    /// Records one observation when the returned guard drops.
    #[must_use]
    pub fn start(&self, stage: RecallStage) -> RecallStageTimer<'_> {
        RecallStageTimer {
            metrics: self,
            stage,
            started: Instant::now(),
        }
    }

    pub fn record_postings_rebuild(&self, elapsed: Duration) {
        self.postings_rebuild_total.fetch_add(1, Ordering::Relaxed);
        self.postings_rebuild_duration
            .observe(elapsed.as_secs_f64() * 1_000.0);
    }

    pub fn record_rows_scanned(&self, rows: u64) {
        self.rows_scanned_total.fetch_add(rows, Ordering::Relaxed);
    }

    #[must_use]
    pub fn snapshot(&self) -> RecallStageMetricsSnapshot {
        RecallStageMetricsSnapshot {
            latency_ms: std::array::from_fn(|index| self.latency_ms[index].snapshot()),
            postings_rebuild_total: self.postings_rebuild_total.load(Ordering::Relaxed),
            postings_rebuild_duration: self.postings_rebuild_duration.snapshot(),
            rows_scanned_total: self.rows_scanned_total.load(Ordering::Relaxed),
        }
    }
}

impl Default for RecallStageMetrics {
    fn default() -> Self {
        Self::new()
    }
}

pub struct RecallStageTimer<'a> {
    metrics: &'a RecallStageMetrics,
    stage: RecallStage,
    started: Instant,
}

impl Drop for RecallStageTimer<'_> {
    fn drop(&mut self) {
        self.metrics.record(self.stage, self.started.elapsed());
    }
}

#[derive(Debug, Clone)]
pub struct RecallStageMetricsSnapshot {
    /// Histograms in [`RECALL_STAGE_LABELS`] order.
    pub latency_ms: [WorkerHistogramSnapshot; RECALL_STAGE_LABELS.len()],
    pub postings_rebuild_total: u64,
    /// Rebuild duration in milliseconds.
    pub postings_rebuild_duration: WorkerHistogramSnapshot,
    pub rows_scanned_total: u64,
}

impl RecallStageMetricsSnapshot {
    #[must_use]
    pub fn count(&self, stage: RecallStage) -> u64 {
        self.latency_ms[stage as usize].count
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
            assert!(histogram
                .buckets
                .iter()
                .all(|bucket| bucket.cumulative_count == 0));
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
            let selected = *label == "owner_wait";
            assert_eq!(histogram.count, u64::from(selected));
            assert_eq!(histogram.sum, if selected { 0.5 } else { 0.0 });
            assert_eq!(
                histogram.buckets.last().unwrap().cumulative_count,
                u64::from(selected)
            );
        }
    }

    #[test]
    fn guard_observes_once_on_drop() {
        let metrics = RecallStageMetrics::new();
        let timer = metrics.start(RecallStage::Embed);
        assert_eq!(metrics.snapshot().count(RecallStage::Embed), 0);
        drop(timer);

        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.count(RecallStage::Embed), 1);
        assert_eq!(
            snapshot
                .latency_ms
                .iter()
                .map(|stage| stage.count)
                .sum::<u64>(),
            1
        );
    }

    #[test]
    fn planner_observations_update_their_own_metrics() {
        let metrics = RecallStageMetrics::new();
        metrics.record_postings_rebuild(Duration::from_micros(500));
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.postings_rebuild_total, 1);
        assert_eq!(snapshot.postings_rebuild_duration.count, 1);
        assert_eq!(snapshot.postings_rebuild_duration.sum, 0.5);
        assert_eq!(snapshot.rows_scanned_total, 0);

        metrics.record_rows_scanned(3);
        metrics.record_rows_scanned(4);
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.rows_scanned_total, 7);
        assert_eq!(snapshot.postings_rebuild_total, 1);
        assert_eq!(snapshot.postings_rebuild_duration.count, 1);
        assert!(snapshot.latency_ms.iter().all(|stage| stage.count == 0));
    }
}
