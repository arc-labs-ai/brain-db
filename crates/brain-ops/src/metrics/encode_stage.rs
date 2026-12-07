use std::time::{Duration, Instant};

use super::histograms::{WorkerHistogram, WorkerHistogramSnapshot};

const ENCODE_STAGE_BUCKETS_MS: &[f64] = &[
    0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0,
    1000.0, 2500.0, 5000.0, 10000.0,
];

/// Stages have append-only indices into [`ENCODE_STAGE_LABELS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncodeStage {
    Validate = 0,
    Owner = 1,
    Select = 2,
    Dedup = 3,
    Embed = 4,
    Stage = 5,
    WalAppend = 6,
    Commit = 7,
}

pub const ENCODE_STAGE_LABELS: &[&str; EncodeStage::Commit as usize + 1] = &[
    "validate",
    "owner",
    "select",
    "dedup",
    "embed",
    "stage",
    "wal_append",
    "commit",
];

#[derive(Debug)]
pub struct EncodeStageMetrics {
    latency_ms: [WorkerHistogram; ENCODE_STAGE_LABELS.len()],
}

impl EncodeStageMetrics {
    #[must_use]
    pub fn new() -> Self {
        Self {
            latency_ms: std::array::from_fn(|_| WorkerHistogram::new(ENCODE_STAGE_BUCKETS_MS)),
        }
    }

    pub fn record(&self, stage: EncodeStage, elapsed: Duration) {
        self.latency_ms[stage as usize].observe(elapsed.as_secs_f64() * 1_000.0);
    }

    /// Records one observation when the returned guard drops.
    #[must_use]
    pub fn start(&self, stage: EncodeStage) -> EncodeStageTimer<'_> {
        EncodeStageTimer {
            metrics: self,
            stage,
            started: Instant::now(),
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> EncodeStageMetricsSnapshot {
        EncodeStageMetricsSnapshot {
            latency_ms: std::array::from_fn(|index| self.latency_ms[index].snapshot()),
        }
    }
}

impl Default for EncodeStageMetrics {
    fn default() -> Self {
        Self::new()
    }
}

pub struct EncodeStageTimer<'a> {
    metrics: &'a EncodeStageMetrics,
    stage: EncodeStage,
    started: Instant,
}

impl Drop for EncodeStageTimer<'_> {
    fn drop(&mut self) {
        self.metrics.record(self.stage, self.started.elapsed());
    }
}

#[derive(Debug, Clone)]
pub struct EncodeStageMetricsSnapshot {
    /// Histograms in [`ENCODE_STAGE_LABELS`] order.
    pub latency_ms: [WorkerHistogramSnapshot; ENCODE_STAGE_LABELS.len()],
}

impl EncodeStageMetricsSnapshot {
    #[must_use]
    pub fn count(&self, stage: EncodeStage) -> u64 {
        self.latency_ms[stage as usize].count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_snapshot_is_zeroed() {
        let snapshot = EncodeStageMetrics::new().snapshot();
        for histogram in &snapshot.latency_ms {
            assert_eq!(histogram.count, 0);
            assert_eq!(histogram.sum, 0.0);
            assert!(histogram
                .buckets
                .iter()
                .all(|bucket| bucket.cumulative_count == 0));
        }
    }

    #[test]
    fn record_observes_only_the_selected_stage() {
        let metrics = EncodeStageMetrics::new();
        metrics.record(EncodeStage::Owner, Duration::from_micros(500));

        let snapshot = metrics.snapshot();
        for (label, histogram) in ENCODE_STAGE_LABELS.iter().zip(&snapshot.latency_ms) {
            let selected = *label == "owner";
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
        let metrics = EncodeStageMetrics::new();
        let timer = metrics.start(EncodeStage::Validate);
        assert_eq!(metrics.snapshot().count(EncodeStage::Validate), 0);
        drop(timer);

        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.count(EncodeStage::Validate), 1);
        assert_eq!(
            snapshot
                .latency_ms
                .iter()
                .map(|stage| stage.count)
                .sum::<u64>(),
            1
        );
    }
}
