use std::time::Duration;

use brain_telemetry::{
    Buckets, Histogram, HistogramSnapshot, HistogramVec, Labels, StageTimer, Unit,
};

static ENCODE_STAGE_BUCKETS: Buckets = Buckets {
    unit: Unit::Millis,
    le: &[
        0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0,
        1000.0, 2500.0, 5000.0, 10000.0,
    ],
};

brain_telemetry::label_enum! {
    pub enum EncodeStage {
        Validate => "validate",
        Owner => "owner",
        Select => "select",
        Dedup => "dedup",
        Embed => "embed",
        Stage => "stage",
        WalAppend => "wal_append",
        Commit => "commit",
    }
}

/// Stage label values in declaration order.
pub const ENCODE_STAGE_LABELS: &[&str] = EncodeStage::NAMES;

#[derive(Debug)]
/// Stage metrics with storage sized by the fixed ENCODE stage set.
pub struct EncodeStageMetrics {
    latency_ms: HistogramVec<EncodeStage>,
}

impl EncodeStageMetrics {
    /// Creates one histogram per stage when telemetry is enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            latency_ms: HistogramVec::new(&ENCODE_STAGE_BUCKETS),
        }
    }

    /// Records a supplied duration with no allocation or clock read.
    #[inline]
    pub fn record(&self, stage: EncodeStage, elapsed: Duration) {
        self.latency_ms.observe_duration(stage, elapsed);
    }

    /// Starts an allocation-free guard that records on drop at the Timers tier or above.
    #[must_use]
    #[inline]
    pub fn start(&self, stage: EncodeStage) -> EncodeStageTimer<'_> {
        EncodeStageTimer {
            _timer: self.latency_ms.start(stage),
        }
    }

    /// Collects histograms in stage order, allocating their bucket counts when enabled.
    #[must_use]
    pub fn snapshot(&self) -> EncodeStageMetricsSnapshot {
        // Disabled telemetry supplies no entries. Keep one empty snapshot per stage.
        let mut snapshots = self.latency_ms.iter().map(|(_, snapshot)| snapshot);
        EncodeStageMetricsSnapshot {
            latency_ms: std::array::from_fn(|_| {
                snapshots
                    .next()
                    .unwrap_or_else(|| Histogram::new(&ENCODE_STAGE_BUCKETS).snapshot())
            }),
        }
    }
}

impl Default for EncodeStageMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Allocation-free drop guard for a single stage.
pub struct EncodeStageTimer<'a> {
    _timer: StageTimer<'a>,
}

/// Stage latency snapshots in milliseconds.
#[derive(Debug, Clone)]
pub struct EncodeStageMetricsSnapshot {
    /// Histograms in [`ENCODE_STAGE_LABELS`] order.
    pub latency_ms: [HistogramSnapshot; ENCODE_STAGE_LABELS.len()],
}

impl EncodeStageMetricsSnapshot {
    /// Returns a stage's observation count by index.
    #[must_use]
    pub fn count(&self, stage: EncodeStage) -> u64 {
        self.latency_ms[stage.index()].count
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
            assert!(histogram.cumulative.iter().all(|&count| count == 0));
        }
    }

    #[test]
    fn record_observes_only_the_selected_stage() {
        let metrics = EncodeStageMetrics::new();
        metrics.record(EncodeStage::Owner, Duration::from_micros(500));

        let snapshot = metrics.snapshot();
        for (label, histogram) in ENCODE_STAGE_LABELS.iter().zip(&snapshot.latency_ms) {
            let selected = brain_telemetry::ENABLED && *label == "owner";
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
        let metrics = EncodeStageMetrics::new();
        let expected = u64::from(brain_telemetry::at_least(brain_telemetry::Level::Timers));
        let timer = metrics.start(EncodeStage::Validate);
        assert_eq!(metrics.snapshot().count(EncodeStage::Validate), 0);
        drop(timer);

        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.count(EncodeStage::Validate), expected);
        assert_eq!(
            snapshot
                .latency_ms
                .iter()
                .map(|stage| stage.count)
                .sum::<u64>(),
            expected
        );
    }
}
