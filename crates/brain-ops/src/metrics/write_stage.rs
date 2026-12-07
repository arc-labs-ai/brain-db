//! Per-stage latency in milliseconds for the synchronous write path.

use std::time::Duration;

use brain_telemetry::{
    label_enum, Buckets, Histogram, HistogramSnapshot, Labels, StageTimer, Unit,
};

/// Bucket bounds (milliseconds) for the WAL append stage.
pub static WAL_APPEND_MS_BUCKETS: Buckets = Buckets {
    le: &[
        0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0,
    ],
    unit: Unit::Millis,
};

/// Bucket bounds (milliseconds) for the redb commit stage.
pub static REDB_COMMIT_MS_BUCKETS: Buckets = Buckets {
    le: &[
        0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0,
    ],
    unit: Unit::Millis,
};

/// Bucket bounds (milliseconds) for the redb apply stage.
///
/// Apply mutates B-tree pages in memory and never fsyncs — the
/// durability cost belongs to the commit that follows — so a healthy
/// apply sits in the tens of microseconds. The bounds start finer than
/// the commit's and still reach far, because apply scales with the
/// number of phases in a multi-phase write while commit does not.
pub static REDB_APPLY_MS_BUCKETS: Buckets = Buckets {
    le: &[
        0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 25.0, 100.0, 250.0,
    ],
    unit: Unit::Millis,
};

/// Bucket bounds (milliseconds) for the HNSW insert stage.
pub static HNSW_INSERT_MS_BUCKETS: Buckets = Buckets {
    le: &[
        0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0,
    ],
    unit: Unit::Millis,
};

/// Bucket bounds (milliseconds) for the lexical-index hand-off stage.
pub static TANTIVY_INDEX_MS_BUCKETS: Buckets = Buckets {
    le: &[
        0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0, 50.0, 100.0, 500.0, 1000.0,
    ],
    unit: Unit::Millis,
};

label_enum! {
    pub enum WriteStage {
        WalAppend => "wal_append",
        RedbCommit => "redb_commit",
        HnswInsert => "hnsw_insert",
        TantivyIndex => "tantivy_index",
        RedbApply => "redb_apply",
    }
}

/// Label values published by the write-stage histogram, in slot order.
pub const WRITE_STAGE_LABELS: &[&str] = WriteStage::NAMES;

impl WriteStage {
    /// Returns the millisecond bounds for this stage without allocating.
    #[must_use]
    pub fn buckets(self) -> &'static [f64] {
        self.bucket_spec().le
    }

    fn bucket_spec(self) -> &'static Buckets {
        match self {
            Self::WalAppend => &WAL_APPEND_MS_BUCKETS,
            Self::RedbCommit => &REDB_COMMIT_MS_BUCKETS,
            Self::HnswInsert => &HNSW_INSERT_MS_BUCKETS,
            Self::TantivyIndex => &TANTIVY_INDEX_MS_BUCKETS,
            Self::RedbApply => &REDB_APPLY_MS_BUCKETS,
        }
    }

    /// Returns the static label for this stage.
    #[must_use]
    pub fn label(self) -> &'static str {
        WRITE_STAGE_LABELS[self.index()]
    }
}

/// Latency histograms for the ack path's stages, one per
/// [`WriteStage`]. Lives inside [`super::writer::WriterMetrics`] so
/// the write path threads a single `Arc` and one snapshot covers the
/// whole family; the type stays separate because the stage labels and
/// the phase tags are independent axes.
#[derive(Debug)]
pub struct WriteStageMetrics {
    /// Indexed by [`WriteStage`].
    latency_ms: [Histogram; WriteStage::ALL.len()],
}

impl WriteStageMetrics {
    /// Construct a zeroed instance with each stage's own bounds.
    #[must_use]
    pub fn new() -> Self {
        Self {
            latency_ms: WriteStage::ALL.map(|stage| Histogram::new(stage.bucket_spec())),
        }
    }

    /// Records one run of the stage without allocating.
    #[inline]
    pub fn record(&self, stage: WriteStage, elapsed: Duration) {
        self.latency_ms[stage.index()].observe_duration(elapsed);
    }

    /// Measures the stage on scope exit, reading the clock only at the Timers tier or higher.
    #[inline]
    pub fn start(&self, stage: WriteStage) -> StageTimer<'_> {
        StageTimer::new(&self.latency_ms[stage.index()])
    }

    /// Allocates a snapshot of each stage in label order.
    #[must_use]
    pub fn snapshot(&self) -> WriteStageMetricsSnapshot {
        WriteStageMetricsSnapshot {
            latency_ms: self.latency_ms.iter().map(Histogram::snapshot).collect(),
        }
    }
}

impl Default for WriteStageMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot of [`WriteStageMetrics`]. `latency_ms` is
/// indexed in [`WRITE_STAGE_LABELS`] order.
#[derive(Debug, Clone)]
pub struct WriteStageMetricsSnapshot {
    pub latency_ms: Vec<HistogramSnapshot>,
}

impl WriteStageMetricsSnapshot {
    /// Observation count for one stage.
    #[must_use]
    pub fn count(&self, stage: WriteStage) -> u64 {
        self.latency_ms[stage.index()].count
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_timer_observes_its_stage_even_when_its_scope_returns_early() {
        let m = WriteStageMetrics::new();

        fn apply_phases(m: &WriteStageMetrics, fail: bool) -> Result<u32, String> {
            let _timer = m.start(WriteStage::RedbApply);
            if fail {
                return Err("phase apply failed".to_string());
            }
            Ok(1)
        }

        assert!(apply_phases(&m, true).is_err());
        assert_eq!(
            m.snapshot().count(WriteStage::RedbApply),
            u64::from(brain_telemetry::ENABLED),
            "an early return must still observe the stage",
        );
    }

    #[test]
    fn dropping_a_timer_early_ends_its_stage_before_the_next_begins() {
        let m = WriteStageMetrics::new();
        let apply = m.start(WriteStage::RedbApply);
        assert_eq!(m.snapshot().count(WriteStage::RedbApply), 0);
        drop(apply);

        let commit = m.start(WriteStage::RedbCommit);
        let expected = u64::from(brain_telemetry::ENABLED);
        assert_eq!(m.snapshot().count(WriteStage::RedbApply), expected);
        assert_eq!(m.snapshot().count(WriteStage::RedbCommit), 0);
        drop(commit);
        assert_eq!(m.snapshot().count(WriteStage::RedbCommit), expected);
    }

    #[test]
    fn stage_labels_match_discriminants() {
        assert_eq!(WriteStage::WalAppend.label(), "wal_append");
        assert_eq!(WriteStage::RedbCommit.label(), "redb_commit");
        assert_eq!(WriteStage::HnswInsert.label(), "hnsw_insert");
        assert_eq!(WriteStage::TantivyIndex.label(), "tantivy_index");
        assert_eq!(WriteStage::RedbApply.label(), "redb_apply");
        assert_eq!(WRITE_STAGE_LABELS.len(), 5);
    }

    #[test]
    fn each_stage_records_into_its_own_histogram() {
        let m = WriteStageMetrics::new();
        m.record(WriteStage::WalAppend, Duration::from_micros(800));
        m.record(WriteStage::WalAppend, Duration::from_micros(200));
        m.record(WriteStage::HnswInsert, Duration::from_micros(300));
        let s = m.snapshot();
        let enabled = u64::from(brain_telemetry::ENABLED);
        assert_eq!(s.count(WriteStage::WalAppend), 2 * enabled);
        assert_eq!(s.count(WriteStage::HnswInsert), enabled);
        assert_eq!(s.count(WriteStage::RedbCommit), 0);
        assert_eq!(s.count(WriteStage::TantivyIndex), 0);
        assert_eq!(s.count(WriteStage::RedbApply), 0);
        // 800 µs + 200 µs == 1 ms, in the family's millisecond unit.
        let sum = s.latency_ms[WriteStage::WalAppend as usize].sum;
        assert!((sum - enabled as f64).abs() < 1e-6, "sum was {sum} ms");
    }

    #[test]
    fn stage_bucket_bounds_are_ascending_and_distinct_per_stage() {
        for stage in [
            WriteStage::WalAppend,
            WriteStage::RedbCommit,
            WriteStage::HnswInsert,
            WriteStage::TantivyIndex,
            WriteStage::RedbApply,
        ] {
            let b = stage.buckets();
            assert!(b.windows(2).all(|w| w[0] < w[1]), "{stage:?} not ascending");
        }
        assert_ne!(
            WriteStage::HnswInsert.buckets()[0],
            WriteStage::TantivyIndex.buckets()[0],
            "stages must carry bounds tuned to their own range",
        );
    }
}
