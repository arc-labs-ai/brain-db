use std::marker::PhantomData;
#[cfg(feature = "enabled")]
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use super::labels::Labels;
use crate::StageTimer;

/// Unit of the reported bounds and sum.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unit {
    /// Report durations in milliseconds.
    Millis,
    /// Report durations in seconds.
    Seconds,
    /// Report raw counts.
    Count,
}

#[cfg(feature = "enabled")]
impl Unit {
    fn scale(self) -> f64 {
        match self {
            Self::Millis => 1_000_000.0,
            Self::Seconds => 1_000_000_000.0,
            Self::Count => 1.0,
        }
    }
}

/// Static bucket definition, borrowed for the lifetime of the histogram.
#[derive(Debug)]
pub struct Buckets {
    /// Inclusive bounds in ascending order, in the reported unit.
    pub le: &'static [f64],
    /// Unit of the bounds and the reported sum.
    pub unit: Unit,
}

/// Fixed buckets with allocation-free, multi-writer recording.
/// With telemetry disabled, this type occupies no storage.
#[derive(Debug)]
pub struct Histogram {
    #[cfg(feature = "enabled")]
    buckets: &'static Buckets,
    #[cfg(feature = "enabled")]
    thresholds: Box<[u64]>,
    #[cfg(feature = "enabled")]
    counts: Box<[AtomicU64]>,
    #[cfg(feature = "enabled")]
    sum: AtomicU64,
}

/// Scraped histogram data. The finite bucket counts and total are
/// accumulated from the same reads. The sum is loaded independently.
#[derive(Clone, Debug)]
pub struct HistogramSnapshot {
    /// Original finite bounds in the reported unit, borrowed without allocation.
    pub le: &'static [f64],
    /// Unit of the bounds and sum.
    pub unit: Unit,
    /// Cumulative counts in bound order, with one allocated entry per bound.
    pub cumulative: Vec<u64>,
    /// Total observations, including observations above the highest bound.
    pub count: u64,
    /// Observation sum in the reported unit.
    pub sum: f64,
}

impl Histogram {
    /// Allocates one threshold per finite bound and one counter per bucket,
    /// including the overflow bucket. Disabled telemetry allocates nothing.
    ///
    /// # Panics
    ///
    /// With telemetry enabled, panics if bounds are empty, non-finite,
    /// negative, out of integer range, or fail to increase strictly before
    /// or after conversion to integer thresholds.
    #[must_use]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn new(buckets: &'static Buckets) -> Self {
        #[cfg(feature = "enabled")]
        {
            assert!(!buckets.le.is_empty(), "histogram requires finite bounds");
            assert!(
                buckets.le.windows(2).all(|pair| pair[0] < pair[1]),
                "histogram bounds must increase strictly"
            );
            let thresholds: Box<[u64]> = buckets
                .le
                .iter()
                .map(|&bound| {
                    assert!(
                        bound.is_finite() && bound >= 0.0,
                        "histogram bounds must be finite and nonnegative"
                    );
                    let threshold = match buckets.unit {
                        Unit::Count => bound.ceil(),
                        unit => (bound * unit.scale()).round(),
                    };
                    assert!(
                        threshold < u64::MAX as f64,
                        "histogram bound exceeds integer range"
                    );
                    threshold as u64
                })
                .collect();
            assert!(
                thresholds.windows(2).all(|pair| pair[0] < pair[1]),
                "histogram thresholds must increase strictly"
            );
            let counts = (0..=thresholds.len()).map(|_| AtomicU64::new(0)).collect();
            Self {
                buckets,
                thresholds,
                counts,
                sum: AtomicU64::new(0),
            }
        }
        #[cfg(not(feature = "enabled"))]
        {
            let _ = buckets;
            Self {}
        }
    }

    /// Records elapsed time with nanosecond precision, without allocating.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn observe_duration(&self, duration: Duration) {
        #[cfg(feature = "enabled")]
        self.observe_ns(duration.as_nanos().min(u128::from(u64::MAX)) as u64);
        #[cfg(not(feature = "enabled"))]
        let _ = duration;
    }

    /// Records integer nanoseconds in a duration histogram without allocating.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn observe_ns(&self, ns: u64) {
        #[cfg(feature = "enabled")]
        self.observe(ns);
        #[cfg(not(feature = "enabled"))]
        let _ = ns;
    }

    /// Records an integer observation in a count histogram without allocating.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn observe_count(&self, count: u64) {
        #[cfg(feature = "enabled")]
        self.observe(count);
        #[cfg(not(feature = "enabled"))]
        let _ = count;
    }

    /// Converts milliseconds to nanoseconds and records them without allocating.
    /// Negative and NaN inputs become zero. Values above range saturate.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn observe_ms(&self, ms: f64) {
        #[cfg(feature = "enabled")]
        self.observe_ns((ms * Unit::Millis.scale()).round() as u64);
        #[cfg(not(feature = "enabled"))]
        let _ = ms;
    }

    #[cfg(feature = "enabled")]
    #[inline]
    fn observe(&self, value: u64) {
        let bucket = self
            .thresholds
            .partition_point(|&threshold| threshold < value);
        // Bucket and sum counters are independent. Scrapes accept concurrent updates between loads.
        self.counts[bucket].fetch_add(1, Ordering::Relaxed);
        self.sum.fetch_add(value, Ordering::Relaxed);
    }

    /// Allocates one cumulative count per bound. Counts and the internal
    /// integer sum wrap at the integer limit. Disabled telemetry returns an
    /// empty snapshot without allocating.
    #[must_use]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn snapshot(&self) -> HistogramSnapshot {
        #[cfg(feature = "enabled")]
        {
            let mut count = 0u64;
            let cumulative = self.counts[..self.thresholds.len()]
                .iter()
                .map(|bucket| {
                    count = count.wrapping_add(bucket.load(Ordering::Relaxed));
                    count
                })
                .collect();
            count = count.wrapping_add(self.counts[self.thresholds.len()].load(Ordering::Relaxed));
            HistogramSnapshot {
                le: self.buckets.le,
                unit: self.buckets.unit,
                cumulative,
                count,
                sum: self.sum.load(Ordering::Relaxed) as f64 / self.buckets.unit.scale(),
            }
        }
        #[cfg(not(feature = "enabled"))]
        HistogramSnapshot {
            le: &[],
            unit: Unit::Count,
            cumulative: Vec::new(),
            count: 0,
            sum: 0.0,
        }
    }
}

/// One fixed histogram per label, indexed in label declaration order.
/// With telemetry disabled, this type occupies no storage.
#[derive(Debug)]
pub struct HistogramVec<L: Labels> {
    #[cfg(feature = "enabled")]
    histograms: Box<[Histogram]>,
    labels: PhantomData<L>,
}

impl<L: Labels> HistogramVec<L> {
    /// Allocates one histogram per label with the same bounds.
    /// Disabled telemetry allocates nothing.
    ///
    /// # Panics
    ///
    /// With telemetry enabled, each histogram requires valid bounds as
    /// documented by [`Histogram::new`].
    #[must_use]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn new(buckets: &'static Buckets) -> Self {
        #[cfg(not(feature = "enabled"))]
        let _ = buckets;
        Self {
            #[cfg(feature = "enabled")]
            histograms: L::NAMES.iter().map(|_| Histogram::new(buckets)).collect(),
            labels: PhantomData,
        }
    }

    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    fn histogram(&self, label: L) -> &Histogram {
        #[cfg(feature = "enabled")]
        {
            &self.histograms[label.index()]
        }
        #[cfg(not(feature = "enabled"))]
        {
            let _ = label;
            &Histogram {}
        }
    }

    /// Records elapsed time for a label without allocating.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn observe_duration(&self, label: L, duration: Duration) {
        self.histogram(label).observe_duration(duration);
    }

    /// Records integer nanoseconds for a label without allocating.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn observe_ns(&self, label: L, ns: u64) {
        self.histogram(label).observe_ns(ns);
    }

    /// Records an integer observation for a label without allocating.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn observe_count(&self, label: L, count: u64) {
        self.histogram(label).observe_count(count);
    }

    /// Converts milliseconds to nanoseconds and records them for a label without allocating.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn observe_ms(&self, label: L, ms: f64) {
        self.histogram(label).observe_ms(ms);
    }

    /// Creates an allocation-free timer for a label.
    #[cfg_attr(feature = "enabled", inline)]
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn start(&self, label: L) -> StageTimer<'_> {
        StageTimer::new(self.histogram(label))
    }

    /// Visits labels in declaration order, allocating one snapshot at a time.
    /// Disabled telemetry returns an empty iterator.
    #[cfg_attr(not(feature = "enabled"), inline(always))]
    pub fn iter(&self) -> impl Iterator<Item = (&'static str, HistogramSnapshot)> + '_ {
        #[cfg(feature = "enabled")]
        {
            L::NAMES
                .iter()
                .copied()
                .zip(self.histograms.iter().map(Histogram::snapshot))
        }
        #[cfg(not(feature = "enabled"))]
        std::iter::empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    crate::label_enum! {
        enum TestLabel { First => "first", Second => "second" }
    }

    #[test]
    fn bucket_edges_are_inclusive() {
        static BUCKETS: Buckets = Buckets {
            le: &[1.5, 5.0],
            unit: Unit::Count,
        };
        static INVALID: [Buckets; 4] = [
            Buckets {
                le: &[],
                unit: Unit::Count,
            },
            Buckets {
                le: &[f64::NAN],
                unit: Unit::Count,
            },
            Buckets {
                le: &[2.0, 1.0],
                unit: Unit::Count,
            },
            Buckets {
                le: &[1.1, 1.2],
                unit: Unit::Count,
            },
        ];
        let histogram = Histogram::new(&BUCKETS);
        for value in [2, 3, 5, 6] {
            histogram.observe_count(value);
        }
        let snapshot = histogram.snapshot();
        if cfg!(feature = "enabled") {
            assert_eq!(snapshot.le, BUCKETS.le);
            assert_eq!(snapshot.cumulative, [1, 3]);
            assert_eq!(snapshot.count, 4);
            assert_eq!(snapshot.sum, 16.0);

            for invalid in &INVALID {
                assert!(std::panic::catch_unwind(|| Histogram::new(invalid)).is_err());
            }
        } else {
            assert_eq!(std::mem::size_of::<Histogram>(), 0);
            assert!(snapshot.le.is_empty());
            assert!(snapshot.cumulative.is_empty());
            assert_eq!(snapshot.count, 0);
            assert_eq!(snapshot.sum, 0.0);
        }
    }

    #[test]
    fn millis_and_seconds_convert_once() {
        static MILLIS: Buckets = Buckets {
            le: &[0.5, 1.5],
            unit: Unit::Millis,
        };
        static SECONDS: Buckets = Buckets {
            le: &[0.0005, 0.0015],
            unit: Unit::Seconds,
        };
        let millis = Histogram::new(&MILLIS);
        let seconds = Histogram::new(&SECONDS);
        for ns in [500_000, 500_001, 1_500_000] {
            millis.observe_ns(ns);
            seconds.observe_duration(Duration::from_nanos(ns));
        }
        millis.observe_ms(0.5);
        seconds.observe_ms(0.5);
        let millis = millis.snapshot();
        let seconds = seconds.snapshot();
        assert_eq!(millis.cumulative, seconds.cumulative);
        assert_eq!(millis.count, seconds.count);
        if cfg!(feature = "enabled") {
            assert_eq!(millis.unit, Unit::Millis);
            assert_eq!(seconds.unit, Unit::Seconds);
            assert_eq!(millis.cumulative, [2, 4]);
            assert_eq!(millis.sum, 3.000001);
            assert_eq!(seconds.sum, 0.003000001);
        } else {
            assert_eq!(millis.sum, 0.0);
            assert_eq!(seconds.sum, 0.0);
        }
    }

    #[test]
    fn snapshot_is_cumulative() {
        static BUCKETS: Buckets = Buckets {
            le: &[1.0, 2.0, 4.0],
            unit: Unit::Count,
        };
        let histograms = HistogramVec::new(&BUCKETS);
        let [first, second] = TestLabel::ALL;
        histograms.observe_count(first, 0);
        histograms.observe_count(first, 5);
        histograms.start(first).cancel();
        let initial: Vec<_> = histograms.iter().collect();
        for _ in 0..1_000 {
            histograms.observe_count(second, 2);
        }
        let final_snapshots: Vec<_> = histograms.iter().collect();
        if cfg!(feature = "enabled") {
            assert_eq!(initial.len(), 2);
            assert_eq!(final_snapshots.len(), initial.len());
            assert_eq!(final_snapshots[0].0, "first");
            assert_eq!(final_snapshots[0].1.cumulative, [1, 1, 1]);
            assert_eq!(final_snapshots[0].1.count, 2);
            assert_eq!(final_snapshots[1].0, "second");
            assert_eq!(final_snapshots[1].1.cumulative, [0, 1_000, 1_000]);
            assert_eq!(final_snapshots[1].1.count, 1_000);
            assert_eq!(
                initial
                    .iter()
                    .map(|(_, s)| s.cumulative.len())
                    .sum::<usize>(),
                final_snapshots
                    .iter()
                    .map(|(_, s)| s.cumulative.len())
                    .sum::<usize>()
            );
        } else {
            assert_eq!(std::mem::size_of::<HistogramVec<TestLabel>>(), 0);
            assert!(initial.is_empty());
            assert!(final_snapshots.is_empty());
        }
    }
}
