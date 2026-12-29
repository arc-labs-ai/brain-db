use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

/// An adaptive duration estimate. Sample `n` moves the estimate and its mean absolute
/// deviation by a fraction `1 / √n` of their respective errors. The first sample sets
/// the estimate. A deviation is published once a sample is compared to an estimate.
#[derive(Debug, Default)]
pub struct AdaptiveCost {
    // Estimates and deviations store nanoseconds plus one. Zero means unmeasured.
    nanos: AtomicU64,
    deviation: AtomicU64,
    samples: AtomicU64,
}

impl AdaptiveCost {
    pub fn record(&self, sample: Duration) {
        let count = self
            .samples
            .fetch_add(1, Ordering::Relaxed)
            .saturating_add(1);
        let step = 1.0 / (count as f64).sqrt();
        let sample = sample.as_nanos().min(u128::from(u64::MAX)) as f64;

        let mut distance = None;
        let _ = self
            .nanos
            .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                let estimate = held.checked_sub(1).map(|nanos| nanos as f64);
                distance = estimate.map(|estimate| (sample - estimate).abs());
                let next =
                    estimate.map_or(sample, |estimate| estimate + (sample - estimate) * step);
                Some((next as u64).saturating_add(1))
            });
        if let Some(distance) = distance {
            let _ = self
                .deviation
                .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                    let deviation = held.saturating_sub(1) as f64;
                    let next = deviation + (distance - deviation) * step;
                    Some((next as u64).saturating_add(1))
                });
        }
    }

    pub fn mean(&self) -> Option<Duration> {
        Self::read(&self.nanos)
    }

    /// The mean absolute deviation, available after two samples.
    pub fn spread(&self) -> Option<Duration> {
        Self::read(&self.deviation)
    }

    fn read(estimate: &AtomicU64) -> Option<Duration> {
        estimate
            .load(Ordering::Acquire)
            .checked_sub(1)
            .map(Duration::from_nanos)
    }
}
