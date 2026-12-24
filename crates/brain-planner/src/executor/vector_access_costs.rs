//! The shard's measured costs of the memory-vector lane, read by the planner to choose a
//! lane's access path and written by the executor after every lane it carries out.

use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::executor::ResidentSpaceVectors;
use crate::query::{AnnState, VectorAccessStats, VectorCosts};

/// Adaptive estimates of one shard's memory-vector lane work: one exact-scan row, one index
/// probe with its exact re-scores, and the recall execution after the lane. Lock-free; one
/// per shard, shared by every recall the shard runs.
#[derive(Debug, Default)]
pub struct VectorAccessCosts {
    exact_row: AdaptiveCost,
    ann_probe: AdaptiveCost,
    rest: AdaptiveCost,
}

/// A cost estimate that follows the shard's recent work. The `n`-th sample moves the
/// estimate by `(sample − estimate) / √n`: the first sample is taken whole, and the step
/// shrinks as samples accumulate so noise averages out, but more slowly than a cumulative
/// mean's `1/n`. A sample's weight therefore decays as later samples arrive (the estimate's
/// effective memory is about `√n` samples rather than all `n`), so the estimate keeps
/// adapting when caches warm or the load changes. The mean absolute deviation from the
/// estimate follows the same steps. Concurrent updates may interleave; each leaves an
/// estimate between the old one and its sample.
#[derive(Debug, Default)]
struct AdaptiveCost {
    nanos: AtomicU64,
    deviation: AtomicU64,
    samples: AtomicU64,
}

impl AdaptiveCost {
    fn record(&self, sample: Duration) {
        let n = self
            .samples
            .fetch_add(1, Ordering::AcqRel)
            .saturating_add(1);
        let sample = sample.as_nanos().min(u128::from(u64::MAX)) as f64;
        let step = 1.0 / (n as f64).sqrt();
        let mut before = sample;
        let _ = self
            .nanos
            .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                let held = held as f64;
                before = held;
                let next = if n == 1 {
                    sample
                } else {
                    held + (sample - held) * step
                };
                Some(next.max(0.0) as u64)
            });
        if n > 1 {
            let distance = (sample - before).abs();
            let _ = self
                .deviation
                .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                    let held = held as f64;
                    Some((held + (distance - held) * step).max(0.0) as u64)
                });
        }
    }

    /// The mean absolute deviation from the estimate.
    fn spread(&self) -> Option<Duration> {
        self.mean()
            .map(|_| Duration::from_nanos(self.deviation.load(Ordering::Acquire)))
    }

    /// The estimate plus its mean absolute deviation.
    fn upper(&self) -> Option<Duration> {
        self.mean().map(|mean| {
            mean.saturating_add(Duration::from_nanos(self.deviation.load(Ordering::Acquire)))
        })
    }

    fn mean(&self) -> Option<Duration> {
        (self.samples.load(Ordering::Acquire) > 0)
            .then(|| Duration::from_nanos(self.nanos.load(Ordering::Acquire)))
    }
}

impl VectorAccessCosts {
    /// The estimates so far; a cost never observed is `None`. The rest of execution is its
    /// estimate plus its mean absolute deviation: the time a lane stopping at its share must
    /// leave so the rest of a typical recall still fits the deadline. The deviation is also
    /// the rest's spread from recall to recall.
    #[must_use]
    pub fn costs(&self) -> VectorCosts {
        let costs = VectorCosts::new(
            self.exact_row.mean(),
            self.ann_probe.mean(),
            self.rest.upper(),
        );
        match self.rest.spread() {
            Some(spread) => costs.with_rest_spread(spread),
            None => costs,
        }
    }

    /// What the planner reads to choose the memory-vector lane's path over `vectors`: the
    /// index state `ann` pinned for the read, these measured costs, the time the request has
    /// left, and the beam the space's index parameters ask of a probe.
    #[must_use]
    pub fn access_stats(
        &self,
        vectors: &ResidentSpaceVectors,
        ann: AnnState,
        time_left: Duration,
    ) -> VectorAccessStats {
        let params = vectors.memory_ann().params();
        let ef_search = NonZeroUsize::new(params.ef_search).unwrap_or(NonZeroUsize::MIN);
        let stats = VectorAccessStats::new(ann, self.costs(), time_left, ef_search);
        match NonZeroUsize::new(params.ef_search_max) {
            Some(max_beam) => stats.with_max_beam(max_beam),
            None => stats,
        }
    }

    /// One exact scan that visited `rows` rows in `elapsed`; a scan that visited no row
    /// measures no per-row cost.
    pub fn record_exact(&self, elapsed: Duration, rows: u64) {
        if rows == 0 {
            return;
        }
        let nanos = elapsed.as_nanos() / u128::from(rows);
        self.exact_row.record(Duration::from_nanos(
            u64::try_from(nanos).unwrap_or(u64::MAX),
        ));
    }

    /// One index probe with its exact re-scores, taking `elapsed`.
    pub fn record_ann(&self, elapsed: Duration) {
        self.ann_probe.record(elapsed);
    }

    /// The recall execution after the lane, taking `elapsed`.
    pub fn record_rest(&self, elapsed: Duration) {
        self.rest.record(elapsed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unmeasured_shard_reports_no_cost() {
        assert_eq!(VectorAccessCosts::default().costs(), VectorCosts::default());
    }

    #[test]
    fn an_exact_scan_records_its_cost_per_visited_row() {
        let costs = VectorAccessCosts::default();
        costs.record_exact(Duration::from_millis(4), 0);
        assert_eq!(costs.costs().exact_row(), None);
        costs.record_exact(Duration::from_millis(4), 1_000);
        assert_eq!(costs.costs().exact_row(), Some(Duration::from_micros(4)));
        costs.record_exact(Duration::from_millis(8), 1_000);
        let second = costs.costs().exact_row().unwrap();
        assert!(second > Duration::from_micros(4) && second < Duration::from_micros(8));
        let past_u32 = u64::from(u32::MAX) * 2;
        costs.record_exact(Duration::from_secs(past_u32), past_u32);
        assert!(costs.costs().exact_row().is_some());
    }

    /// After a shift in the work, the estimate moves to the new cost faster than a
    /// cumulative mean would: it adapts instead of carrying the old cost forever.
    #[test]
    fn a_cost_estimate_follows_a_shift_in_the_work() {
        let costs = VectorAccessCosts::default();
        for _ in 0..1_000 {
            costs.record_ann(Duration::from_millis(10));
        }
        for _ in 0..1_000 {
            costs.record_ann(Duration::from_millis(1));
        }
        let adaptive = costs.costs().ann_probe().unwrap();
        // The cumulative mean of the same samples.
        let cumulative = Duration::from_micros(5_500);
        assert!(adaptive < cumulative, "{adaptive:?}");
        assert!(adaptive >= Duration::from_millis(1));
    }

    #[test]
    fn probes_and_the_rest_of_execution_are_measured_apart() {
        let costs = VectorAccessCosts::default();
        costs.record_ann(Duration::from_micros(300));
        costs.record_rest(Duration::from_millis(2));
        let measured = costs.costs();
        assert_eq!(measured.ann_probe(), Some(Duration::from_micros(300)));
        assert_eq!(measured.rest(), Some(Duration::from_millis(2)));
        // A varying rest leaves room for its deviation beyond its estimate.
        costs.record_rest(Duration::from_millis(6));
        let rest = costs.costs().rest().unwrap();
        let estimate = costs.rest.mean().unwrap();
        assert!(rest > estimate, "{rest:?} {estimate:?}");
        assert_eq!(measured.exact_row(), None);
    }
}
