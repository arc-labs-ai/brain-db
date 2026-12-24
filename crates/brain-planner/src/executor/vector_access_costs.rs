//! The shard's measured costs of the memory-vector lane, read by the planner to choose a
//! lane's access path and written by the executor after every lane it carries out.

use std::num::NonZeroUsize;
use std::time::Duration;

use brain_core::deadline::MeasuredCost;

use crate::executor::ResidentSpaceVectors;
use crate::query::{AnnState, VectorAccessStats, VectorCosts};

/// Running means of one shard's memory-vector lane work: one exact-scan row, one index
/// probe with its exact re-scores, and the recall execution after the lane. Lock-free; one
/// per shard, shared by every recall the shard runs.
#[derive(Debug, Default)]
pub struct VectorAccessCosts {
    exact_row: MeasuredCost,
    ann_probe: MeasuredCost,
    rest: MeasuredCost,
}

impl VectorAccessCosts {
    /// The means observed so far; a cost never observed is `None`.
    #[must_use]
    pub fn costs(&self) -> VectorCosts {
        VectorCosts::new(
            self.exact_row.mean(),
            self.ann_probe.mean(),
            self.rest.mean(),
        )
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
        let ef_search =
            NonZeroUsize::new(vectors.memory_ann().params().ef_search).unwrap_or(NonZeroUsize::MIN);
        VectorAccessStats::new(ann, self.costs(), time_left, ef_search)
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
        costs.record_exact(Duration::from_millis(8), 1_000);
        assert_eq!(costs.costs().exact_row(), Some(Duration::from_micros(6)));
        let past_u32 = u64::from(u32::MAX) * 2;
        costs.record_exact(Duration::from_secs(past_u32), past_u32);
        assert!(costs.costs().exact_row().is_some());
    }

    #[test]
    fn probes_and_the_rest_of_execution_are_measured_apart() {
        let costs = VectorAccessCosts::default();
        costs.record_ann(Duration::from_micros(300));
        costs.record_rest(Duration::from_millis(2));
        let measured = costs.costs();
        assert_eq!(measured.ann_probe(), Some(Duration::from_micros(300)));
        assert_eq!(measured.rest(), Some(Duration::from_millis(2)));
        assert_eq!(measured.exact_row(), None);
    }
}
