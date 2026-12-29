//! The shard's measured costs of slot binding and the memory-vector lane.

use std::num::NonZeroUsize;
use std::sync::Arc;
use std::time::Duration;

use brain_core::deadline::StageShare;

use super::adaptive_cost::AdaptiveCost;
use super::ivf_probe::ProbeSamples;
use super::resident_space_vectors::{BacklogBound, DiskIvfState, PinnedIvf};
use super::vector_cache::VectorBudget;
use crate::executor::{ann_bytes_per_node, ResidentSpaceVectors};
use crate::query::{
    AnnRoom, AnnState, ByteCost, IvfAccess, IvfCosts, RecallTarget, VectorAccess,
    VectorAccessStats, VectorCosts,
};

/// The shard's adaptive estimate of one slot binding, recorded after every bind stage.
#[derive(Debug, Default)]
pub struct BindingCost {
    bind: AdaptiveCost,
}

impl BindingCost {
    pub fn record(&self, elapsed: Duration) {
        self.bind.record(elapsed);
    }

    /// The estimate plus its mean absolute deviation, unknown before the first sample.
    #[must_use]
    pub fn estimate(&self) -> Option<Duration> {
        let mean = self.bind.mean()?;
        Some(mean.saturating_add(self.bind.spread().unwrap_or_default()))
    }
}

/// Adaptive estimates for one slot binding, one exact-scan row, one row read by id, and one
/// index probe with its exact re-scores. Lock-free and shared by every recall the shard runs.
#[derive(Debug, Default)]
pub struct VectorAccessCosts {
    exact_row: AdaptiveCost,
    random_row: AdaptiveCost,
    ann_probe: AdaptiveCost,
    binding: BindingCost,
    ivf: AdaptiveIvfCosts,
    /// The shard's vector budget an in-memory index draws on, and the recall fraction a disk
    /// IVF probe is planned to reach; without them, only a build's refusal sends a space to
    /// the disk tier and no disk index is offered.
    budget: Option<(Arc<VectorBudget>, RecallTarget)>,
}

/// A loaded disk IVF view offered to one plan, with the pending rows past its tails counted
/// on the snapshot the recall reads. The plan's IVF depth comes from this view's
/// calibration, and the probe reads this same pinned view.
#[derive(Clone)]
pub struct IvfOffer {
    pin: PinnedIvf,
    backlog_rows: u64,
}

impl IvfOffer {
    #[must_use]
    pub fn new(pin: PinnedIvf, backlog_rows: u64) -> Self {
        Self { pin, backlog_rows }
    }

    #[must_use]
    pub fn pin(&self) -> &PinnedIvf {
        &self.pin
    }

    #[must_use]
    pub fn backlog_rows(&self) -> u64 {
        self.backlog_rows
    }
}

#[derive(Debug, Default)]
struct AdaptiveIvfCosts {
    io_round: AdaptiveCost,
    chunk_byte_cached: AdaptiveByteCost,
    chunk_byte_cold: AdaptiveByteCost,
    seal_open: AdaptiveCost,
    code_score: AdaptiveCost,
    row_random: AdaptiveCost,
    record_row: AdaptiveCost,
}

impl AdaptiveIvfCosts {
    fn estimates(&self) -> IvfCosts {
        IvfCosts::new(
            self.io_round.mean(),
            self.chunk_byte_cached.mean(),
            self.chunk_byte_cold.mean(),
            self.seal_open.mean(),
            self.code_score.mean(),
            self.row_random.mean(),
            self.record_row.mean(),
        )
    }
}

/// One estimator tick represents a picosecond per byte.
#[derive(Debug, Default)]
struct AdaptiveByteCost(AdaptiveCost);

impl AdaptiveByteCost {
    fn record(&self, picoseconds: u64) {
        self.0.record(Duration::from_nanos(picoseconds));
    }

    fn mean(&self) -> Option<ByteCost> {
        self.0
            .mean()
            .map(|ticks| ByteCost::new(ticks.as_nanos() as u64))
    }
}

impl VectorAccessCosts {
    /// Costs that plan each space's tier against `budget`'s room for an in-memory index, and
    /// plan a disk IVF probe at the depth its calibration gives for `target`.
    #[must_use]
    pub fn with_budget(budget: Arc<VectorBudget>, target: RecallTarget) -> Self {
        Self {
            budget: Some((budget, target)),
            ..Self::default()
        }
    }

    /// The recall fraction disk IVF probes are planned and calibrated to reach.
    #[must_use]
    pub fn recall_target(&self) -> Option<RecallTarget> {
        self.budget.as_ref().map(|(_, target)| *target)
    }

    /// One slot binding that took `elapsed`.
    pub fn record_bind(&self, elapsed: Duration) {
        self.binding.record(elapsed);
    }

    /// The shard's binding estimate.
    #[must_use]
    pub fn bind_estimate(&self) -> Option<Duration> {
        self.binding.estimate()
    }

    /// Binding's share of the remaining deadline, based on its estimate, the planned
    /// memory-vector `lane` cost, and `vectors`' own rest estimate. Before binding is measured,
    /// returns `None` and the first bind runs under the request deadline only.
    #[must_use]
    pub fn bind_share(
        &self,
        vectors: &ResidentSpaceVectors,
        lane: Option<Duration>,
    ) -> Option<StageShare> {
        let bind = self.bind_estimate()?;
        let rest = vectors.recall_costs().rest().0;
        Some(StageShare::of_costs(&[Some(bind), lane, rest]))
    }

    /// What the planner reads to choose the memory-vector lane's path over `vectors`: the
    /// pinned index state, shard-wide row and probe estimates, time left, probe beam, the
    /// index's measured rows re-scored per asked candidate, and the disk IVF offer.
    /// The space generation's rest estimate includes its mean absolute deviation. The
    /// deviation is also the rest spread; both are unknown until two samples are measured.
    /// A disk index is offered only through `ivf`, the view a caller can probe; without it the
    /// offer is unavailable, or over budget when the budget refused the space's view.
    #[must_use]
    pub fn access_stats(
        &self,
        vectors: &ResidentSpaceVectors,
        ann: AnnState,
        time_left: Duration,
        ivf: Option<&IvfOffer>,
    ) -> VectorAccessStats {
        let params = vectors.memory_ann().params();
        let ef_search = NonZeroUsize::new(params.ef_search).unwrap_or(NonZeroUsize::MIN);
        let (rest, spread) = vectors.recall_costs().rest();
        let costs = VectorCosts::new(self.exact_row.mean(), self.ann_probe.mean(), rest)
            .with_ivf(self.ivf.estimates());
        let costs = match self.random_row.mean() {
            Some(random_row) => costs.with_random_row(random_row),
            None => costs,
        };
        let costs = match spread {
            Some(spread) => costs.with_rest_spread(spread),
            None => costs,
        };
        let stats = VectorAccessStats::new(ann, costs, time_left, ef_search)
            .with_rescore_depth(vectors.memory_ann().rescore_depth());
        let stats = match &self.budget {
            Some((budget, target)) => stats
                .with_ann_room(AnnRoom::new(ann_bytes_per_node(params), budget.unpinned()))
                .with_ivf(match ivf {
                    Some(offer) => offer.pin.plan_access(*target, offer.backlog_rows),
                    None => match vectors.disk_ivf().state() {
                        DiskIvfState::OverBudget { .. } => IvfAccess::OverBudget,
                        _ => IvfAccess::Unavailable,
                    },
                }),
            None => stats,
        };
        match NonZeroUsize::new(params.ef_search_max) {
            Some(max_beam) => stats.with_max_beam(max_beam),
            None => stats,
        }
    }

    /// The pending rows a disk IVF probe planned as `access` may scan exactly: what its share
    /// leaves after the probe's estimate, at the measured exact-row cost. `None` while either
    /// is unmeasured, which scans no backlog row and leaves the lane partial when rows pend.
    #[must_use]
    pub fn backlog_bound(&self, access: &VectorAccess) -> Option<BacklogBound> {
        BacklogBound::from_costs(access.share()?, access.estimate(), self.exact_row.mean())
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

    /// One exact scan that visited `rows` rows in `elapsed`, `decode` of it spent decoding
    /// `frames` frames. A row read by id decodes its own frame and does a scanned row's other
    /// work, so it costs one frame's decode plus the scan's time per row outside decoding. A
    /// scan that decoded no frame or visited no row measures nothing.
    pub fn record_random_row(&self, elapsed: Duration, rows: u64, frames: u64, decode: Duration) {
        if rows == 0 || frames == 0 {
            return;
        }
        let frame = decode.as_nanos() / u128::from(frames);
        let row = elapsed.saturating_sub(decode).as_nanos() / u128::from(rows);
        self.random_row.record(Duration::from_nanos(
            u64::try_from(frame.saturating_add(row)).unwrap_or(u64::MAX),
        ));
    }

    /// Record the measured units from a disk IVF probe.
    pub fn record_ivf(&self, samples: &ProbeSamples) {
        for hop in samples.io_round().into_iter().flatten() {
            self.ivf.io_round.record(hop);
        }
        if let Some(cached) = samples.chunk_byte_cached() {
            self.ivf.chunk_byte_cached.record(cached);
        }
        if let Some(cold) = samples.chunk_byte_cold() {
            self.ivf.chunk_byte_cold.record(cold);
        }
        for (estimate, sample) in [
            (&self.ivf.seal_open, samples.seal_open()),
            (&self.ivf.code_score, samples.code_score()),
            (&self.ivf.row_random, samples.row_random()),
            (&self.ivf.record_row, samples.record_row()),
        ] {
            if let Some(sample) = sample {
                estimate.record(sample);
            }
        }
    }

    /// One index probe with its exact re-scores, taking `elapsed`.
    pub fn record_ann(&self, elapsed: Duration) {
        self.ann_probe.record(elapsed);
    }
}

#[cfg(test)]
mod tests {
    use brain_core::{bounds::SlotStoreBounds, SpaceId};
    use brain_storage::SpaceIdentity;
    use uuid::Uuid;

    use super::*;
    use crate::executor::resident_space_vectors::fixture::identity;
    use crate::query::VectorPath;

    fn space(id: u8) -> std::sync::Arc<ResidentSpaceVectors> {
        let generation = identity(1);
        let identity = SpaceIdentity::new(
            generation.namespace(),
            SpaceId::from([id; 16]),
            Uuid::from_u128(1),
        )
        .unwrap();
        ResidentSpaceVectors::new(identity, SlotStoreBounds::default())
    }

    fn stats(costs: &VectorAccessCosts, vectors: &ResidentSpaceVectors) -> VectorAccessStats {
        costs.access_stats(vectors, AnnState::Absent, Duration::from_secs(1), None)
    }

    #[test]
    fn an_unmeasured_shard_reports_no_cost() {
        let costs = VectorAccessCosts::default();
        assert_eq!(stats(&costs, &space(1)).costs(), VectorCosts::default());
    }

    #[test]
    fn a_binding_estimate_is_built_from_measured_samples() {
        let costs = VectorAccessCosts::default();
        let vectors = space(1);
        costs.record_exact(Duration::from_micros(400), 10);
        costs.record_ann(Duration::from_micros(300));
        vectors.recall_costs().record_rest(Duration::from_millis(2));
        let vector_costs = stats(&costs, &vectors).costs();
        let lane = Some(Duration::from_millis(1));
        assert_eq!(costs.bind_estimate(), None);
        assert_eq!(costs.bind_share(&vectors, lane), None);

        let first = Duration::from_micros(800);
        let second = Duration::from_micros(1_200);
        costs.record_bind(first);
        assert_eq!(costs.bind_estimate(), Some(first));
        assert_eq!(stats(&costs, &vectors).costs(), vector_costs);
        costs.record_bind(second);

        let measured = AdaptiveCost::default();
        measured.record(first);
        measured.record(second);
        let mean = measured.mean().unwrap();
        let spread = measured.spread().unwrap();
        let estimate = costs.bind_estimate().unwrap();
        assert!(estimate > first && estimate < second + spread);
        assert!(estimate > mean);
        assert_eq!(estimate, mean + spread);
        assert_eq!(stats(&costs, &vectors).costs(), vector_costs);
    }

    #[test]
    fn the_bind_share_reserves_the_rest_of_its_own_space() {
        let costs = VectorAccessCosts::default();
        let large = space(1);
        let small = space(2);
        for bind in [Duration::from_micros(800), Duration::from_millis(1)] {
            costs.record_bind(bind);
        }
        let lane = Some(Duration::from_millis(4));
        let remaining = Duration::from_secs(2);
        let share =
            |vectors: &ResidentSpaceVectors| costs.bind_share(vectors, lane).unwrap().of(remaining);
        for rest in [Duration::from_micros(1_800), Duration::from_micros(2_200)] {
            small.recall_costs().record_rest(rest);
        }
        let small_before = share(&small);

        for rest in [Duration::from_millis(950), Duration::from_millis(1_050)] {
            large.recall_costs().record_rest(rest);
        }
        let small_after = share(&small);
        let large_share = share(&large);
        assert!(large_share < small_after);
        assert_eq!(small_before, small_after);

        for vectors in [&large, &small] {
            let rest = vectors.recall_costs().rest().0;
            let expected = StageShare::of_costs(&[costs.bind_estimate(), lane, rest]);
            assert_eq!(share(vectors), expected.of(remaining));
        }
    }

    /// Binding measured far cheaper than the lane and the rest may still run until only their
    /// measured costs remain, so a burst of contention while binding does not cut the binding
    /// short and mark the answer slots-partial while most of the deadline is left.
    #[test]
    fn binding_runs_until_only_the_lane_and_rest_measured_costs_remain() {
        let costs = VectorAccessCosts::default();
        let vectors = space(1);
        costs.record_bind(Duration::from_micros(200));
        costs.record_bind(Duration::from_micros(200));
        for rest in [Duration::from_millis(20), Duration::from_millis(20)] {
            vectors.recall_costs().record_rest(rest);
        }
        let rest = vectors.recall_costs().rest().0.unwrap();
        let lane = Duration::from_millis(10);
        let remaining = Duration::from_millis(300);
        let share = costs.bind_share(&vectors, Some(lane)).unwrap();
        assert_eq!(share.of(remaining), remaining - lane - rest);
    }

    #[test]
    fn a_bind_share_with_an_unmeasured_stage_splits_the_remainder_equally() {
        let costs = VectorAccessCosts::default();
        let vectors = space(1);
        costs.record_bind(Duration::from_micros(800));
        vectors.recall_costs().record_rest(Duration::from_millis(2));
        let remaining = Duration::from_secs(2);
        let share = costs.bind_share(&vectors, None).unwrap();
        assert_eq!(share.of(remaining), remaining / 3);
    }

    /// A row read by id costs one frame's decode plus a scanned row's other work, so an untimed
    /// probe of a ready index is priced at that cost for every row it is expected to re-score,
    /// never at the scan's per-row cost, which shares each frame's decode among its rows.
    #[test]
    fn an_untimed_probe_is_priced_at_a_row_read_by_id_for_each_row_it_rescores() {
        let costs = VectorAccessCosts::default();
        let vectors = space(1);
        let random_row = || stats(&costs, &vectors).costs().random_row();
        costs.record_random_row(Duration::from_micros(4), 0, 1, Duration::from_micros(1));
        costs.record_random_row(Duration::from_micros(4), 8, 0, Duration::from_micros(1));
        assert_eq!(random_row(), None);

        // 1,024 rows sealed eight to a frame: 512 µs decoding 128 frames, 512 µs of other work.
        let rows = 1_024;
        let elapsed = Duration::from_micros(1_024);
        costs.record_exact(elapsed, rows);
        costs.record_random_row(elapsed, rows, 128, Duration::from_micros(512));
        let per_row_read = Duration::from_micros(4) + Duration::from_nanos(500);
        assert_eq!(
            stats(&costs, &vectors).costs().exact_row(),
            Some(Duration::from_micros(1))
        );
        assert_eq!(random_row(), Some(per_row_read));

        let ready = costs.access_stats(
            &vectors,
            AnnState::Ready {
                nodes: rows,
                tombstoned: 0,
            },
            Duration::from_secs(1),
            None,
        );
        let access = VectorAccess::plan(rows, &ready, std::num::NonZeroUsize::new(8).unwrap());
        let VectorPath::Ann { ef } = access.path() else {
            panic!("an index probe is cheaper than the scan: {access:?}");
        };
        let rescored = access.rescore_rows().unwrap();
        assert_eq!(rescored, ef.get() as u64);
        assert_eq!(
            access.estimate(),
            Some(per_row_read * u32::try_from(rescored).unwrap())
        );
    }

    #[test]
    fn an_exact_scan_records_its_cost_per_visited_row() {
        let costs = VectorAccessCosts::default();
        let vectors = space(1);
        let exact_row = || stats(&costs, &vectors).costs().exact_row();
        costs.record_exact(Duration::from_millis(4), 0);
        assert_eq!(exact_row(), None);
        costs.record_exact(Duration::from_millis(4), 1_000);
        assert_eq!(exact_row(), Some(Duration::from_micros(4)));
        costs.record_exact(Duration::from_millis(8), 1_000);
        let second = exact_row().unwrap();
        assert!(second > Duration::from_micros(4) && second < Duration::from_micros(8));
        let past_u32 = u64::from(u32::MAX) * 2;
        costs.record_exact(Duration::from_secs(past_u32), past_u32);
        assert!(exact_row().is_some());
    }

    #[test]
    fn a_cost_estimate_follows_a_shift_in_the_work() {
        let costs = VectorAccessCosts::default();
        for _ in 0..1_000 {
            costs.record_ann(Duration::from_millis(10));
        }
        for _ in 0..1_000 {
            costs.record_ann(Duration::from_millis(1));
        }
        let adaptive = stats(&costs, &space(1)).costs().ann_probe().unwrap();
        // The cumulative mean of the same samples.
        let cumulative = Duration::from_micros(5_500);
        assert!(adaptive < cumulative, "{adaptive:?}");
        assert!(adaptive >= Duration::from_millis(1));
    }

    #[test]
    fn probes_and_the_rest_of_execution_are_measured_apart() {
        let costs = VectorAccessCosts::default();
        let vectors = space(1);
        costs.record_ann(Duration::from_micros(300));
        vectors.recall_costs().record_rest(Duration::from_millis(2));
        let measured = stats(&costs, &vectors).costs();
        assert_eq!(measured.ann_probe(), Some(Duration::from_micros(300)));
        assert_eq!(measured.rest(), None);
        assert_eq!(measured.rest_spread(), None);

        vectors.recall_costs().record_rest(Duration::from_millis(6));
        let measured = stats(&costs, &vectors).costs();
        let spread = measured.rest_spread().unwrap();
        assert!(!spread.is_zero());
        assert!(measured.rest().unwrap() > Duration::from_millis(6));
        assert_eq!(measured.ann_probe(), Some(Duration::from_micros(300)));
        assert_eq!(measured.exact_row(), None);
    }

    #[test]
    fn spaces_on_one_shard_plan_from_their_own_rest_samples() {
        let costs = VectorAccessCosts::default();
        let large = space(1);
        let small = space(2);
        assert_eq!(std::mem::size_of_val(small.recall_costs()), 24);
        let large_rows = 50_000;
        let small_rows = 100;
        let limit = NonZeroUsize::MIN;
        costs.record_exact(
            Duration::from_micros(12) * large_rows,
            u64::from(large_rows),
        );
        for rest in [Duration::from_millis(950), Duration::from_millis(1050)] {
            large.recall_costs().record_rest(rest);
        }
        let large_stats = stats(&costs, &large);
        let large_plan = VectorAccess::plan(u64::from(large_rows), &large_stats, limit);
        assert_eq!(large_plan.share(), Some(Duration::ZERO));

        for rest in [Duration::from_millis(2), Duration::from_millis(4)] {
            small.recall_costs().record_rest(rest);
        }
        let small_stats = stats(&costs, &small);
        let small_plan = VectorAccess::plan(small_rows, &small_stats, limit);
        assert_eq!(small_plan.path(), VectorPath::Exact);
        let share = small_plan.share().unwrap();
        assert!(!share.is_zero());
        let rest = small.recall_costs().rest().0.unwrap();
        assert_eq!(share, small_stats.time_left().saturating_sub(rest));
        assert!(!small_plan.ann_wanted());
        assert_eq!(stats(&costs, &large), large_stats);
        assert_eq!(
            VectorAccess::plan(u64::from(large_rows), &stats(&costs, &large), limit),
            large_plan,
        );
    }

    #[test]
    fn a_scan_that_fits_its_share_requires_a_measured_rest_spread_to_request_an_index() {
        let costs = VectorAccessCosts::default();
        let vectors = space(1);
        let rows = 100;
        let scan = Duration::from_millis(10);
        let probe = scan / 2;
        costs.record_exact(scan, rows);
        costs.record_ann(probe);
        let plan = || VectorAccess::plan(rows, &stats(&costs, &vectors), NonZeroUsize::MIN);

        vectors.recall_costs().record_rest(Duration::from_millis(2));
        let first = plan();
        assert_eq!(first.path(), VectorPath::Exact);
        assert!(first.share().unwrap() >= scan);
        assert_eq!(stats(&costs, &vectors).costs().rest_spread(), None);
        assert!(!first.ann_wanted());

        vectors.recall_costs().record_rest(Duration::from_millis(4));
        let spread = stats(&costs, &vectors).costs().rest_spread().unwrap();
        assert!(!spread.is_zero() && spread < scan - probe);
        let second = plan();
        assert_eq!(second.path(), VectorPath::Exact);
        assert!(second.ann_wanted());
    }

    /// One measured recall leaves the rest unmeasured: the lane's share is half the time left,
    /// as for any unmeasured stage, however small that one recall's rest was. From the second
    /// recall on, the share reserves the rest's estimate plus its deviation.
    #[test]
    fn a_rest_measured_once_reserves_half_the_time_left() {
        let costs = VectorAccessCosts::default();
        let vectors = space(1);
        let rows = 1_000;
        costs.record_exact(Duration::from_millis(900), rows);
        let plan = || VectorAccess::plan(rows, &stats(&costs, &vectors), NonZeroUsize::MIN);
        let time_left = stats(&costs, &vectors).time_left();

        vectors.recall_costs().record_rest(Duration::from_millis(5));
        let once = plan();
        assert_eq!(once.share(), Some(time_left / 2));
        assert_eq!(once.path(), VectorPath::ExactBounded);

        vectors.recall_costs().record_rest(Duration::from_millis(7));
        let rest = vectors.recall_costs().rest().0.unwrap();
        assert!(rest > Duration::from_millis(7) && rest < Duration::from_millis(10));
        let twice = plan();
        assert_eq!(twice.share(), Some(time_left - rest));
        assert_eq!(twice.path(), VectorPath::Exact);
    }

    /// The tier follows the shard budget's room at each plan: bytes another structure pins
    /// move a space whose in-memory index no longer fits to the disk tier, and releasing them
    /// moves it back.
    #[test]
    fn pinned_budget_bytes_move_a_space_between_memory_and_disk_tiers() {
        use crate::executor::resident_space_vectors::ViewBudget;
        use crate::query::{IndexRequest, VectorTier};

        let vectors = space(1);
        let rows = 10_000;
        let needed = rows * ann_bytes_per_node(vectors.memory_ann().params());
        let budget = VectorBudget::new(needed);
        let costs =
            VectorAccessCosts::with_budget(Arc::clone(&budget), RecallTarget::new(0.95).unwrap());
        let scan = Duration::from_millis(100);
        costs.record_exact(scan, rows);
        costs.record_ann(scan / 10);
        for rest in [Duration::from_millis(2), Duration::from_millis(4)] {
            vectors.recall_costs().record_rest(rest);
        }
        let plan = || VectorAccess::plan(rows, &stats(&costs, &vectors), NonZeroUsize::MIN);

        assert_eq!(plan().tier(), VectorTier::Medium);
        assert_eq!(plan().index_request(), IndexRequest::Wanted);

        let other = budget.pin(1).expect("an empty budget pins one byte");
        assert_eq!(plan().tier(), VectorTier::Large);
        assert!(matches!(plan().index_request(), IndexRequest::Disk(refusal)
            if refusal.needed() == needed && refusal.available() == needed - 1));

        drop(other);
        assert_eq!(plan().tier(), VectorTier::Medium);
    }
}
