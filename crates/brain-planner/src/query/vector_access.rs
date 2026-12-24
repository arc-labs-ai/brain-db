//! The access path of a recall's memory-vector lane, chosen at plan time from the space's
//! statistics, the shard's measured costs and the time the request has left.
//!
//! A space is never refused because it grew. The plan takes the cheaper path by estimate: the
//! space's approximate nearest-neighbour index when one is ready and its probe is estimated
//! cheaper than the exact scan, otherwise the exact scan. A scan estimated dearer than a probe
//! asks for the index, so later recalls of a growing space probe instead of scanning. The
//! lane's share of the deadline is only an upper bound: a scan that does not fit it stops at
//! its end, reporting the read incomplete. The executor carries out the planned path.

use std::num::NonZeroUsize;
use std::time::Duration;

use brain_core::deadline::StageShare;

use crate::recall_limits::LEXICAL_CANDIDATES;

/// The candidates the memory-vector lane hands fusion, kept best-first by score. Reciprocal
/// rank fusion weighs ranked lanes symmetrically, so the vector lane carries the same depth
/// the lexical lane may; a space with fewer rows keeps every candidate.
pub const VECTOR_CANDIDATES: u64 = LEXICAL_CANDIDATES;

/// Where the space's approximate nearest-neighbour index stands.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AnnState {
    /// No index exists and none is being built.
    Absent,
    /// An index is being built and cannot answer yet.
    Building,
    /// An index answers: `nodes` vectors inserted, `tombstoned` of them retired since.
    Ready { nodes: u64, tombstoned: u64 },
    /// The space's vectors do not fit the shard's index budget.
    OverBudget,
}

impl AnnState {
    /// The vectors a probe can still return.
    #[must_use]
    pub const fn live_nodes(self) -> u64 {
        match self {
            Self::Ready { nodes, tombstoned } => nodes.saturating_sub(tombstoned),
            Self::Absent | Self::Building | Self::OverBudget => 0,
        }
    }
}

/// Measured running means of the shard's memory-vector lane work; `None` before the first
/// observation of that work.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VectorCosts {
    exact_row: Option<Duration>,
    ann_probe: Option<Duration>,
    rest: Option<Duration>,
    /// How far one recall's rest of execution typically strays from another's.
    rest_spread: Option<Duration>,
}

impl VectorCosts {
    /// `exact_row` is one exact-scan row, `ann_probe` one index probe with its exact
    /// re-scores, and `rest` the recall execution that follows the lane.
    #[must_use]
    pub const fn new(
        exact_row: Option<Duration>,
        ann_probe: Option<Duration>,
        rest: Option<Duration>,
    ) -> Self {
        Self {
            exact_row,
            ann_probe,
            rest,
            rest_spread: None,
        }
    }

    /// The same costs with the rest of execution straying `spread` from recall to recall.
    #[must_use]
    pub const fn with_rest_spread(self, spread: Duration) -> Self {
        Self {
            rest_spread: Some(spread),
            ..self
        }
    }

    #[must_use]
    pub const fn rest_spread(&self) -> Option<Duration> {
        self.rest_spread
    }

    #[must_use]
    pub const fn exact_row(&self) -> Option<Duration> {
        self.exact_row
    }

    #[must_use]
    pub const fn ann_probe(&self) -> Option<Duration> {
        self.ann_probe
    }

    #[must_use]
    pub const fn rest(&self) -> Option<Duration> {
        self.rest
    }
}

/// Everything the planner reads to choose the memory-vector lane's access path. Values only:
/// the caller reads them in O(1) before planning.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VectorAccessStats {
    ann: AnnState,
    costs: VectorCosts,
    time_left: Duration,
    /// The index's default probe width; a probe never reads a narrower beam.
    ef_search: NonZeroUsize,
    /// The widest beam the index runs; `None` when it runs any beam.
    max_beam: Option<NonZeroUsize>,
    /// The read admits rows other than the index's (a row filter, or a memory state the index
    /// does not hold), so a probe's beam cannot stand for the rows the read admits.
    filtered: bool,
}

impl VectorAccessStats {
    #[must_use]
    pub const fn new(
        ann: AnnState,
        costs: VectorCosts,
        time_left: Duration,
        ef_search: NonZeroUsize,
    ) -> Self {
        Self {
            ann,
            costs,
            time_left,
            ef_search,
            max_beam: None,
            filtered: false,
        }
    }

    /// The same statistics for an index that runs no beam wider than `max_beam`.
    #[must_use]
    pub const fn with_max_beam(self, max_beam: NonZeroUsize) -> Self {
        Self {
            max_beam: Some(max_beam),
            ..self
        }
    }

    /// The same statistics for a read whose admitted rows are not the index's rows: a row
    /// filter, or a memory state the index does not hold. Such a read never probes the index.
    #[must_use]
    pub const fn with_filtered_rows(self) -> Self {
        Self {
            filtered: true,
            ..self
        }
    }

    #[must_use]
    pub const fn max_beam(&self) -> Option<NonZeroUsize> {
        self.max_beam
    }

    #[must_use]
    pub const fn filtered(&self) -> bool {
        self.filtered
    }

    #[must_use]
    pub const fn ann(&self) -> AnnState {
        self.ann
    }

    #[must_use]
    pub const fn costs(&self) -> VectorCosts {
        self.costs
    }

    #[must_use]
    pub const fn time_left(&self) -> Duration {
        self.time_left
    }

    #[must_use]
    pub const fn ef_search(&self) -> NonZeroUsize {
        self.ef_search
    }
}

/// How the lane reads the space's vectors.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorPath {
    /// Every row scored exactly: no ready index is estimated cheaper, and the scan's estimate
    /// fits the lane's share or no cost is known yet.
    Exact,
    /// The approximate index probed with a beam of `ef`, every candidate re-scored exactly;
    /// chosen when the probe is estimated cheaper than the exact scan.
    Ann { ef: NonZeroUsize },
    /// The scan's estimate does not fit its share and no ready index is cheaper: rows are
    /// scored exactly until the share ends, so the read covers part of the space.
    ExactBounded,
}

impl VectorPath {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Ann { .. } => "ann",
            Self::ExactBounded => "exact-bounded",
        }
    }
}

/// The memory-vector lane's planned access: its path, the rows it plans over, its estimated
/// cost, the share of the deadline it may spend, and whether the space should build an index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VectorAccess {
    path: VectorPath,
    rows: Option<u64>,
    estimate: Option<Duration>,
    share: Option<Duration>,
    ann_wanted: bool,
}

impl VectorAccess {
    /// The plan without statistics: an exact scan bounded only by the request deadline.
    #[must_use]
    pub const fn unplanned() -> Self {
        Self {
            path: VectorPath::Exact,
            rows: None,
            estimate: None,
            share: None,
            ann_wanted: false,
        }
    }

    /// Chooses the path for a lane over `rows` memory rows returning a page of `limit`.
    ///
    /// The exact estimate is `rows` × the measured per-row cost; a cost not yet measured is
    /// learned by scanning, so the first plan on a shard is exact. A probe's estimate is the
    /// shard's measured probe cost, or before any probe ran, `ef` × the per-row cost: a probe
    /// re-reads and re-scores each of its `ef` candidates through the scan's row routine. A
    /// ready index whose probe is estimated cheaper is probed with a beam widened by the
    /// inverse of its live ratio, so the tombstoned nodes it skips still leave the beam it
    /// asked for; a read whose admitted rows are not the index's rows, or a beam wider than the
    /// index runs, is never probed. Otherwise the scan runs, within its share of the time left:
    /// what the rest of the recall's measured execution leaves of it.
    ///
    /// A scan asks for the index (when the space has none, or one refused for budget) only
    /// when a probe is estimated cheaper and the saving is material: the scan does not fit
    /// its share, or the probe saves more than the rest of a recall strays from one recall to
    /// the next. A saving within that spread is not one a caller can observe, so a space whose
    /// scan is that cheap stays exact and leaves the shard's index memory to the spaces that
    /// need it.
    #[must_use]
    pub fn plan(rows: u64, stats: &VectorAccessStats, limit: NonZeroUsize) -> Self {
        let costs = stats.costs;
        let estimate = costs.exact_row.map(|row| scaled(row, rows));
        let exact_share = share_of(estimate, costs.rest, stats.time_left);
        let Some(exact) = estimate else {
            return Self {
                path: VectorPath::Exact,
                rows: Some(rows),
                estimate,
                share: Some(exact_share),
                ann_wanted: false,
            };
        };
        if let Some(ef) = probe_beam(stats, limit) {
            let probe = probe_estimate(costs, ef);
            if probe < exact {
                return Self {
                    path: VectorPath::Ann { ef },
                    rows: Some(rows),
                    estimate: Some(probe),
                    share: Some(share_of(Some(probe), costs.rest, stats.time_left)),
                    ann_wanted: false,
                };
            }
        }
        let probe = probe_estimate(costs, unwidened_beam(stats, limit));
        let material = exact > exact_share
            || costs
                .rest_spread
                .is_none_or(|spread| exact.saturating_sub(probe) > spread);
        let wanted = matches!(stats.ann, AnnState::Absent | AnnState::OverBudget)
            && !stats.filtered
            && material
            && probe < exact;
        Self {
            path: if exact <= exact_share {
                VectorPath::Exact
            } else {
                VectorPath::ExactBounded
            },
            rows: Some(rows),
            estimate,
            share: Some(exact_share),
            ann_wanted: wanted,
        }
    }

    #[must_use]
    pub const fn path(&self) -> VectorPath {
        self.path
    }

    #[must_use]
    pub const fn rows(&self) -> Option<u64> {
        self.rows
    }

    #[must_use]
    pub const fn estimate(&self) -> Option<Duration> {
        self.estimate
    }

    /// The time the lane may spend; `None` runs to the request deadline.
    #[must_use]
    pub const fn share(&self) -> Option<Duration> {
        self.share
    }

    /// Whether the space should build an index for later plans.
    #[must_use]
    pub const fn ann_wanted(&self) -> bool {
        self.ann_wanted
    }
}

/// The beam a probe asks for before tombstones: the index's default width, never narrower
/// than the page.
fn unwidened_beam(stats: &VectorAccessStats, limit: NonZeroUsize) -> NonZeroUsize {
    stats.ef_search.max(limit)
}

/// The beam a probe of the ready index reads: the unwidened beam × nodes ÷ live nodes, at
/// most every node. `None` when no index is ready, it holds no live node, the read admits
/// rows other than the index's, or the beam is wider than the index runs (a probe would
/// return fewer live candidates than planned).
fn probe_beam(stats: &VectorAccessStats, limit: NonZeroUsize) -> Option<NonZeroUsize> {
    let AnnState::Ready { nodes, .. } = stats.ann else {
        return None;
    };
    if stats.filtered {
        return None;
    }
    let live = stats.ann.live_nodes();
    if live == 0 {
        return None;
    }
    let base = unwidened_beam(stats, limit).get() as u64;
    let widened = base.saturating_mul(nodes).div_ceil(live).min(nodes.max(1));
    let ef = NonZeroUsize::new(usize::try_from(widened).unwrap_or(usize::MAX))
        .unwrap_or(NonZeroUsize::MIN);
    if stats.max_beam.is_some_and(|max| ef > max) {
        return None;
    }
    Some(ef)
}

/// A probe of beam `ef`: the shard's measured probe cost, or before any probe ran, `ef`
/// exact rows (each candidate is re-read and re-scored like a scanned row). Callers hold a
/// measured per-row cost.
fn probe_estimate(costs: VectorCosts, ef: NonZeroUsize) -> Duration {
    costs
        .ann_probe
        .unwrap_or_else(|| scaled(costs.exact_row.unwrap_or_default(), ef.get() as u64))
}

/// `per_row` × `rows`, saturating.
fn scaled(per_row: Duration, rows: u64) -> Duration {
    let nanos = per_row.as_nanos().saturating_mul(u128::from(rows));
    Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
}

/// The lane's part of `time_left`, measured from plan time: what the rest of the recall's
/// measured execution leaves, so a lane that stops at its share leaves the rest the time it
/// needs. While the rest is unmeasured, the lane's cost against its cost plus the rest's,
/// split equally while both are unmeasured.
fn share_of(lane: Option<Duration>, rest: Option<Duration>, time_left: Duration) -> Duration {
    match rest {
        Some(rest) => time_left.saturating_sub(rest),
        None => StageShare::of_costs(&[lane, rest]).of(time_left),
    }
}

#[cfg(test)]
mod tests {
    use proptest::prelude::*;

    use super::*;

    fn ann_state() -> impl Strategy<Value = AnnState> {
        prop_oneof![
            Just(AnnState::Absent),
            Just(AnnState::Building),
            Just(AnnState::OverBudget),
            (0u64..10_000_000, 0u64..10_000_000).prop_map(|(nodes, dead)| AnnState::Ready {
                nodes,
                tombstoned: dead.min(nodes),
            }),
        ]
    }

    fn cost() -> impl Strategy<Value = Option<Duration>> {
        prop_oneof![
            Just(None),
            (0u64..1_000_000).prop_map(|nanos| Some(Duration::from_nanos(nanos))),
        ]
    }

    fn stats() -> impl Strategy<Value = VectorAccessStats> {
        (
            ann_state(),
            cost(),
            cost(),
            cost(),
            0u64..60_000_000,
            1usize..1000,
        )
            .prop_map(|(ann, row, probe, rest, micros, ef)| {
                VectorAccessStats::new(
                    ann,
                    VectorCosts::new(row, probe, rest),
                    Duration::from_micros(micros),
                    NonZeroUsize::new(ef).unwrap(),
                )
            })
    }

    proptest! {
        /// Planning a lane over a space of any size yields a path; nothing is refused.
        #[test]
        fn vector_access_never_refuses_for_space_size(
            rows in 0u64..u64::MAX,
            stats in stats(),
            limit in 1usize..1000,
        ) {
            let access = VectorAccess::plan(rows, &stats, NonZeroUsize::new(limit).unwrap());
            prop_assert_eq!(access.rows(), Some(rows));
            prop_assert!(access.share().is_some());
        }

        /// The plan takes the cheaper path by estimate: an index probe only when a ready
        /// index's probe is estimated cheaper than the scan, the scan otherwise, bounded when
        /// it does not fit its share; no share exceeds the time left.
        #[test]
        fn the_planned_vector_path_is_the_cheaper_one_and_its_share_bounds_it(
            rows in 0u64..100_000_000,
            stats in stats(),
            limit in 1usize..1000,
        ) {
            let limit = NonZeroUsize::new(limit).unwrap();
            let access = VectorAccess::plan(rows, &stats, limit);
            let share = access.share().unwrap();
            prop_assert!(share <= stats.time_left());
            let exact = stats.costs().exact_row().map(|row| scaled(row, rows));
            let exact_share = share_of(exact, stats.costs().rest(), stats.time_left());
            let cheaper_probe = exact.zip(probe_beam(&stats, limit)).and_then(|(exact, ef)| {
                (probe_estimate(stats.costs(), ef) < exact).then_some(ef)
            });
            match access.path() {
                VectorPath::Exact => {
                    prop_assert!(cheaper_probe.is_none());
                    prop_assert!(exact.is_none_or(|exact| exact <= exact_share));
                }
                VectorPath::Ann { ef } => {
                    prop_assert_eq!(Some(ef), cheaper_probe);
                    prop_assert!(stats.ann().live_nodes() > 0);
                    prop_assert!(ef.get() as u64 >= limit.get().min(stats.ann().live_nodes() as usize) as u64);
                    prop_assert!(!access.ann_wanted());
                }
                VectorPath::ExactBounded => {
                    prop_assert!(cheaper_probe.is_none());
                    prop_assert!(exact.is_some_and(|exact| exact > exact_share));
                }
            }
            if access.ann_wanted() {
                prop_assert!(matches!(stats.ann(), AnnState::Absent | AnnState::OverBudget));
                prop_assert!(!stats.filtered());
                let probe = probe_estimate(stats.costs(), unwidened_beam(&stats, limit));
                let exact = exact.unwrap();
                prop_assert!(probe < exact);
                prop_assert!(
                    exact > exact_share
                        || stats
                            .costs()
                            .rest_spread()
                            .is_none_or(|spread| exact - probe > spread)
                );
            }
        }

        /// A read whose admitted rows are not the index's rows (a row filter, or a memory
        /// state the index does not hold) never probes the index and never asks for one.
        #[test]
        fn a_read_beyond_the_index_rows_never_probes_it(
            rows in 0u64..100_000_000,
            stats in stats(),
            limit in 1usize..1000,
        ) {
            let access = VectorAccess::plan(
                rows,
                &stats.with_filtered_rows(),
                NonZeroUsize::new(limit).unwrap(),
            );
            let probed = matches!(access.path(), VectorPath::Ann { .. });
            prop_assert!(!probed);
            prop_assert!(!access.ann_wanted());
        }

        /// A planned beam is one the index runs: never wider than its widest beam.
        #[test]
        fn the_planned_beam_is_one_the_index_runs(
            rows in 0u64..100_000_000,
            stats in stats(),
            limit in 1usize..1000,
            max_beam in 1usize..1000,
        ) {
            let max_beam = NonZeroUsize::new(max_beam).unwrap();
            let access = VectorAccess::plan(
                rows,
                &stats.with_max_beam(max_beam),
                NonZeroUsize::new(limit).unwrap(),
            );
            if let VectorPath::Ann { ef } = access.path() {
                prop_assert!(ef <= max_beam);
            }
        }

        /// A ready index whose probe is estimated cheaper than the scan is probed, however
        /// much time the request has left.
        #[test]
        fn a_ready_index_cheaper_than_the_scan_is_probed_even_when_the_scan_fits(
            rows in 1u64..10_000_000,
            row_nanos in 1u64..100_000,
            probe_share in 0u64..1000,
            dead_share in 0u64..1000,
            time_left_s in 1u64..3600,
        ) {
            let exact = Duration::from_nanos(row_nanos.saturating_mul(rows));
            let probe = exact.mul_f64(probe_share as f64 / 1000.0);
            prop_assume!(probe < exact);
            let tombstoned = rows * dead_share / 1000;
            prop_assume!(tombstoned < rows);
            let stats = VectorAccessStats::new(
                AnnState::Ready { nodes: rows, tombstoned },
                VectorCosts::new(Some(Duration::from_nanos(row_nanos)), Some(probe), None),
                Duration::from_secs(time_left_s),
                NonZeroUsize::new(64).unwrap(),
            );
            let access = VectorAccess::plan(rows, &stats, NonZeroUsize::new(10).unwrap());
            prop_assert!(matches!(access.path(), VectorPath::Ann { .. }), "{:?}", access);
            prop_assert_eq!(access.estimate(), Some(probe));
        }

        /// A probe's beam grows with the index's tombstoned share: the live part of the
        /// beam is never narrower than the beam a tombstone-free index would read.
        #[test]
        fn the_probe_beam_covers_the_tombstoned_share(
            nodes in 1u64..1_000_000,
            dead_share in 0u64..1000,
            ef_search in 1usize..500,
        ) {
            let tombstoned = nodes * dead_share / 1000;
            prop_assume!(tombstoned < nodes);
            let stats = VectorAccessStats::new(
                AnnState::Ready { nodes, tombstoned },
                VectorCosts::new(Some(Duration::from_secs(1)), Some(Duration::from_millis(1)), None),
                Duration::from_millis(1),
                NonZeroUsize::new(ef_search).unwrap(),
            );
            let access = VectorAccess::plan(nodes, &stats, NonZeroUsize::MIN);
            let VectorPath::Ann { ef } = access.path() else {
                return Err(TestCaseError::fail("a ready index cheaper than the scan is probed"));
            };
            let live = nodes - tombstoned;
            let expected = (ef_search as u64).min(live);
            let live_in_beam = (ef.get() as u64).saturating_mul(live) / nodes;
            prop_assert!(live_in_beam + 1 >= expected);
        }
    }

    #[test]
    fn a_cold_shard_scans_exactly_and_learns_the_cost() {
        let stats = VectorAccessStats::new(
            AnnState::Absent,
            VectorCosts::default(),
            Duration::from_millis(10),
            NonZeroUsize::new(64).unwrap(),
        );
        let access = VectorAccess::plan(10_000_000, &stats, NonZeroUsize::MIN);
        assert_eq!(access.path(), VectorPath::Exact);
        assert!(!access.ann_wanted());
    }

    #[test]
    fn a_scan_past_its_share_without_an_index_is_bounded_and_asks_for_one() {
        let stats = VectorAccessStats::new(
            AnnState::Absent,
            VectorCosts::new(
                Some(Duration::from_micros(5)),
                None,
                Some(Duration::from_millis(1)),
            ),
            Duration::from_millis(10),
            NonZeroUsize::new(64).unwrap(),
        );
        let access = VectorAccess::plan(1_000_000, &stats, NonZeroUsize::MIN);
        assert_eq!(access.path(), VectorPath::ExactBounded);
        assert!(access.ann_wanted());
        let small = VectorAccess::plan(100, &stats, NonZeroUsize::MIN);
        assert_eq!(small.path(), VectorPath::Exact);
    }

    #[test]
    fn a_material_scan_dearer_than_a_probe_answers_exactly_and_asks_for_an_index() {
        let stats = VectorAccessStats::new(
            AnnState::Absent,
            VectorCosts::new(
                Some(Duration::from_micros(5)),
                None,
                Some(Duration::from_millis(100)),
            )
            .with_rest_spread(Duration::from_millis(2)),
            Duration::from_secs(30),
            NonZeroUsize::new(64).unwrap(),
        );
        // A probe saves about 50 ms of a 100 ms recall that strays 2 ms between recalls.
        let large = VectorAccess::plan(10_000, &stats, NonZeroUsize::MIN);
        assert_eq!(large.path(), VectorPath::Exact);
        assert!(large.ann_wanted());
        // A probe would save under 0.2 ms, within the recall's 2 ms spread: the space stays exact.
        let small = VectorAccess::plan(100, &stats, NonZeroUsize::MIN);
        assert_eq!(small.path(), VectorPath::Exact);
        assert!(!small.ann_wanted());
        // An index refused for budget is asked for again; the index decides whether bytes freed.
        let refused = VectorAccess::plan(
            10_000,
            &VectorAccessStats::new(
                AnnState::OverBudget,
                stats.costs(),
                stats.time_left(),
                stats.ef_search(),
            ),
            NonZeroUsize::MIN,
        );
        assert!(refused.ann_wanted());
    }
}
