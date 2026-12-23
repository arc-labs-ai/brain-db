//! The access path of a recall's memory-vector lane, chosen at plan time from the space's
//! statistics, the shard's measured costs and the time the request has left.
//!
//! A space is never refused because it grew: the plan reads every vector exactly when the
//! estimated scan fits the lane's share of the deadline, reads the space's approximate
//! nearest-neighbour index when one is ready and the scan does not fit, and otherwise scans
//! exactly for as long as its share lasts. The executor carries out the planned path and
//! stops a path at its share's end, reporting the read incomplete.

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
        }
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
        }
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
    /// Every row scored exactly; the estimate fits the lane's share, or no cost is known yet.
    Exact,
    /// The approximate index probed with a beam of `ef`, every candidate re-scored exactly.
    Ann { ef: NonZeroUsize },
    /// The estimate does not fit and no index is ready: rows are scored exactly until the
    /// share ends, so the read covers part of the space.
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
    /// An exact scan is chosen when its estimate (`rows` × the measured per-row cost) fits
    /// its share of the time left, the share being the estimate's part of the estimate plus
    /// the measured cost of the execution after the lane. A cost not yet measured is learned
    /// by scanning, so the first plan on a shard is exact. Otherwise a ready index is probed
    /// with a beam widened by the inverse of its live ratio, so the tombstoned nodes it skips
    /// still leave the beam it asked for; with no ready index the exact scan runs to its
    /// share and the plan asks for an index.
    #[must_use]
    pub fn plan(rows: u64, stats: &VectorAccessStats, limit: NonZeroUsize) -> Self {
        let costs = stats.costs;
        let estimate = costs.exact_row.map(|row| scaled(row, rows));
        let exact_share = share_of(estimate, costs.rest, stats.time_left);
        let fits = match estimate {
            None => true,
            Some(estimate) => estimate <= exact_share,
        };
        if fits {
            return Self {
                path: VectorPath::Exact,
                rows: Some(rows),
                estimate,
                share: Some(exact_share),
                ann_wanted: false,
            };
        }
        match stats.ann {
            AnnState::Ready { nodes, .. } if stats.ann.live_nodes() > 0 => {
                let base = stats.ef_search.get().max(limit.get()) as u64;
                let live = stats.ann.live_nodes();
                let widened = base.saturating_mul(nodes).div_ceil(live).min(nodes.max(1));
                let ef = NonZeroUsize::new(usize::try_from(widened).unwrap_or(usize::MAX))
                    .unwrap_or(NonZeroUsize::MIN);
                Self {
                    path: VectorPath::Ann { ef },
                    rows: Some(rows),
                    estimate: costs.ann_probe,
                    share: Some(share_of(costs.ann_probe, costs.rest, stats.time_left)),
                    ann_wanted: false,
                }
            }
            AnnState::Ready { .. }
            | AnnState::Absent
            | AnnState::Building
            | AnnState::OverBudget => Self {
                path: VectorPath::ExactBounded,
                rows: Some(rows),
                estimate,
                share: Some(exact_share),
                ann_wanted: stats.ann == AnnState::Absent,
            },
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

/// `per_row` × `rows`, saturating.
fn scaled(per_row: Duration, rows: u64) -> Duration {
    let nanos = per_row.as_nanos().saturating_mul(u128::from(rows));
    Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
}

/// The lane's part of `time_left`: its cost against its cost plus the execution after it,
/// split equally while either is unmeasured.
fn share_of(lane: Option<Duration>, rest: Option<Duration>, time_left: Duration) -> Duration {
    StageShare::of_costs(&[lane, rest]).of(time_left)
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

        /// Exact is planned only when its estimate fits its share (or is unknown), an index
        /// probe only when the exact estimate does not fit, and no share exceeds the time left.
        #[test]
        fn the_chosen_vector_path_fits_its_deadline_share(
            rows in 0u64..100_000_000,
            stats in stats(),
            limit in 1usize..1000,
        ) {
            let access = VectorAccess::plan(rows, &stats, NonZeroUsize::new(limit).unwrap());
            let share = access.share().unwrap();
            prop_assert!(share <= stats.time_left());
            let exact = stats.costs().exact_row().map(|row| scaled(row, rows));
            let exact_share =
                StageShare::of_costs(&[exact, stats.costs().rest()]).of(stats.time_left());
            match access.path() {
                VectorPath::Exact => prop_assert!(exact.is_none_or(|exact| exact <= exact_share)),
                VectorPath::Ann { ef } => {
                    prop_assert!(exact.is_some_and(|exact| exact > exact_share));
                    let ready = matches!(stats.ann(), AnnState::Ready { .. });
                    prop_assert!(ready);
                    let live = stats.ann().live_nodes();
                    prop_assert!(live > 0);
                    prop_assert!(ef.get() as u64 >= limit.min(live as usize) as u64);
                }
                VectorPath::ExactBounded => {
                    prop_assert!(exact.is_some_and(|exact| exact > exact_share));
                    prop_assert!(stats.ann().live_nodes() == 0);
                }
            }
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
                VectorCosts::new(Some(Duration::from_secs(1)), None, None),
                Duration::from_millis(1),
                NonZeroUsize::new(ef_search).unwrap(),
            );
            let access = VectorAccess::plan(nodes, &stats, NonZeroUsize::MIN);
            let VectorPath::Ann { ef } = access.path() else {
                return Err(TestCaseError::fail("a ready index serves a scan that does not fit"));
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
}
