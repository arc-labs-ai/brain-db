//! The access path of a recall's memory-vector lane, chosen at plan time from the space's
//! statistics, measured costs and the time the request has left.
//!
//! A space is never refused because it grew. The plan takes the cheaper path by estimate: the
//! exact scan, an eligible in-memory ANN probe, or an unfiltered disk IVF probe at the
//! depth calibrated for the recall target. Equal estimates favor exact, then ANN, then IVF.
//! The lane's share caps an IVF probe below its target depth when needed. If no list fits,
//! the lane runs a bounded exact scan. A depth cap or a scan stopped by the share is partial.
//! A scan estimated dearer than an ANN probe can ask for that index when the saving is material.

use std::num::{NonZeroU64, NonZeroUsize};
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

/// The recall fraction a disk IVF probe is calibrated to reach.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecallTarget(f32);

impl RecallTarget {
    #[must_use]
    pub fn new(fraction: f32) -> Option<Self> {
        // Recall is a positive fraction of the exact matches, up to all of them.
        (fraction > 0.0 && fraction <= 1.0).then_some(Self(fraction))
    }
}

/// First depth in the ordered calibration curve that reaches the target. With a calibrated
/// curve short of the target, a full probe covers every live list.
#[must_use]
pub fn lists_for_target(
    points: &[(u32, f32)],
    target: RecallTarget,
    lists: NonZeroU64,
) -> Option<NonZeroU64> {
    if points.is_empty() {
        return None;
    }
    Some(
        points
            .iter()
            .find(|(_, recall)| *recall >= target.0)
            .map_or(lists, |&(depth, _)| {
                // Even a calibration point at depth zero requires one list for an IVF probe.
                NonZeroU64::new(u64::from(depth).min(lists.get())).unwrap_or(NonZeroU64::MIN)
            }),
    )
}

/// The disk IVF offer available to the planner.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum IvfAccess {
    /// No calibrated view is available.
    #[default]
    Unavailable,
    /// The budget refused the view.
    OverBudget,
    Ready(IvfReady),
}

/// The observed cache hits among chunk reads. A sample without reads is cold.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct CacheTemperature {
    hits: u64,
    reads: u64,
}

impl CacheTemperature {
    #[must_use]
    pub const fn new(hits: u64, reads: u64) -> Option<Self> {
        if hits <= reads {
            Some(Self { hits, reads })
        } else {
            None
        }
    }
}

/// One calibrated view's live-list totals and the work outside those lists.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IvfReady {
    lists: NonZeroU64,
    codes: u64,
    l1_bytes: u64,
    l1_seals: u64,
    l0_bytes: u64,
    l0_seals: u64,
    l0_codes: u64,
    depth: NonZeroU64,
    backlog_rows: u64,
    rerank_expected: Option<u64>,
    cache: Option<CacheTemperature>,
}

impl IvfReady {
    /// The calibrated probe depth must fit the view's live lists and the path's list count.
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        lists: NonZeroU64,
        codes: u64,
        l1_bytes: u64,
        l1_seals: u64,
        l0_bytes: u64,
        l0_seals: u64,
        l0_codes: u64,
        depth: NonZeroU64,
        backlog_rows: u64,
        rerank_expected: Option<u64>,
        cache: Option<CacheTemperature>,
    ) -> Option<Self> {
        (depth <= lists && usize::try_from(depth.get()).is_ok()).then_some(Self {
            lists,
            codes,
            l1_bytes,
            l1_seals,
            l0_bytes,
            l0_seals,
            l0_codes,
            depth,
            backlog_rows,
            rerank_expected,
            cache,
        })
    }
}

// A nanosecond spans a thousand picoseconds.
const PICOS_PER_NANO: u128 = 1_000;
// A second spans a billion nanoseconds.
const NANOS_PER_SECOND: u128 = 1_000_000_000;

/// Picoseconds the shard spends per sealed byte.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ByteCost(u64);

impl ByteCost {
    #[must_use]
    pub const fn new(picoseconds: u64) -> Self {
        Self(picoseconds)
    }

    #[must_use]
    pub fn of(self, bytes: u64) -> Duration {
        let nanos = u128::from(self.0).saturating_mul(u128::from(bytes)) / PICOS_PER_NANO;
        duration_from_nanos(nanos)
    }
}

/// The shard's disk IVF unit costs. Each is absent until measured.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct IvfCosts {
    io_round: Option<Duration>,
    chunk_byte_cached: Option<ByteCost>,
    chunk_byte_cold: Option<ByteCost>,
    seal_open: Option<Duration>,
    code_score: Option<Duration>,
    row_random: Option<Duration>,
    record_row: Option<Duration>,
}

impl IvfCosts {
    #[must_use]
    pub const fn new(
        io_round: Option<Duration>,
        chunk_byte_cached: Option<ByteCost>,
        chunk_byte_cold: Option<ByteCost>,
        seal_open: Option<Duration>,
        code_score: Option<Duration>,
        row_random: Option<Duration>,
        record_row: Option<Duration>,
    ) -> Self {
        Self {
            io_round,
            chunk_byte_cached,
            chunk_byte_cold,
            seal_open,
            code_score,
            row_random,
            record_row,
        }
    }
}

/// The shard's measured row and probe costs and the space generation's measured rest of
/// execution. Each estimate is absent until observed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VectorCosts {
    exact_row: Option<Duration>,
    ann_probe: Option<Duration>,
    rest: Option<Duration>,
    /// How far one recall's rest of execution typically strays from another's.
    rest_spread: Option<Duration>,
    ivf: IvfCosts,
}

impl VectorCosts {
    /// `exact_row` is one exact-scan row, `ann_probe` one index probe with its exact
    /// re-scores, and `rest` the space's estimate plus deviation for execution outside the lane.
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
            ivf: IvfCosts::new(None, None, None, None, None, None, None),
        }
    }

    /// The same costs with the space's measured rest deviation from at least two recalls.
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

    #[must_use]
    pub const fn with_ivf(self, ivf: IvfCosts) -> Self {
        Self { ivf, ..self }
    }

    #[must_use]
    pub const fn ivf(&self) -> IvfCosts {
        self.ivf
    }
}

/// The statistics supplied by the caller to choose the memory-vector lane's access path.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VectorAccessStats {
    ann: AnnState,
    ivf: IvfAccess,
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
            ivf: IvfAccess::Unavailable,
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
    pub const fn with_ivf(self, ivf: IvfAccess) -> Self {
        Self { ivf, ..self }
    }

    #[must_use]
    pub const fn ivf(&self) -> IvfAccess {
        self.ivf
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
    /// The nearest disk IVF lists, with every candidate re-read and re-scored exactly.
    Ivf { lists: NonZeroUsize },
    /// An exact scan until the share ends. Used when exact wins above its share or a winning
    /// IVF probe cannot afford its first list.
    ExactBounded,
}

impl VectorPath {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Exact => "exact",
            Self::Ann { .. } => "ann",
            Self::Ivf { .. } => "ivf",
            Self::ExactBounded => "exact-bounded",
        }
    }
}

/// The memory-vector lane's planned access: its path, the rows it plans over, its estimated
/// cost and deadline share, whether the share cut the IVF depth, and whether the space should
/// build an in-memory index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VectorAccess {
    path: VectorPath,
    rows: Option<u64>,
    estimate: Option<Duration>,
    share: Option<Duration>,
    ann_wanted: bool,
    capped_by_share: bool,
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
            capped_by_share: false,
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
    /// subtract the space generation's measured rest, or divide the remaining time between
    /// the lane and the rest while the rest is unmeasured.
    ///
    /// A calibrated disk IVF probe competes at the target depth for an unfiltered read. If
    /// it wins and the target depth exceeds its share, probe as many lists as fit, or scan
    /// within the exact share when even one list cannot fit.
    ///
    /// A scan asks for the index (when the space has none, or one refused for budget) only
    /// when a probe is estimated cheaper and the saving is material: the scan does not fit
    /// its share, or the probe saves more than the space generation's measured rest spread.
    /// Until two rest samples are measured, only a scan exceeding its share qualifies.
    #[must_use]
    pub fn plan(rows: u64, stats: &VectorAccessStats, limit: NonZeroUsize) -> Self {
        let costs = stats.costs;
        let Some(exact_row) = costs.exact_row else {
            return Self {
                path: VectorPath::Exact,
                rows: Some(rows),
                estimate: None,
                share: Some(share_of(None, costs.rest, stats.time_left)),
                ann_wanted: false,
                capped_by_share: false,
            };
        };
        let exact = scaled(exact_row, rows);
        let exact_share = share_of(Some(exact), costs.rest, stats.time_left);
        let ann = probe_beam(stats, limit)
            .map(|ef| (ef, probe_estimate(costs, ef)))
            .filter(|&(_, probe)| probe < exact);
        if let (IvfAccess::Ready(ready), false) = (stats.ivf, stats.filtered) {
            let ivf = IvfEstimate::new(ready, costs.ivf, exact_row, limit);
            let depth = ready.depth.get();
            if ivf.cheaper_at(depth, ann.map_or(exact, |(_, probe)| probe)) {
                let target_estimate = ivf.duration_at(depth);
                let share = share_of(Some(target_estimate), costs.rest, stats.time_left);
                let planned_depth = if target_estimate <= share {
                    depth
                } else {
                    ivf.depth_within(share).min(depth)
                };
                let capped_by_share = planned_depth < depth;
                return match NonZeroUsize::new(planned_depth as usize) {
                    Some(lists) => Self {
                        path: VectorPath::Ivf { lists },
                        rows: Some(rows),
                        estimate: Some(if capped_by_share {
                            ivf.duration_at(planned_depth)
                        } else {
                            target_estimate
                        }),
                        share: Some(share),
                        ann_wanted: false,
                        capped_by_share,
                    },
                    None => Self {
                        path: VectorPath::ExactBounded,
                        rows: Some(rows),
                        estimate: Some(exact),
                        share: Some(exact_share),
                        ann_wanted: false,
                        capped_by_share: false,
                    },
                };
            }
        }
        if let Some((ef, probe)) = ann {
            return Self {
                path: VectorPath::Ann { ef },
                rows: Some(rows),
                estimate: Some(probe),
                share: Some(share_of(Some(probe), costs.rest, stats.time_left)),
                ann_wanted: false,
                capped_by_share: false,
            };
        }
        let probe = probe_estimate(costs, unwidened_beam(stats, limit));
        let material = exact > exact_share
            || costs
                .rest_spread
                .is_some_and(|spread| exact.saturating_sub(probe) > spread);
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
            estimate: Some(exact),
            share: Some(exact_share),
            ann_wanted: wanted,
            capped_by_share: false,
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

    /// Whether the share cut the planned IVF probe below its calibrated depth.
    #[must_use]
    pub const fn capped_by_share(&self) -> bool {
        self.capped_by_share
    }
}

/// Whole picoseconds and the remainder over the cache mix's denominator. Keeping the
/// whole part separate gives cost sums the same range at any cache sample size.
#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct PicoCost {
    whole: u128,
    residue: u128,
}

impl PicoCost {
    fn numerator(self, weight: u128) -> Option<u128> {
        self.whole.checked_mul(weight)?.checked_add(self.residue)
    }

    fn subtract(self, other: Self, weight: u128) -> Self {
        if let Some(residue) = self.residue.checked_sub(other.residue) {
            Self {
                whole: self.whole - other.whole,
                residue,
            }
        } else {
            // Borrow one whole picosecond to pay the fractional part.
            Self {
                whole: self.whole - other.whole - 1,
                residue: weight - (other.residue - self.residue),
            }
        }
    }

    fn add_modulo(self, other: Self, ceiling: Self, weight: u128) -> (Self, u64) {
        let gap = ceiling.subtract(other, weight);
        if self >= gap {
            // The sum carries one whole multiple of the ceiling.
            (self.subtract(gap, weight), 1)
        } else {
            let (residue, carry) = add_residues(self.residue, other.residue, weight);
            // The sum fits below the ceiling without a carry out.
            (
                Self {
                    whole: self.whole + other.whole + u128::from(carry),
                    residue,
                },
                0,
            )
        }
    }
}

/// Sum two proper residues, carrying whenever they reach one whole unit.
fn add_residues(left: u128, right: u128, denominator: u128) -> (u128, bool) {
    let gap = denominator - right;
    if left >= gap {
        (left - gap, true)
    } else {
        (left + right, false)
    }
}

/// The fixed work and the work over all L1 lists. A depth takes that fraction of the
/// L1 work over the live lists.
struct IvfEstimate {
    fixed: PicoCost,
    all_lists: PicoCost,
    lists: u64,
    weight: u128,
}

impl IvfEstimate {
    fn new(ready: IvfReady, costs: IvfCosts, exact_row: Duration, limit: NonZeroUsize) -> Self {
        // Unmeasured byte costs contribute zero until the shard observes them.
        let cached = costs.chunk_byte_cached.map_or(0, |cost| u128::from(cost.0));
        let cold = costs.chunk_byte_cold.map_or(0, |cost| u128::from(cost.0));
        // With no cache observations, the full byte cost is cold (one cold share).
        let (byte, weight) = match ready.cache.filter(|cache| cache.reads != 0) {
            Some(cache) => (
                cached * u128::from(cache.hits) + cold * u128::from(cache.reads - cache.hits),
                u128::from(cache.reads),
            ),
            None => (cold, 1),
        };
        let time = |unit: Duration, count: u64| {
            unit.as_nanos()
                .saturating_mul(u128::from(count))
                .saturating_mul(PICOS_PER_NANO)
        };
        let chunks = |bytes: u64, seals, codes| {
            let bytes = u128::from(bytes);
            let remainder = (byte % weight) * bytes;
            let whole = (byte / weight) * bytes + remainder / weight;
            PicoCost {
                whole: whole
                    .saturating_add(time(costs.seal_open.unwrap_or_default(), seals))
                    .saturating_add(time(costs.code_score.unwrap_or_default(), codes)),
                residue: remainder % weight,
            }
        };
        // Unmeasured reranks cover at least the returned page. Records overlap the rerank
        // row reads, so the slower part of that round determines the row cost.
        let rerank = ready.rerank_expected.unwrap_or(limit.get() as u64);
        let row_random = costs.row_random.unwrap_or(exact_row);
        let row_round = row_random.max(costs.record_row.unwrap_or_default());
        // Two batched I/O rounds: chunks first, then rerank rows concurrently with records.
        let mut fixed = chunks(ready.l0_bytes, ready.l0_seals, ready.l0_codes);
        fixed.whole = fixed
            .whole
            .saturating_add(time(costs.io_round.unwrap_or_default(), 2))
            .saturating_add(time(exact_row, ready.backlog_rows))
            .saturating_add(time(row_round, rerank));
        Self {
            fixed,
            all_lists: chunks(ready.l1_bytes, ready.l1_seals, ready.codes),
            lists: ready.lists.get(),
            weight,
        }
    }

    fn at(&self, depth: u64) -> (u128, bool) {
        let lists = u128::from(self.lists);
        let depth = u128::from(depth);
        // Apply the depth fraction to the total; the remainder product fits two list counts.
        let remainder = (self.all_lists.whole % lists) * depth;
        let work = (self.all_lists.whole / lists) * depth + remainder / lists;
        let denominator = self.weight * lists;
        let (residue, carry) = add_residues(
            self.fixed.residue * lists,
            (remainder % lists) * self.weight,
            denominator,
        );
        let (residue, more) = add_residues(residue, self.all_lists.residue * depth, denominator);
        let whole = self
            .fixed
            .whole
            .saturating_add(work)
            .saturating_add(u128::from(carry) + u128::from(more));
        (whole, residue != 0)
    }

    fn cheaper_at(&self, depth: u64, other: Duration) -> bool {
        // Strict comparison to a whole nanosecond is exact even below Duration's resolution.
        self.at(depth).0 / PICOS_PER_NANO < other.as_nanos()
    }

    fn duration_at(&self, depth: u64) -> Duration {
        let (picos, fractional) = self.at(depth);
        // A share in whole nanoseconds must cover any fractional part of the work.
        let nanos = picos
            .saturating_add(u128::from(fractional))
            .div_ceil(PICOS_PER_NANO);
        duration_from_nanos(nanos)
    }

    fn depth_within(&self, share: Duration) -> u64 {
        // The deadline share is a whole number of picoseconds.
        let budget = PicoCost {
            whole: share.as_nanos() * PICOS_PER_NANO,
            residue: 0,
        };
        if budget < self.fixed {
            // The fixed work consumes the share before the first list.
            return 0;
        }
        let room = budget.subtract(self.fixed, self.weight);
        if room >= self.all_lists {
            return self.lists;
        }
        // p × all_lists / lists <= share − fixed.
        fraction_of_list_count(room, self.all_lists, self.weight, self.lists)
    }
}

/// floor(numerator × lists / denominator) for a proper fraction.
fn fraction_of_list_count(
    numerator: PicoCost,
    denominator: PicoCost,
    weight: u128,
    lists: u64,
) -> u64 {
    let product = numerator
        .numerator(weight)
        .and_then(|num| num.checked_mul(u128::from(lists)));
    if let (Some(product), Some(divisor)) = (product, denominator.numerator(weight)) {
        return (product / divisor) as u64;
    }

    // With a wide numerator, divide one binary place at a time, starting before any
    // of the list-count bits have contributed to the quotient or remainder.
    let mut remainder = PicoCost {
        whole: 0,
        residue: 0,
    };
    let mut whole = 0;
    for bit in (0..u64::BITS).rev() {
        let (doubled, carry) = remainder.add_modulo(remainder, denominator, weight);
        // Each binary place doubles the prefix's value before adding its next bit.
        whole = 2 * whole + carry;
        remainder = doubled;
        if (lists >> bit) & 1 != 0 {
            let (sum, carry) = remainder.add_modulo(numerator, denominator, weight);
            remainder = sum;
            whole += carry;
        }
    }
    whole
}

fn duration_from_nanos(nanos: u128) -> Duration {
    match u64::try_from(nanos / NANOS_PER_SECOND) {
        Ok(seconds) => Duration::new(seconds, (nanos % NANOS_PER_SECOND) as u32),
        Err(_) => Duration::MAX,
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

/// The time left at plan time after reserving the space generation's measured rest.
/// While the rest is unmeasured, split the time between the lane and the rest.
fn share_of(lane: Option<Duration>, rest: Option<Duration>, time_left: Duration) -> Duration {
    match rest {
        Some(rest) => time_left.saturating_sub(rest),
        None => StageShare::of_costs(&[lane, None]).of(time_left),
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

    fn code_only_ivf(lists: NonZeroU64, codes: u64, depth: NonZeroU64) -> IvfAccess {
        // This fixture isolates the L1 code cost. All other work, including rerank, is free.
        IvfAccess::Ready(
            IvfReady::new(lists, codes, 0, 0, 0, 0, 0, depth, 0, Some(0), None).unwrap(),
        )
    }

    #[test]
    fn the_share_caps_ivf_at_the_last_affordable_list() {
        // Four lists share thirteen sealed bytes, two seals, and two codes. L0 adds one
        // byte, one seal, and two codes. One of three reads hits cache, so a byte costs
        // 5/3 ns. The fixed cost is 110/3 ns and each additional list adds 95/12 ns.
        let lists = NonZeroU64::new(4).unwrap();
        let ready = IvfReady::new(
            lists,
            2,
            13,
            2,
            1,
            1,
            2,
            lists,
            2,
            None,
            CacheTemperature::new(1, 3),
        )
        .unwrap();
        let ns = Duration::from_nanos;
        // Two I/O rounds at 2 ns, exact backlog rows at 5 ns, and two rerank rows (the
        // page size) at 7 ns each since record reads outlast the random row reads.
        let costs =
            VectorCosts::new(Some(ns(5)), None, Some(Duration::ZERO)).with_ivf(IvfCosts::new(
                Some(ns(2)),
                Some(ByteCost::new(1_000)),
                Some(ByteCost::new(2_000)),
                Some(ns(3)),
                Some(ns(2)),
                None,
                Some(ns(7)),
            ));
        let limit = NonZeroUsize::new(2).unwrap();
        let plan = |share| {
            let stats = VectorAccessStats::new(AnnState::Absent, costs, ns(share), limit)
                .with_ivf(IvfAccess::Ready(ready));
            // The exact scan costs 100 ns and is dearer than the four-list target.
            VectorAccess::plan(20, &stats, limit)
        };
        // Two lists cost 52.5 ns and three exceed the share.
        let capped = plan(53);
        assert_eq!(capped.path(), VectorPath::Ivf { lists: limit });
        assert_eq!(capped.estimate(), Some(ns(53)));
        assert!(capped.capped_by_share());
        assert_eq!(
            plan(52).path(),
            VectorPath::Ivf {
                lists: NonZeroUsize::MIN
            }
        );

        // The first list alone costs more than 44 ns, so the exact lane gets its share.
        let bounded = plan(44);
        assert_eq!(bounded.path(), VectorPath::ExactBounded);
        assert_eq!(bounded.share(), Some(ns(44)));
        assert!(!bounded.capped_by_share());
    }

    #[test]
    fn a_large_cache_sample_preserves_the_fractional_cost_at_the_share_boundary() {
        // One code in each of four lists, one sealed byte across all lists, and one hit
        // in a full-width cache counter. Even a fraction of a picosecond pushes two
        // lists past the share for scoring two codes. Eight exact rows cost more.
        let lists = NonZeroU64::new(4).unwrap();
        let ready = IvfReady::new(
            lists,
            4,
            1,
            1,
            0,
            0,
            0,
            lists,
            0,
            Some(0),
            CacheTemperature::new(1, u64::MAX),
        )
        .unwrap();
        let unit = Duration::from_nanos(u64::MAX / 8);
        let costs =
            VectorCosts::new(Some(unit), None, Some(Duration::ZERO)).with_ivf(IvfCosts::new(
                None,
                None,
                Some(ByteCost::new(1)),
                None,
                Some(unit),
                None,
                None,
            ));
        let stats = VectorAccessStats::new(AnnState::Absent, costs, unit * 2, NonZeroUsize::MIN)
            .with_ivf(IvfAccess::Ready(ready));
        let plan = VectorAccess::plan(8, &stats, NonZeroUsize::MIN);
        assert_eq!(
            plan.path(),
            VectorPath::Ivf {
                lists: NonZeroUsize::MIN
            }
        );
        assert!(plan.capped_by_share());
    }

    #[test]
    fn a_manifest_refused_by_the_budget_plans_exact_bounded() {
        // An exact page would cost two row reads and the share only covers one.
        let row = Duration::from_nanos(1);
        for ivf in [
            IvfCosts::default(),
            IvfCosts::new(Some(Duration::MAX), None, None, None, None, None, None),
        ] {
            let costs = VectorCosts::new(Some(row), None, Some(Duration::ZERO)).with_ivf(ivf);
            let stats = VectorAccessStats::new(AnnState::Absent, costs, row, NonZeroUsize::MIN)
                .with_ivf(IvfAccess::OverBudget);
            let plan = VectorAccess::plan(2, &stats, NonZeroUsize::MIN);
            assert_eq!(plan.path(), VectorPath::ExactBounded);
            assert!(!plan.capped_by_share());
        }
    }

    #[test]
    fn the_calibrated_depth_is_the_first_point_reaching_the_target() {
        // A three-list view reaches the requested half recall at the second list and exceeds
        // it at the third. If only one list remains live, the probe covers that list.
        let target = RecallTarget::new(0.5).unwrap();
        let curve = [(1, 0.25), (2, 0.5), (3, 1.0)];
        assert_eq!(
            lists_for_target(&curve, target, NonZeroU64::new(3).unwrap()),
            NonZeroU64::new(2)
        );
        assert_eq!(
            lists_for_target(&curve, target, NonZeroU64::MIN),
            Some(NonZeroU64::MIN)
        );
    }

    #[test]
    fn a_curve_short_of_the_target_probes_every_list() {
        // One probed list reaches half recall, short of the complete-recall target.
        let lists = NonZeroU64::new(2).unwrap();
        let target = RecallTarget::new(1.0).unwrap();
        assert_eq!(lists_for_target(&[(1, 0.5)], target, lists), Some(lists));
    }

    #[test]
    fn an_uncalibrated_view_offers_no_ivf() {
        // A live list and a full-recall target still need a measured calibration curve.
        let target = RecallTarget::new(1.0).unwrap();
        assert_eq!(lists_for_target(&[], target, NonZeroU64::MIN), None);
    }

    proptest! {
        #[test]
        fn an_ivf_plan_probes_the_lists_its_recall_target_needs_not_its_whole_share(
            // Generate a positive depth and at least one extra list, within u32 calibration depths.
            depth in 1u32..1_000,
            extra in 1u32..1_000,
            code_nanos in 1u64..1_000,
        ) {
            let lists = NonZeroU64::new(u64::from(depth + extra)).unwrap();
            // The target and calibrated point both require full recall of the sample.
            let target = RecallTarget::new(1.0).unwrap();
            let needed = lists_for_target(&[(depth, 1.0)], target, lists).unwrap();
            // One code per list, with exact reading every row. A share twice the full scan
            // makes every list affordable even at the more expensive exact rate.
            let rows = lists.get();
            let unit = Duration::from_nanos(code_nanos);
            let costs = VectorCosts::new(Some(unit), None, Some(Duration::ZERO))
                .with_ivf(IvfCosts::new(None, None, None, None, Some(unit), None, None));
            let stats = VectorAccessStats::new(AnnState::Absent, costs, unit * (depth + extra) * 2, NonZeroUsize::MIN)
                .with_ivf(code_only_ivf(lists, rows, needed));
            let access = VectorAccess::plan(rows, &stats, NonZeroUsize::MIN);
            prop_assert_eq!(access.path(), VectorPath::Ivf { lists: NonZeroUsize::new(depth as usize).unwrap() });
            prop_assert!(!access.capped_by_share());
        }

        #[test]
        fn exact_is_chosen_whenever_it_is_cheapest(
            stats in stats(),
            // Small spaces and cost ranges overlap, exercising both strict wins and ties.
            rows in 0u64..100,
            counts in (1u64..100, 1u64..100, 0u64..200),
            code_nanos in 0u64..1_000_000,
        ) {
            let (lists, depth, codes) = counts;
            let depth = depth.min(lists);
            let limit = stats.ef_search();
            let Some(exact_row) = stats.costs.exact_row else {
                return Ok(());
            };
            let costs = stats.costs.with_ivf(IvfCosts::new(
                None, None, None, None, Some(Duration::from_nanos(code_nanos)), None, None,
            ));
            let stats = VectorAccessStats {
                costs,
                ..stats.with_ivf(code_only_ivf(
                    NonZeroU64::new(lists).unwrap(), codes, NonZeroU64::new(depth).unwrap(),
                ))
            };
            let exact = exact_row.as_nanos() * u128::from(rows);
            let ivf_numerator = u128::from(codes) * u128::from(code_nanos) * u128::from(depth);
            let ann = probe_beam(&stats, limit).map(|ef| probe_estimate(costs, ef).as_nanos());
            if exact * u128::from(lists) <= ivf_numerator && ann.is_none_or(|probe| exact <= probe) {
                prop_assert!(matches!(VectorAccess::plan(rows, &stats, limit).path(),
                    VectorPath::Exact | VectorPath::ExactBounded));
            }
        }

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
                VectorPath::Ivf { .. } => prop_assert!(false, "no IVF view was offered"),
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
                            .is_some_and(|spread| exact - probe > spread)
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
