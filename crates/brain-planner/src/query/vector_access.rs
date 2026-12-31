//! The access path of a recall's memory-vector lane, chosen at plan time from the space's
//! statistics, measured costs and the time the request has left.
//!
//! A space is never refused because it grew. Current reads cost a scan and the eligible
//! index probes. Filtered reads without counts scan. With counts, they also cost exact
//! scoring over matches, a deepened ANN probe of current rows, and match-aware or
//! deepened disk IVF. Equal estimates favor those paths in that order, starting with the
//! scan. The share caps IVF depth and bounds exact work. Only current reads can request
//! an in-memory index, when the estimated saving is material.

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
    /// A build ran out of budget while other indexes held bytes; the index was dropped and is
    /// built again once they hold fewer.
    OverBudget,
    /// The budget refused the index before any build work: its rows cannot fit.
    Refused(AnnRefusal),
}

impl AnnState {
    /// The vectors a probe can still return.
    #[must_use]
    pub const fn live_nodes(self) -> u64 {
        match self {
            Self::Ready { nodes, tombstoned } => nodes.saturating_sub(tombstoned),
            Self::Absent | Self::Building | Self::OverBudget | Self::Refused(_) => 0,
        }
    }
}

/// The rows a probe of the space's in-memory index returns for exact re-scoring per candidate
/// it is asked for, summed over the index's probes. A probe asked for `k` candidates returns the
/// nodes whose code interval reaches the k-th smallest upper end
/// ([`brain_index::CompactHnsw::probe`]): at least the `k` nodes that set the threshold, plus the
/// nodes whose intervals overlap it, which the code width bounds and the data's spacing decides.
/// The index measures that spacing on every probe; before its first probe the plan expects the
/// `k` rows the threshold is set by.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct RescoreDepth {
    asked: u64,
    returned: u64,
}

impl RescoreDepth {
    /// Probes that asked for `asked` candidates in all and returned `returned` rows.
    #[must_use]
    pub const fn measured(asked: u64, returned: u64) -> Self {
        Self { asked, returned }
    }

    /// The rows a probe asked for `beam` candidates is expected to re-score: `beam` scaled by
    /// the measured rows per asked candidate, rounded up; `beam` itself before any probe.
    #[must_use]
    pub fn expected_rows(self, beam: NonZeroUsize) -> u64 {
        let beam = beam.get() as u64;
        match NonZeroU64::new(self.asked) {
            Some(asked) => scale_ceil(beam, self.returned, asked),
            None => beam,
        }
    }
}

/// Why the shard's index budget refuses an in-memory index before it is built: `rows` nodes
/// of `bytes_per_node` need more than the `available` bytes, the budget's capacity less the
/// bytes other structures hold pinned, which no eviction can free.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AnnRefusal {
    rows: u64,
    bytes_per_node: u64,
    available: u64,
}

impl AnnRefusal {
    /// Admit `rows` nodes of `bytes_per_node` into `available` bytes, or the refusal saying
    /// why they cannot fit.
    ///
    /// # Errors
    /// The nodes need more than `available` bytes.
    pub const fn check(rows: u64, bytes_per_node: u64, available: u64) -> Result<(), Self> {
        let refusal = Self {
            rows,
            bytes_per_node,
            available,
        };
        if refusal.needed() <= available {
            Ok(())
        } else {
            Err(refusal)
        }
    }

    /// The same refused rows against the `available` bytes now; [`Self::fits`]
    /// then says whether they would be admitted.
    #[must_use]
    pub const fn with_available(self, available: u64) -> Self {
        Self { available, ..self }
    }

    /// Whether `rows` nodes fit the bytes that were available at the refusal.
    #[must_use]
    pub const fn fits(&self, rows: u64) -> bool {
        rows.saturating_mul(self.bytes_per_node) <= self.available
    }

    #[must_use]
    pub const fn rows(&self) -> u64 {
        self.rows
    }

    #[must_use]
    pub const fn bytes_per_node(&self) -> u64 {
        self.bytes_per_node
    }

    /// Bytes the refused rows need.
    #[must_use]
    pub const fn needed(&self) -> u64 {
        self.rows.saturating_mul(self.bytes_per_node)
    }

    #[must_use]
    pub const fn available(&self) -> u64 {
        self.available
    }
}

/// The bytes the shard's vector budget can give an in-memory index now: the capacity less
/// what other structures hold pinned, and what one node of the index keeps resident.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct AnnRoom {
    bytes_per_node: u64,
    available: u64,
}

impl AnnRoom {
    #[must_use]
    pub const fn new(bytes_per_node: u64, available: u64) -> Self {
        Self {
            bytes_per_node,
            available,
        }
    }

    /// Admit an index over `rows` nodes, or the refusal saying why they cannot fit.
    ///
    /// # Errors
    /// The nodes need more than the available bytes.
    pub const fn admit(self, rows: u64) -> Result<(), AnnRefusal> {
        AnnRefusal::check(rows, self.bytes_per_node, self.available)
    }
}

/// Where a space's memory vectors are served from, chosen from bytes against the shard's
/// budget: a scan while it is cheap enough, an in-memory index while its nodes fit the
/// budget's room, and the disk index otherwise.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorTier {
    /// The exact scan: no index would save material time.
    Small,
    /// The in-memory approximate index.
    Medium,
    /// The disk IVF index: an in-memory index over the space's rows cannot fit the budget.
    Large,
}

impl VectorTier {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Small => "small",
            Self::Medium => "medium",
            Self::Large => "large",
        }
    }
}

/// The recall fraction a disk IVF probe is calibrated to reach.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecallTarget(f32);

// The constructor admits only finite, positive fractions.
impl Eq for RecallTarget {}

impl RecallTarget {
    #[must_use]
    pub fn new(fraction: f32) -> Option<Self> {
        // Recall is a positive fraction of the exact matches, up to all of them.
        (fraction > 0.0 && fraction <= 1.0).then_some(Self(fraction))
    }

    /// The recall fraction, in (0, 1].
    #[must_use]
    pub const fn fraction(self) -> f32 {
        self.0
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

/// One calibrated view's live-list totals and the work outside those lists. `codes` counts
/// every member of the live lists, the `l0_codes` placed in L0 chunks among them.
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
    target: Option<RecallTarget>,
    backlog_rows: u64,
    rerank_expected: Option<u64>,
    cache: Option<CacheTemperature>,
    list_map_current: bool,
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
            target: None,
            backlog_rows,
            rerank_expected,
            cache,
            list_map_current: false,
        })
    }

    /// The recall target that selected the calibrated depth.
    #[must_use]
    pub const fn with_target(self, target: RecallTarget) -> Self {
        Self {
            target: Some(target),
            ..self
        }
    }

    /// The memory-to-list map has applied through this view's sequence.
    #[must_use]
    pub const fn with_current_list_map(self) -> Self {
        Self {
            list_map_current: true,
            ..self
        }
    }

    fn over_matches(self, rows: u64, matches: NonZeroU64) -> Self {
        let rows = NonZeroU64::new(rows).expect("positive matches require positive rows");
        // Each list still reads and opens whole chunks, then scores its admitted codes.
        Self {
            codes: scale_ceil(self.codes, matches.get(), rows),
            l0_codes: scale_ceil(self.l0_codes, matches.get(), rows),
            ..self
        }
    }

    fn deepened(self, inverse: u64) -> Self {
        // Post-filtering re-reads the widened candidate set before dropping excluded rows: a
        // measured rerank widens by the inverse selectivity, an unmeasured one follows the
        // deepened probe's codes.
        Self {
            rerank_expected: self
                .rerank_expected
                .map(|rerank| scale_ceil(rerank, inverse, NonZeroU64::MIN)),
            ..self
        }
    }

    /// The rows a probe of `depth` lists reads and reranks when it keeps `candidates`: the
    /// measured count, else every member of the probed share of the lists, wherever its code
    /// is placed, up to `candidates`. The probe keeps every code until it holds `candidates`
    /// of them, so below that depth it reranks all it scored.
    fn rerank_rows(self, depth: u64, candidates: u64) -> u64 {
        self.rerank_expected.unwrap_or_else(|| {
            scale_ceil(self.codes, depth.min(self.lists.get()), self.lists).min(candidates)
        })
    }

    /// The list members whose codes lie in L1 chunks.
    const fn l1_codes(self) -> u64 {
        self.codes.saturating_sub(self.l0_codes)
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
    map_lookup: Option<Duration>,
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
            map_lookup: None,
        }
    }

    /// The measured cost to look up one admitted key's list.
    #[must_use]
    pub const fn with_map_lookup(self, duration: Duration) -> Self {
        Self {
            map_lookup: Some(duration),
            ..self
        }
    }
}

/// The shard's measured row and probe costs and the space generation's measured rest of
/// execution. Each estimate is absent until observed.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct VectorCosts {
    exact_row: Option<Duration>,
    /// One row read by id: the decode of its own frame plus a scanned row's other work.
    random_row: Option<Duration>,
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
            random_row: None,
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

    /// The same costs with the shard's measured cost of one row read by id.
    #[must_use]
    pub const fn with_random_row(self, random_row: Duration) -> Self {
        Self {
            random_row: Some(random_row),
            ..self
        }
    }

    #[must_use]
    pub const fn random_row(&self) -> Option<Duration> {
        self.random_row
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

/// The upper bound from counted conjuncts and whether it is the exact match count.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct PredicateMatches {
    upper: Option<u64>,
    exact: bool,
}

impl PredicateMatches {
    #[must_use]
    pub const fn unknown() -> Self {
        Self {
            upper: None,
            exact: false,
        }
    }

    #[must_use]
    pub const fn exactly(count: u64) -> Self {
        Self {
            upper: Some(count),
            exact: true,
        }
    }

    #[must_use]
    pub const fn at_most(count: u64) -> Self {
        Self {
            upper: Some(count),
            exact: false,
        }
    }

    /// The smallest counted conjunct bounds the intersection. Uncounted conjuncts
    /// cannot tighten the bound, and a conjunct's exact count cannot prove intersection size.
    #[must_use]
    pub const fn and(self, other: Self) -> Self {
        match (self.upper, other.upper) {
            (Some(left), Some(right)) => Self::at_most(if left <= right { left } else { right }),
            (Some(count), None) | (None, Some(count)) => Self::at_most(count),
            (None, None) => Self::unknown(),
        }
    }

    #[must_use]
    pub const fn upper(self) -> Option<u64> {
        self.upper
    }

    #[must_use]
    pub const fn is_exact(self) -> bool {
        self.exact
    }
}

/// The rows a read admits, compared with the rows the in-memory index holds.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum AdmittedRows {
    /// Every current row and nothing else.
    Current,
    /// A row filter or a state outside the current rows. Tombstone reads may use disk
    /// IVF because soft-forgotten rows retain their codes.
    Filtered {
        matches: PredicateMatches,
        tombstones: bool,
    },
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
    /// The ready index's measured rows re-scored per asked candidate.
    rescore: RescoreDepth,
    admitted: AdmittedRows,
    /// The budget's room for an in-memory index now; `None` when the caller supplies no
    /// budget, and only a refusal from an earlier build then sends the space to disk.
    ann_room: Option<AnnRoom>,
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
            rescore: RescoreDepth::measured(0, 0),
            admitted: AdmittedRows::Current,
            ann_room: None,
        }
    }

    /// The same statistics with the budget's room for an in-memory index now.
    #[must_use]
    pub const fn with_ann_room(self, room: AnnRoom) -> Self {
        Self {
            ann_room: Some(room),
            ..self
        }
    }

    #[must_use]
    pub const fn ann_room(&self) -> Option<AnnRoom> {
        self.ann_room
    }

    /// The same statistics for an index whose probes re-score `rescore` rows per candidate.
    #[must_use]
    pub const fn with_rescore_depth(self, rescore: RescoreDepth) -> Self {
        Self { rescore, ..self }
    }

    #[must_use]
    pub const fn rescore_depth(&self) -> RescoreDepth {
        self.rescore
    }

    /// The same statistics for an index that runs no beam wider than `max_beam`.
    #[must_use]
    pub const fn with_max_beam(self, max_beam: NonZeroUsize) -> Self {
        Self {
            max_beam: Some(max_beam),
            ..self
        }
    }

    #[must_use]
    pub const fn with_admitted(self, admitted: AdmittedRows) -> Self {
        Self { admitted, ..self }
    }

    /// Keep caller-supplied filter statistics. Without them, nothing is counted and the
    /// read may admit tombstones.
    #[must_use]
    pub const fn for_filtered_read(self) -> Self {
        match self.admitted {
            AdmittedRows::Current => self.with_admitted(AdmittedRows::Filtered {
                matches: PredicateMatches::unknown(),
                tombstones: true,
            }),
            AdmittedRows::Filtered { .. } => self,
        }
    }

    #[must_use]
    pub const fn max_beam(&self) -> Option<NonZeroUsize> {
        self.max_beam
    }

    #[must_use]
    pub const fn admitted(&self) -> AdmittedRows {
        self.admitted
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
    /// Score the rows supplied by the regime exactly, within the estimated share or while
    /// the cost is still unmeasured.
    Exact,
    /// The approximate index probed with a beam of `ef`, every candidate re-scored exactly;
    /// chosen when the probe is estimated cheaper than the exact scan.
    Ann { ef: NonZeroUsize },
    /// Probe the nearest eligible disk IVF lists and re-read candidates for exact scoring.
    Ivf { lists: NonZeroUsize },
    /// Score rows exactly until the share ends. Used when exact wins above its share or a winning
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

/// Which rows feed the lane's path and how the read's filter is applied.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum VectorRegime {
    /// The read admits the index's rows.
    Unfiltered,
    /// An exact scan whose filter drops excluded rows.
    ScanFiltered,
    /// Enumerate the counted matches, read them in a batch and score them exactly,
    /// bounded by the lane's share.
    OverMatches { matches: u64 },
    /// Probe only lists holding admitted rows, nearest first, and score admitted keys.
    MatchAware { matches: u64 },
    /// Deepen the unfiltered probe by inverse selectivity and post-filter the re-read.
    /// An IVF probe costed with an upper bound may take one extra round.
    Deepened { extra_round: bool },
}

impl VectorRegime {
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Unfiltered => "unfiltered",
            Self::ScanFiltered => "scan-filtered",
            Self::OverMatches { .. } => "over-matches",
            Self::MatchAware { .. } => "match-aware",
            Self::Deepened { .. } => "deepened",
        }
    }
}

/// What a plan asks of the space's in-memory index for later plans.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IndexRequest {
    /// Nothing: the plan probes the index, or no probe would save material time.
    Unneeded,
    /// Build the index: a probe would save material time over the scan.
    Wanted,
    /// An in-memory index over the space's rows cannot fit the budget: the space is served
    /// from the disk index, and the lane stays exact until that index is published.
    Disk(AnnRefusal),
}

/// The memory-vector lane's planned access: its path, the rows it plans over, its estimated
/// cost and deadline share, filter regime, whether the share cut the IVF depth, and what it
/// asks of the space's in-memory index.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct VectorAccess {
    path: VectorPath,
    regime: VectorRegime,
    rows: Option<u64>,
    probe: PlannedProbe,
    estimate: Option<Duration>,
    share: Option<Duration>,
    index: IndexRequest,
    capped_by_share: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum PlannedProbe {
    None,
    Ann { rescore_rows: u64 },
    Ivf(IvfProbePlan),
}

/// The IVF work priced by the plan, before the probe sees any chunk or row.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct IvfProbePlan {
    total_lists: NonZeroU64,
    target: Option<RecallTarget>,
    rerank_rows: u64,
}

impl IvfProbePlan {
    // The plan prices a chunk batch and a row batch. A batch can have no extents at runtime.
    pub const IO_ROUNDS: u64 = 2;

    pub const fn total_lists(self) -> u64 {
        self.total_lists.get()
    }

    pub const fn target(self) -> Option<RecallTarget> {
        self.target
    }

    pub const fn rerank_rows(self) -> u64 {
        self.rerank_rows
    }
}

impl VectorAccess {
    /// The plan without statistics: an exact scan bounded only by the request deadline.
    #[must_use]
    pub const fn unplanned() -> Self {
        Self {
            path: VectorPath::Exact,
            regime: VectorRegime::Unfiltered,
            rows: None,
            probe: PlannedProbe::None,
            estimate: None,
            share: None,
            index: IndexRequest::Unneeded,
            capped_by_share: false,
        }
    }

    /// Plan a vector lane over the space's rows for a page of `limit`.
    ///
    /// A current read costs the scan and probes of ready indexes. The scan may request an
    /// ANN index if the probe would save more than the space's measured rest spread or the
    /// scan exceeds its share. Until the spread is measured only the latter qualifies. An
    /// index the budget refused is requested again only once the rows fit the bytes the
    /// refusal found; until then the plan carries the refusal instead of a request.
    ///
    /// A filtered or non-Current read scans when no conjunct is counted. Counted reads
    /// choose the cheapest of a scan, exact scoring over matches, a deepened ANN probe
    /// (exact counts of current rows only), match-aware IVF (with a current list map), and
    /// deepened IVF. Equal costs favor the first eligible path in that order.
    /// A scan supplies the exact-row baseline until it is measured. A zero match bound
    /// requires no reads.
    ///
    /// The share reserves the space's measured rest, or splits the remaining time with
    /// the rest when unmeasured. It bounds exact work and caps IVF at the last affordable
    /// list. If even the first list exceeds the share, the lane does bounded exact work.
    #[must_use]
    pub fn plan(rows: u64, stats: &VectorAccessStats, limit: NonZeroUsize) -> Self {
        let exact_row = stats.costs.exact_row;
        match stats.admitted {
            AdmittedRows::Current => match exact_row {
                Some(unit) => Self::plan_current(rows, stats, limit, unit),
                None => Self::exact_plan(rows, stats, None, VectorRegime::Unfiltered),
            },
            AdmittedRows::Filtered {
                matches,
                tombstones,
            } => {
                let Some(count) = matches.upper().map(|upper| upper.min(rows)) else {
                    return Self::exact_plan(
                        rows,
                        stats,
                        exact_row.map(|unit| scaled(unit, rows)),
                        VectorRegime::ScanFiltered,
                    );
                };
                Self::plan_filtered(
                    rows,
                    stats,
                    limit,
                    count,
                    matches.is_exact(),
                    tombstones,
                    exact_row,
                )
            }
        }
    }

    fn exact_plan(
        rows: u64,
        stats: &VectorAccessStats,
        estimate: Option<Duration>,
        regime: VectorRegime,
    ) -> Self {
        let share = share_of(estimate, stats.costs.rest, stats.time_left);
        Self {
            path: if estimate.is_some_and(|time| time > share) {
                VectorPath::ExactBounded
            } else {
                VectorPath::Exact
            },
            regime,
            rows: Some(rows),
            probe: PlannedProbe::None,
            estimate,
            share: Some(share),
            index: IndexRequest::Unneeded,
            capped_by_share: false,
        }
    }

    fn plan_current(
        rows: u64,
        stats: &VectorAccessStats,
        limit: NonZeroUsize,
        exact_row: Duration,
    ) -> Self {
        let costs = stats.costs;
        let exact = scaled(exact_row, rows);
        let scan = || Self::exact_plan(rows, stats, Some(exact), VectorRegime::Unfiltered);
        let ann = probe_beam(stats, limit)
            .map(|ef| (ef, probe_estimate(stats, ef)))
            .filter(|&(_, probe)| probe < exact);
        if let IvfAccess::Ready(ready) = stats.ivf {
            let ivf = IvfProbe {
                estimate: IvfEstimate::new(
                    ready,
                    costs.ivf,
                    exact_row,
                    ready.rerank_rows(ready.depth.get(), probe_candidates(rows)),
                ),
                depth: ready.depth.get(),
                regime: VectorRegime::Unfiltered,
            };
            if ivf.cheaper_than(ann.map_or(exact, |(_, probe)| probe)) {
                return ivf.plan(rows, stats, scan);
            }
        }
        if let Some((ef, probe)) = ann {
            return Self::ann_plan(rows, stats, ef, probe, VectorRegime::Unfiltered);
        }
        let scan = scan();
        let probe = probe_estimate(stats, unwidened_beam(stats, limit));
        let material = scan.path == VectorPath::ExactBounded
            || costs
                .rest_spread
                .is_some_and(|spread| exact.saturating_sub(probe) > spread);
        let wanted = material && probe < exact;
        let index = match stats.ann {
            AnnState::Absent | AnnState::OverBudget | AnnState::Refused(_) => {
                match (stats.ann_room, stats.ann) {
                    (Some(room), _) if wanted => room
                        .admit(rows)
                        .map_or_else(IndexRequest::Disk, |()| IndexRequest::Wanted),
                    (_, AnnState::Refused(refusal)) if !refusal.fits(rows) => {
                        IndexRequest::Disk(refusal)
                    }
                    _ if wanted => IndexRequest::Wanted,
                    _ => IndexRequest::Unneeded,
                }
            }
            AnnState::Building | AnnState::Ready { .. } => IndexRequest::Unneeded,
        };
        Self { index, ..scan }
    }

    fn plan_filtered(
        rows: u64,
        stats: &VectorAccessStats,
        limit: NonZeroUsize,
        count: u64,
        count_is_exact: bool,
        tombstones: bool,
        exact_row: Option<Duration>,
    ) -> Self {
        let over_matches = VectorRegime::OverMatches { matches: count };
        let Some(count) = NonZeroU64::new(count) else {
            // A zero bound requires no row reads. An already-free scan wins the tie.
            let regime = if rows == 0 || exact_row == Some(Duration::ZERO) {
                VectorRegime::ScanFiltered
            } else {
                over_matches
            };
            return Self::exact_plan(rows, stats, Some(Duration::ZERO), regime);
        };
        let Some(exact_row) = exact_row else {
            // Until the row cost is measured, the scan supplies the baseline for comparisons.
            return Self::exact_plan(rows, stats, None, VectorRegime::ScanFiltered);
        };

        let costs = stats.costs;
        let scan_estimate = scaled_duration(exact_row, rows);
        // Exact enumeration budgets both the random row read and its record work (§6.2).
        let row_random = costs.ivf.row_random.unwrap_or(exact_row);
        let record_row = costs.ivf.record_row.unwrap_or_default();
        let match_estimate = scaled_duration(row_random.saturating_add(record_row), count.get());
        let (exact_estimate, regime) = if match_estimate < scan_estimate {
            (match_estimate, over_matches)
        } else {
            (scan_estimate, VectorRegime::ScanFiltered)
        };

        // Inverse selectivity widens the number of candidates read before post-filtering.
        let inverse = scale_ceil(1, rows, count);
        let ann = if !tombstones && count_is_exact {
            deepened_ann(stats, limit, inverse).filter(|&(_, estimate)| estimate < exact_estimate)
        } else {
            None
        };

        if let IvfAccess::Ready(ready) = stats.ivf {
            // Inverse selectivity restores the calibrated code count, up to all live lists
            // and the largest depth the path can represent.
            let depth = scale_ceil(ready.depth.get(), rows, count)
                .min(ready.lists.get())
                .min(usize::MAX as u64);
            let deepened = ready.deepened(inverse);
            let mut ivf = IvfProbe {
                estimate: IvfEstimate::new(
                    deepened,
                    costs.ivf,
                    exact_row,
                    deepened.rerank_rows(depth, probe_candidates(rows)),
                ),
                depth,
                regime: VectorRegime::Deepened {
                    extra_round: !count_is_exact,
                },
            };
            if ready.list_map_current {
                // Every list probed by the map holds at least one admitted row.
                let match_depth = depth.min(count.get());
                let matched = ready.over_matches(rows, count);
                let aware = IvfProbe {
                    estimate: IvfEstimate::new(
                        matched,
                        costs.ivf,
                        exact_row,
                        matched.rerank_rows(match_depth, probe_candidates(rows)),
                    )
                    .with_match_lookups(costs.ivf, count),
                    depth: match_depth,
                    regime: VectorRegime::MatchAware {
                        matches: count.get(),
                    },
                };
                // IVF candidates share the same list and cache denominators.
                if aware.work() <= ivf.work() {
                    ivf = aware;
                }
            }
            if ivf.cheaper_than(ann.map_or(exact_estimate, |(_, estimate)| estimate)) {
                return ivf.plan(rows, stats, || {
                    Self::exact_plan(rows, stats, Some(exact_estimate), regime)
                });
            }
        }
        match ann {
            Some((ef, estimate)) => Self::ann_plan(
                rows,
                stats,
                ef,
                estimate,
                VectorRegime::Deepened { extra_round: false },
            ),
            None => Self::exact_plan(rows, stats, Some(exact_estimate), regime),
        }
    }

    fn ann_plan(
        rows: u64,
        stats: &VectorAccessStats,
        ef: NonZeroUsize,
        estimate: Duration,
        regime: VectorRegime,
    ) -> Self {
        Self {
            path: VectorPath::Ann { ef },
            regime,
            rows: Some(rows),
            probe: PlannedProbe::Ann {
                rescore_rows: stats.rescore.expected_rows(ef),
            },
            estimate: Some(estimate),
            share: Some(share_of(Some(estimate), stats.costs.rest, stats.time_left)),
            index: IndexRequest::Unneeded,
            capped_by_share: false,
        }
    }

    #[must_use]
    pub const fn regime(&self) -> VectorRegime {
        self.regime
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

    /// The rows the planned index probe is expected to re-score exactly; `None` off the ANN
    /// path.
    #[must_use]
    pub const fn rescore_rows(&self) -> Option<u64> {
        match self.probe {
            PlannedProbe::Ann { rescore_rows } => Some(rescore_rows),
            PlannedProbe::None | PlannedProbe::Ivf(_) => None,
        }
    }

    #[must_use]
    pub const fn ivf_probe(&self) -> Option<IvfProbePlan> {
        match self.probe {
            PlannedProbe::Ivf(plan) => Some(plan),
            PlannedProbe::None | PlannedProbe::Ann { .. } => None,
        }
    }

    /// The time the lane may spend; `None` runs to the request deadline.
    #[must_use]
    pub const fn share(&self) -> Option<Duration> {
        self.share
    }

    /// Whether the space should build an index for later plans.
    #[must_use]
    pub const fn ann_wanted(&self) -> bool {
        matches!(self.index, IndexRequest::Wanted)
    }

    /// What the plan asks of the space's in-memory index.
    #[must_use]
    pub const fn index_request(&self) -> IndexRequest {
        self.index
    }

    /// The tier this plan serves the space from: the disk index when it probes that index or
    /// an in-memory index cannot fit, the in-memory index when it probes or asks for one, and
    /// the scan otherwise.
    #[must_use]
    pub const fn tier(&self) -> VectorTier {
        match (self.path, self.index) {
            (VectorPath::Ivf { .. }, _) | (_, IndexRequest::Disk(_)) => VectorTier::Large,
            (VectorPath::Ann { .. }, _) | (_, IndexRequest::Wanted) => VectorTier::Medium,
            _ => VectorTier::Small,
        }
    }

    /// Whether the share cut the IVF probe below its target depth for this read.
    #[must_use]
    pub const fn capped_by_share(&self) -> bool {
        self.capped_by_share
    }

    /// The nearest rows a disk IVF probe keeps by exact distance for the vector lane; `None`
    /// off the IVF path. The probe reranks rows until no unreranked candidate's lower bound
    /// can enter this many.
    #[must_use]
    pub fn probe_candidates(&self) -> Option<NonZeroUsize> {
        match (self.path, self.rows) {
            (VectorPath::Ivf { .. }, Some(rows)) => {
                let candidates = usize::try_from(probe_candidates(rows)).unwrap_or(usize::MAX);
                Some(NonZeroUsize::new(candidates).unwrap_or(NonZeroUsize::MIN))
            }
            _ => None,
        }
    }
}

/// The candidates a disk IVF probe keeps for the vector lane over `rows` rows: the lane's
/// full [`VECTOR_CANDIDATES`] depth, whatever the page, and never more rows than exist. The
/// recall shapes its answer from the robust floor of the whole lane's exact scores, so the
/// probe hands it the candidates an exact scan of the probed lists would, ranked by exact
/// distance; the page only caps the shaped answer.
const fn probe_candidates(rows: u64) -> u64 {
    if rows < VECTOR_CANDIDATES {
        rows
    } else {
        VECTOR_CANDIDATES
    }
}

/// An IVF offer at the depth its regime needs before applying the deadline share.
struct IvfProbe {
    estimate: IvfEstimate,
    depth: u64,
    regime: VectorRegime,
}

impl IvfProbe {
    fn work(&self) -> PicoCost {
        self.estimate.at(self.depth)
    }

    fn cheaper_than(&self, other: Duration) -> bool {
        // Whole nanoseconds compare strictly even when the probe costs a fraction of one.
        self.work().whole / PICOS_PER_NANO < other.as_nanos()
    }

    fn plan(
        self,
        rows: u64,
        stats: &VectorAccessStats,
        fallback: impl FnOnce() -> VectorAccess,
    ) -> VectorAccess {
        let target = self.estimate.duration_at(self.depth);
        let share = share_of(Some(target), stats.costs.rest, stats.time_left);
        let depth = if target <= share {
            self.depth
        } else {
            self.estimate.depth_within(share).min(self.depth)
        };
        let Some(lists) = NonZeroUsize::new(depth as usize) else {
            return VectorAccess {
                path: VectorPath::ExactBounded,
                ..fallback()
            };
        };
        let capped_by_share = depth < self.depth;
        VectorAccess {
            path: VectorPath::Ivf { lists },
            regime: self.regime,
            rows: Some(rows),
            probe: PlannedProbe::Ivf(self.estimate.probe),
            estimate: Some(if capped_by_share {
                self.estimate.duration_at(depth)
            } else {
                target
            }),
            share: Some(share),
            capped_by_share,
            index: IndexRequest::Unneeded,
        }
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
    probe: IvfProbePlan,
    weight: u128,
}

impl IvfEstimate {
    /// `rerank` is the rows the probe reads and reranks exactly.
    fn new(ready: IvfReady, costs: IvfCosts, exact_row: Duration, rerank: u64) -> Self {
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
        let chunks = |bytes: u64, seals, codes| {
            let bytes = u128::from(bytes);
            let remainder = (byte % weight) * bytes;
            let whole = (byte / weight) * bytes + remainder / weight;
            PicoCost {
                whole: whole
                    .saturating_add(time_picos(costs.seal_open.unwrap_or_default(), seals))
                    .saturating_add(time_picos(costs.code_score.unwrap_or_default(), codes)),
                residue: remainder % weight,
            }
        };
        // Records overlap the rerank row reads, so the slower part of that round determines
        // the row cost.
        let row_random = costs.row_random.unwrap_or(exact_row);
        let row_round = row_random.max(costs.record_row.unwrap_or_default());
        // Two batched I/O rounds: chunks first, then rerank rows concurrently with records.
        let mut fixed = chunks(ready.l0_bytes, ready.l0_seals, ready.l0_codes);
        fixed.whole = fixed
            .whole
            .saturating_add(time_picos(
                costs.io_round.unwrap_or_default(),
                IvfProbePlan::IO_ROUNDS,
            ))
            .saturating_add(time_picos(exact_row, ready.backlog_rows))
            .saturating_add(time_picos(row_round, rerank));
        Self {
            fixed,
            all_lists: chunks(ready.l1_bytes, ready.l1_seals, ready.l1_codes()),
            probe: IvfProbePlan {
                total_lists: ready.lists,
                target: ready.target,
                rerank_rows: rerank,
            },
            weight,
        }
    }

    fn with_match_lookups(mut self, costs: IvfCosts, matches: NonZeroU64) -> Self {
        // Locating the admitted keys' lists is fixed work, one lookup per match.
        self.fixed.whole = self.fixed.whole.saturating_add(time_picos(
            costs.map_lookup.unwrap_or_default(),
            matches.get(),
        ));
        self
    }

    fn at(&self, depth: u64) -> PicoCost {
        let lists = u128::from(self.probe.total_lists());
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
        PicoCost { whole, residue }
    }

    fn duration_at(&self, depth: u64) -> Duration {
        let work = self.at(depth);
        // A share in whole nanoseconds must cover any fractional part of the work.
        let nanos = work
            .whole
            .saturating_add(u128::from(work.residue != 0))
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
            return self.probe.total_lists();
        }
        // p × all_lists / lists <= share − fixed.
        fraction_of_list_count(room, self.all_lists, self.weight, self.probe.total_lists())
    }
}

fn time_picos(unit: Duration, count: u64) -> u128 {
    unit.as_nanos()
        .saturating_mul(u128::from(count))
        .saturating_mul(PICOS_PER_NANO)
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
/// most every node. `None` when no index is ready, it holds no live node, or the beam is
/// wider than the index runs (a probe would return fewer live candidates than planned).
fn probe_beam(stats: &VectorAccessStats, limit: NonZeroUsize) -> Option<NonZeroUsize> {
    let AnnState::Ready { nodes, .. } = stats.ann else {
        return None;
    };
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

fn deepened_ann(
    stats: &VectorAccessStats,
    limit: NonZeroUsize,
    inverse: u64,
) -> Option<(NonZeroUsize, Duration)> {
    let AnnState::Ready { nodes, .. } = stats.ann else {
        return None;
    };
    let live = NonZeroU64::new(stats.ann.live_nodes())?;
    let base = unwidened_beam(stats, limit).get() as u64;
    // The filtered beam must cover the live beam after both tombstone loss and filtering.
    if base > live.get() {
        return None;
    }
    let widened = scale_ceil(base, nodes, live);
    let deepened = u128::from(widened) * u128::from(inverse);
    if deepened > u128::from(nodes) {
        return None;
    }
    let ef = NonZeroUsize::new(usize::try_from(deepened).ok()?)?;
    if stats.max_beam.is_some_and(|max| ef > max) {
        return None;
    }
    // Each additional beam candidate incurs the same probe and re-score cost.
    let widened = NonZeroUsize::new(usize::try_from(widened).ok()?)?;
    Some((ef, scaled_duration(probe_estimate(stats, widened), inverse)))
}

/// A probe of beam `ef`: the shard's measured probe cost, or before any probe ran, the rows
/// the index is expected to re-score for that beam ([`RescoreDepth::expected_rows`]) at the
/// cost of a row read by id. A candidate is re-read at random, so it decodes its own frame
/// where a scanned row shares its frame's decode; the scan's row cost stands in only while
/// no scan has measured a frame's decode. Callers hold a measured per-row cost.
fn probe_estimate(stats: &VectorAccessStats, ef: NonZeroUsize) -> Duration {
    let costs = stats.costs;
    costs.ann_probe.unwrap_or_else(|| {
        scaled(
            costs.random_row.or(costs.exact_row).unwrap_or_default(),
            stats.rescore.expected_rows(ef),
        )
    })
}

/// `per_row` × `rows`, saturating.
fn scaled(per_row: Duration, rows: u64) -> Duration {
    let nanos = per_row.as_nanos().saturating_mul(u128::from(rows));
    Duration::from_nanos(u64::try_from(nanos).unwrap_or(u64::MAX))
}

/// Scale an estimate to the representable duration without truncating the row count.
fn scaled_duration(unit: Duration, count: u64) -> Duration {
    duration_from_nanos(unit.as_nanos().saturating_mul(u128::from(count)))
}

/// Round scaled row, code and list counts up to cover the fractional final unit.
fn scale_ceil(value: u64, numerator: u64, denominator: NonZeroU64) -> u64 {
    let scaled =
        (u128::from(value) * u128::from(numerator)).div_ceil(u128::from(denominator.get()));
    u64::try_from(scaled).unwrap_or(u64::MAX)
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
            (0u64..10_000, 0u64..100_000),
        )
            .prop_map(|(ann, row, probe, rest, micros, ef, (asked, returned))| {
                VectorAccessStats::new(
                    ann,
                    VectorCosts::new(row, probe, rest),
                    Duration::from_micros(micros),
                    NonZeroUsize::new(ef).unwrap(),
                )
                .with_rescore_depth(RescoreDepth::measured(asked, returned))
            })
    }

    fn code_only_ivf(lists: NonZeroU64, codes: u64, depth: NonZeroU64) -> IvfAccess {
        // This fixture isolates the L1 code cost. All other work, including rerank, is free.
        IvfAccess::Ready(
            IvfReady::new(lists, codes, 0, 0, 0, 0, 0, depth, 0, Some(0), None).unwrap(),
        )
    }

    fn ivf_state() -> impl Strategy<Value = IvfAccess> {
        prop_oneof![
            Just(IvfAccess::Unavailable),
            Just(IvfAccess::OverBudget),
            // Small view fixtures vary code density, target depth, L0, rerank measurement
            // and whether the map has reached the view's sequence.
            (
                1u64..100,
                1u64..100,
                0u64..200,
                0u64..20,
                proptest::option::of(0u64..10),
                any::<bool>()
            )
                .prop_map(|(lists, depth, codes, l0, rerank, current)| {
                    let ready = IvfReady::new(
                        NonZeroU64::new(lists).unwrap(),
                        codes,
                        0,
                        0,
                        0,
                        0,
                        l0,
                        NonZeroU64::new(depth.min(lists)).unwrap(),
                        0,
                        rerank,
                        None,
                    )
                    .unwrap();
                    IvfAccess::Ready(if current {
                        ready.with_current_list_map()
                    } else {
                        ready
                    })
                }),
        ]
    }

    fn predicate_matches() -> impl Strategy<Value = PredicateMatches> {
        prop_oneof![
            Just(PredicateMatches::unknown()),
            any::<u64>().prop_map(PredicateMatches::exactly),
            any::<u64>().prop_map(PredicateMatches::at_most),
        ]
    }

    proptest! {
        #[test]
        fn a_selective_filter_recalls_as_well_as_the_exact_scan_over_its_matches(
            // Overlapping small row, list and cost ranges allow every regime to compete.
            (rows, upper, beam, budget) in (0u64..100, 0u64..120, 1usize..10, 0u64..900),
            (exact_count, tombstones) in (any::<bool>(), any::<bool>()),
            (row, random, record, code, lookup, probe) in (1u64..10, 0u64..20, 0u64..10, 0u64..10, 0u64..10, 0u64..30),
            ann in prop_oneof![
                Just(AnnState::Absent), Just(AnnState::Building), Just(AnnState::OverBudget),
                (0u64..120, 0u64..30).prop_map(|(nodes, tombstoned)| AnnState::Ready { nodes, tombstoned }),
            ],
            max_beam in proptest::option::of(1usize..120),
            ivf in ivf_state(),
        ) {
            let m = upper.min(rows);
            let matches = if exact_count { PredicateMatches::exactly(upper) } else { PredicateMatches::at_most(upper) };
            let nanos = Duration::from_nanos;
            let costs = VectorCosts::new(Some(nanos(row)), Some(nanos(probe)), Some(Duration::ZERO))
                .with_ivf(IvfCosts::new(None, None, None, None, Some(nanos(code)), Some(nanos(random)), Some(nanos(record)))
                    .with_map_lookup(nanos(lookup)));
            let limit = NonZeroUsize::new(beam).unwrap();
            let mut stats = VectorAccessStats::new(ann, costs, nanos(budget), limit)
                .with_ivf(ivf)
                .with_admitted(AdmittedRows::Filtered { matches, tombstones });
            if let Some(max_beam) = max_beam {
                stats = stats.with_max_beam(NonZeroUsize::new(max_beam).unwrap());
            }
            let plan = VectorAccess::plan(rows, &stats, limit);
            let (scan, over_matches) = (VectorRegime::ScanFiltered, VectorRegime::OverMatches { matches: m });
            prop_assert!(!plan.ann_wanted());

            // Compare independent rational costs over a common list denominator.
            let denominator = match ivf {
                IvfAccess::Ready(ready) => ready.lists.get(),
                _ => 1,
            };
            let mut offers = vec![(rows * row * denominator, scan), (m * (random + record) * denominator, over_matches)];
            if m > 0 {
                let widening = rows.div_ceil(m);
                match (tombstones, exact_count, ann) {
                    (false, true, AnnState::Ready { nodes, .. }) if ann.live_nodes() >= beam as u64 => {
                        let ef = (beam as u64 * nodes).div_ceil(ann.live_nodes()) * widening;
                        if ef <= nodes && max_beam.is_none_or(|max| ef <= max as u64) {
                            offers.push((probe * widening * denominator, VectorRegime::Deepened { extra_round: false }));
                        }
                    }
                    _ => {}
                }
                if let IvfAccess::Ready(ready) = ivf {
                    let p = ready.depth.get();
                    let depth = (p * rows).div_ceil(m).min(denominator);
                    let row_round = random.max(record);
                    // Unmeasured, the probe reranks every code its lists hold, up to the lane's depth.
                    // List members include the L0 codes; L1 chunks hold the rest.
                    let probed = |codes: u64, depth: u64| (codes * depth.min(denominator)).div_ceil(denominator).min(rows.min(VECTOR_CANDIDATES));
                    if ready.list_map_current {
                        let (codes, l0) = ((ready.codes * m).div_ceil(rows), (ready.l0_codes * m).div_ceil(rows));
                        let rerank = ready.rerank_expected.unwrap_or_else(|| probed(codes, depth.min(m))) * row_round;
                        let fixed = m * lookup + l0 * code + rerank;
                        let work = codes.saturating_sub(l0) * code * depth.min(m);
                        offers.push((fixed * denominator + work, VectorRegime::MatchAware { matches: m }));
                    }
                    let rerank = ready.rerank_expected.map_or_else(|| probed(ready.codes, depth), |rerank| rerank * widening) * row_round;
                    let fixed = ready.l0_codes * code + rerank;
                    offers.push((fixed * denominator + ready.codes.saturating_sub(ready.l0_codes) * code * depth, VectorRegime::Deepened { extra_round: !exact_count }));
                }
            }
            let (cost, winner) = offers.iter().min_by_key(|(cost, _)| *cost).copied().unwrap();
            if offers[1].0 < offers[0].0 && offers[2..].iter().all(|(cost, _)| offers[1].0 < *cost) {
                prop_assert_eq!(plan.regime(), over_matches);
            }
            if plan.regime() != winner {
                // If the winning probe cannot afford even a list, the cheaper exact regime
                // runs within the share.
                let exact_regime = if offers[1].0 < offers[0].0 { over_matches } else { scan };
                prop_assert_eq!(plan.path(), VectorPath::ExactBounded);
                prop_assert_eq!(plan.regime(), exact_regime);
                prop_assert!(cost > budget * denominator);
            }
            match plan.path() {
                VectorPath::Exact | VectorPath::ExactBounded => {
                    prop_assert!(plan.regime() == scan || plan.regime() == over_matches);
                    if plan.regime() == winner {
                        prop_assert_eq!(plan.path() == VectorPath::Exact, cost <= budget * denominator);
                    }
                }
                VectorPath::Ann { ef } => {
                    prop_assert!(!tombstones && exact_count && m > 0);
                    prop_assert_eq!(plan.regime(), VectorRegime::Deepened { extra_round: false });
                    prop_assert!(ef.get() as u64 * m >= beam as u64 * rows);
                }
                VectorPath::Ivf { lists } => {
                    let IvfAccess::Ready(ready) = ivf else {
                        return Err(TestCaseError::fail("a probe needs a ready view"));
                    };
                    let p = ready.depth.get();
                    let requested = (p * rows).div_ceil(m).min(denominator);
                    let target = match plan.regime() {
                        VectorRegime::MatchAware { matches } => {
                            prop_assert!(ready.list_map_current);
                            prop_assert_eq!(matches, m);
                            if !plan.capped_by_share() {
                                let codes = (ready.codes * m).div_ceil(rows);
                                // The target applies up to all available lists or one per match.
                                let attainable = codes * denominator.min(m);
                                prop_assert!(codes * lists.get() as u64 >= (ready.codes * p).min(attainable));
                            }
                            requested.min(m)
                        }
                        VectorRegime::Deepened { extra_round } => {
                            prop_assert_eq!(extra_round, !exact_count);
                            requested
                        }
                        _ => return Err(TestCaseError::fail("a filtered IVF probe needs a filter regime")),
                    };
                    prop_assert_eq!(plan.capped_by_share(), cost > budget * denominator);
                    prop_assert_eq!(plan.capped_by_share(), (lists.get() as u64) < target);
                    if !plan.capped_by_share() {
                        prop_assert_eq!(lists.get() as u64, target);
                    }
                }
            }
        }

        #[test]
        fn lists_without_an_admitted_row_are_never_read(
            // More live lists than matches, with one code per list in the fixture.
            (m, extra) in (1u64..1000, 1u64..1000),
        ) {
            let rows = m + extra;
            let lists = NonZeroU64::new(rows).unwrap();
            let IvfAccess::Ready(ready) = code_only_ivf(lists, rows, lists) else { unreachable!() };
            // Scoring a code costs less than an exact row, and every other work unit is free.
            let code = Duration::from_nanos(1);
            let costs = VectorCosts::new(Some(code * 2), None, Some(Duration::ZERO))
                .with_ivf(IvfCosts::new(None, None, None, None, Some(code), None, None));
            let limit = NonZeroUsize::MIN;
            let stats = VectorAccessStats::new(AnnState::Absent, costs, Duration::MAX, limit)
                .with_ivf(IvfAccess::Ready(ready.with_current_list_map()))
                .with_admitted(AdmittedRows::Filtered { matches: PredicateMatches::exactly(m), tombstones: false });
            let plan = VectorAccess::plan(rows, &stats, limit);
            prop_assert_eq!(plan.regime(), VectorRegime::MatchAware { matches: m });
            let VectorPath::Ivf { lists } = plan.path() else {
                return Err(TestCaseError::fail("the current map makes probing cheapest"));
            };
            prop_assert!(lists.get() as u64 <= m.min(rows));
        }

        #[test]
        fn a_tombstone_read_never_probes_the_memory_index(
            rows in any::<u64>(),
            matches in predicate_matches(),
            stats in stats(),
            ivf in ivf_state(),
        ) {
            let stats = stats.with_ivf(ivf)
                .with_admitted(AdmittedRows::Filtered { matches, tombstones: true });
            let plan = VectorAccess::plan(rows, &stats, NonZeroUsize::MIN);
            let probes_memory = matches!(plan.path(), VectorPath::Ann { .. });
            prop_assert!(!probes_memory);
            prop_assert!(!plan.ann_wanted());
        }

        #[test]
        fn a_filtered_read_without_a_count_scans_as_before(
            rows in any::<u64>(),
            stats in stats(),
            ivf in ivf_state(),
        ) {
            let limit = NonZeroUsize::MIN;
            let filtered = stats.with_ivf(ivf).for_filtered_read();
            let scan = VectorAccessStats::new(AnnState::Absent, stats.costs(), stats.time_left(), stats.ef_search());
            let original = VectorAccess::plan(rows, &scan, limit);
            let plan = VectorAccess::plan(rows, &filtered, limit);
            prop_assert_eq!(plan.path(), original.path());
            prop_assert_eq!(plan.estimate(), original.estimate());
            prop_assert_eq!(plan.share(), original.share());
            prop_assert_eq!(plan.regime(), VectorRegime::ScanFiltered);
            prop_assert!(matches!(plan.path(), VectorPath::Exact | VectorPath::ExactBounded));
            prop_assert!(!plan.ann_wanted());
        }

        #[test]
        fn a_conjunction_admits_at_most_its_smallest_counted_conjunct(
            left in predicate_matches(),
            right in predicate_matches(),
        ) {
            let together = left.and(right);
            let smallest = left.upper().into_iter().chain(right.upper()).min();
            prop_assert_eq!(together.upper(), smallest);
            prop_assert!(!together.is_exact());
        }
    }

    #[test]
    fn an_upper_bound_count_deepens_with_one_extra_round_at_most() {
        // Four codes on four lists, with two matches. Calibrated depth is one list, so
        // filtering doubles depth. Scoring two codes costs less than two row reads.
        let lists = NonZeroU64::new(4).unwrap();
        let code = Duration::from_nanos(1);
        let costs = VectorCosts::new(Some(code * 2), None, Some(Duration::ZERO)).with_ivf(
            IvfCosts::new(None, None, None, None, Some(code), None, None),
        );
        let limit = NonZeroUsize::MIN;
        let stats = VectorAccessStats::new(AnnState::Absent, costs, Duration::MAX, limit)
            .with_ivf(code_only_ivf(lists, lists.get(), NonZeroU64::MIN));
        for (matches, extra_round) in [
            (PredicateMatches::at_most(2), true),
            (PredicateMatches::exactly(2), false),
        ] {
            let stats = stats.with_admitted(AdmittedRows::Filtered {
                matches,
                tombstones: true,
            });
            let plan = VectorAccess::plan(lists.get(), &stats, limit);
            assert_eq!(
                plan.path(),
                VectorPath::Ivf {
                    lists: NonZeroUsize::new(2).unwrap()
                }
            );
            assert_eq!(plan.regime(), VectorRegime::Deepened { extra_round });
        }
    }

    #[test]
    fn the_share_caps_ivf_at_the_last_affordable_list() {
        // Four lists of four members share thirteen sealed L1 bytes, two seals, and two
        // codes. L0 adds one byte, one seal, and the other two codes. One of three reads hits
        // cache, so a byte costs 5/3 ns. The fixed cost is 110/3 ns and each additional list
        // adds 95/12 ns.
        let lists = NonZeroU64::new(4).unwrap();
        let ready = IvfReady::new(
            lists,
            4,
            13,
            2,
            1,
            1,
            2,
            lists,
            2,
            Some(2),
            CacheTemperature::new(1, 3),
        )
        .unwrap();
        let ns = Duration::from_nanos;
        // Two I/O rounds at 2 ns, exact backlog rows at 5 ns, and two measured rerank rows
        // at 7 ns each since record reads outlast the random row reads.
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
    fn an_unmeasured_ivf_probe_charges_reranking_every_probed_code_up_to_the_lanes_depth() {
        // Only rerank rows cost anything: a measured 1 ns random read each, against a
        // 10 ns exact row, so IVF wins over the scan at any page size.
        let lists = NonZeroU64::new(4).unwrap();
        let ns = Duration::from_nanos;
        let costs = VectorCosts::new(Some(ns(10)), None, Some(Duration::ZERO)).with_ivf(
            IvfCosts::new(None, None, None, None, None, Some(ns(1)), None),
        );
        let plan = |rows: u64, codes: u64, depth: u64, page: usize| {
            let ready = IvfReady::new(
                lists,
                codes,
                0,
                0,
                0,
                0,
                0,
                NonZeroU64::new(depth).unwrap(),
                0,
                None,
                None,
            )
            .unwrap();
            let page = NonZeroUsize::new(page).unwrap();
            let stats = VectorAccessStats::new(AnnState::Absent, costs, Duration::MAX, page)
                .with_ivf(IvfAccess::Ready(ready));
            let plan = VectorAccess::plan(rows, &stats, page);
            assert_eq!(
                plan.path(),
                VectorPath::Ivf {
                    lists: NonZeroUsize::new(depth as usize).unwrap()
                }
            );
            plan
        };
        let large = VECTOR_CANDIDATES * 4;
        let lane = NonZeroUsize::new(VECTOR_CANDIDATES as usize);
        for page in [1, 10, 1_000] {
            // Probing every list of a space past the lane's depth reranks the lane's depth.
            let all = plan(large, large, 4, page);
            assert_eq!(all.estimate(), Some(ns(VECTOR_CANDIDATES)));
            assert_eq!(all.probe_candidates(), lane);
            // One list of four reranks the quarter of the codes it holds, whatever the page.
            let one = plan(large, 4_000, 1, page);
            assert_eq!(one.estimate(), Some(ns(1_000)));
            assert_eq!(one.probe_candidates(), lane);
            // A space smaller than the lane's depth keeps and reranks only the rows it holds.
            let small = plan(10, 10, 4, page);
            assert_eq!(small.estimate(), Some(ns(10)));
            assert_eq!(small.probe_candidates(), NonZeroUsize::new(10));
        }
        assert_eq!(VectorAccess::unplanned().probe_candidates(), None);
    }

    #[test]
    fn an_ivf_probe_scores_and_reranks_each_list_member_once_wherever_its_code_lies() {
        // One list of five members: three codes in an L1 chunk and two in an L0 chunk. Only
        // code scoring (1 ns) and rerank rows (10 ns) cost anything.
        let lists = NonZeroU64::MIN;
        let ready = IvfReady::new(lists, 5, 0, 0, 0, 0, 2, lists, 0, None, None).unwrap();
        assert_eq!(ready.l1_codes(), 3);
        assert_eq!(ready.rerank_rows(1, VECTOR_CANDIDATES), 5);
        let ns = Duration::from_nanos;
        let costs = VectorCosts::new(Some(ns(1_000)), None, Some(Duration::ZERO)).with_ivf(
            IvfCosts::new(None, None, None, None, Some(ns(1)), Some(ns(10)), None),
        );
        let page = NonZeroUsize::new(10).unwrap();
        let stats = VectorAccessStats::new(AnnState::Absent, costs, Duration::MAX, page)
            .with_ivf(IvfAccess::Ready(ready));
        let plan = VectorAccess::plan(1_000, &stats, page);
        assert_eq!(
            plan.path(),
            VectorPath::Ivf {
                lists: NonZeroUsize::MIN
            }
        );
        // Three L1 and two L0 codes scored, five members reranked.
        assert_eq!(plan.estimate(), Some(ns(5 + 5 * 10)));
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
            let ann = probe_beam(&stats, limit).map(|ef| probe_estimate(&stats, ef).as_nanos());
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
                (probe_estimate(&stats, ef) < exact).then_some(ef)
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
                prop_assert_eq!(stats.admitted(), AdmittedRows::Current);
                let probe = probe_estimate(&stats, unwidened_beam(&stats, limit));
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

        /// A filtered or non-Current read without a count never probes or requests an index.
        #[test]
        fn a_read_beyond_the_index_rows_never_probes_it(
            rows in 0u64..100_000_000,
            stats in stats(),
            limit in 1usize..1000,
        ) {
            let access = VectorAccess::plan(
                rows,
                &stats.for_filtered_read(),
                NonZeroUsize::new(limit).unwrap(),
            );
            prop_assert!(matches!(access.path(), VectorPath::Exact | VectorPath::ExactBounded));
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

    /// Until the shard has measured a probe's time, the plan costs a probe as the rows the index
    /// expects it to re-score at the exact row cost: the beam before the index's first probe,
    /// the beam scaled by its measured rows per asked candidate after. A measured probe time is
    /// the estimate whatever the depth; the expected rows ride on the plan either way.
    #[test]
    fn an_unmeasured_probe_costs_the_rows_the_index_expects_to_rescore() {
        let rows = 1_000_000;
        let ef = NonZeroUsize::new(64).unwrap();
        let stats = VectorAccessStats::new(
            AnnState::Ready {
                nodes: rows,
                tombstoned: 0,
            },
            VectorCosts::new(Some(Duration::from_micros(1)), None, None),
            Duration::from_secs(10),
            ef,
        );
        let before = VectorAccess::plan(rows, &stats, NonZeroUsize::MIN);
        assert_eq!(before.path(), VectorPath::Ann { ef });
        assert_eq!(before.rescore_rows(), Some(64));
        assert_eq!(before.estimate(), Some(Duration::from_micros(64)));

        // Probes asked for 640 candidates in all returned 1,040 rows, 1.625 per candidate.
        let measured = stats.with_rescore_depth(RescoreDepth::measured(640, 1_040));
        let after = VectorAccess::plan(rows, &measured, NonZeroUsize::MIN);
        assert_eq!(after.path(), VectorPath::Ann { ef });
        assert_eq!(after.rescore_rows(), Some(104));
        assert_eq!(after.estimate(), Some(Duration::from_micros(104)));

        let timed = VectorAccessStats::new(
            stats.ann(),
            VectorCosts::new(
                Some(Duration::from_micros(1)),
                Some(Duration::from_micros(7)),
                None,
            ),
            stats.time_left(),
            ef,
        )
        .with_rescore_depth(RescoreDepth::measured(640, 1_040));
        let timed = VectorAccess::plan(rows, &timed, NonZeroUsize::MIN);
        assert_eq!(timed.estimate(), Some(Duration::from_micros(7)));
        assert_eq!(timed.rescore_rows(), Some(104));

        let scan = VectorAccess::plan(
            rows,
            &VectorAccessStats::new(AnnState::Absent, stats.costs(), stats.time_left(), ef),
            NonZeroUsize::MIN,
        );
        assert_eq!(scan.rescore_rows(), None);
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
        // An index a build dropped for budget is asked for again; the index decides whether
        // bytes freed.
        let dropped = VectorAccess::plan(
            10_000,
            &VectorAccessStats::new(
                AnnState::OverBudget,
                stats.costs(),
                stats.time_left(),
                stats.ef_search(),
            ),
            NonZeroUsize::MIN,
        );
        assert!(dropped.ann_wanted());
    }

    #[test]
    fn an_index_refused_before_its_build_is_not_requested_until_its_rows_fit() {
        let costs = VectorCosts::new(
            Some(Duration::from_micros(5)),
            None,
            Some(Duration::from_millis(100)),
        )
        .with_rest_spread(Duration::from_millis(2));
        let refusal = AnnRefusal::check(10_000, 100, 500_000).unwrap_err();
        assert_eq!(refusal.needed(), 1_000_000);
        let stats = VectorAccessStats::new(
            AnnState::Refused(refusal),
            costs,
            Duration::from_secs(30),
            NonZeroUsize::new(64).unwrap(),
        );

        let refused = VectorAccess::plan(10_000, &stats, NonZeroUsize::MIN);
        assert_eq!(refused.path(), VectorPath::Exact);
        assert!(!refused.ann_wanted());
        assert_eq!(refused.index_request(), IndexRequest::Disk(refusal));

        // Half the rows fit the bytes the refusal found, and the scan still costs a
        // material share: the index is requested again.
        let shrunk = VectorAccess::plan(5_000, &stats, NonZeroUsize::MIN);
        assert!(shrunk.ann_wanted());
        assert_eq!(shrunk.index_request(), IndexRequest::Wanted);
    }

    #[test]
    fn a_space_moves_between_memory_and_disk_tiers_as_the_budget_room_changes() {
        let costs = VectorCosts::new(
            Some(Duration::from_micros(5)),
            None,
            Some(Duration::from_millis(100)),
        )
        .with_rest_spread(Duration::from_millis(2));
        let stats = VectorAccessStats::new(
            AnnState::Absent,
            costs,
            Duration::from_secs(30),
            NonZeroUsize::new(64).unwrap(),
        );
        let rows = 10_000;
        let bytes_per_node = 100;
        let needed = rows * bytes_per_node;
        let tier = |available: u64| {
            VectorAccess::plan(
                rows,
                &stats.with_ann_room(AnnRoom::new(bytes_per_node, available)),
                NonZeroUsize::MIN,
            )
        };

        let fits = tier(needed);
        assert_eq!(fits.tier(), VectorTier::Medium);
        assert_eq!(fits.index_request(), IndexRequest::Wanted);

        let short = tier(needed - 1);
        assert_eq!(short.tier(), VectorTier::Large);
        assert_eq!(
            short.index_request(),
            IndexRequest::Disk(AnnRefusal::check(rows, bytes_per_node, needed - 1).unwrap_err())
        );
        assert!(!short.ann_wanted());

        // Room freed again returns the space to memory, even after a build refusal.
        let refused = VectorAccessStats::new(
            AnnState::Refused(AnnRefusal::check(rows, bytes_per_node, needed - 1).unwrap_err()),
            costs,
            stats.time_left(),
            stats.ef_search(),
        )
        .with_ann_room(AnnRoom::new(bytes_per_node, needed));
        let freed = VectorAccess::plan(rows, &refused, NonZeroUsize::MIN);
        assert_eq!(freed.tier(), VectorTier::Medium);

        // A space a scan answers cheaply stays on the scan whatever the room.
        assert_eq!(
            VectorAccess::plan(
                100,
                &stats.with_ann_room(AnnRoom::new(bytes_per_node, 0)),
                NonZeroUsize::MIN
            )
            .tier(),
            VectorTier::Small
        );
    }
}
