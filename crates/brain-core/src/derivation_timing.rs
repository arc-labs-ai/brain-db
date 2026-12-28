//! Bounded write-time latency observations shared by the pipeline and owner.

use std::cell::Cell;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    QueueWait,
    Segment,
    Detect,
    HintWait,
    Compose,
    ComposeFirstByte,
    LocateValidate,
    SafetyNet,
    Ground,
    OrderedCommitWait,
    AdmitCommit,
    EntityResolution,
    StatementIndexing,
    LexicalPublication,
    Consolidation,
    EndToEnd,
}

impl Stage {
    pub const PIPELINE: [Self; 9] = [
        Self::QueueWait,
        Self::Segment,
        Self::Detect,
        Self::HintWait,
        Self::Compose,
        Self::ComposeFirstByte,
        Self::LocateValidate,
        Self::SafetyNet,
        Self::Ground,
    ];

    pub const ALL: [Self; 16] = [
        Self::QueueWait,
        Self::Segment,
        Self::Detect,
        Self::HintWait,
        Self::Compose,
        Self::ComposeFirstByte,
        Self::LocateValidate,
        Self::SafetyNet,
        Self::Ground,
        Self::OrderedCommitWait,
        Self::AdmitCommit,
        Self::EntityResolution,
        Self::StatementIndexing,
        Self::LexicalPublication,
        Self::Consolidation,
        Self::EndToEnd,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::QueueWait => "queue_wait",
            Self::Segment => "segment",
            Self::Detect => "detect",
            Self::HintWait => "hint_wait",
            Self::Compose => "compose",
            Self::ComposeFirstByte => "compose_first_byte",
            Self::LocateValidate => "locate_validate",
            Self::SafetyNet => "safety_net",
            Self::Ground => "ground",
            Self::OrderedCommitWait => "ordered_commit_wait",
            Self::AdmitCommit => "admit_commit",
            Self::EntityResolution => "entity_resolution",
            Self::StatementIndexing => "statement_indexing",
            Self::LexicalPublication => "lexical_publication",
            Self::Consolidation => "consolidation",
            Self::EndToEnd => "end_to_end",
        }
    }
}

#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, serde::Serialize, serde::Deserialize,
)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    Skipped,
    Success,
    Cancelled,
    Deferred,
    Deadline,
    Failed,
}

impl Outcome {
    pub const ALL: [Self; 6] = [
        Self::Skipped,
        Self::Success,
        Self::Cancelled,
        Self::Deferred,
        Self::Deadline,
        Self::Failed,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::Skipped => "skipped",
            Self::Success => "success",
            Self::Cancelled => "cancelled",
            Self::Deferred => "deferred",
            Self::Deadline => "deadline",
            Self::Failed => "failed",
        }
    }
}

/// Finite bucket edges in milliseconds. The final slot counts values above 300 seconds.
pub const BUCKETS_MS: [u64; 20] = [
    1, 2, 5, 10, 20, 50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 30_000, 60_000,
    90_000, 120_000, 180_000, 300_000,
];
const BUCKETS: usize = BUCKETS_MS.len() + 1;

fn bucket(elapsed: Duration) -> usize {
    BUCKETS_MS.partition_point(|&ms| Duration::from_millis(ms) < elapsed)
}

struct Histogram {
    bins: [AtomicU64; BUCKETS],
    sum_us: AtomicU64,
}

impl Histogram {
    const fn new() -> Self {
        Self {
            bins: [const { AtomicU64::new(0) }; BUCKETS],
            sum_us: AtomicU64::new(0),
        }
    }

    fn record(&self, elapsed: Duration) {
        self.sum_us
            .fetch_add(elapsed.as_micros().min(u64::MAX as u128) as u64, Relaxed);
        self.bins[bucket(elapsed)].fetch_add(1, Relaxed);
    }
}

static LATENCY: [[Histogram; Outcome::ALL.len()]; Stage::ALL.len()] =
    [const { [const { Histogram::new() }; Outcome::ALL.len()] }; Stage::ALL.len()];

pub fn record(stage: Stage, outcome: Outcome, elapsed: Duration) {
    LATENCY[stage as usize][outcome as usize].record(elapsed);
}

pub fn histogram(stage: Stage, outcome: Outcome) -> ([u64; BUCKETS], f64) {
    let h = &LATENCY[stage as usize][outcome as usize];
    (
        std::array::from_fn(|i| h.bins[i].load(Relaxed)),
        h.sum_us.load(Relaxed) as f64 / 1e6,
    )
}

/// One part of a derivation record's ordered commit, from the extractor's
/// submit through its metadata apply. Each is timed once per
/// committed record, as wall time on the thread that did the work.
///
/// Totals and the parts inside them: [`Self::Staging`] holds
/// [`Self::StageReads`], [`Self::EntityResolution`],
/// [`Self::QuestionEntities`] and [`Self::Seal`];
/// [`Self::Apply`] holds [`Self::MemberApply`] (which
/// holds [`Self::StatementIndexing`] and [`Self::MemoryLinks`]),
/// [`Self::History`], [`Self::RedbCommit`], [`Self::Hype`] and
/// [`Self::Backlog`]. [`Self::LaneWait`], [`Self::Wal`] and [`Self::ApplyWait`]
/// time the waits around them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitStage {
    /// From the extractor's submit until staging starts on a blocking
    /// thread: the space's background seat and the blocking pool's queue.
    LaneWait,
    /// Staging under the space's writer, whole.
    Staging,
    /// The generation's vocabulary and each member's receipt, queue row and
    /// source text, read before any member is prepared.
    StageReads,
    /// Resolving each member's assertions against the space's entities.
    EntityResolution,
    /// Resolving the entities each member's answered questions name.
    QuestionEntities,
    /// Sealing each accepted member's entry and packing the WAL record.
    Seal,
    /// From the end of staging until the record is durable: the WAL append
    /// and the group commit's sync.
    Wal,
    /// From the record being durable until its apply starts on a blocking
    /// thread.
    ApplyWait,
    /// Applying the record in one metadata transaction, whole.
    Apply,
    /// Applying each member's rows in the transaction.
    MemberApply,
    /// Writing each member's statements and their index rows.
    StatementIndexing,
    /// Recording each member's published assertions and its memory links.
    MemoryLinks,
    /// The record's history rows and the generation's next LSN.
    History,
    /// Committing the metadata transaction.
    RedbCommit,
    /// Publishing the members' answered questions as resident vectors.
    Hype,
    /// Re-measuring the space's derivation queue.
    Backlog,
}

impl CommitStage {
    pub const ALL: [Self; 16] = [
        Self::LaneWait,
        Self::Staging,
        Self::StageReads,
        Self::EntityResolution,
        Self::QuestionEntities,
        Self::Seal,
        Self::Wal,
        Self::ApplyWait,
        Self::Apply,
        Self::MemberApply,
        Self::StatementIndexing,
        Self::MemoryLinks,
        Self::History,
        Self::RedbCommit,
        Self::Hype,
        Self::Backlog,
    ];

    pub const fn label(self) -> &'static str {
        match self {
            Self::LaneWait => "lane_wait",
            Self::Staging => "staging",
            Self::StageReads => "stage_reads",
            Self::EntityResolution => "entity_resolution",
            Self::QuestionEntities => "question_entities",
            Self::Seal => "seal",
            Self::Wal => "wal",
            Self::ApplyWait => "apply_wait",
            Self::Apply => "apply",
            Self::MemberApply => "member_apply",
            Self::StatementIndexing => "statement_indexing",
            Self::MemoryLinks => "memory_links",
            Self::History => "history",
            Self::RedbCommit => "redb_commit",
            Self::Hype => "hype",
            Self::Backlog => "backlog",
        }
    }
}

/// Finite commit-stage bucket edges in microseconds. The final slot counts
/// values above five seconds.
pub const COMMIT_BUCKETS_US: [u64; 16] = [
    50, 100, 200, 500, 1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000,
    1_000_000, 2_000_000, 5_000_000,
];
const COMMIT_BUCKETS: usize = COMMIT_BUCKETS_US.len() + 1;

struct CommitHistogram {
    bins: [AtomicU64; COMMIT_BUCKETS],
    sum_ns: AtomicU64,
}

impl CommitHistogram {
    const fn new() -> Self {
        Self {
            bins: [const { AtomicU64::new(0) }; COMMIT_BUCKETS],
            sum_ns: AtomicU64::new(0),
        }
    }

    fn record(&self, elapsed: Duration) {
        self.sum_ns
            .fetch_add(elapsed.as_nanos().min(u128::from(u64::MAX)) as u64, Relaxed);
        let bin = COMMIT_BUCKETS_US.partition_point(|&us| Duration::from_micros(us) < elapsed);
        self.bins[bin].fetch_add(1, Relaxed);
    }
}

static COMMIT_LATENCY: [CommitHistogram; CommitStage::ALL.len()] =
    [const { CommitHistogram::new() }; CommitStage::ALL.len()];
static COMMIT_MEMBERS: AtomicU64 = AtomicU64::new(0);

/// A commit stage's bucket counts and its sum in seconds, over every record
/// committed so far.
#[must_use]
pub fn commit_histogram(stage: CommitStage) -> ([u64; COMMIT_BUCKETS], f64) {
    let h = &COMMIT_LATENCY[stage as usize];
    (
        std::array::from_fn(|i| h.bins[i].load(Relaxed)),
        h.sum_ns.load(Relaxed) as f64 / 1e9,
    )
}

/// Members of every timed record committed so far; a stage's sum divided by
/// this is its cost per memory.
#[must_use]
pub fn commit_members() -> u64 {
    COMMIT_MEMBERS.load(Relaxed)
}

/// The commit stages one derivation record spent time in, each the sum of
/// every timing of that stage for the record.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CommitTimings {
    spans: [Duration; CommitStage::ALL.len()],
    timed: u32,
}

thread_local! {
    static COMMIT: std::cell::RefCell<Option<CommitTimings>> =
        const { std::cell::RefCell::new(None) };
}

/// Puts back the collection that was active before a nested one, also when
/// the work inside unwinds.
struct Collecting(Option<Option<CommitTimings>>);

impl Drop for Collecting {
    fn drop(&mut self) {
        if let Some(outer) = self.0.take() {
            COMMIT.with_borrow_mut(|active| *active = outer);
        }
    }
}

impl CommitTimings {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds `elapsed` to `stage`. A stage added once counts as timed even
    /// when the work took no measurable time.
    pub fn add(&mut self, stage: CommitStage, elapsed: Duration) {
        let span = &mut self.spans[stage as usize];
        *span = span.saturating_add(elapsed);
        self.timed |= 1 << stage as u32;
    }

    /// Times `work` as `stage`.
    pub fn time<T>(&mut self, stage: CommitStage, work: impl FnOnce() -> T) -> T {
        let started = Instant::now();
        let result = work();
        self.add(stage, started.elapsed());
        result
    }

    /// The time `stage` took, or `None` when the record never reached it.
    #[must_use]
    pub fn get(&self, stage: CommitStage) -> Option<Duration> {
        (self.timed & (1 << stage as u32) != 0).then(|| self.spans[stage as usize])
    }

    /// Runs `work` with every [`commit_stage`] timed on this thread added to
    /// these timings.
    pub fn collect<T>(&mut self, work: impl FnOnce() -> T) -> T {
        let outer = COMMIT.with_borrow_mut(|active| active.replace(*self));
        let guard = Collecting(Some(outer));
        let result = work();
        if let Some(collected) = COMMIT.with_borrow_mut(Option::take) {
            *self = collected;
        }
        drop(guard);
        result
    }

    /// Adds each timed stage of one committed record of `members` memories
    /// to the process's commit-stage histograms.
    pub fn record(&self, members: usize) {
        COMMIT_MEMBERS.fetch_add(members as u64, Relaxed);
        for stage in CommitStage::ALL {
            if let Some(elapsed) = self.get(stage) {
                COMMIT_LATENCY[stage as usize].record(elapsed);
            }
        }
    }
}

/// Times `work` as `stage` of the record whose timings this thread is
/// collecting; runs it untimed when none is.
pub fn commit_stage<T>(stage: CommitStage, work: impl FnOnce() -> T) -> T {
    if COMMIT.with_borrow(Option::is_none) {
        return work();
    }
    let started = Instant::now();
    let result = work();
    add_commit_stage(stage, started.elapsed());
    result
}

/// Adds `elapsed` to `stage` of the record whose timings this thread is
/// collecting; does nothing when none is.
pub fn add_commit_stage(stage: CommitStage, elapsed: Duration) {
    COMMIT.with_borrow_mut(|active| {
        if let Some(timings) = active.as_mut() {
            timings.add(stage, elapsed);
        }
    });
}

/// Runs `work` with this thread's collection paused, so the stages inside it
/// are not added to the record being timed.
pub fn without_commit_stages<T>(work: impl FnOnce() -> T) -> T {
    let paused = COMMIT.with_borrow_mut(Option::take);
    let _guard = Collecting(Some(paused));
    work()
}

#[derive(Clone, Copy)]
pub enum InFlight {
    Compose,
    Window,
}

static IN_FLIGHT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static SAFETY_NET_RUNS: AtomicU64 = AtomicU64::new(0);
static PROVIDER_THROTTLES: AtomicU64 = AtomicU64::new(0);
static UNCITED_RESTATEMENTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static MISFILED_OBJECTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static BINDING_REPAIRS: [AtomicU64; BindingRepair::ALL.len()] =
    [const { AtomicU64::new(0) }; BindingRepair::ALL.len()];
static CLAIMS_REFUSED: [AtomicU64; ClaimRefusal::ALL.len()] =
    [const { AtomicU64::new(0) }; ClaimRefusal::ALL.len()];
static UNRESOLVED_PRO_FORMS: [AtomicU64; UnresolvedProForm::ALL.len()] =
    [const { AtomicU64::new(0) }; UnresolvedProForm::ALL.len()];
static KNOWN_ENTITY_CITATIONS: [AtomicU64; KnownEntityCitation::ALL.len()] =
    [const { AtomicU64::new(0) }; KnownEntityCitation::ALL.len()];

/// What became of a pro-form role a memory's first composition left naming
/// nothing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnresolvedProForm {
    /// The role was named to the memory's one further composition.
    Reasked,
    /// The further composition committed and names the role's referent.
    Resolved,
    /// The committed composition leaves the role naming nothing; the role is
    /// dropped and its fact kept.
    RoleDropped,
    /// The committed composition leaves the subject naming nothing; its fact
    /// is refused.
    FactRefused,
}

impl UnresolvedProForm {
    pub const ALL: [Self; 4] = [
        Self::Reasked,
        Self::Resolved,
        Self::RoleDropped,
        Self::FactRefused,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Reasked => "reasked",
            Self::Resolved => "resolved",
            Self::RoleDropped => "role_dropped",
            Self::FactRefused => "fact_refused",
        }
    }
}

/// What a composition did with a role citing one of the space's known
/// entities, per decoded composition.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KnownEntityCitation {
    /// The role names an offered entity and is filed under it.
    Filed,
    /// The citation names no offered entity, or cites one where no quoted
    /// words can be filed under it; the role keeps its own name.
    Dropped,
}

impl KnownEntityCitation {
    pub const ALL: [Self; 2] = [Self::Filed, Self::Dropped];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Filed => "filed",
            Self::Dropped => "dropped",
        }
    }
}

/// How a memory composed again for stating an offered cell's value without
/// citing the cell committed that value outside the cell.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UncitedRestatement {
    /// The second composition replaced the first and still cites no cell.
    StillUncited,
    /// The second composition failed or decoded fewer facts, so the first
    /// committed as composed.
    RetryUnusable,
}

impl UncitedRestatement {
    pub const ALL: [Self; 2] = [Self::StillUncited, Self::RetryUnusable];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::StillUncited => "still_uncited",
            Self::RetryUnusable => "retry_unusable",
        }
    }
}

/// How a memory composed again for filing a party or place as an action's
/// object, while a thing its words name filled no role, committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MisfiledObject {
    /// The second composition replaced the first with no such fact left.
    Refiled,
    /// The second composition replaced the first and still has one.
    StillMisfiled,
    /// The second composition failed or decoded fewer facts, so the first
    /// committed as composed.
    RetryUnusable,
}

impl MisfiledObject {
    pub const ALL: [Self; 3] = [Self::Refiled, Self::StillMisfiled, Self::RetryUnusable];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Refiled => "refiled",
            Self::StillMisfiled => "still_misfiled",
            Self::RetryUnusable => "retry_unusable",
        }
    }
}

/// A composed binding Brain corrects before filing a fact.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BindingRepair {
    /// A holding that violates the range the schema declares for
    /// `brain:holds` ("Writing holds Jivara": a non-agent kind holding an
    /// agent kind) is not filed; its assertion stays stored.
    HoldingRangeViolated,
}

impl BindingRepair {
    pub const ALL: [Self; 1] = [Self::HoldingRangeViolated];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::HoldingRangeViolated => "holding_range_violated",
        }
    }
}

/// The projection check that kept an extracted fact from filing a claim.
/// Each refusal is counted, so no extracted fact is left out silently.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimRefusal {
    /// Content held inside a frame an agent holds (what someone says,
    /// believes, wants or asks), and no self-report.
    Nested,
    /// A fact the source asks about states nothing.
    Asked,
    /// No entity subject is bound: an "I" with no declared speaker, a subject
    /// the words leave unnamed or only describe.
    Unbound,
    /// The subject is bound, yet the fact states no value for it: no object,
    /// recipient, destination, participant, amount or cited time.
    Valueless,
}

impl ClaimRefusal {
    pub const ALL: [Self; 4] = [Self::Nested, Self::Asked, Self::Unbound, Self::Valueless];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Nested => "nested",
            Self::Asked => "asked",
            Self::Unbound => "unbound",
            Self::Valueless => "valueless",
        }
    }
}

pub struct Reservation {
    lane: InFlight,
    count: u64,
}

impl InFlight {
    pub fn reserve(self, count: usize) -> Reservation {
        IN_FLIGHT[self as usize].fetch_add(count as u64, Relaxed);
        Reservation {
            lane: self,
            count: count as u64,
        }
    }

    pub fn count(self) -> u64 {
        IN_FLIGHT[self as usize].load(Relaxed)
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        IN_FLIGHT[self.lane as usize].fetch_sub(self.count, Relaxed);
    }
}

pub fn safety_net_run() {
    SAFETY_NET_RUNS.fetch_add(1, Relaxed);
}

/// Counts one memory committed stating an offered cell's value outside it.
pub fn uncited_restatement(outcome: UncitedRestatement) {
    UNCITED_RESTATEMENTS[outcome as usize].fetch_add(1, Relaxed);
}

/// Memories committed stating an offered cell's value outside it, so far.
#[must_use]
pub fn uncited_restatements(outcome: UncitedRestatement) -> u64 {
    UNCITED_RESTATEMENTS[outcome as usize].load(Relaxed)
}

/// Counts one memory composed again for a misfiled action object.
pub fn misfiled_object(outcome: MisfiledObject) {
    MISFILED_OBJECTS[outcome as usize].fetch_add(1, Relaxed);
}

/// Memories composed again for a misfiled action object, so far.
#[must_use]
pub fn misfiled_objects(outcome: MisfiledObject) -> u64 {
    MISFILED_OBJECTS[outcome as usize].load(Relaxed)
}

/// Counts one binding Brain corrected before filing.
pub fn binding_repair(repair: BindingRepair) {
    BINDING_REPAIRS[repair as usize].fetch_add(1, Relaxed);
}

/// Bindings corrected before filing, so far.
#[must_use]
pub fn binding_repairs(repair: BindingRepair) -> u64 {
    BINDING_REPAIRS[repair as usize].load(Relaxed)
}

/// Counts `count` facts of a committed memory that `check` kept from filing
/// a claim.
pub fn claims_refused(check: ClaimRefusal, count: u32) {
    CLAIMS_REFUSED[check as usize].fetch_add(u64::from(count), Relaxed);
}

/// Facts `check` kept from filing a claim, so far.
#[must_use]
pub fn claims_refused_total(check: ClaimRefusal) -> u64 {
    CLAIMS_REFUSED[check as usize].load(Relaxed)
}

/// Counts `count` unresolved pro-form roles that met `outcome`.
pub fn unresolved_pro_forms_add(outcome: UnresolvedProForm, count: u64) {
    UNRESOLVED_PRO_FORMS[outcome as usize].fetch_add(count, Relaxed);
}

/// Unresolved pro-form roles that met `outcome`, so far.
#[must_use]
pub fn unresolved_pro_forms(outcome: UnresolvedProForm) -> u64 {
    UNRESOLVED_PRO_FORMS[outcome as usize].load(Relaxed)
}

/// Counts one known-entity citation with `outcome`.
pub fn known_entity_citation(outcome: KnownEntityCitation) {
    KNOWN_ENTITY_CITATIONS[outcome as usize].fetch_add(1, Relaxed);
}

/// Known-entity citations with `outcome`, so far.
#[must_use]
pub fn known_entity_citations(outcome: KnownEntityCitation) -> u64 {
    KNOWN_ENTITY_CITATIONS[outcome as usize].load(Relaxed)
}

/// An identity resolution that did not name its entity by the entity's own
/// name alone. Each one reads index state that a memory committed before it
/// may still change: the entity it binds depends on which memories already
/// committed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IdentityPath {
    /// A vacant name matched as a part of the names of existing entities of
    /// its kind ("Jordan" for "Jordan Lee").
    PartialName,
    /// A vacant name looked up as a part of existing names of its kind and
    /// matched none, so a new entity was staged.
    PartialNameMiss,
    /// A name held as another entity's alias, or merged into its survivor.
    Alias,
    /// A name several live entities hold, none alone of the mention's kind,
    /// or a name held by a removed entity or by more entities than a merge
    /// gathers, so it bound none.
    Ambiguous,
    /// A name several live entities hold, bound to the one of the mention's
    /// kind; or a declared individual resolved by, or kept apart under, its
    /// spelling qualified by its declared kind.
    KindQualified,
    /// An existing entity with no kind takes its kind from this memory.
    KindSettle,
}

impl IdentityPath {
    pub const ALL: [Self; 6] = [
        Self::PartialName,
        Self::PartialNameMiss,
        Self::Alias,
        Self::Ambiguous,
        Self::KindQualified,
        Self::KindSettle,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::PartialName => "partial_name",
            Self::PartialNameMiss => "partial_name_miss",
            Self::Alias => "alias",
            Self::Ambiguous => "ambiguous",
            Self::KindQualified => "kind_qualified",
            Self::KindSettle => "kind_settle",
        }
    }

    /// Whether the path decided which entity a name binds. A miss decided
    /// nothing: the name staged a new entity exactly as an unmatched name
    /// does, though the lookup read the words of existing names.
    #[must_use]
    pub const fn decides_identity(self) -> bool {
        !matches!(self, Self::PartialNameMiss)
    }
}

/// Upper bounds of the non-exact resolutions-per-result buckets; the final
/// slot counts results above the last bound.
pub const IDENTITY_PATH_BUCKETS: [u32; 6] = [0, 1, 2, 4, 8, 16];
const IDENTITY_PATH_SLOTS: usize = IDENTITY_PATH_BUCKETS.len() + 1;

static IDENTITY_RESULTS: AtomicU64 = AtomicU64::new(0);
static IDENTITY_PATH_RESULTS: [AtomicU64; IdentityPath::ALL.len()] =
    [const { AtomicU64::new(0) }; IdentityPath::ALL.len()];
static IDENTITY_ORDER_SENSITIVE_RESULTS: AtomicU64 = AtomicU64::new(0);
static IDENTITY_NON_EXACT_BINS: [AtomicU64; IDENTITY_PATH_SLOTS] =
    [const { AtomicU64::new(0) }; IDENTITY_PATH_SLOTS];
static IDENTITY_NON_EXACT_SUM: AtomicU64 = AtomicU64::new(0);

/// The identity paths one prepared result took, each counted per
/// resolution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct IdentityPaths([u32; IdentityPath::ALL.len()]);

impl IdentityPaths {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Counts one resolution that took `path`.
    pub fn note(&mut self, path: IdentityPath) {
        let count = &mut self.0[path as usize];
        *count = count.saturating_add(1);
    }

    /// Resolutions that took `path`.
    #[must_use]
    pub fn count(&self, path: IdentityPath) -> u32 {
        self.0[path as usize]
    }

    /// Resolutions whose path decided which entity a name binds.
    #[must_use]
    pub fn non_exact(&self) -> u32 {
        IdentityPath::ALL
            .into_iter()
            .filter(|path| path.decides_identity())
            .fold(0u32, |sum, path| sum.saturating_add(self.count(path)))
    }

    /// Whether any resolution took a path other than the exact name.
    #[must_use]
    pub fn order_sensitive(&self) -> bool {
        self.0.iter().any(|&count| count > 0)
    }

    /// Adds this prepared result to the process's identity-path counters.
    pub fn record(&self) {
        IDENTITY_RESULTS.fetch_add(1, Relaxed);
        for path in IdentityPath::ALL {
            if self.count(path) > 0 {
                IDENTITY_PATH_RESULTS[path as usize].fetch_add(1, Relaxed);
            }
        }
        if self.order_sensitive() {
            IDENTITY_ORDER_SENSITIVE_RESULTS.fetch_add(1, Relaxed);
        }
        let non_exact = self.non_exact();
        IDENTITY_NON_EXACT_SUM.fetch_add(u64::from(non_exact), Relaxed);
        let slot = IDENTITY_PATH_BUCKETS.partition_point(|&bound| bound < non_exact);
        IDENTITY_NON_EXACT_BINS[slot].fetch_add(1, Relaxed);
    }
}

/// Prepared results counted so far.
#[must_use]
pub fn identity_results() -> u64 {
    IDENTITY_RESULTS.load(Relaxed)
}

/// Prepared results with at least one resolution that took `path`, so far.
#[must_use]
pub fn identity_path_results(path: IdentityPath) -> u64 {
    IDENTITY_PATH_RESULTS[path as usize].load(Relaxed)
}

/// Prepared results with any resolution other than the exact name, misses
/// included, so far.
#[must_use]
pub fn identity_order_sensitive_results() -> u64 {
    IDENTITY_ORDER_SENSITIVE_RESULTS.load(Relaxed)
}

/// Bucket counts of non-exact resolutions per prepared result (bounds
/// [`IDENTITY_PATH_BUCKETS`], then the overflow slot) and their sum.
#[must_use]
pub fn identity_non_exact_histogram() -> ([u64; IDENTITY_PATH_SLOTS], u64) {
    (
        std::array::from_fn(|slot| IDENTITY_NON_EXACT_BINS[slot].load(Relaxed)),
        IDENTITY_NON_EXACT_SUM.load(Relaxed),
    )
}

pub fn provider_throttle() {
    PROVIDER_THROTTLES.fetch_add(1, Relaxed);
}

pub fn counters() -> (u64, u64) {
    (
        SAFETY_NET_RUNS.load(Relaxed),
        PROVIDER_THROTTLES.load(Relaxed),
    )
}

#[derive(Clone, Copy)]
pub struct Sample {
    pub elapsed: Duration,
    pub outcome: Outcome,
}

impl Sample {
    const SKIPPED: Self = Self {
        elapsed: Duration::ZERO,
        outcome: Outcome::Skipped,
    };
}

/// One observation per stage and derivation. Windowed work contributes to
/// the same sample and carries the highest severity reached in that stage.
pub struct Attempt {
    samples: [Cell<Sample>; Stage::ALL.len()],
}

impl Attempt {
    pub fn new() -> Self {
        Self {
            samples: std::array::from_fn(|_| Cell::new(Sample::SKIPPED)),
        }
    }

    pub fn add(&self, stage: Stage, elapsed: Duration, outcome: Outcome) {
        let cell = &self.samples[stage as usize];
        let sample = cell.get();
        cell.set(Sample {
            elapsed: sample.elapsed.saturating_add(elapsed),
            outcome: sample.outcome.max(outcome),
        });
    }

    pub fn start(&self, stage: Stage) -> Timer<'_> {
        Timer {
            attempt: Some(self),
            stage,
            started: Instant::now(),
        }
    }

    pub fn sample(&self, stage: Stage) -> Sample {
        self.samples[stage as usize].get()
    }
}

impl Default for Attempt {
    fn default() -> Self {
        Self::new()
    }
}

/// A dropped future contributes a cancelled sample for the work it started.
pub struct Timer<'a> {
    attempt: Option<&'a Attempt>,
    stage: Stage,
    started: Instant,
}

impl Timer<'_> {
    pub fn finish(self, outcome: Outcome) {
        self.finish_excluding(outcome, Duration::ZERO);
    }

    pub fn finish_excluding(mut self, outcome: Outcome, excluded: Duration) {
        if let Some(attempt) = self.attempt.take() {
            attempt.add(
                self.stage,
                self.started.elapsed().saturating_sub(excluded),
                outcome,
            );
        }
    }
}

impl Drop for Timer<'_> {
    fn drop(&mut self) {
        if let Some(attempt) = self.attempt.take() {
            attempt.add(self.stage, self.started.elapsed(), Outcome::Cancelled);
        }
    }
}

/// Per-cycle bucket counts are local to one extractor and include every
/// observed outcome except stages that did not run. Each stage also counts
/// its samples by outcome, skipped ones included.
pub struct Cycle {
    bins: [[Cell<u32>; BUCKETS]; Stage::ALL.len()],
    outcomes: [[Cell<u32>; Outcome::ALL.len()]; Stage::ALL.len()],
}

impl Cycle {
    pub fn new() -> Self {
        Self {
            bins: std::array::from_fn(|_| std::array::from_fn(|_| Cell::default())),
            outcomes: std::array::from_fn(|_| std::array::from_fn(|_| Cell::default())),
        }
    }

    pub fn record(&self, stage: Stage, sample: Sample) {
        record(stage, sample.outcome, sample.elapsed);
        self.add(stage, sample);
    }

    pub fn add(&self, stage: Stage, sample: Sample) {
        let count = &self.outcomes[stage as usize][sample.outcome as usize];
        count.set(count.get().saturating_add(1));
        if sample.outcome != Outcome::Skipped {
            let cell = &self.bins[stage as usize][bucket(sample.elapsed)];
            cell.set(cell.get() + 1);
        }
    }

    /// Samples of `stage` this cycle observed with `outcome`.
    pub fn count(&self, stage: Stage, outcome: Outcome) -> u32 {
        self.outcomes[stage as usize][outcome as usize].get()
    }

    pub fn percentile(&self, stage: Stage, pct: u32) -> Option<u64> {
        let bins = &self.bins[stage as usize];
        let rank = u64::from(bins.iter().map(Cell::get).sum::<u32>())
            .saturating_mul(u64::from(pct))
            .div_ceil(100);
        if rank == 0 {
            return None;
        }
        let mut seen = 0;
        bins.iter()
            .position(|n| {
                seen += u64::from(n.get());
                seen >= rank
            })
            .map(|i| BUCKETS_MS.get(i).copied().unwrap_or(300_001))
    }
}

impl Default for Cycle {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn derivation_stages_flush_one_sample_each_including_failed_and_cancelled_work() {
        let timing = Attempt::new();
        timing.add(Stage::Compose, Duration::from_millis(3), Outcome::Success);
        timing.add(Stage::Compose, Duration::from_millis(7), Outcome::Failed);
        drop(timing.start(Stage::Detect));
        let cycle = Cycle::new();
        for stage in Stage::ALL {
            cycle.record(stage, timing.sample(stage));
        }
        assert_eq!(
            timing.sample(Stage::Compose).elapsed,
            Duration::from_millis(10)
        );
        assert_eq!(timing.sample(Stage::Compose).outcome, Outcome::Failed);
        assert_eq!(timing.sample(Stage::Detect).outcome, Outcome::Cancelled);
        assert_eq!(timing.sample(Stage::Ground).outcome, Outcome::Skipped);
        assert_eq!(cycle.count(Stage::Compose, Outcome::Failed), 1);
        assert_eq!(cycle.count(Stage::Detect, Outcome::Cancelled), 1);
        assert_eq!(cycle.count(Stage::Detect, Outcome::Deadline), 0);
        assert_eq!(cycle.count(Stage::Ground, Outcome::Skipped), 1);
        for stage in Stage::ALL {
            let count: u64 = Outcome::ALL
                .into_iter()
                .map(|result| histogram(stage, result).0.iter().sum::<u64>())
                .sum();
            assert_eq!(count, 1, "{}", stage.label());
        }
    }

    #[test]
    fn a_partial_name_miss_reads_words_but_decides_no_identity() {
        let mut paths = IdentityPaths::new();
        assert!(!paths.order_sensitive());
        paths.note(IdentityPath::PartialNameMiss);
        assert!(paths.order_sensitive());
        assert_eq!(paths.non_exact(), 0);
        paths.note(IdentityPath::PartialName);
        paths.note(IdentityPath::KindSettle);
        assert_eq!(paths.non_exact(), 2);
        assert_eq!(paths.count(IdentityPath::PartialNameMiss), 1);
    }

    #[test]
    fn a_record_collects_only_the_commit_stages_timed_inside_it() {
        let spin = || {
            let started = Instant::now();
            while started.elapsed() < Duration::from_micros(20) {}
        };
        commit_stage(CommitStage::Seal, spin);
        let mut timings = CommitTimings::new();
        timings.add(CommitStage::LaneWait, Duration::from_millis(1));
        timings.collect(|| {
            commit_stage(CommitStage::MemberApply, || {
                commit_stage(CommitStage::StatementIndexing, spin);
            });
            without_commit_stages(|| commit_stage(CommitStage::RedbCommit, spin));
            commit_stage(CommitStage::StatementIndexing, spin);
        });
        commit_stage(CommitStage::Hype, spin);

        assert_eq!(
            timings.get(CommitStage::LaneWait),
            Some(Duration::from_millis(1))
        );
        let member = timings.get(CommitStage::MemberApply).unwrap();
        let indexing = timings.get(CommitStage::StatementIndexing).unwrap();
        assert!(indexing >= Duration::from_micros(40), "two timings add up");
        assert!(member >= Duration::from_micros(20));
        for untimed in [
            CommitStage::Seal,
            CommitStage::RedbCommit,
            CommitStage::Hype,
            CommitStage::Wal,
        ] {
            assert_eq!(timings.get(untimed), None, "{}", untimed.label());
        }

        let members = commit_members();
        let (before, _) = commit_histogram(CommitStage::StatementIndexing);
        timings.record(3);
        let (after, sum) = commit_histogram(CommitStage::StatementIndexing);
        assert!(commit_members() >= members + 3);
        assert!(after.iter().sum::<u64>() > before.iter().sum::<u64>());
        assert!(sum > 0.0);
    }

    #[test]
    fn a_collection_unwound_by_a_panic_leaves_the_thread_untimed() {
        let mut timings = CommitTimings::new();
        let unwound = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            timings.collect(|| panic!("work unwinds"));
        }));
        assert!(unwound.is_err());
        assert!(COMMIT.with_borrow(Option::is_none));
        for (i, stage) in CommitStage::ALL.into_iter().enumerate() {
            assert_eq!(stage as usize, i);
            assert!(CommitStage::ALL[..i]
                .iter()
                .all(|other| other.label() != stage.label()));
        }
    }

    #[test]
    fn reference_counters_advance_per_outcome_and_label_each_outcome_once() {
        for (i, outcome) in UnresolvedProForm::ALL.into_iter().enumerate() {
            assert_eq!(outcome as usize, i);
            assert!(UnresolvedProForm::ALL[..i]
                .iter()
                .all(|other| other.label() != outcome.label()));
            let before = unresolved_pro_forms(outcome);
            unresolved_pro_forms_add(outcome, 2);
            unresolved_pro_forms_add(outcome, 0);
            assert!(unresolved_pro_forms(outcome) >= before + 2);
        }
        for (i, outcome) in KnownEntityCitation::ALL.into_iter().enumerate() {
            assert_eq!(outcome as usize, i);
            assert!(KnownEntityCitation::ALL[..i]
                .iter()
                .all(|other| other.label() != outcome.label()));
            let before = known_entity_citations(outcome);
            known_entity_citation(outcome);
            assert!(known_entity_citations(outcome) > before);
        }
    }

    #[test]
    fn buckets_cover_one_millisecond_to_five_minutes_and_labels_are_finite() {
        assert_eq!(bucket(Duration::from_millis(1)), 0);
        assert_eq!(bucket(Duration::from_secs(300)), BUCKETS_MS.len() - 1);
        assert_eq!(bucket(Duration::from_secs(301)), BUCKETS_MS.len());
        assert!(BUCKETS_MS.windows(2).all(|bounds| bounds[0] < bounds[1]));
        for (i, stage) in Stage::ALL.into_iter().enumerate() {
            assert_eq!(stage as usize, i);
            assert!(Stage::ALL[..i]
                .iter()
                .all(|other| other.label() != stage.label()));
        }
        for (i, outcome) in Outcome::ALL.into_iter().enumerate() {
            assert_eq!(outcome as usize, i);
            assert!(Outcome::ALL[..i]
                .iter()
                .all(|other| other.label() != outcome.label()));
        }
    }
}
