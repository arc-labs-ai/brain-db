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
static BINDING_REPAIRS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static CLAIMS_UNBOUND: AtomicU64 = AtomicU64::new(0);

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
    /// A role's or holder's words are a person-deictic form ("I", "your")
    /// whose person the composer's reference label contradicts; the words
    /// decide who they refer to.
    DeixisLabelOverruled,
    /// A holding whose holder is recorded as a non-agent kind (a thing, a
    /// place) and whose held referent is an agent ("Writing holds Joanna")
    /// is not filed.
    HoldingDroppedNonAgentHolder,
}

impl BindingRepair {
    pub const ALL: [Self; 2] = [
        Self::DeixisLabelOverruled,
        Self::HoldingDroppedNonAgentHolder,
    ];

    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::DeixisLabelOverruled => "deixis_label_overruled",
            Self::HoldingDroppedNonAgentHolder => "holding_dropped_non_agent_holder",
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

/// Counts `count` asserted facts a committed memory filed no claim for
/// because no entity subject is bound.
pub fn claims_unbound(count: u32) {
    CLAIMS_UNBOUND.fetch_add(u64::from(count), Relaxed);
}

/// Asserted facts filed with no claim for want of a bound subject, so far.
#[must_use]
pub fn claims_unbound_total() -> u64 {
    CLAIMS_UNBOUND.load(Relaxed)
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
/// observed outcome except stages that did not run.
pub struct Cycle {
    bins: [[Cell<u32>; BUCKETS]; Stage::ALL.len()],
}

impl Cycle {
    pub fn new() -> Self {
        Self {
            bins: std::array::from_fn(|_| std::array::from_fn(|_| Cell::default())),
        }
    }

    pub fn record(&self, stage: Stage, sample: Sample) {
        record(stage, sample.outcome, sample.elapsed);
        self.add(stage, sample);
    }

    pub fn add(&self, stage: Stage, sample: Sample) {
        if sample.outcome != Outcome::Skipped {
            let cell = &self.bins[stage as usize][bucket(sample.elapsed)];
            cell.set(cell.get() + 1);
        }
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
        for stage in Stage::ALL {
            let count: u64 = Outcome::ALL
                .into_iter()
                .map(|result| histogram(stage, result).0.iter().sum::<u64>())
                .sum();
            assert_eq!(count, 1, "{}", stage.label());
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
