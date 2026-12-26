//! The space registry's counters and lane timings for one shard, and the
//! values that render them: one summary log line, and one scrape sample.
//!
//! Every counter and histogram is a fixed set of atomics carrying no
//! per-space label, so recording one costs no allocation. A
//! [`RegistryReport`] joins the counters with a census of the slots taken at
//! the same moment; its `log` method alone decides the level and the fields
//! of the registry's summary line. A [`RegistrySample`] adds the timing
//! histograms for the `/metrics` scrape.

use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use brain_ops::metrics::DEFAULT_CYCLE_BUCKETS_SECONDS;
use brain_ops::{BackpressureCause, WorkerHistogram, WorkerHistogramSnapshot};
use brain_planner::executor::VectorFootprint;

use super::slot::SlotPhase;
use super::write_lane::{JobClass, LaneLoad};

/// Bucket bounds, in seconds, of a lane's wait, service and WAL append
/// times: 100 µs to 5 s, the lane's longest wait.
pub const LANE_BUCKETS_SECONDS: &[f64] = &[
    0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0,
];

/// Every backpressure cause, in the order the scrape renders them.
const BACKPRESSURE_CAUSES: [BackpressureCause; 5] = [
    BackpressureCause::QueueFull,
    BackpressureCause::QueueDeadline,
    BackpressureCause::ResidencyFull,
    BackpressureCause::Busy,
    BackpressureCause::ProcessingLag,
];

/// How a SPACE_DELETE's retirement of its slot ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RetireOutcome {
    /// The generation was erased and the slot left the registry.
    Retired,
    /// The delete never became durable; the slot serves again.
    Aborted,
    /// The erase stopped part way; the slot waits for replay at restart.
    Faulted,
}

impl RetireOutcome {
    const ALL: [Self; 3] = [Self::Retired, Self::Aborted, Self::Faulted];

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Retired => "retired",
            Self::Aborted => "aborted",
            Self::Faulted => "faulted",
        }
    }

    fn index(self) -> usize {
        match self {
            Self::Retired => 0,
            Self::Aborted => 1,
            Self::Faulted => 2,
        }
    }
}

/// Whether an acquired read used a resident generation or had to open or wait for one.
#[derive(Clone, Copy)]
pub enum ReadAcquisition {
    Warm,
    Reopened,
}

/// One shard's registry counters and timings. Every count only grows.
#[derive(Debug)]
pub struct RegistryMetrics {
    cold_opens: AtomicU64,
    cold_open: WorkerHistogram,
    eviction_skipped_busy: AtomicU64,
    reads: AtomicU64,
    read_reopens: AtomicU64,
    replay_retired_skipped: AtomicU64,
    evictions: AtomicU64,
    slot_faults: AtomicU64,
    retirements: [AtomicU64; 3],
    /// By [`JobClass::ALL`], then [`BACKPRESSURE_CAUSES`].
    backpressure: [[AtomicU64; 5]; 2],
    write_jobs: AtomicU64,
    write_wait_us: AtomicU64,
    write_service_us: AtomicU64,
    /// From a job's admission to its start on the lane.
    write_wait: WorkerHistogram,
    /// From a job's start to its answer.
    write_service: WorkerHistogram,
    /// One WAL append, fsync included.
    write_append: WorkerHistogram,
    /// From a SPACE_DELETE's durable record to its slot leaving the registry.
    retire: WorkerHistogram,
}

impl Default for RegistryMetrics {
    fn default() -> Self {
        Self {
            cold_opens: AtomicU64::new(0),
            cold_open: WorkerHistogram::new(DEFAULT_CYCLE_BUCKETS_SECONDS),
            eviction_skipped_busy: AtomicU64::new(0),
            reads: AtomicU64::new(0),
            read_reopens: AtomicU64::new(0),
            replay_retired_skipped: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            slot_faults: AtomicU64::new(0),
            retirements: Default::default(),
            backpressure: Default::default(),
            write_jobs: AtomicU64::new(0),
            write_wait_us: AtomicU64::new(0),
            write_service_us: AtomicU64::new(0),
            write_wait: WorkerHistogram::new(LANE_BUCKETS_SECONDS),
            write_service: WorkerHistogram::new(LANE_BUCKETS_SECONDS),
            write_append: WorkerHistogram::new(LANE_BUCKETS_SECONDS),
            retire: WorkerHistogram::new(DEFAULT_CYCLE_BUCKETS_SECONDS),
        }
    }
}

impl RegistryMetrics {
    pub fn cold_open(&self) {
        self.cold_opens.fetch_add(1, Ordering::Relaxed);
    }

    pub fn observe_cold_open(&self, elapsed: Duration) {
        self.cold_open.observe(elapsed.as_secs_f64());
    }

    pub fn eviction_skipped_busy(&self, count: u64) {
        self.eviction_skipped_busy
            .fetch_add(count, Ordering::Relaxed);
    }

    pub fn record_replay_retired_skipped(&self, count: u64) {
        self.replay_retired_skipped
            .fetch_add(count, Ordering::Relaxed);
    }

    pub fn read_acquired(&self, acquisition: ReadAcquisition) {
        self.reads.fetch_add(1, Ordering::Relaxed);
        if matches!(acquisition, ReadAcquisition::Reopened) {
            self.read_reopens.fetch_add(1, Ordering::Relaxed);
        }
    }

    pub fn eviction(&self) {
        self.evictions.fetch_add(1, Ordering::Relaxed);
    }

    pub fn slot_fault(&self) {
        self.slot_faults.fetch_add(1, Ordering::Relaxed);
    }

    /// A retirement ended with `outcome`; a retired slot also records how
    /// long it took from its delete's durable record.
    pub fn retirement(&self, outcome: RetireOutcome, took: Option<Duration>) {
        self.retirements[outcome.index()].fetch_add(1, Ordering::Relaxed);
        if let Some(took) = took {
            self.retire.observe(took.as_secs_f64());
        }
    }

    /// One refusal of a `class` job, answered to its caller with `cause`.
    pub fn backpressure(&self, class: JobClass, cause: BackpressureCause) {
        self.backpressure_counter(class, cause)
            .fetch_add(1, Ordering::Relaxed);
    }

    /// One lane job answered after waiting `wait` in the queue and running
    /// for `service`.
    pub fn write_served(&self, wait: Duration, service: Duration) {
        self.write_jobs.fetch_add(1, Ordering::Relaxed);
        self.write_wait_us
            .fetch_add(micros(wait), Ordering::Relaxed);
        self.write_service_us
            .fetch_add(micros(service), Ordering::Relaxed);
        self.write_wait.observe(wait.as_secs_f64());
        self.write_service.observe(service.as_secs_f64());
    }

    /// One WAL append on a lane, fsync included.
    pub fn write_appended(&self, append: Duration) {
        self.write_append.observe(append.as_secs_f64());
    }

    #[cfg(test)]
    pub fn backpressure_count(&self, class: JobClass, cause: BackpressureCause) -> u64 {
        self.backpressure_counter(class, cause)
            .load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn write_jobs(&self) -> u64 {
        self.write_jobs.load(Ordering::Relaxed)
    }

    #[cfg(test)]
    pub fn write_appends(&self) -> u64 {
        self.write_append.snapshot().count
    }

    /// The counters as they stand, joined with `census`.
    pub fn report(&self, census: SlotCensus) -> RegistryReport {
        RegistryReport {
            census,
            cold_opens: self.cold_opens.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            slot_faults: self.slot_faults.load(Ordering::Relaxed),
            retirements: self.retirements_by_outcome(),
            backpressure: self.backpressure_by_cause(),
            write_jobs: self.write_jobs.load(Ordering::Relaxed),
            write_wait_us: self.write_wait_us.load(Ordering::Relaxed),
            write_service_us: self.write_service_us.load(Ordering::Relaxed),
        }
    }

    /// The counters and timings as they stand, joined with `census`.
    pub fn sample(&self, census: SlotCensus) -> RegistrySample {
        RegistrySample {
            report: self.report(census),
            cold_open: self.cold_open.snapshot(),
            eviction_skipped_busy: self.eviction_skipped_busy.load(Ordering::Relaxed),
            reads: self.reads.load(Ordering::Relaxed),
            read_reopens: self.read_reopens.load(Ordering::Relaxed),
            replay_retired_skipped: self.replay_retired_skipped.load(Ordering::Relaxed),
            write_wait: self.write_wait.snapshot(),
            write_service: self.write_service.snapshot(),
            write_append: self.write_append.snapshot(),
            retire: self.retire.snapshot(),
            lexical_changes_abandoned: 0,
        }
    }

    fn retirements_by_outcome(&self) -> [u64; 3] {
        RetireOutcome::ALL.map(|outcome| self.retirements[outcome.index()].load(Ordering::Relaxed))
    }

    fn backpressure_by_cause(&self) -> [[u64; 5]; 2] {
        JobClass::ALL.map(|class| {
            BACKPRESSURE_CAUSES.map(|cause| {
                self.backpressure_counter(class, cause)
                    .load(Ordering::Relaxed)
            })
        })
    }

    fn backpressure_counter(&self, class: JobClass, cause: BackpressureCause) -> &AtomicU64 {
        let class = match class {
            JobClass::Foreground => 0,
            JobClass::Background => 1,
        };
        let index = match cause {
            BackpressureCause::QueueFull => 0,
            BackpressureCause::QueueDeadline => 1,
            BackpressureCause::ResidencyFull => 2,
            BackpressureCause::Busy => 3,
            BackpressureCause::ProcessingLag => 4,
        };
        &self.backpressure[class][index]
    }
}

fn micros(duration: Duration) -> u64 {
    u64::try_from(duration.as_micros()).unwrap_or(u64::MAX)
}

/// The registry's slots by state, with their lanes' load and the bytes the
/// residency ledger holds for them, taken at one moment.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SlotCensus {
    cold: u64,
    opening: u64,
    ready: u64,
    faulted: u64,
    repair_faulted: u64,
    closing: u64,
    retiring: u64,
    max_lane_depth: u64,
    max_service_ewma_us: u64,
    max_append_ewma_us: u64,
    reserved_bytes: u64,
    footprint: SpaceFootprint,
}

impl SlotCensus {
    /// Count one slot in `phase` whose lane shows `lane`.
    pub fn count(&mut self, phase: SlotPhase, lane: LaneLoad) {
        let bucket = match phase {
            SlotPhase::Cold => &mut self.cold,
            SlotPhase::Opening => &mut self.opening,
            SlotPhase::Ready => &mut self.ready,
            SlotPhase::Faulted => &mut self.faulted,
            SlotPhase::RepairFaulted => &mut self.repair_faulted,
            SlotPhase::Closing => &mut self.closing,
            SlotPhase::Retiring => &mut self.retiring,
        };
        *bucket += 1;
        let queued = u64::try_from(lane.queued).unwrap_or(u64::MAX);
        self.max_lane_depth = self.max_lane_depth.max(queued);
        self.max_service_ewma_us = self.max_service_ewma_us.max(lane.service_ewma_us);
        self.max_append_ewma_us = self.max_append_ewma_us.max(lane.append_ewma_us);
    }

    /// Spaces answered from a repair-fault record instead of a slot.
    pub fn repair_records(&mut self, count: u64) {
        self.repair_faulted = self.repair_faulted.saturating_add(count);
    }

    /// Bytes the residency ledger holds for resident and draining slots.
    pub fn reserve(&mut self, bytes: u64) {
        self.reserved_bytes = self.reserved_bytes.saturating_add(bytes);
    }

    /// Add what one resident space's published structures hold.
    pub fn resident(&mut self, footprint: SpaceFootprint) {
        self.footprint.add(footprint);
    }

    /// Slots that refuse every operation until the shard restarts.
    pub fn faulted(&self) -> u64 {
        self.faulted + self.repair_faulted
    }

    /// Slots by state, each with its scrape label.
    fn by_state(&self) -> [(&'static str, u64); 7] {
        [
            ("cold", self.cold),
            ("opening", self.opening),
            ("ready", self.ready),
            ("faulted", self.faulted),
            ("repair_faulted", self.repair_faulted),
            ("closing", self.closing),
            ("retiring", self.retiring),
        ]
    }
}

/// What the published structures of resident spaces hold in memory: one
/// space's, or the sum over a shard's resident spaces. Read from each
/// structure's length and reserved capacity, never by visiting rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SpaceFootprint {
    memories: u64,
    unmeasured_spaces: u64,
    /// By [`SpaceFootprint::STRUCTURES`].
    bytes: [u64; 5],
}

impl SpaceFootprint {
    /// Each measured structure's `structure` label: the warm memory, entity,
    /// statement and answered-question vector sets, and the memory ANN index.
    const STRUCTURES: [&'static str; 5] = [
        "memory_vectors",
        "entity_vectors",
        "statement_vectors",
        "hype_vectors",
        "memory_ann",
    ];

    /// One space's footprint from its warm vector sets. A space whose memory
    /// index holds no exact count adds no memories and counts as unmeasured.
    pub fn of(vectors: VectorFootprint) -> Self {
        let wide = |value: usize| u64::try_from(value).unwrap_or(u64::MAX);
        Self {
            memories: vectors.memories().map_or(0, wide),
            unmeasured_spaces: u64::from(vectors.memories().is_none()),
            bytes: [
                wide(vectors.memory_bytes()),
                wide(vectors.entity_bytes()),
                wide(vectors.statement_bytes()),
                wide(vectors.hype_bytes()),
                wide(vectors.memory_ann_bytes()),
            ],
        }
    }

    fn add(&mut self, other: Self) {
        self.memories = self.memories.saturating_add(other.memories);
        self.unmeasured_spaces = self
            .unmeasured_spaces
            .saturating_add(other.unmeasured_spaces);
        for (sum, bytes) in self.bytes.iter_mut().zip(other.bytes) {
            *sum = sum.saturating_add(bytes);
        }
    }

    /// Active memories held by warm memory indexes.
    pub fn memories(&self) -> u64 {
        self.memories
    }

    /// Resident spaces whose memory index is cold, warming or over capacity,
    /// so that their memories are not in [`Self::memories`].
    pub fn unmeasured_spaces(&self) -> u64 {
        self.unmeasured_spaces
    }

    /// Heap bytes by structure, each with its `structure` label.
    pub fn bytes(&self) -> [(&'static str, u64); 5] {
        [0, 1, 2, 3, 4].map(|index| (Self::STRUCTURES[index], self.bytes[index]))
    }

    /// Heap bytes of every structure.
    pub fn total_bytes(&self) -> u64 {
        self.bytes
            .iter()
            .fold(0, |sum, bytes| sum.saturating_add(*bytes))
    }
}

/// One shard's registry as the `/metrics` scrape renders it. The only labels
/// any of its values carries are a slot state, a backpressure class and
/// cause, or a retire outcome; never a space.
#[derive(Clone, Debug)]
pub struct RegistrySample {
    report: RegistryReport,
    cold_open: WorkerHistogramSnapshot,
    eviction_skipped_busy: u64,
    reads: u64,
    read_reopens: u64,
    replay_retired_skipped: u64,
    /// Lexical changes abandoned after their last attempt; the space
    /// operations that own them set it.
    lexical_changes_abandoned: u64,
    write_wait: WorkerHistogramSnapshot,
    write_service: WorkerHistogramSnapshot,
    write_append: WorkerHistogramSnapshot,
    retire: WorkerHistogramSnapshot,
}

impl RegistrySample {
    /// An empty registry's sample after `foreground` client refusals and
    /// `background` derived-work refusals, each by its cause.
    #[cfg(test)]
    pub fn with_refusals(
        foreground: &[BackpressureCause],
        background: &[BackpressureCause],
    ) -> Self {
        let metrics = RegistryMetrics::default();
        for (class, causes) in [
            (JobClass::Foreground, foreground),
            (JobClass::Background, background),
        ] {
            for &cause in causes {
                metrics.backpressure(class, cause);
            }
        }
        metrics.sample(SlotCensus::default())
    }

    /// Slots by state, each with its `state` label.
    pub fn slots(&self) -> [(&'static str, u64); 7] {
        self.report.census.by_state()
    }

    /// Bytes the residency ledger holds for resident and draining slots.
    pub fn reserved_bytes(&self) -> u64 {
        self.report.census.reserved_bytes
    }

    /// What the shard's resident spaces hold in memory.
    pub fn footprint(&self) -> SpaceFootprint {
        self.report.census.footprint
    }

    /// The deepest write lane's admitted, unanswered jobs.
    pub fn max_lane_depth(&self) -> u64 {
        self.report.census.max_lane_depth
    }

    pub fn cold_opens(&self) -> u64 {
        self.report.cold_opens
    }

    pub fn cold_open(&self) -> &WorkerHistogramSnapshot {
        &self.cold_open
    }

    pub fn eviction_skipped_busy(&self) -> u64 {
        self.eviction_skipped_busy
    }

    /// The sample with `count` lexical changes abandoned after their last
    /// attempt.
    #[must_use]
    pub fn with_lexical_changes_abandoned(mut self, count: u64) -> Self {
        self.lexical_changes_abandoned = count;
        self
    }

    pub fn lexical_changes_abandoned(&self) -> u64 {
        self.lexical_changes_abandoned
    }

    /// Lane jobs served.
    pub fn write_jobs(&self) -> u64 {
        self.report.write_jobs
    }

    pub fn reads(&self) -> u64 {
        self.reads
    }

    pub fn read_reopens(&self) -> u64 {
        self.read_reopens
    }

    pub fn replay_retired_skipped(&self) -> u64 {
        self.replay_retired_skipped
    }

    pub fn evictions(&self) -> u64 {
        self.report.evictions
    }

    pub fn slot_faults(&self) -> u64 {
        self.report.slot_faults
    }

    /// Refused admissions by class and cause, each with its `class` and
    /// `cause` labels.
    pub fn backpressure(&self) -> [[(&'static str, &'static str, u64); 5]; 2] {
        let counts = self.report.backpressure;
        [0, 1].map(|class| {
            [0, 1, 2, 3, 4].map(|cause| {
                (
                    JobClass::ALL[class].as_str(),
                    BACKPRESSURE_CAUSES[cause].as_str(),
                    counts[class][cause],
                )
            })
        })
    }

    /// Ended retirements by outcome, each with its `outcome` label.
    pub fn retirements(&self) -> [(&'static str, u64); 3] {
        let counts = self.report.retirements;
        [0, 1, 2].map(|index| (RetireOutcome::ALL[index].as_str(), counts[index]))
    }

    pub fn write_wait(&self) -> &WorkerHistogramSnapshot {
        &self.write_wait
    }

    pub fn write_service(&self) -> &WorkerHistogramSnapshot {
        &self.write_service
    }

    pub fn write_append(&self) -> &WorkerHistogramSnapshot {
        &self.write_append
    }

    pub fn retire(&self) -> &WorkerHistogramSnapshot {
        &self.retire
    }
}

/// When a [`RegistryReport`] is rendered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReportPhase {
    /// The registry closed with the shard.
    Shutdown,
    /// A slot was evicted to make room.
    Eviction,
}

/// The registry's summary: its slots by state and its counters.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegistryReport {
    census: SlotCensus,
    cold_opens: u64,
    evictions: u64,
    slot_faults: u64,
    /// By [`RetireOutcome::ALL`].
    retirements: [u64; 3],
    /// By [`JobClass::ALL`], then [`BACKPRESSURE_CAUSES`].
    backpressure: [[u64; 5]; 2],
    write_jobs: u64,
    write_wait_us: u64,
    write_service_us: u64,
}

macro_rules! registry_event {
    ($report:expr, $level:expr, $message:literal) => {{
        let report = $report;
        let census = &report.census;
        tracing::event!(
            target: "brain_server::shard",
            $level,
            ready = census.ready,
            opening = census.opening,
            cold = census.cold,
            faulted = census.faulted,
            repair_faulted = census.repair_faulted,
            closing = census.closing,
            retiring = census.retiring,
            reserved_bytes = census.reserved_bytes,
            resident_memories = census.footprint.memories,
            footprint_bytes = census.footprint.total_bytes(),
            max_lane_depth = census.max_lane_depth,
            service_ewma_us = census.max_service_ewma_us,
            append_ewma_us = census.max_append_ewma_us,
            cold_opens = report.cold_opens,
            evictions = report.evictions,
            slot_faults = report.slot_faults,
            retirements = report.retirements[0],
            retire_aborts = report.retirements[1],
            retire_faults = report.retirements[2],
            foreground_backpressure_queue_full = report.backpressure[0][0],
            foreground_backpressure_queue_deadline = report.backpressure[0][1],
            foreground_backpressure_residency_full = report.backpressure[0][2],
            foreground_backpressure_busy = report.backpressure[0][3],
            foreground_backpressure_processing_lag = report.backpressure[0][4],
            background_backpressure_queue_full = report.backpressure[1][0],
            background_backpressure_queue_deadline = report.backpressure[1][1],
            background_backpressure_residency_full = report.backpressure[1][2],
            background_backpressure_busy = report.backpressure[1][3],
            background_backpressure_processing_lag = report.backpressure[1][4],
            write_jobs = report.write_jobs,
            write_wait_us = report.write_wait_us,
            write_service_us = report.write_service_us,
            $message,
        )
    }};
}

impl RegistryReport {
    /// One line: at shutdown INFO, or WARN when any slot is still faulted
    /// (its synced writes wait for replay); after an eviction DEBUG.
    pub fn log(&self, phase: ReportPhase) {
        match phase {
            ReportPhase::Shutdown if self.census.faulted() > 0 => {
                registry_event!(
                    self,
                    tracing::Level::WARN,
                    "space registry closed with faulted slots"
                );
            }
            ReportPhase::Shutdown => {
                registry_event!(self, tracing::Level::INFO, "space registry closed");
            }
            ReportPhase::Eviction => {
                registry_event!(self, tracing::Level::DEBUG, "space slot evicted");
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;
    use std::sync::atomic::AtomicBool;
    use std::sync::{mpsc, Arc, Barrier, Mutex};
    use std::thread;

    use super::*;

    #[derive(Clone, Default)]
    struct LogBuffer(Arc<Mutex<Vec<u8>>>);

    impl Write for LogBuffer {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().write(bytes)
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    /// Every event `emit` logs, as parsed JSON lines.
    fn captured(emit: impl FnOnce()) -> Vec<serde_json::Value> {
        let log = LogBuffer::default();
        let subscriber = tracing_subscriber::fmt()
            .json()
            .with_max_level(tracing::Level::TRACE)
            .with_writer({
                let log = log.clone();
                move || log.clone()
            })
            .finish();
        tracing::subscriber::with_default(subscriber, emit);
        let bytes = log.0.lock().unwrap();
        serde_json::Deserializer::from_slice(&bytes)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap()
    }

    fn load(queued: usize, service_ewma_us: u64, append_ewma_us: u64) -> LaneLoad {
        LaneLoad {
            queued,
            service_ewma_us,
            append_ewma_us,
        }
    }

    fn busy_registry() -> RegistryMetrics {
        let metrics = RegistryMetrics::default();
        metrics.cold_open();
        metrics.cold_open();
        metrics.eviction();
        metrics.slot_fault();
        metrics.retirement(RetireOutcome::Retired, Some(Duration::from_millis(40)));
        metrics.retirement(RetireOutcome::Aborted, None);
        metrics.retirement(RetireOutcome::Aborted, None);
        metrics.retirement(RetireOutcome::Faulted, None);
        metrics.backpressure(JobClass::Foreground, BackpressureCause::QueueFull);
        metrics.backpressure(JobClass::Foreground, BackpressureCause::QueueFull);
        metrics.backpressure(JobClass::Foreground, BackpressureCause::QueueDeadline);
        metrics.backpressure(JobClass::Foreground, BackpressureCause::ResidencyFull);
        metrics.backpressure(JobClass::Background, BackpressureCause::QueueFull);
        metrics.write_served(Duration::from_micros(300), Duration::from_micros(1_200));
        metrics.write_served(Duration::from_micros(100), Duration::from_micros(800));
        metrics.write_appended(Duration::from_micros(700));
        metrics
    }

    #[test]
    fn counters_fold_by_cause_and_sum_lane_times() {
        let metrics = busy_registry();
        let report = metrics.report(SlotCensus::default());

        assert_eq!(report.cold_opens, 2);
        assert_eq!(report.evictions, 1);
        assert_eq!(report.slot_faults, 1);
        assert_eq!(report.retirements, [1, 2, 1]);
        assert_eq!(report.backpressure, [[2, 1, 1, 0, 0], [1, 0, 0, 0, 0]]);
        assert_eq!(report.write_jobs, 2);
        assert_eq!(report.write_wait_us, 400);
        assert_eq!(report.write_service_us, 2_000);
        assert_eq!(
            metrics.backpressure_count(JobClass::Foreground, BackpressureCause::QueueFull),
            2
        );
        assert_eq!(
            metrics.backpressure_count(JobClass::Background, BackpressureCause::QueueFull),
            1
        );
    }

    #[test]
    fn census_counts_phases_and_keeps_lane_maxima() {
        let mut census = SlotCensus::default();
        census.count(SlotPhase::Ready, load(3, 900, 400));
        census.count(SlotPhase::Ready, load(1, 1_500, 200));
        census.count(SlotPhase::Opening, load(0, 0, 0));
        census.count(SlotPhase::Faulted, load(0, 0, 0));
        census.count(SlotPhase::RepairFaulted, load(0, 0, 0));
        census.count(SlotPhase::Retiring, load(0, 0, 0));
        census.reserve(4_096);
        census.reserve(1_024);

        assert_eq!(census.ready, 2);
        assert_eq!(census.opening, 1);
        assert_eq!(census.faulted(), 2, "a retiring slot is not faulted");
        assert_eq!(census.retiring, 1);
        assert_eq!(census.max_lane_depth, 3);
        assert_eq!(census.max_service_ewma_us, 1_500);
        assert_eq!(census.max_append_ewma_us, 400);
        assert_eq!(census.reserved_bytes, 5_120);
    }

    #[test]
    fn clean_shutdown_logs_one_info_line_with_numeric_fields() {
        let mut census = SlotCensus::default();
        census.count(SlotPhase::Ready, load(2, 750, 300));
        census.count(SlotPhase::Retiring, load(0, 0, 0));
        census.reserve(8_192);
        let report = busy_registry().report(census);

        let events = captured(|| report.log(ReportPhase::Shutdown));
        assert_eq!(events.len(), 1);
        let event = &events[0];
        assert_eq!(event["level"], "INFO");
        assert_eq!(event["target"], "brain_server::shard");
        let fields = &event["fields"];
        assert_eq!(fields["message"], "space registry closed");
        assert_eq!(fields["ready"], 1);
        assert_eq!(fields["faulted"], 0);
        assert_eq!(fields["retiring"], 1);
        assert_eq!(fields["retirements"], 1);
        assert_eq!(fields["retire_aborts"], 2);
        assert_eq!(fields["retire_faults"], 1);
        assert_eq!(fields["reserved_bytes"], 8_192);
        assert_eq!(fields["max_lane_depth"], 2);
        assert_eq!(fields["service_ewma_us"], 750);
        assert_eq!(fields["append_ewma_us"], 300);
        assert_eq!(fields["cold_opens"], 2);
        assert_eq!(fields["foreground_backpressure_queue_full"], 2);
        assert_eq!(fields["foreground_backpressure_queue_deadline"], 1);
        assert_eq!(fields["foreground_backpressure_residency_full"], 1);
        assert_eq!(fields["background_backpressure_queue_full"], 1);
        assert_eq!(fields["background_backpressure_queue_deadline"], 0);
        assert_eq!(fields["write_wait_us"], 400);
        for (name, value) in fields.as_object().unwrap() {
            if name != "message" {
                assert!(value.is_u64(), "{name} is not a number: {value}");
            }
        }
    }

    #[test]
    fn shutdown_with_a_faulted_slot_warns() {
        for phase in [SlotPhase::Faulted, SlotPhase::RepairFaulted] {
            let mut census = SlotCensus::default();
            census.count(phase, load(0, 0, 0));
            let report = RegistryMetrics::default().report(census);

            let events = captured(|| report.log(ReportPhase::Shutdown));
            assert_eq!(events.len(), 1);
            assert_eq!(events[0]["level"], "WARN", "{phase:?}");
            assert_eq!(
                events[0]["fields"]["message"],
                "space registry closed with faulted slots"
            );
        }
    }

    /// The `le` bucket of `snapshot` with upper bound `bound`.
    fn cumulative_at(snapshot: &WorkerHistogramSnapshot, bound: f64) -> u64 {
        snapshot
            .buckets
            .iter()
            .find(|bucket| bucket.le == Some(bound))
            .unwrap()
            .cumulative_count
    }

    #[test]
    fn registry_followup_metrics_record_during_sampling() {
        let metrics = Arc::new(RegistryMetrics::default());
        let start = Arc::new(Barrier::new(2));
        let stop = Arc::new(AtomicBool::new(false));
        let (completed, completion) = mpsc::channel();

        let sampler = {
            let metrics = Arc::clone(&metrics);
            let start = Arc::clone(&start);
            let stop = Arc::clone(&stop);
            thread::spawn(move || {
                metrics.sample(SlotCensus::default());
                start.wait();
                while !stop.load(Ordering::Relaxed) {
                    metrics.sample(SlotCensus::default());
                }
            })
        };
        let writer = {
            let metrics = Arc::clone(&metrics);
            thread::spawn(move || {
                start.wait();
                for index in 0..64 {
                    metrics.observe_cold_open(Duration::from_millis(125));
                    metrics.eviction_skipped_busy(2);
                    metrics.record_replay_retired_skipped(1);
                    let acquisition = if index % 2 == 0 {
                        ReadAcquisition::Warm
                    } else {
                        ReadAcquisition::Reopened
                    };
                    metrics.read_acquired(acquisition);
                }
                completed.send(()).unwrap();
            })
        };

        let result = completion.recv_timeout(Duration::from_secs(5));
        stop.store(true, Ordering::Relaxed);
        result.expect("writer must finish while sampling is active");
        writer.join().unwrap();
        sampler.join().unwrap();

        let sample = metrics.sample(SlotCensus::default());
        let cold_open = sample.cold_open();
        assert_eq!(cold_open.count, 64);
        assert_eq!(cold_open.sum, 8.0);
        assert_eq!(cumulative_at(cold_open, 0.1), 0);
        assert_eq!(cumulative_at(cold_open, 0.25), 64);
        assert_eq!(sample.eviction_skipped_busy(), 128);
        assert_eq!(sample.reads(), 64);
        assert_eq!(sample.read_reopens(), 32);
        assert_eq!(sample.replay_retired_skipped(), 64);
        assert_eq!(sample.cold_opens(), 0);

        metrics.read_acquired(ReadAcquisition::Warm);
        let sample = metrics.sample(SlotCensus::default());
        assert_eq!(sample.reads(), 65);
        assert_eq!(sample.read_reopens(), 32);

        metrics.read_acquired(ReadAcquisition::Reopened);
        let sample = metrics.sample(SlotCensus::default());
        assert_eq!(sample.reads(), 66);
        assert_eq!(sample.read_reopens(), 33);
    }

    #[test]
    fn sample_buckets_lane_times_in_seconds() {
        let sample = busy_registry().sample(SlotCensus::default());

        let wait = sample.write_wait();
        assert_eq!(wait.count, 2);
        assert!((wait.sum - 0.000_4).abs() < 3e-6, "wait sum {}", wait.sum);
        assert_eq!(cumulative_at(wait, 0.0001), 1, "100 µs lands at le=0.0001");
        assert_eq!(cumulative_at(wait, 0.0005), 2, "300 µs lands at le=0.0005");

        let service = sample.write_service();
        assert_eq!(service.count, 2);
        assert_eq!(cumulative_at(service, 0.001), 1, "800 µs lands at le=0.001");
        assert_eq!(
            cumulative_at(service, 0.0025),
            2,
            "1.2 ms lands at le=0.0025"
        );

        let append = sample.write_append();
        assert_eq!(append.count, 1);
        assert_eq!(cumulative_at(append, 0.0005), 0);
        assert_eq!(cumulative_at(append, 0.001), 1, "700 µs lands at le=0.001");

        let retire = sample.retire();
        assert_eq!(retire.count, 1, "only a retired slot is timed");
        assert_eq!(cumulative_at(retire, 0.025), 0);
        assert_eq!(cumulative_at(retire, 0.05), 1, "40 ms lands at le=0.05");
    }

    #[test]
    fn sample_labels_every_state_cause_and_outcome() {
        let mut census = SlotCensus::default();
        census.count(SlotPhase::Ready, load(5, 0, 0));
        census.count(SlotPhase::Closing, load(0, 0, 0));
        census.reserve(2_048);
        let sample = busy_registry().sample(census);

        assert_eq!(
            sample.slots(),
            [
                ("cold", 0),
                ("opening", 0),
                ("ready", 1),
                ("faulted", 0),
                ("repair_faulted", 0),
                ("closing", 1),
                ("retiring", 0),
            ]
        );
        assert_eq!(
            sample.backpressure(),
            [
                [
                    ("foreground", "queue_full", 2),
                    ("foreground", "queue_deadline", 1),
                    ("foreground", "residency_full", 1),
                    ("foreground", "busy", 0),
                    ("foreground", "processing_lag", 0),
                ],
                [
                    ("background", "queue_full", 1),
                    ("background", "queue_deadline", 0),
                    ("background", "residency_full", 0),
                    ("background", "busy", 0),
                    ("background", "processing_lag", 0),
                ],
            ]
        );
        assert_eq!(
            sample.retirements(),
            [("retired", 1), ("aborted", 2), ("faulted", 1)]
        );
        assert_eq!(sample.reserved_bytes(), 2_048);
        assert_eq!(sample.max_lane_depth(), 5);
        assert_eq!(sample.cold_opens(), 2);
        assert_eq!(sample.evictions(), 1);
        assert_eq!(sample.slot_faults(), 1);
    }

    #[test]
    fn eviction_logs_at_debug() {
        let report = busy_registry().report(SlotCensus::default());
        let events = captured(|| report.log(ReportPhase::Eviction));
        assert_eq!(events.len(), 1);
        assert_eq!(events[0]["level"], "DEBUG");
        assert_eq!(events[0]["fields"]["evictions"], 1);
    }
}
