//! The per-(namespace, space) owner registry: each resident space generation
//! is owned by its own slot, and writes to a space are serialised through that
//! slot's lane while reads go straight to its published generation.
//!
//! A space is opened from cold at most once at a time: the first caller to
//! find its slot cold opens it on the blocking pool, and every other caller
//! waits for that open. The shard keeps only as many spaces resident as its
//! space-store budget pays for; to open another, the CLOCK sweep evicts an
//! idle, unreferenced slot. An evicted generation keeps its charge until every
//! reader and writer still holding it has finished and its records close.
//!
//! A write is admitted to its slot's lane and run there by the lane's single
//! driver, one job at a time; the driver holds the slot until the lane is
//! empty. An open that finds no room waits for the registry's
//! [`ResidencySignal`], never on a timer.
//!
//! A SPACE_DELETE retires its slot in place: the slot stays in the map,
//! refusing every caller and never evicted, while its generation drains and
//! is erased; [`SpaceRegistry::remove_retired`] then takes it out and releases
//! its charge.
//!
//! Lock order: the slot map, then the residency ledger, then a slot's state,
//! then a lane's background seat line. None of them is held across I/O on an
//! executor thread or an `.await`.

#[cfg(test)]
mod deep_concurrency_limits;
mod event_pages;
mod hints;
mod metrics;
mod open;
mod residency;
mod slot;
mod summary;
#[cfg(test)]
mod tests;
mod write_budget;
mod write_lane;

use std::collections::{HashMap, VecDeque};
use std::future::Future;
use std::marker::PhantomData;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use brain_core::{NamespaceId, RequestId, SpaceId};
use brain_metadata::HistoryRetention;
use brain_ops::{BackpressureCause, OpError};
use brain_planner::executor::{
    ResidentSpaceRead, ResidentSpaceRecords, ResidentSpaceRecordsError, SpaceAccessError,
    SpaceReadCapacity, SpaceStoreAdmission, SpaceStoreBudgetError, SpaceStoreOpenAttempt,
    SpaceStoreResource,
};
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;
use tracing::Instrument;

use super::custody::{CustodyCache, NamespaceCustody};
use super::errors::{owner_faulted, space_retiring, unavailable};
use super::{SpaceOperations, TransactionReaderPurpose};

pub use event_pages::{EventCursor, EventCursorBinding};
pub use hints::{HintObservation, SpaceWorkHints};
use metrics::ReadAcquisition;
pub use metrics::{
    RegistryMetrics, RegistryReport, RegistrySample, ReportPhase, RetireOutcome, SlotCensus,
    SpaceFootprint,
};
#[cfg(feature = "wal-crash-test-hooks")]
pub use open::fixtures;
pub use open::{open_slot, OpenFailure, OpenedSlot, SlotSource};
pub use residency::{Drain, RegistryBounds, Residency, ResidencySignal};
use slot::SlotPhase;
pub use slot::{
    OpenTicket, OpenTurn, OpenWait, PublishedRead, ReadySlot, SlotFault, SlotKind, SlotRead,
    SlotReadError, SlotRetirement, SpaceSlot,
};
use summary::ClosingSummary;

/// Why the registry refused work for a space before any lane took it.
#[derive(Debug)]
pub enum AdmissionRefusal {
    /// The registry is closing with its shard: it admits nothing more.
    Closing,
    /// Any other refusal, with its cause.
    Refused(OpError),
}

impl From<OpError> for AdmissionRefusal {
    fn from(error: OpError) -> Self {
        Self::Refused(error)
    }
}

impl From<Backpressure> for AdmissionRefusal {
    fn from(refusal: Backpressure) -> Self {
        Self::Refused(refusal.into())
    }
}

impl From<AdmissionRefusal> for OpError {
    fn from(refusal: AdmissionRefusal) -> Self {
        match refusal {
            AdmissionRefusal::Closing => unavailable("the shard's space registry is closed"),
            AdmissionRefusal::Refused(error) => error,
        }
    }
}

/// Work the registry refused before any lane took it, handed back whole.
pub struct Refused<J>(Box<(AdmissionRefusal, J)>);

impl<J> Refused<J> {
    fn new(refusal: impl Into<AdmissionRefusal>, work: J) -> Self {
        Self(Box::new((refusal.into(), work)))
    }

    pub fn refusal(&self) -> &AdmissionRefusal {
        &self.0 .0
    }

    pub fn into_parts(self) -> (AdmissionRefusal, J) {
        *self.0
    }
}

impl<J> std::fmt::Debug for Refused<J> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Refused")
            .field("refusal", self.refusal())
            .finish_non_exhaustive()
    }
}

impl<J> From<Refused<J>> for OpError {
    fn from(refused: Refused<J>) -> Self {
        refused.into_parts().0.into()
    }
}
pub use write_budget::WriteBudget;
pub use write_lane::{
    BackgroundSeat, Backpressure, ForegroundOrder, JobClass, JobSeat, LaneAdmission, LaneRunner,
    LaneSeats, LaneWork, QueuedJob, SeatRequest, SeatTicket, WriteLane,
};

/// How long closing waits for the writes still running on lanes.
const CLOSE_WAIT: Duration = Duration::from_secs(30);

/// The shortest and longest retry hints a full registry gives.
const RESIDENCY_RETRY_FLOOR_MS: u64 = 5;
const RESIDENCY_RETRY_CEILING_MS: u64 = 5_000;

/// Each cold open moves the open-time average by 1/8 of its distance from it.
const OPEN_EWMA_WEIGHT: u64 = 8;

/// A caller's wait for the answer to a job it admitted to a slot's lane.
/// It holds no claim on the slot, so the slot stays evictable once its lane
/// drains.
pub struct LaneWait<J: LaneWork> {
    slot: Weak<Slot<J>>,
    queued: QueuedJob,
}

impl<J: LaneWork> LaneWait<J> {
    /// The job's answer from `answer`. A job that has not started by its
    /// deadline is answered [`BackpressureCause::QueueDeadline`] then, even
    /// while the job ahead of it is still running, and never runs. A job
    /// that started is awaited until the lane answers it. `Err` when the
    /// lane dropped the job unanswered.
    pub async fn answer<T>(
        self,
        answer: flume::Receiver<Result<T, OpError>>,
    ) -> Result<Result<T, OpError>, flume::RecvError> {
        let remaining = self
            .queued
            .deadline()
            .saturating_duration_since(Instant::now());
        let answered = futures_lite::future::or(async { Some(answer.recv_async().await) }, async {
            glommio::timer::sleep(remaining).await;
            None
        })
        .await;
        if let Some(answered) = answered {
            return answered;
        }
        let expired = self
            .slot
            .upgrade()
            .and_then(|slot| slot.lane().expire(&self.queued));
        match expired {
            Some(refusal) => Ok(Err(refusal.into())),
            None => answer.recv_async().await,
        }
    }
}

/// What makes the runner a slot's lane driver runs its jobs through.
pub trait LaneRunnerFactory<J: LaneWork>: 'static {
    type Runner: LaneRunner<J>;

    /// The runner for `slot`'s lane, for one driver's life.
    fn runner(self, slot: Arc<Slot<J>>) -> Self::Runner;
}

/// A runner that runs each group through `run` and answers it before it
/// takes the next.
pub struct SlotSerialRunner<F, J: LaneWork> {
    run: F,
    slot: Arc<Slot<J>>,
}

impl<J, F, Fut> LaneRunnerFactory<J> for F
where
    J: LaneWork,
    F: FnMut(Arc<Slot<J>>, J) -> Fut + 'static,
    Fut: Future<Output = ()> + 'static,
{
    type Runner = SlotSerialRunner<F, J>;

    fn runner(self, slot: Arc<Slot<J>>) -> Self::Runner {
        SlotSerialRunner { run: self, slot }
    }
}

impl<J, F, Fut> LaneRunner<J> for SlotSerialRunner<F, J>
where
    J: LaneWork,
    F: FnMut(Arc<Slot<J>>, J) -> Fut,
    Fut: Future<Output = ()>,
{
    fn start(&mut self, job: J, seats: LaneSeats) -> impl Future<Output = ()> {
        let run = (self.run)(Arc::clone(&self.slot), job);
        async move {
            run.await;
            drop(seats);
        }
    }

    fn unsettled(&self) -> bool {
        false
    }

    fn settleable(&mut self) -> bool {
        false
    }

    fn until_settleable(&mut self) -> impl Future<Output = ()> {
        std::future::pending()
    }

    fn settle(&mut self) -> impl Future<Output = ()> {
        std::future::ready(())
    }
}

/// The space a slot owns: a tenant namespace and a named space in it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SlotKey {
    namespace: NamespaceId,
    space: SpaceId,
}

impl SlotKey {
    /// Refuses the system namespace, which holds no tenant data, and the nil
    /// space, which names no space.
    pub fn new(namespace: NamespaceId, space: SpaceId) -> Result<Self, OpError> {
        if namespace.is_system() {
            return Err(OpError::InvalidRequest(
                "the system namespace holds no spaces".into(),
            ));
        }
        if space == SpaceId::NIL {
            return Err(OpError::InvalidRequest("a space must be named".into()));
        }
        Ok(Self { namespace, space })
    }

    pub fn namespace(self) -> NamespaceId {
        self.namespace
    }

    pub fn space(self) -> SpaceId {
        self.space
    }
}

/// The registry's slots: a ready slot holds its records and custody,
/// publishes a [`PublishedRead`], and carries jobs of type `J` on its lane.
pub struct Resident<J>(PhantomData<fn() -> J>);

impl<J: LaneWork> SlotKind for Resident<J> {
    type Ready = ReadySlot;
    type Published = PublishedRead;
    type Job = J;
}

/// A faulted slot whose faulting write was synced at `lsn`: the WAL holds
/// every write its space logged that the slot did not apply.
#[derive(Clone, Copy, Debug)]
pub struct SyncedFault {
    key: SlotKey,
    fault: SlotFault,
    lsn: brain_storage::wal::Lsn,
}

impl SyncedFault {
    pub fn identity(&self) -> SpaceIdentity {
        self.fault.identity()
    }

    pub fn lsn(&self) -> brain_storage::wal::Lsn {
        self.lsn
    }
}

/// One space's slot in a registry carrying jobs of type `J`.
pub type Slot<J> = SpaceSlot<Resident<J>>;

/// A slot found or created in the registry's map, and the caller's next step
/// on it.
struct SlotTurn<J: LaneWork> {
    slot: Arc<Slot<J>>,
    turn: OpenTurn<Resident<J>>,
}

/// An evicted generation on its way to closing. While a stale published read
/// still shares its records they stay held; once the registry owns them
/// alone they start draining their readers and writer, and close after.
pub enum EvictedRecords {
    Held(Arc<ResidentSpaceRecords>),
    /// An idle generation leaving residency: once the registry owns its
    /// records alone, its registry row is recorded as the space's summary
    /// before they start draining.
    Idle(Arc<ResidentSpaceRecords>, ClosingSummary),
    Draining(brain_planner::executor::DrainingSpaceRecords),
    /// A retired generation whose records its delete already closed: its
    /// charge releases at the next poll.
    Closed(SpaceIdentity),
}

impl Drain for EvictedRecords {
    fn identity(&self) -> SpaceIdentity {
        match self {
            Self::Held(records) | Self::Idle(records, _) => records.identity(),
            Self::Draining(records) => records.identity(),
            Self::Closed(identity) => *identity,
        }
    }

    fn try_close(self) -> Result<(), Self> {
        let draining = match self {
            Self::Held(records) => match Arc::try_unwrap(records) {
                Ok(records) => records.begin_close(),
                Err(records) => return Err(Self::Held(records)),
            },
            Self::Idle(records, summary) => match Arc::try_unwrap(records) {
                Ok(records) => {
                    summary.record(&records);
                    records.begin_close()
                }
                Err(records) => return Err(Self::Idle(records, summary)),
            },
            Self::Draining(records) => records,
            Self::Closed(_) => return Ok(()),
        };
        draining.try_close().map(drop).map_err(Self::Draining)
    }
}

/// A retiring slot's generation, handed to its durable SPACE_DELETE: the
/// records drain their readers and writer before it can be erased.
pub struct RetiringGeneration {
    retirement: SlotRetirement,
    custody: NamespaceCustody,
    records: EvictedRecords,
    /// When the delete's record was durable and the generation began draining.
    durable_at: Instant,
}

#[cfg_attr(not(test), expect(dead_code))]
impl RetiringGeneration {
    pub fn retirement(&self) -> SlotRetirement {
        self.retirement
    }

    pub fn custody(&self) -> &NamespaceCustody {
        &self.custody
    }

    /// Close the records once no reader or writer holds them; until then
    /// hand the generation back to try again. Blocking pool only.
    pub fn try_close(self) -> RetiringClose {
        let Self {
            retirement,
            custody,
            records,
            durable_at,
        } = self;
        match records.try_close() {
            Ok(()) => RetiringClose::Closed(RetiredGeneration {
                retirement,
                custody,
                durable_at,
            }),
            Err(records) => RetiringClose::Held(Self {
                retirement,
                custody,
                records,
                durable_at,
            }),
        }
    }
}

/// How one attempt to close a retiring generation ended.
pub enum RetiringClose {
    Closed(RetiredGeneration),
    /// A reader or writer still holds the records.
    Held(RetiringGeneration),
}

/// A retiring generation whose records have closed: its files can be erased,
/// and its slot removed with [`SpaceRegistry::remove_retired`].
pub struct RetiredGeneration {
    retirement: SlotRetirement,
    custody: NamespaceCustody,
    durable_at: Instant,
}

#[cfg_attr(not(test), expect(dead_code))]
impl RetiredGeneration {
    pub fn retirement(&self) -> SlotRetirement {
        self.retirement
    }

    pub fn custody(&self) -> &NamespaceCustody {
        &self.custody
    }
}

/// Observes published generations. Hooks perform bounded in-memory work.
pub trait GenerationHooks<J: LaneWork>: Send + Sync {
    fn admitted(&self, key: SlotKey, identity: ResidentIdentity<J>);
    fn withdrawn(&self, identity: SpaceIdentity);
}

/// A resident-only continuation could not enter its generation's lane.
#[derive(Debug, thiserror::Error)]
pub enum ContinuationRefusal {
    #[error("the space generation is no longer resident")]
    Stale,
    #[error("the resident write lane refused the continuation")]
    Backpressure(Backpressure),
}

/// Identifies one publication of a physical space generation.
pub struct ResidentIdentity<J: LaneWork> {
    space: SpaceIdentity,
    slot: Weak<Slot<J>>,
}

impl<J: LaneWork> ResidentIdentity<J> {
    pub fn space(&self) -> SpaceIdentity {
        self.space
    }
}

impl<J: LaneWork> Clone for ResidentIdentity<J> {
    fn clone(&self) -> Self {
        Self {
            space: self.space,
            slot: Weak::clone(&self.slot),
        }
    }
}

impl SpaceOperations {
    #[cfg(test)]
    pub fn history_retention(&self) -> HistoryRetention {
        self.registry.history_retention()
    }

    pub fn with_history_retention(mut self, retention: HistoryRetention) -> Result<Self, OpError> {
        let registry = Arc::get_mut(&mut self.registry)
            .ok_or_else(|| OpError::Internal("space registry already shared at boot".into()))?;
        registry.history_retention = retention;
        Ok(self)
    }
}

/// One shard's resident spaces, keyed by (namespace, space).
pub struct SpaceRegistry<J: LaneWork> {
    slots: Mutex<HashMap<SlotKey, Arc<Slot<J>>>>,
    residency: Mutex<Residency<SlotKey, EvictedRecords>>,
    /// Serializes admission with withdrawal and shutdown's slot extraction.
    publication: Mutex<()>,
    generation_hooks: Arc<dyn GenerationHooks<J>>,
    custody: Arc<CustodyCache>,
    source: SlotSource,
    bounds: RegistryBounds,
    history_retention: HistoryRetention,
    read_capacity: SpaceReadCapacity,
    event_pages: Arc<event_pages::EventPages>,
    lexical_reader: std::sync::OnceLock<Arc<dyn brain_index::LexicalRetriever>>,
    metrics: Arc<RegistryMetrics>,
    /// Callers waiting for another caller's cold open, across every slot.
    open_waiters: AtomicUsize,
    /// Average cold-open time, in microseconds.
    open_ewma_us: AtomicU64,
    /// Wakes opens waiting for residency to free.
    signal: Arc<ResidencySignal>,
    /// The bytes every admitted foreground write holds until it is answered.
    write_budget: Arc<WriteBudget>,
    /// Set once the shard closes the registry: nothing new is admitted.
    closing: AtomicBool,
    /// Spaces whose repair check failed, answered without a slot until the
    /// shard restarts.
    faults: Mutex<FaultRecords>,
    #[cfg(test)]
    remaining_read_drains: Mutex<usize>,
    #[cfg(test)]
    admissions: Mutex<Option<flume::Sender<LaneArrival>>>,
}

/// How a job reached a lane, as a test observes it.
#[cfg(test)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneArrival {
    /// The job joined the lane behind every job it already held.
    Lane(JobClass),
    /// The background job joined the line for the lane's background seat.
    SeatLine,
}

impl<J: LaneWork> SpaceRegistry<J> {
    /// A registry with no resident space. Refused when `bounds` describe no
    /// usable budget or read lane.
    pub fn new(
        source: SlotSource,
        custody: Arc<CustodyCache>,
        bounds: RegistryBounds,
        generation_hooks: Arc<dyn GenerationHooks<J>>,
    ) -> Result<Self, OpError> {
        let read_capacity = bounds
            .read_capacity()
            .map_err(|error| OpError::Internal(format!("space read capacity: {error}")))?;
        let residency = Residency::new(&bounds)
            .map_err(|error| OpError::Internal(format!("space store budget: {error}")))?;
        let event_pages = Arc::new(event_pages::EventPages::new(
            read_capacity,
            bounds.event_cursor_idle(),
        )?);
        let metrics = Arc::new(RegistryMetrics::default());
        metrics.record_replay_retired_skipped(source.replay_retired_skipped());
        Ok(Self {
            slots: Mutex::new(HashMap::new()),
            residency: Mutex::new(residency),
            publication: Mutex::new(()),
            generation_hooks,
            custody,
            source,
            bounds,
            history_retention: crate::config::MemoryConfig::default().history_retention(),
            read_capacity,
            event_pages,
            lexical_reader: std::sync::OnceLock::new(),
            metrics,
            open_waiters: AtomicUsize::new(0),
            open_ewma_us: AtomicU64::new(0),
            signal: Arc::default(),
            write_budget: WriteBudget::new(bounds.write_budget_bytes()),
            closing: AtomicBool::new(false),
            faults: Mutex::new(FaultRecords::default()),
            #[cfg(test)]
            remaining_read_drains: Mutex::default(),
            #[cfg(test)]
            admissions: Mutex::default(),
        })
    }

    pub fn install_lexical_reader(&self, reader: Arc<dyn brain_index::LexicalRetriever>) {
        assert!(
            self.lexical_reader.set(reader).is_ok(),
            "the shard installs one lexical reader"
        );
    }

    pub fn lexical_reader(&self) -> Option<&Arc<dyn brain_index::LexicalRetriever>> {
        self.lexical_reader.get()
    }

    pub fn history_retention(&self) -> HistoryRetention {
        self.history_retention
    }

    pub fn bounds(&self) -> &RegistryBounds {
        &self.bounds
    }

    pub fn custody(&self) -> &CustodyCache {
        &self.custody
    }

    /// Where the registry's slots open their generations from.
    pub fn source(&self) -> &SlotSource {
        &self.source
    }

    /// The slot's published read, opening it from cold if no caller is. A
    /// caller that finds another caller opening it waits for that open.
    /// Answered with [`BackpressureCause::ResidencyFull`] when no space can be
    /// evicted to make room, or the open does not end, before `deadline`;
    /// that refusal is counted under `class`, the class of the caller's work.
    pub async fn published(
        self: &Arc<Self>,
        key: SlotKey,
        class: JobClass,
        deadline: Instant,
    ) -> Result<Arc<PublishedRead>, OpError> {
        self.resolve(key, deadline, None, class)
            .await
            .map(|(_slot, published, _)| published)
            .map_err(OpError::from)
    }

    /// Admit and count a query or worker reader. The published generation also
    /// supplies the vector indexes for reads that need them. A
    /// [`BackpressureCause::ResidencyFull`] refusal is counted under `class`,
    /// the class of the caller's work.
    pub async fn acquire_read(
        self: &Arc<Self>,
        key: SlotKey,
        class: JobClass,
        deadline: Instant,
        query_deadline: Option<&brain_planner::executor::QueryDeadline>,
    ) -> Result<(Arc<PublishedRead>, SlotRead), OpError> {
        let mut retried = false;
        loop {
            let (_slot, published, acquisition) = self.resolve(key, deadline, None, class).await?;
            if let Some(deadline) = query_deadline {
                deadline.check().map_err(OpError::RecallInterrupted)?;
            }
            match self.admit_read(&published, Some(acquisition)) {
                Ok(read) => return Ok((published, read)),
                Err(slot::SlotReadError::Draining) if !retried => retried = true,
                Err(slot::SlotReadError::Refused(
                    cause @ ResidentSpaceRecordsError::Access(SpaceAccessError::ReadersAtCapacity),
                )) => return Err(OpError::space_records(cause, OpError::RecallRecords)),
                Err(error) => return Err(error.into()),
            }
        }
    }

    fn admit_read(
        &self,
        published: &PublishedRead,
        counted: Option<ReadAcquisition>,
    ) -> Result<SlotRead, slot::SlotReadError> {
        #[cfg(test)]
        {
            let mut remaining = self.remaining_read_drains.lock();
            if *remaining != 0 {
                *remaining -= 1;
                return Err(slot::SlotReadError::Draining);
            }
        }
        let read = published.read()?;
        if let Some(acquisition) = counted {
            self.metrics.read_acquired(acquisition);
        }
        Ok(read)
    }

    /// Every job admitted to a lane, or lining up for its background seat,
    /// from now on, in that order.
    #[cfg(test)]
    pub fn observe_admissions(&self) -> flume::Receiver<LaneArrival> {
        let (sender, admissions) = flume::unbounded();
        assert!(self.admissions.lock().replace(sender).is_none());
        admissions
    }

    #[cfg(test)]
    fn observe(&self, admission: LaneArrival) {
        if let Some(admissions) = &*self.admissions.lock() {
            let _ = admissions.send(admission);
        }
    }

    #[cfg(test)]
    pub fn refuse_next_read_as_draining(&self) {
        self.refuse_next_reads_as_draining(1);
    }

    #[cfg(test)]
    pub fn refuse_next_reads_as_draining(&self, count: usize) {
        let mut remaining = self.remaining_read_drains.lock();
        assert_eq!(*remaining, 0);
        *remaining = count;
    }

    /// Admit a reader of the transaction's generation and count it for queries.
    /// A transaction is always a client's, so a
    /// [`BackpressureCause::ResidencyFull`] refusal counts as a foreground one.
    pub async fn transaction_reader(
        self: &Arc<Self>,
        key: SlotKey,
        deadline: Instant,
        expected: SpaceIdentity,
        purpose: TransactionReaderPurpose,
    ) -> Result<ResidentSpaceRead, OpError> {
        let (_slot, published, acquisition) = self
            .resolve(key, deadline, Some(expected), JobClass::Foreground)
            .await?;
        let registry = Arc::clone(self);
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| {
                #[cfg(feature = "wal-crash-test-hooks")]
                if fixtures::selected_identity(registry.source.stores(), published.identity())?
                    != expected
                {
                    return Err(OpError::TxnNotFound);
                }
                let counted = match purpose {
                    TransactionReaderPurpose::Query => Some(acquisition),
                    TransactionReaderPurpose::Authority => None,
                };
                let read = registry.admit_read(&published, counted)?;
                Ok(read.records().clone())
            })
        })
        .await
    }

    /// Admit `work` to the lane of `key`'s slot, opening the slot first when
    /// it is cold, behind every job the lane already holds. When the lane has
    /// no driver this call starts one, which runs each job with `run` until
    /// the lane is empty; a running driver reaches the job itself. A refusal
    /// hands `work` back unanswered with its [`AdmissionRefusal`]: the caller
    /// answers with the refusal. Once admitted, the job runs even when its
    /// caller stops waiting.
    ///
    /// A background job waits in line for the lane's background seat, served
    /// in arrival order, until its deadline or the lane's own limit,
    /// whichever comes first, and is refused [`BackpressureCause::QueueFull`]
    /// when the seat has not reached it by then or the line is full. A
    /// foreground job first reserves its
    /// [bytes](LaneWork::admission_bytes) against the shard's write budget,
    /// waiting for room until its deadline; it is refused
    /// [`BackpressureCause::QueueFull`] only when the budget stays exhausted
    /// past it. The job waits in the lane at most until `deadline` or the
    /// lane's own limit, whichever comes first; the caller awaits its answer
    /// through the returned [`LaneWait`].
    pub async fn submit<F>(
        self: &Arc<Self>,
        key: SlotKey,
        work: J,
        class: JobClass,
        deadline: Instant,
        run: F,
    ) -> Result<LaneWait<J>, Refused<J>>
    where
        F: LaneRunnerFactory<J>,
    {
        macro_rules! admitted {
            ($step:expr) => {
                match $step {
                    Ok(value) => value,
                    Err(refusal) => return Err(Refused::new(refusal, work)),
                }
            };
        }
        // A client write waits as long as its caller's deadline allows;
        // derived work never waits past the lane's own limit.
        let waits_until = match class {
            JobClass::Foreground => deadline,
            JobClass::Background => self.background_waits_until(deadline),
        };
        let mut reservation = None;
        let mut seat: Option<BackgroundSeat> = None;
        let (slot, admission, queued) = loop {
            // A job waiting for its seat or its budget holds no publication,
            // so a delete or eviction ahead of it on the lane can close the
            // generation's records.
            let (slot, _, _) = admitted!(self.resolve(key, deadline, None, class).await);
            let admit = match class {
                JobClass::Background => {
                    // A seat handed on a lane the slot no longer owns is
                    // handed on there; the job lines up on the slot's lane.
                    match seat.take().filter(|seat| slot.lane().holds(seat)) {
                        Some(seat) => JobSeat::Background(seat),
                        None => match admitted!(slot.lane().request_background_seat()) {
                            SeatRequest::Seated(seat) => JobSeat::Background(seat),
                            SeatRequest::Queued(ticket) => {
                                #[cfg(test)]
                                self.observe(LaneArrival::SeatLine);
                                drop(slot);
                                seat = Some(admitted!(wait_in_line(ticket, waits_until).await));
                                continue;
                            }
                        },
                    }
                }
                JobClass::Foreground => {
                    if reservation.is_none() {
                        let seen = self.write_budget.epoch();
                        reservation = self.write_budget.try_reserve(work.admission_bytes());
                        if reservation.is_none() {
                            if Instant::now() >= waits_until {
                                return Err(Refused::new(slot.lane().budget_refusal(), work));
                            }
                            if let Some(released) = self.write_budget.released_after(seen) {
                                drop(slot);
                                wait_for_release(released, waits_until).await;
                            }
                            continue;
                        }
                    }
                    JobSeat::Foreground(reservation.take())
                }
            };
            match slot.lane().try_admit(work, admit, waits_until) {
                Ok((admission, queued)) => break (slot, admission, queued),
                Err((refusal, work)) => return Err(Refused::new(refusal, work)),
            }
        };
        #[cfg(test)]
        self.observe(LaneArrival::Lane(class));
        let wait = LaneWait {
            slot: Arc::downgrade(&slot),
            queued,
        };
        self.start_driver(admission, slot, run);
        Ok(wait)
    }

    /// Capture a ready slot's publication without opening the space.
    pub fn resident_identity(slot: &Arc<Slot<J>>) -> Option<ResidentIdentity<J>> {
        slot.with_ready(|ready| ResidentIdentity {
            space: ready.records().identity(),
            slot: Arc::downgrade(slot),
        })
    }

    /// Enqueue a background continuation on the exact resident generation,
    /// which must still be ready when its lane accepts the job. Like any
    /// background job it waits in line for the lane's background seat up to
    /// the lane's own limit, and is refused [`BackpressureCause::QueueFull`]
    /// when the seat has not reached it by then or the line is full. A
    /// generation withdrawn or replaced before admission refuses it
    /// [`ContinuationRefusal::Stale`], leaving the line at once; it never
    /// runs there.
    pub async fn continue_resident<F>(
        self: &Arc<Self>,
        key: SlotKey,
        identity: &ResidentIdentity<J>,
        job: J,
        run: F,
    ) -> Result<(), ContinuationRefusal>
    where
        F: LaneRunnerFactory<J>,
    {
        let waits_until = Instant::now() + self.bounds.service_deadline();
        let (_, request) = self.on_resident_lane(key, identity, |lane| {
            lane.request_background_seat()
                .map_err(ContinuationRefusal::Backpressure)
        })?;
        let seat = match request? {
            SeatRequest::Seated(seat) => seat,
            SeatRequest::Queued(ticket) => {
                self.continuation_seat(key, identity, ticket, waits_until)
                    .await?
            }
        };
        // A continuation has no waiting caller: the lane itself refuses it
        // once it waits past its deadline.
        let (slot, admitted) = self.on_resident_lane(key, identity, |lane| {
            lane.try_submit(job, JobSeat::Background(seat), waits_until)
        })?;
        let (admission, _queued) = admitted.map_err(ContinuationRefusal::Backpressure)?;
        self.start_driver(admission, slot, run);
        Ok(())
    }

    /// Wait in line with `ticket` for the background seat of the generation
    /// `identity` names. The continuation leaves the line Stale as soon as
    /// that generation is withdrawn or replaced, and QueueFull when the seat
    /// has not reached it by `until`.
    async fn continuation_seat(
        &self,
        key: SlotKey,
        identity: &ResidentIdentity<J>,
        mut ticket: SeatTicket,
        until: Instant,
    ) -> Result<BackgroundSeat, ContinuationRefusal> {
        loop {
            let seen = self.signal.epoch();
            self.on_resident_lane(key, identity, |_lane| ())?;
            if let Some(seat) = ticket.try_take() {
                return Ok(seat);
            }
            if Instant::now() >= until {
                return ticket.settle().map_err(ContinuationRefusal::Backpressure);
            }
            let Some(changed) = self.signal.listen(seen) else {
                continue;
            };
            futures_lite::future::or(
                futures_lite::future::or(ticket.handed(), async {
                    let _ = changed.recv_async().await;
                }),
                glommio::timer::sleep(until.saturating_duration_since(Instant::now())),
            )
            .await;
        }
    }

    /// `admit` applied to the lane of the exact generation `identity` names,
    /// with the slot map locked and that generation ready; Stale when the
    /// registry is closing or the generation was withdrawn or replaced.
    fn on_resident_lane<T>(
        &self,
        key: SlotKey,
        identity: &ResidentIdentity<J>,
        admit: impl FnOnce(&WriteLane<J>) -> T,
    ) -> Result<(Arc<Slot<J>>, T), ContinuationRefusal> {
        let slots = self.slots.lock();
        if self.closing.load(Ordering::SeqCst) {
            return Err(ContinuationRefusal::Stale);
        }
        let slot = slots.get(&key).ok_or(ContinuationRefusal::Stale)?;
        if !std::ptr::eq(Arc::as_ptr(slot), identity.slot.as_ptr()) {
            return Err(ContinuationRefusal::Stale);
        }
        let admitted = slot
            .with_ready(|ready| {
                (ready.records().identity() == identity.space).then(|| admit(slot.lane()))
            })
            .flatten()
            .ok_or(ContinuationRefusal::Stale)?;
        Ok((Arc::clone(slot), admitted))
    }

    /// The latest instant a background job admitted now waits for its
    /// lane's seat: `deadline`, or the service deadline from now when that is
    /// sooner.
    fn background_waits_until(&self, deadline: Instant) -> Instant {
        deadline.min(Instant::now() + self.bounds.service_deadline())
    }

    fn start_driver<F>(self: &Arc<Self>, admission: LaneAdmission, slot: Arc<Slot<J>>, run: F)
    where
        F: LaneRunnerFactory<J>,
    {
        if admission == LaneAdmission::StartDriver {
            let registry = Arc::clone(self);
            glommio::spawn_local(
                async move { registry.drive_lane(slot, run).await }.in_current_span(),
            )
            .detach();
        }
    }

    fn withdraw(&self, published: Arc<PublishedRead>) {
        let _publication = self.publication.lock();
        published.withdraw();
        if let (Some(lexical), Ok(identity)) = (
            self.lexical_reader(),
            crate::shard::tantivy_recovery::lexical_identity(published.identity()),
        ) {
            let space =
                brain_index::SpaceAddress::new(published.namespace(), published.identity().space());
            lexical.withdraw_generation(space, identity);
        }
        self.event_pages.withdraw(&published);
        self.generation_hooks.withdrawn(published.identity());
    }

    /// Run the jobs on `slot`'s lane through the runner `run` makes until
    /// the lane is empty and every job is answered, then let the slot go and
    /// wake opens waiting for it to become evictable. Only the submitter told
    /// [`LaneAdmission::StartDriver`] calls this.
    pub async fn drive_lane<F>(self: &Arc<Self>, slot: Arc<Slot<J>>, run: F)
    where
        F: LaneRunnerFactory<J>,
    {
        let runner = run.runner(Arc::clone(&slot));
        slot.lane().drive_with(runner).await;
        drop(slot);
        self.signal.notify();
    }

    /// Fault the ready slot of `key`: it refuses every operation until the
    /// shard restarts and replays the write that faulted it. Its generation
    /// is withdrawn from readers and drains; it never rejoins the ring.
    /// A slot whose SPACE_DELETE is not yet durable faults the same way.
    pub fn fault_slot(&self, key: SlotKey, slot: &Slot<J>, fault: SlotFault) {
        let Some((ready, published)) = slot.fault(fault) else {
            return;
        };
        self.withdraw(published);
        self.log_fault(key, fault);
        let mut residency = self.residency.lock();
        residency.leave_ring(&key);
        if let Err((records, error)) =
            residency.begin_drain(EvictedRecords::Held(ready.into_records()))
        {
            tracing::warn!(
                error = %error,
                space_id = %records.identity().space().0,
                "space store ledger refused a faulted generation"
            );
        }
        drop(residency);
        self.signal.notify();
    }

    /// Fault the slot of `key` whose durable SPACE_DELETE closed its
    /// generation but could not finish erasing it: the slot refuses every
    /// operation until restart replays the delete, and the closed
    /// generation's charge is released.
    pub fn fault_retired(
        &self,
        key: SlotKey,
        slot: &Slot<J>,
        retired: RetiredGeneration,
        fault: SlotFault,
    ) {
        if slot.retirement() != Some(retired.retirement) || !slot.fault_retired(fault) {
            return;
        }
        self.log_fault(key, fault);
        let RetiredGeneration {
            retirement,
            custody,
            durable_at: _,
        } = retired;
        drop(custody);
        self.release_retired(key, retirement);
        self.metrics.retirement(RetireOutcome::Faulted, None);
    }

    fn log_fault(&self, key: SlotKey, fault: SlotFault) {
        self.metrics.slot_fault();
        tracing::warn!(
            namespace_id = key.namespace().raw(),
            space_id = %key.space().0,
            request_id = %fault.request_id().0,
            wal_lsn = fault.lsn().map(brain_storage::wal::Lsn::raw),
            faulted_at_unix_nanos = fault.at_unix_nanos(),
            "space slot faulted; it waits for replay at restart"
        );
    }

    /// Start retiring the ready slot for `request_id`'s SPACE_DELETE: new
    /// callers of the space are answered `space not found`, readers already
    /// admitted keep their permits, and the slot is never evicted. `None`
    /// when the slot is not ready.
    pub fn begin_retire(&self, slot: &Slot<J>, request_id: RequestId) -> Option<SlotRetirement> {
        slot.begin_retire(request_id, PublishedRead::identity)
    }

    /// The SPACE_DELETE never became durable: the slot is ready again and
    /// serves the same published read. `false` when there was nothing to
    /// abort.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn abort_retire(&self, slot: &Slot<J>) -> bool {
        let aborted = slot.abort_retire().is_some();
        if aborted {
            self.metrics.retirement(RetireOutcome::Aborted, None);
        }
        aborted
    }

    /// The SPACE_DELETE is durable: take the retiring slot's generation to
    /// drain and erase. The slot stays in the map, refusing every caller,
    /// until [`Self::remove_retired`]. `None` when the slot is not retiring
    /// or its generation was already taken.
    pub fn drain_retired(&self, slot: &Slot<J>) -> Option<RetiringGeneration> {
        let (retirement, ready, published) = slot.drain_retiring()?;
        published.vectors().hype().retire();
        self.withdraw(published);
        let (records, custody) = ready.into_parts();
        Some(RetiringGeneration {
            retirement,
            custody,
            records: EvictedRecords::Held(records),
            durable_at: Instant::now(),
        })
    }

    /// The retired generation of `key` is erased: take its slot out of the
    /// map and release its charge. Refused when `retired` is not the
    /// retirement `slot` holds. Blocking pool only.
    pub fn remove_retired(
        &self,
        key: SlotKey,
        slot: &Arc<Slot<J>>,
        retired: RetiredGeneration,
    ) -> Result<(), OpError> {
        if slot.retirement() != Some(retired.retirement) {
            return Err(OpError::Internal(
                "a retired generation does not match its space slot".into(),
            ));
        }
        self.forget(key, slot);
        let RetiredGeneration {
            retirement,
            custody,
            durable_at,
        } = retired;
        drop(custody);
        self.release_retired(key, retirement);
        self.metrics
            .retirement(RetireOutcome::Retired, Some(durable_at.elapsed()));
        Ok(())
    }

    /// Whether `key`'s slot is being retired by a SPACE_DELETE.
    pub fn is_retiring(&self, key: SlotKey) -> bool {
        self.slots
            .lock()
            .get(&key)
            .is_some_and(|slot| slot.phase() == SlotPhase::Retiring)
    }

    /// Release the charge of a retired generation whose records closed.
    fn release_retired(&self, key: SlotKey, retirement: SlotRetirement) {
        {
            let mut residency = self.residency.lock();
            residency.leave_ring(&key);
            if let Err((records, error)) =
                residency.begin_drain(EvictedRecords::Closed(retirement.identity()))
            {
                tracing::warn!(
                    error = %error,
                    space_id = %records.identity().space().0,
                    "space store ledger refused a retired generation"
                );
            }
        }
        self.poll_draining();
        self.custody.release_idle();
        self.signal.notify();
    }

    /// Close every generation of the namespace `namespace` (stored at
    /// `address`) as soon as nothing uses it, so none of its records files is
    /// held open: resident slots are evicted once idle, and evicted or
    /// faulted generations finish draining. A faulted slot stays in the map
    /// and keeps refusing; only its records close. A closed space reopens
    /// cold on its next request. `false` when a generation is still in use at
    /// `deadline`; it keeps draining.
    pub async fn close_namespace(
        self: &Arc<Self>,
        namespace: NamespaceId,
        address: brain_storage::NamespaceUuid,
        deadline: Instant,
    ) -> bool {
        loop {
            let seen = self.signal.epoch();
            let registry = Arc::clone(self);
            let span = tracing::Span::current();
            let open = brain_blocking::spawn(move || {
                span.in_scope(|| registry.close_namespace_blocking(namespace, address))
            })
            .await;
            if open == 0 {
                return true;
            }
            if !self.wait_for_room(seen, deadline).await {
                return false;
            }
        }
    }

    /// One pass of [`Self::close_namespace`]: evict the namespace's idle
    /// resident slots, close what has drained, and count the generations
    /// still open. Blocking pool only.
    fn close_namespace_blocking(
        &self,
        namespace: NamespaceId,
        address: brain_storage::NamespaceUuid,
    ) -> usize {
        let (victims, busy) = {
            let mut slots = self.slots.lock();
            let resident: Vec<SlotKey> = slots
                .iter()
                .filter(|(key, slot)| {
                    key.namespace() == namespace && slot.phase() == SlotPhase::Ready
                })
                .map(|(key, _)| *key)
                .collect();
            let mut victims = Vec::with_capacity(resident.len());
            for key in &resident {
                let idle = slots
                    .get(key)
                    .is_some_and(|slot| Arc::strong_count(slot) == 1 && slot.lane().is_idle());
                if let Some(slot) = idle.then(|| slots.remove(key)).flatten() {
                    victims.push((*key, slot));
                }
            }
            let busy = resident.len() - victims.len();
            (victims, busy)
        };
        for (key, slot) in victims {
            let Some((ready, published)) = slot.begin_close() else {
                continue;
            };
            let records = self.idle_records(ready, &published);
            self.withdraw(published);
            let mut residency = self.residency.lock();
            residency.leave_ring(&key);
            if let Err((records, error)) = residency.begin_drain(records) {
                tracing::warn!(
                    error = %error,
                    space_id = %records.identity().space().0,
                    "space store ledger refused a closing generation"
                );
            }
        }
        self.poll_draining();
        self.custody.release_idle();
        busy + self.residency.lock().draining_in(address)
    }

    /// The faulted slots of `namespace` whose faulting write was synced.
    pub fn synced_faults_in(&self, namespace: NamespaceId) -> Vec<SyncedFault> {
        self.slots
            .lock()
            .iter()
            .filter(|(key, _)| key.namespace() == namespace)
            .filter_map(|(key, slot)| {
                let fault = slot.current_fault()?;
                let lsn = fault.lsn()?;
                Some(SyncedFault {
                    key: *key,
                    fault,
                    lsn,
                })
            })
            .collect()
    }

    /// Take the slot `fault` names out of the map once a replay applied every
    /// write its space logged from the fault on: the space opens cold from
    /// the replayed records on its next request. A slot that no longer holds
    /// that fault is kept. Whether the slot was released.
    pub fn release_fault(&self, fault: &SyncedFault) -> bool {
        let released = {
            let mut slots = self.slots.lock();
            let held = slots
                .get(&fault.key)
                .is_some_and(|slot| slot.current_fault() == Some(fault.fault));
            held && slots.remove(&fault.key).is_some()
        };
        if released {
            tracing::info!(
                namespace_id = fault.key.namespace().raw(),
                space_id = %fault.key.space().0,
                request_id = %fault.fault.request_id().0,
                wal_lsn = fault.lsn.raw(),
                "space slot fault released: replay applied its logged writes"
            );
            self.signal.notify();
        }
        released
    }

    /// Stop admitting, wait for every lane to finish the writes it holds,
    /// then log the registry's summary and close every generation.
    pub async fn close(self: &Arc<Self>) {
        self.closing.store(true, Ordering::SeqCst);
        let deadline = Instant::now() + CLOSE_WAIT;
        loop {
            let seen = self.signal.epoch();
            let busy = self
                .slots
                .lock()
                .values()
                .filter(|slot| !slot.lane().is_idle())
                .count();
            if busy == 0 {
                break;
            }
            if !self.wait_for_room(seen, deadline).await {
                tracing::error!(
                    busy_lanes = busy,
                    "space registry closed with writes still running"
                );
                break;
            }
        }
        let registry = Arc::clone(self);
        let span = tracing::Span::current();
        brain_blocking::spawn(move || span.in_scope(|| registry.close_blocking())).await;
    }

    fn close_blocking(&self) {
        self.closing.store(true, Ordering::SeqCst);
        self.report().log(ReportPhase::Shutdown);
        let slots: Vec<(SlotKey, Arc<Slot<J>>)> = {
            let _publication = self.publication.lock();
            self.event_pages.close();
            self.slots.lock().drain().collect()
        };
        for (key, slot) in slots {
            let records = match slot.begin_close() {
                Some((ready, published)) => {
                    let records = self.idle_records(ready, &published);
                    self.withdraw(published);
                    records
                }
                None => match slot.drain_retiring() {
                    Some((_, ready, published)) => {
                        self.withdraw(published);
                        EvictedRecords::Held(ready.into_records())
                    }
                    None => continue,
                },
            };
            let mut residency = self.residency.lock();
            residency.leave_ring(&key);
            if let Err((records, error)) = residency.begin_drain(records) {
                tracing::warn!(
                    error = %error,
                    space_id = %records.identity().space().0,
                    "space store ledger refused a closing generation"
                );
            }
        }
        self.poll_draining();
        let draining = self.residency.lock().draining();
        if draining > 0 {
            tracing::warn!(
                draining,
                "space generations still in use when the registry closed"
            );
        }
        self.custody.release_idle();
    }

    /// The slot of `key` and its published read, opening it from cold if no
    /// caller is.
    /// Under crash-test hooks, a request waits until its deadline to withdraw a marked generation once its lane is idle.
    /// A [`BackpressureCause::ResidencyFull`] refusal is counted under
    /// `refused_as`, the class of the caller's work.
    async fn resolve(
        self: &Arc<Self>,
        key: SlotKey,
        deadline: Instant,
        expected: Option<SpaceIdentity>,
        refused_as: JobClass,
    ) -> Result<(Arc<Slot<J>>, Arc<PublishedRead>, ReadAcquisition), AdmissionRefusal> {
        let resolved = self.resolve_resident(key, deadline, expected).await;
        if let Err(AdmissionRefusal::Refused(OpError::SpaceWriteBackpressure {
            cause: BackpressureCause::ResidencyFull,
            ..
        })) = &resolved
        {
            self.metrics
                .backpressure(refused_as, BackpressureCause::ResidencyFull);
        }
        resolved
    }

    async fn resolve_resident(
        self: &Arc<Self>,
        key: SlotKey,
        deadline: Instant,
        expected: Option<SpaceIdentity>,
    ) -> Result<(Arc<Slot<J>>, Arc<PublishedRead>, ReadAcquisition), AdmissionRefusal> {
        let mut acquisition = ReadAcquisition::Warm;
        loop {
            let SlotTurn { slot, turn } = self.turn(key)?;
            match turn {
                OpenTurn::Published(published) => {
                    if expected.is_some_and(|expected| expected != published.identity()) {
                        return Err(AdmissionRefusal::Refused(OpError::TxnNotFound));
                    }
                    #[cfg(feature = "wal-crash-test-hooks")]
                    if fixtures::reopens(self.source.stores(), key, published.identity()) {
                        let seen = self.signal.epoch();
                        acquisition = ReadAcquisition::Reopened;
                        if self.withdraw_for_reopen(key, &slot) {
                            continue;
                        }
                        drop(slot);
                        if !self.wait_for_room(seen, deadline).await {
                            return Err(AdmissionRefusal::Refused(unavailable(
                                "a crash-test reopen waited past its deadline for the space's lane",
                            )));
                        }
                        continue;
                    }
                    return Ok((slot, published, acquisition));
                }
                OpenTurn::Open(ticket) => {
                    return self
                        .open(key, slot, ticket, deadline, expected)
                        .await
                        .map(|(slot, published)| (slot, published, ReadAcquisition::Reopened));
                }
                OpenTurn::Wait(wait) => {
                    acquisition = ReadAcquisition::Reopened;
                    drop(slot);
                    self.wait_for_open(wait, deadline).await?;
                }
                OpenTurn::Faulted(fault) => {
                    // A slot faulted by a custody loss answers the namespace's
                    // quarantine, which names the re-anchor that lifts it.
                    self.source
                        .stores()
                        .check_admission(key.namespace())
                        .map_err(OpError::from)?;
                    tracing::debug!(
                        request_id = %fault.request_id().0,
                        "space refused: its slot faulted"
                    );
                    return Err(AdmissionRefusal::Refused(owner_faulted()));
                }
                OpenTurn::RepairFaulted(detail) => {
                    // The latch holds until the shard restarts and replays:
                    // every caller, the first included, gets the same
                    // non-retryable answer.
                    tracing::debug!(detail = %detail, "space refused: its repair faulted");
                    return Err(AdmissionRefusal::Refused(OpError::SpaceRepairFaulted {
                        detail,
                    }));
                }
                OpenTurn::Closing => {
                    return Err(AdmissionRefusal::Refused(OpError::Internal(
                        "an evicted space slot is still in the registry".into(),
                    )))
                }
                OpenTurn::Retiring(retirement) => {
                    tracing::debug!(
                        request_id = %retirement.request_id().0,
                        "space refused: it is being deleted"
                    );
                    return Err(AdmissionRefusal::Refused(space_retiring()));
                }
                OpenTurn::Reopen => {
                    let seen = self.signal.epoch();
                    acquisition = ReadAcquisition::Reopened;
                    if self.withdraw_for_reopen(key, &slot) {
                        continue;
                    }
                    drop(slot);
                    if !self.wait_for_room(seen, deadline).await {
                        return Err(AdmissionRefusal::Refused(unavailable(
                            "a distrusted space waited past its deadline for its lane to idle",
                        )));
                    }
                }
            }
        }
    }

    /// Distrust the resident slot of `space`: a request on it panicked
    /// while it ran and may have left the space's in-memory state
    /// mid-update. No caller is handed that state again; the space reopens
    /// from its stores now when its lane is idle, otherwise on the first use
    /// after the lane answers what it holds. Other spaces are untouched.
    pub fn distrust(&self, space: SpaceId) {
        self.distrust_where(|key| key.space() == space);
    }

    /// Distrust every resident slot: a shard-wide request panicked while it
    /// ran over every space's derived state. Each space reopens from its
    /// stores as [`Self::distrust`] describes.
    pub fn distrust_every_resident(&self) {
        self.distrust_where(|_| true);
    }

    fn distrust_where(&self, addressed: impl Fn(&SlotKey) -> bool) {
        let resident: Vec<(SlotKey, Arc<Slot<J>>)> = self
            .slots
            .lock()
            .iter()
            .filter(|(key, slot)| addressed(key) && slot.phase() == SlotPhase::Ready)
            .map(|(key, slot)| (*key, Arc::clone(slot)))
            .collect();
        for (key, slot) in resident {
            slot.distrust();
            let withdrawn = self.withdraw_for_reopen(key, &slot);
            tracing::warn!(
                namespace_id = key.namespace().raw(),
                space_id = %key.space().0,
                withdrawn,
                "space distrusted after a contained request panic; it reopens from its stores"
            );
        }
    }

    /// The published read of a slot that is already resident; never opens.
    pub fn resident(&self, key: SlotKey) -> Option<Arc<PublishedRead>> {
        self.slots.lock().get(&key)?.published()
    }

    /// The registry's slots by state and its counters, as they stand.
    pub fn report(&self) -> RegistryReport {
        self.metrics.report(self.census())
    }

    /// The registry's slots by state, its counters and its lane timings, for
    /// the `/metrics` scrape.
    pub fn sample(&self) -> RegistrySample {
        self.metrics.sample(self.census())
    }

    fn census(&self) -> SlotCensus {
        let mut census = SlotCensus::default();
        for slot in self.slots.lock().values() {
            census.count(slot.phase(), slot.lane().load());
            if let Some(footprint) =
                slot.inspect_published(|read| SpaceFootprint::of(read.vectors().footprint()))
            {
                census.resident(footprint);
            }
        }
        census.repair_records(self.faults.lock().len() as u64);
        census.reserve(self.residency.lock().reserved().cache_bytes());
        census
    }

    /// The slot of `key`, created cold when absent, and the caller's next
    /// step. Deciding under the map lock means a slot removed from the map is
    /// never opened again.
    fn turn(&self, key: SlotKey) -> Result<SlotTurn<J>, AdmissionRefusal> {
        if let Some(refusal) = self.repair_fault_of(key) {
            tracing::debug!("space refused: its repair check failed earlier");
            return Err(refusal.into());
        }
        let mut slots = self.slots.lock();
        if self.closing.load(Ordering::SeqCst) {
            return Err(AdmissionRefusal::Closing);
        }
        if let Some(slot) = slots.get(&key) {
            let turn = match slot.published() {
                Some(published) => OpenTurn::Published(published),
                None => slot.begin_open(),
            };
            return Ok(SlotTurn {
                slot: Arc::clone(slot),
                turn,
            });
        }
        if slots.len() >= self.bounds.map_entries() {
            return Err(self.residency_full().into());
        }
        let lane = WriteLane::new(
            Arc::clone(&self.metrics),
            self.bounds.open_waiters(),
            Arc::clone(&self.signal),
        );
        let slot = Arc::new(SpaceSlot::new(lane));
        let turn = slot.begin_open();
        slots.insert(key, Arc::clone(&slot));
        Ok(SlotTurn { slot, turn })
    }

    async fn wait_for_open(&self, wait: OpenWait, deadline: Instant) -> Result<(), OpError> {
        let Some(_seat) = WaiterSeat::take(&self.open_waiters, self.bounds.open_waiters().get())
        else {
            return Err(self.residency_full());
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        let ended = futures_lite::future::or(
            async {
                wait.ended().await;
                true
            },
            async {
                glommio::timer::sleep(remaining).await;
                false
            },
        )
        .await;
        if ended {
            Ok(())
        } else {
            Err(self.residency_full())
        }
    }

    /// Open `slot` as its only opener. While the budget has no room the open
    /// waits for the residency signal and tries again until `deadline`. A
    /// failed open leaves nothing charged and takes the slot out of the map;
    /// a repair fault latches it. Each attempt finishes on the blocking pool
    /// even when the caller stops waiting, so a generation that opened is
    /// always published or released.
    async fn open(
        self: &Arc<Self>,
        key: SlotKey,
        slot: Arc<Slot<J>>,
        ticket: OpenTicket<Resident<J>>,
        deadline: Instant,
        expected: Option<SpaceIdentity>,
    ) -> Result<(Arc<Slot<J>>, Arc<PublishedRead>), AdmissionRefusal> {
        let mut opener = Opener {
            registry: Arc::clone(self),
            key,
            slot,
            ticket: Some(ticket),
            expected,
        };
        loop {
            let seen = self.signal.epoch();
            let started = Instant::now();
            let span = tracing::Span::current();
            let attempt = brain_blocking::spawn(move || span.in_scope(|| opener.attempt())).await;
            match attempt {
                Attempt::Published(slot, published) => {
                    self.record_open(started.elapsed());
                    self.signal.notify();
                    return Ok((slot, published));
                }
                Attempt::Failed(refusal) => {
                    self.signal.notify();
                    return Err(refusal);
                }
                Attempt::Exhausted(waiting) => {
                    if !self.wait_for_room(seen, deadline).await {
                        drop(waiting);
                        return Err(self.residency_full().into());
                    }
                    opener = waiting;
                }
            }
        }
    }

    /// Withdraw the ready slot of `key` so its next request reopens it, when
    /// its lane is idle. Returns whether it was withdrawn.
    fn withdraw_for_reopen(&self, key: SlotKey, slot: &Arc<Slot<J>>) -> bool {
        let (ready, published) = {
            let mut slots = self.slots.lock();
            if !slots
                .get(&key)
                .is_some_and(|current| Arc::ptr_eq(current, slot))
                || !slot.lane().is_idle()
            {
                return false;
            }
            let Some(contents) = slot.begin_close() else {
                return false;
            };
            slots.remove(&key);
            contents
        };
        let records = self.idle_records(ready, &published);
        self.withdraw(published);
        {
            let mut residency = self.residency.lock();
            residency.leave_ring(&key);
            if let Err((_, error)) = residency.begin_drain(records) {
                tracing::warn!(error = %error, "space store ledger refused a reopened generation");
            }
        }
        self.signal.notify();
        true
    }

    /// Wait for a residency notification after `seen`. `false` when
    /// `deadline` passes first.
    async fn wait_for_room(&self, seen: u64, deadline: Instant) -> bool {
        let Some(notified) = self.signal.listen(seen) else {
            return true;
        };
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            return false;
        }
        futures_lite::future::or(
            async {
                let _ = notified.recv_async().await;
                true
            },
            async {
                glommio::timer::sleep(remaining).await;
                false
            },
        )
        .await
    }

    /// One attempt at opening `key`, on the blocking pool: close what has
    /// drained, select and charge the generation, evicting to make room,
    /// then open it.
    fn open_blocking(
        &self,
        key: SlotKey,
        expected: Option<SpaceIdentity>,
    ) -> Result<OpenedSlot, OpenFailure> {
        let started = Instant::now();
        let _span = tracing::debug_span!(
            "space.slot",
            namespace_id = key.namespace().raw(),
            space_id = %key.space().0,
        )
        .entered();
        self.poll_draining();
        let mut attempt = None;
        let opened = open_slot(
            &self.source,
            &self.custody,
            key,
            &self.bounds,
            self.read_capacity,
            self.history_retention(),
            |identity| {
                if expected.is_some_and(|expected| expected != identity) {
                    return Err(OpError::TxnNotFound.into());
                }
                attempt = Some(self.admit(identity)?);
                Ok(())
            },
        );
        let Some(attempt) = attempt else {
            return opened;
        };
        let mut residency = self.residency.lock();
        match opened {
            Ok(opened) => match residency.mark_resident(key, &attempt) {
                Ok(()) => {
                    self.metrics.cold_open();
                    self.metrics.observe_cold_open(started.elapsed());
                    tracing::debug!("space slot opened");
                    Ok(opened)
                }
                Err(error) => Err(OpenFailure::Refused(ledger_refusal(error))),
            },
            Err(failure) => {
                if let Err(error) = residency.abandon_open(&attempt) {
                    tracing::warn!(error = %error, "space store ledger refused a failed open's release");
                }
                Err(failure)
            }
        }
    }

    /// Charge a cold open of `identity`, evicting one idle slot first when the
    /// budget is out of entries, bytes or descriptors.
    fn admit(&self, identity: SpaceIdentity) -> Result<SpaceStoreOpenAttempt, OpenFailure> {
        let mut evicted = false;
        loop {
            let admitted = self.residency.lock().admit(identity);
            match admitted {
                Ok(SpaceStoreAdmission::Start(attempt)) => return Ok(attempt),
                // The generation is still charged to a slot that has left
                // the map and has not yet begun to drain, or to an open that
                // has not yet published: the open waits for that charge to
                // move, as it does for a draining one.
                Ok(SpaceStoreAdmission::Opening | SpaceStoreAdmission::Resident) => {
                    return Err(OpenFailure::Exhausted)
                }
                // An earlier generation of this space is still draining, or
                // every cold-open slot is taken: eviction frees neither.
                Err(
                    SpaceStoreBudgetError::Closing
                    | SpaceStoreBudgetError::Exhausted(SpaceStoreResource::ColdOpens),
                ) => return Err(OpenFailure::Exhausted),
                Err(SpaceStoreBudgetError::Exhausted(_)) if !evicted => {
                    evicted = true;
                    if self.evict_one() {
                        self.poll_draining();
                    }
                }
                Err(SpaceStoreBudgetError::Exhausted(_)) => return Err(OpenFailure::Exhausted),
                Err(error) => return Err(OpenFailure::Refused(ledger_refusal(error))),
            }
        }
    }

    /// Evict one idle, unreferenced slot chosen by CLOCK, as a full shard
    /// does to open another space.
    #[cfg(test)]
    pub fn evict_idle(&self) -> bool {
        self.evict_one()
    }

    /// Evict one slot as [`Self::evict_idle`] does, waiting on residency
    /// notifications until a slot is idle: a lane that goes idle, a release
    /// or a drain each notify, so no wait outlives the state it waits for.
    #[cfg(test)]
    pub async fn evict_once_idle(&self) {
        loop {
            let seen = self.signal.epoch();
            if self.evict_one() {
                return;
            }
            if let Some(notified) = self.signal.listen(seen) {
                let _ = notified.recv_async().await;
            }
        }
    }

    /// Evict one idle, unreferenced slot chosen by CLOCK: withdraw its read
    /// and start draining its records. Returns whether a slot was evicted.
    fn evict_one(&self) -> bool {
        let victims: Vec<Arc<Slot<J>>> = {
            let mut slots = self.slots.lock();
            let (keys, skipped_busy) = self.residency.lock().victims(1, |key| slots.get(key));
            self.metrics.eviction_skipped_busy(skipped_busy);
            keys.iter().filter_map(|key| slots.remove(key)).collect()
        };
        let mut evicted = false;
        for victim in victims {
            let Some((ready, published)) = victim.begin_close() else {
                continue;
            };
            let records = self.idle_records(ready, &published);
            self.withdraw(published);
            if let Err((records, error)) = self.residency.lock().begin_drain(records) {
                tracing::warn!(
                    error = %error,
                    space_id = %records.identity().space().0,
                    "space store ledger refused an evicted generation"
                );
            }
            self.metrics.eviction();
            evicted = true;
        }
        if evicted {
            self.custody.release_idle();
            self.report().log(ReportPhase::Eviction);
            self.signal.notify();
        }
        evicted
    }

    /// The records of an idle generation leaving residency, which record
    /// the space's summary once nothing else shares them.
    fn idle_records(&self, ready: ReadySlot, published: &PublishedRead) -> EvictedRecords {
        EvictedRecords::Idle(
            ready.into_records(),
            ClosingSummary::new(self.source.stores().clone(), published.namespace()),
        )
    }

    /// Close every evicted generation nothing uses any more, releasing its
    /// charge. Runs on the blocking pool.
    fn poll_draining(&self) {
        match Residency::poll_draining(&self.residency) {
            Ok(0) => {}
            Ok(_) => self.signal.notify(),
            Err(error) => {
                tracing::warn!(error = %error, "space store ledger refused a closed generation");
                self.signal.notify();
            }
        }
    }

    /// Record that `key` failed its repair check and take its slot out of
    /// the map: from now on the space is answered from the record, so it
    /// neither holds a slot nor re-runs the check on its next request. At most
    /// [`FaultRecords::LIMIT`] records are kept; the oldest beyond that is
    /// forgotten and its next request runs the check again.
    fn remember_fault(&self, key: SlotKey, detail: &str) {
        self.faults.lock().insert(key, detail);
        let mut slots = self.slots.lock();
        if slots
            .get(&key)
            .is_some_and(|slot| slot.phase() == SlotPhase::RepairFaulted)
        {
            slots.remove(&key);
        }
    }

    /// The refusal for `key` when its repair check already failed.
    fn repair_fault_of(&self, key: SlotKey) -> Option<OpError> {
        self.faults
            .lock()
            .detail(&key)
            .map(|detail| OpError::SpaceRepairFaulted {
                detail: detail.to_string(),
            })
    }

    /// Take a slot whose open failed out of the map, unless the map already
    /// holds another slot for the key.
    fn forget(&self, key: SlotKey, slot: &Arc<Slot<J>>) {
        let mut slots = self.slots.lock();
        if slots.get(&key).is_some_and(|held| Arc::ptr_eq(held, slot)) {
            slots.remove(&key);
        }
    }

    /// Fold one cold open's duration into the average. Only openers update
    /// it, and a lost update between two concurrent openers only delays the
    /// average by one sample.
    fn record_open(&self, took: Duration) {
        let sample = u64::try_from(took.as_micros()).unwrap_or(u64::MAX);
        let average = self.open_ewma_us.load(Ordering::Relaxed);
        let next = if average == 0 {
            sample
        } else if sample >= average {
            average + (sample - average) / OPEN_EWMA_WEIGHT
        } else {
            average - (average - sample) / OPEN_EWMA_WEIGHT
        };
        self.open_ewma_us.store(next, Ordering::Relaxed);
    }

    /// No space can be made resident in time: retry after about one cold
    /// open.
    fn residency_full(&self) -> OpError {
        let average_ms = self.open_ewma_us.load(Ordering::Relaxed).div_ceil(1_000);
        let retry_after_ms = average_ms.clamp(RESIDENCY_RETRY_FLOOR_MS, RESIDENCY_RETRY_CEILING_MS);
        OpError::SpaceWriteBackpressure {
            cause: BackpressureCause::ResidencyFull,
            retry_after_ms: NonZeroU32::new(u32::try_from(retry_after_ms).unwrap_or(u32::MAX))
                .unwrap_or(NonZeroU32::MAX),
        }
    }

    /// The slot of `key` when the map holds one.
    pub fn slot(&self, key: SlotKey) -> Option<Arc<Slot<J>>> {
        self.slots.lock().get(&key).cloned()
    }
}

/// The background seat once `ticket` reaches the head of its line, or a
/// [`BackpressureCause::QueueFull`] refusal when it has not by `until`.
/// Dropping the wait leaves the line, handing on a seat already handed to
/// it.
async fn wait_in_line(
    mut ticket: SeatTicket,
    until: Instant,
) -> Result<BackgroundSeat, Backpressure> {
    if let Some(seat) = ticket.try_take() {
        return Ok(seat);
    }
    futures_lite::future::or(
        ticket.handed(),
        glommio::timer::sleep(until.saturating_duration_since(Instant::now())),
    )
    .await;
    ticket.settle()
}

/// Wait until `released` resolves or `until` passes.
async fn wait_for_release(released: flume::Receiver<()>, until: Instant) {
    futures_lite::future::or(
        async {
            let _ = released.recv_async().await;
        },
        glommio::timer::sleep(until.saturating_duration_since(Instant::now())),
    )
    .await;
}

fn ledger_refusal(error: SpaceStoreBudgetError) -> OpError {
    OpError::Internal(format!("space store ledger: {error}"))
}

/// One caller's place among those waiting for a cold open.
struct WaiterSeat<'a>(&'a AtomicUsize);

impl<'a> WaiterSeat<'a> {
    fn take(waiters: &'a AtomicUsize, limit: usize) -> Option<Self> {
        waiters
            .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                (held < limit).then_some(held + 1)
            })
            .ok()
            .map(|_| Self(waiters))
    }
}

impl Drop for WaiterSeat<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

/// The caller opening one slot. Dropped without publishing, it takes the
/// slot out of the map and returns it to cold, waking every waiter.
struct Opener<J: LaneWork> {
    registry: Arc<SpaceRegistry<J>>,
    key: SlotKey,
    slot: Arc<Slot<J>>,
    ticket: Option<OpenTicket<Resident<J>>>,
    expected: Option<SpaceIdentity>,
}

/// How one open attempt ended.
enum Attempt<J: LaneWork> {
    Published(Arc<Slot<J>>, Arc<PublishedRead>),
    /// No room yet; the opener keeps the slot and may try again.
    Exhausted(Opener<J>),
    Failed(AdmissionRefusal),
}

impl<J: LaneWork> Opener<J> {
    /// One open attempt, on the blocking pool.
    fn attempt(mut self) -> Attempt<J> {
        let opened = self.registry.open_blocking(self.key, self.expected);
        let Some(ticket) = self.ticket.take() else {
            return Attempt::Failed(
                OpError::Internal("a space slot opener lost its ticket".into()).into(),
            );
        };
        match opened {
            Ok(opened) => {
                let (ready, published) = opened.into_parts();
                let publication = self.registry.publication.lock();
                if self.registry.closing.load(Ordering::SeqCst) {
                    let mut residency = self.registry.residency.lock();
                    residency.leave_ring(&self.key);
                    if let Err((records, error)) =
                        residency.begin_drain(EvictedRecords::Held(ready.into_records()))
                    {
                        tracing::warn!(
                            error = %error,
                            space_id = %records.identity().space().0,
                            "space store ledger refused an unpublished generation"
                        );
                    }
                    drop(residency);
                    drop(published);
                    drop(publication);
                    self.registry.poll_draining();
                    return Attempt::Failed(AdmissionRefusal::Closing);
                }
                let published = published.signalled(Arc::clone(&self.registry.signal));
                let slot = Arc::clone(&self.slot);
                let published = ticket.publish(ready, published);
                self.registry.generation_hooks.admitted(
                    self.key,
                    ResidentIdentity {
                        space: published.identity(),
                        slot: Arc::downgrade(&slot),
                    },
                );
                Attempt::Published(slot, published)
            }
            Err(OpenFailure::Exhausted) => {
                self.ticket = Some(ticket);
                Attempt::Exhausted(self)
            }
            Err(OpenFailure::RepairFault(detail)) => {
                ticket.repair_fault(detail.clone());
                self.registry.remember_fault(self.key, &detail);
                Attempt::Failed(OpError::SpaceRepairFaulted { detail }.into())
            }
            Err(OpenFailure::Refused(error)) => {
                self.ticket = Some(ticket);
                Attempt::Failed(error.into())
            }
        }
    }
}

impl<J: LaneWork> Drop for Opener<J> {
    fn drop(&mut self) {
        if let Some(ticket) = self.ticket.take() {
            self.registry.forget(self.key, &self.slot);
            drop(ticket);
        }
    }
}

/// Spaces whose repair check failed, each with the check's detail, oldest
/// first. One record is the key and the detail text, a few hundred bytes, so
/// a shard keeps far more of them than it could keep faulted slots.
#[derive(Default)]
struct FaultRecords {
    order: VecDeque<SlotKey>,
    detail: HashMap<SlotKey, Arc<str>>,
}

impl FaultRecords {
    /// Records one shard keeps; beyond it the oldest is forgotten.
    const LIMIT: usize = 4096;

    fn insert(&mut self, key: SlotKey, detail: &str) {
        if self.detail.insert(key, Arc::from(detail)).is_none() {
            self.order.push_back(key);
        }
        while self.order.len() > Self::LIMIT {
            if let Some(oldest) = self.order.pop_front() {
                self.detail.remove(&oldest);
                tracing::debug!(
                    "repair-fault record forgotten: the shard keeps its newest records"
                );
            }
        }
    }

    fn detail(&self, key: &SlotKey) -> Option<Arc<str>> {
        self.detail.get(key).cloned()
    }

    fn len(&self) -> usize {
        self.detail.len()
    }
}
