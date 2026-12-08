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
//! Lock order: the slot map, then the residency ledger, then a slot's state.
//! None of them is held across I/O on an executor thread or an `.await`.

mod hints;
mod metrics;
mod open;
mod residency;
mod slot;
#[cfg(test)]
mod tests;
mod write_lane;

use std::collections::HashMap;
use std::marker::PhantomData;
use std::num::NonZeroU32;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::{NamespaceId, SpaceId};
use brain_ops::{BackpressureCause, OpError};
use brain_planner::executor::{
    ResidentSpaceRecords, SpaceReadCapacity, SpaceStoreAdmission, SpaceStoreBudgetError,
    SpaceStoreOpenAttempt, SpaceStoreResource,
};
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;

use super::custody::CustodyCache;
use super::errors::{owner_faulted, unavailable};

#[expect(unused_imports)]
pub use hints::{HintObservation, HintSnapshot, HintStores, SpaceWorkHints};
pub use metrics::{RegistryMetrics, RegistryReport, ReportPhase, SlotCensus};
pub use open::{open_slot, OpenFailure, OpenedSlot, SlotSource};
#[cfg_attr(test, expect(unused_imports))]
pub use residency::{Drain, Evictable, RegistryBounds, Residency};
#[expect(unused_imports)]
pub use slot::{
    OpenTicket, OpenTurn, OpenWait, PublishedRead, ReadySlot, SlotFault, SlotKind, SlotPhase,
    SlotRead, SlotReadError, SlotState, SpaceSlot,
};
#[expect(unused_imports)]
pub use write_lane::{Backpressure, JobClass, LaneAdmission, LaneLoad, LaneWork, WriteLane};

/// The first pause of an open that waits for residency to free.
const FIRST_RESIDENCY_PAUSE: Duration = Duration::from_millis(1);

/// The longest pause between two attempts of an open that waits for
/// residency to free.
const MAX_RESIDENCY_PAUSE: Duration = Duration::from_millis(16);

/// The shortest and longest retry hints a full registry gives.
const RESIDENCY_RETRY_FLOOR_MS: u64 = 5;
const RESIDENCY_RETRY_CEILING_MS: u64 = 5_000;

/// Each cold open moves the open-time average by 1/8 of its distance from it.
const OPEN_EWMA_WEIGHT: u64 = 8;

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

type Slot<J> = SpaceSlot<Resident<J>>;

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
    Draining(brain_planner::executor::DrainingSpaceRecords),
}

impl Drain for EvictedRecords {
    fn identity(&self) -> SpaceIdentity {
        match self {
            Self::Held(records) => records.identity(),
            Self::Draining(records) => records.identity(),
        }
    }

    fn try_close(self) -> Result<(), Self> {
        let draining = match self {
            Self::Held(records) => match Arc::try_unwrap(records) {
                Ok(records) => records.begin_close(),
                Err(records) => return Err(Self::Held(records)),
            },
            Self::Draining(records) => records,
        };
        draining.try_close().map(drop).map_err(Self::Draining)
    }
}

/// One shard's resident spaces, keyed by (namespace, space).
pub struct SpaceRegistry<J: LaneWork> {
    slots: Mutex<HashMap<SlotKey, Arc<Slot<J>>>>,
    residency: Mutex<Residency<SlotKey, EvictedRecords>>,
    custody: CustodyCache,
    source: SlotSource,
    bounds: RegistryBounds,
    read_capacity: SpaceReadCapacity,
    metrics: Arc<RegistryMetrics>,
    /// Callers waiting for another caller's cold open, across every slot.
    open_waiters: AtomicUsize,
    /// Average cold-open time, in microseconds.
    open_ewma_us: AtomicU64,
}

#[cfg_attr(not(test), expect(dead_code))]
impl<J: LaneWork> SpaceRegistry<J> {
    /// A registry with no resident space. Refused when `bounds` describe no
    /// usable budget or read lane.
    pub fn new(
        source: SlotSource,
        custody: CustodyCache,
        bounds: RegistryBounds,
    ) -> Result<Self, OpError> {
        let read_capacity = bounds
            .read_capacity()
            .map_err(|error| OpError::Internal(format!("space read capacity: {error}")))?;
        let residency = Residency::new(&bounds)
            .map_err(|error| OpError::Internal(format!("space store budget: {error}")))?;
        Ok(Self {
            slots: Mutex::new(HashMap::new()),
            residency: Mutex::new(residency),
            custody,
            source,
            bounds,
            read_capacity,
            metrics: Arc::default(),
            open_waiters: AtomicUsize::new(0),
            open_ewma_us: AtomicU64::new(0),
        })
    }

    pub fn custody(&self) -> &CustodyCache {
        &self.custody
    }

    /// The slot's published read, opening it from cold if no caller is. A
    /// caller that finds another caller opening it waits for that open.
    /// Answered with [`BackpressureCause::ResidencyFull`] when no space can be
    /// evicted to make room, or the open does not end, before `deadline`.
    pub async fn published(
        self: &Arc<Self>,
        key: SlotKey,
        deadline: Instant,
    ) -> Result<Arc<PublishedRead>, OpError> {
        loop {
            let SlotTurn { slot, turn } = self.turn(key)?;
            match turn {
                OpenTurn::Published(published) => return Ok(published),
                OpenTurn::Open(ticket) => return self.open(key, slot, ticket, deadline).await,
                OpenTurn::Wait(wait) => {
                    drop(slot);
                    self.wait_for_open(wait, deadline).await?;
                }
                OpenTurn::Faulted(_) => return Err(owner_faulted()),
                OpenTurn::RepairFaulted(detail) => return Err(unavailable(detail)),
                OpenTurn::Closing => {
                    return Err(OpError::Internal(
                        "an evicted space slot is still in the registry".into(),
                    ))
                }
            }
        }
    }

    /// The published read of a slot that is already resident; never opens.
    pub fn resident(&self, key: SlotKey) -> Option<Arc<PublishedRead>> {
        self.slots.lock().get(&key)?.published()
    }

    /// The registry's slots by state and its counters, as they stand.
    pub fn report(&self) -> RegistryReport {
        let mut census = SlotCensus::default();
        for slot in self.slots.lock().values() {
            census.count(slot.phase(), slot.lane().load());
        }
        census.reserve(self.residency.lock().reserved().cache_bytes());
        self.metrics.report(census)
    }

    /// The slot of `key`, created cold when absent, and the caller's next
    /// step. Deciding under the map lock means a slot removed from the map is
    /// never opened again.
    fn turn(&self, key: SlotKey) -> Result<SlotTurn<J>, OpError> {
        let mut slots = self.slots.lock();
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
            return Err(self.residency_full());
        }
        let lane = WriteLane::new(self.bounds.lane_depth(), Arc::clone(&self.metrics));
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
    /// pauses and tries again until `deadline`. A failed open leaves nothing
    /// charged and takes the slot out of the map; a repair fault latches it.
    /// Each attempt finishes on the blocking pool even when the caller stops
    /// waiting, so a generation that opened is always published or released.
    async fn open(
        self: &Arc<Self>,
        key: SlotKey,
        slot: Arc<Slot<J>>,
        ticket: OpenTicket<Resident<J>>,
        deadline: Instant,
    ) -> Result<Arc<PublishedRead>, OpError> {
        let mut opener = Opener {
            registry: Arc::clone(self),
            key,
            slot,
            ticket: Some(ticket),
        };
        let mut pause = FIRST_RESIDENCY_PAUSE;
        loop {
            let started = Instant::now();
            let attempt = glommio::executor()
                .spawn_blocking(move || opener.attempt())
                .await;
            match attempt {
                Attempt::Published(published) => {
                    self.record_open(started.elapsed());
                    return Ok(published);
                }
                Attempt::Failed(error) => return Err(error),
                Attempt::Exhausted(waiting) if Instant::now() + pause < deadline => {
                    opener = waiting;
                    glommio::timer::sleep(pause).await;
                    pause = (pause * 2).min(MAX_RESIDENCY_PAUSE);
                }
                Attempt::Exhausted(waiting) => {
                    drop(waiting);
                    return Err(self.residency_full());
                }
            }
        }
    }

    /// One attempt at opening `key`, on the blocking pool: close what has
    /// drained, select and charge the generation, evicting to make room,
    /// then open it.
    fn open_blocking(&self, key: SlotKey) -> Result<OpenedSlot, OpenFailure> {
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
            |identity| {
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
                Ok(SpaceStoreAdmission::Opening | SpaceStoreAdmission::Resident) => {
                    return Err(OpenFailure::Refused(OpError::Internal(
                        "space generation is already charged to another slot".into(),
                    )))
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

    /// Evict one idle, unreferenced slot chosen by CLOCK: withdraw its read
    /// and start draining its records. Returns whether a slot was evicted.
    fn evict_one(&self) -> bool {
        let victims: Vec<Arc<Slot<J>>> = {
            let mut slots = self.slots.lock();
            let keys = self.residency.lock().victims(1, |key| slots.get(key));
            keys.iter().filter_map(|key| slots.remove(key)).collect()
        };
        let mut evicted = false;
        for victim in victims {
            let Some(ready) = victim.begin_close() else {
                continue;
            };
            let records = EvictedRecords::Held(ready.into_records());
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
        }
        evicted
    }

    /// Close every evicted generation nothing uses any more, releasing its
    /// charge. Runs on the blocking pool.
    fn poll_draining(&self) {
        if let Err(error) = Residency::poll_draining(&self.residency) {
            tracing::warn!(error = %error, "space store ledger refused a closed generation");
        }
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
        self.metrics.backpressure(BackpressureCause::ResidencyFull);
        let average_ms = self.open_ewma_us.load(Ordering::Relaxed).div_ceil(1_000);
        let retry_after_ms = average_ms.clamp(RESIDENCY_RETRY_FLOOR_MS, RESIDENCY_RETRY_CEILING_MS);
        OpError::SpaceWriteBackpressure {
            cause: BackpressureCause::ResidencyFull,
            retry_after_ms: NonZeroU32::new(u32::try_from(retry_after_ms).unwrap_or(u32::MAX))
                .unwrap_or(NonZeroU32::MAX),
        }
    }

    /// The slot of `key` when the map holds one.
    #[cfg(test)]
    fn slot(&self, key: SlotKey) -> Option<Arc<Slot<J>>> {
        self.slots.lock().get(&key).cloned()
    }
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
}

/// How one open attempt ended.
enum Attempt<J: LaneWork> {
    Published(Arc<PublishedRead>),
    /// No room yet; the opener keeps the slot and may try again.
    Exhausted(Opener<J>),
    Failed(OpError),
}

impl<J: LaneWork> Opener<J> {
    /// One open attempt, on the blocking pool.
    fn attempt(mut self) -> Attempt<J> {
        let opened = self.registry.open_blocking(self.key);
        let Some(ticket) = self.ticket.take() else {
            return Attempt::Failed(OpError::Internal(
                "a space slot opener lost its ticket".into(),
            ));
        };
        match opened {
            Ok(opened) => {
                let (ready, published) = opened.into_parts();
                Attempt::Published(ticket.publish(ready, published))
            }
            Err(OpenFailure::Exhausted) => {
                self.ticket = Some(ticket);
                Attempt::Exhausted(self)
            }
            Err(OpenFailure::RepairFault(detail)) => {
                ticket.repair_fault(detail.clone());
                Attempt::Failed(unavailable(detail))
            }
            Err(OpenFailure::Refused(error)) => {
                self.ticket = Some(ticket);
                Attempt::Failed(error)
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
