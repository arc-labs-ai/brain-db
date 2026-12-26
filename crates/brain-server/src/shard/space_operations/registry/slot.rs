//! One space's slot: its state machine, its published read and its write
//! lane.
//!
//! A slot is opened at most once at a time: the first caller to find it cold
//! becomes its opener and every other caller waits for that open to end.
//! While the slot is ready, its [`PublishedRead`] is served lock-free; it is
//! withdrawn the moment the slot faults or starts closing. A faulted slot
//! stays faulted until the shard restarts, because its generation lacks a
//! synced write that only replay can apply. Every transition happens under
//! the slot's state lock, which is never held across I/O or an `.await`.
//!
//! A SPACE_DELETE takes a ready slot to retiring: its read is withdrawn and
//! it is never evicted. Until the delete is durable, aborting it republishes
//! the same read; once durable, its generation is handed out to drain and be
//! erased, and the slot never serves again.
//!
//! A slot whose in-memory state a contained request panic may have left
//! mid-update is distrusted: no caller is handed its published read again,
//! the jobs its lane has not started are refused as retryable, and the next
//! caller reopens the space from its stores once the lane is idle.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwapOption;
use brain_core::bounds::SlotStoreBounds;
use brain_core::{NamespaceId, RequestId};
use brain_crypto::GenerationBindingId;
use brain_metadata::{GenerationReadKeys, SpacePlacement};
use brain_ops::OpError;
use brain_planner::executor::{
    ResidentSpaceRead, ResidentSpaceRecords, ResidentSpaceRecordsError, ResidentSpaceVectors,
    SpaceAccessError,
};
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;

use super::super::custody::NamespaceCustody;
use super::residency::ResidencySignal;
use super::write_lane::{LaneWork, WriteLane};

/// What a slot holds once open, what it publishes to readers, and the jobs
/// its lane carries.
pub trait SlotKind: 'static {
    type Ready: Send;
    type Published: Send + Sync;
    type Job: LaneWork;
}

/// A slot's state. `Ready` is the only state with a published read.
pub enum SlotState<K: SlotKind> {
    Cold,
    /// One opener holds the sender paired with `done`; when the open ends,
    /// successfully or not, the sender drops and wakes every waiter.
    Opening {
        done: flume::Receiver<()>,
    },
    Ready {
        ready: K::Ready,
        published: Arc<K::Published>,
    },
    /// A synced or uncertain write could not be applied; only restart
    /// reconciles it.
    Faulted(SlotFault),
    /// The repair journal refused this slot's reopen.
    RepairFaulted {
        detail: String,
    },
    /// Evicted: its records are draining and its budget is held until they
    /// close.
    Closing,
    /// A SPACE_DELETE holds the slot: no reader or job is admitted.
    Retiring {
        retirement: SlotRetirement,
        hold: RetiringHold<K>,
    },
}

/// What a retiring slot still holds.
pub enum RetiringHold<K: SlotKind> {
    /// The delete is not yet durable; aborting it republishes `published`.
    Staged {
        ready: K::Ready,
        published: Arc<K::Published>,
    },
    /// The delete is durable and its generation was handed out to drain and
    /// be erased.
    Drained,
}

impl<K: SlotKind> SlotState<K> {
    fn phase(&self) -> SlotPhase {
        match self {
            Self::Cold => SlotPhase::Cold,
            Self::Opening { .. } => SlotPhase::Opening,
            Self::Ready { .. } => SlotPhase::Ready,
            Self::Faulted(_) => SlotPhase::Faulted,
            Self::RepairFaulted { .. } => SlotPhase::RepairFaulted,
            Self::Closing => SlotPhase::Closing,
            Self::Retiring { .. } => SlotPhase::Retiring,
        }
    }
}

/// A slot's state without its contents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotPhase {
    Cold,
    Opening,
    Ready,
    Faulted,
    RepairFaulted,
    Closing,
    Retiring,
}

/// The SPACE_DELETE retiring a slot: the generation it erases and the request
/// that asked for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotRetirement {
    identity: SpaceIdentity,
    request_id: RequestId,
}

impl SlotRetirement {
    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn request_id(&self) -> RequestId {
        self.request_id
    }
}

/// The write that faulted a slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotFault {
    identity: SpaceIdentity,
    request_id: RequestId,
    lsn: Option<Lsn>,
    at_unix_nanos: u64,
}

impl SlotFault {
    /// The fault of `request_id` on `identity`, at `lsn` when its record was
    /// synced, recorded now.
    pub fn new(identity: SpaceIdentity, request_id: RequestId, lsn: Option<Lsn>) -> Self {
        let at_unix_nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |since| {
                u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
            });
        Self {
            identity,
            request_id,
            lsn,
            at_unix_nanos,
        }
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn request_id(&self) -> RequestId {
        self.request_id
    }

    pub fn lsn(&self) -> Option<Lsn> {
        self.lsn
    }

    pub fn at_unix_nanos(&self) -> u64 {
        self.at_unix_nanos
    }
}

/// One resident space: its state, its published read, and its write lane.
pub struct SpaceSlot<K: SlotKind> {
    state: Mutex<SlotState<K>>,
    published: ArcSwapOption<K::Published>,
    lane: WriteLane<K::Job>,
    referenced: AtomicBool,
    distrusted: AtomicBool,
}

/// What a caller does next with a slot it wants to read or write.
pub enum OpenTurn<K: SlotKind> {
    /// The slot is ready; use this published read.
    Published(Arc<K::Published>),
    /// The caller is the slot's only opener.
    Open(OpenTicket<K>),
    /// Another caller is opening the slot; wait, then ask again.
    Wait(OpenWait),
    Faulted(SlotFault),
    RepairFaulted(String),
    Closing,
    /// The space is being deleted.
    Retiring(SlotRetirement),
    /// The ready slot is distrusted; the caller withdraws it once its lane
    /// is idle and opens the space afresh.
    Reopen,
}

impl<K: SlotKind> SpaceSlot<K> {
    /// A cold slot whose writes go through `lane`.
    pub fn new(lane: WriteLane<K::Job>) -> Self {
        Self {
            state: Mutex::new(SlotState::Cold),
            published: ArcSwapOption::empty(),
            lane,
            referenced: AtomicBool::new(false),
            distrusted: AtomicBool::new(false),
        }
    }

    pub fn lane(&self) -> &WriteLane<K::Job> {
        &self.lane
    }

    /// The published read when the slot is ready, without taking any lock.
    /// Marks the slot recently used.
    pub fn published(&self) -> Option<Arc<K::Published>> {
        let published = self.published.load_full();
        if published.is_some() {
            self.referenced.store(true, Ordering::Relaxed);
        }
        published
    }

    /// `inspect` of the published read when the slot is ready, without
    /// taking any lock or marking the slot used.
    pub fn inspect_published<T>(&self, inspect: impl FnOnce(&K::Published) -> T) -> Option<T> {
        self.published.load().as_deref().map(inspect)
    }

    pub fn phase(&self) -> SlotPhase {
        self.state.lock().phase()
    }

    /// The write that faulted the slot, while it is faulted.
    pub fn current_fault(&self) -> Option<SlotFault> {
        match &*self.state.lock() {
            SlotState::Faulted(fault) => Some(*fault),
            _ => None,
        }
    }

    /// Stop trusting the slot's in-memory state: its published read is
    /// withdrawn from every new caller now and never published again, and
    /// the next caller reopens the space from its stores. Readers that
    /// already loaded the read keep it until they finish.
    pub fn distrust(&self) {
        let _state = self.state.lock();
        self.distrusted.store(true, Ordering::Release);
        self.published.store(None);
    }

    /// Whether [`Self::distrust`] was called on this slot.
    pub fn distrusted(&self) -> bool {
        self.distrusted.load(Ordering::Acquire)
    }

    /// Whether the slot was used since the last call, clearing the mark.
    pub fn take_referenced(&self) -> bool {
        self.referenced.swap(false, Ordering::Relaxed)
    }

    /// Decide the caller's next step. A cold slot makes the caller its opener.
    pub fn begin_open(self: &Arc<Self>) -> OpenTurn<K> {
        let mut state = self.state.lock();
        match &*state {
            SlotState::Ready { .. } if self.distrusted() => OpenTurn::Reopen,
            SlotState::Ready { published, .. } => {
                self.referenced.store(true, Ordering::Relaxed);
                OpenTurn::Published(Arc::clone(published))
            }
            SlotState::Opening { done } => OpenTurn::Wait(OpenWait(done.clone())),
            SlotState::Faulted(fault) => OpenTurn::Faulted(*fault),
            SlotState::RepairFaulted { detail } => OpenTurn::RepairFaulted(detail.clone()),
            SlotState::Closing => OpenTurn::Closing,
            SlotState::Retiring { retirement, .. } => OpenTurn::Retiring(*retirement),
            SlotState::Cold => {
                let (sender, done) = flume::bounded(0);
                *state = SlotState::Opening { done };
                OpenTurn::Open(OpenTicket {
                    slot: Arc::clone(self),
                    _done: sender,
                })
            }
        }
    }

    /// Replace the published read of a ready slot with `next(current)`.
    /// Readers that already loaded the current one keep it. Returns `false`,
    /// publishing nothing, when the slot is not ready.
    pub fn advance(&self, next: impl FnOnce(&K::Published) -> K::Published) -> bool {
        let mut state = self.state.lock();
        let SlotState::Ready { published, .. } = &mut *state else {
            return false;
        };
        let advanced = Arc::new(next(published));
        *published = Arc::clone(&advanced);
        if !self.distrusted() {
            self.published.store(Some(advanced));
        }
        true
    }

    /// `view` of what a ready slot holds; `None` in any other state. Runs
    /// under the slot's state lock, so `view` only copies out.
    pub fn with_ready<T>(&self, view: impl FnOnce(&K::Ready) -> T) -> Option<T> {
        match &*self.state.lock() {
            SlotState::Ready { ready, .. } => Some(view(ready)),
            _ => None,
        }
    }

    /// Fault a ready slot, or one whose retirement is not yet durable:
    /// withdraw its read and hand back its contents and the read it
    /// published. `None` in any other state; an earlier fault is kept.
    pub fn fault(&self, fault: SlotFault) -> Option<(K::Ready, Arc<K::Published>)> {
        let mut state = self.state.lock();
        let holds_contents = matches!(
            *state,
            SlotState::Ready { .. }
                | SlotState::Retiring {
                    hold: RetiringHold::Staged { .. },
                    ..
                }
        );
        if !holds_contents {
            return None;
        }
        self.published.store(None);
        match std::mem::replace(&mut *state, SlotState::Faulted(fault)) {
            SlotState::Ready { ready, published }
            | SlotState::Retiring {
                hold: RetiringHold::Staged { ready, published },
                ..
            } => Some((ready, published)),
            _ => None,
        }
    }

    /// Fault a slot whose durable retirement could not finish erasing its
    /// generation; only replay at restart completes it. `false` when the
    /// slot's generation was not handed out to retire.
    pub fn fault_retired(&self, fault: SlotFault) -> bool {
        let mut state = self.state.lock();
        if !matches!(
            *state,
            SlotState::Retiring {
                hold: RetiringHold::Drained,
                ..
            }
        ) {
            return false;
        }
        *state = SlotState::Faulted(fault);
        true
    }

    /// Start closing a ready slot for eviction: withdraw its read and hand
    /// back its contents and the read it published, to drain. A slot in any
    /// other state is never evicted.
    pub fn begin_close(&self) -> Option<(K::Ready, Arc<K::Published>)> {
        let mut state = self.state.lock();
        if !matches!(*state, SlotState::Ready { .. }) {
            return None;
        }
        self.published.store(None);
        match std::mem::replace(&mut *state, SlotState::Closing) {
            SlotState::Ready { ready, published } => Some((ready, published)),
            _ => None,
        }
    }

    /// Start retiring a ready slot for `request_id`'s SPACE_DELETE of the
    /// generation `identity` names in its published read: withdraw the read
    /// from new callers and keep the contents until the delete is durable or
    /// aborted. A retiring slot is never evicted. `None` when the slot is not
    /// ready.
    pub fn begin_retire(
        &self,
        request_id: RequestId,
        identity: impl FnOnce(&K::Published) -> SpaceIdentity,
    ) -> Option<SlotRetirement> {
        let mut state = self.state.lock();
        let SlotState::Ready { published, .. } = &*state else {
            return None;
        };
        let retirement = SlotRetirement {
            identity: identity(published),
            request_id,
        };
        self.published.store(None);
        match std::mem::replace(&mut *state, SlotState::Cold) {
            SlotState::Ready { ready, published } => {
                *state = SlotState::Retiring {
                    retirement,
                    hold: RetiringHold::Staged { ready, published },
                };
                Some(retirement)
            }
            other => {
                *state = other;
                None
            }
        }
    }

    /// The delete never became durable: the slot is ready again and
    /// republishes the read it withdrew, returned here. `None` when the slot
    /// is not retiring or its retirement is already durable.
    #[cfg_attr(not(test), expect(dead_code))]
    pub fn abort_retire(&self) -> Option<Arc<K::Published>> {
        let mut state = self.state.lock();
        if !matches!(
            *state,
            SlotState::Retiring {
                hold: RetiringHold::Staged { .. },
                ..
            }
        ) {
            return None;
        }
        match std::mem::replace(&mut *state, SlotState::Cold) {
            SlotState::Retiring {
                hold: RetiringHold::Staged { ready, published },
                ..
            } => {
                if !self.distrusted() {
                    self.published.store(Some(Arc::clone(&published)));
                }
                *state = SlotState::Ready {
                    ready,
                    published: Arc::clone(&published),
                };
                Some(published)
            }
            other => {
                *state = other;
                None
            }
        }
    }

    /// The delete is durable: hand out the retiring slot's contents and the
    /// read it withdrew, to drain and erase. The slot stays retiring and can
    /// no longer be aborted. `None` when it is not retiring or was already
    /// drained.
    pub fn drain_retiring(&self) -> Option<(SlotRetirement, K::Ready, Arc<K::Published>)> {
        let mut state = self.state.lock();
        let SlotState::Retiring {
            retirement,
            hold: RetiringHold::Staged { .. },
        } = &*state
        else {
            return None;
        };
        let retirement = *retirement;
        match std::mem::replace(
            &mut *state,
            SlotState::Retiring {
                retirement,
                hold: RetiringHold::Drained,
            },
        ) {
            SlotState::Retiring {
                hold: RetiringHold::Staged { ready, published },
                ..
            } => Some((retirement, ready, published)),
            _ => None,
        }
    }

    /// The SPACE_DELETE retiring the slot, if one is.
    pub fn retirement(&self) -> Option<SlotRetirement> {
        match &*self.state.lock() {
            SlotState::Retiring { retirement, .. } => Some(*retirement),
            _ => None,
        }
    }
}

/// The right to open a slot. Publishing makes the slot ready; dropping the
/// ticket without publishing returns the slot to cold. Either way every
/// waiter wakes.
pub struct OpenTicket<K: SlotKind> {
    slot: Arc<SpaceSlot<K>>,
    _done: flume::Sender<()>,
}

impl<K: SlotKind> OpenTicket<K> {
    /// The open succeeded: the slot holds `ready` and serves `published`.
    pub fn publish(self, ready: K::Ready, published: K::Published) -> Arc<K::Published> {
        let published = Arc::new(published);
        let mut state = self.slot.state.lock();
        self.slot.published.store(Some(Arc::clone(&published)));
        *state = SlotState::Ready {
            ready,
            published: Arc::clone(&published),
        };
        published
    }

    /// The repair journal refused the open; the slot refuses every operation
    /// until restart.
    pub fn repair_fault(self, detail: String) {
        *self.slot.state.lock() = SlotState::RepairFaulted { detail };
    }
}

impl<K: SlotKind> Drop for OpenTicket<K> {
    fn drop(&mut self) {
        let mut state = self.slot.state.lock();
        if matches!(*state, SlotState::Opening { .. }) {
            *state = SlotState::Cold;
        }
    }
}

/// A wait for another caller's open to end.
pub struct OpenWait(flume::Receiver<()>);

impl OpenWait {
    /// Resolves when the opener publishes, fails or is dropped. Nothing is
    /// ever sent: the opener's sender dropping is the signal.
    pub async fn ended(self) {
        match self.0.recv_async().await {
            Ok(()) | Err(flume::RecvError::Disconnected) => {}
        }
    }
}

/// What a ready slot holds: the unique owner of its records and its
/// namespace's custody.
pub struct ReadySlot {
    records: Arc<ResidentSpaceRecords>,
    custody: NamespaceCustody,
}

impl ReadySlot {
    pub fn new(records: Arc<ResidentSpaceRecords>, custody: NamespaceCustody) -> Self {
        Self { records, custody }
    }

    /// Returns the shared records for this resident space.
    pub fn records(&self) -> &Arc<ResidentSpaceRecords> {
        &self.records
    }

    pub fn custody(&self) -> &NamespaceCustody {
        &self.custody
    }

    /// The records, for draining once the slot is closing.
    pub fn into_records(self) -> Arc<ResidentSpaceRecords> {
        self.records
    }

    /// The records and the namespace custody, for a retiring generation.
    pub fn into_parts(self) -> (Arc<ResidentSpaceRecords>, NamespaceCustody) {
        (self.records, self.custody)
    }
}

/// A ready slot's view for readers: the generation it serves, its records,
/// read keys and warm vector indexes, and how far its lane has applied. Each
/// finished lane job publishes a new one sharing the same warm indexes, which
/// drop with the generation's last published read.
#[derive(Clone)]
pub struct PublishedRead {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    placement: SpacePlacement,
    binding: GenerationBindingId,
    records: Arc<ResidentSpaceRecords>,
    keys: Arc<GenerationReadKeys>,
    vectors: Arc<ResidentSpaceVectors>,
    applied_lsn: Lsn,
    epoch: u64,
    withdrawal: WithdrawGuard,
}

/// Whether a generation's slot has stopped publishing it, shared by every
/// published read and reader of that generation. Once withdrawn, each of
/// them wakes the registry's cold opens as it drops, so an open waiting for
/// the generation's charge to free retries when its last reader ends.
struct Withdrawal {
    withdrawn: AtomicBool,
    signal: Option<Arc<ResidencySignal>>,
}

/// One handle on a generation's [`Withdrawal`]. Declared last in its owner,
/// so it drops after the owner's records and permit.
#[derive(Clone)]
struct WithdrawGuard(Arc<Withdrawal>);

impl WithdrawGuard {
    fn new(signal: Option<Arc<ResidencySignal>>) -> Self {
        Self(Arc::new(Withdrawal {
            withdrawn: AtomicBool::new(false),
            signal,
        }))
    }
}

impl Drop for WithdrawGuard {
    fn drop(&mut self) {
        if self.0.withdrawn.load(Ordering::Acquire) {
            if let Some(signal) = &self.0.signal {
                signal.notify();
            }
        }
    }
}

/// Why a published read admitted no reader.
#[derive(Debug, thiserror::Error)]
pub enum SlotReadError {
    /// The generation is closing; resolve the slot's published read again.
    #[error("space generation is draining")]
    Draining,
    /// The generation refused a reader it should have admitted.
    #[error("space generation refused a read: {0}")]
    Refused(ResidentSpaceRecordsError),
}

impl From<SlotReadError> for OpError {
    fn from(error: SlotReadError) -> Self {
        match error {
            SlotReadError::Draining => OpError::space_records(
                ResidentSpaceRecordsError::Access(SpaceAccessError::Draining),
                OpError::RecallRecords,
            ),
            SlotReadError::Refused(_) => OpError::Internal(error.to_string()),
        }
    }
}

impl PublishedRead {
    /// The first published read of a freshly opened generation, with cold
    /// warm vector indexes sized by `store`.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        placement: SpacePlacement,
        binding: GenerationBindingId,
        records: Arc<ResidentSpaceRecords>,
        keys: Arc<GenerationReadKeys>,
        store: SlotStoreBounds,
        applied_lsn: Lsn,
    ) -> Self {
        Self {
            identity,
            namespace,
            placement,
            binding,
            records,
            keys,
            vectors: ResidentSpaceVectors::new(identity, store),
            applied_lsn,
            epoch: 0,
            withdrawal: WithdrawGuard::new(None),
        }
    }

    /// This read, waking `signal` once its generation is withdrawn and each
    /// of its read handles drops.
    pub fn signalled(self, signal: Arc<ResidencySignal>) -> Self {
        Self {
            withdrawal: WithdrawGuard::new(Some(signal)),
            ..self
        }
    }

    /// The slot stopped publishing this generation.
    pub fn withdraw(&self) {
        self.withdrawal.0.withdrawn.store(true, Ordering::Release);
    }

    /// The generation's records, for its single writer.
    pub fn records(&self) -> &Arc<ResidentSpaceRecords> {
        &self.records
    }

    pub fn identity(&self) -> SpaceIdentity {
        self.identity
    }

    pub fn namespace(&self) -> NamespaceId {
        self.namespace
    }

    pub fn placement(&self) -> SpacePlacement {
        self.placement
    }

    pub fn binding(&self) -> GenerationBindingId {
        self.binding
    }

    /// The last LSN this slot applied.
    pub fn applied_lsn(&self) -> Lsn {
        self.applied_lsn
    }

    /// Lane jobs finished since the slot opened.
    #[cfg(test)]
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn keys(&self) -> &Arc<GenerationReadKeys> {
        &self.keys
    }

    /// The generation's warm memory and entity vector indexes.
    pub fn vectors(&self) -> &Arc<ResidentSpaceVectors> {
        &self.vectors
    }

    /// The published read after one more lane job applied through
    /// `applied_lsn`.
    pub fn advanced(&self, applied_lsn: Lsn) -> Self {
        Self {
            applied_lsn,
            epoch: self.epoch + 1,
            ..self.clone()
        }
    }

    /// Admit one reader. Callers hold the [`SlotRead`], never the published
    /// read, across blocking work.
    pub fn read(&self) -> Result<SlotRead, SlotReadError> {
        match self.records.try_read(self.identity) {
            Ok(read) => Ok(SlotRead {
                read,
                keys: Arc::clone(&self.keys),
                _withdrawal: self.withdrawal.clone(),
            }),
            Err(ResidentSpaceRecordsError::Access(SpaceAccessError::Draining)) => {
                Err(SlotReadError::Draining)
            }
            Err(refused) => Err(SlotReadError::Refused(refused)),
        }
    }
}

/// One admitted reader of a slot's generation and its read keys. Clones share
/// the one read permit, which frees with the last clone.
#[derive(Clone)]
pub struct SlotRead {
    read: ResidentSpaceRead,
    keys: Arc<GenerationReadKeys>,
    _withdrawal: WithdrawGuard,
}

impl SlotRead {
    pub fn records(&self) -> &ResidentSpaceRead {
        &self.read
    }

    pub fn keys(&self) -> &GenerationReadKeys {
        &self.keys
    }
}

#[cfg(test)]
mod tests {
    use std::thread;
    use std::time::Duration;

    use futures_lite::future::block_on;

    use super::super::write_lane::ForegroundOrder;
    use super::*;

    struct NoWork;

    impl LaneWork for NoWork {
        fn refuse(self, _refusal: OpError) {}

        fn foreground_order(&self) -> ForegroundOrder {
            ForegroundOrder::AdmissionOrder
        }
    }

    /// A slot whose contents are plain numbers: no generation is opened.
    struct Fake;

    impl SlotKind for Fake {
        type Ready = u32;
        type Published = u64;
        type Job = NoWork;
    }

    fn slot() -> Arc<SpaceSlot<Fake>> {
        let lane = WriteLane::new(Arc::default(), std::num::NonZeroUsize::MIN, Arc::default());
        Arc::new(SpaceSlot::new(lane))
    }

    fn ticket(slot: &Arc<SpaceSlot<Fake>>) -> OpenTicket<Fake> {
        match slot.begin_open() {
            OpenTurn::Open(ticket) => ticket,
            _ => panic!("expected to become the opener"),
        }
    }

    fn ready(value: u32, published: u64) -> Arc<SpaceSlot<Fake>> {
        let slot = slot();
        ticket(&slot).publish(value, published);
        slot
    }

    fn identity() -> SpaceIdentity {
        SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_bytes([8; 16])),
            uuid::Uuid::from_bytes([9; 16]),
        )
        .unwrap()
    }

    fn delete_request() -> RequestId {
        RequestId(uuid::Uuid::from_bytes([2; 16]))
    }

    fn retire(slot: &SpaceSlot<Fake>, identity: SpaceIdentity) -> SlotRetirement {
        slot.begin_retire(delete_request(), |_| identity).unwrap()
    }

    fn fault() -> SlotFault {
        SlotFault::new(
            identity(),
            RequestId(uuid::Uuid::from_bytes([1; 16])),
            Some(Lsn(42)),
        )
    }

    #[test]
    fn published_read_round_trips_through_the_swap() {
        let slot = slot();
        assert!(slot.published().is_none());
        assert_eq!(slot.phase(), SlotPhase::Cold);
        assert!(!slot.take_referenced());
        assert!(slot.lane().is_idle());

        let published = ticket(&slot).publish(3, 70);
        assert_eq!(*published, 70);
        assert_eq!(slot.phase(), SlotPhase::Ready);
        let loaded = slot.published().unwrap();
        assert!(Arc::ptr_eq(&loaded, &published));
        assert!(slot.take_referenced());
        assert!(!slot.take_referenced());

        assert!(slot.advance(|current| current + 1));
        assert_eq!(*slot.published().unwrap(), 71);
        assert_eq!(*loaded, 70, "a loaded read keeps its own version");
        match slot.begin_open() {
            OpenTurn::Published(current) => assert_eq!(*current, 71),
            _ => panic!("expected the advanced read"),
        }
    }

    #[test]
    fn one_opener_while_others_wait_for_it() {
        let slot = slot();
        let opener = ticket(&slot);
        assert_eq!(slot.phase(), SlotPhase::Opening);

        let waiters: Vec<_> = (0..4)
            .map(|_| {
                let OpenTurn::Wait(wait) = slot.begin_open() else {
                    panic!("expected to wait for the opener");
                };
                let slot = Arc::clone(&slot);
                thread::spawn(move || {
                    block_on(wait.ended());
                    match slot.begin_open() {
                        OpenTurn::Published(published) => *published,
                        _ => panic!("expected the published read after the open"),
                    }
                })
            })
            .collect();

        thread::sleep(Duration::from_millis(20));
        opener.publish(1, 11);
        for waiter in waiters {
            assert_eq!(waiter.join().unwrap(), 11);
        }
    }

    #[test]
    fn dropped_opener_returns_the_slot_to_cold_and_wakes_waiters() {
        let slot = slot();
        let opener = ticket(&slot);
        let OpenTurn::Wait(wait) = slot.begin_open() else {
            panic!("expected to wait for the opener");
        };
        let waiter = thread::spawn(move || block_on(wait.ended()));

        drop(opener);
        waiter.join().unwrap();
        assert_eq!(slot.phase(), SlotPhase::Cold);
        assert!(slot.published().is_none());
        drop(ticket(&slot));
    }

    #[test]
    fn repair_fault_latches_and_is_never_evicted() {
        let slot = slot();
        ticket(&slot).repair_fault("journal refused".into());

        assert_eq!(slot.phase(), SlotPhase::RepairFaulted);
        match slot.begin_open() {
            OpenTurn::RepairFaulted(detail) => assert_eq!(detail, "journal refused"),
            _ => panic!("expected the repair fault"),
        }
        assert!(slot.begin_close().is_none());
        assert!(!slot.advance(|current| current + 1));
        assert!(slot.published().is_none());
    }

    #[test]
    fn fault_withdraws_the_read_and_keeps_the_first_fault() {
        let slot = ready(5, 50);
        let first = fault();

        assert_eq!(slot.fault(first).map(|(ready, _)| ready), Some(5));
        assert_eq!(slot.phase(), SlotPhase::Faulted);
        assert!(slot.published().is_none());
        assert!(!slot.advance(|current| current + 1));
        assert!(slot.fault(fault()).is_none());
        match slot.begin_open() {
            OpenTurn::Faulted(kept) => {
                assert_eq!(kept, first);
                assert_eq!(kept.identity(), first.identity());
                assert_eq!(
                    kept.request_id(),
                    RequestId(uuid::Uuid::from_bytes([1; 16]))
                );
                assert_eq!(kept.lsn(), Some(Lsn(42)));
                assert!(kept.at_unix_nanos() > 0);
            }
            _ => panic!("expected the fault"),
        }
        assert!(
            slot.begin_close().is_none(),
            "a faulted slot is never evicted"
        );
    }

    #[test]
    fn close_withdraws_the_read_and_refuses_reopening() {
        let slot = ready(6, 60);

        let (ready, published) = slot.begin_close().unwrap();
        assert_eq!((ready, *published), (6, 60));
        assert_eq!(slot.phase(), SlotPhase::Closing);
        assert!(slot.published().is_none());
        assert!(matches!(slot.begin_open(), OpenTurn::Closing));
        assert!(slot.begin_close().is_none());
        assert!(slot.fault(fault()).is_none());
    }

    #[test]
    fn a_cold_slot_neither_faults_nor_closes() {
        let slot = slot();
        assert!(slot.fault(fault()).is_none());
        assert!(slot.begin_close().is_none());
        assert!(!slot.advance(|current| current + 1));
        assert_eq!(slot.phase(), SlotPhase::Cold);
    }

    #[test]
    fn retire_withdraws_the_read_and_abort_republishes_the_same_one() {
        let slot = ready(5, 50);
        let loaded = slot.published().unwrap();
        let identity = identity();

        let retirement = retire(&slot, identity);
        assert_eq!(retirement.identity(), identity);
        assert_eq!(retirement.request_id(), delete_request());
        assert_eq!(slot.phase(), SlotPhase::Retiring);
        assert_eq!(slot.retirement(), Some(retirement));
        assert!(slot.published().is_none());
        assert!(matches!(slot.begin_open(), OpenTurn::Retiring(seen) if seen == retirement));
        assert!(
            slot.begin_close().is_none(),
            "a retiring slot is never evicted"
        );
        assert!(!slot.advance(|current| current + 1));
        assert!(slot.with_ready(|ready| *ready).is_none());
        assert!(slot.begin_retire(delete_request(), |_| identity).is_none());
        assert!(
            !slot.fault_retired(fault()),
            "a staged retirement is not drained"
        );

        let republished = slot.abort_retire().unwrap();
        assert!(Arc::ptr_eq(&republished, &loaded));
        assert_eq!(slot.phase(), SlotPhase::Ready);
        assert_eq!(slot.retirement(), None);
        assert!(Arc::ptr_eq(&slot.published().unwrap(), &loaded));
        assert_eq!(slot.with_ready(|ready| *ready), Some(5));
        assert!(slot.abort_retire().is_none());
    }

    #[test]
    fn a_drained_retirement_neither_aborts_nor_serves() {
        let slot = ready(7, 70);
        let retirement = retire(&slot, identity());

        let (drained, ready, published) = slot.drain_retiring().unwrap();
        assert_eq!((drained, ready, *published), (retirement, 7, 70));
        assert_eq!(slot.phase(), SlotPhase::Retiring);
        assert_eq!(slot.retirement(), Some(retirement));
        assert!(slot.drain_retiring().is_none());
        assert!(
            slot.abort_retire().is_none(),
            "a durable delete cannot abort"
        );
        assert!(slot.published().is_none());
        assert!(matches!(slot.begin_open(), OpenTurn::Retiring(_)));
        assert!(slot.begin_close().is_none());
        assert!(slot.fault(fault()).is_none());

        assert!(slot.fault_retired(fault()));
        assert_eq!(slot.phase(), SlotPhase::Faulted);
        assert!(!slot.fault_retired(fault()));
    }

    #[test]
    fn a_staged_retirement_faults_with_its_contents() {
        let slot = ready(8, 80);
        retire(&slot, identity());

        let (ready, published) = slot.fault(fault()).unwrap();
        assert_eq!((ready, *published), (8, 80));
        assert_eq!(slot.phase(), SlotPhase::Faulted);
        assert!(slot.abort_retire().is_none());
        assert!(slot.drain_retiring().is_none());
    }

    #[test]
    fn only_a_ready_slot_starts_retiring() {
        let cold = slot();
        assert!(cold
            .begin_retire(delete_request(), |_| identity())
            .is_none());
        assert_eq!(cold.phase(), SlotPhase::Cold);

        let opening = slot();
        let opener = ticket(&opening);
        assert!(opening
            .begin_retire(delete_request(), |_| identity())
            .is_none());
        assert_eq!(opening.phase(), SlotPhase::Opening);
        drop(opener);

        let closing = ready(9, 90);
        closing.begin_close().unwrap();
        assert!(closing
            .begin_retire(delete_request(), |_| identity())
            .is_none());
        assert!(closing.drain_retiring().is_none());
        assert_eq!(closing.phase(), SlotPhase::Closing);
    }
}
