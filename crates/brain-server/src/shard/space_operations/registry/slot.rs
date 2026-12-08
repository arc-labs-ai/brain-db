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

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwapOption;
use brain_core::{NamespaceId, RequestId};
use brain_crypto::GenerationBindingId;
use brain_metadata::{GenerationReadKeys, SpacePlacement};
use brain_ops::OpError;
use brain_planner::executor::{
    ResidentSpaceRead, ResidentSpaceRecords, ResidentSpaceRecordsError, SpaceAccessError,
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

    #[cfg(test)]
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
}

impl<K: SlotKind> SpaceSlot<K> {
    /// A cold slot whose writes go through `lane`.
    pub fn new(lane: WriteLane<K::Job>) -> Self {
        Self {
            state: Mutex::new(SlotState::Cold),
            published: ArcSwapOption::empty(),
            lane,
            referenced: AtomicBool::new(false),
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

    pub fn phase(&self) -> SlotPhase {
        self.state.lock().phase()
    }

    /// Whether the slot was used since the last call, clearing the mark.
    pub fn take_referenced(&self) -> bool {
        self.referenced.swap(false, Ordering::Relaxed)
    }

    /// Decide the caller's next step. A cold slot makes the caller its opener.
    pub fn begin_open(self: &Arc<Self>) -> OpenTurn<K> {
        let mut state = self.state.lock();
        match &*state {
            SlotState::Ready { published, .. } => {
                self.referenced.store(true, Ordering::Relaxed);
                OpenTurn::Published(Arc::clone(published))
            }
            SlotState::Opening { done } => OpenTurn::Wait(OpenWait(done.clone())),
            SlotState::Faulted(fault) => OpenTurn::Faulted(*fault),
            SlotState::RepairFaulted { detail } => OpenTurn::RepairFaulted(detail.clone()),
            SlotState::Closing => OpenTurn::Closing,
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
        self.published.store(Some(advanced));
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

    /// Fault a ready slot: withdraw its read and hand back its contents.
    /// `None` when the slot is not ready; an earlier fault is kept.
    pub fn fault(&self, fault: SlotFault) -> Option<K::Ready> {
        self.leave_ready(SlotState::Faulted(fault))
    }

    /// Start closing a ready slot for eviction: withdraw its read and hand
    /// back its contents to drain. A slot in any other state is never
    /// evicted.
    pub fn begin_close(&self) -> Option<K::Ready> {
        self.leave_ready(SlotState::Closing)
    }

    fn leave_ready(&self, next: SlotState<K>) -> Option<K::Ready> {
        let mut state = self.state.lock();
        if !matches!(*state, SlotState::Ready { .. }) {
            return None;
        }
        self.published.store(None);
        match std::mem::replace(&mut *state, next) {
            SlotState::Ready { ready, .. } => Some(ready),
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

    #[cfg(test)]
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
}

/// A ready slot's view for readers: the generation it serves, its records and
/// read keys, and how far its lane has applied. Each finished lane job
/// publishes a new one.
#[derive(Clone)]
pub struct PublishedRead {
    identity: SpaceIdentity,
    namespace: NamespaceId,
    placement: SpacePlacement,
    binding: GenerationBindingId,
    records: Arc<ResidentSpaceRecords>,
    keys: Arc<GenerationReadKeys>,
    #[cfg_attr(not(test), expect(dead_code))]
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
            SlotReadError::Draining => OpError::NamespaceStorageUnavailable {
                detail: error.to_string(),
            },
            SlotReadError::Refused(_) => OpError::Internal(error.to_string()),
        }
    }
}

impl PublishedRead {
    /// The first published read of a freshly opened generation.
    pub fn new(
        identity: SpaceIdentity,
        namespace: NamespaceId,
        placement: SpacePlacement,
        binding: GenerationBindingId,
        records: Arc<ResidentSpaceRecords>,
        keys: Arc<GenerationReadKeys>,
        applied_lsn: Lsn,
    ) -> Self {
        Self {
            identity,
            namespace,
            placement,
            binding,
            records,
            keys,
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
    #[cfg(test)]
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
    use std::num::NonZeroUsize;
    use std::thread;
    use std::time::Duration;

    use futures_lite::future::block_on;

    use super::*;

    struct NoWork;

    impl LaneWork for NoWork {
        fn refuse(self, _refusal: OpError) {}
    }

    /// A slot whose contents are plain numbers: no generation is opened.
    struct Fake;

    impl SlotKind for Fake {
        type Ready = u32;
        type Published = u64;
        type Job = NoWork;
    }

    fn slot() -> Arc<SpaceSlot<Fake>> {
        let lane = WriteLane::new(NonZeroUsize::new(4).unwrap(), Arc::default());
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

    fn fault() -> SlotFault {
        let identity = SpaceIdentity::new(
            brain_storage::NamespaceUuid::allocate(),
            brain_core::SpaceId(uuid::Uuid::from_bytes([8; 16])),
            uuid::Uuid::from_bytes([9; 16]),
        )
        .unwrap();
        SlotFault::new(
            identity,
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

        assert_eq!(slot.fault(first), Some(5));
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

        assert_eq!(slot.begin_close(), Some(6));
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
}
