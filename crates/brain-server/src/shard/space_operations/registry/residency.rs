//! Which spaces stay resident: the shard's space-store budget, the CLOCK ring
//! that picks eviction victims, and the generations still draining after
//! eviction.
//!
//! Every resident space is charged its page cache plus its per-store state,
//! so the shard's resident record stores never hold more than its budget
//! pays for, however many spaces it serves. A charge is released only once
//! the space's records have closed: a generation that is draining still
//! holds it.
//!
//! The residency lock guards arithmetic only: a draining generation's
//! records close with the lock released. A sweep may take a slot's state
//! lock, briefly, while it holds this one; nothing takes this lock while it
//! holds a slot's state lock.

use std::collections::HashMap;
use std::hash::Hash;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use brain_core::bounds::{
    space_registry_bounds, MachineBounds, SlotStoreBounds, SpaceRegistryBounds,
};
use brain_planner::executor::{
    DrainingSpaceRecords, SpaceAccessError, SpaceReadCapacity, SpaceStoreAdmission,
    SpaceStoreAdmissionClass, SpaceStoreBudget, SpaceStoreBudgetError, SpaceStoreCapacity,
    SpaceStoreCharge, SpaceStoreCloseAttempt, SpaceStoreOpenAttempt,
};
use brain_storage::{NamespaceUuid, SpaceIdentity};
use parking_lot::Mutex;

use super::slot::{SlotKind, SlotPhase, SpaceSlot};
use super::write_budget::WriteBudget;

/// What one shard's registry may hold, queue and charge, from the shard's
/// request lane and its slice of the space record cache share.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RegistryBounds {
    limits: SpaceRegistryBounds,
    write_budget_bytes: NonZeroU64,
    event_cursor_idle: Duration,
    service_deadline: Duration,
}

impl RegistryBounds {
    /// How long an event page stays resumable after its cursor is issued,
    /// unless the shard is configured otherwise.
    pub const EVENT_CURSOR_IDLE: Duration = Duration::from_secs(60);

    /// The bounds of one shard that dispatches `requests_in_flight` requests
    /// at once on `machine`.
    pub fn for_shard(machine: &MachineBounds, requests_in_flight: usize) -> Self {
        Self {
            limits: space_registry_bounds(machine, requests_in_flight),
            write_budget_bytes: WriteBudget::capacity_for(machine),
            event_cursor_idle: Self::EVENT_CURSOR_IDLE,
            service_deadline: brain_core::deadline::service().duration(),
        }
    }

    /// These bounds with lane waits of requests that carry no deadline of
    /// their own bounded by `deadline`.
    #[cfg(test)]
    pub fn with_service_deadline(self, deadline: Duration) -> Self {
        Self {
            service_deadline: deadline,
            ..self
        }
    }

    /// How long an event page stays resumable after its cursor is issued; a
    /// cursor presented later is refused as stale.
    pub fn event_cursor_idle(&self) -> Duration {
        self.event_cursor_idle
    }

    /// These bounds with event pages resumable for `idle` after each cursor.
    pub fn with_event_cursor_idle(self, idle: Duration) -> Self {
        Self {
            event_cursor_idle: idle,
            ..self
        }
    }

    /// Bytes this shard's admitted foreground writes may hold in memory at
    /// once, across every space it serves.
    pub fn write_budget_bytes(&self) -> NonZeroU64 {
        self.write_budget_bytes
    }

    /// These bounds with a write budget of `bytes`.
    #[cfg(test)]
    pub fn with_write_budget(self, bytes: NonZeroU64) -> Self {
        Self {
            write_budget_bytes: bytes,
            ..self
        }
    }

    /// The page cache each resident space's record store opens with. Never
    /// the shard's whole metadata share: the shard's budget is divided among
    /// the spaces it keeps resident.
    #[cfg(test)]
    pub fn slot_cache_bytes(&self) -> NonZeroU64 {
        NonZeroU64::MIN.saturating_add(self.limits.slot_cache_bytes().saturating_sub(1))
    }

    /// What one resident space is charged against the shard's budget, from
    /// admission until its records close: its page cache, segment offset
    /// indexes and per-store state in bytes, and its record store plus
    /// segment handles in descriptors.
    pub fn slot_charge(&self) -> SpaceStoreCharge {
        SpaceStoreCharge::new(self.limits.slot_charge_bytes().max(1), self.slot_fds())
            .expect("a slot charge is nonzero in bytes and descriptors")
    }

    /// What each resident space's record store opens with: its page cache,
    /// segment handles, segment index bytes and read keys.
    pub fn slot_store(&self) -> SlotStoreBounds {
        self.limits.slot_store()
    }

    /// Read payload keys each resident space caches.
    #[cfg(test)]
    pub fn read_keys(&self) -> NonZeroUsize {
        at_least_one(self.limits.read_keys_per_slot())
    }

    fn slot_fds(&self) -> u64 {
        u64::try_from(self.limits.slot_fds())
            .unwrap_or(u64::MAX)
            .max(1)
    }

    /// Returns the maximum number of spaces the shard keeps resident at once.
    pub fn max_resident(&self) -> NonZeroUsize {
        at_least_one(self.limits.max_resident())
    }

    /// The deadline of a lane wait whose request carries none: the service
    /// deadline, from when the wait begins. A wait past it is answered with
    /// backpressure.
    pub fn service_deadline(&self) -> Duration {
        self.service_deadline
    }

    /// Requests that may wait on one cold open.
    pub fn open_waiters(&self) -> NonZeroUsize {
        at_least_one(self.limits.open_waiters())
    }

    /// Concurrent readers each resident space admits.
    pub fn read_capacity(&self) -> Result<SpaceReadCapacity, SpaceAccessError> {
        SpaceReadCapacity::new(self.limits.read_capacity())
    }

    /// Entries the registry's slot map holds at most.
    pub fn map_entries(&self) -> usize {
        self.limits.map_entries()
    }

    /// The shard's whole space-store envelope: every resident space at its
    /// charge, opened at most `cold_opens` at a time. No capacity is held
    /// back for recovery.
    fn budget(&self) -> Result<SpaceStoreBudget, SpaceStoreBudgetError> {
        let resident = u64::try_from(self.limits.max_resident()).unwrap_or(u64::MAX);
        let cold_opens = u64::try_from(self.limits.cold_opens())
            .unwrap_or(u64::MAX)
            .min(resident);
        let total = SpaceStoreCapacity::new(
            resident,
            cold_opens,
            resident.saturating_mul(self.limits.slot_charge_bytes().max(1)),
            resident.saturating_mul(self.slot_fds()),
        );
        SpaceStoreBudget::new(total, SpaceStoreCapacity::default())
    }
}

fn at_least_one(value: usize) -> NonZeroUsize {
    NonZeroUsize::MIN.saturating_add(value.saturating_sub(1))
}

/// Wakes every cold open waiting for residency to free. It is notified when
/// a lane goes idle, a cold open ends, a slot is evicted or faults, a
/// draining generation closes, and when a withdrawn generation's last read
/// handles drop. An open notes the epoch before it tries; a notification
/// after that wakes it, however soon it starts listening.
#[derive(Default)]
pub struct ResidencySignal {
    epoch: AtomicU64,
    waiters: Mutex<Vec<flume::Sender<()>>>,
}

impl ResidencySignal {
    /// The notifications so far. Note it before trying an open.
    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    /// Wake every waiter.
    pub fn notify(&self) {
        self.epoch.fetch_add(1, Ordering::SeqCst);
        let woken = std::mem::take(&mut *self.waiters.lock());
        drop(woken);
    }

    /// A wait for the next notification after `seen`; `None` when one
    /// already happened. The receiver resolves, disconnected, on the
    /// notification. Waiters that stopped waiting are pruned here, so the
    /// list holds only live waiters.
    pub fn listen(&self, seen: u64) -> Option<flume::Receiver<()>> {
        let mut waiters = self.waiters.lock();
        if self.epoch.load(Ordering::SeqCst) != seen {
            return None;
        }
        waiters.retain(|waiter| !waiter.is_disconnected());
        let (sender, receiver) = flume::bounded(0);
        waiters.push(sender);
        Some(receiver)
    }
}

/// A resident slot as the CLOCK sweep sees it.
pub trait Evictable {
    /// Whether the slot was used since the hand last passed it, clearing the
    /// mark.
    fn take_referenced(&self) -> bool;

    /// Whether the slot can start closing now. `self` is the registry's own
    /// handle: any other handle is a caller still using the slot.
    fn idle(self: &Arc<Self>) -> bool;
}

/// A slot is idle only when it is ready, its lane has nothing queued or
/// running, and no caller holds it. Readers that loaded its published read
/// before it closes keep their permits; its records drain until they finish.
impl<K: SlotKind> Evictable for SpaceSlot<K> {
    fn take_referenced(&self) -> bool {
        SpaceSlot::take_referenced(self)
    }

    fn idle(self: &Arc<Self>) -> bool {
        Arc::strong_count(self) == 1 && self.lane().is_idle() && self.phase() == SlotPhase::Ready
    }
}

/// Records whose close waits on the readers and writer still using them.
pub trait Drain: Sized {
    fn identity(&self) -> SpaceIdentity;

    /// Close the records once nothing uses them; otherwise hand them back
    /// to try again later. Closing runs the store's close work, so the
    /// caller is on the blocking pool.
    fn try_close(self) -> Result<(), Self>;
}

impl Drain for DrainingSpaceRecords {
    fn identity(&self) -> SpaceIdentity {
        DrainingSpaceRecords::identity(self)
    }

    fn try_close(self) -> Result<(), Self> {
        DrainingSpaceRecords::try_close(self).map(drop)
    }
}

/// The CLOCK ring over resident slots. Insert and remove are O(1); a removed
/// position is reused by the next insert, so the ring never outgrows the
/// most slots resident at once.
struct ClockRing<K> {
    positions: Vec<Option<K>>,
    index: HashMap<K, usize>,
    free: Vec<usize>,
    hand: usize,
}

impl<K: Copy + Eq + Hash> ClockRing<K> {
    fn new() -> Self {
        Self {
            positions: Vec::new(),
            index: HashMap::new(),
            free: Vec::new(),
            hand: 0,
        }
    }

    #[cfg(test)]
    fn len(&self) -> usize {
        self.index.len()
    }

    fn insert(&mut self, key: K) {
        if self.index.contains_key(&key) {
            return;
        }
        let position = match self.free.pop() {
            Some(position) => {
                self.positions[position] = Some(key);
                position
            }
            None => {
                self.positions.push(Some(key));
                self.positions.len() - 1
            }
        };
        self.index.insert(key, position);
    }

    fn remove(&mut self, key: &K) -> bool {
        let Some(position) = self.index.remove(key) else {
            return false;
        };
        self.positions[position] = None;
        self.free.push(position);
        true
    }

    /// Up to `wanted` victims, removed from the ring. A busy slot is passed
    /// over; a referenced one loses its mark and is passed over once. A key
    /// `lookup` no longer finds is dropped from the ring. The hand moves at
    /// most twice around the ring. Every busy examination is counted.
    fn sweep<'m, E, F>(&mut self, wanted: usize, mut lookup: F) -> (Vec<K>, u64)
    where
        E: Evictable + 'm,
        F: FnMut(&K) -> Option<&'m Arc<E>>,
    {
        let mut victims = Vec::new();
        let mut skipped_busy = 0;
        let steps = self.positions.len().saturating_mul(2);
        for _ in 0..steps {
            if victims.len() == wanted || self.index.is_empty() {
                break;
            }
            let position = self.hand;
            self.hand = (self.hand + 1) % self.positions.len();
            let Some(key) = self.positions[position] else {
                continue;
            };
            let Some(slot) = lookup(&key) else {
                self.remove(&key);
                continue;
            };
            if !slot.idle() {
                skipped_busy += 1;
                continue;
            }
            if slot.take_referenced() {
                continue;
            }
            self.remove(&key);
            victims.push(key);
        }
        (victims, skipped_busy)
    }
}

/// A shard's resident spaces: their charges, the CLOCK ring over them and the
/// evicted generations still draining.
pub struct Residency<K, D> {
    budget: SpaceStoreBudget,
    charge: SpaceStoreCharge,
    ring: ClockRing<K>,
    draining: Vec<(D, SpaceStoreCloseAttempt)>,
}

impl<K: Copy + Eq + Hash, D: Drain> Residency<K, D> {
    pub fn new(bounds: &RegistryBounds) -> Result<Self, SpaceStoreBudgetError> {
        Ok(Self {
            budget: bounds.budget()?,
            charge: bounds.slot_charge(),
            ring: ClockRing::new(),
            draining: Vec::new(),
        })
    }

    /// Charge a cold open of `identity`. An exhausted budget refuses it with
    /// the resource that ran out; evicting a victim frees entries and bytes,
    /// never cold-open slots.
    pub fn admit(
        &mut self,
        identity: SpaceIdentity,
    ) -> Result<SpaceStoreAdmission, SpaceStoreBudgetError> {
        self.budget
            .admit(identity, SpaceStoreAdmissionClass::Ordinary, self.charge)
    }

    /// The open of `key` succeeded: it releases its cold-open slot and joins
    /// the ring, unreferenced.
    pub fn mark_resident(
        &mut self,
        key: K,
        attempt: &SpaceStoreOpenAttempt,
    ) -> Result<(), SpaceStoreBudgetError> {
        self.budget.mark_resident(attempt)?;
        self.ring.insert(key);
        Ok(())
    }

    /// The open failed and its resources are cleaned up: release its charge.
    pub fn abandon_open(
        &mut self,
        attempt: &SpaceStoreOpenAttempt,
    ) -> Result<(), SpaceStoreBudgetError> {
        self.budget.finish_failed_open_cleanup(attempt)
    }

    /// Take `key` out of the ring without evicting it: it faulted, or the
    /// registry closes it for another reason.
    pub fn leave_ring(&mut self, key: &K) -> bool {
        self.ring.remove(key)
    }

    /// Up to `wanted` resident slots to evict, chosen by CLOCK and removed
    /// from the ring, and the number of busy slot examinations.
    pub fn victims<'m, E, F>(&mut self, wanted: usize, lookup: F) -> (Vec<K>, u64)
    where
        E: Evictable + 'm,
        F: FnMut(&K) -> Option<&'m Arc<E>>,
    {
        self.ring.sweep(wanted, lookup)
    }

    /// An evicted generation starts draining. Its charge is held until a
    /// later poll sees it close. A ledger refusal hands the records back.
    pub fn begin_drain(&mut self, records: D) -> Result<(), (D, SpaceStoreBudgetError)> {
        match self.budget.begin_close(records.identity()) {
            Ok(attempt) => {
                self.draining.push((records, attempt));
                Ok(())
            }
            Err(error) => Err((records, error)),
        }
    }

    /// Close every draining generation nothing uses any more and release
    /// its charge; the rest stay draining. Returns how many closed. Runs on
    /// the blocking pool.
    ///
    /// The records close with `residency` unlocked, so admissions, reports
    /// and other drains proceed while a close runs. A generation keeps its
    /// charge until its close has finished.
    pub fn poll_draining(residency: &Mutex<Self>) -> Result<usize, SpaceStoreBudgetError> {
        let draining = std::mem::take(&mut residency.lock().draining);
        if draining.is_empty() {
            return Ok(0);
        }
        let mut closed = Vec::with_capacity(draining.len());
        let mut pending = Vec::new();
        for (records, attempt) in draining {
            match records.try_close() {
                Ok(()) => closed.push(attempt),
                Err(records) => pending.push((records, attempt)),
            }
        }
        let mut residency = residency.lock();
        residency.draining.append(&mut pending);
        let mut refused = None;
        let mut released = 0;
        for attempt in &closed {
            match residency.budget.finish_close(attempt) {
                Ok(()) => released += 1,
                Err(error) => {
                    refused.get_or_insert(error);
                }
            }
        }
        refused.map_or(Ok(released), Err)
    }

    pub fn draining(&self) -> usize {
        self.draining.len()
    }

    /// How many of `namespace`'s generations are still draining: their
    /// records files stay open until they close.
    pub fn draining_in(&self, namespace: NamespaceUuid) -> usize {
        self.draining
            .iter()
            .filter(|(records, _)| records.identity().namespace() == namespace)
            .count()
    }

    #[cfg(test)]
    pub fn resident(&self) -> usize {
        self.ring.len()
    }

    /// What the resident, opening and draining spaces hold reserved now.
    pub fn reserved(&self) -> SpaceStoreCapacity {
        self.budget.reserved()
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::mpsc;
    use std::time::Instant;

    use brain_core::bounds::{resolve, Overrides, Probe};
    use brain_core::SpaceId;
    use brain_ops::OpError;
    use brain_planner::executor::SpaceStoreResource;
    use brain_storage::NamespaceUuid;
    use uuid::Uuid;

    use super::super::metrics::RegistryMetrics;
    use super::super::write_lane::{ForegroundOrder, JobSeat, LaneAdmission, LaneWork, WriteLane};
    use super::*;

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;

    fn machine(share_bytes: u64) -> MachineBounds {
        MachineBounds {
            space_records_cache_share_bytes: share_bytes,
            ..resolve(&Probe::unconfigured(), &Overrides::default())
        }
    }

    fn bounds(share_bytes: u64) -> RegistryBounds {
        RegistryBounds::for_shard(&machine(share_bytes), 15)
    }

    fn identity(space: u8) -> SpaceIdentity {
        let mut id = [0xA0; 16];
        id[15] = space;
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            SpaceId(Uuid::from_bytes(id)),
            Uuid::from_bytes(id),
        )
        .unwrap()
    }

    struct FakeSlot {
        referenced: AtomicBool,
        busy: AtomicBool,
    }

    impl FakeSlot {
        fn new(referenced: bool, busy: bool) -> Arc<Self> {
            Arc::new(Self {
                referenced: AtomicBool::new(referenced),
                busy: AtomicBool::new(busy),
            })
        }
    }

    impl Evictable for FakeSlot {
        fn take_referenced(&self) -> bool {
            self.referenced.swap(false, Ordering::Relaxed)
        }

        fn idle(self: &Arc<Self>) -> bool {
            !self.busy.load(Ordering::Relaxed)
        }
    }

    /// Records with `users` still holding them.
    struct FakeDrain {
        identity: SpaceIdentity,
        users: Arc<AtomicUsize>,
    }

    impl Drain for FakeDrain {
        fn identity(&self) -> SpaceIdentity {
            self.identity
        }

        fn try_close(self) -> Result<(), Self> {
            if self.users.load(Ordering::Relaxed) == 0 {
                Ok(())
            } else {
                Err(self)
            }
        }
    }

    fn ring(slots: &[(u8, Arc<FakeSlot>)]) -> (ClockRing<u8>, HashMap<u8, Arc<FakeSlot>>) {
        let mut ring = ClockRing::new();
        let mut map = HashMap::new();
        for (key, slot) in slots {
            ring.insert(*key);
            map.insert(*key, Arc::clone(slot));
        }
        (ring, map)
    }

    #[test]
    fn for_shard_takes_the_shard_sizing() {
        let machine = machine(256 * MIB);
        let limits = space_registry_bounds(&machine, 15);
        let bounds = RegistryBounds::for_shard(&machine, 15);
        assert_eq!(bounds.slot_cache_bytes().get(), limits.slot_cache_bytes());
        assert_eq!(bounds.max_resident().get(), limits.max_resident());
        assert_eq!(
            bounds.write_budget_bytes(),
            WriteBudget::capacity_for(&machine)
        );
        assert_eq!(
            bounds.open_waiters().get(),
            15,
            "every dispatched request may wait"
        );
        assert_eq!(
            bounds.service_deadline(),
            brain_core::deadline::service().duration()
        );
        assert_eq!(bounds.read_capacity().unwrap().get(), 19);
        assert_eq!(bounds.map_entries(), limits.map_entries());
        assert_eq!(bounds.read_keys().get(), limits.read_keys_per_slot());
    }

    /// B2: each slot opens with a slice of the shard's share, not the whole
    /// share, and is charged its page cache, its segment offset indexes and
    /// its overhead in bytes, and its record store plus segment handles in
    /// descriptors. The budget admits only as many slots as the share pays
    /// for, and every resident slot's descriptors fit the shard's slice of
    /// the segment handle share.
    #[test]
    fn each_slot_is_charged_its_page_cache_and_overhead() {
        let share = 256 * MIB;
        let machine = machine(share);
        let limits = space_registry_bounds(&machine, 15);
        let bounds = RegistryBounds::for_shard(&machine, 15);
        let slot_cache = bounds.slot_cache_bytes().get();
        assert_eq!(slot_cache, share / 64);
        let segment_index = slot_cache / 4;
        assert_eq!(limits.segment_index_bytes_per_slot(), segment_index);
        let charge = slot_cache + segment_index + 256 * 1024;
        let fds = 1 + u64::try_from(limits.segment_handles_per_slot()).unwrap();
        assert!(fds > 1, "a slot holds at least one segment handle");
        assert_eq!(
            bounds.slot_charge(),
            SpaceStoreCharge::new(charge, fds).unwrap()
        );

        let mut residency: Residency<u8, FakeDrain> = Residency::new(&bounds).unwrap();
        let max = bounds.max_resident().get();
        assert_eq!(max, usize::try_from(share / charge).unwrap());
        for space in 0..max {
            let space = u8::try_from(space).unwrap();
            let SpaceStoreAdmission::Start(attempt) = residency.admit(identity(space)).unwrap()
            else {
                panic!("a new space starts an open");
            };
            residency.mark_resident(space, &attempt).unwrap();
        }
        let reserved = residency.reserved();
        assert_eq!(reserved.cache_bytes(), charge * u64::try_from(max).unwrap());
        assert!(reserved.cache_bytes() <= share);
        assert_eq!(
            reserved.file_descriptors(),
            fds * u64::try_from(max).unwrap()
        );
        let shard_fds = machine.segment_handle_fd_share / machine.shards.max(1);
        assert!(reserved.file_descriptors() <= u64::try_from(shard_fds).unwrap());
        assert!(matches!(
            residency.admit(identity(200)),
            Err(SpaceStoreBudgetError::Exhausted(
                SpaceStoreResource::Entries
            ))
        ));
        assert_eq!(residency.resident(), max);
    }

    #[test]
    fn cold_opens_are_limited_and_a_failed_open_releases_its_charge() {
        let mut residency: Residency<u8, FakeDrain> = Residency::new(&bounds(256 * MIB)).unwrap();
        let first = match residency.admit(identity(1)).unwrap() {
            SpaceStoreAdmission::Start(attempt) => attempt,
            _ => panic!("first open starts"),
        };
        let SpaceStoreAdmission::Start(_second) = residency.admit(identity(2)).unwrap() else {
            panic!("second open starts");
        };
        assert!(matches!(
            residency.admit(identity(3)),
            Err(SpaceStoreBudgetError::Exhausted(
                SpaceStoreResource::ColdOpens
            ))
        ));
        residency.abandon_open(&first).unwrap();
        assert!(matches!(
            residency.admit(identity(3)),
            Ok(SpaceStoreAdmission::Start(_))
        ));
        assert_eq!(residency.resident(), 0);
    }

    #[test]
    fn clock_skips_referenced_and_busy_slots() {
        let referenced = FakeSlot::new(true, false);
        let busy = FakeSlot::new(false, true);
        let idle = FakeSlot::new(false, false);
        let (mut ring, map) = ring(&[
            (1, Arc::clone(&referenced)),
            (2, Arc::clone(&busy)),
            (3, Arc::clone(&idle)),
        ]);

        let (victims, skipped_busy) = ring.sweep(1, |key| map.get(key));
        assert_eq!(victims, vec![3]);
        assert_eq!(skipped_busy, 1);
        // The referenced slot lost its mark but stayed.
        assert!(!referenced.referenced.load(Ordering::Relaxed));
        assert_eq!(ring.len(), 2);

        // Second time round, the slot that was referenced goes; the busy one
        // never does.
        let (victims, _) = ring.sweep(2, |key| map.get(key));
        assert_eq!(victims, vec![1]);
        let (victims, _) = ring.sweep(1, |key| map.get(key));
        assert!(victims.is_empty());
        assert_eq!(ring.len(), 1);

        busy.busy.store(false, Ordering::Relaxed);
        let (victims, _) = ring.sweep(1, |key| map.get(key));
        assert_eq!(victims, vec![2]);
        assert_eq!(ring.len(), 0);
    }

    #[test]
    fn a_slot_used_again_after_losing_its_mark_survives_the_next_pass() {
        let a = FakeSlot::new(true, false);
        let b = FakeSlot::new(true, false);
        let (mut ring, map) = ring(&[(1, Arc::clone(&a)), (2, Arc::clone(&b))]);
        // The first revolution clears both marks; then `a` is used again
        // before the hand returns, so `b` is the victim.
        let mut visits = 0;
        let (victims, _) = ring.sweep(1, |key| {
            visits += 1;
            if visits == 3 {
                a.referenced.store(true, Ordering::Relaxed);
            }
            map.get(key)
        });
        assert_eq!(victims, vec![2]);
    }

    /// The sweep visits each position at most twice, whatever the ring holds.
    #[test]
    fn a_sweep_over_busy_slots_ends_after_two_revolutions() {
        for size in [4u8, 64] {
            let slots: Vec<_> = (0..size).map(|k| (k, FakeSlot::new(true, true))).collect();
            let (mut ring, map) = ring(&slots);
            let visits = Cell::new(0usize);
            let (victims, skipped_busy) = ring.sweep(1, |key| {
                visits.set(visits.get() + 1);
                map.get(key)
            });
            assert!(victims.is_empty());
            assert_eq!(visits.get(), 2 * usize::from(size));
            assert_eq!(skipped_busy, 2 * u64::from(size));
        }
    }

    #[test]
    fn ring_reuses_removed_positions_and_drops_keys_no_longer_mapped() {
        let (mut ring, mut map) = ring(&[
            (1, FakeSlot::new(false, true)),
            (2, FakeSlot::new(false, true)),
        ]);
        assert!(ring.remove(&1));
        assert!(!ring.remove(&1));
        ring.insert(3);
        map.insert(3, FakeSlot::new(false, true));
        assert_eq!(ring.positions.len(), 2);
        map.remove(&2);
        let (victims, _) = ring.sweep(1, |key| map.get(key));
        assert!(victims.is_empty());
        assert_eq!(ring.len(), 1);
    }

    #[test]
    fn a_draining_generation_keeps_its_charge_until_it_closes() {
        let bounds = bounds(0);
        let max = bounds.max_resident().get();
        let mut residency: Residency<u8, FakeDrain> = Residency::new(&bounds).unwrap();
        for space in 0..u8::try_from(max).unwrap() {
            let SpaceStoreAdmission::Start(attempt) = residency.admit(identity(space)).unwrap()
            else {
                panic!("a new space starts an open");
            };
            residency.mark_resident(space, &attempt).unwrap();
        }
        let full = residency.reserved();

        // Evict space 0 while a reader still holds its records.
        let reader = Arc::new(AtomicUsize::new(1));
        assert!(residency.leave_ring(&0));
        residency
            .begin_drain(FakeDrain {
                identity: identity(0),
                users: Arc::clone(&reader),
            })
            .map_err(|(_, error)| error)
            .unwrap();
        // A second space drains with nothing holding it.
        assert!(residency.leave_ring(&1));
        residency
            .begin_drain(FakeDrain {
                identity: identity(1),
                users: Arc::new(AtomicUsize::new(0)),
            })
            .map_err(|(_, error)| error)
            .unwrap();
        assert_eq!(residency.draining(), 2);

        let residency = Mutex::new(residency);
        assert_eq!(Residency::poll_draining(&residency).unwrap(), 1);
        let mut residency = residency.into_inner();
        assert_eq!(residency.draining(), 1);
        let per_slot = full.cache_bytes() / u64::try_from(max).unwrap();
        assert_eq!(
            residency.reserved().cache_bytes(),
            full.cache_bytes() - per_slot
        );
        // Space 0 still holds its charge, so a new space fits only in the one
        // that closed.
        assert!(matches!(
            residency.admit(identity(100)),
            Ok(SpaceStoreAdmission::Start(_))
        ));
        assert!(matches!(
            residency.admit(identity(101)),
            Err(SpaceStoreBudgetError::Exhausted(_))
        ));
        let residency = Mutex::new(residency);
        assert_eq!(Residency::poll_draining(&residency).unwrap(), 0);

        reader.store(0, Ordering::Relaxed);
        assert_eq!(Residency::poll_draining(&residency).unwrap(), 1);
        let mut residency = residency.into_inner();
        assert_eq!(residency.draining(), 0);
        assert!(matches!(
            residency.admit(identity(101)),
            Ok(SpaceStoreAdmission::Start(_))
        ));
    }

    #[test]
    fn a_namespace_holds_open_records_only_until_its_draining_generations_close() {
        let bounds = bounds(0);
        let mut residency: Residency<u8, FakeDrain> = Residency::new(&bounds).unwrap();
        let other = SpaceIdentity::new(
            NamespaceUuid::from_bytes([2; 16]),
            SpaceId(Uuid::from_bytes([0xB0; 16])),
            Uuid::from_bytes([0xB0; 16]),
        )
        .unwrap();
        let reader = Arc::new(AtomicUsize::new(1));
        for (key, identity) in [(0, identity(0)), (1, other)] {
            let SpaceStoreAdmission::Start(attempt) = residency.admit(identity).unwrap() else {
                panic!("a new space starts an open");
            };
            residency.mark_resident(key, &attempt).unwrap();
            assert!(residency.leave_ring(&key));
            residency
                .begin_drain(FakeDrain {
                    identity,
                    users: Arc::clone(&reader),
                })
                .map_err(|(_, error)| error)
                .unwrap();
        }
        let namespace = identity(0).namespace();
        assert_eq!(residency.draining_in(namespace), 1);
        assert_eq!(residency.draining_in(other.namespace()), 1);

        let residency = Mutex::new(residency);
        assert_eq!(Residency::poll_draining(&residency).unwrap(), 0);
        assert_eq!(residency.lock().draining_in(namespace), 1);
        reader.store(0, Ordering::Relaxed);
        assert_eq!(Residency::poll_draining(&residency).unwrap(), 2);
        assert_eq!(residency.lock().draining_in(namespace), 0);
        assert_eq!(residency.lock().draining_in(other.namespace()), 0);
    }

    /// Records whose close blocks until the test releases it, after telling
    /// the test the close has started.
    struct SlowDrain {
        identity: SpaceIdentity,
        started: mpsc::Sender<()>,
        release: mpsc::Receiver<()>,
    }

    impl Drain for SlowDrain {
        fn identity(&self) -> SpaceIdentity {
            self.identity
        }

        fn try_close(self) -> Result<(), Self> {
            self.started.send(()).unwrap();
            self.release.recv().unwrap();
            Ok(())
        }
    }

    /// A slow close holds no lock a report or an admission needs, and the
    /// closing generation keeps its charge until the close has finished.
    #[test]
    fn a_slow_close_does_not_block_a_concurrent_report() {
        let bounds = bounds(GIB);
        let mut residency: Residency<u8, SlowDrain> = Residency::new(&bounds).unwrap();
        let SpaceStoreAdmission::Start(attempt) = residency.admit(identity(1)).unwrap() else {
            panic!("a new space starts an open");
        };
        residency.mark_resident(1, &attempt).unwrap();
        let charged = residency.reserved();
        let (started_tx, started) = mpsc::channel();
        let (release, release_rx) = mpsc::channel();
        assert!(residency.leave_ring(&1));
        residency
            .begin_drain(SlowDrain {
                identity: identity(1),
                started: started_tx,
                release: release_rx,
            })
            .map_err(|(_, error)| error)
            .unwrap();
        let residency = Arc::new(Mutex::new(residency));

        let closer = {
            let residency = Arc::clone(&residency);
            std::thread::spawn(move || Residency::poll_draining(&residency))
        };
        started.recv_timeout(Duration::from_secs(10)).unwrap();

        // The close is running: a report reads the ledger at once, and the
        // closing generation is still charged.
        let report = {
            let residency = Arc::clone(&residency);
            let (report_tx, report_rx) = flume::bounded(1);
            std::thread::spawn(move || report_tx.send(residency.lock().reserved()));
            report_rx
                .recv_timeout(Duration::from_secs(1))
                .expect("a report is not blocked by a close")
        };
        assert_eq!(report, charged);
        assert!(matches!(
            residency.lock().admit(identity(2)),
            Ok(SpaceStoreAdmission::Start(_))
        ));

        release.send(()).unwrap();
        assert_eq!(closer.join().unwrap().unwrap(), 1);
        let residency = residency.lock();
        assert_eq!(residency.draining(), 0);
        assert_eq!(
            residency.reserved().cache_bytes(),
            charged.cache_bytes(),
            "only space 2's open is still charged"
        );
    }

    #[test]
    fn draining_a_space_that_is_not_resident_hands_its_records_back() {
        let mut residency: Residency<u8, FakeDrain> = Residency::new(&bounds(0)).unwrap();
        let refused = residency
            .begin_drain(FakeDrain {
                identity: identity(9),
                users: Arc::new(AtomicUsize::new(0)),
            })
            .unwrap_err();
        assert_eq!(refused.0.identity, identity(9));
        assert_eq!(refused.1, SpaceStoreBudgetError::NotResident);
        assert_eq!(residency.draining(), 0);
    }

    // A real slot, as the sweep sees it.

    struct TestKind;

    struct TestJob;

    impl LaneWork for TestJob {
        fn refuse(self, _refusal: OpError) {}

        fn foreground_order(&self) -> ForegroundOrder {
            ForegroundOrder::AdmissionOrder
        }
    }

    impl SlotKind for TestKind {
        type Ready = u32;
        type Published = u64;
        type Job = TestJob;
    }

    fn slot() -> Arc<SpaceSlot<TestKind>> {
        Arc::new(SpaceSlot::new(WriteLane::new(
            Arc::new(RegistryMetrics::default()),
            NonZeroUsize::MIN,
            Arc::default(),
        )))
    }

    fn ready(slot: &Arc<SpaceSlot<TestKind>>) {
        let super::super::slot::OpenTurn::Open(ticket) = slot.begin_open() else {
            panic!("a cold slot makes its caller the opener");
        };
        ticket.publish(1, 1);
    }

    #[test]
    fn a_slot_is_idle_only_when_ready_unqueued_and_unheld() {
        let cold = slot();
        assert!(!cold.idle(), "a cold slot holds nothing to evict");

        let slot = slot();
        ready(&slot);
        assert!(slot.idle());

        let caller = Arc::clone(&slot);
        assert!(!slot.idle(), "a caller holds the slot");
        drop(caller);
        assert!(slot.idle());

        let (admitted, _queued) = slot
            .lane()
            .try_submit(TestJob, JobSeat::Foreground(None), Instant::now())
            .unwrap();
        assert!(matches!(admitted, LaneAdmission::StartDriver));
        assert!(!slot.idle(), "the lane holds a job");
    }

    #[test]
    fn a_faulted_or_closing_slot_is_never_a_victim() {
        let faulted = slot();
        ready(&faulted);
        faulted.fault(super::super::slot::SlotFault::new(
            identity(1),
            brain_core::RequestId::new(),
            None,
        ));
        let closing = slot();
        ready(&closing);
        closing.begin_close();
        let idle = slot();
        ready(&idle);

        let mut residency: Residency<u8, FakeDrain> = Residency::new(&bounds(GIB)).unwrap();
        for key in [1, 2, 3] {
            let SpaceStoreAdmission::Start(attempt) = residency.admit(identity(key)).unwrap()
            else {
                panic!("a new space starts an open");
            };
            residency.mark_resident(key, &attempt).unwrap();
        }
        let map: HashMap<u8, Arc<SpaceSlot<TestKind>>> = [(1, faulted), (2, closing), (3, idle)]
            .into_iter()
            .collect();
        let (victims, _) = residency.victims(3, |key| map.get(key));
        assert_eq!(victims, vec![3]);
        assert_eq!(residency.resident(), 2);
    }
}
