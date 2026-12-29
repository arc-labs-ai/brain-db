//! The bytes one shard's admitted foreground writes may hold in memory.
//!
//! Every client write a lane admits holds a [`WriteReservation`] of its bytes
//! from admission until it is answered; dropping the reservation returns the
//! bytes and wakes the writers waiting for room. The budget is the only bound
//! on how many writes wait for or ride in a lane: a space keeps admitting
//! writes while their bytes fit, however many there are. A write larger than
//! the whole budget is admitted alone, once nothing else is held, so no write
//! is refused for its size.

use std::num::NonZeroU64;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use brain_core::bounds::MachineBounds;

use super::residency::ResidencySignal;

/// The share of the memory the machine reports that the in-flight writes of
/// every shard together may hold: one sixteenth.
const SHARE_DIVISOR: u64 = 16;

/// The bytes a shard admits when the machine reports no memory, or a share
/// smaller than this: a few hundred writes of a conversation turn each.
const FLOOR_BYTES: u64 = 4 * 1024 * 1024;

/// A shard's in-flight write bytes: how many it may hold and how many it
/// holds.
pub struct WriteBudget {
    capacity: NonZeroU64,
    held: AtomicU64,
    released: ResidencySignal,
}

impl WriteBudget {
    pub fn new(capacity: NonZeroU64) -> Arc<Self> {
        Arc::new(Self {
            capacity,
            held: AtomicU64::new(0),
            released: ResidencySignal::default(),
        })
    }

    /// One shard's slice of [`SHARE_DIVISOR`]'s share of the memory
    /// `machine` reports, never below [`FLOOR_BYTES`].
    pub fn capacity_for(machine: &MachineBounds) -> NonZeroU64 {
        let shards = u64::try_from(machine.shards).unwrap_or(u64::MAX).max(1);
        let share = machine
            .available_memory_bytes
            .unwrap_or(0)
            .div_euclid(SHARE_DIVISOR)
            .div_euclid(shards)
            .max(FLOOR_BYTES);
        NonZeroU64::new(share).unwrap_or(NonZeroU64::MIN)
    }

    /// Bytes reserved and not yet released.
    #[cfg(test)]
    pub fn held(&self) -> u64 {
        self.held.load(Ordering::Acquire)
    }

    /// Reserve `bytes` if they fit beside what is held. A request above the
    /// capacity is charged the whole capacity, so it fits once nothing else
    /// is held.
    pub fn try_reserve(self: &Arc<Self>, bytes: u64) -> Option<WriteReservation> {
        let bytes = bytes.clamp(1, self.capacity.get());
        self.held
            .try_update(Ordering::AcqRel, Ordering::Acquire, |held| {
                held.checked_add(bytes)
                    .filter(|after| *after <= self.capacity.get())
            })
            .ok()?;
        Some(WriteReservation {
            budget: Arc::clone(self),
            bytes,
        })
    }

    /// The releases so far. Note it before a reservation is tried, then wait
    /// with [`Self::released_after`] if it failed.
    pub fn epoch(&self) -> u64 {
        self.released.epoch()
    }

    /// `None` when bytes were released since `seen`; otherwise a receiver
    /// that resolves, disconnected, at the next release.
    pub fn released_after(&self, seen: u64) -> Option<flume::Receiver<()>> {
        self.released.listen(seen)
    }

    fn release(&self, bytes: u64) {
        self.held.fetch_sub(bytes, Ordering::AcqRel);
        self.released.notify();
    }
}

/// Bytes held against a [`WriteBudget`] until this is dropped.
pub struct WriteReservation {
    budget: Arc<WriteBudget>,
    bytes: u64,
}

impl WriteReservation {
    #[cfg(test)]
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
}

impl Drop for WriteReservation {
    fn drop(&mut self) {
        self.budget.release(self.bytes);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget(bytes: u64) -> Arc<WriteBudget> {
        WriteBudget::new(NonZeroU64::new(bytes).unwrap())
    }

    #[test]
    fn reservations_fit_until_the_capacity_is_held() {
        let budget = budget(1_000);
        let first = budget.try_reserve(600).unwrap();
        assert_eq!(budget.held(), 600);
        assert!(budget.try_reserve(401).is_none(), "over the capacity");
        let second = budget.try_reserve(400).unwrap();
        assert_eq!(budget.held(), 1_000);
        drop(first);
        assert_eq!(budget.held(), 400);
        drop(second);
        assert_eq!(budget.held(), 0);
    }

    #[test]
    fn a_write_larger_than_the_budget_is_admitted_alone() {
        let budget = budget(1_000);
        let huge = budget.try_reserve(5_000).unwrap();
        assert_eq!(huge.bytes(), 1_000);
        assert!(budget.try_reserve(1).is_none());
        drop(huge);
        let held = budget.try_reserve(1).unwrap();
        assert!(budget.try_reserve(5_000).is_none(), "not beside another");
        drop(held);
    }

    #[test]
    fn a_release_wakes_a_waiting_writer() {
        let budget = budget(100);
        let held = budget.try_reserve(100).unwrap();
        let seen = budget.epoch();
        assert!(budget.try_reserve(1).is_none());
        let wait = budget.released_after(seen).expect("nothing released yet");
        drop(held);
        assert!(wait.recv().is_err(), "the release disconnects the wait");
        assert!(budget.released_after(seen).is_none(), "already released");
        assert!(budget.try_reserve(1).is_some());
    }

    #[test]
    fn the_capacity_is_a_slice_of_the_memory_the_machine_reports() {
        let mut machine = MachineBounds {
            available_memory_bytes: Some(64 * 1024 * 1024 * 1024),
            shards: 4,
            ..MachineBounds::default()
        };
        assert_eq!(
            WriteBudget::capacity_for(&machine).get(),
            64 * 1024 * 1024 * 1024 / 16 / 4
        );
        machine.available_memory_bytes = None;
        assert_eq!(WriteBudget::capacity_for(&machine).get(), FLOOR_BYTES);
        machine.available_memory_bytes = Some(1024 * 1024);
        assert_eq!(WriteBudget::capacity_for(&machine).get(), FLOOR_BYTES);
    }
}
