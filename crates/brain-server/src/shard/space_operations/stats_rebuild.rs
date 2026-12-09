//! Attempt slots for the generations published by a shard's space registry.

use std::collections::HashMap;
use std::num::{NonZeroU64, NonZeroUsize};

use brain_storage::SpaceIdentity;
use parking_lot::Mutex;

use super::registry::{GenerationHooks, ResidentIdentity, SlotKey};
use super::LaneWork;

#[derive(Default)]
struct Slots {
    last_attempt: u64,
    attempts: HashMap<SpaceIdentity, NonZeroU64>,
}

pub struct StatsRebuildSlots(Mutex<Slots>);

impl StatsRebuildSlots {
    pub fn new(max_resident: NonZeroUsize) -> Self {
        Self(Mutex::new(Slots {
            attempts: HashMap::with_capacity(max_resident.get()),
            ..Slots::default()
        }))
    }

    #[cfg(test)]
    pub fn attempt(&self, identity: SpaceIdentity) -> Option<NonZeroU64> {
        self.0.lock().attempts.get(&identity).copied()
    }

    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.0.lock().attempts.len()
    }
}

impl<J: LaneWork> GenerationHooks<J> for StatsRebuildSlots {
    fn admitted(&self, _key: SlotKey, identity: ResidentIdentity<J>) {
        let mut slots = self.0.lock();
        let attempt = slots
            .last_attempt
            .checked_add(1)
            .and_then(NonZeroU64::new)
            .expect("stats attempt identifiers exhausted");
        slots.last_attempt = attempt.get();
        slots.attempts.insert(identity.space(), attempt);
    }

    fn withdrawn(&self, identity: SpaceIdentity) {
        self.0.lock().attempts.remove(&identity);
    }
}
