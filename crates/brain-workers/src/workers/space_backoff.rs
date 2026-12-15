//! When a space worker may next reach a space's owner.
//!
//! A worker defers one space, or its whole pass, after the owner answers
//! that it cannot take the work now. Three answers defer a space:
//!
//! - a full write queue defers it until the owner's retry hint;
//! - an owner fault defers it by [`FAULT_BACKOFF_BASE_MS`], doubled for each
//!   further consecutive fault, up to [`FAULT_BACKOFF_MAX_MS`];
//! - an answer that will not change soon (a permanent failure, a missing
//!   credential) holds it for a fixed delay the worker names.
//!
//! A full queue and a hold neither add to nor reset the fault count; only
//! [`SpaceBackoff::forget`], after the space's work succeeds, resets it.

use std::collections::HashMap;

use super::space_derivation::SpaceDerivationTarget;

/// The most spaces whose backoff one worker remembers.
pub const SPACE_BACKOFF_CAPACITY: usize = 4096;

/// The delay after a space's first consecutive owner fault.
pub const FAULT_BACKOFF_BASE_MS: u32 = 1_000;

/// The longest delay after repeated owner faults.
pub const FAULT_BACKOFF_MAX_MS: u32 = 60_000;

/// The delay before retrying a space whose namespace lacks a required credential.
pub const NO_CREDENTIAL_RETRY_MS: u32 = 15 * 60_000;

/// When a space, or the whole pass, may next reach the owner.
///
/// Holds at most [`SPACE_BACKOFF_CAPACITY`] spaces. A space added at capacity
/// first drops every expired entry, then the entry due soonest.
#[derive(Default)]
pub struct SpaceBackoff {
    phase_due_unix_nanos: u64,
    provider_due_unix_nanos: u64,
    spaces: HashMap<SpaceDerivationTarget, SpaceDue>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProviderAdmission {
    Held,
    Probe,
    Open,
}

#[derive(Clone, Copy)]
struct SpaceDue {
    at_unix_nanos: u64,
    /// Consecutive owner faults.
    faults: u32,
}

impl SpaceBackoff {
    /// Whether the pass may list spaces at `now`.
    pub fn phase_due(&self, now: u64) -> bool {
        now >= self.phase_due_unix_nanos
    }

    pub fn next_due(&self, now: u64) -> Option<u64> {
        self.spaces
            .values()
            .map(|due| due.at_unix_nanos)
            .chain([self.phase_due_unix_nanos, self.provider_due_unix_nanos])
            .filter(|&due| due > now)
            .min()
    }

    /// Holds back the whole pass for the owner's retry hint.
    pub fn defer_phase(&mut self, now: u64, retry_after_ms: u32) {
        self.phase_due_unix_nanos = due_after(now, u64::from(retry_after_ms));
    }

    /// After a hold, a single probe can restore provider capacity.
    pub fn provider_admission(&self, now: u64) -> ProviderAdmission {
        match self.provider_due_unix_nanos {
            0 => ProviderAdmission::Open,
            due if now < due => ProviderAdmission::Held,
            _ => ProviderAdmission::Probe,
        }
    }

    pub fn provider_throttled(&mut self, now: u64, retry_after_ms: u64) {
        let delay = if retry_after_ms == 0 {
            u64::from(FAULT_BACKOFF_BASE_MS)
        } else {
            retry_after_ms
        };
        let due = due_after(now, delay);
        self.provider_due_unix_nanos = self.provider_due_unix_nanos.max(due);
    }

    /// Only a successful probe launched after the latest hold restores capacity.
    pub fn provider_recovered(&mut self, launched_at: u64) -> bool {
        if self.provider_admission(launched_at) != ProviderAdmission::Probe {
            return false;
        }
        self.provider_due_unix_nanos = 0;
        true
    }

    /// Whether `target` may be reached at `now`.
    pub fn space_due(&self, target: SpaceDerivationTarget, now: u64) -> bool {
        self.spaces
            .get(&target)
            .is_none_or(|due| due.at_unix_nanos <= now)
    }

    /// Defers `target` for the owner's full-queue retry hint.
    pub fn queue_full(&mut self, target: SpaceDerivationTarget, now: u64, retry_after_ms: u32) {
        let faults = self.faults(target);
        self.insert(
            target,
            due_after(now, u64::from(retry_after_ms)),
            faults,
            now,
        );
    }

    /// Records an owner fault and returns the delay it imposes.
    pub fn fault(&mut self, target: SpaceDerivationTarget, now: u64) -> u32 {
        let faults = self.faults(target).saturating_add(1);
        let delay_ms = fault_delay_ms(faults);
        self.insert(target, due_after(now, u64::from(delay_ms)), faults, now);
        delay_ms
    }

    /// Defers `target` for `delay_ms` and returns it.
    pub fn hold(&mut self, target: SpaceDerivationTarget, now: u64, delay_ms: u32) -> u32 {
        let faults = self.faults(target);
        self.insert(target, due_after(now, u64::from(delay_ms)), faults, now);
        delay_ms
    }

    /// Clears `target`'s delay and its fault count.
    pub fn forget(&mut self, target: SpaceDerivationTarget) {
        self.spaces.remove(&target);
    }

    fn faults(&self, target: SpaceDerivationTarget) -> u32 {
        self.spaces.get(&target).map_or(0, |due| due.faults)
    }

    fn insert(&mut self, target: SpaceDerivationTarget, at: u64, faults: u32, now: u64) {
        if !self.spaces.contains_key(&target) && self.spaces.len() >= SPACE_BACKOFF_CAPACITY {
            self.spaces.retain(|_, due| due.at_unix_nanos > now);
            if self.spaces.len() >= SPACE_BACKOFF_CAPACITY {
                let soonest = self
                    .spaces
                    .iter()
                    .min_by_key(|(_, due)| due.at_unix_nanos)
                    .map(|(space, _)| *space);
                if let Some(soonest) = soonest {
                    self.spaces.remove(&soonest);
                }
            }
        }
        self.spaces.insert(
            target,
            SpaceDue {
                at_unix_nanos: at,
                faults,
            },
        );
    }
}

/// The delay after the `faults`th consecutive fault, `faults >= 1`.
fn fault_delay_ms(faults: u32) -> u32 {
    let widened = u64::from(FAULT_BACKOFF_BASE_MS) << faults.saturating_sub(1).min(16);
    u32::try_from(widened.min(u64::from(FAULT_BACKOFF_MAX_MS))).unwrap_or(FAULT_BACKOFF_MAX_MS)
}

/// `now` plus a delay of at least one millisecond.
fn due_after(now: u64, delay_ms: u64) -> u64 {
    now.saturating_add(delay_ms.max(1).saturating_mul(1_000_000))
}

#[cfg(test)]
mod tests {
    use brain_core::{NamespaceId, SpaceId};

    use super::*;

    const NOW: u64 = 1_700_000_000_000_000_000;
    const MS: u64 = 1_000_000;

    fn space(i: u64) -> SpaceDerivationTarget {
        let mut bytes = [0u8; 16];
        bytes[..8].copy_from_slice(&(i + 1).to_be_bytes());
        SpaceDerivationTarget::new(NamespaceId::from(7), SpaceId::from(bytes))
    }

    #[test]
    fn provider_retry_hint_holds_admission_until_a_probe_can_recover() {
        let mut backoff = SpaceBackoff::default();
        assert_eq!(backoff.provider_admission(NOW), ProviderAdmission::Open);
        backoff.provider_throttled(NOW, 900);
        backoff.provider_throttled(NOW, 100);
        assert!(!backoff.provider_recovered(NOW));
        let due = NOW + 900 * MS;
        assert_eq!(backoff.next_due(NOW), Some(due));
        assert_eq!(backoff.provider_admission(due - 1), ProviderAdmission::Held);
        assert_eq!(backoff.provider_admission(due), ProviderAdmission::Probe);
        assert!(backoff.provider_recovered(due));
        assert_eq!(backoff.provider_admission(due), ProviderAdmission::Open);
    }

    #[test]
    fn fault_backoff_doubles_up_to_its_cap() {
        let mut backoff = SpaceBackoff::default();
        let delays: Vec<u32> = (0..10).map(|_| backoff.fault(space(0), NOW)).collect();
        assert_eq!(
            &delays[..7],
            &[1_000, 2_000, 4_000, 8_000, 16_000, 32_000, 60_000]
        );
        assert!(delays[7..]
            .iter()
            .all(|delay| *delay == FAULT_BACKOFF_MAX_MS));
        assert!(!backoff.space_due(space(0), NOW + 60_000 * MS - 1));
        assert!(backoff.space_due(space(0), NOW + 60_000 * MS));
        assert_eq!(fault_delay_ms(u32::MAX), FAULT_BACKOFF_MAX_MS);
    }

    #[test]
    fn queue_full_and_hold_keep_the_fault_count_and_forget_resets_it() {
        let mut backoff = SpaceBackoff::default();
        backoff.fault(space(0), NOW);
        backoff.queue_full(space(0), NOW, 250);
        assert!(!backoff.space_due(space(0), NOW + 249 * MS));
        assert!(backoff.space_due(space(0), NOW + 250 * MS));
        assert_eq!(backoff.hold(space(0), NOW, 900_000), 900_000);
        assert!(!backoff.space_due(space(0), NOW + 899_999 * MS));
        assert!(backoff.space_due(space(0), NOW + 900_000 * MS));
        assert_eq!(backoff.fault(space(0), NOW), 2_000);

        backoff.forget(space(0));
        assert!(backoff.space_due(space(0), NOW));
        assert_eq!(backoff.fault(space(0), NOW), 1_000);
    }

    #[test]
    fn phase_defers_until_its_retry_hint() {
        let mut backoff = SpaceBackoff::default();
        assert!(backoff.phase_due(NOW));
        backoff.defer_phase(NOW, 0);
        assert!(!backoff.phase_due(NOW));
        assert!(backoff.phase_due(NOW + MS));
    }

    /// The map stays within its capacity: an elapsed entry is dropped first,
    /// then the one due soonest.
    #[test]
    fn the_map_stays_bounded() {
        let capacity = SPACE_BACKOFF_CAPACITY as u64;
        let mut backoff = SpaceBackoff::default();
        for i in 0..capacity {
            backoff.queue_full(space(i), NOW, 1_000 + i as u32);
        }
        backoff.queue_full(space(capacity), NOW, 5_000_000);
        assert_eq!(backoff.spaces.len(), SPACE_BACKOFF_CAPACITY);
        assert!(
            backoff.space_due(space(0), NOW),
            "the soonest entry was dropped"
        );
        assert!(!backoff.space_due(space(1), NOW));
        assert!(!backoff.space_due(space(capacity), NOW));

        let later = NOW + 1_010 * MS;
        backoff.queue_full(space(capacity + 1), later, 1_000);
        // Spaces 1..=10 have elapsed; the new space takes one of their places.
        assert_eq!(backoff.spaces.len(), SPACE_BACKOFF_CAPACITY - 10 + 1);
        assert!(backoff.space_due(space(5), later));
        assert!(!backoff.space_due(space(20), later));

        for i in 0..(capacity + 10) {
            backoff.fault(space(capacity + 2 + i), later);
        }
        assert_eq!(backoff.spaces.len(), SPACE_BACKOFF_CAPACITY);
    }
}
