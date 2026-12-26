//! Deep tests of [`SpaceBackoff`]: the per-space and per-pass delays a space
//! worker honours before it reaches an owner again.
//!
//! Guarantees this file proves:
//! - **Zero hints:** an owner's `QueueFull { retry_after_ms: 0 }` never makes a
//!   space due again within a busy-loop interval; it waits at least the fault
//!   base, as a zero provider hint already does.
//! - **Phase deferral:** a later, shorter pass-wide hint never shortens an
//!   earlier, longer one; a longer one extends it.
//! - **Capacity:** at [`SPACE_BACKOFF_CAPACITY`] the map stays bounded, never
//!   evicts a space due later than the one it drops, and a space evicted
//!   under that pressure keeps escalating its consecutive-fault delay.
//!
//! The oracle is the backoff's own read side (`space_due`, `phase_due`,
//! `next_due`, `provider_admission`) after each transition.

use brain_core::{NamespaceId, SpaceId};

use super::space_backoff::{
    ProviderAdmission, SpaceBackoff, FAULT_BACKOFF_BASE_MS, FAULT_BACKOFF_MAX_MS,
    SPACE_BACKOFF_CAPACITY,
};
use super::SpaceDerivationTarget;

const NOW: u64 = 1_700_000_000_000_000_000;
const MS: u64 = 1_000_000;

fn space(i: u64) -> SpaceDerivationTarget {
    let mut bytes = [0u8; 16];
    bytes[..8].copy_from_slice(&(i + 1).to_be_bytes());
    SpaceDerivationTarget::new(NamespaceId::from(9), SpaceId::from(bytes))
}

/// Fill the map to capacity with spaces `first..first + capacity`, each held
/// for `delay_ms`.
fn fill(backoff: &mut SpaceBackoff, first: u64, delay_ms: u32) {
    for i in first..first + SPACE_BACKOFF_CAPACITY as u64 {
        backoff.queue_full(space(i), NOW, delay_ms);
    }
}

mod zero_hints {
    use super::*;

    /// The provider path's mapping, pinned so the queue-full expectation below
    /// is the same rule rather than a new one.
    #[test]
    fn a_zero_provider_hint_holds_admission_for_the_fault_base() {
        let mut backoff = SpaceBackoff::default();
        backoff.provider_throttled(NOW, 0);
        let base = NOW + u64::from(FAULT_BACKOFF_BASE_MS) * MS;
        assert_eq!(
            backoff.provider_admission(base - 1),
            ProviderAdmission::Held
        );
        assert_eq!(backoff.provider_admission(base), ProviderAdmission::Probe);
        assert_eq!(backoff.next_due(NOW), Some(base));
    }

    #[test]
    fn a_zero_queue_full_hint_waits_at_least_the_fault_base() {
        let mut backoff = SpaceBackoff::default();
        backoff.queue_full(space(0), NOW, 0);
        let base = NOW + u64::from(FAULT_BACKOFF_BASE_MS) * MS;
        assert!(
            !backoff.space_due(space(0), NOW + 2 * MS),
            "a full queue with no hint must not be retried within milliseconds"
        );
        assert!(!backoff.space_due(space(0), base - 1));
        assert!(backoff.space_due(space(0), base));
    }

    #[test]
    fn a_non_zero_queue_full_hint_is_honoured_exactly() {
        let mut backoff = SpaceBackoff::default();
        backoff.queue_full(space(0), NOW, 7);
        assert!(!backoff.space_due(space(0), NOW + 7 * MS - 1));
        assert!(backoff.space_due(space(0), NOW + 7 * MS));
        assert_eq!(backoff.next_due(NOW), Some(NOW + 7 * MS));
    }
}

mod phase_deferral {
    use super::*;

    #[test]
    fn a_shorter_later_phase_hint_does_not_shorten_a_longer_deferral() {
        let mut backoff = SpaceBackoff::default();
        backoff.defer_phase(NOW, 60_000);
        backoff.defer_phase(NOW, 1_000);
        assert!(
            !backoff.phase_due(NOW + 1_000 * MS),
            "the owner's 60 s backpressure request still stands"
        );
        assert!(!backoff.phase_due(NOW + 60_000 * MS - 1));
        assert!(backoff.phase_due(NOW + 60_000 * MS));
    }

    #[test]
    fn a_longer_later_phase_hint_extends_a_shorter_deferral() {
        let mut backoff = SpaceBackoff::default();
        backoff.defer_phase(NOW, 1_000);
        backoff.defer_phase(NOW, 60_000);
        assert!(!backoff.phase_due(NOW + 1_000 * MS));
        assert!(!backoff.phase_due(NOW + 60_000 * MS - 1));
        assert!(backoff.phase_due(NOW + 60_000 * MS));
    }

    #[test]
    fn a_phase_deferral_does_not_defer_any_space() {
        let mut backoff = SpaceBackoff::default();
        backoff.defer_phase(NOW, 60_000);
        assert!(!backoff.phase_due(NOW));
        assert!(backoff.space_due(space(0), NOW));
        assert_eq!(backoff.next_due(NOW), Some(NOW + 60_000 * MS));
    }
}

mod capacity {
    use super::*;

    #[test]
    fn at_capacity_the_soonest_space_is_dropped_and_every_later_one_kept() {
        let capacity = SPACE_BACKOFF_CAPACITY as u64;
        let mut backoff = SpaceBackoff::default();
        // Space 0 is due soonest; every other space is due at 600 s.
        backoff.queue_full(space(0), NOW, 10);
        for i in 1..capacity {
            backoff.queue_full(space(i), NOW, 600_000);
        }
        backoff.queue_full(space(capacity), NOW, 600_000);
        assert!(backoff.space_due(space(0), NOW), "the soonest was dropped");
        for i in 1..=capacity {
            assert!(
                !backoff.space_due(space(i), NOW + 599_999 * MS),
                "space {i} was due later than the dropped one and must be kept"
            );
        }
    }

    #[test]
    fn updating_a_space_already_held_at_capacity_evicts_nothing() {
        let capacity = SPACE_BACKOFF_CAPACITY as u64;
        let mut backoff = SpaceBackoff::default();
        fill(&mut backoff, 0, 600_000);
        backoff.fault(space(0), NOW);
        for i in 0..capacity {
            assert!(
                !backoff.space_due(space(i), NOW + 999 * MS),
                "space {i} lost its delay"
            );
        }
    }

    #[test]
    fn a_space_evicted_at_capacity_keeps_its_consecutive_fault_count() {
        let mut backoff = SpaceBackoff::default();
        // The faulting space: five faults escalate it to 16 s.
        let faulty = space(1_000_000);
        let delays: Vec<u32> = (0..5).map(|_| backoff.fault(faulty, NOW)).collect();
        assert_eq!(delays, vec![1_000, 2_000, 4_000, 8_000, 16_000]);
        // Many tenants back off for 10 min: the faulting space is now the
        // soonest-due entry, and one more newcomer pushes it out.
        fill(&mut backoff, 0, 600_000);
        assert!(backoff.space_due(faulty, NOW), "it was the eviction victim");

        let next = backoff.fault(faulty, NOW);
        assert_eq!(
            next, 32_000,
            "the sixth consecutive fault must double the fifth's delay"
        );
        assert!(next <= FAULT_BACKOFF_MAX_MS);
    }
}
