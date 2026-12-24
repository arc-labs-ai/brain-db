use std::num::NonZeroU32;

use brain_ops::{BackpressureCause, OpError};

use super::skip_background_space;

fn backpressure(cause: BackpressureCause) -> OpError {
    OpError::SpaceWriteBackpressure {
        cause,
        retry_after_ms: NonZeroU32::MIN,
    }
}

/// An overloaded owner, busy or draining lanes, and residency still held by an
/// earlier generation defer a space to the next sweep.
#[test]
fn transient_admission_refusals_defer_the_space_to_the_next_sweep() {
    for error in [
        OpError::Overloaded("owner overloaded".into()),
        backpressure(BackpressureCause::Busy),
        backpressure(BackpressureCause::ResidencyFull),
    ] {
        assert!(skip_background_space(&error), "{error:?} defers the space");
    }
}

/// Write-queue refusals and every other error are reported, not skipped.
#[test]
fn other_refusals_are_reported() {
    for error in [
        backpressure(BackpressureCause::QueueFull),
        backpressure(BackpressureCause::QueueDeadline),
        backpressure(BackpressureCause::ProcessingLag),
        OpError::Internal("store failed".into()),
    ] {
        assert!(!skip_background_space(&error), "{error:?} is reported");
    }
}
