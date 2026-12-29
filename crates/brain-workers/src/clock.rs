//! The time a worker reads: wall-clock Unix nanoseconds for the decision instant a cycle
//! stamps into records, and a monotonic instant for the cycle's time limit.

use std::time::Instant;

/// A worker's time source, resolved once and handed to the worker at construction.
/// Monotonic readings never move backwards.
pub trait WorkerClock {
    fn unix_nanos(&self) -> u64;
    fn monotonic_now(&self) -> Instant;
}

/// The system's wall clock and monotonic clock.
#[derive(Clone, Copy, Debug, Default)]
pub struct SystemWorkerClock;

impl WorkerClock for SystemWorkerClock {
    fn unix_nanos(&self) -> u64 {
        brain_ops::clock::now_unix_nanos()
    }

    fn monotonic_now(&self) -> Instant {
        Instant::now()
    }
}
