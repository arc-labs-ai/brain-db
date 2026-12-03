use std::time::{Duration, Instant};

#[derive(Clone, Copy)]
pub(super) struct CycleDeadline {
    at: Instant,
}

impl CycleDeadline {
    pub(super) fn new(started: Instant, max_runtime: Duration) -> Self {
        Self {
            at: started + max_runtime,
        }
    }

    pub(super) fn remaining(self) -> Duration {
        self.at.saturating_duration_since(Instant::now())
    }

    pub(super) fn expired(self) -> bool {
        self.remaining().is_zero()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extractor_cycle_deadline_counts_from_cycle_start() {
        let budget = Duration::from_secs(60);
        let started = Instant::now() - Duration::from_secs(1);
        let deadline = CycleDeadline::new(started, budget);
        assert!(deadline.remaining() <= budget - Duration::from_secs(1));
        assert!(!deadline.expired());
    }

    #[test]
    fn extractor_cycle_deadline_saturates_at_zero() {
        let deadline = CycleDeadline::new(Instant::now(), Duration::ZERO);
        assert_eq!(deadline.remaining(), Duration::ZERO);
        assert!(deadline.expired());
    }
}
