use std::time::Duration;

use crate::executor::adaptive_cost::AdaptiveCost;

/// The rest of recall execution for one resident space generation. The lock-free record
/// occupies 24 bytes (three atomic u64s) inline with the generation's resident vectors.
#[derive(Default)]
pub struct SpaceRecallCosts {
    rest: AdaptiveCost,
}

impl SpaceRecallCosts {
    pub fn record_rest(&self, elapsed: Duration) {
        self.rest.record(elapsed);
    }

    /// The rest's estimate plus its deviation, and the deviation itself. Both are unknown
    /// until two recalls are measured: one recall says nothing of how far the next strays,
    /// so a deadline share reserves no rest from it and splits the time like an unmeasured
    /// stage.
    pub fn rest(&self) -> (Option<Duration>, Option<Duration>) {
        let spread = self.rest.spread();
        let upper = spread
            .zip(self.rest.mean())
            .map(|(spread, mean)| mean.saturating_add(spread));
        (upper, spread)
    }
}
