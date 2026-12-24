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

    /// The rest's estimate plus its deviation, and the deviation itself. The estimate is
    /// unknown before the first sample and the deviation is unknown before the second.
    pub fn rest(&self) -> (Option<Duration>, Option<Duration>) {
        let spread = self.rest.spread();
        let upper = self
            .rest
            .mean()
            .map(|mean| mean.saturating_add(spread.unwrap_or_default()));
        (upper, spread)
    }
}
