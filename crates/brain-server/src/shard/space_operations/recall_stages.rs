//! The stages of a resident RECALL on this shard and the share of a recall's
//! remaining deadline each one waits for.
//!
//! A stage waits for the time that remains less the measured mean cost of
//! every stage still to run after it, and never less than its measured mean
//! cost against the measured mean cost of itself and every stage still to run;
//! execution, the last stage, runs to the deadline itself.

use std::time::{Duration, Instant};

use brain_core::deadline::{MeasuredCost, RequestDeadline, StageShare};

/// One stage of a resident RECALL, in the order they run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecallStage {
    /// Parsing and embedding the cue.
    CueEmbed,
    /// Waiting for the space to be resident and admit the read.
    Residency,
    /// Waiting for the space's resident statement vectors.
    StatementVectors,
    /// Executing the plan.
    Execute,
}

impl RecallStage {
    const COUNT: usize = 4;

    fn index(self) -> usize {
        match self {
            Self::CueEmbed => 0,
            Self::Residency => 1,
            Self::StatementVectors => 2,
            Self::Execute => 3,
        }
    }
}

/// The measured cost of each recall stage on one shard.
#[derive(Debug, Default)]
pub struct RecallStageCosts {
    costs: [MeasuredCost; RecallStage::COUNT],
}

impl RecallStageCosts {
    /// Record that `stage` took `took`.
    pub fn record(&self, stage: RecallStage, took: Duration) {
        self.costs[stage.index()].record(took);
    }

    /// The instant the first of `stages`, starting at `now`, must finish by:
    /// its share of what remains of `deadline` against every stage in
    /// `stages`, which lists the stages this recall still runs, in order.
    pub fn until(
        &self,
        deadline: &RequestDeadline,
        now: Instant,
        stages: &[RecallStage],
    ) -> Instant {
        let costs: Vec<Option<Duration>> = stages
            .iter()
            .map(|stage| self.costs[stage.index()].mean())
            .collect();
        deadline.stage_until(now, StageShare::of_costs(&costs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_stage_waits_for_what_remains_past_the_later_stages_measured_costs() {
        let costs = RecallStageCosts::default();
        costs.record(RecallStage::CueEmbed, Duration::from_millis(30));
        costs.record(RecallStage::Residency, Duration::from_millis(10));
        costs.record(RecallStage::Execute, Duration::from_millis(60));
        let now = Instant::now();
        let deadline = RequestDeadline::at(now + Duration::from_secs(1));
        let stages = [
            RecallStage::CueEmbed,
            RecallStage::Residency,
            RecallStage::Execute,
        ];
        assert_eq!(
            costs.until(&deadline, now, &stages) - now,
            Duration::from_millis(930)
        );
        assert_eq!(
            costs.until(&deadline, now, &stages[1..]) - now,
            Duration::from_millis(940)
        );
        assert_eq!(
            costs.until(&deadline, now, &stages[2..]),
            deadline.expires_at()
        );
    }
}
