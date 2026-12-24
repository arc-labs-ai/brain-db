#[cfg(feature = "telemetry")]
use brain_protocol::receipt::ReceiptOutcome;
use brain_protocol::{receipt::Receipt, Opcode};

use brain_protocol::receipt::Stage;

const OP_SLOTS: usize = 512;
const BUCKETS: usize = 32;

#[derive(Clone, Copy, Default)]
pub struct StageHistogram {
    buckets: [u64; BUCKETS],
    sum_us: u64,
}

impl StageHistogram {
    #[must_use]
    pub fn buckets(&self) -> &[u64; BUCKETS] {
        &self.buckets
    }

    #[must_use]
    pub fn sum_us(&self) -> u64 {
        self.sum_us
    }

    #[cfg(feature = "telemetry")]
    fn record(&mut self, us: u64) {
        let bucket = (63 - (us | 1).leading_zeros()).min(31) as usize;
        self.buckets[bucket] += 1;
        self.sum_us = self.sum_us.saturating_add(us);
    }
}

#[derive(Clone, Default)]
pub struct OperationCounts {
    outcomes: [u64; 3],
    duration: StageHistogram,
    stages: [StageHistogram; Stage::COUNT],
}

impl OperationCounts {
    #[must_use]
    pub fn outcomes(&self) -> &[u64; 3] {
        &self.outcomes
    }

    #[must_use]
    pub fn duration(&self) -> &StageHistogram {
        &self.duration
    }

    #[must_use]
    pub fn stages(&self) -> &[StageHistogram; Stage::COUNT] {
        &self.stages
    }
}

pub struct RecorderSnapshot(Box<[OperationCounts]>);

impl RecorderSnapshot {
    #[must_use]
    pub fn new() -> Self {
        Self(
            vec![
                OperationCounts::default();
                if cfg!(feature = "telemetry") {
                    OP_SLOTS
                } else {
                    0
                }
            ]
            .into_boxed_slice(),
        )
    }

    pub fn operations(&self) -> impl Iterator<Item = (Opcode, &OperationCounts)> {
        self.0.iter().enumerate().filter_map(|(index, counts)| {
            Opcode::from_u16(index as u16)
                .ok()
                .filter(|op| op.is_request())
                .map(|op| (op, counts))
        })
    }
}

impl Default for RecorderSnapshot {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Recorder {
    #[cfg(feature = "telemetry")]
    enabled: bool,
    counts: RecorderSnapshot,
}

impl Recorder {
    #[must_use]
    pub fn with_capacity(_capacity: usize) -> Self {
        Self {
            #[cfg(feature = "telemetry")]
            enabled: true,
            counts: RecorderSnapshot::new(),
        }
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        #[cfg(feature = "telemetry")]
        {
            self.enabled = enabled;
        }
        #[cfg(not(feature = "telemetry"))]
        {
            let _enabled = enabled;
        }
    }

    #[cfg(feature = "telemetry")]
    pub fn fold(&mut self, receipt: &Receipt) {
        if !self.enabled {
            return;
        }
        let Some(counts) = self.counts.0.get_mut(usize::from(receipt.op)) else {
            return;
        };
        let outcome = match receipt.outcome {
            ReceiptOutcome::Ok => 0,
            ReceiptOutcome::Refused { .. } => 1,
            ReceiptOutcome::Failed { .. } => 2,
        };
        counts.outcomes[outcome] += 1;
        counts.duration.record(receipt.total_us);
        for (stage, us) in receipt.stages_us.iter() {
            counts.stages[stage].record(us);
        }
    }

    #[cfg(not(feature = "telemetry"))]
    #[inline(always)]
    pub fn fold(&mut self, _receipt: &Receipt) {}

    pub fn snapshot_into(&self, target: &mut RecorderSnapshot) {
        target.0.clone_from_slice(&self.counts.0);
    }

    #[must_use]
    pub fn snapshot(&self) -> RecorderSnapshot {
        let mut target = RecorderSnapshot::new();
        self.snapshot_into(&mut target);
        target
    }
}
