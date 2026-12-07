use std::sync::atomic::{AtomicU64, Ordering};

/// Reasons have append-only indices into [`REFUSAL_REASON_LABELS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefusalReason {
    OwnerBusy = 0,
    ScanBudget = 1,
    StreamLimit = 2,
}

pub const REFUSAL_REASON_LABELS: &[&str; RefusalReason::StreamLimit as usize + 1] =
    &["owner_busy", "scan_budget", "stream_limit"];

/// Operations have append-only indices into [`REFUSAL_OP_LABELS`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RefusalOp {
    Encode = 0,
    Recall = 1,
    Plan = 2,
    Reason = 3,
    Forget = 4,
    Link = 5,
    Unlink = 6,
    TxnBegin = 7,
    TxnCommit = 8,
    TxnAbort = 9,
    Subscribe = 10,
    SpaceCreate = 11,
    MemoryInspect = 12,
    /// A dispatched operation without a dedicated refusal label.
    Other = 13,
}

pub const REFUSAL_OP_LABELS: &[&str; RefusalOp::Other as usize + 1] = &[
    "encode",
    "recall",
    "plan",
    "reason",
    "forget",
    "link",
    "unlink",
    "txn_begin",
    "txn_commit",
    "txn_abort",
    "subscribe",
    "space_create",
    "memory_inspect",
    "other",
];

#[derive(Debug)]
pub struct RefusalMetrics {
    totals: [[AtomicU64; REFUSAL_OP_LABELS.len()]; REFUSAL_REASON_LABELS.len()],
}

impl RefusalMetrics {
    #[must_use]
    pub fn new() -> Self {
        Self {
            totals: std::array::from_fn(|_| std::array::from_fn(|_| AtomicU64::new(0))),
        }
    }

    pub fn record(&self, reason: RefusalReason, op: RefusalOp) {
        self.totals[reason as usize][op as usize].fetch_add(1, Ordering::Relaxed);
    }

    #[must_use]
    pub fn snapshot(&self) -> RefusalMetricsSnapshot {
        RefusalMetricsSnapshot {
            totals: std::array::from_fn(|reason| {
                std::array::from_fn(|op| self.totals[reason][op].load(Ordering::Relaxed))
            }),
        }
    }
}

impl Default for RefusalMetrics {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct RefusalMetricsSnapshot {
    /// Counters in reason order, then operation order.
    pub totals: [[u64; REFUSAL_OP_LABELS.len()]; REFUSAL_REASON_LABELS.len()],
}

impl RefusalMetricsSnapshot {
    #[must_use]
    pub fn count(&self, reason: RefusalReason, op: RefusalOp) -> u64 {
        self.totals[reason as usize][op as usize]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fresh_snapshot_is_zeroed() {
        assert_eq!(
            RefusalMetrics::new().snapshot().totals,
            [[0; REFUSAL_OP_LABELS.len()]; REFUSAL_REASON_LABELS.len()]
        );
    }

    #[test]
    fn record_increments_only_the_selected_reason_and_op() {
        let metrics = RefusalMetrics::new();
        metrics.record(RefusalReason::StreamLimit, RefusalOp::Subscribe);
        let snapshot = metrics.snapshot();

        for (reason, totals) in REFUSAL_REASON_LABELS.iter().zip(&snapshot.totals) {
            for (op, count) in REFUSAL_OP_LABELS.iter().zip(totals) {
                assert_eq!(
                    *count,
                    u64::from(*reason == "stream_limit" && *op == "subscribe")
                );
            }
        }
    }
}
