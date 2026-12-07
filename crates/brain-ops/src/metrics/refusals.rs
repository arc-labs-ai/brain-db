use brain_telemetry::{CounterVec, Labels};

brain_telemetry::label_enum! {
    pub enum RefusalReason {
        OwnerBusy => "owner_busy",
        ScanBudget => "scan_budget",
        StreamLimit => "stream_limit",
    }
}

/// Refusal reason label values in declaration order.
pub const REFUSAL_REASON_LABELS: &[&str] = RefusalReason::NAMES;

brain_telemetry::label_enum! {
    pub enum RefusalOp {
        Encode => "encode",
        Recall => "recall",
        Plan => "plan",
        Reason => "reason",
        Forget => "forget",
        Link => "link",
        Unlink => "unlink",
        TxnBegin => "txn_begin",
        TxnCommit => "txn_commit",
        TxnAbort => "txn_abort",
        Subscribe => "subscribe",
        SpaceCreate => "space_create",
        MemoryInspect => "memory_inspect",
        Other => "other",
    }
}

/// Operation label values in declaration order.
pub const REFUSAL_OP_LABELS: &[&str] = RefusalOp::NAMES;

#[derive(Clone, Copy)]
struct RefusalLabel {
    reason: RefusalReason,
    op: RefusalOp,
}

impl Labels for RefusalLabel {
    // Each reason occupies one row of operation labels. The snapshot keeps both axes.
    const NAMES: &'static [&'static str] = &{
        let mut names = [""; REFUSAL_REASON_LABELS.len() * REFUSAL_OP_LABELS.len()];
        let mut index = 0;
        while index < names.len() {
            names[index] = REFUSAL_OP_LABELS[index % REFUSAL_OP_LABELS.len()];
            index += 1;
        }
        names
    };

    #[inline]
    fn index(self) -> usize {
        self.reason.index() * REFUSAL_OP_LABELS.len() + self.op.index()
    }
}

/// One counter per pair of refusal reason and operation.
pub struct RefusalMetrics {
    totals: CounterVec<RefusalLabel>,
}

impl RefusalMetrics {
    /// Creates zeroed counters for the fixed set of label pairs when enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            totals: CounterVec::new(),
        }
    }

    /// Increments the selected pair's counter without allocating.
    #[inline]
    pub fn record(&self, reason: RefusalReason, op: RefusalOp) {
        self.totals.inc(RefusalLabel { reason, op });
    }

    /// Reads each counter into a fixed-size array without allocating.
    #[must_use]
    pub fn snapshot(&self) -> RefusalMetricsSnapshot {
        RefusalMetricsSnapshot {
            totals: RefusalReason::ALL.map(|reason| {
                RefusalOp::ALL.map(|op| self.totals.get(RefusalLabel { reason, op }))
            }),
        }
    }
}

impl std::fmt::Debug for RefusalMetrics {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RefusalMetrics")
            .field("totals", &self.snapshot().totals)
            .finish()
    }
}

impl Default for RefusalMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Refusal counts indexed by reason and operation.
#[derive(Debug, Clone)]
pub struct RefusalMetricsSnapshot {
    /// Counters in reason order, then operation order.
    pub totals: [[u64; REFUSAL_OP_LABELS.len()]; REFUSAL_REASON_LABELS.len()],
}

impl RefusalMetricsSnapshot {
    /// Returns one reason and operation pair's count by index.
    #[must_use]
    pub fn count(&self, reason: RefusalReason, op: RefusalOp) -> u64 {
        self.totals[reason.index()][op.index()]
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
                    u64::from(
                        brain_telemetry::ENABLED && *reason == "stream_limit" && *op == "subscribe"
                    )
                );
            }
        }
    }
}
