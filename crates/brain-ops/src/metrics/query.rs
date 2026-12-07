//! End-to-end RECALL (query) metric family.
//!
//! One recall = one observation here: total served, end-to-end wall
//! time, the effective fusion `k` the engine actually fused at, whether
//! the cross-encoder rerank stage reordered the list, and the answer
//! shape returned (Single / Many / None). Recorded from the RECALL
//! handler after the answer is shaped, from the executor's returned
//! metadata plus the final outcome — the hot path pays a handful of
//! atomic adds and two histogram observes.
//!
//! Same shared-by-`Arc` pattern as the worker families: the handler
//! side bumps the atomics, `brain-server`'s `/metrics` exposition reads
//! through [`QueryMetrics::snapshot`] on scrape.

use brain_telemetry::{
    label_enum, Buckets, Counter, CounterVec, Histogram, HistogramSnapshot, Labels, Unit,
};

/// Bucket bounds (milliseconds) for the end-to-end recall latency
/// histogram. Covers the ~1 ms in-memory hit through a multi-second
/// worst case (rerank model + deep graph walk); `+Inf` catches
/// anything past 5 s.
pub static QUERY_LATENCY_MS_BUCKETS: Buckets = Buckets {
    le: &[
        1.0, 2.5, 5.0, 10.0, 25.0, 50.0, 100.0, 250.0, 500.0, 1000.0, 2500.0, 5000.0,
    ],
    unit: Unit::Millis,
};

/// Bucket bounds (unitless) for the effective-fusion-`k` histogram.
/// Records the configured smoothing constant `k` that fusion ran at.
pub static QUERY_FUSION_K_BUCKETS: Buckets = Buckets {
    le: &[
        10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 150.0, 200.0,
    ],
    unit: Unit::Count,
};

label_enum! {
    pub enum QueryOutcome {
        Single => "single",
        Many => "many",
        None => "none",
    }
}

/// Label values published by the `outcome_total` counter family,
/// indexed by [`QueryOutcome`].
pub const QUERY_OUTCOME_LABELS: &[&str] = QueryOutcome::NAMES;

impl QueryOutcome {
    /// Returns the static exposition label without allocating.
    #[must_use]
    pub fn label(self) -> &'static str {
        Self::NAMES[self.index()]
    }
}

/// Metric family for end-to-end RECALL. One `Arc` is shared between the
/// RECALL handler (which records) and the `/metrics` exposition (which
/// snapshots).
pub struct QueryMetrics {
    total: Counter,
    latency_ms: Histogram,
    fusion_k: Histogram,
    rerank_invoked_total: Counter,
    /// Indexed by [`QueryOutcome`].
    outcome_total: CounterVec<QueryOutcome>,
}

impl QueryMetrics {
    /// Construct a zeroed instance.
    #[must_use]
    pub fn new() -> Self {
        Self {
            total: Counter::new(),
            latency_ms: Histogram::new(&QUERY_LATENCY_MS_BUCKETS),
            fusion_k: Histogram::new(&QUERY_FUSION_K_BUCKETS),
            rerank_invoked_total: Counter::new(),
            outcome_total: CounterVec::new(),
        }
    }

    /// Record one served recall. `latency_ms` is the handler-measured
    /// end-to-end wall time; `fusion_k` is the executor's effective
    /// fusion constant; `rerank_invoked` is true only when the
    /// cross-encoder actually reordered the fused list; `outcome` is the
    /// final answer shape.
    #[inline]
    pub fn record(
        &self,
        latency_ms: f64,
        fusion_k: u32,
        rerank_invoked: bool,
        outcome: QueryOutcome,
    ) {
        self.total.inc();
        self.latency_ms.observe_ms(latency_ms);
        self.fusion_k.observe_count(u64::from(fusion_k));
        if rerank_invoked {
            self.rerank_invoked_total.inc();
        }
        self.outcome_total.inc(outcome);
    }

    /// Read-only snapshot for `/metrics`.
    #[must_use]
    pub fn snapshot(&self) -> QueryMetricsSnapshot {
        let outcome_total = QueryOutcome::ALL
            .into_iter()
            .map(|outcome| self.outcome_total.get(outcome))
            .collect();
        QueryMetricsSnapshot {
            total: self.total.get(),
            latency_ms: self.latency_ms.snapshot(),
            fusion_k: self.fusion_k.snapshot(),
            rerank_invoked_total: self.rerank_invoked_total.get(),
            outcome_total,
        }
    }
}

impl std::fmt::Debug for QueryMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("QueryMetrics").finish_non_exhaustive()
    }
}

impl Default for QueryMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot of [`QueryMetrics`]. `outcome_total` is indexed
/// in [`QUERY_OUTCOME_LABELS`] order.
#[derive(Debug, Clone)]
pub struct QueryMetricsSnapshot {
    pub total: u64,
    pub latency_ms: HistogramSnapshot,
    pub fusion_k: HistogramSnapshot,
    pub rerank_invoked_total: u64,
    pub outcome_total: Vec<u64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn query_counters_round_trip() {
        let m = QueryMetrics::new();
        m.record(12.0, 60, true, QueryOutcome::Single);
        m.record(30.0, 80, false, QueryOutcome::Many);
        m.record(5.0, 40, true, QueryOutcome::None);
        m.record(6.0, 40, false, QueryOutcome::None);
        let s = m.snapshot();
        if !brain_telemetry::ENABLED {
            assert_eq!(s.total, 0);
            assert_eq!(s.latency_ms.count, 0);
            assert_eq!(s.outcome_total, vec![0; QueryOutcome::ALL.len()]);
            return;
        }
        assert_eq!(s.total, 4);
        assert_eq!(s.rerank_invoked_total, 2);
        assert_eq!(s.outcome_total[QueryOutcome::Single as usize], 1);
        assert_eq!(s.outcome_total[QueryOutcome::Many as usize], 1);
        assert_eq!(s.outcome_total[QueryOutcome::None as usize], 2);
        assert_eq!(s.latency_ms.count, 4);
        assert_eq!(s.fusion_k.count, 4);
    }

    #[test]
    fn query_outcome_labels_match_discriminants() {
        assert_eq!(QueryOutcome::Single.label(), "single");
        assert_eq!(QueryOutcome::Many.label(), "many");
        assert_eq!(QueryOutcome::None.label(), "none");
    }
}
