//! `CausalEdgeWorker` metric family.

use brain_telemetry::{
    at_least, label_enum, Counter, CounterVec, Gauge, Histogram, HistogramSnapshot, Level,
};

use super::histograms::DEFAULT_CYCLE_BUCKETS_SECONDS;

label_enum! {
    pub enum CausalSkipReason {
        NonCausalPredicate => "non_causal_predicate",
        LowConfidence => "low_confidence",
        NoEvidence => "no_evidence",
        ObjectNotEntity => "object_not_entity",
        NoRelatedStatement => "no_related_statement",
        StatementMissing => "statement_missing",
    }
}

pub struct CausalEdgeMetrics {
    drops_total: Counter,
    edges_written_total: Counter,
    skipped: CounterVec<CausalSkipReason>,
    /// Gauge — how many causal predicates the worker resolved on this
    /// shard. Bumped on first successful resolve; 0 means the worker
    /// has no causal vocabulary and every drained enqueue no-ops.
    predicate_whitelist_resolved: Gauge,
    cycle_duration_seconds: Histogram,
}

impl CausalEdgeMetrics {
    /// Create zeroed metrics and allocate storage for the fixed histogram buckets when enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            drops_total: Counter::new(),
            edges_written_total: Counter::new(),
            skipped: CounterVec::new(),
            predicate_whitelist_resolved: Gauge::new(),
            cycle_duration_seconds: Histogram::new(&DEFAULT_CYCLE_BUCKETS_SECONDS),
        }
    }

    /// Count a dropped enqueue without allocating.
    #[inline]
    pub fn inc_drop(&self) {
        self.drops_total.inc();
    }

    /// Count persisted edges without allocating.
    #[inline]
    pub fn add_edges_written(&self, n: u64) {
        self.edges_written_total.add(n);
    }

    /// Count a skipped statement under its reason without allocating.
    #[inline]
    pub fn inc_skip(&self, reason: CausalSkipReason) {
        self.skipped.inc(reason);
    }

    /// Replace the resolved causal predicate count without allocating.
    #[inline]
    pub fn set_whitelist_resolved(&self, n: u64) {
        self.predicate_whitelist_resolved.set(n as i64);
    }

    /// Record cycle wall time at the Timers tier or above without allocating.
    #[inline]
    pub fn observe_cycle_duration(&self, seconds: f64) {
        if at_least(Level::Timers) {
            self.cycle_duration_seconds
                .observe_ns((seconds * 1_000_000_000.0).round() as u64);
        }
    }

    /// Read metric values and allocate the enabled cumulative bucket counts for enabled histograms.
    #[must_use]
    pub fn snapshot(&self) -> CausalEdgeMetricsSnapshot {
        CausalEdgeMetricsSnapshot {
            drops_total: self.drops_total.get(),
            edges_written_total: self.edges_written_total.get(),
            skipped_non_causal_predicate: self.skipped.get(CausalSkipReason::NonCausalPredicate),
            skipped_low_confidence: self.skipped.get(CausalSkipReason::LowConfidence),
            skipped_no_evidence: self.skipped.get(CausalSkipReason::NoEvidence),
            skipped_object_not_entity: self.skipped.get(CausalSkipReason::ObjectNotEntity),
            skipped_no_related_statement: self.skipped.get(CausalSkipReason::NoRelatedStatement),
            skipped_statement_missing: self.skipped.get(CausalSkipReason::StatementMissing),
            predicate_whitelist_resolved: self.predicate_whitelist_resolved.get() as u64,
            cycle_duration_seconds: self.cycle_duration_seconds.snapshot(),
        }
    }
}

impl std::fmt::Debug for CausalEdgeMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("CausalEdgeMetrics")
            .field(&self.snapshot())
            .finish()
    }
}

impl Default for CausalEdgeMetrics {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Debug, Clone)]
pub struct CausalEdgeMetricsSnapshot {
    pub drops_total: u64,
    pub edges_written_total: u64,
    pub skipped_non_causal_predicate: u64,
    pub skipped_low_confidence: u64,
    pub skipped_no_evidence: u64,
    pub skipped_object_not_entity: u64,
    pub skipped_no_related_statement: u64,
    pub skipped_statement_missing: u64,
    pub predicate_whitelist_resolved: u64,
    pub cycle_duration_seconds: HistogramSnapshot,
}
