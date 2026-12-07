//! `AmbiguityResolverWorker` metric family.
//!
//! Lives in `brain-ops` (not `brain-workers`) so `/metrics` exposition
//! in `brain-server` can read snapshots without forming a
//! `brain-server -> brain-workers` dependency edge — mirrors the other
//! background-worker families (`auto_edge`, `extractor`, `confidence_sweep`).

use brain_telemetry::{at_least, Counter, Gauge, Histogram, HistogramSnapshot, Level};

use super::histograms::DEFAULT_CYCLE_BUCKETS_SECONDS;

/// Counters + histogram for the ambiguity-resolver / merge-review-queue
/// worker. One per shard; shared by `Arc` between the worker (the
/// producer) and the metrics exposition path (the consumer).
pub struct AmbiguityResolverMetrics {
    /// One per `tick()` call, regardless of work done.
    sweeps_total: Counter,
    /// Pending proposals the worker promoted to an actual `merge_entity`
    /// call because their recomputed cosine cleared the auto-apply
    /// threshold.
    proposals_promoted_to_merge_total: Counter,
    /// Proposals the worker marked Rejected because their recomputed
    /// cosine fell below the partial-match floor (no longer plausible).
    proposals_rejected_total: Counter,
    /// Proposals the worker marked Expired because they sat in Pending
    /// past the `expire_after_secs` window.
    proposals_expired_total: Counter,
    /// Errors the worker encountered re-running the embedder or
    /// invoking `merge_entity`. Bumped per failure; the worker logs a
    /// warn and leaves the proposal Pending for the next tick.
    errors_total: Counter,
    /// Gauge: pending proposals observed at the start of the most
    /// recent sweep. Updated once per cycle.
    pending_queue_depth: Gauge,
    /// Wall-clock per sweep (one observe per cycle).
    sweep_duration_seconds: Histogram,
}

impl AmbiguityResolverMetrics {
    /// Create zeroed metrics and allocate storage for the fixed histogram buckets when enabled.
    #[must_use]
    pub fn new() -> Self {
        Self {
            sweeps_total: Counter::new(),
            proposals_promoted_to_merge_total: Counter::new(),
            proposals_rejected_total: Counter::new(),
            proposals_expired_total: Counter::new(),
            errors_total: Counter::new(),
            pending_queue_depth: Gauge::new(),
            sweep_duration_seconds: Histogram::new(&DEFAULT_CYCLE_BUCKETS_SECONDS),
        }
    }

    /// Count a sweep without allocating.
    #[inline]
    pub fn inc_sweeps(&self) {
        self.sweeps_total.inc();
    }

    /// Count proposals promoted to a merge without allocating.
    #[inline]
    pub fn add_promoted(&self, n: u64) {
        self.proposals_promoted_to_merge_total.add(n);
    }

    /// Count rejected proposals without allocating.
    #[inline]
    pub fn add_rejected(&self, n: u64) {
        self.proposals_rejected_total.add(n);
    }

    /// Count expired proposals without allocating.
    #[inline]
    pub fn add_expired(&self, n: u64) {
        self.proposals_expired_total.add(n);
    }

    /// Count a sweep error without allocating.
    #[inline]
    pub fn inc_errors(&self) {
        self.errors_total.inc();
    }

    /// Replace the pending proposal count without allocating.
    #[inline]
    pub fn set_pending_queue_depth(&self, n: u64) {
        self.pending_queue_depth.set(n as i64);
    }

    /// Record sweep wall time at the Timers tier or above without allocating.
    #[inline]
    pub fn observe_sweep_duration(&self, seconds: f64) {
        if at_least(Level::Timers) {
            self.sweep_duration_seconds
                .observe_ns((seconds * 1_000_000_000.0).round() as u64);
        }
    }

    /// Read metric values and allocate the enabled cumulative bucket counts for enabled histograms.
    #[must_use]
    pub fn snapshot(&self) -> AmbiguityResolverMetricsSnapshot {
        AmbiguityResolverMetricsSnapshot {
            sweeps_total: self.sweeps_total.get(),
            proposals_promoted_to_merge_total: self.proposals_promoted_to_merge_total.get(),
            proposals_rejected_total: self.proposals_rejected_total.get(),
            proposals_expired_total: self.proposals_expired_total.get(),
            errors_total: self.errors_total.get(),
            pending_queue_depth: self.pending_queue_depth.get() as u64,
            sweep_duration_seconds: self.sweep_duration_seconds.snapshot(),
        }
    }
}

impl std::fmt::Debug for AmbiguityResolverMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("AmbiguityResolverMetrics")
            .field(&self.snapshot())
            .finish()
    }
}

impl Default for AmbiguityResolverMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot of [`AmbiguityResolverMetrics`]. Crosses the
/// shard boundary via `flume` like the other worker snapshots.
#[derive(Debug, Clone)]
pub struct AmbiguityResolverMetricsSnapshot {
    pub sweeps_total: u64,
    pub proposals_promoted_to_merge_total: u64,
    pub proposals_rejected_total: u64,
    pub proposals_expired_total: u64,
    pub errors_total: u64,
    pub pending_queue_depth: u64,
    pub sweep_duration_seconds: HistogramSnapshot,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_depth_is_a_gauge_not_a_counter() {
        let m = AmbiguityResolverMetrics::new();
        m.set_pending_queue_depth(10);
        assert_eq!(
            m.snapshot().pending_queue_depth,
            if brain_telemetry::ENABLED { 10 } else { 0 }
        );
        m.set_pending_queue_depth(3);
        assert_eq!(
            m.snapshot().pending_queue_depth,
            if brain_telemetry::ENABLED { 3 } else { 0 },
            "gauge writes overwrite, not accumulate",
        );
    }
}
