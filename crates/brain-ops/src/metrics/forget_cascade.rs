//! `ForgetCascadeWorker` metric family.
//!
//! Mirrors `AutoEdgeMetrics`: the writer bumps `drops_total` on a full
//! channel; the worker bumps everything else from inside its cycle
//! loop. Both ends hold the same `Arc<ForgetCascadeMetrics>` so a
//! `/metrics` snapshot covers them in one read.

use brain_telemetry::Counter;

/// Per-shard counters surfacing the cascade's behaviour. All fields are
/// monotonic — `snapshot()` is a point-in-time read suitable for
/// Prometheus exposition.
pub struct ForgetCascadeMetrics {
    drops_total: Counter,
    jobs_processed: Counter,
    statements_evidence_dropped: Counter,
    statements_tombstoned: Counter,
    statements_kept_stale: Counter,
    relations_tombstoned: Counter,
    relations_evidence_dropped: Counter,
    edges_unlinked: Counter,
    // Revert-path counters (soft-FORGET reversal via the undo log).
    revert_jobs_processed: Counter,
    revert_statements_reverted: Counter,
    revert_statements_untombstoned: Counter,
    revert_relations_reverted: Counter,
    revert_relations_untombstoned: Counter,
}

impl ForgetCascadeMetrics {
    /// Construct a zeroed instance. One per shard at startup, shared
    /// by `Arc` between the writer's enqueue path and the worker's
    /// cycle loop.
    #[must_use]
    pub fn new() -> Self {
        Self {
            drops_total: Counter::new(),
            jobs_processed: Counter::new(),
            statements_evidence_dropped: Counter::new(),
            statements_tombstoned: Counter::new(),
            statements_kept_stale: Counter::new(),
            relations_tombstoned: Counter::new(),
            relations_evidence_dropped: Counter::new(),
            edges_unlinked: Counter::new(),
            revert_jobs_processed: Counter::new(),
            revert_statements_reverted: Counter::new(),
            revert_statements_untombstoned: Counter::new(),
            revert_relations_reverted: Counter::new(),
            revert_relations_untombstoned: Counter::new(),
        }
    }

    /// Bumped by the writer's `try_send` path when the bounded
    /// cascade channel is full. The FORGET op itself still succeeds —
    /// readers will just see a stale-confidence statement until a
    /// later cascade catches up (admin manual re-trigger or a
    /// subsequent FORGET that drains the queue).
    #[inline]
    pub fn inc_drop(&self) {
        self.drops_total.inc();
    }

    /// Bumped once per processed job after a successful commit.
    #[inline]
    pub fn add_job_processed(&self) {
        self.jobs_processed.inc();
    }

    #[inline]
    pub fn add_statements_evidence_dropped(&self, n: u64) {
        self.statements_evidence_dropped.add(n);
    }

    #[inline]
    pub fn add_statements_tombstoned(&self, n: u64) {
        self.statements_tombstoned.add(n);
    }

    #[inline]
    pub fn add_statements_kept_stale(&self, n: u64) {
        self.statements_kept_stale.add(n);
    }

    #[inline]
    pub fn add_relations_tombstoned(&self, n: u64) {
        self.relations_tombstoned.add(n);
    }

    #[inline]
    pub fn add_relations_evidence_dropped(&self, n: u64) {
        self.relations_evidence_dropped.add(n);
    }

    #[inline]
    pub fn add_edges_unlinked(&self, n: u64) {
        self.edges_unlinked.add(n);
    }

    /// Bumped once per processed revert job after a successful commit.
    #[inline]
    pub fn add_revert_job_processed(&self) {
        self.revert_jobs_processed.inc();
    }

    #[inline]
    pub fn add_revert_statements_reverted(&self, n: u64) {
        self.revert_statements_reverted.add(n);
    }

    #[inline]
    pub fn add_revert_statements_untombstoned(&self, n: u64) {
        self.revert_statements_untombstoned.add(n);
    }

    #[inline]
    pub fn add_revert_relations_reverted(&self, n: u64) {
        self.revert_relations_reverted.add(n);
    }

    #[inline]
    pub fn add_revert_relations_untombstoned(&self, n: u64) {
        self.revert_relations_untombstoned.add(n);
    }

    #[must_use]
    pub fn snapshot(&self) -> ForgetCascadeMetricsSnapshot {
        ForgetCascadeMetricsSnapshot {
            drops_total: self.drops_total.get(),
            jobs_processed: self.jobs_processed.get(),
            statements_evidence_dropped: self.statements_evidence_dropped.get(),
            statements_tombstoned: self.statements_tombstoned.get(),
            statements_kept_stale: self.statements_kept_stale.get(),
            relations_tombstoned: self.relations_tombstoned.get(),
            relations_evidence_dropped: self.relations_evidence_dropped.get(),
            edges_unlinked: self.edges_unlinked.get(),
            revert_jobs_processed: self.revert_jobs_processed.get(),
            revert_statements_reverted: self.revert_statements_reverted.get(),
            revert_statements_untombstoned: self.revert_statements_untombstoned.get(),
            revert_relations_reverted: self.revert_relations_reverted.get(),
            revert_relations_untombstoned: self.revert_relations_untombstoned.get(),
        }
    }
}

impl std::fmt::Debug for ForgetCascadeMetrics {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForgetCascadeMetrics")
            .finish_non_exhaustive()
    }
}

impl Default for ForgetCascadeMetrics {
    fn default() -> Self {
        Self::new()
    }
}

/// Plain-data snapshot of [`ForgetCascadeMetrics`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ForgetCascadeMetricsSnapshot {
    pub drops_total: u64,
    pub jobs_processed: u64,
    pub statements_evidence_dropped: u64,
    pub statements_tombstoned: u64,
    pub statements_kept_stale: u64,
    pub relations_tombstoned: u64,
    pub relations_evidence_dropped: u64,
    pub edges_unlinked: u64,
    pub revert_jobs_processed: u64,
    pub revert_statements_reverted: u64,
    pub revert_statements_untombstoned: u64,
    pub revert_relations_reverted: u64,
    pub revert_relations_untombstoned: u64,
}
