//! Per-worker metrics.
//!
//! Counters are published through atomics and read out by the
//! tracing/OpenTelemetry plumbing. [`WorkerMetrics::snapshot`] returns a
//! plain [`MetricsSnapshot`] so callers — tests, admin handlers — do not
//! have to chase atomics by hand.

use std::sync::atomic::{AtomicU64, Ordering};

#[derive(Default, Debug)]
pub struct WorkerMetrics {
    /// — `brain_worker_cycles_total`.
    pub cycles_total: AtomicU64,
    /// — `brain_worker_processed_total`.
    pub processed_total: AtomicU64,
    /// — `brain_worker_errors_total`. Counts every failed cycle, including
    /// panics (so this stays the single "all failures" series).
    pub errors_total: AtomicU64,
    /// — `brain_worker_panics_total`. The subset of `errors_total` where the
    /// cycle panicked rather than returning `Err`. A non-zero value means a
    /// worker hit an unexpected panic (an `expect`, slice OOB, overflow) that
    /// was isolated and retried — worth alerting on, since a silently-ceasing
    /// worker was the original failure mode this guards.
    pub panics_total: AtomicU64,
    /// — `brain_worker_cycle_duration_ms` (last).
    pub last_cycle_duration_ms: AtomicU64,
    /// — `brain_worker_last_run_unixtime`.
    pub last_run_unix_secs: AtomicU64,
    /// — `brain_worker_pending_work`. Workers update
    /// this as they discover the size of their queue.
    pub pending_work_estimate: AtomicU64,
}

impl WorkerMetrics {
    /// Read the metrics into a plain struct. Useful in tests / admin
    /// handlers where caller wants a consistent point-in-time view
    /// (each field still loads independently, so the snapshot isn't
    /// a full atomic across fields).
    /// Read the metric atomics. `paused` is **not** owned by
    /// `WorkerMetrics` (it lives in `WorkerControls`), so this
    /// constructor always reports `paused: false`; the scheduler's
    /// [`crate::scheduler::WorkerScheduler::metrics_snapshot`] overwrites
    /// it with the worker's live pause state.
    #[must_use]
    pub fn snapshot(&self) -> MetricsSnapshot {
        MetricsSnapshot {
            cycles_total: self.cycles_total.load(Ordering::Relaxed),
            processed_total: self.processed_total.load(Ordering::Relaxed),
            errors_total: self.errors_total.load(Ordering::Relaxed),
            panics_total: self.panics_total.load(Ordering::Relaxed),
            last_cycle_duration_ms: self.last_cycle_duration_ms.load(Ordering::Relaxed),
            last_run_unix_secs: self.last_run_unix_secs.load(Ordering::Relaxed),
            pending_work_estimate: self.pending_work_estimate.load(Ordering::Relaxed),
            paused: false,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MetricsSnapshot {
    pub cycles_total: u64,
    pub processed_total: u64,
    pub errors_total: u64,
    pub panics_total: u64,
    pub last_cycle_duration_ms: u64,
    pub last_run_unix_secs: u64,
    pub pending_work_estimate: u64,
    /// Live pause state of the worker's loop. Filled by the scheduler's
    /// `metrics_snapshot` (not by [`WorkerMetrics::snapshot`], which has
    /// no access to `WorkerControls`). `true` ⇒ the loop is ticking but
    /// skipping `run_cycle` after a `stop`/pause.
    pub paused: bool,
}

impl MetricsSnapshot {
    /// Attach the owning queue's current pending-work estimate.
    #[must_use]
    pub fn with_pending_work(mut self, pending_work: u64) -> Self {
        self.pending_work_estimate = pending_work;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pending_work_update_preserves_cycle_fields() {
        let before = MetricsSnapshot {
            cycles_total: 1,
            processed_total: 2,
            errors_total: 3,
            panics_total: 4,
            last_cycle_duration_ms: 5,
            last_run_unix_secs: 6,
            pending_work_estimate: 7,
            paused: true,
        };
        let after = before.with_pending_work(19);
        assert_eq!(after.pending_work_estimate, 19);
        assert_eq!(after.with_pending_work(7), before);
    }
}
