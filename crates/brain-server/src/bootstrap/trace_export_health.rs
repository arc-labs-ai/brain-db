//! Health of one trace export pipeline, logged as a state rather than per batch.
//!
//! An unreachable collector produces one WARN when export starts failing, at
//! most one INFO summary per interval while it keeps failing, and one INFO when
//! an export succeeds again. A pipeline that reports only failures leaves the
//! failing state after a quiet interval, so a later failure warns afresh.

use std::sync::Mutex;
use std::time::{Duration, Instant};

/// How often a still-failing pipeline summarises what it dropped.
pub const SUMMARY_INTERVAL: Duration = Duration::from_secs(60);

/// One pipeline's export outcomes, shared by every task that exports through it.
#[derive(Debug)]
pub struct TraceExportHealth {
    pipeline: &'static str,
    interval: Duration,
    state: Mutex<State>,
}

#[derive(Debug, Default)]
struct State {
    failing: Option<Failing>,
}

#[derive(Debug, Clone, Copy)]
struct Failing {
    since: Instant,
    last_failure: Instant,
    last_report: Instant,
    failed_batches: u64,
    dropped_spans: u64,
}

/// A transition or summary that the pipeline's health decided to report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraceExportReport {
    /// Export started failing.
    Failing { error: String, dropped_spans: u64 },
    /// Export is still failing; counts cover the interval since the last report.
    StillFailing {
        failed_batches: u64,
        dropped_spans: u64,
        failing_for: Duration,
    },
    /// An export succeeded after failures; counts cover the unreported tail.
    Recovered {
        failed_batches: u64,
        dropped_spans: u64,
        failing_for: Duration,
    },
}

impl TraceExportHealth {
    #[must_use]
    pub fn new(pipeline: &'static str) -> Self {
        Self::with_interval(pipeline, SUMMARY_INTERVAL)
    }

    #[must_use]
    pub fn with_interval(pipeline: &'static str, interval: Duration) -> Self {
        Self {
            pipeline,
            interval,
            state: Mutex::new(State::default()),
        }
    }

    /// Record one failed export batch and log what it changes.
    pub fn failed(&self, error: &dyn std::fmt::Display, dropped_spans: u64) {
        if let Some(report) = self.record_failure(Instant::now(), error, dropped_spans) {
            self.log(&report);
        }
    }

    /// Record one successful export batch and log a recovery.
    pub fn succeeded(&self) {
        if let Some(report) = self.record_success(Instant::now()) {
            self.log(&report);
        }
    }

    /// Decide what a failure at `now` reports.
    pub fn record_failure(
        &self,
        now: Instant,
        error: &dyn std::fmt::Display,
        dropped_spans: u64,
    ) -> Option<TraceExportReport> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        match state.failing.as_mut() {
            Some(failing)
                if now.saturating_duration_since(failing.last_failure) < self.interval =>
            {
                failing.last_failure = now;
                failing.failed_batches += 1;
                failing.dropped_spans += dropped_spans;
                if now.saturating_duration_since(failing.last_report) < self.interval {
                    return None;
                }
                let report = TraceExportReport::StillFailing {
                    failed_batches: failing.failed_batches,
                    dropped_spans: failing.dropped_spans,
                    failing_for: now.saturating_duration_since(failing.since),
                };
                failing.last_report = now;
                failing.failed_batches = 0;
                failing.dropped_spans = 0;
                Some(report)
            }
            _ => {
                state.failing = Some(Failing {
                    since: now,
                    last_failure: now,
                    last_report: now,
                    failed_batches: 0,
                    dropped_spans: 0,
                });
                Some(TraceExportReport::Failing {
                    error: error.to_string(),
                    dropped_spans,
                })
            }
        }
    }

    /// Decide what a success at `now` reports.
    pub fn record_success(&self, now: Instant) -> Option<TraceExportReport> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        let failing = state.failing.take()?;
        Some(TraceExportReport::Recovered {
            failed_batches: failing.failed_batches,
            dropped_spans: failing.dropped_spans,
            failing_for: now.saturating_duration_since(failing.since),
        })
    }

    fn log(&self, report: &TraceExportReport) {
        let pipeline = self.pipeline;
        match report {
            TraceExportReport::Failing {
                error,
                dropped_spans,
            } => tracing::warn!(
                pipeline,
                error = %error,
                dropped_spans,
                summary_interval_s = self.interval.as_secs(),
                "trace export failing; spans are dropped until the collector answers"
            ),
            TraceExportReport::StillFailing {
                failed_batches,
                dropped_spans,
                failing_for,
            } => tracing::info!(
                pipeline,
                failed_batches,
                dropped_spans,
                failing_for_s = failing_for.as_secs(),
                "trace export still failing"
            ),
            TraceExportReport::Recovered {
                failed_batches,
                dropped_spans,
                failing_for,
            } => tracing::info!(
                pipeline,
                failed_batches,
                dropped_spans,
                failing_for_s = failing_for.as_secs(),
                "trace export recovered"
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const INTERVAL: Duration = Duration::from_secs(60);

    fn health() -> TraceExportHealth {
        TraceExportHealth::with_interval("test", INTERVAL)
    }

    #[test]
    fn an_unreachable_collector_warns_once_then_summarises_once_per_interval() {
        let health = health();
        let start = Instant::now();
        let reports: Vec<_> = (0..600u64)
            .filter_map(|tick| {
                health.record_failure(start + Duration::from_millis(tick * 200), &"refused", 3)
            })
            .collect();
        assert_eq!(
            reports[0],
            TraceExportReport::Failing {
                error: "refused".into(),
                dropped_spans: 3
            }
        );
        let summaries = &reports[1..];
        assert_eq!(summaries.len(), 1, "120 s of failures: one summary");
        assert_eq!(
            summaries[0],
            TraceExportReport::StillFailing {
                failed_batches: 300,
                dropped_spans: 900,
                failing_for: INTERVAL
            }
        );
    }

    #[test]
    fn a_success_after_failures_reports_recovery_once() {
        let health = health();
        let start = Instant::now();
        assert!(health.record_success(start).is_none());
        health.record_failure(start, &"refused", 1).unwrap();
        assert!(health
            .record_failure(start + Duration::from_secs(1), &"refused", 2)
            .is_none());
        assert_eq!(
            health.record_success(start + Duration::from_secs(5)),
            Some(TraceExportReport::Recovered {
                failed_batches: 1,
                dropped_spans: 2,
                failing_for: Duration::from_secs(5)
            })
        );
        assert!(health
            .record_success(start + Duration::from_secs(6))
            .is_none());
        assert!(matches!(
            health.record_failure(start + Duration::from_secs(7), &"refused", 1),
            Some(TraceExportReport::Failing { .. })
        ));
    }

    #[test]
    fn a_failure_after_a_quiet_interval_warns_again() {
        let health = health();
        let start = Instant::now();
        health.record_failure(start, &"refused", 1).unwrap();
        assert!(matches!(
            health.record_failure(start + INTERVAL + Duration::from_secs(1), &"refused", 1),
            Some(TraceExportReport::Failing { .. })
        ));
    }
}
