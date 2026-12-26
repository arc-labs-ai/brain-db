//! Worker error taxonomy. Mirrors: errors are
//! counted in `WorkerMetrics::errors_total` and logged via tracing;
//! they don't propagate beyond the scheduler loop.

use brain_core::{NamespaceId, SpaceId};
use brain_metadata::{FrameRefusal, ReclaimError};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum WorkerError {
    /// Underlying ops-layer call failed (read/write/index/metadata).
    /// Carries the upstream message so tracing has detail.
    #[error("ops layer error: {0}")]
    Ops(String),

    /// A cycle exceeded its `WorkerConfig::max_runtime` budget. Cycles
    /// are bounded; runtime violations are surfaced rather than ignored.
    #[error("worker cycle exceeded budget: {0}")]
    BudgetExceeded(String),

    /// Catch-all for internal invariants (mostly from `drive_batch`
    /// helper guards).
    #[error("internal: {0}")]
    Internal(String),

    /// A frame reclamation operation failed. Carries the metadata or storage cause.
    #[error("frame reclaim failed: {0}")]
    FrameReclaim(#[source] ReclaimError),

    /// A live frame failed validation. The cycle ends before progress is cached.
    /// Carries the namespace, space, and typed refusal.
    #[error("frame reclaim refused live frame")]
    FrameReclaimRefused {
        namespace: NamespaceId,
        space: SpaceId,
        #[source]
        refusal: Box<FrameRefusal>,
    },

    /// A job asked the worker to perform an operation that has no
    /// implementation yet. Surfaced (counted + logged by the scheduler)
    /// rather than silently dropped so an unhandled job never vanishes.
    #[error("unimplemented: {0}")]
    Unimplemented(String),
}

#[cfg(test)]
mod tests {
    use super::{ReclaimError, WorkerError};

    #[test]
    fn frame_reclaim_worker_error_preserves_diagnostic_and_source() {
        let error = WorkerError::FrameReclaim(ReclaimError::SequenceExhausted(42));
        let diagnostic = error.to_string();
        assert!(diagnostic.contains("no vector segment sequence remains above 42"));

        let source = std::error::Error::source(&error)
            .and_then(|source| source.downcast_ref::<ReclaimError>());
        assert!(matches!(source, Some(ReclaimError::SequenceExhausted(42))));
    }
}
