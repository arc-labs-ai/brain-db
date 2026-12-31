use std::cell::OnceCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use brain_core::deadline::{DeadlineStage, RequestDeadline};

use crate::query::{QueryBudget, QueryScope};

use super::resident_space_records::PinnedRecordsSnapshot;
use super::{RecordsPhaseSnapshot, ResidentSpaceRecordsError, ResidentSpaceUse};

#[derive(Clone, Debug)]
pub struct QueryDeadline {
    deadline: Instant,
    cancel: Arc<AtomicBool>,
}

impl QueryDeadline {
    #[must_use]
    pub fn new(deadline: Instant, cancel: Arc<AtomicBool>) -> Self {
        Self { deadline, cancel }
    }

    #[must_use]
    pub fn expires_at(&self) -> Instant {
        self.deadline
    }

    /// Run an execution phase against an earlier cutoff with the same cancellation.
    pub fn with_cutoff(&self, until: Instant) -> Self {
        Self::new(self.deadline.min(until), Arc::clone(&self.cancel))
    }

    /// The request deadline this query runs under.
    #[must_use]
    pub fn request(&self) -> RequestDeadline {
        RequestDeadline::at(self.deadline)
    }

    /// Refuses once the query is cancelled or its deadline has passed, the
    /// deadline naming execution as the stage that ran out.
    pub fn check(&self) -> Result<(), QueryInterrupted> {
        self.check_during(DeadlineStage::Execute)
    }

    /// Refuses once the query is cancelled or its deadline has passed during
    /// `stage`.
    pub fn check_during(&self, stage: DeadlineStage) -> Result<(), QueryInterrupted> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(QueryInterrupted::Cancelled);
        }
        self.request()
            .check(Instant::now(), stage)
            .map_err(|exceeded| QueryInterrupted::Deadline(exceeded.stage))
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum QueryInterrupted {
    #[error("query deadline elapsed during {0}")]
    Deadline(DeadlineStage),
    #[error("query was cancelled")]
    Cancelled,
}

#[derive(Debug, thiserror::Error)]
pub enum QueryExecutionError {
    #[error("resident generation does not match the authorized query scope")]
    ScopeMismatch,
    #[error("physical plan does not match exact recall inputs")]
    InvalidRecallPlan,
    #[error(transparent)]
    Budget(#[from] crate::query::QueryBudgetError),
    #[error(transparent)]
    Interrupted(#[from] QueryInterrupted),
    #[error(transparent)]
    Records(#[from] ResidentSpaceRecordsError),
}

/// Read context for sequential blocking phases on one admitted generation.
/// Every phase reads the supplied snapshot or the one pinned by the first phase.
pub struct ExecutionContext<'g> {
    scope: QueryScope,
    resident: &'g ResidentSpaceUse,
    deadline: QueryDeadline,
    budget: QueryBudget,
    snapshot: SnapshotSource<'g>,
}

#[allow(
    clippy::large_enum_variant,
    reason = "Lazy snapshot ownership stays inline to avoid a heap allocation."
)]
enum SnapshotSource<'g> {
    Lazy(OnceCell<PinnedRecordsSnapshot>),
    Pinned(&'g PinnedRecordsSnapshot),
}

impl<'g> ExecutionContext<'g> {
    pub fn new(
        scope: QueryScope,
        resident: &'g ResidentSpaceUse,
        deadline: QueryDeadline,
        budget: QueryBudget,
    ) -> Result<Self, QueryExecutionError> {
        Self::with_source(
            scope,
            resident,
            deadline,
            budget,
            SnapshotSource::Lazy(OnceCell::new()),
        )
    }

    pub fn from_pinned(
        scope: QueryScope,
        resident: &'g ResidentSpaceUse,
        deadline: QueryDeadline,
        budget: QueryBudget,
        snapshot: &'g PinnedRecordsSnapshot,
    ) -> Result<Self, QueryExecutionError> {
        snapshot.check_identity(resident.identity())?;
        Self::with_source(
            scope,
            resident,
            deadline,
            budget,
            SnapshotSource::Pinned(snapshot),
        )
    }

    fn with_source(
        scope: QueryScope,
        resident: &'g ResidentSpaceUse,
        deadline: QueryDeadline,
        budget: QueryBudget,
        snapshot: SnapshotSource<'g>,
    ) -> Result<Self, QueryExecutionError> {
        if resident.identity() != scope.identity() {
            return Err(QueryExecutionError::ScopeMismatch);
        }
        Ok(Self {
            scope,
            resident,
            deadline,
            budget,
            snapshot,
        })
    }

    #[must_use]
    pub fn deadline(&self) -> &QueryDeadline {
        &self.deadline
    }

    #[must_use]
    pub fn scope(&self) -> QueryScope {
        self.scope
    }

    #[must_use]
    pub fn budget(&self) -> QueryBudget {
        self.budget
    }

    pub fn expires_at(&self) -> Instant {
        self.deadline.expires_at()
    }

    pub fn check(&self) -> Result<(), QueryInterrupted> {
        self.deadline.check()
    }

    /// Run a synchronous read phase against the query's pinned snapshot. The
    /// first phase opens it if none was supplied.
    /// The caller checks for interruption between batches within the phase.
    pub fn with_snapshot<T>(
        &self,
        read: impl FnOnce(&RecordsPhaseSnapshot<'_>) -> Result<T, QueryExecutionError>,
    ) -> Result<T, QueryExecutionError> {
        self.check()?;
        let snapshot = self.pinned()?;
        self.check()?;
        let result = read(&snapshot.phase())?;
        self.check()?;
        Ok(result)
    }

    fn pinned(&self) -> Result<&PinnedRecordsSnapshot, QueryExecutionError> {
        match &self.snapshot {
            SnapshotSource::Pinned(snapshot) => Ok(snapshot),
            SnapshotSource::Lazy(cell) => {
                if let Some(snapshot) = cell.get() {
                    return Ok(snapshot);
                }
                let snapshot = self.resident.pin_snapshot()?;
                Ok(cell.get_or_init(|| snapshot))
            }
        }
    }
}

#[cfg(test)]
#[path = "query_context_tests.rs"]
mod tests;
