use std::cell::OnceCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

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
    pub fn check(&self) -> Result<(), QueryInterrupted> {
        if self.cancel.load(Ordering::Relaxed) {
            return Err(QueryInterrupted::Cancelled);
        }
        if Instant::now() >= self.deadline {
            return Err(QueryInterrupted::Deadline);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum QueryInterrupted {
    #[error("query deadline has elapsed")]
    Deadline,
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
/// Every phase reads the one snapshot the first phase pinned.
pub struct ExecutionContext<'g> {
    scope: QueryScope,
    resident: &'g ResidentSpaceUse,
    deadline: QueryDeadline,
    budget: QueryBudget,
    snapshot: OnceCell<PinnedRecordsSnapshot>,
}

impl<'g> ExecutionContext<'g> {
    pub fn new(
        scope: QueryScope,
        resident: &'g ResidentSpaceUse,
        deadline: QueryDeadline,
        budget: QueryBudget,
    ) -> Result<Self, QueryExecutionError> {
        if resident.identity() != scope.identity() {
            return Err(QueryExecutionError::ScopeMismatch);
        }
        Ok(Self {
            scope,
            resident,
            deadline,
            budget,
            snapshot: OnceCell::new(),
        })
    }

    #[must_use]
    pub fn scope(&self) -> QueryScope {
        self.scope
    }

    #[must_use]
    pub fn budget(&self) -> QueryBudget {
        self.budget
    }

    pub fn check(&self) -> Result<(), QueryInterrupted> {
        self.deadline.check()
    }

    /// Run a synchronous read phase against the query's pinned snapshot. The
    /// first phase opens it; later phases read the same committed state.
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
        if let Some(snapshot) = self.snapshot.get() {
            return Ok(snapshot);
        }
        let snapshot = self.resident.pin_snapshot()?;
        Ok(self.snapshot.get_or_init(|| snapshot))
    }
}

#[cfg(test)]
#[path = "query_context_tests.rs"]
mod tests;
