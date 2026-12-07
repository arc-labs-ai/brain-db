use std::cell::OnceCell;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Instant;

use crate::query::{QueryBudget, QueryScope};

use super::{RecordsFrontier, RecordsPhaseSnapshot, ResidentSpaceRecordsError, ResidentSpaceUse};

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
    #[error("records frontier changed between query phases")]
    StaleSnapshot {
        expected: RecordsFrontier,
        observed: RecordsFrontier,
    },
    #[error(transparent)]
    Interrupted(#[from] QueryInterrupted),
    #[error(transparent)]
    Records(#[from] ResidentSpaceRecordsError),
}

/// Read context for sequential blocking phases on one admitted generation.
pub struct ExecutionContext<'g> {
    scope: QueryScope,
    resident: &'g ResidentSpaceUse,
    deadline: QueryDeadline,
    budget: QueryBudget,
    frontier: OnceCell<RecordsFrontier>,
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
            frontier: OnceCell::new(),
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

    /// Run a synchronous read phase against the query's pinned records frontier.
    /// The caller checks for interruption between batches within the phase.
    pub fn with_snapshot<T>(
        &self,
        read: impl FnOnce(&RecordsPhaseSnapshot<'_>) -> Result<T, QueryExecutionError>,
    ) -> Result<T, QueryExecutionError> {
        self.check()?;
        self.resident
            .with_phase_snapshot(QueryExecutionError::from, |snapshot| {
                let observed = snapshot.frontier()?;
                self.check()?;
                let expected = *self.frontier.get_or_init(|| observed);
                if observed != expected {
                    return Err(QueryExecutionError::StaleSnapshot { expected, observed });
                }
                let result = read(snapshot)?;
                self.check()?;
                Ok(result)
            })
    }
}

#[cfg(test)]
#[path = "query_context_tests.rs"]
mod tests;
