use std::num::NonZeroUsize;
use std::time::Instant;

use brain_storage::SpaceIdentity;

/// The exact space generation authorized by the caller.
#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub struct QueryScope(SpaceIdentity);

impl QueryScope {
    #[must_use]
    pub fn from_authorized(identity: SpaceIdentity) -> Self {
        Self(identity)
    }

    #[must_use]
    pub fn identity(self) -> SpaceIdentity {
        self.0
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowPredicateSummary {
    Unfiltered,
    Filtered,
    Contradictory,
}

/// A bound recall shape with a positive result limit and an absolute deadline.
///
/// Only cue presence and vector dimension are retained.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct BoundQuery {
    scope: QueryScope,
    has_cue: bool,
    vector_dimension: Option<usize>,
    row_predicate: RowPredicateSummary,
    limit: NonZeroUsize,
    deadline: Instant,
}

impl BoundQuery {
    pub fn new(
        scope: QueryScope,
        cue: Option<&str>,
        vector_dimension: Option<usize>,
        row_predicate: RowPredicateSummary,
        limit: usize,
        deadline: Instant,
    ) -> Result<Self, QueryScopeError> {
        let limit = NonZeroUsize::new(limit).ok_or(QueryScopeError::ZeroLimit)?;
        if deadline <= Instant::now() {
            return Err(QueryScopeError::PastDeadline);
        }

        Ok(Self {
            scope,
            has_cue: cue.is_some(),
            vector_dimension,
            row_predicate,
            limit,
            deadline,
        })
    }

    #[must_use]
    pub fn scope(&self) -> QueryScope {
        self.scope
    }

    #[must_use]
    pub fn has_cue(&self) -> bool {
        self.has_cue
    }

    #[must_use]
    pub fn vector_dimension(&self) -> Option<usize> {
        self.vector_dimension
    }

    #[must_use]
    pub fn row_predicate(&self) -> RowPredicateSummary {
        self.row_predicate
    }

    #[must_use]
    pub fn limit(&self) -> NonZeroUsize {
        self.limit
    }

    #[must_use]
    pub fn deadline(&self) -> Instant {
        self.deadline
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum QueryScopeError {
    #[error("query limit must be positive")]
    ZeroLimit,
    #[error("query deadline has elapsed")]
    PastDeadline,
}

#[cfg(test)]
#[path = "scope_tests.rs"]
mod tests;
