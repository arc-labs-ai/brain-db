use std::time::Duration;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct OperatorBudget {
    rows: u64,
    candidates: u64,
    bytes: u64,
    fanout: u64,
}

impl OperatorBudget {
    #[must_use]
    pub const fn new(rows: u64, candidates: u64, bytes: u64, fanout: u64) -> Self {
        Self {
            rows,
            candidates,
            bytes,
            fanout,
        }
    }

    #[must_use]
    pub const fn rows(self) -> u64 {
        self.rows
    }

    #[must_use]
    pub const fn candidates(self) -> u64 {
        self.candidates
    }

    #[must_use]
    pub const fn bytes(self) -> u64 {
        self.bytes
    }

    #[must_use]
    pub const fn fanout(self) -> u64 {
        self.fanout
    }

    fn checked_add(self, other: Self) -> Option<Self> {
        Some(Self::new(
            self.rows.checked_add(other.rows)?,
            self.candidates.checked_add(other.candidates)?,
            self.bytes.checked_add(other.bytes)?,
            self.fanout.checked_add(other.fanout)?,
        ))
    }

    fn fits(self, ceiling: Self) -> bool {
        self.rows <= ceiling.rows
            && self.candidates <= ceiling.candidates
            && self.bytes <= ceiling.bytes
            && self.fanout <= ceiling.fanout
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct QueryBudget {
    ceiling: OperatorBudget,
}

impl QueryBudget {
    #[must_use]
    pub const fn new(ceiling: OperatorBudget) -> Self {
        Self { ceiling }
    }

    pub fn admit(&self, operators: &[OperatorBudget]) -> Result<(), QueryBudgetError> {
        let total = operators
            .iter()
            .copied()
            .try_fold(OperatorBudget::default(), OperatorBudget::checked_add)
            .ok_or(QueryBudgetError::Overflow)?;
        if !total.fits(self.ceiling) {
            return Err(QueryBudgetError::CeilingExceeded);
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum QueryBudgetError {
    #[error("query operator budget sum overflows")]
    Overflow,
    #[error("operator resources exceed the budget ceiling")]
    CeilingExceeded,
}

/// Measured counts within the operator's budget and the elapsed duration.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OperatorMetrics {
    counts: OperatorBudget,
    elapsed: Duration,
}

impl OperatorMetrics {
    pub fn new(
        ceiling: OperatorBudget,
        counts: OperatorBudget,
        elapsed: Duration,
    ) -> Result<Self, QueryBudgetError> {
        if !counts.fits(ceiling) {
            return Err(QueryBudgetError::CeilingExceeded);
        }
        Ok(Self { counts, elapsed })
    }

    #[must_use]
    pub const fn counts(self) -> OperatorBudget {
        self.counts
    }

    #[must_use]
    pub const fn elapsed(self) -> Duration {
        self.elapsed
    }
}

#[derive(Debug, Eq, PartialEq)]
pub enum OperatorOutcome<T, E = QueryBudgetError, R = QueryBudgetError> {
    Complete(T),
    Refused(R),
    Failed(E),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Estimate {
    Exact(u64),
    Estimated(u64),
    Unknown,
}

#[cfg(test)]
#[path = "budget_tests.rs"]
mod tests;
