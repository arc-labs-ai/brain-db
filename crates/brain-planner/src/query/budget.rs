use std::cell::Cell;
use std::mem::size_of;
use std::rc::Rc;
use std::time::Duration;

pub use brain_metadata::query_access::CursorStop as QueryStop;

use crate::executor::{QueryDeadline, QueryInterrupted};

use super::execute::{EvidenceMemory, OperatorTrace};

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

    pub const fn ceiling(self) -> OperatorBudget {
        self.ceiling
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

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Estimate {
    Exact(u64),
    Estimated(u64),
    Unknown,
}

/// The grant consumed by a single pull execution.
pub struct WorkBudget {
    rows: usize,
    work: usize,
    next_provenance: u32,
    deadline: QueryDeadline,
    frontier: Rc<Frontier>,
    operator_trace: Option<Box<[OperatorTrace]>>,
}

#[derive(Debug)]
struct Frontier {
    available: Cell<usize>,
    lowest_available: Cell<usize>,
    capacity: usize,
    incomplete: Cell<IncompleteReasons>,
    evidence: Rc<EvidenceMemory>,
}

impl Frontier {
    fn reserve_to(&self, available: usize) {
        self.available.set(available);
        self.lowest_available
            .set(self.lowest_available.get().min(available));
    }

    fn mark_incomplete(&self, reason: IncompleteReason) {
        let mut reasons = self.incomplete.get();
        reasons.insert(reason);
        self.incomplete.set(reasons);
    }

    fn record_stop(&self, stop: QueryStop) -> QueryStop {
        self.mark_incomplete(IncompleteReason::Stopped(stop));
        stop
    }
}

impl WorkBudget {
    pub fn new(
        rows: usize,
        work: usize,
        frontier_bytes: usize,
        deadline: QueryDeadline,
    ) -> Result<Self, QueryStop> {
        // The ledger and the shared frontier cell with its two Rc counts.
        let ledger_bytes = size_of::<Self>()
            + size_of::<Frontier>()
            + size_of::<EvidenceMemory>()
            + 4 * size_of::<usize>();
        let available = frontier_bytes
            .checked_sub(ledger_bytes)
            .ok_or(QueryStop::Frontier)?;
        Ok(Self {
            rows,
            work,
            next_provenance: 0,
            operator_trace: None,
            deadline,
            frontier: Rc::new(Frontier {
                available: Cell::new(available),
                lowest_available: Cell::new(available),
                capacity: frontier_bytes,
                incomplete: Cell::default(),
                evidence: Rc::default(),
            }),
        })
    }

    pub fn replace_operator_trace(
        &mut self,
        trace: Option<Box<[OperatorTrace]>>,
    ) -> Option<Box<[OperatorTrace]>> {
        std::mem::replace(&mut self.operator_trace, trace)
    }

    pub fn operator_trace(&mut self, position: usize) -> Option<&mut OperatorTrace> {
        self.operator_trace.as_mut()?.get_mut(position)
    }

    /// A retained cursor keeps its remaining grant across request deadlines.
    pub fn resume_deadline(&mut self, deadline: QueryDeadline) {
        self.deadline = deadline;
    }

    pub fn check(&self) -> Result<(), QueryStop> {
        self.deadline.check().map_err(|stop| {
            self.frontier.record_stop(match stop {
                QueryInterrupted::Deadline(_) => QueryStop::Deadline,
                QueryInterrupted::Cancelled => QueryStop::Cancelled,
            })
        })
    }

    /// Charge before starting work, including probes that find no row.
    pub fn charge(&mut self, units: usize) -> Result<(), QueryStop> {
        self.check()?;
        self.work = self
            .work
            .checked_sub(units)
            .ok_or_else(|| self.frontier.record_stop(QueryStop::Work))?;
        Ok(())
    }

    /// Citation projection uses remaining work without changing relation completeness.
    pub fn sample_work(&mut self, units: usize) -> bool {
        if self.deadline.check().is_err() {
            return false;
        }
        let Some(remaining) = self.work.checked_sub(units) else {
            return false;
        };
        self.work = remaining;
        true
    }

    /// Charge a physically visited candidate before admission or filtering.
    pub fn candidate(&mut self) -> Result<(), QueryStop> {
        self.check()?;
        self.rows = self
            .rows
            .checked_sub(1)
            .ok_or_else(|| self.frontier.record_stop(QueryStop::Rows))?;
        Ok(())
    }

    pub fn expires_at(&self) -> std::time::Instant {
        self.deadline.expires_at()
    }

    pub fn remaining_work(&self) -> usize {
        self.work
    }

    pub fn remaining_rows(&self) -> usize {
        self.rows
    }

    pub fn remaining_frontier(&self) -> usize {
        self.frontier.available.get()
    }

    /// Largest live grant used, including bookkeeping and retained evidence.
    pub fn peak_frontier_bytes(&self) -> usize {
        self.frontier.capacity - self.frontier.lowest_available.get()
    }

    pub fn reserve(&self, bytes: usize) -> Result<FrontierReservation, QueryStop> {
        let mut reservation = FrontierReservation {
            frontier: Rc::clone(&self.frontier),
            bytes: 0,
        };
        reservation.grow(bytes)?;
        Ok(reservation)
    }

    pub fn try_reserve(&self, bytes: usize) -> Option<FrontierReservation> {
        let available = self.frontier.available.get().checked_sub(bytes)?;
        self.frontier.reserve_to(available);
        Some(FrontierReservation {
            frontier: Rc::clone(&self.frontier),
            bytes,
        })
    }

    pub fn provenance_slot(&mut self) -> Result<super::ProvenanceHandle, QueryStop> {
        let slot = self.next_provenance;
        self.next_provenance = slot
            .checked_add(1)
            .ok_or_else(|| self.frontier.record_stop(QueryStop::Frontier))?;
        Ok(super::ProvenanceHandle(slot))
    }

    pub fn evidence_memory(&self) -> Rc<EvidenceMemory> {
        Rc::clone(&self.frontier.evidence)
    }

    /// Coverage losses are retained independently of local operator exhaustion.
    pub fn mark_incomplete(&self, reason: IncompleteReason) {
        self.frontier.mark_incomplete(reason);
    }

    pub fn incomplete(&self) -> IncompleteReasons {
        self.frontier.incomplete.get()
    }
}

/// Live query scratch or a retained row returns its bytes on drop.
#[derive(Debug)]
pub struct FrontierReservation {
    frontier: Rc<Frontier>,
    bytes: usize,
}

impl FrontierReservation {
    /// Extend the reservation before growing its allocation.
    pub fn grow(&mut self, bytes: usize) -> Result<(), QueryStop> {
        if self.frontier.available.get() < bytes {
            self.frontier.evidence.evict();
        }
        let available = self
            .frontier
            .available
            .get()
            .checked_sub(bytes)
            .ok_or_else(|| self.frontier.record_stop(QueryStop::Frontier))?;
        self.bytes += bytes;
        self.frontier.reserve_to(available);
        Ok(())
    }
}

impl Drop for FrontierReservation {
    fn drop(&mut self) {
        let available = &self.frontier.available;
        available.set(available.get() + self.bytes);
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IncompleteReason {
    Stopped(QueryStop),
    ApproximateSource,
    IncompleteSource,
    WindowedSource,
}

impl IncompleteReason {
    fn mask(self) -> u8 {
        let bit = match self {
            Self::Stopped(QueryStop::Rows) => 0,
            Self::Stopped(QueryStop::Work) => 1,
            Self::Stopped(QueryStop::Frontier) => 2,
            Self::Stopped(QueryStop::Deadline) => 3,
            Self::Stopped(QueryStop::Cancelled) => 4,
            Self::ApproximateSource => 5,
            Self::IncompleteSource => 6,
            Self::WindowedSource => 7,
        };
        1 << bit
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct IncompleteReasons(u8);

impl IncompleteReasons {
    fn insert(&mut self, reason: IncompleteReason) {
        self.0 |= reason.mask();
    }

    pub fn contains(self, reason: IncompleteReason) -> bool {
        self.0 & reason.mask() != 0
    }

    pub fn is_empty(self) -> bool {
        self.0 == 0
    }

    pub fn bits(self) -> u8 {
        self.0
    }

    /// Declared approximation can account for a window or sample of the population.
    /// Interrupted work and missing required coverage always prevent exhaustion.
    pub fn blocks_exhaustion(self, declared_approximation: bool) -> bool {
        let accounted = if declared_approximation {
            IncompleteReason::ApproximateSource.mask() | IncompleteReason::WindowedSource.mask()
        } else {
            0
        };
        self.0 & !accounted != 0
    }
}

#[cfg(test)]
#[path = "budget_tests.rs"]
mod tests;
