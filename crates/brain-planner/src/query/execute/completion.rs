use std::borrow::Borrow;
use std::mem::{size_of, size_of_val};
use std::num::NonZeroUsize;
use std::rc::Rc;

use brain_metadata::query_access::{ScopedRead, ScopedReadError};
use brain_metadata::{RecordStamp, ValidSelection, VersionStoreError};

use crate::query::{PhysicalRowPlan, QueryScope, RelationOccurrence};

use super::runner::{execute_required_branch, RequiredRowSource};
use super::{
    FrontierReservation, IncompleteReason, IncompleteReasons, PullError, PulledRow, QueryFault,
    QueryStop, WorkBudget,
};

/// Identifies one admitted records view, including its admission and overlay.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadPinIdentity(u128);

impl ReadPinIdentity {
    pub const fn new(identity: u128) -> Self {
        Self(identity)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ReadDomain {
    scope: QueryScope,
    pin: ReadPinIdentity,
    record: Option<RecordStamp>,
    valid_at: Option<u64>,
}

impl ReadDomain {
    pub const fn new(
        scope: QueryScope,
        pin: ReadPinIdentity,
        record: Option<RecordStamp>,
        valid_at: Option<u64>,
    ) -> Self {
        Self {
            scope,
            pin,
            record,
            valid_at,
        }
    }

    pub fn scoped(scope: QueryScope, read: &ScopedRead<'_>) -> Self {
        let valid_at = match read.coordinates().validity() {
            ValidSelection::Any => None,
            ValidSelection::At(at) => Some(at),
        };
        Self::new(
            scope,
            ReadPinIdentity::new(read.identity().opaque_value()),
            read.record(),
            valid_at,
        )
    }

    pub const fn scope(self) -> QueryScope {
        self.scope
    }

    pub const fn pin(self) -> ReadPinIdentity {
        self.pin
    }

    /// The selected recorded image. An empty record domain has no stored versions.
    pub const fn record(self) -> Option<RecordStamp> {
        self.record
    }

    pub const fn valid_at(self) -> Option<u64> {
        self.valid_at
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, Ord, PartialEq, PartialOrd)]
pub struct BranchId(pub u32);

/// The occurrences required by one alternative, in increasing occurrence order.
#[derive(Debug)]
pub struct RequiredBranch {
    id: BranchId,
    occurrences: Box<[RelationOccurrence]>,
}

impl RequiredBranch {
    pub fn new(id: BranchId, occurrences: Box<[RelationOccurrence]>) -> Self {
        Self { id, occurrences }
    }

    pub fn id(&self) -> BranchId {
        self.id
    }

    pub fn occurrences(&self) -> &[RelationOccurrence] {
        &self.occurrences
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Approximation {
    RankedWindow(NonZeroUsize),
    Sampled,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ApproximateCoverage {
    population: u128,
    coverage: Approximation,
}

impl ApproximateCoverage {
    pub const fn new(population: u128, coverage: Approximation) -> Self {
        Self {
            population,
            coverage,
        }
    }

    pub const fn population(self) -> u128 {
        self.population
    }

    pub const fn coverage(self) -> Approximation {
        self.coverage
    }
}

/// The bound logical read registers all required alternatives before admission or lowering.
#[derive(Debug)]
pub struct ReadDeclaration {
    domain: ReadDomain,
    branches: Box<[RequiredBranch]>,
    approximate: Option<ApproximateCoverage>,
    answer: Option<(Rc<()>, FrontierReservation)>,
}

impl ReadDeclaration {
    pub fn new(domain: ReadDomain, branches: Box<[RequiredBranch]>) -> Self {
        Self {
            domain,
            branches,
            approximate: None,
            answer: None,
        }
    }

    pub fn domain(&self) -> ReadDomain {
        self.domain
    }

    pub fn approximate(mut self, coverage: ApproximateCoverage) -> Self {
        self.approximate = Some(coverage);
        self
    }

    pub fn with_answer(mut self, identity: Rc<()>, memory: FrontierReservation) -> Self {
        self.answer = Some((identity, memory));
        self
    }

    fn enroll(&self, budget: &mut WorkBudget) -> Result<FrontierReservation, ReadFailure> {
        budget.check()?;
        let mut reservation = budget.reserve(size_of::<ReadOutcome>())?;
        if self.answer.is_none() {
            reservation.grow(size_of::<ReadDeclaration>() + 2 * size_of::<usize>())?;
            reservation.grow(size_of_val(self.branches.as_ref()))?;
        }
        let mut previous = None;
        for branch in &self.branches {
            budget.charge(1)?;
            budget.charge(branch.occurrences.len())?;
            if self.answer.is_none() {
                reservation.grow(size_of_val(branch.occurrences()))?;
            }
            if previous.is_some_and(|id| id >= branch.id)
                || branch
                    .occurrences
                    .windows(2)
                    .any(|pair| pair[0].0 >= pair[1].0)
            {
                return Err(QueryFault::BranchContract.into());
            }
            previous = Some(branch.id);
        }
        Ok(reservation)
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum IncompleteCause {
    Ledger(IncompleteReasons),
    ConsumerPage,
    PendingOverlay,
    Unsettled,
    UncoveredDomain,
}

#[derive(Debug)]
pub enum ReadFailure {
    Stopped(QueryStop),
    Incomplete(IncompleteCause),
    Unbound,
    Ambiguous,
    HistoryUnavailable,
    Faulted(Rc<QueryFault>),
}

impl From<QueryStop> for ReadFailure {
    fn from(stop: QueryStop) -> Self {
        Self::Stopped(stop)
    }
}

impl From<QueryFault> for ReadFailure {
    fn from(fault: QueryFault) -> Self {
        Self::from_fault(Rc::new(fault))
    }
}

impl ReadFailure {
    pub fn from_fault(fault: Rc<QueryFault>) -> Self {
        match fault.as_ref() {
            QueryFault::UncoveredDomain => Self::Incomplete(IncompleteCause::UncoveredDomain),
            QueryFault::Read(ScopedReadError::Version(
                VersionStoreError::BeforeFloor { .. }
                | VersionStoreError::BeforeRetainedPosition { .. },
            )) => Self::HistoryUnavailable,
            _ => Self::Faulted(fault),
        }
    }
}

impl From<PullError> for ReadFailure {
    fn from(error: PullError) -> Self {
        match error {
            PullError::Stopped(stop) => stop.into(),
            PullError::Fault(fault) => fault.into(),
        }
    }
}

/// Membership consumption can pause while the current branch still has unread rows.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RowConsumption {
    Continue,
    PageFull,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ProofDisplay {
    Complete,
    Truncated,
}

#[derive(Debug)]
pub enum ReadStatus {
    ExhaustedExact(ExhaustionCertificate),
    Approximate(ApproximateCoverage),
    Incomplete(IncompleteCause),
    Unbound,
    Ambiguous,
    HistoryUnavailable,
    Cancelled,
    Faulted(Rc<QueryFault>),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum BranchFrontier {
    Unopened,
    Pulling,
}

/// Certifies every enrolled branch's EOF and required source proofs under one pin.
#[derive(Debug)]
pub struct ExhaustionCertificate {
    declaration: Rc<ReadDeclaration>,
    rows: u64,
}

impl ExhaustionCertificate {
    pub fn domain(&self) -> ReadDomain {
        self.declaration.domain
    }

    pub fn covered_branches(&self) -> &[RequiredBranch] {
        &self.declaration.branches
    }

    /// Physical output count across branches, before any cross-branch reduction.
    pub fn exhausted_rows(&self) -> u64 {
        self.rows
    }
}

#[derive(Debug)]
pub struct ReadOutcome {
    status: ReadStatus,
    declaration: Rc<ReadDeclaration>,
    exhausted: usize,
    current: BranchFrontier,
    proof_display: ProofDisplay,
    _reservation: Option<FrontierReservation>,
}

impl ReadOutcome {
    pub fn status(&self) -> &ReadStatus {
        &self.status
    }

    pub fn domain(&self) -> ReadDomain {
        self.declaration.domain
    }

    pub fn exhausted_branches(&self) -> &[RequiredBranch] {
        &self.declaration.branches[..self.exhausted]
    }

    pub fn outstanding(&self) -> Option<(BranchFrontier, &[RequiredBranch])> {
        let branches = &self.declaration.branches[self.exhausted..];
        (!branches.is_empty()).then_some((self.current, branches))
    }

    pub fn matches_answer(&self, identity: &Rc<()>) -> bool {
        self.declaration
            .answer
            .as_ref()
            .is_some_and(|(enrolled, _)| Rc::ptr_eq(enrolled, identity))
    }

    pub fn proof_display(&self) -> ProofDisplay {
        self.proof_display
    }

    pub fn mark_proof_display_truncated(&mut self) {
        self.proof_display = ProofDisplay::Truncated;
    }
}

struct CompletionCollector {
    exhausted: usize,
    current: BranchFrontier,
    rows: u64,
}

impl CompletionCollector {
    fn run<S: RequiredRowSource, P: Borrow<PhysicalRowPlan>>(
        &mut self,
        declaration: &ReadDeclaration,
        budget: &mut WorkBudget,
        admit: impl FnOnce(&mut WorkBudget) -> Result<S, ReadFailure>,
        mut lower: impl FnMut(BranchId, &mut WorkBudget) -> Result<P, ReadFailure>,
        mut consume: impl FnMut(
            BranchId,
            PulledRow,
            &mut WorkBudget,
        ) -> Result<RowConsumption, ReadFailure>,
    ) -> Result<(), ReadFailure> {
        budget.check()?;
        if declaration.branches.is_empty() {
            return Err(ReadFailure::Unbound);
        }
        let source = admit(budget)?;
        if source.scope() != declaration.domain.scope()
            || source.read_domain() != declaration.domain
        {
            return Err(QueryFault::ScopeMismatch.into());
        }
        for branch in &declaration.branches {
            budget.check()?;
            let plan = lower(branch.id, budget)?;
            let plan = plan.borrow();
            budget.charge(branch.occurrences.len())?;
            if plan.contract().occurrences() != branch.occurrences() {
                return Err(QueryFault::BranchContract.into());
            }
            let cursor = execute_required_branch(
                plan,
                &source,
                &declaration.domain,
                declaration.answer.is_some(),
                budget,
            )?;
            self.current = BranchFrontier::Pulling;
            super::runner::consume_branch(cursor, |row, budget| {
                self.rows = self.rows.checked_add(1).ok_or(QueryFault::CountOverflow)?;
                let consumption = consume(branch.id, row, budget)?;
                budget.check()?;
                Ok(consumption)
            })?;
            Self::check_coverage(declaration, budget)?;
            self.exhausted += 1;
            self.current = BranchFrontier::Unopened;
        }
        Ok(())
    }

    fn check_coverage(
        declaration: &ReadDeclaration,
        budget: &WorkBudget,
    ) -> Result<(), ReadFailure> {
        budget.check()?;
        let reasons = budget.incomplete();
        if reasons.contains(IncompleteReason::Stopped(QueryStop::Cancelled)) {
            return Err(QueryStop::Cancelled.into());
        }
        if reasons.blocks_exhaustion(declaration.approximate.is_some()) {
            return Err(ReadFailure::Incomplete(IncompleteCause::Ledger(reasons)));
        }
        Ok(())
    }

    fn finish(
        self,
        declaration: ReadDeclaration,
        reservation: Option<FrontierReservation>,
        result: Result<(), ReadFailure>,
        budget: &WorkBudget,
    ) -> ReadOutcome {
        let result = result.and_then(|()| Self::check_coverage(&declaration, budget));
        let declaration = Rc::new(declaration);
        let status = match result {
            Ok(()) => {
                debug_assert_eq!(self.exhausted, declaration.branches.len());
                match declaration.approximate {
                    Some(coverage) => ReadStatus::Approximate(coverage),
                    None => ReadStatus::ExhaustedExact(ExhaustionCertificate {
                        declaration: Rc::clone(&declaration),
                        rows: self.rows,
                    }),
                }
            }
            Err(ReadFailure::Stopped(stop)) => {
                budget.mark_incomplete(IncompleteReason::Stopped(stop));
                if stop == QueryStop::Cancelled {
                    ReadStatus::Cancelled
                } else {
                    ReadStatus::Incomplete(IncompleteCause::Ledger(budget.incomplete()))
                }
            }
            Err(ReadFailure::Incomplete(cause)) => ReadStatus::Incomplete(cause),
            Err(ReadFailure::Unbound) => ReadStatus::Unbound,
            Err(ReadFailure::Ambiguous) => ReadStatus::Ambiguous,
            Err(ReadFailure::HistoryUnavailable) => ReadStatus::HistoryUnavailable,
            Err(ReadFailure::Faulted(fault)) => ReadStatus::Faulted(fault),
        };
        ReadOutcome {
            status,
            declaration,
            exhausted: self.exhausted,
            current: self.current,
            proof_display: ProofDisplay::Complete,
            _reservation: reservation,
        }
    }
}

/// Run the required alternatives under one grant. The sink receives only validated rows
/// and owns any cross-branch reduction. Proof projection can use a separate display grant.
pub fn execute_required_rows<S: RequiredRowSource, P: Borrow<PhysicalRowPlan>>(
    declaration: ReadDeclaration,
    budget: &mut WorkBudget,
    admit: impl FnOnce(&mut WorkBudget) -> Result<S, ReadFailure>,
    lower: impl FnMut(BranchId, &mut WorkBudget) -> Result<P, ReadFailure>,
    consume: impl FnMut(BranchId, PulledRow, &mut WorkBudget) -> Result<RowConsumption, ReadFailure>,
) -> ReadOutcome {
    let mut collector = CompletionCollector {
        exhausted: 0,
        current: BranchFrontier::Unopened,
        rows: 0,
    };
    match declaration.enroll(budget) {
        Ok(reservation) => {
            let result = collector.run(&declaration, budget, admit, lower, consume);
            collector.finish(declaration, Some(reservation), result, budget)
        }
        Err(failure) => collector.finish(declaration, None, Err(failure), budget),
    }
}

/// Record a refusal before the first required cursor opens.
pub fn refuse_required_rows(
    declaration: ReadDeclaration,
    budget: &mut WorkBudget,
    failure: ReadFailure,
) -> ReadOutcome {
    let collector = CompletionCollector {
        exhausted: 0,
        current: BranchFrontier::Unopened,
        rows: 0,
    };
    match declaration.enroll(budget) {
        Ok(reservation) => collector.finish(declaration, Some(reservation), Err(failure), budget),
        Err(failure) => collector.finish(declaration, None, Err(failure), budget),
    }
}
