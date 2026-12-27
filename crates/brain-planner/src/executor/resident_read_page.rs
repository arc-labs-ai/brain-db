use std::cmp::Ordering;
use std::mem::size_of;
use std::num::NonZeroUsize;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Instant;

use crate::executor::{execute_exact_set, ExactSetRows, QueryDeadline, QueryInterrupted};
use crate::query::{
    FrontierReservation, OperatorBudget, PagePosition, PhysicalPlan, PullError, PulledRow,
    QueryBudget, QueryFault, QueryStop, ReadDomain, ReadOutcome, ReadStatus, RequiredRowSource,
    RowLoweringError, RowPlan, WorkBudget,
};

/// Current effective authorization and transaction generation for one retained view.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct PageBinding {
    domain: ReadDomain,
    authorization: [u8; 32],
    transaction: Option<[u8; 32]>,
    lease_generation: u128,
    expires_at: Option<Instant>,
}

impl PageBinding {
    pub const fn new(
        domain: ReadDomain,
        authorization: [u8; 32],
        transaction: Option<[u8; 32]>,
        lease_generation: u128,
    ) -> Self {
        Self {
            domain,
            authorization,
            transaction,
            lease_generation,
            expires_at: None,
        }
    }

    /// Bound the lifetime of a continuation by the admission that holds its pin.
    #[must_use]
    pub fn with_expiry(mut self, expires_at: Instant) -> Self {
        self.expires_at = Some(expires_at);
        self
    }

    pub const fn domain(self) -> ReadDomain {
        self.domain
    }
}

/// The normalized bound query includes predicate values, projection, order and null policy.
pub struct PageRequest<'a> {
    query: &'a Arc<RowPlan>,
    binding: PageBinding,
    limit: NonZeroUsize,
    deadline: &'a QueryDeadline,
}

impl<'a> PageRequest<'a> {
    pub fn new(
        query: &'a Arc<RowPlan>,
        binding: PageBinding,
        limit: NonZeroUsize,
        deadline: &'a QueryDeadline,
    ) -> Self {
        Self {
            query,
            binding,
            limit,
            deadline,
        }
    }
}

/// Current access is checked before reading and against the rows at publication.
pub enum PageAccessPhase<'a> {
    Resume,
    Publish(&'a [PulledRow]),
}

#[derive(Debug)]
pub enum PageAccessError {
    Revoked,
    Aborted,
    Fault(Rc<QueryFault>),
}

#[derive(Debug)]
pub enum PageIncomplete {
    Expired,
    BindingChanged,
    AccessRevoked,
    TransactionAborted,
    UnstablePosition,
    Stopped(QueryStop),
    Read(ReadOutcome),
}

#[derive(Debug)]
pub enum PageFault {
    Query(Rc<QueryFault>),
    Lower(RowLoweringError),
}

pub enum PageOutcome<P> {
    Final(ReadPage),
    Pending {
        page: ReadPage,
        next: Box<ReadContinuation<P>>,
    },
    Incomplete(PageIncomplete),
    Cancelled,
    Faulted(PageFault),
}

pub struct ReadPage {
    rows: Vec<PulledRow>,
    _memory: FrontierReservation,
}

impl ReadPage {
    pub fn rows(&self) -> &[PulledRow] {
        &self.rows
    }
}

/// An owned, single-use position. The pin includes the owner's read-capacity seat.
/// The lease registry releases idle continuations at expiry by dropping them.
pub struct ReadContinuation<P> {
    pin: P,
    query: Arc<RowPlan>,
    binding: PageBinding,
    expires_at: Instant,
    remaining: ExactSetRows,
    last: Option<PagePosition>,
    budget: WorkBudget,
    _memory: FrontierReservation,
}

impl<P> ReadContinuation<P> {
    /// The owner supplies current access at both resume and publication.
    pub fn resume(
        mut self,
        request: PageRequest<'_>,
        mut current_access: impl FnMut(&P, PageAccessPhase<'_>) -> Result<PageBinding, PageAccessError>,
    ) -> PageOutcome<P> {
        if let Some(failure) = check(&request, self.expires_at, || {
            current_access(&self.pin, PageAccessPhase::Resume)
        }) {
            return failure;
        }
        if request.binding != self.binding || self.query.as_ref() != request.query.as_ref() {
            return PageOutcome::Incomplete(PageIncomplete::BindingChanged);
        }
        self.budget
            .resume_deadline(request.deadline.with_cutoff(self.expires_at));
        self.publish(&request, current_access)
    }

    fn publish(
        mut self,
        request: &PageRequest<'_>,
        mut current_access: impl FnMut(&P, PageAccessPhase<'_>) -> Result<PageBinding, PageAccessError>,
    ) -> PageOutcome<P> {
        let order = self.query.contract().order();
        let count = request.limit.get().min(self.remaining.rows().len());
        let memory = match self.budget.reserve(count * size_of::<PulledRow>()) {
            Ok(memory) => memory,
            Err(stop) => return stopped(stop),
        };
        let mut rows = Vec::with_capacity(count);
        for _ in 0..count {
            let row = self
                .remaining
                .pop_front()
                .expect("page size is bounded by the retained rows");
            let position = match PagePosition::new(&row, order, &mut self.budget) {
                Ok(position) => position,
                Err(error) => return pull_failure(error),
            };
            if let Some(last) = &self.last {
                match position.compare(last, order, &mut self.budget) {
                    Ok(Ordering::Greater) => {}
                    Ok(_) => return PageOutcome::Incomplete(PageIncomplete::UnstablePosition),
                    Err(error) => return pull_failure(error),
                }
            }
            self.last = Some(position);
            rows.push(row);
        }
        if let Some(failure) = check(request, self.expires_at, || {
            current_access(&self.pin, PageAccessPhase::Publish(&rows))
        }) {
            return failure;
        }
        let page = ReadPage {
            rows,
            _memory: memory,
        };
        if self.remaining.rows().is_empty() {
            PageOutcome::Final(page)
        } else {
            PageOutcome::Pending {
                page,
                next: Box::new(self),
            }
        }
    }
}

/// Execute once on the admitted pin, retaining only what fits in the required grant.
pub fn execute_read_page<P>(
    pin: P,
    expires_at: Instant,
    request: PageRequest<'_>,
    grant: OperatorBudget,
    source: impl RequiredRowSource,
    current_access: impl FnMut(&P, PageAccessPhase<'_>) -> Result<PageBinding, PageAccessError>,
) -> PageOutcome<P> {
    execute_bound_read_page(
        pin,
        expires_at,
        request,
        grant,
        |_, query, domain, budget| {
            let plan = match PhysicalPlan::lower_rows(
                query,
                None,
                QueryBudget::new(grant),
                budget.expires_at(),
            ) {
                Ok(PhysicalPlan::Rows(plan)) => plan,
                Ok(_) => unreachable!("row lowering produces a row plan"),
                Err(error) => return Err(error),
            };
            Ok(execute_exact_set(&plan, domain, source, budget))
        },
        current_access,
    )
}

/// Publish pages from a resident typed root while the lease owns its pin.
pub fn execute_bound_read_page<P>(
    pin: P,
    expires_at: Instant,
    request: PageRequest<'_>,
    grant: OperatorBudget,
    execute: impl FnOnce(
        &P,
        &RowPlan,
        ReadDomain,
        &mut WorkBudget,
    ) -> Result<ExactSetRows, RowLoweringError>,
    mut current_access: impl FnMut(&P, PageAccessPhase<'_>) -> Result<PageBinding, PageAccessError>,
) -> PageOutcome<P> {
    let expires_at = request
        .binding
        .expires_at
        .map_or(expires_at, |admitted| expires_at.min(admitted));
    if let Some(failure) = check(&request, expires_at, || {
        current_access(&pin, PageAccessPhase::Resume)
    }) {
        return failure;
    }
    let mut budget = match WorkBudget::new(
        grant.rows() as usize,
        grant.candidates() as usize,
        grant.bytes() as usize,
        request.deadline.with_cutoff(expires_at),
    ) {
        Ok(budget) => budget,
        Err(stop) => return stopped(stop),
    };
    let memory = match budget.reserve(size_of::<ReadContinuation<P>>()) {
        Ok(memory) => memory,
        Err(stop) => return stopped(stop),
    };
    let remaining = match execute(&pin, request.query, request.binding.domain, &mut budget) {
        Ok(remaining) => remaining,
        Err(RowLoweringError::Deadline) => return stopped(QueryStop::Deadline),
        Err(error) => return PageOutcome::Faulted(PageFault::Lower(error)),
    };
    if remaining.outcome().domain() != request.binding.domain {
        return PageOutcome::Faulted(PageFault::Query(Rc::new(QueryFault::ScopeMismatch)));
    }
    match remaining.outcome().status() {
        ReadStatus::ExhaustedExact(_) => {}
        ReadStatus::Cancelled => return PageOutcome::Cancelled,
        ReadStatus::Faulted(fault) => {
            return PageOutcome::Faulted(PageFault::Query(Rc::clone(fault)));
        }
        _ => return PageOutcome::Incomplete(PageIncomplete::Read(remaining.into_outcome())),
    }
    // A multi-row result must declare an ordering for the retained projection.
    if remaining.rows().len() > 1 && request.query.contract().order().is_empty() {
        return PageOutcome::Incomplete(PageIncomplete::UnstablePosition);
    }
    if let Some(failure) = check_order(&remaining, request.query, &mut budget) {
        return failure;
    }
    ReadContinuation {
        pin,
        query: Arc::clone(request.query),
        binding: request.binding,
        expires_at,
        remaining,
        last: None,
        budget,
        _memory: memory,
    }
    .publish(&request, current_access)
}

fn check_order<P>(
    rows: &ExactSetRows,
    plan: &RowPlan,
    budget: &mut WorkBudget,
) -> Option<PageOutcome<P>> {
    let order = plan.contract().order();
    let mut last: Option<PagePosition> = None;
    for row in rows.rows() {
        let position = match PagePosition::new(row, order, budget) {
            Ok(position) => position,
            Err(error) => return Some(pull_failure(error)),
        };
        if let Some(previous) = &last {
            match position.compare(previous, order, budget) {
                Ok(Ordering::Greater) => {}
                Ok(_) => return Some(PageOutcome::Incomplete(PageIncomplete::UnstablePosition)),
                Err(error) => return Some(pull_failure(error)),
            }
        }
        last = Some(position);
    }
    None
}

fn check<P>(
    request: &PageRequest<'_>,
    expires_at: Instant,
    access: impl FnOnce() -> Result<PageBinding, PageAccessError>,
) -> Option<PageOutcome<P>> {
    if Instant::now() >= expires_at {
        return Some(PageOutcome::Incomplete(PageIncomplete::Expired));
    }
    match request.deadline.check() {
        Ok(()) => {}
        Err(QueryInterrupted::Cancelled) => return Some(PageOutcome::Cancelled),
        Err(QueryInterrupted::Deadline(_)) => return Some(stopped(QueryStop::Deadline)),
    }
    match access() {
        Ok(binding) if binding == request.binding => {
            if Instant::now() >= expires_at {
                Some(PageOutcome::Incomplete(PageIncomplete::Expired))
            } else {
                match request.deadline.check() {
                    Ok(()) => None,
                    Err(QueryInterrupted::Cancelled) => Some(PageOutcome::Cancelled),
                    Err(QueryInterrupted::Deadline(_)) => Some(stopped(QueryStop::Deadline)),
                }
            }
        }
        Ok(_) => Some(PageOutcome::Incomplete(PageIncomplete::BindingChanged)),
        Err(PageAccessError::Revoked) => {
            Some(PageOutcome::Incomplete(PageIncomplete::AccessRevoked))
        }
        Err(PageAccessError::Aborted) => {
            Some(PageOutcome::Incomplete(PageIncomplete::TransactionAborted))
        }
        Err(PageAccessError::Fault(fault)) => Some(PageOutcome::Faulted(PageFault::Query(fault))),
    }
}

fn stopped<P>(stop: QueryStop) -> PageOutcome<P> {
    if stop == QueryStop::Cancelled {
        PageOutcome::Cancelled
    } else {
        PageOutcome::Incomplete(PageIncomplete::Stopped(stop))
    }
}

fn pull_failure<P>(failure: PullError) -> PageOutcome<P> {
    match failure {
        PullError::Stopped(stop) => stopped(stop),
        PullError::Fault(fault) => PageOutcome::Faulted(PageFault::Query(Rc::new(fault))),
    }
}
