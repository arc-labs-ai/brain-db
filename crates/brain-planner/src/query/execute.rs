use std::mem::size_of;
use std::rc::Rc;

use brain_metadata::query_access::ScopedReadError;

use super::{
    BindingError, CandidateCoverage, Expr, FrontierReservation, IncompleteReason,
    IncompleteReasons, PhysicalRow, PhysicalRowError, PhysicalRowPlan, QueryStop, RowContract,
    RowIdentity, RowOperator, Scalar, Truth, WorkBudget,
};

mod seek;

pub use seek::{AdmittedRow, ScopedSeek};

#[derive(Debug, thiserror::Error)]
pub enum QueryFault {
    #[error("physical plan and read pin belong to different generations")]
    ScopeMismatch,
    #[error("physical row operator {0} has no pull implementation")]
    UnsupportedOperator(&'static str),
    #[error("admitted storage row does not match its version identity")]
    InvalidVersion,
    #[error(transparent)]
    Read(#[from] ScopedReadError),
    #[error(transparent)]
    Row(#[from] PhysicalRowError),
    #[error(transparent)]
    Binding(#[from] BindingError),
}

#[derive(Debug, thiserror::Error)]
pub enum PullError {
    #[error(transparent)]
    Stopped(#[from] QueryStop),
    #[error(transparent)]
    Fault(#[from] QueryFault),
}

impl From<BindingError> for PullError {
    fn from(error: BindingError) -> Self {
        QueryFault::from(error).into()
    }
}

/// A row owns the grant for its storage until its consumer releases it.
#[derive(Debug)]
pub struct PulledRow {
    row: PhysicalRow,
    _memory: FrontierReservation,
}

impl PulledRow {
    pub fn row(&self) -> &PhysicalRow {
        &self.row
    }
}

/// Formats bindings in contract order, reserving their storage before copying it.
pub struct ProjectedRow<'a> {
    contract: &'a RowContract,
    values: Vec<Scalar>,
    memory: FrontierReservation,
}

impl<'a> ProjectedRow<'a> {
    fn new(contract: &'a RowContract, budget: &WorkBudget) -> Result<Self, QueryStop> {
        let arity = contract.shape().fields().len();
        let bytes = arity
            .checked_mul(size_of::<Scalar>())
            .and_then(|bytes| bytes.checked_add(size_of::<PulledRow>()))
            .ok_or(QueryStop::Frontier)?;
        let memory = budget.reserve(bytes)?;
        Ok(Self {
            contract,
            values: Vec::with_capacity(arity),
            memory,
        })
    }

    pub fn push(&mut self, value: &Scalar) -> Result<(), PullError> {
        match value {
            Scalar::Text(text) => self.text(text),
            Scalar::Bytes(bytes) => self.bytes(bytes),
            _ => {
                self.check_field(value)?;
                self.values.push(value.clone());
                Ok(())
            }
        }
    }

    pub fn text(&mut self, text: &str) -> Result<(), PullError> {
        self.check_type(super::ScalarType::Text)?;
        self.memory.grow(text.len())?;
        self.values.push(Scalar::Text(text.into()));
        Ok(())
    }

    pub fn bytes(&mut self, bytes: &[u8]) -> Result<(), PullError> {
        self.check_type(super::ScalarType::Bytes)?;
        self.memory.grow(bytes.len())?;
        self.values.push(Scalar::Bytes(bytes.into()));
        Ok(())
    }

    fn field(&self) -> Result<super::Field, QueryFault> {
        self.contract
            .shape()
            .fields()
            .get(self.values.len())
            .copied()
            .ok_or_else(|| PhysicalRowError::Arity.into())
    }

    fn check_field(&self, value: &Scalar) -> Result<(), QueryFault> {
        Ok(self.field()?.check(value)?)
    }

    fn check_type(&self, kind: super::ScalarType) -> Result<(), QueryFault> {
        Ok(self.field()?.scalar_type().require(kind)?)
    }

    fn finish(self, identity: RowIdentity) -> Result<PulledRow, QueryFault> {
        let row = PhysicalRow::new(
            self.contract,
            identity,
            self.values.into_boxed_slice(),
            None,
        )?;
        Ok(PulledRow {
            row,
            _memory: self.memory,
        })
    }
}

#[derive(Debug)]
pub enum RowStep {
    Row(PulledRow),
    Exhausted,
    Stopped(QueryStop),
}

pub trait RowPull {
    fn pull(&mut self, budget: &mut WorkBudget) -> Result<RowStep, PullError>;
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Completion {
    Pending,
    Complete,
    Incomplete(IncompleteReasons),
    Faulted,
}

enum CursorState {
    Active,
    Exhausted,
    Stopped(QueryStop),
    Faulted(Rc<QueryFault>),
}

/// One consumer can pause after any row and continue against the same pin and grant.
pub struct RowCursor<'a, P> {
    input: P,
    budget: &'a mut WorkBudget,
    state: CursorState,
    _memory: FrontierReservation,
}

impl<'a, P: RowPull> RowCursor<'a, P> {
    pub fn new(input: P, budget: &'a mut WorkBudget) -> Result<Self, QueryStop> {
        // Cursor state and one terminal fault with its two Rc counts.
        let bytes = size_of::<Self>() + size_of::<QueryFault>() + 2 * size_of::<usize>();
        let memory = budget.reserve(bytes)?;
        Ok(Self {
            input,
            budget,
            state: CursorState::Active,
            _memory: memory,
        })
    }

    #[allow(
        clippy::should_implement_trait,
        reason = "Pulls distinguish exhaustion from a typed stop."
    )]
    pub fn next(&mut self) -> Result<RowStep, Rc<QueryFault>> {
        match &self.state {
            CursorState::Exhausted => return Ok(RowStep::Exhausted),
            CursorState::Stopped(stop) => return Ok(RowStep::Stopped(*stop)),
            CursorState::Faulted(fault) => return Err(Rc::clone(fault)),
            CursorState::Active => {}
        }
        let step = self
            .budget
            .check()
            .map_err(PullError::from)
            .and_then(|()| self.input.pull(self.budget))
            .and_then(|step| {
                if matches!(step, RowStep::Row(_) | RowStep::Exhausted) {
                    self.budget.check()?;
                }
                Ok(step)
            });
        match step {
            Ok(row @ RowStep::Row(_)) => Ok(row),
            Ok(RowStep::Exhausted) => {
                self.state = CursorState::Exhausted;
                Ok(RowStep::Exhausted)
            }
            Ok(RowStep::Stopped(stop)) | Err(PullError::Stopped(stop)) => {
                self.budget.mark_incomplete(IncompleteReason::Stopped(stop));
                self.state = CursorState::Stopped(stop);
                Ok(RowStep::Stopped(stop))
            }
            Err(PullError::Fault(fault)) => {
                let fault = Rc::new(fault);
                self.state = CursorState::Faulted(Rc::clone(&fault));
                Err(fault)
            }
        }
    }

    pub fn completion(&self) -> Completion {
        if matches!(self.state, CursorState::Faulted(_)) {
            return Completion::Faulted;
        }
        let incomplete = self.budget.incomplete();
        if !incomplete.is_empty() {
            return Completion::Incomplete(incomplete);
        }
        match self.state {
            CursorState::Exhausted => Completion::Complete,
            _ => Completion::Pending,
        }
    }

    pub fn budget(&self) -> &WorkBudget {
        self.budget
    }
}

struct Filters<'a> {
    root: &'a PhysicalRowPlan,
    source: &'a PhysicalRowPlan,
    predicates: Vec<&'a Expr>,
    _memory: FrontierReservation,
}

impl<'a> Filters<'a> {
    fn new(plan: &'a PhysicalRowPlan, budget: &mut WorkBudget) -> Result<Self, PullError> {
        let mut source = plan;
        let mut count = 0usize;
        while let RowOperator::Filter(_) = source.operator() {
            budget.charge(1)?;
            count += 1;
            source = &source.inputs()[0];
        }
        let bytes = count
            .checked_mul(size_of::<&Expr>())
            .ok_or(QueryStop::Frontier)?;
        let memory = budget.reserve(bytes)?;
        let mut predicates = Vec::with_capacity(count);
        let mut node = plan;
        while let RowOperator::Filter(expr) = node.operator() {
            predicates.push(expr);
            node = &node.inputs()[0];
        }
        Ok(Self {
            root: plan,
            source,
            predicates,
            _memory: memory,
        })
    }

    fn pull(
        &self,
        input: &mut impl RowPull,
        budget: &mut WorkBudget,
    ) -> Result<RowStep, PullError> {
        if self.root.contract().coverage() == CandidateCoverage::Approximate {
            budget.mark_incomplete(IncompleteReason::ApproximateSource);
        }
        loop {
            let step = input.pull(budget)?;
            let RowStep::Row(row) = step else {
                return Ok(step);
            };
            let mut matches = true;
            for predicate in self.predicates.iter().rev() {
                let truth = predicate.evaluate_metered(
                    |var| row.row().value(var),
                    || budget.charge(1).map_err(PullError::from),
                )?;
                if truth != Truth::True {
                    matches = false;
                    break;
                }
            }
            if matches {
                return Ok(RowStep::Row(row));
            }
        }
    }
}

impl<F> RowPull for F
where
    F: FnMut(&mut WorkBudget) -> Result<RowStep, PullError>,
{
    fn pull(&mut self, budget: &mut WorkBudget) -> Result<RowStep, PullError> {
        self(budget)
    }
}
