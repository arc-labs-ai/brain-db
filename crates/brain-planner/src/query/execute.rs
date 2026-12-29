use std::mem::size_of;
use std::rc::Rc;
use std::time::Instant;

use brain_metadata::query_access::ScopedReadError;

use super::{
    BindingError, CandidateCoverage, Estimate, Expr, FrontierReservation, IncompleteReason,
    IncompleteReasons, PhysicalRow, PhysicalRowError, PhysicalRowPlan, QueryStop,
    RelationOccurrence, RowContract, RowIdentity, RowOperator, Scalar, Truth, Var, Witness,
    WorkBudget,
};

mod adjacency;
mod answer_proof;
mod completion;
mod expand;
mod identity;
mod join;
mod order;
mod provenance;
mod rank;
mod reduce;
mod runner;
pub use scratch::{sort_by, Scratch, Table};
mod scratch;
mod seek;

pub use adjacency::{entity_occurrences, EventAdjacency};
pub use answer_proof::{
    AnswerAmbiguity, AnswerAtom, AnswerDelivery, AnswerDeliveryFailure, AnswerDerivation,
    AnswerDisposition, AnswerInsufficiency, AnswerNegativeRule, AnswerOccurrence, AnswerProjector,
    AnswerProof, AnswerProofSource, AnswerRecords, AnswerReductionGroup, AnswerResolution,
    AnswerWitness, AnswerWitnessImage, ClaimProofCoordinates, CompleteAnswer, CompleteAnswerProof,
    InterpretationId, ProofValidity, ResolutionFault, ScopedAnswerProofSource, SupportedAbstention,
};
pub use completion::{
    execute_required_rows, refuse_required_rows, ApproximateCoverage, Approximation,
    BranchFrontier, BranchId, ExhaustionCertificate, IncompleteCause, ProofDisplay,
    ReadDeclaration, ReadDomain, ReadFailure, ReadOutcome, ReadPinIdentity, ReadStatus,
    RequiredBranch, RowConsumption,
};
pub use order::PagePosition;
pub use provenance::{EvidenceMemory, RequiredProofEvent};
pub use rank::{attach_reach, fuse_admitted, Reach, ReachAdmission};
pub use runner::{execute_rows, OperatorTrace, ReadRequest, RequiredRowSource, RowSource};
pub use runner::{present_alternatives, present_row_plan, present_rows};

pub use seek::{
    claim_at_version, read_error, source_at_version, validate_scoped_witness, AdmittedRow,
    ReadGrant, ScopedCandidate, ScopedProjection, ScopedRowSource, ScopedSeek, SeekEnd,
    SeekObservation,
};

#[derive(Debug, thiserror::Error)]
pub enum QueryFault {
    #[error("physical plan and read pin belong to different generations")]
    ScopeMismatch,
    #[error("physical row operator {0} has no pull implementation")]
    UnsupportedOperator(&'static str),
    #[error("admitted storage row does not match its version identity")]
    InvalidVersion,
    #[error("source row differs from its declared shape or evidence occurrence")]
    SourceContract,
    #[error("physical plan does not cover the enrolled read alternatives and occurrences")]
    BranchContract,
    #[error("physical strategy does not match its row operator")]
    InvalidStrategy,
    #[error(transparent)]
    EventStorage(Box<brain_metadata::SpaceDerivationError>),
    #[error(transparent)]
    SetStorage(Box<brain_metadata::sets::SetsReadError>),
    #[error(transparent)]
    Predicate(#[from] brain_metadata::PredicateOpError),
    #[error(transparent)]
    Lowering(#[from] super::RowPlanError),
    #[error("required relation occurrence has no covering read")]
    UncoveredDomain,
    #[error("required occurrence {0:?} has no eligible citing source or excerpt")]
    AnswerSource(RelationOccurrence),
    #[error("required storage input could not be read")]
    SourceRead,
    #[error("aggregate count exceeds the unsigned result type")]
    CountOverflow,
    #[error(transparent)]
    Read(#[from] ScopedReadError),
    #[error(transparent)]
    Row(#[from] PhysicalRowError),
    #[error(transparent)]
    Binding(#[from] BindingError),
}

impl From<brain_metadata::sets::SetsReadError> for QueryFault {
    fn from(error: brain_metadata::sets::SetsReadError) -> Self {
        Self::SetStorage(Box::new(error))
    }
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
    proof: provenance::Proof,
    rank_score: Option<f64>,
    selected: Option<(Box<[RelationOccurrence]>, FrontierReservation)>,
}

impl PulledRow {
    pub fn row(&self) -> &PhysicalRow {
        &self.row
    }

    pub fn rank_score(&self) -> Option<f64> {
        self.rank_score
    }

    /// Reports whether citation evidence was omitted independently of row completeness.
    pub fn visit_witnesses(
        &self,
        budget: &mut WorkBudget,
        mut visitor: impl FnMut(Witness),
    ) -> bool {
        self.visit_display_proof(budget, |witness, _| visitor(witness))
    }

    /// Visit selected witnesses with the grant that pays for their presentation.
    pub fn visit_display_proof(
        &self,
        budget: &mut WorkBudget,
        visitor: impl FnMut(Witness, &mut WorkBudget),
    ) -> bool {
        if self
            .selected
            .as_ref()
            .is_some_and(|(selected, _)| selected.is_empty())
        {
            return false;
        }
        self.proof.visit(
            self.selected
                .as_ref()
                .map(|(selected, _)| selected.as_ref()),
            budget,
            visitor,
        )
    }

    pub fn visit_group_witnesses(
        &self,
        limit: usize,
        budget: &mut WorkBudget,
        visitor: impl FnMut(Witness),
    ) -> bool {
        self.proof.visit_groups(limit, budget, visitor)
    }

    pub fn visit_required_witnesses(&self, budget: &mut WorkBudget, visitor: impl FnMut(Witness)) {
        self.proof.visit_required(budget, visitor);
    }

    /// Read the full admitted proof independently of the row's evidence projection.
    pub fn visit_required_proof(
        &self,
        budget: &mut WorkBudget,
        visitor: impl FnMut(Witness, &mut WorkBudget) -> Result<(), PullError>,
    ) -> Result<(), PullError> {
        self.proof.validate_required(budget, visitor)
    }
    /// Visit the full required proof with nested reduction and contributing binding boundaries.
    pub fn visit_required_proof_groups(
        &self,
        budget: &mut WorkBudget,
        visitor: impl FnMut(RequiredProofEvent<'_>, &mut WorkBudget) -> Result<(), PullError>,
    ) -> Result<(), PullError> {
        self.proof.visit_required_groups(budget, visitor)
    }
}

/// Formats bindings in contract order, reserving their storage before copying it.
pub struct ProjectedRow<'a> {
    contract: &'a RowContract,
    values: Vec<Scalar>,
    memory: FrontierReservation,
    proof: provenance::Proof,
}

impl<'a> ProjectedRow<'a> {
    pub fn new(contract: &'a RowContract, budget: &WorkBudget) -> Result<Self, QueryStop> {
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
            proof: provenance::Proof::default(),
        })
    }

    pub fn contract(&self) -> &RowContract {
        self.contract
    }

    fn value(&self, var: Var) -> Option<&Scalar> {
        self.contract
            .shape()
            .fields()
            .iter()
            .position(|field| field.var() == var)
            .and_then(|position| self.values.get(position))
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

    pub fn witness(&mut self, witness: Witness, budget: &mut WorkBudget) -> Result<(), PullError> {
        if witness.row().scope != self.contract.scope()
            || !self.contract.occurrences().contains(&witness.occurrence())
        {
            return Err(QueryFault::SourceContract.into());
        }
        self.proof = std::mem::take(&mut self.proof)
            .then(provenance::Proof::witness(witness, budget)?, budget)?;
        Ok(())
    }

    pub fn mark_evidence_omitted(&mut self) {
        self.proof.mark_omitted();
    }

    fn with_proof(mut self, proof: provenance::Proof) -> Self {
        self.proof = proof;
        self
    }

    fn derived(self, identity: &identity::Identity) -> Result<PulledRow, PullError> {
        self.copy_identity_bytes(identity.bytes())
    }

    fn copy_identity_bytes(mut self, bytes: &[u8]) -> Result<PulledRow, PullError> {
        self.memory.grow(bytes.len())?;
        Ok(self.finish_reserved(RowIdentity::Derived(bytes.into()))?)
    }

    fn copy_identity(self, identity: &RowIdentity) -> Result<PulledRow, PullError> {
        match identity {
            RowIdentity::Stored(row) => Ok(self.finish_reserved(RowIdentity::Stored(*row))?),
            RowIdentity::Derived(bytes) => self.copy_identity_bytes(bytes),
        }
    }

    pub fn finish(mut self, identity: RowIdentity) -> Result<PulledRow, PullError> {
        if let RowIdentity::Derived(bytes) = &identity {
            self.memory.grow(bytes.len())?;
        }
        Ok(self.finish_reserved(identity)?)
    }

    fn finish_reserved(self, identity: RowIdentity) -> Result<PulledRow, QueryFault> {
        let row = PhysicalRow::new(
            self.contract,
            identity,
            self.values.into_boxed_slice(),
            self.proof.handle(),
        )?;
        Ok(PulledRow {
            row,
            _memory: self.memory,
            proof: self.proof,
            rank_score: None,
            selected: None,
        })
    }
}

#[derive(Debug)]
#[allow(
    clippy::large_enum_variant,
    reason = "A row transfers its existing frontier reservation without a per-pull allocation."
)]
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
    input: Option<P>,
    budget: &'a mut WorkBudget,
    state: CursorState,
    _memory: FrontierReservation,
    summary: Option<ExecutionSummary>,
    prior_trace: Option<Option<Box<[OperatorTrace]>>>,
}

impl<'a, P: RowPull> RowCursor<'a, P> {
    pub fn new(input: P, budget: &'a mut WorkBudget) -> Result<Self, QueryStop> {
        // Cursor state and one terminal fault with its two Rc counts.
        let bytes = size_of::<Self>() + size_of::<QueryFault>() + 2 * size_of::<usize>();
        let memory = budget.reserve(bytes)?;
        Ok(Self {
            input: Some(input),
            budget,
            state: CursorState::Active,
            _memory: memory,
            summary: None,
            prior_trace: None,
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
            .and_then(|()| {
                self.input
                    .as_mut()
                    .expect("active cursor has an input")
                    .pull(self.budget)
            })
            .and_then(|step| {
                if matches!(step, RowStep::Row(_) | RowStep::Exhausted) {
                    self.budget.check()?;
                }
                Ok(step)
            });
        match step {
            Ok(row @ RowStep::Row(_)) => {
                if let Some(summary) = &mut self.summary {
                    summary.emitted = summary.emitted.saturating_add(1);
                }
                Ok(row)
            }
            Ok(RowStep::Exhausted) => {
                self.input = None;
                self.state = CursorState::Exhausted;
                Ok(RowStep::Exhausted)
            }
            Ok(RowStep::Stopped(stop)) | Err(PullError::Stopped(stop)) => {
                self.budget.mark_incomplete(IncompleteReason::Stopped(stop));
                self.input = None;
                self.state = CursorState::Stopped(stop);
                Ok(RowStep::Stopped(stop))
            }
            Err(PullError::Fault(fault)) => {
                self.input = None;
                let fault = Rc::new(fault);
                self.state = CursorState::Faulted(Rc::clone(&fault));
                Err(fault)
            }
        }
    }

    pub fn completion(&self) -> Completion {
        cursor_completion(&self.state, self.budget)
    }

    /// Reports whether citation evidence was omitted independently of row completeness.
    pub fn visit_witnesses(&mut self, row: &PulledRow, visitor: impl FnMut(Witness)) -> bool {
        row.visit_witnesses(self.budget, visitor)
    }

    pub fn visit_group_witnesses(
        &mut self,
        row: &PulledRow,
        limit: usize,
        visitor: impl FnMut(Witness),
    ) -> bool {
        row.proof.visit_groups(limit, self.budget, visitor)
    }

    pub fn visit_required_witnesses(&mut self, row: &PulledRow, visitor: impl FnMut(Witness)) {
        row.proof.visit_required(self.budget, visitor);
    }

    pub fn budget(&self) -> &WorkBudget {
        self.budget
    }
}

/// The counters of one execution, including storage probes and downstream work.
struct ExecutionSummary {
    root: &'static str,
    estimate: Estimate,
    work_estimate: Option<u64>,
    frontier_estimate: Option<u64>,
    started: Instant,
    rows_before: usize,
    work_before: usize,
    emitted: usize,
}

impl ExecutionSummary {
    fn new(plan: &PhysicalRowPlan, budget: &WorkBudget) -> Self {
        Self {
            root: plan.contract().name(),
            estimate: plan.estimate(),
            work_estimate: plan.estimated_work(),
            frontier_estimate: plan.estimated_frontier_bytes(),
            started: Instant::now(),
            rows_before: budget.remaining_rows(),
            work_before: budget.remaining_work(),
            emitted: 0,
        }
    }

    fn emit(&self, budget: &WorkBudget, completion: Completion) {
        let (precision, estimated_rows) = match self.estimate {
            Estimate::Exact(rows) => ("exact", Some(rows)),
            Estimate::Estimated(rows) => ("estimated", Some(rows)),
            Estimate::Unknown => ("unknown", None),
        };
        let status = match completion {
            Completion::Pending => "consumer_stopped",
            Completion::Complete => "exhausted",
            Completion::Faulted => "fault",
            Completion::Incomplete(_) => "incomplete",
        };
        tracing::debug!(
            operator_position = 0u64,
            operator = self.root,
            precision,
            estimated_rows,
            estimated_work = self.work_estimate,
            estimated_frontier_bytes = self.frontier_estimate,
            rows_visited = self.rows_before - budget.remaining_rows(),
            work = self.work_before - budget.remaining_work(),
            rows_emitted = self.emitted,
            frontier_peak_bytes = budget.peak_frontier_bytes(),
            elapsed_us = u64::try_from(self.started.elapsed().as_micros()).unwrap_or(u64::MAX),
            status,
            incomplete_reasons = budget.incomplete().bits(),
            "row query executed"
        );
    }
}

impl<P> Drop for RowCursor<'_, P> {
    fn drop(&mut self) {
        if let Some(summary) = &self.summary {
            let completion = cursor_completion(&self.state, self.budget);
            summary.emit(self.budget, completion);
        }
        if let Some(prior) = self.prior_trace.take() {
            if let Some(operators) = self.budget.replace_operator_trace(prior) {
                for operator in operators.iter() {
                    operator.emit();
                }
            }
        }
    }
}

fn cursor_completion(state: &CursorState, budget: &WorkBudget) -> Completion {
    if matches!(state, CursorState::Faulted(_)) {
        return Completion::Faulted;
    }
    let incomplete = budget.incomplete();
    if !incomplete.is_empty() {
        return Completion::Incomplete(incomplete);
    }
    match state {
        CursorState::Exhausted => Completion::Complete,
        _ => Completion::Pending,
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
