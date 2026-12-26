use std::mem::size_of_val;

use crate::query::{
    EvidenceProjection, QueryScope, ReadSource, RowLookup, RowStrategy, SeekConstraint, Var,
};

use super::scratch::Scratch;
use super::{
    expand, join, order, rank, reduce, seek, BindingError, CandidateCoverage, Expr,
    FrontierReservation, IncompleteReason, PhysicalRow, PhysicalRowPlan, ProjectedRow, PullError,
    QueryFault, QueryStop, RowContract, RowCursor, RowOperator, RowPull, RowStep, Scalar, Truth,
    WorkBudget,
};

/// Opens a scoped candidate stream. Indexed probes carry a typed equality prefix in index order.
pub struct ReadRequest<'plan, 'probe> {
    source: &'plan ReadSource,
    contract: &'plan RowContract,
    constraint: Option<&'plan SeekConstraint>,
    lookup: Option<&'probe [(Var, Scalar)]>,
}

impl<'plan, 'probe> ReadRequest<'plan, 'probe> {
    pub fn source(&self) -> &'plan ReadSource {
        self.source
    }

    pub fn contract(&self) -> &'plan RowContract {
        self.contract
    }

    /// The access path's static bounds. An indexed lookup supplies its own prefix.
    pub fn constraint(&self) -> Option<&'plan SeekConstraint> {
        self.constraint
    }

    pub fn lookup(&self) -> Option<&'probe [(Var, Scalar)]> {
        self.lookup
    }
}

/// The reader owns one authorized pin and charges physical candidate visits before admission.
pub trait RowSource {
    fn scope(&self) -> QueryScope;

    fn observes(&self, _plan: &PhysicalRowPlan) -> bool {
        false
    }

    fn observe(
        &self,
        _operator: &RowOperator,
        _row: &super::PulledRow,
        _budget: &mut WorkBudget,
    ) -> Result<(), PullError> {
        Ok(())
    }

    fn open<'a>(
        &'a self,
        request: ReadRequest<'a, '_>,
        budget: &mut WorkBudget,
    ) -> Result<Box<dyn RowPull + 'a>, PullError>;
}

pub fn execute_rows<'a>(
    plan: &'a PhysicalRowPlan,
    source: &'a dyn RowSource,
    budget: &'a mut WorkBudget,
) -> Result<RowCursor<'a, impl RowPull + 'a>, PullError> {
    if source.scope() != plan.contract().scope() {
        return Err(QueryFault::ScopeMismatch.into());
    }
    let mut input = None;
    let engine = Engine { source };
    Ok(RowCursor::new(
        move |budget: &mut WorkBudget| {
            if input.is_none() {
                input = Some(engine.open(plan, budget)?);
            }
            input.as_mut().expect("root pull is open").pull(budget)
        },
        budget,
    )?)
}

#[derive(Clone, Copy)]
pub struct Engine<'a> {
    source: &'a dyn RowSource,
}

pub struct Pull<'a> {
    input: Option<(Box<dyn RowPull + 'a>, FrontierReservation)>,
    stop: Option<QueryStop>,
}

impl<'a> Pull<'a> {
    pub fn new(input: impl RowPull + 'a, budget: &WorkBudget) -> Result<Self, PullError> {
        let memory = budget.reserve(size_of_val(&input))?;
        Ok(Self {
            input: Some((Box::new(input), memory)),
            stop: None,
        })
    }
}

impl RowPull for Pull<'_> {
    fn pull(&mut self, budget: &mut WorkBudget) -> Result<RowStep, PullError> {
        let Some((input, _)) = &mut self.input else {
            return Ok(self.stop.map_or(RowStep::Exhausted, RowStep::Stopped));
        };
        match input.pull(budget)? {
            row @ RowStep::Row(_) => Ok(row),
            RowStep::Exhausted => {
                self.input = None;
                Ok(RowStep::Exhausted)
            }
            RowStep::Stopped(stop) => {
                self.input = None;
                self.stop = Some(stop);
                budget.mark_incomplete(IncompleteReason::Stopped(stop));
                Ok(RowStep::Stopped(stop))
            }
        }
    }
}

struct Probe<'a> {
    path: &'a RowLookup,
    bindings: Scratch<(Var, Scalar)>,
    _payload: FrontierReservation,
}

impl<'a> Probe<'a> {
    fn new<'value>(
        path: &'a RowLookup,
        value: impl Fn(Var) -> Option<ScalarRef<'value>>,
        budget: &mut WorkBudget,
    ) -> Result<Self, PullError> {
        let mut bindings = Scratch::default();
        let mut payload = budget.reserve(0)?;
        for &(var, ref scalar) in path.prefix() {
            budget.charge(1)?;
            payload.grow(payload_bytes(scalar))?;
            bindings.push((var, scalar.clone()), budget)?;
        }
        for &var in path.keys() {
            budget.charge(1)?;
            let scalar = value(var).ok_or(QueryFault::InvalidStrategy)?;
            let scalar = scalar.as_ref();
            payload.grow(payload_bytes(scalar))?;
            bindings.push((var, scalar.clone()), budget)?;
        }
        Ok(Self {
            path,
            bindings,
            _payload: payload,
        })
    }
}

pub enum ScalarRef<'a> {
    Borrowed(&'a Scalar),
    Inline(Scalar),
}

impl AsRef<Scalar> for ScalarRef<'_> {
    fn as_ref(&self) -> &Scalar {
        match self {
            Self::Borrowed(value) => value,
            Self::Inline(value) => value,
        }
    }
}

pub fn payload_bytes(value: &Scalar) -> usize {
    match value {
        Scalar::Text(value) => value.len(),
        Scalar::Bytes(value) => value.len(),
        _ => 0,
    }
}

impl<'a> Engine<'a> {
    pub fn open(
        self,
        plan: &'a PhysicalRowPlan,
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        self.open_with(plan, None, budget)
    }

    pub fn lookup<'value>(
        self,
        plan: &'a PhysicalRowPlan,
        path: &'a RowLookup,
        value: impl Fn(Var) -> Option<ScalarRef<'value>>,
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        let probe = Probe::new(path, value, budget)?;
        self.open_with(plan, Some(probe), budget)
    }

    fn open_with(
        self,
        plan: &'a PhysicalRowPlan,
        probe: Option<Probe<'a>>,
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        budget.charge(1)?;
        let contract = plan.contract();
        if contract.coverage() == CandidateCoverage::Approximate {
            budget.mark_incomplete(IncompleteReason::ApproximateSource);
        }
        let input = self.open_operator(plan, probe, budget)?;
        if !self.source.observes(plan) {
            return Ok(input);
        }
        let mut input = input;
        Pull::new(
            move |budget: &mut WorkBudget| {
                let step = input.pull(budget)?;
                if let RowStep::Row(row) = &step {
                    self.source.observe(plan.operator(), row, budget)?;
                }
                Ok(step)
            },
            budget,
        )
    }

    fn open_operator(
        self,
        plan: &'a PhysicalRowPlan,
        probe: Option<Probe<'a>>,
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        let contract = plan.contract();
        match plan.operator() {
            RowOperator::Scan(source) => self.leaf(plan, source, None, probe, budget),
            RowOperator::Seek { source, constraint } => {
                self.leaf(plan, source, Some(constraint), probe, budget)
            }
            RowOperator::Filter(predicate) => {
                let mut input = self.open_with(&plan.inputs()[0], probe, budget)?;
                Pull::new(
                    move |budget: &mut WorkBudget| loop {
                        let step = input.pull(budget)?;
                        let RowStep::Row(row) = step else {
                            return Ok(step);
                        };
                        if test(predicate, |var| row.row().value(var), budget)? {
                            return Ok(RowStep::Row(row));
                        }
                    },
                    budget,
                )
            }
            operator => {
                if probe.is_some() {
                    return Err(QueryFault::InvalidStrategy.into());
                }
                match operator {
                    RowOperator::Expand(expansion) => expand::open(self, plan, *expansion, budget),
                    RowOperator::Join {
                        kind,
                        keys,
                        residual,
                    } => join::open(self, plan, *kind, keys, residual.as_ref(), budget),
                    RowOperator::Distinct(keys) => reduce::distinct(self, plan, keys, budget),
                    RowOperator::Aggregate { group, values } => {
                        reduce::aggregate(self, plan, group, values, budget)
                    }
                    RowOperator::Fuse {
                        rrf_k,
                        candidate_limit,
                    } => rank::fuse(self, plan, rrf_k.get(), candidate_limit.get(), budget),
                    RowOperator::Rank { keys, .. } | RowOperator::Order(keys) => {
                        order::open(self, plan, keys, None, budget)
                    }
                    RowOperator::TopK { keys, limit, .. } => {
                        order::open(self, plan, keys, Some(limit.get()), budget)
                    }
                    RowOperator::Project(projection) => {
                        let mut input = self.open(&plan.inputs()[0], budget)?;
                        Pull::new(
                            move |budget: &mut WorkBudget| {
                                let step = input.pull(budget)?;
                                let RowStep::Row(row) = step else {
                                    return Ok(step);
                                };
                                let proof = if projection.evidence == EvidenceProjection::None {
                                    Default::default()
                                } else {
                                    row.proof.clone()
                                };
                                let mut projected =
                                    ProjectedRow::new(contract, budget)?.with_proof(proof);
                                for field in contract.shape().fields() {
                                    budget.charge(1)?;
                                    projected.push(value(row.row(), field.var())?)?;
                                }
                                let mut projected =
                                    projected.copy_identity(row.row().identity())?;
                                projected.rank_score = row.rank_score();
                                if let EvidenceProjection::Occurrences(occurrences) =
                                    &projection.evidence
                                {
                                    let memory =
                                        budget.reserve(size_of_val(occurrences.as_ref()))?;
                                    projected.selected = Some((occurrences.clone(), memory));
                                }
                                Ok(RowStep::Row(projected))
                            },
                            budget,
                        )
                    }
                    _ => Err(QueryFault::UnsupportedOperator(contract.name()).into()),
                }
            }
        }
    }

    fn leaf(
        self,
        plan: &'a PhysicalRowPlan,
        source: &'a ReadSource,
        constraint: Option<&'a SeekConstraint>,
        probe: Option<Probe<'a>>,
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        let contract = plan.contract();
        if matches!(constraint, Some(SeekConstraint::Empty)) {
            return Pull::new(|_: &mut WorkBudget| Ok(RowStep::Exhausted), budget);
        }
        let (source, access) = match (&probe, plan.strategy()) {
            (Some(probe), _) => (probe.path.source(), None),
            (None, RowStrategy::Access(access)) => (access.source(), access.seek()),
            (None, _) => (source, constraint),
        };
        if matches!(access, Some(SeekConstraint::Empty)) {
            return Pull::new(|_: &mut WorkBudget| Ok(RowStep::Exhausted), budget);
        }
        let mut input = self.source.open(
            ReadRequest {
                source,
                contract,
                constraint: access,
                lookup: probe.as_ref().map(|probe| &*probe.bindings),
            },
            budget,
        )?;
        let memory = budget.reserve(size_of_val(&*input))?;
        Pull::new(
            move |budget: &mut WorkBudget| {
                let _keep = &memory;
                loop {
                    let step = input.pull(budget)?;
                    let RowStep::Row(row) = step else {
                        return Ok(step);
                    };
                    budget.charge(1)?;
                    if row.row().scope() != contract.scope()
                        || row.row().shape() != contract.shape().as_ref()
                    {
                        return Err(QueryFault::SourceContract.into());
                    }
                    if let Some(constraint) = constraint {
                        if !seek::matches_constraint(constraint, row.row(), budget)? {
                            continue;
                        }
                    }
                    if let Some(probe) = &probe {
                        let mut matches = true;
                        for (var, expected) in probe.bindings.iter() {
                            budget.charge(1)?;
                            if value(row.row(), *var)? != expected {
                                matches = false;
                                break;
                            }
                        }
                        if !matches {
                            continue;
                        }
                    }
                    return Ok(RowStep::Row(row));
                }
            },
            budget,
        )
    }
}

pub fn value(row: &PhysicalRow, var: Var) -> Result<&Scalar, PullError> {
    row.value(var)
        .ok_or_else(|| BindingError::Unbound(var).into())
}

pub fn test<'a>(
    expr: &'a Expr,
    value: impl Fn(Var) -> Option<&'a Scalar>,
    budget: &mut WorkBudget,
) -> Result<bool, PullError> {
    Ok(expr.evaluate_metered(value, || budget.charge(1).map_err(PullError::from))? == Truth::True)
}
