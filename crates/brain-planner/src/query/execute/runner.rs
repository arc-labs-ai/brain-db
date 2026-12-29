use super::{IncompleteCause, ReadFailure, RowConsumption};
use std::mem::size_of_val;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

use crate::query::{
    Estimate, EvidenceProjection, QueryScope, ReadSource, RowIdentity, RowLookup, RowStrategy,
    SeekConstraint, Var, VersionedRow, Witness,
};

use super::completion::ReadDomain;
use super::identity::{Identity, IdentityDomain};
use super::provenance::Proof;
use super::scratch::{Scratch, Table};
use super::{
    expand, join, order, rank, reduce, seek, BindingError, CandidateCoverage, ExecutionSummary,
    Expr, FrontierReservation, IncompleteReason, PhysicalRow, PhysicalRowPlan, ProjectedRow,
    PullError, QueryFault, QueryStop, RowContract, RowCursor, RowOperator, RowPull, RowStep,
    Scalar, Truth, WorkBudget,
};

/// Opens a scoped candidate stream. Indexed probes carry a typed equality prefix in index order.
pub struct ReadRequest<'plan, 'probe> {
    source: &'plan ReadSource,
    contract: &'plan RowContract,
    constraint: Option<&'plan SeekConstraint>,
    logical_constraint: Option<&'plan SeekConstraint>,
    lookup: Option<&'probe [(Var, Scalar)]>,
    estimate: Estimate,
}

impl<'plan, 'probe> ReadRequest<'plan, 'probe> {
    pub fn estimate(&self) -> Estimate {
        self.estimate
    }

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

    pub fn logical_constraint(&self) -> Option<&'plan SeekConstraint> {
        self.logical_constraint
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

/// Required readers attest primary and citation versions against the admitted records view.
pub trait RequiredRowSource: RowSource {
    fn read_domain(&self) -> ReadDomain;

    fn validate_witness(&self, witness: Witness, budget: &mut WorkBudget) -> Result<(), PullError>;
}

pub fn execute_rows<'a>(
    plan: &'a PhysicalRowPlan,
    source: &'a dyn RowSource,
    budget: &'a mut WorkBudget,
) -> Result<RowCursor<'a, impl RowPull + 'a>, PullError> {
    execute_cursor(Engine::new(plan, source, None), plan, budget)
}

/// Pull ranked or public presentation rows through the shared branch driver.
pub fn present_rows(
    plan: &PhysicalRowPlan,
    source: &dyn RowSource,
    budget: &mut WorkBudget,
    consume: impl FnMut(super::PulledRow, &mut WorkBudget) -> Result<RowConsumption, ReadFailure>,
) -> Result<(), ReadFailure> {
    consume_branch(execute_rows(plan, source, budget)?, consume)
}

pub fn present_row_plan(
    logical: &crate::query::RowPlan,
    ceiling: crate::query::QueryBudget,
    source: &dyn RowSource,
    budget: &mut WorkBudget,
    consume: impl FnMut(super::PulledRow, &mut WorkBudget) -> Result<RowConsumption, ReadFailure>,
) -> Result<(), ReadFailure> {
    let plan = lower_presentation(logical, None, ceiling, budget)?;
    present_rows(&plan, source, budget, consume)
}

fn lower_presentation(
    logical: &crate::query::RowPlan,
    stats: Option<crate::query::PinnedRowStats<'_>>,
    ceiling: crate::query::QueryBudget,
    budget: &WorkBudget,
) -> Result<Box<PhysicalRowPlan>, ReadFailure> {
    match crate::query::PhysicalPlan::lower_rows(logical, stats, ceiling, budget.expires_at()) {
        Ok(crate::query::PhysicalPlan::Rows(plan)) => Ok(plan),
        Ok(_) => Err(QueryFault::InvalidStrategy.into()),
        Err(crate::query::RowLoweringError::Deadline) => Err(QueryStop::Deadline.into()),
        Err(crate::query::RowLoweringError::NoCoveringAccess) => {
            Err(QueryFault::UncoveredDomain.into())
        }
        Err(crate::query::RowLoweringError::Plan(cause)) => Err(QueryFault::Lowering(cause).into()),
    }
}

/// Ordered presentation alternatives use one grant and stop as soon as any branch stops.
pub fn present_alternatives(
    logical: &[crate::query::RowPlan],
    stats: crate::query::PinnedRowStats<'_>,
    ceiling: crate::query::QueryBudget,
    source: &dyn RowSource,
    budget: &mut WorkBudget,
    mut enter: impl FnMut(usize),
) -> Result<(), ReadFailure> {
    for (index, logical) in logical.iter().enumerate() {
        enter(index);
        let plan = lower_presentation(logical, Some(stats), ceiling, budget)?;
        present_rows(&plan, source, budget, |_, _| Ok(RowConsumption::Continue))?;
        if !budget.incomplete().is_empty() {
            return Err(ReadFailure::Incomplete(IncompleteCause::Ledger(
                budget.incomplete(),
            )));
        }
    }
    Ok(())
}

pub fn consume_branch(
    mut cursor: RowCursor<'_, impl RowPull>,
    mut consume: impl FnMut(super::PulledRow, &mut WorkBudget) -> Result<RowConsumption, ReadFailure>,
) -> Result<(), ReadFailure> {
    loop {
        match cursor.next().map_err(ReadFailure::from_fault)? {
            RowStep::Row(row) => {
                if consume(row, cursor.budget)? == RowConsumption::PageFull {
                    return Err(ReadFailure::Incomplete(IncompleteCause::ConsumerPage));
                }
            }
            RowStep::Stopped(stop) => return Err(stop.into()),
            RowStep::Exhausted => return Ok(()),
        }
    }
}

pub fn execute_required_branch<'a>(
    plan: &'a PhysicalRowPlan,
    source: &'a dyn RequiredRowSource,
    domain: &'a ReadDomain,
    retain_bindings: bool,
    budget: &'a mut WorkBudget,
) -> Result<RowCursor<'a, impl RowPull + 'a>, PullError> {
    let mut pending = Scratch::default();
    pending.push(plan, budget)?;
    while let Some(plan) = pending.pop() {
        budget.charge(1)?;
        if matches!(
            plan.operator(),
            RowOperator::TopK { .. } | RowOperator::Rank { .. } | RowOperator::Fuse { .. }
        ) {
            budget.mark_incomplete(IncompleteReason::WindowedSource);
        }
        for input in plan.inputs().iter().rev() {
            pending.push(input, budget)?;
        }
    }
    drop(pending);
    execute_cursor(
        Engine::new(
            plan,
            source,
            Some(RequiredAdmission {
                source,
                domain,
                retain_bindings,
            }),
        ),
        plan,
        budget,
    )
}

fn execute_cursor<'a>(
    engine: Engine<'a>,
    plan: &'a PhysicalRowPlan,
    budget: &'a mut WorkBudget,
) -> Result<RowCursor<'a, impl RowPull + 'a>, PullError> {
    if engine.source.scope() != plan.contract().scope() {
        return Err(QueryFault::ScopeMismatch.into());
    }
    let mut input = None;
    let summary =
        tracing::enabled!(tracing::Level::DEBUG).then(|| ExecutionSummary::new(plan, budget));
    let mut cursor = RowCursor::new(
        move |budget: &mut WorkBudget| {
            if input.is_none() {
                input = Some(engine.open(plan, budget)?);
            }
            input.as_mut().expect("root pull is open").pull(budget)
        },
        budget,
    )?;
    cursor.summary = summary;
    if let Some(plan) = engine.traced_plan {
        cursor.prior_trace = Some(
            cursor
                .budget
                .replace_operator_trace(Some(OperatorTrace::for_plan(plan))),
        );
    }
    Ok(cursor)
}

#[derive(Clone, Copy)]
pub struct Engine<'a> {
    source: &'a dyn RowSource,
    traced_plan: Option<&'a PhysicalRowPlan>,
    required: Option<RequiredAdmission<'a>>,
}

#[derive(Clone, Copy)]
struct RequiredAdmission<'a> {
    source: &'a dyn RequiredRowSource,
    domain: &'a ReadDomain,
    retain_bindings: bool,
}

impl RequiredAdmission<'_> {
    fn validate_version(self, version: VersionedRow) -> Result<(), PullError> {
        if version.scope != self.domain.scope()
            || self
                .domain
                .record()
                .is_none_or(|record| version.recorded_from > record)
        {
            return Err(QueryFault::InvalidVersion.into());
        }
        Ok(())
    }

    fn admit(
        self,
        mut row: super::PulledRow,
        occurrence: crate::query::RelationOccurrence,
        budget: &mut WorkBudget,
    ) -> Result<super::PulledRow, PullError> {
        let validate = |witness: Witness, budget: &mut WorkBudget| {
            budget.charge(1)?;
            if witness.occurrence() != occurrence {
                return Err(QueryFault::SourceContract.into());
            }
            self.validate_version(witness.row())?;
            if let Some(source) = witness.source() {
                self.validate_version(source)?;
            }
            self.source.validate_witness(witness, budget)
        };
        let has_proof = row.proof.handle().is_some();
        match row.row().identity() {
            RowIdentity::Stored(version) => {
                let witness = Witness::stored(occurrence, *version);
                validate(witness, budget)?;
                if !has_proof {
                    let proof = Proof::witness(witness, budget)?;
                    row.proof = std::mem::take(&mut row.proof).then(proof, budget)?;
                }
            }
            RowIdentity::Derived(_) if !has_proof => {
                return Err(QueryFault::SourceContract.into());
            }
            RowIdentity::Derived(_) => {}
        }
        row.proof = row.proof.normalize(budget)?;
        if has_proof {
            row.proof.validate_required(budget, validate)?;
        }
        if self.retain_bindings {
            row.proof = row.proof.bind_occurrence(occurrence, &row.row, budget)?;
        }
        row.row = row.row.with_provenance(row.proof.handle());
        Ok(row)
    }
}

struct AdmittedBinding {
    values: Identity,
    proof: Proof,
}

impl AdmittedBinding {
    fn enroll(
        seen: &mut Table<Self>,
        row: &super::PulledRow,
        budget: &mut WorkBudget,
    ) -> Result<bool, PullError> {
        let mut values = Identity::new(IdentityDomain::Binding, budget)?;
        for value in row.row().values() {
            budget.charge(payload_bytes(value).saturating_add(1))?;
            values.scalar(value, budget)?;
        }
        let coordinates = row.proof.coordinates();
        budget.charge(coordinates.len())?;
        let hash = seen.hash([(values.bytes(), coordinates)]);
        let mut next = seen.head(hash);
        while let Some(index) = seen.next(&mut next, hash, budget)? {
            let candidate = seen.get(index);
            budget.charge(values.bytes().len().min(candidate.values.bytes().len()))?;
            if values.bytes() == candidate.values.bytes() {
                let existing = candidate.proof.coordinates();
                budget.charge(coordinates.len().min(existing.len()))?;
                if coordinates == existing {
                    return Ok(false);
                }
            }
        }
        seen.insert(
            hash,
            Self {
                values,
                proof: row.proof.clone(),
            },
            budget,
        )?;
        Ok(true)
    }
}

pub struct Pull<'a> {
    input: Option<(Box<dyn RowPull + 'a>, FrontierReservation)>,
    stop: Option<QueryStop>,
    operator: Option<NonZeroUsize>,
}

impl<'a> Pull<'a> {
    pub fn new(input: impl RowPull + 'a, budget: &WorkBudget) -> Result<Self, PullError> {
        let memory = budget.reserve(size_of_val(&input))?;
        Ok(Self {
            input: Some((Box::new(input), memory)),
            stop: None,
            operator: None,
        })
    }
}

impl RowPull for Pull<'_> {
    fn pull(&mut self, budget: &mut WorkBudget) -> Result<RowStep, PullError> {
        let Some((input, _)) = &mut self.input else {
            return Ok(self.stop.map_or(RowStep::Exhausted, RowStep::Stopped));
        };
        let measured = self
            .operator
            .map(|position| (position.get() - 1, PullMeasure::start(budget)));
        let step = input.pull(budget);
        if let Some((position, before)) = measured {
            let rows = before.rows - budget.remaining_rows();
            let work = before.work - budget.remaining_work();
            let peak = budget.peak_frontier_bytes();
            if let Some(trace) = budget.operator_trace(position) {
                trace.record(rows, work, peak, before.started.elapsed(), &step);
            }
        }
        match step {
            Ok(row @ RowStep::Row(_)) => Ok(row),
            Ok(RowStep::Exhausted) => {
                self.input = None;
                Ok(RowStep::Exhausted)
            }
            Ok(RowStep::Stopped(stop)) | Err(PullError::Stopped(stop)) => {
                self.input = None;
                self.stop = Some(stop);
                budget.mark_incomplete(IncompleteReason::Stopped(stop));
                Ok(RowStep::Stopped(stop))
            }
            Err(error) => Err(error),
        }
    }
}

fn operator_position(
    root: &PhysicalRowPlan,
    target: &PhysicalRowPlan,
    next: &mut usize,
) -> Option<usize> {
    let position = *next;
    *next += 1;
    if std::ptr::eq(root, target) {
        return Some(position);
    }
    root.inputs()
        .iter()
        .find_map(|input| operator_position(input, target, next))
}

struct PullMeasure {
    started: Instant,
    rows: usize,
    work: usize,
}

impl PullMeasure {
    fn start(budget: &WorkBudget) -> Self {
        Self {
            started: Instant::now(),
            rows: budget.remaining_rows(),
            work: budget.remaining_work(),
        }
    }
}

/// A replayed read keeps its logical plan position and reports inclusive costs.
pub struct OperatorTrace {
    position: usize,
    name: &'static str,
    estimated_work: Option<u64>,
    estimated_frontier: Option<u64>,
    estimated_rows: Option<u64>,
    estimated_visits: Option<u64>,
    estimated_seeks: Option<u64>,
    estimated_fanout: Option<u64>,
    stop: Option<QueryStop>,
    rows: usize,
    work: usize,
    emitted: usize,
    peak: usize,
    elapsed: Duration,
    status: &'static str,
}

impl OperatorTrace {
    fn for_plan(root: &PhysicalRowPlan) -> Box<[Self]> {
        fn enroll(plan: &PhysicalRowPlan, traces: &mut Vec<OperatorTrace>) {
            traces.push(OperatorTrace {
                position: traces.len(),
                name: plan.contract().name(),
                estimated_work: plan.estimated_work(),
                estimated_frontier: plan.estimated_frontier_bytes(),
                estimated_rows: match plan.estimate() {
                    Estimate::Estimated(rows) | Estimate::Exact(rows) => Some(rows),
                    Estimate::Unknown => None,
                },
                estimated_visits: plan.estimated_visits(),
                estimated_seeks: plan.estimated_seeks(),
                estimated_fanout: plan.estimated_fanout(),
                stop: None,
                rows: 0,
                work: 0,
                emitted: 0,
                peak: 0,
                elapsed: Duration::ZERO,
                status: "unvisited",
            });
            for input in plan.inputs() {
                enroll(input, traces);
            }
        }
        let mut traces = Vec::new();
        enroll(root, &mut traces);
        traces.into_boxed_slice()
    }

    fn record(
        &mut self,
        rows: usize,
        work: usize,
        peak: usize,
        elapsed: Duration,
        step: &Result<RowStep, PullError>,
    ) {
        self.elapsed += elapsed;
        self.rows += rows;
        self.work += work;
        self.peak = self.peak.max(peak);
        self.status = match step {
            Ok(RowStep::Row(_)) => {
                self.emitted += 1;
                "consumer_stopped"
            }
            Ok(RowStep::Exhausted) => "exhausted",
            Ok(RowStep::Stopped(stop)) | Err(PullError::Stopped(stop)) => {
                self.stop = Some(*stop);
                "incomplete"
            }
            Err(PullError::Fault(_)) => "fault",
        };
    }
}

impl OperatorTrace {
    pub fn emit(&self) {
        tracing::trace!(
            operator_position = self.position,
            operator = self.name,
            estimated_work = self.estimated_work,
            estimated_frontier_bytes = self.estimated_frontier,
            estimated_rows = self.estimated_rows,
            estimated_visits = self.estimated_visits,
            estimated_seeks = self.estimated_seeks,
            estimated_fanout = self.estimated_fanout,
            stop = self.stop.as_ref().map(tracing::field::display),
            rows_visited = self.rows,
            work = self.work,
            rows_emitted = self.emitted,
            plan_frontier_peak_bytes = self.peak,
            elapsed_us = u64::try_from(self.elapsed.as_micros()).unwrap_or(u64::MAX),
            status = self.status,
            "row operator executed"
        );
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
        let mut fixed = path.prefix().iter().peekable();
        for field in path
            .source()
            .order()
            .iter()
            .take(path.prefix().len() + path.keys().len())
        {
            budget.charge(1)?;
            let var = field.var;
            let scalar = if fixed.peek().is_some_and(|(key, _)| *key == var) {
                ScalarRef::Borrowed(&fixed.next().expect("fixed field").1)
            } else {
                value(var).ok_or(QueryFault::InvalidStrategy)?
            };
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
    fn new(
        plan: &'a PhysicalRowPlan,
        source: &'a dyn RowSource,
        required: Option<RequiredAdmission<'a>>,
    ) -> Self {
        Self {
            source,
            traced_plan: tracing::enabled!(tracing::Level::TRACE).then_some(plan),
            required,
        }
    }

    pub fn is_required(self) -> bool {
        self.required.is_some()
    }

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
        let mut input = self.open_operator(plan, probe, budget)?;
        if self.source.observes(plan) {
            input = Pull::new(
                move |budget: &mut WorkBudget| {
                    let step = input.pull(budget)?;
                    if let RowStep::Row(row) = &step {
                        self.source.observe(plan.operator(), row, budget)?;
                    }
                    Ok(step)
                },
                budget,
            )?;
        }
        input.operator = self.traced_plan.and_then(|root| {
            operator_position(root, plan, &mut 0)
                .and_then(|position| NonZeroUsize::new(position + 1))
        });
        Ok(input)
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
                    RowOperator::UnionAll => self.union(plan, budget),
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
                                let proof = if !self.is_required()
                                    && projection.evidence == EvidenceProjection::None
                                {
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
                                match &projection.evidence {
                                    EvidenceProjection::Occurrences(occurrences) => {
                                        let memory =
                                            budget.reserve(size_of_val(occurrences.as_ref()))?;
                                        projected.selected = Some((occurrences.clone(), memory));
                                    }
                                    EvidenceProjection::None if self.is_required() => {
                                        projected.selected =
                                            Some((Box::new([]), budget.reserve(0)?));
                                    }
                                    _ => {}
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

    fn union(
        self,
        plan: &'a PhysicalRowPlan,
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        let mut inputs = plan.inputs().iter();
        let mut active = None;
        Pull::new(
            move |budget: &mut WorkBudget| loop {
                if active.is_none() {
                    let Some(plan) = inputs.next() else {
                        return Ok(RowStep::Exhausted);
                    };
                    active = Some(self.open(plan, budget)?);
                }
                match active.as_mut().expect("union input is open").pull(budget)? {
                    RowStep::Exhausted => active = None,
                    step => return Ok(step),
                }
            },
            budget,
        )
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
                logical_constraint: constraint,
                lookup: probe.as_ref().map(|probe| &*probe.bindings),
                estimate: plan.estimate(),
            },
            budget,
        )?;
        let memory = budget.reserve(size_of_val(&*input))?;
        let mut admitted = self.required.map(|_| Table::default());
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
                    let mut row = row;
                    if let (Some(required), Some(seen)) = (self.required, &mut admitted) {
                        let [occurrence] = contract.occurrences() else {
                            return Err(QueryFault::SourceContract.into());
                        };
                        row = required.admit(row, *occurrence, budget)?;
                        if !AdmittedBinding::enroll(seen, &row, budget)? {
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
