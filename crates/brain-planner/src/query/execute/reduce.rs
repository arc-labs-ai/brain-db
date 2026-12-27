use std::cmp::Ordering;

use crate::query::{groups_are_contiguous, AggregateExpr};

use super::identity::{Identity, IdentityDomain};
use super::provenance::{Contribution, Proof, Samples};
use super::runner::{payload_bytes, value, Engine, Pull};
use super::scratch::{Scratch, Table};
use super::{
    order, FrontierReservation, PhysicalRow, PhysicalRowPlan, ProjectedRow, PullError, PulledRow,
    QueryFault, RowContract, RowPull, RowStep, Scalar, Var, WorkBudget,
};

pub fn distinct<'a>(
    engine: Engine<'a>,
    plan: &'a PhysicalRowPlan,
    keys: &'a [Var],
    budget: &mut WorkBudget,
) -> Result<Pull<'a>, PullError> {
    let source = &plan.inputs()[0];
    let input = engine.open(source, budget)?;
    let reduction = Reduction::Distinct(keys);
    if groups_are_contiguous(source.contract().order(), keys) {
        return reduction.sorted(input, plan.contract(), engine.is_required(), budget);
    }
    let reduced = reduction.hash(input, plan.contract(), engine.is_required(), budget)?;
    if plan.contract().order().is_empty() {
        Ok(reduced)
    } else {
        order::sort(
            reduced,
            plan.contract().order(),
            None,
            engine.is_required(),
            budget,
        )
    }
}

pub fn aggregate<'a>(
    engine: Engine<'a>,
    plan: &'a PhysicalRowPlan,
    group: &'a [Var],
    values: &'a [(Var, AggregateExpr)],
    budget: &mut WorkBudget,
) -> Result<Pull<'a>, PullError> {
    let source = &plan.inputs()[0];
    let input = engine.open(source, budget)?;
    let reduction = Reduction::Aggregate { group, values };
    if groups_are_contiguous(source.contract().order(), group) {
        reduction.sorted(input, plan.contract(), engine.is_required(), budget)
    } else {
        reduction.hash(input, plan.contract(), engine.is_required(), budget)
    }
}

#[derive(Clone, Copy)]
enum Reduction<'a> {
    Distinct(&'a [Var]),
    Aggregate {
        group: &'a [Var],
        values: &'a [(Var, AggregateExpr)],
    },
}

impl<'a> Reduction<'a> {
    fn keys(self) -> &'a [Var] {
        match self {
            Self::Distinct(keys) | Self::Aggregate { group: keys, .. } => keys,
        }
    }

    fn expressions(self) -> &'a [(Var, AggregateExpr)] {
        match self {
            Self::Distinct(_) => &[],
            Self::Aggregate { values, .. } => values,
        }
    }

    fn hash_key(
        self,
        table: &Table<Group>,
        row: Option<&PhysicalRow>,
        budget: &mut WorkBudget,
    ) -> Result<u64, PullError> {
        let vars = self.keys();
        budget.charge(vars.len())?;
        Ok(table.hash(vars.iter().map(|&var| row.and_then(|row| row.value(var)))))
    }

    fn hash(
        self,
        mut input: Pull<'a>,
        contract: &'a RowContract,
        required: bool,
        budget: &WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        let mut table = Table::default();
        let mut output = None;
        Pull::new(
            move |budget: &mut WorkBudget| {
                if output.is_none() {
                    loop {
                        let row = match input.pull(budget)? {
                            RowStep::Row(row) => row,
                            RowStep::Exhausted => break,
                            step @ RowStep::Stopped(_) => return Ok(step),
                        };
                        budget.charge(1)?;
                        let hash = self.hash_key(&table, Some(row.row()), budget)?;
                        let mut next = table.head(hash);
                        let mut found = None;
                        while let Some(index) = table.next(&mut next, hash, budget)? {
                            if table.get(index).matches(self.keys(), row.row(), budget)? {
                                found = Some(index);
                                break;
                            }
                        }
                        let index = if let Some(index) = found {
                            index
                        } else {
                            let group = Group::new(self, Some(row.row()), required, budget)?;
                            table.insert(hash, group, budget)?
                        };
                        table.get_mut(index).add(self, row, budget)?;
                    }
                    if matches!(self, Self::Aggregate { .. }) {
                        if !budget.incomplete().is_empty() {
                            return Ok(RowStep::Exhausted);
                        }
                        if self.keys().is_empty() && table.is_empty() {
                            let hash = self.hash_key(&table, None, budget)?;
                            table.insert(
                                hash,
                                Group::new(self, None, required, budget)?,
                                budget,
                            )?;
                        }
                    }
                    output = Some(table.drain());
                }
                match output.as_mut().and_then(Iterator::next) {
                    Some(group) => group.finish(self, contract, budget),
                    None => Ok(RowStep::Exhausted),
                }
            },
            budget,
        )
    }

    fn sorted(
        self,
        mut input: Pull<'a>,
        contract: &'a RowContract,
        required: bool,
        budget: &WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        let mut current: Option<Group> = None;
        let mut done = false;
        Pull::new(
            move |budget: &mut WorkBudget| loop {
                if done {
                    return Ok(RowStep::Exhausted);
                }
                let row = match input.pull(budget)? {
                    RowStep::Row(row) => row,
                    RowStep::Exhausted => {
                        done = true;
                        if matches!(self, Self::Aggregate { .. }) {
                            if !budget.incomplete().is_empty() {
                                return Ok(RowStep::Exhausted);
                            }
                            if current.is_none() && self.keys().is_empty() {
                                current = Some(Group::new(self, None, required, budget)?);
                            }
                        }
                        return match current.take() {
                            Some(group) => group.finish(self, contract, budget),
                            None => Ok(RowStep::Exhausted),
                        };
                    }
                    step @ RowStep::Stopped(_) => return Ok(step),
                };
                budget.charge(1)?;
                if let Some(group) = &mut current {
                    if group.matches(self.keys(), row.row(), budget)? {
                        group.add(self, row, budget)?;
                        continue;
                    }
                }
                let mut group = Group::new(self, Some(row.row()), required, budget)?;
                group.add(self, row, budget)?;
                if let Some(completed) = current.replace(group) {
                    return completed.finish(self, contract, budget);
                }
            },
            budget,
        )
    }
}

struct Group {
    key: Scratch<Scalar>,
    _key_payload: FrontierReservation,
    values: Scratch<Accumulator>,
    evidence: GroupProof,
}

enum GroupProof {
    Required(Scratch<Contribution>),
    Display(Samples),
}

impl GroupProof {
    fn new(required: bool, budget: &WorkBudget) -> Result<Self, PullError> {
        if required {
            Ok(Self::Required(Scratch::default()))
        } else {
            Ok(Self::Display(Samples::new(budget)?))
        }
    }

    fn add(&mut self, row: PulledRow, budget: &mut WorkBudget) -> Result<(), PullError> {
        match self {
            Self::Required(groups) => {
                budget.charge(1)?;
                groups.push(Contribution::new(row), budget)?;
            }
            Self::Display(samples) => samples.add(&row.proof, budget),
        }
        Ok(())
    }

    fn finish(self, grouped: bool, budget: &mut WorkBudget) -> Result<Proof, PullError> {
        Ok(match self {
            Self::Required(groups) => Proof::ordered_groups(groups, budget)?,
            Self::Display(samples) => samples.finish(grouped, budget)?,
        })
    }
}

enum Accumulator {
    Count(u64),
    Extreme(Option<TrackedValue>),
}

struct TrackedValue {
    value: Scalar,
    _memory: FrontierReservation,
}

impl Group {
    fn new(
        reduction: Reduction<'_>,
        row: Option<&PhysicalRow>,
        required: bool,
        budget: &mut WorkBudget,
    ) -> Result<Self, PullError> {
        let mut key = Scratch::default();
        let mut payload = budget.reserve(0)?;
        key.ensure(reduction.keys().len(), budget)?;
        for &var in reduction.keys() {
            budget.charge(1)?;
            let scalar = value(row.ok_or(QueryFault::SourceContract)?, var)?;
            scalar.require_derived()?;
            payload.grow(payload_bytes(scalar))?;
            key.push(scalar.clone(), budget)?;
        }
        let mut values = Scratch::default();
        values.ensure(reduction.expressions().len(), budget)?;
        for &(_, expr) in reduction.expressions() {
            budget.charge(1)?;
            values.push(
                match expr {
                    AggregateExpr::Count { .. } => Accumulator::Count(0),
                    AggregateExpr::Min(_) | AggregateExpr::Max(_) => Accumulator::Extreme(None),
                },
                budget,
            )?;
        }
        Ok(Self {
            key,
            _key_payload: payload,
            values,
            evidence: GroupProof::new(required, budget)?,
        })
    }

    fn matches(
        &self,
        keys: &[Var],
        row: &PhysicalRow,
        budget: &mut WorkBudget,
    ) -> Result<bool, PullError> {
        for (&var, expected) in keys.iter().zip(self.key.iter()) {
            budget.charge(1)?;
            let actual = value(row, var)?;
            actual.require_derived()?;
            if actual != expected {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn add(
        &mut self,
        reduction: Reduction<'_>,
        row: PulledRow,
        budget: &mut WorkBudget,
    ) -> Result<(), PullError> {
        for (&(_, expr), accumulator) in reduction.expressions().iter().zip(self.values.iter_mut())
        {
            budget.charge(1)?;
            match (expr, accumulator) {
                (AggregateExpr::Count { value: var }, Accumulator::Count(count)) => {
                    let member = var.map(|var| value(row.row(), var)).transpose()?;
                    if let Some(member) = member {
                        member.require_derived()?;
                    }
                    if member.is_none_or(|scalar| !scalar.is_null()) {
                        *count = count.checked_add(1).ok_or(QueryFault::CountOverflow)?;
                    }
                }
                (
                    AggregateExpr::Min(var) | AggregateExpr::Max(var),
                    Accumulator::Extreme(current),
                ) => {
                    let candidate = value(row.row(), var)?;
                    candidate.require_derived()?;
                    if candidate.is_null() {
                        continue;
                    }
                    let direction = if matches!(expr, AggregateExpr::Min(_)) {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    };
                    let replace = if let Some(current) = current {
                        candidate.compare(&current.value)? == Some(direction)
                    } else {
                        true
                    };
                    if replace {
                        let memory = budget.reserve(payload_bytes(candidate))?;
                        *current = Some(TrackedValue {
                            value: candidate.clone(),
                            _memory: memory,
                        });
                    }
                }
                _ => return Err(QueryFault::InvalidStrategy.into()),
            }
        }
        self.evidence.add(row, budget)?;
        Ok(())
    }

    fn finish(
        self,
        reduction: Reduction<'_>,
        contract: &RowContract,
        budget: &mut WorkBudget,
    ) -> Result<RowStep, PullError> {
        let proof = self
            .evidence
            .finish(matches!(reduction, Reduction::Aggregate { .. }), budget)?;
        let mut projected = ProjectedRow::new(contract, budget)?.with_proof(proof);
        let domain = match reduction {
            Reduction::Distinct(_) => IdentityDomain::Distinct,
            Reduction::Aggregate { .. } => IdentityDomain::Aggregate,
        };
        let mut id = Identity::new(domain, budget)?;
        for value in self.key.iter() {
            budget.charge(1)?;
            id.scalar(value, budget)?;
        }
        for field in contract.shape().fields() {
            budget.charge(1)?;
            let var = field.var();
            if let Some(index) = reduction.keys().iter().position(|&key| key == var) {
                projected.push(&self.key[index])?;
            } else {
                let index = reduction
                    .expressions()
                    .iter()
                    .position(|&(output, _)| output == var)
                    .ok_or(QueryFault::InvalidStrategy)?;
                match &self.values[index] {
                    Accumulator::Count(count) => projected.push(&Scalar::Unsigned(*count))?,
                    Accumulator::Extreme(Some(current)) => projected.push(&current.value)?,
                    Accumulator::Extreme(None) => {
                        projected.push(&Scalar::Null(field.scalar_type()))?
                    }
                }
            }
        }
        Ok(RowStep::Row(projected.derived(&id)?))
    }
}
