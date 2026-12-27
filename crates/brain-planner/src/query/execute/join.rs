use std::cmp::Ordering;

use crate::query::{InputSide, JoinAccess, JoinKey, JoinKind, RowLookup, RowStrategy};

use super::identity::{self, Identity, IdentityDomain};
use super::order::scalar_order;
use super::runner::{payload_bytes, test, value, Engine, Pull, ScalarRef};
use super::scratch::{Scratch, Table};
use super::{
    Expr, PhysicalRow, PhysicalRowPlan, ProjectedRow, PullError, PulledRow, QueryFault, RowPull,
    RowStep, Scalar, Var, WorkBudget,
};

pub fn open<'a>(
    engine: Engine<'a>,
    plan: &'a PhysicalRowPlan,
    kind: JoinKind,
    keys: &'a [JoinKey],
    residual: Option<&'a Expr>,
    budget: &mut WorkBudget,
) -> Result<Pull<'a>, PullError> {
    let join = Join {
        plan,
        kind,
        keys,
        residual,
        required: engine.is_required(),
    };
    match plan.strategy() {
        RowStrategy::Direct => join.nested(engine, InputSide::Left, None, budget),
        RowStrategy::Join(JoinAccess::NestedLoop { outer }) => {
            join.nested(engine, *outer, None, budget)
        }
        RowStrategy::Join(JoinAccess::Indexed { outer, lookup }) => {
            join.nested(engine, *outer, Some(lookup), budget)
        }
        RowStrategy::Join(JoinAccess::Hash { build }) => join.hash(engine, *build, budget),
        RowStrategy::Join(JoinAccess::Merge) => join.merge(engine, budget),
        _ => Err(QueryFault::InvalidStrategy.into()),
    }
}

#[derive(Clone, Copy)]
struct Join<'a> {
    plan: &'a PhysicalRowPlan,
    kind: JoinKind,
    keys: &'a [JoinKey],
    residual: Option<&'a Expr>,
    required: bool,
}

fn opposite(side: InputSide) -> InputSide {
    match side {
        InputSide::Left => InputSide::Right,
        InputSide::Right => InputSide::Left,
    }
}

fn var(key: JoinKey, side: InputSide) -> Var {
    match side {
        InputSide::Left => key.left,
        InputSide::Right => key.right,
    }
}

fn key_value(row: &PhysicalRow, var: Var) -> Result<&Scalar, PullError> {
    let key = value(row, var)?;
    key.require_derived()?;
    Ok(key)
}

fn charge_comparison(
    left: &Scalar,
    right: &Scalar,
    budget: &mut WorkBudget,
) -> Result<(), PullError> {
    budget.charge(
        payload_bytes(left)
            .min(payload_bytes(right))
            .saturating_add(1),
    )?;
    Ok(())
}

impl<'a> Join<'a> {
    fn input(self, side: InputSide) -> &'a PhysicalRowPlan {
        &self.plan.inputs()[match side {
            InputSide::Left => 0,
            InputSide::Right => 1,
        }]
    }

    fn matches(
        self,
        left: &PulledRow,
        right: &PulledRow,
        budget: &mut WorkBudget,
    ) -> Result<bool, PullError> {
        budget.charge(1)?;
        for key in self.keys {
            let left = key_value(left.row(), key.left)?;
            let right = key_value(right.row(), key.right)?;
            charge_comparison(left, right, budget)?;
            if left.is_null() || left != right {
                return Ok(false);
            }
        }
        match self.residual {
            Some(residual) => test(
                residual,
                |var| left.row().value(var).or_else(|| right.row().value(var)),
                budget,
            ),
            None => Ok(true),
        }
    }

    fn output(
        self,
        left: &PulledRow,
        right: &PulledRow,
        budget: &mut WorkBudget,
    ) -> Result<PulledRow, PullError> {
        let binding = |var| left.row().value(var).or_else(|| right.row().value(var));
        let proof = left.proof.clone().then(right.proof.clone(), budget)?;
        let mut output = ProjectedRow::new(self.plan.contract(), budget)?.with_proof(proof);
        for field in self.plan.contract().shape().fields() {
            budget.charge(1)?;
            output.push(binding(field.var()).ok_or(QueryFault::SourceContract)?)?;
        }
        let output = match self.kind {
            JoinKind::Semi => output.copy_identity(left.row().identity())?,
            JoinKind::Inner => {
                let mut id = Identity::new(IdentityDomain::Join, budget)?;
                id.row(left.row().identity(), budget)?;
                id.row(right.row().identity(), budget)?;
                output.derived(&id)?
            }
        };
        Ok(output)
    }

    fn pair(
        self,
        side: InputSide,
        outer: &PulledRow,
        inner: &PulledRow,
        budget: &mut WorkBudget,
    ) -> Result<Option<PulledRow>, PullError> {
        let (left, right) = match side {
            InputSide::Left => (outer, inner),
            InputSide::Right => (inner, outer),
        };
        if self.matches(left, right, budget)? {
            Ok(Some(self.output(left, right, budget)?))
        } else {
            Ok(None)
        }
    }

    fn prefers(
        self,
        left: &PulledRow,
        candidate: &PulledRow,
        previous: Option<&PulledRow>,
        budget: &mut WorkBudget,
    ) -> Result<bool, PullError> {
        budget.charge(1)?;
        if let Some(previous) = previous {
            let order = identity::compare(candidate.row().identity(), previous.row().identity());
            let order = if self.required && order == Ordering::Equal {
                candidate.proof.compare_required(&previous.proof, budget)?
            } else {
                order
            };
            if order != Ordering::Less {
                return Ok(false);
            }
        }
        self.matches(left, candidate, budget)
    }

    fn valid_key(
        self,
        row: &PhysicalRow,
        side: InputSide,
        budget: &mut WorkBudget,
    ) -> Result<bool, PullError> {
        for &key in self.keys {
            budget.charge(1)?;
            if key_value(row, var(key, side))?.is_null() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    fn nested(
        self,
        engine: Engine<'a>,
        side: InputSide,
        lookup: Option<&'a RowLookup>,
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        if self.kind == JoinKind::Semi && side != InputSide::Left {
            return Err(QueryFault::InvalidStrategy.into());
        }
        let mut outer = engine.open(self.input(side), budget)?;
        let inner = self.input(opposite(side));
        let mut probe = None;
        let mut checked_inner = false;
        Pull::new(
            move |budget: &mut WorkBudget| loop {
                if probe.is_none() {
                    let step = outer.pull(budget)?;
                    let RowStep::Row(row) = step else {
                        if matches!(step, RowStep::Exhausted)
                            && engine.is_required()
                            && !checked_inner
                        {
                            return drain(&mut engine.open(inner, budget)?, budget);
                        }
                        return Ok(step);
                    };
                    if !self.valid_key(row.row(), side, budget)? {
                        continue;
                    }
                    let cursor = if let Some(lookup) = lookup {
                        budget.charge(lookup.keys().len().saturating_mul(self.keys.len()))?;
                        engine.lookup(
                            inner,
                            lookup,
                            |inner_var| {
                                self.keys
                                    .iter()
                                    .find(|&&key| var(key, opposite(side)) == inner_var)
                                    .and_then(|&key| row.row().value(var(key, side)))
                                    .map(ScalarRef::Borrowed)
                            },
                            budget,
                        )?
                    } else {
                        engine.open(inner, budget)?
                    };
                    checked_inner = true;
                    probe = Some((row, cursor, None));
                }
                let (row, cursor, best) = probe.as_mut().expect("join probe is open");
                match cursor.pull(budget)? {
                    RowStep::Row(candidate) => {
                        if self.kind == JoinKind::Semi {
                            if self.prefers(row, &candidate, best.as_ref(), budget)? {
                                *best = Some(candidate);
                            }
                        } else if let Some(result) = self.pair(side, row, &candidate, budget)? {
                            return Ok(RowStep::Row(result));
                        }
                    }
                    RowStep::Exhausted => {
                        let result = best
                            .as_ref()
                            .map(|right| self.output(row, right, budget))
                            .transpose()?;
                        probe = None;
                        if let Some(result) = result {
                            return Ok(RowStep::Row(result));
                        }
                    }
                    step @ RowStep::Stopped(_) => return Ok(step),
                }
            },
            budget,
        )
    }

    fn hash(
        self,
        engine: Engine<'a>,
        build_side: InputSide,
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        let side = opposite(build_side);
        if self.kind == JoinKind::Semi && side != InputSide::Left {
            return Err(QueryFault::InvalidStrategy.into());
        }
        let mut outer = engine.open(self.input(side), budget)?;
        let mut build = Some(engine.open(self.input(build_side), budget)?);
        let mut table = Table::<PulledRow>::default();
        let mut probe = None;
        Pull::new(
            move |budget: &mut WorkBudget| {
                if let Some(mut inner) = build.take() {
                    loop {
                        match inner.pull(budget)? {
                            RowStep::Row(row) => {
                                if self.valid_key(row.row(), build_side, budget)? {
                                    let hash =
                                        self.hash_key(&table, row.row(), build_side, budget)?;
                                    table.insert(hash, row, budget)?;
                                }
                            }
                            RowStep::Exhausted => break,
                            step @ RowStep::Stopped(_) => return Ok(step),
                        }
                    }
                }
                if table.is_empty() {
                    return if engine.is_required() {
                        drain(&mut outer, budget)
                    } else {
                        Ok(RowStep::Exhausted)
                    };
                }
                loop {
                    if probe.is_none() {
                        let step = outer.pull(budget)?;
                        let RowStep::Row(row) = step else {
                            return Ok(step);
                        };
                        if !self.valid_key(row.row(), side, budget)? {
                            continue;
                        }
                        let hash = self.hash_key(&table, row.row(), side, budget)?;
                        probe = Some((row, hash, table.head(hash)));
                    }
                    let (row, hash, next) = probe.as_mut().expect("hash probe is open");
                    let mut best = None;
                    while let Some(index) = table.next(next, *hash, budget)? {
                        let candidate = table.get(index);
                        if self.kind == JoinKind::Semi {
                            if self.prefers(row, candidate, best, budget)? {
                                best = Some(candidate);
                            }
                        } else if let Some(result) = self.pair(side, row, candidate, budget)? {
                            return Ok(RowStep::Row(result));
                        }
                    }
                    let result = best
                        .map(|right| self.output(row, right, budget))
                        .transpose()?;
                    probe = None;
                    if let Some(result) = result {
                        return Ok(RowStep::Row(result));
                    }
                }
            },
            budget,
        )
    }

    fn hash_key(
        self,
        table: &Table<PulledRow>,
        row: &PhysicalRow,
        side: InputSide,
        budget: &mut WorkBudget,
    ) -> Result<u64, PullError> {
        for &key in self.keys {
            let value = key_value(row, var(key, side))?;
            budget.charge(payload_bytes(value).saturating_add(1))?;
        }
        Ok(table.hash(self.keys.iter().map(|&key| row.value(var(key, side)))))
    }

    fn merge_keys(
        self,
        left: &PhysicalRow,
        right: &PhysicalRow,
        left_side: InputSide,
        budget: &mut WorkBudget,
    ) -> Result<Ordering, PullError> {
        let left_order = self.input(left_side).contract().order();
        let right_order = self.input(InputSide::Right).contract().order();
        for (&left_key, &right_key) in left_order.iter().zip(right_order).take(self.keys.len()) {
            let left = key_value(left, left_key.var)?;
            let right = key_value(right, right_key.var)?;
            charge_comparison(left, right, budget)?;
            let order = scalar_order(left, right, left_key)?;
            if order != Ordering::Equal {
                return Ok(order);
            }
        }
        Ok(Ordering::Equal)
    }

    fn merge(self, engine: Engine<'a>, budget: &mut WorkBudget) -> Result<Pull<'a>, PullError> {
        let mut left = engine.open(self.input(InputSide::Left), budget)?;
        let mut right = engine.open(self.input(InputSide::Right), budget)?;
        let mut current: Option<PulledRow> = None;
        let mut lookahead: Option<PulledRow> = None;
        let mut right_done = false;
        let mut run = Scratch::<PulledRow>::default();
        let mut position = 0;
        Pull::new(
            move |budget: &mut WorkBudget| loop {
                if current.is_none() {
                    let step = left.pull(budget)?;
                    let RowStep::Row(row) = step else {
                        if matches!(step, RowStep::Exhausted) && engine.is_required() && !right_done
                        {
                            return drain(&mut right, budget);
                        }
                        return Ok(step);
                    };
                    if !self.valid_key(row.row(), InputSide::Left, budget)? {
                        continue;
                    }
                    current = Some(row);
                    position = 0;
                }
                let row = current.as_ref().expect("merge probe is open");
                if let Some(first) = run.first() {
                    if self.merge_keys(row.row(), first.row(), InputSide::Left, budget)?
                        == Ordering::Equal
                    {
                        let mut best = None;
                        while let Some(candidate) = run.get(position) {
                            position += 1;
                            if self.kind == JoinKind::Semi {
                                if self.prefers(row, candidate, best, budget)? {
                                    best = Some(candidate);
                                }
                            } else if let Some(result) =
                                self.pair(InputSide::Left, row, candidate, budget)?
                            {
                                return Ok(RowStep::Row(result));
                            }
                        }
                        let result = best
                            .map(|right| self.output(row, right, budget))
                            .transpose()?;
                        current = None;
                        if let Some(result) = result {
                            return Ok(RowStep::Row(result));
                        }
                        continue;
                    }
                    run.clear();
                }
                if lookahead.is_none() && !right_done {
                    match right.pull(budget)? {
                        RowStep::Row(row) => lookahead = Some(row),
                        RowStep::Exhausted => right_done = true,
                        step @ RowStep::Stopped(_) => return Ok(step),
                    }
                }
                let Some(candidate) = lookahead.as_ref() else {
                    return if engine.is_required() {
                        drain(&mut left, budget)
                    } else {
                        Ok(RowStep::Exhausted)
                    };
                };
                match self.merge_keys(row.row(), candidate.row(), InputSide::Left, budget)? {
                    Ordering::Less => current = None,
                    Ordering::Greater => lookahead = None,
                    Ordering::Equal => {
                        run.push(lookahead.take().expect("matched right row"), budget)?;
                        loop {
                            match right.pull(budget)? {
                                RowStep::Row(next) => {
                                    if self.merge_keys(
                                        run[0].row(),
                                        next.row(),
                                        InputSide::Right,
                                        budget,
                                    )? == Ordering::Equal
                                    {
                                        run.push(next, budget)?;
                                    } else {
                                        lookahead = Some(next);
                                        break;
                                    }
                                }
                                RowStep::Exhausted => {
                                    right_done = true;
                                    break;
                                }
                                step @ RowStep::Stopped(_) => return Ok(step),
                            }
                        }
                    }
                }
            },
            budget,
        )
    }
}

fn drain(input: &mut Pull<'_>, budget: &mut WorkBudget) -> Result<RowStep, PullError> {
    loop {
        match input.pull(budget)? {
            RowStep::Row(_) => {}
            terminal => return Ok(terminal),
        }
    }
}
