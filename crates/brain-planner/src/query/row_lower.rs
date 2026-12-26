//! Physical choices for the scoped row algebra.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;
use std::ops::RangeInclusive;
use std::time::Instant;

use super::super::stats::Cardinality;
use super::super::{
    compatible_join_order, Direction, Estimate, Expansion, ExpansionAccess, InputSide, JoinAccess,
    JoinKey, JoinKind, OperatorBudget, PhysicalRow, PhysicalRowPlan, PinnedRowStats, QueryBudget,
    QueryScope, ReadSource, RowAccess, RowContract, RowLookup, RowOperator, RowPlan, RowPlanError,
    RowStrategy, Scalar, ScalarType, SeekConditions, SeekConstraint, Var, Witness,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RowLoweringError {
    #[error(transparent)]
    Plan(#[from] RowPlanError),
    #[error("query deadline elapsed during row planning")]
    Deadline,
}

pub fn lower(
    logical: &RowPlan,
    stats: Option<PinnedRowStats<'_>>,
    budget: QueryBudget,
    deadline: Instant,
) -> Result<PhysicalRowPlan, RowLoweringError> {
    if stats.is_some_and(|stats| stats.scope() != logical.contract().scope()) {
        return Err(RowPlanError::ScopeMismatch.into());
    }
    let ceiling = budget.ceiling();
    let mut planner = Planner {
        stats,
        ceiling,
        remaining: ceiling.candidates(),
        deadline,
    };
    let planned = planner.lower(logical, &SeekConditions::default())?;
    planner.check_deadline()?;
    Ok(planned.plan)
}

struct Planner<'a> {
    stats: Option<PinnedRowStats<'a>>,
    ceiling: OperatorBudget,
    remaining: u64,
    deadline: Instant,
}

#[derive(Clone, Copy, Default)]
struct Cost {
    visits: Option<u64>,
    work: Option<u64>,
    bytes: Option<u64>,
    fanout: Option<u64>,
}

impl Cost {
    fn streaming(visits: Option<u64>, work: Option<u64>) -> Self {
        Self {
            visits,
            work,
            bytes: Some(0),
            fanout: Some(0),
        }
    }

    fn plus(self, rhs: Self) -> Self {
        Self {
            visits: sum(self.visits, rhs.visits),
            work: sum(self.work, rhs.work),
            bytes: sum(self.bytes, rhs.bytes),
            fanout: sum(self.fanout, rhs.fanout),
        }
    }

    fn repeat(self, count: Option<u64>) -> Self {
        Self {
            visits: product(self.visits, count),
            work: product(self.work, count),
            bytes: self.bytes,
            fanout: product(self.fanout, count),
        }
    }

    fn score(self, ceiling: OperatorBudget) -> impl Ord + Copy {
        let over = |estimate: Option<u64>, cap: u64| {
            // Unknown work carries risk; a known overrun takes precedence.
            estimate.map_or(1, |amount| if amount > cap { 2 } else { 0 })
        };
        let known_first = |value: Option<u64>| (value.is_none(), value.unwrap_or_default());
        (
            over(self.visits, ceiling.rows())
                + over(self.work, ceiling.candidates())
                + over(self.bytes, ceiling.bytes())
                + over(self.fanout, ceiling.fanout()),
            known_first(self.work),
            known_first(self.visits),
            known_first(self.bytes),
        )
    }
}

fn sum(left: Option<u64>, right: Option<u64>) -> Option<u64> {
    left.zip(right)
        .map(|(left, right)| left.saturating_add(right))
}

fn product(left: Option<u64>, right: Option<u64>) -> Option<u64> {
    left.zip(right)
        .map(|(left, right)| left.saturating_mul(right))
}

struct PlanChoice {
    strategy: RowStrategy,
    rows: Cardinality,
    cost: Cost,
    exact_empty: bool,
}

impl PlanChoice {
    fn new(strategy: RowStrategy, rows: Cardinality, cost: Cost) -> Self {
        Self {
            strategy,
            rows,
            cost,
            exact_empty: false,
        }
    }

    fn consider(&mut self, other: Self, ceiling: OperatorBudget) {
        if other.cost.score(ceiling) < self.cost.score(ceiling) {
            *self = other;
        }
    }
}

struct Planned {
    plan: PhysicalRowPlan,
    rows: Cardinality,
    cost: Cost,
}

impl Planner<'_> {
    fn check_deadline(&self) -> Result<(), RowLoweringError> {
        if Instant::now() >= self.deadline {
            return Err(RowLoweringError::Deadline);
        }
        Ok(())
    }

    fn alternative(&mut self) -> Result<bool, RowLoweringError> {
        self.check_deadline()?;
        let Some(remaining) = self.remaining.checked_sub(1) else {
            return Ok(false);
        };
        self.remaining = remaining;
        Ok(true)
    }

    fn lower(
        &mut self,
        logical: &RowPlan,
        hints: &SeekConditions<'_>,
    ) -> Result<Planned, RowLoweringError> {
        self.check_deadline()?;
        if !matches!(logical.operator(), RowOperator::Filter(_)) {
            return self.node(logical, hints);
        }
        let mut local = hints.clone();
        let mut input = logical;
        let mut filters = Vec::new();
        while let RowOperator::Filter(predicate) = input.operator() {
            self.check_deadline()?;
            local.require(predicate);
            filters.push(input);
            input = &input.inputs()[0];
        }
        let mut planned = self.node(input, &local)?;
        for parent in filters.into_iter().rev() {
            let choice = unary_choice(parent.operator(), &planned);
            planned = self.finish(parent, vec![planned], choice)?;
        }
        Ok(planned)
    }

    fn node(
        &mut self,
        logical: &RowPlan,
        hints: &SeekConditions<'_>,
    ) -> Result<Planned, RowLoweringError> {
        if let Some(planned) = self.join_region(logical)? {
            return Ok(planned);
        }
        let children = logical
            .inputs()
            .iter()
            .map(|input| self.lower(input, &SeekConditions::default()))
            .collect::<Result<Vec<_>, _>>()?;
        let choice = match (logical.operator(), children.as_slice()) {
            (RowOperator::Scan(source), []) => self.access(source, None, hints)?,
            (RowOperator::Seek { source, constraint }, []) => {
                self.access(source, Some(constraint), hints)?
            }
            (RowOperator::Join { kind, keys, .. }, [left, right]) => self.join(
                *kind,
                keys,
                [left, right],
                [Some(&logical.inputs()[0]), Some(&logical.inputs()[1])],
            )?,
            (RowOperator::Expand(expansion), [seed, relation]) => {
                self.expand(*expansion, seed, relation, &logical.inputs()[1], hints)?
            }
            (operator, [input]) => unary_choice(operator, input),
            (
                RowOperator::Fuse {
                    candidate_limit, ..
                },
                _,
            ) => {
                let rows = children
                    .iter()
                    .map(|input| input.rows)
                    .fold(Cardinality::bounded(0, 0), Cardinality::plus);
                let retained = rows.cap(candidate_limit.get() as u64);
                let bytes = row_storage(logical.contract(), retained.upper());
                let work = product(rows.expected(), retained.upper().map(comparisons_per_row));
                let cost = children.iter().map(|child| child.cost).fold(
                    Cost {
                        bytes,
                        ..Cost::streaming(Some(0), work)
                    },
                    Cost::plus,
                );
                PlanChoice::new(RowStrategy::Direct, retained, cost)
            }
            _ => {
                let cost = children
                    .iter()
                    .map(|child| child.cost)
                    .fold(Cost::streaming(Some(0), Some(0)), Cost::plus);
                PlanChoice::new(RowStrategy::Direct, Cardinality::default(), cost)
            }
        };
        self.finish(logical, children, choice)
    }

    fn finish(
        &self,
        logical: &RowPlan,
        children: Vec<Planned>,
        choice: PlanChoice,
    ) -> Result<Planned, RowLoweringError> {
        self.assemble(
            logical.contract().scope(),
            logical.operator().clone(),
            children,
            choice,
        )
    }

    fn assemble(
        &self,
        scope: QueryScope,
        operator: RowOperator,
        children: Vec<Planned>,
        choice: PlanChoice,
    ) -> Result<Planned, RowLoweringError> {
        let estimate = if choice.exact_empty {
            Estimate::Exact(0)
        } else {
            choice.rows.estimate()
        };
        let plan = PhysicalRowPlan::new(
            scope,
            operator,
            children.into_iter().map(|child| child.plan).collect(),
            self.ceiling,
            estimate,
        )?
        .with_choice(choice.strategy, choice.cost.work, choice.cost.bytes);
        Ok(Planned {
            plan,
            rows: choice.rows,
            cost: choice.cost,
        })
    }

    fn access(
        &mut self,
        source: &ReadSource,
        original: Option<&SeekConstraint>,
        hints: &SeekConditions<'_>,
    ) -> Result<PlanChoice, RowLoweringError> {
        let mut best = self.read(source, original.cloned());
        if best.exact_empty {
            return Ok(best);
        }
        let combined = original.map(|original| {
            let mut conditions = hints.clone();
            conditions.include_seek(original);
            conditions
        });
        let hints = combined.as_ref().unwrap_or(hints);
        let indexes = self.stats.map_or(&[][..], |stats| stats.indexes(source));
        for index in std::iter::once(source).chain(indexes) {
            if !self.alternative()? {
                break;
            }
            if !same_relation(source, index) || !index.order().starts_with(source.order()) {
                continue;
            }
            let Some(seek) = hints.seek(index) else {
                continue;
            };
            let option = self.read(index, Some(seek));
            if option.exact_empty {
                return Ok(option);
            }
            if option.rows.expected().is_none()
                && best.rows.expected().is_none()
                && matches!(&best.strategy, RowStrategy::Access(access) if access.seek().is_none())
            {
                best = option;
            } else {
                best.consider(option, self.ceiling);
            }
        }
        Ok(best)
    }

    fn read(&self, source: &ReadSource, seek: Option<SeekConstraint>) -> PlanChoice {
        let exact_empty = seek == Some(SeekConstraint::Empty);
        let rows = if exact_empty {
            Cardinality::bounded(0, 0)
        } else {
            self.count(source, seek.as_ref())
        };
        let mut choice = PlanChoice::new(
            RowStrategy::Access(RowAccess::new(source.clone(), seek)),
            rows,
            read_cost(rows.expected(), Some(u64::from(!exact_empty))),
        );
        choice.exact_empty = exact_empty;
        choice
    }

    fn count(&self, source: &ReadSource, seek: Option<&SeekConstraint>) -> Cardinality {
        Cardinality::postings(self.stats.and_then(|stats| stats.prefix(source, seek)))
    }

    fn lookup_candidates(
        &mut self,
        logical: &RowPlan,
        mut select: impl FnMut(Var) -> bool,
        mut consider: impl FnMut(RowLookup),
    ) -> Result<(), RowLoweringError> {
        let Some((source, hints)) = leaf_conditions(logical) else {
            return Ok(());
        };
        // The snapshot owns the inventory; it does not borrow the planner's search counter.
        let indexes = self.stats.map_or(&[][..], |stats| stats.indexes(source));
        for index in std::iter::once(source).chain(indexes) {
            if !self.alternative()? {
                break;
            }
            if !same_relation(source, index) || !index.order().starts_with(source.order()) {
                continue;
            }
            let mut prefix = Vec::new();
            let mut keys = Vec::new();
            for key in index.order() {
                if select(key.var) {
                    keys.push(key.var);
                } else if let Some(value) = hints.point(key.var).filter(|_| keys.is_empty()) {
                    prefix.push((key.var, value.clone()));
                } else {
                    break;
                }
            }
            if !keys.is_empty() {
                consider(RowLookup::new(
                    index.clone(),
                    prefix.into_boxed_slice(),
                    keys.into_boxed_slice(),
                ));
            }
        }
        Ok(())
    }
}

fn same_relation(source: &ReadSource, index: &ReadSource) -> bool {
    source.occurrence() == index.occurrence() && source.shape() == index.shape()
}

fn leaf_conditions(input: &RowPlan) -> Option<(&ReadSource, SeekConditions<'_>)> {
    let mut conditions = SeekConditions::default();
    let mut node = input;
    loop {
        match node.operator() {
            RowOperator::Filter(predicate) => conditions.require(predicate),
            RowOperator::Scan(source) => return Some((source, conditions)),
            RowOperator::Seek { source, constraint } if *constraint != SeekConstraint::Empty => {
                conditions.include_seek(constraint);
                return Some((source, conditions));
            }
            _ => return None,
        }
        node = &node.inputs()[0];
    }
}

fn read_cost(postings: Option<u64>, seeks: Option<u64>) -> Cost {
    // Work units are one seek, posting, primary lookup, or source lookup.
    let work = sum(
        seeks,
        postings.map(|rows| rows.saturating_add(rows).saturating_add(rows)),
    );
    Cost::streaming(postings, work)
}

fn unary_choice(operator: &RowOperator, input: &Planned) -> PlanChoice {
    let rows = match operator {
        RowOperator::TopK { limit, .. } => input.rows.cap(limit.get() as u64),
        RowOperator::Aggregate { group, .. } if group.is_empty() => Cardinality::bounded(1, 1),
        _ => input.rows,
    };
    let mut work = input.rows.expected();
    let mut bytes = Some(0);
    match operator {
        RowOperator::Order(keys) | RowOperator::TopK { keys, .. }
            if !input.plan.contract().order().starts_with(keys) =>
        {
            work = product(work, rows.expected().map(comparisons_per_row));
            bytes = row_storage(input.plan.contract(), rows.upper());
        }
        RowOperator::Distinct(keys) | RowOperator::Aggregate { group: keys, .. }
            if !input
                .plan
                .contract()
                .order()
                .iter()
                .map(|key| key.var)
                .take(keys.len())
                .eq(keys.iter().copied()) =>
        {
            bytes = row_storage(input.plan.contract(), rows.upper());
        }
        _ => {}
    }
    PlanChoice::new(
        RowStrategy::Direct,
        rows,
        input.cost.plus(Cost {
            visits: Some(0),
            work,
            bytes,
            fanout: Some(0),
        }),
    )
}

fn comparisons_per_row(rows: u64) -> u64 {
    u64::from(
        rows.saturating_sub(1)
            .checked_ilog2()
            .map_or(1, |bits| bits + 1),
    )
}

fn row_storage(contract: &RowContract, rows: Option<u64>) -> Option<u64> {
    let fields = contract.shape().fields();
    if fields
        .iter()
        .any(|field| matches!(field.scalar_type(), ScalarType::Text | ScalarType::Bytes))
    {
        return None;
    }
    let identity = contract
        .occurrences()
        .len()
        .checked_mul(size_of::<Witness>())?;
    let values = fields.len().checked_mul(size_of::<Scalar>())?;
    let row = size_of::<PhysicalRow>()
        .checked_add(identity)?
        .checked_add(values)?;
    rows?.checked_mul(u64::try_from(row).ok()?)
}

impl Planner<'_> {
    fn join(
        &mut self,
        kind: JoinKind,
        keys: &[JoinKey],
        inputs: [&Planned; 2],
        logical: [Option<&RowPlan>; 2],
    ) -> Result<PlanChoice, RowLoweringError> {
        let [left, right] = inputs;
        let pairs = left.rows.product(right.rows);
        let rows = if kind == JoinKind::Semi {
            left.rows
        } else {
            pairs
        };
        let nested = |outer: InputSide, driver: &Planned, replay: &Planned| {
            PlanChoice::new(
                RowStrategy::Join(JoinAccess::NestedLoop { outer }),
                rows,
                driver
                    .cost
                    .plus(replay.cost.repeat(driver.rows.expected()))
                    .plus(Cost::streaming(Some(0), pairs.expected())),
            )
        };
        let mut best = nested(InputSide::Left, left, right);
        let keep_left_order =
            compatible_join_order(keys, left.plan.contract(), right.plan.contract());
        if kind == JoinKind::Inner && !keep_left_order && self.alternative()? {
            best.consider(nested(InputSide::Right, right, left), self.ceiling);
        }
        let input_cost = left.cost.plus(right.cost);
        if keep_left_order && self.alternative()? {
            // A distinct right input has at most one row per matching run.
            // Its variable-sized payload is metered by the executor.
            if logical[1].is_some_and(|plan| unique_join_run(plan, keys)) {
                return Ok(PlanChoice::new(
                    RowStrategy::Join(JoinAccess::Merge),
                    rows,
                    input_cost.plus(Cost::streaming(Some(0), pairs.expected())),
                ));
            }
            // Buffer the right equal-key run while emitting left rows in their declared order.
            if let Some(bytes) = row_storage(right.plan.contract(), right.rows.upper()) {
                if self.frontier_fits(input_cost, bytes) {
                    let work = sum(
                        sum(left.rows.expected(), right.rows.expected()),
                        pairs.expected(),
                    );
                    best.consider(
                        PlanChoice::new(
                            RowStrategy::Join(JoinAccess::Merge),
                            rows,
                            input_cost.plus(Cost {
                                bytes: Some(bytes),
                                ..Cost::streaming(Some(0), work)
                            }),
                        ),
                        self.ceiling,
                    );
                }
            }
        }
        let sides: &[_] = if kind == JoinKind::Semi || keep_left_order {
            &[InputSide::Left]
        } else {
            &[InputSide::Left, InputSide::Right]
        };
        let stats = self.stats;
        let ceiling = self.ceiling;
        for &outer in sides {
            let (driver, inner, probe) = match outer {
                InputSide::Left => (left, right, logical[1]),
                InputSide::Right => (right, left, logical[0]),
            };
            if self.alternative()? {
                if let Some(bytes) = hash_storage(inner.plan.contract(), inner.rows.upper()) {
                    if self.frontier_fits(input_cost, bytes) {
                        let build = match outer {
                            InputSide::Left => InputSide::Right,
                            InputSide::Right => InputSide::Left,
                        };
                        let work = sum(
                            sum(left.rows.expected(), right.rows.expected()),
                            pairs.expected(),
                        );
                        best.consider(
                            PlanChoice::new(
                                RowStrategy::Join(JoinAccess::Hash { build }),
                                rows,
                                input_cost.plus(Cost {
                                    bytes: Some(bytes),
                                    ..Cost::streaming(Some(0), work)
                                }),
                            ),
                            ceiling,
                        );
                    }
                }
            }
            let probe_key = |key: &JoinKey| match outer {
                InputSide::Left => key.right,
                InputSide::Right => key.left,
            };
            let outer_key = |key: &JoinKey| match outer {
                InputSide::Left => key.left,
                InputSide::Right => key.right,
            };
            let Some(probe) = probe else { continue };
            self.lookup_candidates(
                probe,
                |field| keys.iter().any(|key| probe_key(key) == field),
                |lookup| {
                    let value = |var| {
                        let key = keys.iter().find(|key| probe_key(key) == var)?;
                        physical_point(&driver.plan, outer_key(key))
                    };
                    let matches = driver.rows.product(degree(stats, &lookup, value));
                    let cost = driver
                        .cost
                        .plus(read_cost(matches.expected(), driver.rows.expected()))
                        .plus(Cost::streaming(Some(0), matches.expected()));
                    let rows = if kind == JoinKind::Semi {
                        driver.rows
                    } else {
                        matches
                    };
                    best.consider(
                        PlanChoice::new(
                            RowStrategy::Join(JoinAccess::Indexed { outer, lookup }),
                            rows,
                            cost,
                        ),
                        ceiling,
                    );
                },
            )?;
        }
        Ok(best)
    }

    fn frontier_fits(&self, input: Cost, bytes: u64) -> bool {
        input
            .bytes
            .and_then(|live| live.checked_add(bytes))
            .is_some_and(|live| live <= self.ceiling.bytes())
    }
}

fn unique_join_run(plan: &RowPlan, keys: &[JoinKey]) -> bool {
    match plan.operator() {
        RowOperator::Distinct(distinct) => distinct
            .iter()
            .all(|var| keys.iter().any(|key| key.right == *var)),
        RowOperator::Order(_) | RowOperator::Filter(_) => unique_join_run(&plan.inputs()[0], keys),
        _ => false,
    }
}

fn degree<'a>(
    stats: Option<PinnedRowStats<'_>>,
    lookup: &RowLookup,
    point: impl Fn(Var) -> Option<&'a Scalar>,
) -> Cardinality {
    let Some(stats) = stats else {
        return Cardinality::default();
    };
    let mut prefix = lookup.prefix().to_vec();
    for &key in lookup.keys() {
        let Some(value) = point(key) else { break };
        prefix.push((key, value.clone()));
    }
    let bound_keys = prefix.len() - lookup.prefix().len();
    let seek = (!prefix.is_empty()).then(|| SeekConstraint::Prefix(prefix.into_boxed_slice()));
    let count = stats.prefix(lookup.source(), seek.as_ref());
    if bound_keys == lookup.keys().len() && count.is_some() {
        return Cardinality::postings(count);
    }
    if let Some(count) = count {
        return Cardinality::average(Some(count));
    }
    let static_prefix =
        (!lookup.prefix().is_empty()).then(|| SeekConstraint::Prefix(lookup.prefix().into()));
    Cardinality::average(
        stats
            .prefix(lookup.source(), static_prefix.as_ref())
            .or_else(|| stats.prefix(lookup.source(), None)),
    )
}

fn hash_storage(contract: &RowContract, rows: Option<u64>) -> Option<u64> {
    // Keep the row, its chain link, and a bucket directory with a vacant slot per row.
    let bucket = size_of::<(u64, usize)>() + size_of::<[usize; 2]>();
    row_storage(contract, rows)?.checked_add(rows?.checked_mul(bucket as u64)?)
}

impl Planner<'_> {
    fn expand(
        &mut self,
        expansion: Expansion,
        seed: &Planned,
        relation: &Planned,
        relation_logical: &RowPlan,
        hints: &SeekConditions<'_>,
    ) -> Result<PlanChoice, RowLoweringError> {
        let (entry, exit) = match expansion.direction {
            Direction::Forward => (expansion.from, expansion.to),
            Direction::Reverse => (expansion.to, expansion.from),
        };
        let (min, max) = expansion.depth.bounds();
        let depth = min..=max;
        let raw_walk = Walk::new(seed.rows, relation.rows, relation.rows, depth.clone());
        let mut best = PlanChoice::new(
            RowStrategy::Expand(ExpansionAccess::FromSeed { lookup: None }),
            raw_walk.paths,
            seed.cost
                .plus(relation.cost.repeat(raw_walk.probes.expected()))
                .plus(Cost {
                    fanout: raw_walk.edges.expected(),
                    ..Cost::streaming(Some(0), raw_walk.edges.expected())
                }),
        );
        if max == 0 {
            return Ok(best);
        }

        let seed_point = physical_point(&seed.plan, expansion.seed);
        let forward = self.expansion_lookup(
            relation_logical,
            entry,
            seed_point,
            depth.clone(),
            seed.rows,
        )?;
        if let Some((lookup, walk)) = &forward {
            let cost = seed.cost.plus(walk.cost());
            best.consider(
                PlanChoice::new(
                    RowStrategy::Expand(ExpansionAccess::FromSeed {
                        lookup: Some(lookup.clone()),
                    }),
                    walk.paths,
                    cost,
                ),
                self.ceiling,
            );
        }

        let relation_conditions = leaf_conditions(relation_logical);
        let terminal = hints
            .point(expansion.endpoint)
            .or_else(|| relation_conditions.as_ref()?.1.point(exit));
        let Some(terminal) = terminal.filter(|_| min > 0) else {
            return Ok(best);
        };
        let one = Cardinality::bounded(1, 1);
        let Some((reverse, back)) =
            self.expansion_lookup(relation_logical, exit, Some(terminal), depth, one)?
        else {
            return Ok(best);
        };
        let pairs = back.paths.product(seed.rows);
        let cost = back
            .cost()
            .plus(seed.cost.repeat(back.paths.expected()))
            .plus(Cost::streaming(Some(0), pairs.expected()));
        best.consider(
            PlanChoice::new(
                RowStrategy::Expand(ExpansionAccess::FromTerminal {
                    terminal: terminal.clone(),
                    lookup: reverse.clone(),
                }),
                pairs,
                cost,
            ),
            self.ceiling,
        );

        if let Some((forward, _)) = forward {
            if min >= 2 && self.alternative()? {
                let pivot = max.div_ceil(2).min(min - 1);
                let front = lookup_walk(self.stats, &forward, seed_point, pivot..=pivot, seed.rows);
                let back_depth = (min - pivot)..=(max - pivot);
                let back = lookup_walk(self.stats, &reverse, Some(terminal), back_depth, one);
                let pairs = front.paths.product(back.paths);
                let cost = seed.cost.plus(front.cost()).plus(back.cost());
                if let Some(bytes) = path_storage(back.paths, max - pivot) {
                    if self.frontier_fits(cost, bytes) {
                        let cost = cost.plus(Cost {
                            bytes: Some(bytes),
                            ..Cost::streaming(Some(0), pairs.expected())
                        });
                        best.consider(
                            PlanChoice::new(
                                RowStrategy::Expand(ExpansionAccess::Split {
                                    terminal: terminal.clone(),
                                    seed: forward,
                                    reverse,
                                    seed_depth: pivot,
                                }),
                                pairs,
                                cost,
                            ),
                            self.ceiling,
                        );
                    }
                }
            }
        }
        Ok(best)
    }

    fn expansion_lookup(
        &mut self,
        relation: &RowPlan,
        key: Var,
        point: Option<&Scalar>,
        depth: RangeInclusive<usize>,
        seeds: Cardinality,
    ) -> Result<Option<(RowLookup, Walk)>, RowLoweringError> {
        let mut best: Option<(RowLookup, Walk)> = None;
        let stats = self.stats;
        let ceiling = self.ceiling;
        self.lookup_candidates(
            relation,
            |field| field == key,
            |lookup| {
                let walk = lookup_walk(stats, &lookup, point, depth.clone(), seeds);
                if best
                    .as_ref()
                    .is_none_or(|(_, old)| walk.cost().score(ceiling) < old.cost().score(ceiling))
                {
                    best = Some((lookup, walk));
                }
            },
        )?;
        Ok(best)
    }
}

fn physical_point(plan: &PhysicalRowPlan, key: Var) -> Option<&Scalar> {
    match plan.strategy() {
        RowStrategy::Access(access) => match access.seek()? {
            SeekConstraint::Prefix(prefix) | SeekConstraint::Range { prefix, .. } => prefix
                .iter()
                .find_map(|(var, value)| (*var == key).then_some(value)),
            SeekConstraint::Empty => None,
        },
        _ if matches!(plan.operator(), RowOperator::Filter(_)) => {
            physical_point(&plan.inputs()[0], key)
        }
        _ => None,
    }
}

fn lookup_walk(
    stats: Option<PinnedRowStats<'_>>,
    lookup: &RowLookup,
    point: Option<&Scalar>,
    depth: RangeInclusive<usize>,
    seeds: Cardinality,
) -> Walk {
    let first = degree(stats, lookup, |_| point);
    let successor = degree(stats, lookup, |_| None);
    Walk::new(seeds, first, successor, depth)
}

#[derive(Clone, Copy)]
struct Walk {
    probes: Cardinality,
    paths: Cardinality,
    edges: Cardinality,
}

impl Walk {
    fn new(
        seeds: Cardinality,
        first: Cardinality,
        successor: Cardinality,
        depth: RangeInclusive<usize>,
    ) -> Self {
        let (min, max) = depth.into_inner();
        let zero = Cardinality::bounded(0, 0);
        if max == 0 {
            return Self {
                probes: zero,
                paths: seeds,
                edges: zero,
            };
        }
        let first_step = seeds.product(first);
        let edges = first_step.product(powers(successor, max).1);
        let probes = seeds.plus(first_step.product(powers(successor, max - 1).1));
        let paths = if min == 0 {
            seeds.plus(edges)
        } else {
            first_step
                .product(powers(successor, min - 1).0)
                .product(powers(successor, max - min + 1).1)
        };
        Self {
            probes,
            paths,
            edges,
        }
    }

    fn cost(self) -> Cost {
        Cost {
            fanout: self.edges.expected(),
            ..read_cost(self.edges.expected(), self.probes.expected())
        }
    }
}

// Return the power and sum of all lower powers without enumerating traversal depths.
fn powers(base: Cardinality, mut exponent: usize) -> (Cardinality, Cardinality) {
    let one = Cardinality::bounded(1, 1);
    let mut power = base;
    let mut series = one;
    let mut factor = one;
    let mut total = Cardinality::bounded(0, 0);
    while exponent != 0 {
        if exponent & 1 != 0 {
            total = total.plus(factor.product(series));
            factor = factor.product(power);
        }
        exponent >>= 1;
        if exponent != 0 {
            series = series.plus(series.product(power));
            power = power.product(power);
        }
    }
    (factor, total)
}

fn path_storage(paths: Cardinality, depth: usize) -> Option<u64> {
    // A partial path retains its endpoint, witness chain, and an entry in the meet index.
    let links = depth.checked_mul(size_of::<Witness>() + size_of::<usize>())?;
    let entry = size_of::<(Scalar, usize, usize)>().checked_add(links)?;
    paths.upper()?.checked_mul(entry as u64)
}

struct JoinRegion<'a> {
    leaves: Vec<&'a RowPlan>,
    keys: Vec<JoinKey>,
}

impl<'a> JoinRegion<'a> {
    fn visit(
        &mut self,
        plan: &'a RowPlan,
        planner: &mut Planner<'_>,
    ) -> Result<bool, RowLoweringError> {
        if !planner.alternative()? {
            return Ok(false);
        }
        if let Some(keys) = inner_keys(plan) {
            self.keys.extend_from_slice(keys);
            for input in plan.inputs() {
                if !self.visit(input, planner)? {
                    return Ok(false);
                }
            }
        } else {
            self.leaves.push(plan);
        }
        Ok(true)
    }
}

fn inner_keys(plan: &RowPlan) -> Option<&[JoinKey]> {
    match plan.operator() {
        RowOperator::Join {
            kind: JoinKind::Inner,
            keys,
            residual: None,
        } => Some(keys),
        _ => None,
    }
}

impl Planner<'_> {
    fn join_region(&mut self, logical: &RowPlan) -> Result<Option<Planned>, RowLoweringError> {
        if self.stats.is_none()
            || inner_keys(logical).is_none()
            || !logical
                .inputs()
                .iter()
                .any(|input| inner_keys(input).is_some())
        {
            return Ok(None);
        }
        let mut region = JoinRegion {
            leaves: Vec::new(),
            keys: Vec::new(),
        };
        if !region.visit(logical, self)? {
            return Ok(None);
        }
        let mut owners = BTreeMap::new();
        let mut occurrences = BTreeSet::new();
        for (index, leaf) in region.leaves.iter().enumerate() {
            self.check_deadline()?;
            for field in leaf.contract().shape().fields() {
                if owners.insert(field.var(), index).is_some() {
                    return Ok(None);
                }
            }
            for &occurrence in leaf.contract().occurrences() {
                if !occurrences.insert(occurrence) {
                    return Ok(None);
                }
            }
        }

        // Reserve one key examination per edge for every candidate at every join position.
        let leaves = region.leaves.len() as u64;
        let ordering_work = leaves
            .saturating_mul(leaves - 1)
            .saturating_mul(region.keys.len() as u64);
        let Some(remaining) = self.remaining.checked_sub(ordering_work) else {
            return Ok(None);
        };
        self.remaining = remaining;
        let mut plans = region
            .leaves
            .iter()
            .map(|leaf| self.lower(leaf, &SeekConditions::default()).map(Some))
            .collect::<Result<Vec<_>, _>>()?;
        if plans
            .iter()
            .flatten()
            .all(|plan| plan.rows.expected().is_none())
        {
            return Ok(None);
        }
        let first = plans
            .iter()
            .enumerate()
            .filter_map(|(id, plan)| {
                let plan = plan.as_ref()?;
                Some((
                    (
                        plan.cost.score(self.ceiling),
                        plan.plan.contract().shape().fields()[0].var(),
                        id,
                    ),
                    id,
                ))
            })
            .min_by_key(|(score, _)| *score)
            .expect("inner join has leaves")
            .1;
        let mut joined = plans[first].take().expect("selected leaf");
        let mut left_input = Some(region.leaves[first]);
        let mut present = vec![false; plans.len()];
        present[first] = true;
        for _ in 1..plans.len() {
            let mut best = None;
            for (index, next) in plans.iter().enumerate() {
                self.check_deadline()?;
                let Some(next) = next else { continue };
                let keys: Vec<_> = region
                    .keys
                    .iter()
                    .filter_map(|key| {
                        let left = owners[&key.left];
                        let right = owners[&key.right];
                        if present[left] && right == index {
                            Some(*key)
                        } else if present[right] && left == index {
                            Some(JoinKey {
                                left: key.right,
                                right: key.left,
                            })
                        } else {
                            None
                        }
                    })
                    .collect();
                if keys.is_empty() {
                    continue;
                }
                let choice = self.join(
                    JoinKind::Inner,
                    &keys,
                    [&joined, next],
                    [left_input, Some(region.leaves[index])],
                )?;
                let score = (
                    choice.cost.score(self.ceiling),
                    next.plan.contract().shape().fields()[0].var(),
                    index,
                );
                if best.as_ref().is_none_or(|(prior, _, _, _)| score < *prior) {
                    best = Some((score, index, keys, choice));
                }
            }
            let (_, index, keys, choice) = best.expect("an equijoin region is connected");
            let operator = RowOperator::Join {
                kind: JoinKind::Inner,
                keys: keys.into_boxed_slice(),
                residual: None,
            };
            joined = self.assemble(
                logical.contract().scope(),
                operator,
                vec![joined, plans[index].take().expect("unjoined leaf")],
                choice,
            )?;
            present[index] = true;
            left_input = None;
        }
        Ok(Some(joined))
    }
}
