//! Physical choices for the scoped row algebra.

use std::borrow::Borrow;
use std::collections::{BTreeMap, BTreeSet};
use std::mem::size_of;
use std::ops::RangeInclusive;
use std::time::Instant;

use brain_metadata::query_access::{CursorStop, ReadWork, ScopedReadError};
use brain_metadata::space_stats::ObservedPrefixCount;

use super::super::stats::{Cardinality, RowAccessBounds};
use super::super::{
    compatible_join_order, Direction, Estimate, Expansion, ExpansionAccess, FrontierReservation,
    IncompleteCause, InputSide, JoinAccess, JoinKey, JoinKind, OperatorBudget, PhysicalRow,
    PhysicalRowPlan, PinnedRowStats, QueryBudget, QueryFault, QueryScope, ReadFailure, ReadSource,
    RowAccess, RowContract, RowLookup, RowOperator, RowPlan, RowPlanError, RowStrategy, Scalar,
    ScalarType, SeekConditions, SeekConstraint, Var, Witness, WorkBudget,
};

#[derive(Clone, Copy, Debug, Eq, PartialEq, thiserror::Error)]
pub enum RowLoweringError {
    #[error(transparent)]
    Plan(#[from] RowPlanError),
    #[error("query deadline elapsed during row planning")]
    Deadline,
    #[error("the row occurrence has no covering access in the required order")]
    NoCoveringAccess,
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

/// A lowered branch and the frontier held while it executes.
pub struct GrantedRowPlan {
    plan: PhysicalRowPlan,
    _frontier: FrontierReservation,
}

impl Borrow<PhysicalRowPlan> for GrantedRowPlan {
    fn borrow(&self) -> &PhysicalRowPlan {
        &self.plan
    }
}

pub fn lower_required_rows(
    logical: &RowPlan,
    stats: PinnedRowStats<'_>,
    budget: &mut WorkBudget,
) -> Result<GrantedRowPlan, ReadFailure> {
    if stats.scope() != logical.contract().scope() {
        return Err(QueryFault::ScopeMismatch.into());
    }
    let mut frontier = budget.reserve(0)?;
    reserve_nodes(logical, &mut frontier, budget)?;
    // Leave work for the required pull even when optional cost probes saturate.
    let planning = (budget.remaining_work() / 2) as u64;
    let mut planner = Planner {
        stats: Some(stats),
        ceiling: OperatorBudget::new(
            budget.remaining_rows() as u64,
            planning,
            budget.remaining_frontier() as u64,
            budget.remaining_rows() as u64,
        ),
        remaining: planning,
        deadline: budget.expires_at(),
    };
    let result = planner.lower(logical, &SeekConditions::default());
    budget.charge((planning - planner.remaining) as usize)?;
    let plan = result.map_err(|error| match error {
        RowLoweringError::Deadline => crate::query::QueryStop::Deadline.into(),
        RowLoweringError::NoCoveringAccess => {
            ReadFailure::Incomplete(IncompleteCause::UncoveredDomain)
        }
        RowLoweringError::Plan(error) => QueryFault::Lowering(error).into(),
    })?;
    Ok(GrantedRowPlan {
        plan: plan.plan,
        _frontier: frontier,
    })
}

fn reserve_nodes(
    plan: &RowPlan,
    memory: &mut FrontierReservation,
    budget: &mut WorkBudget,
) -> Result<(), ReadFailure> {
    budget.charge(1 + plan.contract().shape().fields().len())?;
    memory.grow(size_of::<PhysicalRowPlan>() + size_of::<Planned>())?;
    for input in plan.inputs() {
        reserve_nodes(input, memory, budget)?;
    }
    Ok(())
}

struct SampleGrant<'a> {
    remaining: &'a mut u64,
    sample: u64,
    deadline: Instant,
}

impl ReadWork for SampleGrant<'_> {
    fn charge_many(&mut self, units: usize) -> Result<(), ScopedReadError> {
        if Instant::now() >= self.deadline {
            return Err(CursorStop::Deadline.into());
        }
        let units = units as u64;
        self.sample = self.sample.checked_sub(units).ok_or(CursorStop::Work)?;
        *self.remaining -= units;
        Ok(())
    }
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
    seeks: Option<u64>,
    work: Option<u64>,
    bytes: Option<u64>,
    fanout: Option<u64>,
}

impl Cost {
    fn streaming(visits: Option<u64>, work: Option<u64>) -> Self {
        Self {
            visits,
            seeks: Some(0),
            work,
            bytes: Some(0),
            fanout: Some(0),
        }
    }

    fn plus(self, rhs: Self) -> Self {
        Self {
            visits: sum(self.visits, rhs.visits),
            seeks: sum(self.seeks, rhs.seeks),
            work: sum(self.work, rhs.work),
            bytes: sum(self.bytes, rhs.bytes),
            fanout: sum(self.fanout, rhs.fanout),
        }
    }

    fn repeat(self, count: Option<u64>) -> Self {
        Self {
            visits: product(self.visits, count),
            seeks: product(self.seeks, count),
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
            (RowOperator::UnionAll, _) => {
                let rows = children
                    .iter()
                    .map(|child| child.rows)
                    .fold(Cardinality::bounded(0, 0), Cardinality::plus);
                let cost = children
                    .iter()
                    .map(|child| child.cost)
                    .fold(Cost::streaming(Some(0), Some(0)), Cost::plus);
                PlanChoice::new(RowStrategy::Direct, rows, cost)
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
        let scope = logical.contract().scope();
        let planned = self.assemble(scope, logical.operator().clone(), children, choice)?;
        let required = logical.contract().order();
        if matches!(planned.plan.strategy(), RowStrategy::Access(_))
            && !planned.plan.contract().order().starts_with(required)
        {
            let operator = RowOperator::Order(required.into());
            let choice = unary_choice(&operator, &planned);
            return self.assemble(scope, operator, vec![planned], choice);
        }
        Ok(planned)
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
        .with_choice(choice.strategy, choice.cost.work, choice.cost.bytes)
        .with_access_estimates(choice.cost.seeks, choice.cost.visits, choice.cost.fanout);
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
        if original == Some(&SeekConstraint::Empty) {
            return Ok(self.read(source, Some(SeekConstraint::Empty)));
        }
        let combined = original.map(|original| {
            let mut conditions = hints.clone();
            conditions.include_seek(original);
            conditions
        });
        let hints = combined.as_ref().unwrap_or(hints);
        let indexes = self.stats.map_or(&[][..], |stats| stats.indexes(source));
        let stats = self.stats;
        let supports = |source: &ReadSource, seek: Option<&SeekConstraint>| {
            stats.is_none_or(|stats| stats.supports(source, RowAccessBounds::Seek(seek)))
        };
        let original_legal = supports(source, original);
        // Keep a covering read available even if the search grant allows no alternatives.
        let baseline = if original_legal {
            Some((source, original.cloned()))
        } else {
            indexes
                .iter()
                .find(|index| same_relation(source, index) && supports(index, None))
                .map(|index| (index, None))
        };
        let mut best = None;
        for index in std::iter::once(source).chain(indexes.iter().filter(|index| *index != source))
        {
            if !self.alternative()? {
                break;
            }
            if !same_relation(source, index) {
                continue;
            }
            let Some(seek) = hints.seek(index) else {
                continue;
            };
            if seek == SeekConstraint::Empty {
                return Ok(self.read(source, Some(seek)));
            }
            if stats.is_some_and(|stats| !stats.supports(index, RowAccessBounds::Seek(Some(&seek))))
            {
                continue;
            }
            let option = self.read(index, Some(seek));
            self.choose_access(source, &mut best, option);
        }

        if let Some((index, seek)) = baseline {
            let is_already_costed = best.as_ref().is_some_and(|option| {
                matches!(&option.strategy, RowStrategy::Access(access)
                    if access.source() == index && access.seek() == seek.as_ref())
            });
            if !is_already_costed {
                let option = self.read(index, seek);
                self.choose_access(source, &mut best, option);
            }
        }
        best.ok_or(RowLoweringError::NoCoveringAccess)
    }

    fn choose_access(
        &self,
        source: &ReadSource,
        best: &mut Option<PlanChoice>,
        option: PlanChoice,
    ) {
        let score = |choice: &PlanChoice| {
            let RowStrategy::Access(access) = &choice.strategy else {
                unreachable!()
            };
            let rows = choice.rows;
            let cost = if access.source().order().starts_with(source.order()) {
                choice.cost
            } else {
                choice.cost.plus(Cost {
                    bytes: row_shape_storage(source.shape(), 1, rows.upper()),
                    ..Cost::streaming(
                        Some(0),
                        product(rows.expected(), rows.expected().map(comparisons_per_row)),
                    )
                })
            };
            cost.score(self.ceiling)
        };
        if best
            .as_ref()
            .is_none_or(|best| score(&option) < score(best))
        {
            *best = Some(option);
        }
    }

    fn read(&mut self, source: &ReadSource, seek: Option<SeekConstraint>) -> PlanChoice {
        let exact_empty = seek == Some(SeekConstraint::Empty);
        let rows = if exact_empty {
            Cardinality::bounded(0, 0)
        } else {
            Cardinality::postings(self.count(source, seek.as_ref()))
        };
        let mut choice = PlanChoice::new(
            RowStrategy::Access(RowAccess::new(source.clone(), seek)),
            rows,
            read_cost(rows.expected(), Some(u64::from(!exact_empty))),
        );
        choice.exact_empty = exact_empty;
        choice
    }

    fn count(
        &mut self,
        source: &ReadSource,
        seek: Option<&SeekConstraint>,
    ) -> Option<ObservedPrefixCount> {
        // Leave half the unspent planning work for competing paths and later operators.
        let mut grant = SampleGrant {
            sample: self.remaining.div_ceil(2),
            remaining: &mut self.remaining,
            deadline: self.deadline,
        };
        self.stats?.prefix(source, seek, &mut grant)
    }

    fn lookup_candidates(
        &mut self,
        logical: &RowPlan,
        physical: &PhysicalRowPlan,
        mut select: impl FnMut(Var) -> bool,
        mut consider: impl FnMut(&mut Self, RowLookup),
    ) -> Result<(), RowLoweringError> {
        let mut leaf = physical;
        while matches!(leaf.operator(), RowOperator::Filter(_)) {
            leaf = &leaf.inputs()[0];
        }
        if !matches!(
            leaf.operator(),
            RowOperator::Scan(_) | RowOperator::Seek { .. }
        ) {
            return Ok(());
        }
        let Some((source, hints)) = leaf_conditions(logical) else {
            return Ok(());
        };
        // The snapshot owns the inventory; it does not borrow the planner's search counter.
        let indexes = self.stats.map_or(&[][..], |stats| stats.indexes(source));
        for index in std::iter::once(source).chain(indexes.iter().filter(|index| *index != source))
        {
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
                } else if let Some(value) = hints.point(key.var) {
                    prefix.push((key.var, value.clone()));
                } else {
                    break;
                }
            }
            if !keys.is_empty()
                && self.stats.is_none_or(|stats| {
                    stats.supports(
                        index,
                        RowAccessBounds::Lookup {
                            fixed: &prefix,
                            keys: &keys,
                        },
                    )
                })
            {
                consider(
                    self,
                    RowLookup::new(
                        index.clone(),
                        prefix.into_boxed_slice(),
                        keys.into_boxed_slice(),
                    ),
                );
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
    // Charge the seek and EOF, plus candidate, primary and source work per posting.
    let work = sum(
        sum(seeks, seeks),
        postings.map(|rows| rows.saturating_add(rows).saturating_add(rows)),
    );
    Cost {
        seeks,
        ..Cost::streaming(postings, work)
    }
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
            if !crate::query::groups_are_contiguous(input.plan.contract().order(), keys) =>
        {
            bytes = row_storage(input.plan.contract(), rows.upper());
        }
        _ => {}
    }
    PlanChoice::new(
        RowStrategy::Direct,
        rows,
        input.cost.plus(Cost {
            bytes,
            ..Cost::streaming(Some(0), work)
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
    row_shape_storage(contract.shape(), contract.occurrences().len(), rows)
}

fn row_shape_storage(
    shape: &crate::query::RowShape,
    occurrences: usize,
    rows: Option<u64>,
) -> Option<u64> {
    let fields = shape.fields();
    if fields
        .iter()
        .any(|field| matches!(field.scalar_type(), ScalarType::Text | ScalarType::Bytes))
    {
        return None;
    }
    let identity = occurrences.checked_mul(size_of::<Witness>())?;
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
            let work = sum(
                sum(left.rows.expected(), right.rows.expected()),
                pairs.expected(),
            );
            if logical[1].is_some_and(|plan| unique_join_run(plan, keys)) {
                let merge = PlanChoice::new(
                    RowStrategy::Join(JoinAccess::Merge),
                    rows,
                    input_cost.plus(Cost::streaming(Some(0), work)),
                );
                if merge.cost.score(self.ceiling) <= best.cost.score(self.ceiling) {
                    best = merge;
                }
            } else if let Some(bytes) = row_storage(right.plan.contract(), right.rows.upper()) {
                // Buffer one right equal-key run while preserving left stream order.
                if self.frontier_fits(input_cost, bytes) {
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
                &inner.plan,
                |field| keys.iter().any(|key| probe_key(key) == field),
                |planner, lookup| {
                    let value = |var| {
                        let key = keys.iter().find(|key| probe_key(key) == var)?;
                        physical_point(&driver.plan, outer_key(key))
                    };
                    let matches = driver.rows.product(planner.degree(&lookup, value));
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

impl Planner<'_> {
    fn degree<'a>(
        &mut self,
        lookup: &RowLookup,
        point: impl Fn(Var) -> Option<&'a Scalar>,
    ) -> Cardinality {
        let Some(stats) = self.stats else {
            return Cardinality::default();
        };
        let mut bindings = lookup.prefix().to_vec();
        bindings.extend(
            lookup
                .keys()
                .iter()
                .filter_map(|&key| point(key).map(|value| (key, value.clone()))),
        );
        let leading = |source: &ReadSource| {
            let values: Vec<_> = source
                .order()
                .iter()
                .map_while(|field| bindings.iter().find(|(var, _)| *var == field.var))
                .cloned()
                .collect();
            (!values.is_empty()).then(|| SeekConstraint::Prefix(values.into_boxed_slice()))
        };
        let seek = leading(lookup.source());
        let observed = self.count(lookup.source(), seek.as_ref());
        if seek_width(seek.as_ref()) == bindings.len()
            && lookup.prefix().len() + lookup.keys().len() == bindings.len()
            && observed.is_some()
        {
            return Cardinality::postings(observed);
        }
        let grouped = |source: &ReadSource, seek: Option<&SeekConstraint>| {
            stats
                .next_key(source, seek)
                .is_some_and(|var| lookup.keys().contains(&var))
        };
        if observed.is_some() && grouped(lookup.source(), seek.as_ref()) {
            return Cardinality::average(observed);
        }

        let alternative = stats
            .indexes(lookup.source())
            .iter()
            .filter(|index| same_relation(lookup.source(), index))
            .filter_map(|index| {
                let prefix = leading(index);
                stats
                    .supports(index, RowAccessBounds::Seek(prefix.as_ref()))
                    .then_some((index, prefix))
            })
            .max_by_key(|(index, seek)| (seek_width(seek.as_ref()), grouped(index, seek.as_ref())));
        if let Some((index, seek)) = alternative {
            let count = self.count(index, seek.as_ref());
            return if grouped(index, seek.as_ref()) {
                Cardinality::average(count)
            } else {
                // A covering count can size a probe without assuming any distribution.
                Cardinality::postings(count)
            };
        }
        Cardinality::postings(observed)
    }
}

fn seek_width(seek: Option<&SeekConstraint>) -> usize {
    match seek {
        Some(SeekConstraint::Prefix(prefix)) => prefix.len(),
        _ => 0,
    }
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
            (relation_logical, &relation.plan),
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

        let Some(terminal) = hints.point(expansion.endpoint).filter(|_| min > 0) else {
            return Ok(best);
        };
        let one = Cardinality::bounded(1, 1);
        let Some((reverse, back)) = self.expansion_lookup(
            (relation_logical, &relation.plan),
            exit,
            Some(terminal),
            depth,
            one,
        )?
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
                let front = self.lookup_walk(&forward, seed_point, pivot..=pivot, seed.rows);
                let back_depth = (min - pivot)..=(max - pivot);
                let back = self.lookup_walk(&reverse, Some(terminal), back_depth, one);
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
        relation: (&RowPlan, &PhysicalRowPlan),
        key: Var,
        point: Option<&Scalar>,
        depth: RangeInclusive<usize>,
        seeds: Cardinality,
    ) -> Result<Option<(RowLookup, Walk)>, RowLoweringError> {
        let mut best: Option<(RowLookup, Walk)> = None;
        let ceiling = self.ceiling;
        self.lookup_candidates(
            relation.0,
            relation.1,
            |field| field == key,
            |planner, lookup| {
                let walk = planner.lookup_walk(&lookup, point, depth.clone(), seeds);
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

impl Planner<'_> {
    fn lookup_walk(
        &mut self,
        lookup: &RowLookup,
        point: Option<&Scalar>,
        depth: RangeInclusive<usize>,
        seeds: Cardinality,
    ) -> Walk {
        let first = self.degree(lookup, |_| point);
        let successor = self.degree(lookup, |_| None);
        Walk::new(seeds, first, successor, depth)
    }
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
