use std::mem::size_of;
use std::rc::Rc;

use crate::query::{
    Direction, Expansion, ExpansionAccess, IdentityType, PathSemantics, RowLookup, RowStrategy,
};

use super::identity::{Identity, IdentityDomain};
use super::runner::{value, Engine, Pull, ScalarRef};
use super::scratch::{Scratch, Table};
use super::{
    FrontierReservation, PhysicalRowPlan, ProjectedRow, PullError, PulledRow, QueryFault,
    QueryStop, RowPull, RowStep, Scalar, Var, WorkBudget,
};

pub fn open<'a>(
    engine: Engine<'a>,
    plan: &'a PhysicalRowPlan,
    expansion: Expansion,
    budget: &mut WorkBudget,
) -> Result<Pull<'a>, PullError> {
    let expand = Expand {
        engine,
        plan,
        expansion,
    };
    match plan.strategy() {
        RowStrategy::Direct => expand.forward(None, budget),
        RowStrategy::Expand(ExpansionAccess::FromSeed { lookup }) => {
            expand.forward(lookup.as_ref(), budget)
        }
        RowStrategy::Expand(ExpansionAccess::FromTerminal { terminal, lookup }) => {
            expand.reverse(Endpoint::terminal(terminal)?, lookup, budget)
        }
        RowStrategy::Expand(ExpansionAccess::Split {
            terminal,
            seed,
            reverse,
            seed_depth,
        }) => expand.split(
            Endpoint::terminal(terminal)?,
            seed,
            reverse,
            *seed_depth,
            budget,
        ),
        _ => Err(QueryFault::InvalidStrategy.into()),
    }
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
struct Endpoint(IdentityType, [u8; 16]);

impl Endpoint {
    fn read(value: &Scalar) -> Option<Self> {
        match value {
            Scalar::Identity(kind, id) => Some(Self(*kind, *id)),
            _ => None,
        }
    }

    fn terminal(value: &Scalar) -> Result<Self, QueryFault> {
        Self::read(value).ok_or(QueryFault::InvalidStrategy)
    }

    fn scalar(self) -> Scalar {
        Scalar::Identity(self.0, self.1)
    }
}

struct Link {
    previous: Option<Rc<Link>>,
    prior_point: Endpoint,
    edge: PulledRow,
    _memory: FrontierReservation,
}

impl Drop for Link {
    fn drop(&mut self) {
        while let Some(mut previous) = self
            .previous
            .take()
            .and_then(|link| Rc::try_unwrap(link).ok())
        {
            self.previous = previous.previous.take();
        }
    }
}

struct Frame<'a> {
    point: Endpoint,
    tail: Option<Rc<Link>>,
    edges: Option<Pull<'a>>,
    emitted: bool,
}

struct Path {
    meeting: Endpoint,
    tail: Option<Rc<Link>>,
}

impl Path {
    fn links(&self) -> impl Iterator<Item = &Link> {
        std::iter::successors(self.tail.as_deref(), |link| link.previous.as_deref())
    }

    fn disjoint(&self, other: &Self, budget: &mut WorkBudget) -> Result<bool, PullError> {
        for left in self.links() {
            for right in other.links() {
                budget.charge(1)?;
                if left.prior_point == right.prior_point {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

enum WalkStep {
    Path(Path),
    Exhausted,
    Stopped(QueryStop),
}

struct Walk<'a> {
    engine: Engine<'a>,
    relation: &'a PhysicalRowPlan,
    lookup: Option<&'a RowLookup>,
    entry: Var,
    exit: Var,
    min: usize,
    max: usize,
    semantics: PathSemantics,
    frames: Scratch<Frame<'a>>,
}

impl<'a> Walk<'a> {
    fn start(&mut self, point: Endpoint, budget: &WorkBudget) -> Result<(), QueryStop> {
        self.frames.push(
            Frame {
                point,
                tail: None,
                edges: None,
                emitted: false,
            },
            budget,
        )
    }

    fn next(&mut self, budget: &mut WorkBudget) -> Result<WalkStep, PullError> {
        while let Some(depth) = self.frames.len().checked_sub(1) {
            let frame = &mut self.frames[depth];
            if !frame.emitted {
                frame.emitted = true;
                if depth >= self.min {
                    budget.charge(1)?;
                    return Ok(WalkStep::Path(Path {
                        meeting: frame.point,
                        tail: frame.tail.clone(),
                    }));
                }
            }
            if depth == self.max {
                self.frames.pop();
                continue;
            }
            let point = frame.point;
            if frame.edges.is_none() {
                frame.edges = Some(if let Some(lookup) = self.lookup {
                    self.engine.lookup(
                        self.relation,
                        lookup,
                        |var| (var == self.entry).then(|| ScalarRef::Inline(point.scalar())),
                        budget,
                    )?
                } else {
                    self.engine.open(self.relation, budget)?
                });
            }
            let edges = frame.edges.as_mut().expect("expansion adjacency is open");
            match edges.pull(budget)? {
                RowStep::Row(edge) => {
                    budget.charge(1)?;
                    if Endpoint::read(value(edge.row(), self.entry)?) != Some(point) {
                        continue;
                    }
                    let Some(exit) = Endpoint::read(value(edge.row(), self.exit)?) else {
                        continue;
                    };
                    if self.semantics == PathSemantics::Simple {
                        budget.charge(self.frames.len())?;
                        if self.frames.iter().any(|frame| frame.point == exit) {
                            continue;
                        }
                    }
                    let previous = self.frames[depth].tail.clone();
                    let memory = budget.reserve(size_of::<Link>() + 2 * size_of::<usize>())?;
                    self.frames.push(
                        Frame {
                            point: exit,
                            tail: Some(Rc::new(Link {
                                previous,
                                prior_point: point,
                                edge,
                                _memory: memory,
                            })),
                            edges: None,
                            emitted: false,
                        },
                        budget,
                    )?;
                }
                RowStep::Exhausted => {
                    self.frames.pop();
                }
                RowStep::Stopped(stop) => return Ok(WalkStep::Stopped(stop)),
            }
        }
        Ok(WalkStep::Exhausted)
    }
}

#[derive(Clone, Copy)]
struct Expand<'a> {
    engine: Engine<'a>,
    plan: &'a PhysicalRowPlan,
    expansion: Expansion,
}

impl<'a> Expand<'a> {
    fn seed(self, budget: &mut WorkBudget) -> Result<Pull<'a>, PullError> {
        self.engine.open(&self.plan.inputs()[0], budget)
    }

    fn walk(
        self,
        lookup: Option<&'a RowLookup>,
        reverse: bool,
        (min, max): (usize, usize),
    ) -> Walk<'a> {
        let expansion = self.expansion;
        let (entry, exit) = match (expansion.direction, reverse) {
            (Direction::Forward, false) | (Direction::Reverse, true) => {
                (expansion.from, expansion.to)
            }
            _ => (expansion.to, expansion.from),
        };
        Walk {
            engine: self.engine,
            relation: &self.plan.inputs()[1],
            lookup,
            entry,
            exit,
            min,
            max,
            semantics: expansion.paths,
            frames: Scratch::default(),
        }
    }

    fn result(
        self,
        seed: &PulledRow,
        endpoint: Endpoint,
        forward: Option<&Path>,
        reverse: Option<&Path>,
        budget: &mut WorkBudget,
    ) -> Result<RowStep, PullError> {
        let mut proof = seed.proof.clone();
        let mut id = Identity::new(IdentityDomain::Path, budget)?;
        id.row(seed.row().identity(), budget)?;
        let mut ordered = Scratch::default();
        if let Some(path) = forward {
            for link in path.links() {
                budget.charge(1)?;
                ordered.push(link, budget)?;
            }
        }
        for link in ordered
            .iter()
            .rev()
            .copied()
            .chain(reverse.into_iter().flat_map(Path::links))
        {
            budget.charge(1)?;
            id.row(link.edge.row().identity(), budget)?;
            proof = proof.then(link.edge.proof.clone(), budget)?;
        }
        let mut output = ProjectedRow::new(self.plan.contract(), budget)?.with_proof(proof);
        for field in self.plan.contract().shape().fields() {
            budget.charge(1)?;
            if field.var() == self.expansion.endpoint {
                output.push(&endpoint.scalar())?;
            } else {
                output.push(value(seed.row(), field.var())?)?;
            }
        }
        Ok(RowStep::Row(output.derived(&id)?))
    }

    fn forward(
        self,
        lookup: Option<&'a RowLookup>,
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        let mut seeds = self.seed(budget)?;
        let mut walk = self.walk(lookup, false, self.expansion.depth.bounds());
        let mut current: Option<PulledRow> = None;
        Pull::new(
            move |budget: &mut WorkBudget| loop {
                if let Some(seed) = &current {
                    match walk.next(budget)? {
                        WalkStep::Path(path) => {
                            return self.result(seed, path.meeting, Some(&path), None, budget)
                        }
                        WalkStep::Stopped(stop) => return Ok(RowStep::Stopped(stop)),
                        WalkStep::Exhausted => current = None,
                    }
                }
                let step = seeds.pull(budget)?;
                let RowStep::Row(seed) = step else {
                    return Ok(step);
                };
                if let Some(point) = Endpoint::read(value(seed.row(), self.expansion.seed)?) {
                    walk.start(point, budget)?;
                    current = Some(seed);
                }
            },
            budget,
        )
    }

    fn reverse(
        self,
        terminal: Endpoint,
        lookup: &'a RowLookup,
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        let mut walk = self.walk(Some(lookup), true, self.expansion.depth.bounds());
        walk.start(terminal, budget)?;
        let mut probe = None;
        Pull::new(
            move |budget: &mut WorkBudget| loop {
                if probe.is_none() {
                    match walk.next(budget)? {
                        WalkStep::Path(path) => probe = Some((path, self.seed(budget)?)),
                        WalkStep::Exhausted => return Ok(RowStep::Exhausted),
                        WalkStep::Stopped(stop) => return Ok(RowStep::Stopped(stop)),
                    }
                }
                let (path, seeds) = probe.as_mut().expect("reverse seed probe is open");
                match seeds.pull(budget)? {
                    RowStep::Row(seed) => {
                        budget.charge(1)?;
                        if Endpoint::read(value(seed.row(), self.expansion.seed)?)
                            == Some(path.meeting)
                        {
                            return self.result(&seed, terminal, None, Some(path), budget);
                        }
                    }
                    RowStep::Exhausted => probe = None,
                    step @ RowStep::Stopped(_) => return Ok(step),
                }
            },
            budget,
        )
    }

    fn split(
        self,
        terminal: Endpoint,
        seed: &'a RowLookup,
        reverse: &'a RowLookup,
        depth: usize,
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        let (min, max) = self.expansion.depth.bounds();
        if depth == 0 || depth >= min {
            return Err(QueryFault::InvalidStrategy.into());
        }
        let mut reverse = self.walk(Some(reverse), true, (min - depth, max - depth));
        reverse.start(terminal, budget)?;
        let mut build = Some(reverse);
        let mut table = Table::<Path>::default();
        let mut seeds = self.seed(budget)?;
        let mut forward = self.walk(Some(seed), false, (depth, depth));
        let mut current: Option<PulledRow> = None;
        let mut probe: Option<(Path, u64, usize)> = None;
        Pull::new(
            move |budget: &mut WorkBudget| {
                if let Some(mut reverse) = build.take() {
                    loop {
                        match reverse.next(budget)? {
                            WalkStep::Path(path) => {
                                let hash = table.hash([path.meeting]);
                                table.insert(hash, path, budget)?;
                            }
                            WalkStep::Exhausted => break,
                            WalkStep::Stopped(stop) => return Ok(RowStep::Stopped(stop)),
                        }
                    }
                }
                if table.is_empty() {
                    return Ok(RowStep::Exhausted);
                }
                loop {
                    if let Some((front, hash, next)) = &mut probe {
                        while let Some(index) = table.next(next, *hash, budget)? {
                            let back = table.get(index);
                            budget.charge(1)?;
                            if front.meeting == back.meeting
                                && (self.expansion.paths == PathSemantics::Walk
                                    || front.disjoint(back, budget)?)
                            {
                                let seed = current.as_ref().expect("split seed is retained");
                                return self.result(
                                    seed,
                                    terminal,
                                    Some(front),
                                    Some(back),
                                    budget,
                                );
                            }
                        }
                        probe = None;
                    }
                    if current.is_some() {
                        match forward.next(budget)? {
                            WalkStep::Path(path) => {
                                let hash = table.hash([path.meeting]);
                                probe = Some((path, hash, table.head(hash)));
                                continue;
                            }
                            WalkStep::Stopped(stop) => return Ok(RowStep::Stopped(stop)),
                            WalkStep::Exhausted => current = None,
                        }
                    }
                    let step = seeds.pull(budget)?;
                    let RowStep::Row(seed) = step else {
                        return Ok(step);
                    };
                    if let Some(point) = Endpoint::read(value(seed.row(), self.expansion.seed)?) {
                        forward.start(point, budget)?;
                        current = Some(seed);
                    }
                }
            },
            budget,
        )
    }
}
