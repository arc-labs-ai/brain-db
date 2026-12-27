use std::mem::size_of;
use std::rc::Rc;

use crate::query::{
    Direction, Expansion, ExpansionAccess, IdentityType, PathSemantics, RowLookup, RowStrategy,
    ScalarType,
};

use super::identity::{Identity, IdentityDomain};
use super::runner::{payload_bytes, value, Engine, Pull, ScalarRef};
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
            expand.reverse(terminal, lookup, budget)
        }
        RowStrategy::Expand(ExpansionAccess::Split {
            terminal,
            seed,
            reverse,
            seed_depth,
        }) => expand.split((terminal, seed, reverse, *seed_depth), budget),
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

    fn scalar(self) -> Scalar {
        Scalar::Identity(self.0, self.1)
    }
}

#[derive(Clone, Copy)]
enum Point<'a> {
    Identity(Endpoint),
    BoundLiteral(&'a Scalar),
    EdgeLiteral,
}

impl<'a> Point<'a> {
    fn bound(value: &'a Scalar) -> Result<Self, PullError> {
        value.require_derived()?;
        Ok(Endpoint::read(value).map_or(Self::BoundLiteral(value), Self::Identity))
    }

    fn identity(self) -> Option<Endpoint> {
        match self {
            Self::Identity(id) => Some(id),
            _ => None,
        }
    }

    fn probe(self) -> ScalarRef<'a> {
        match self {
            Self::Identity(id) => ScalarRef::Inline(id.scalar()),
            Self::BoundLiteral(value) => ScalarRef::Borrowed(value),
            Self::EdgeLiteral => unreachable!("literal expansion endpoints are terminal"),
        }
    }
}

struct Link {
    previous: Option<Rc<Link>>,
    prior_point: Option<Endpoint>,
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
    point: Point<'a>,
    tail: Option<Rc<Link>>,
    edges: Option<Pull<'a>>,
    emitted: bool,
}

struct Path<'a> {
    point: Point<'a>,
    tail: Option<Rc<Link>>,
}

impl Path<'_> {
    fn links(&self) -> impl Iterator<Item = &Link> {
        std::iter::successors(self.tail.as_deref(), |link| link.previous.as_deref())
    }

    fn disjoint(&self, other: &Self, budget: &mut WorkBudget) -> Result<bool, PullError> {
        for left in self.links() {
            for right in other.links() {
                budget.charge(1)?;
                if left.prior_point.is_some() && left.prior_point == right.prior_point {
                    return Ok(false);
                }
            }
        }
        Ok(true)
    }
}

enum WalkStep<'a> {
    Path(Path<'a>),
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
    fn start(&mut self, point: Point<'a>, budget: &WorkBudget) -> Result<(), QueryStop> {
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

    fn next(&mut self, budget: &mut WorkBudget) -> Result<WalkStep<'a>, PullError> {
        while let Some(depth) = self.frames.len().checked_sub(1) {
            let frame = &mut self.frames[depth];
            if !frame.emitted {
                frame.emitted = true;
                if depth >= self.min {
                    budget.charge(1)?;
                    return Ok(WalkStep::Path(Path {
                        point: frame.point,
                        tail: frame.tail.clone(),
                    }));
                }
            }
            if depth == self.max || matches!(frame.point, Point::EdgeLiteral) {
                self.frames.pop();
                continue;
            }
            let point = frame.point;
            if frame.edges.is_none() {
                frame.edges = Some(if let Some(lookup) = self.lookup {
                    self.engine.lookup(
                        self.relation,
                        lookup,
                        |var| (var == self.entry).then(|| point.probe()),
                        budget,
                    )?
                } else {
                    self.engine.open(self.relation, budget)?
                });
            }
            let edges = frame.edges.as_mut().expect("expansion adjacency is open");
            match edges.pull(budget)? {
                RowStep::Row(edge) => {
                    let entry = value(edge.row(), self.entry)?;
                    let current = point.probe();
                    budget.charge(
                        payload_bytes(entry)
                            .min(payload_bytes(current.as_ref()))
                            .saturating_add(1),
                    )?;
                    if entry != current.as_ref() {
                        continue;
                    }
                    let exit = value(edge.row(), self.exit)?;
                    if exit.is_null() && matches!(exit.scalar_type(), ScalarType::Identity(_)) {
                        continue;
                    }
                    exit.require_derived()?;
                    let exit = Endpoint::read(exit).map_or(Point::EdgeLiteral, Point::Identity);
                    if self.semantics == PathSemantics::Simple && exit.identity().is_some() {
                        budget.charge(self.frames.len())?;
                        if self
                            .frames
                            .iter()
                            .any(|frame| frame.point.identity() == exit.identity())
                        {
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
                                prior_point: point.identity(),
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
        endpoint: &Scalar,
        forward: Option<&Path<'_>>,
        reverse: Option<&Path<'_>>,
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
                output.push(endpoint)?;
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
                            let endpoint = match path.point {
                                Point::EdgeLiteral => ScalarRef::Borrowed(value(
                                    path.tail
                                        .as_ref()
                                        .expect("literal edge is retained")
                                        .edge
                                        .row(),
                                    walk.exit,
                                )?),
                                point => point.probe(),
                            };
                            return self.result(seed, endpoint.as_ref(), Some(&path), None, budget);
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
                    walk.start(Point::Identity(point), budget)?;
                    current = Some(seed);
                }
            },
            budget,
        )
    }

    fn reverse(
        self,
        terminal: &'a Scalar,
        lookup: &'a RowLookup,
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        let mut walk = self.walk(Some(lookup), true, self.expansion.depth.bounds());
        walk.start(Point::bound(terminal)?, budget)?;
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
                        let point = Endpoint::read(value(seed.row(), self.expansion.seed)?);
                        if point.is_some() && point == path.point.identity() {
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
        (terminal, seed, reverse, depth): (&'a Scalar, &'a RowLookup, &'a RowLookup, usize),
        budget: &mut WorkBudget,
    ) -> Result<Pull<'a>, PullError> {
        let (min, max) = self.expansion.depth.bounds();
        if depth == 0 || depth >= min {
            return Err(QueryFault::InvalidStrategy.into());
        }
        let mut reverse = self.walk(Some(reverse), true, (min - depth, max - depth));
        reverse.start(
            Point::Identity(Endpoint::read(terminal).ok_or(QueryFault::InvalidStrategy)?),
            budget,
        )?;
        let mut build = Some(reverse);
        let mut table = Table::<Path<'a>>::default();
        let mut seeds = self.seed(budget)?;
        let mut forward = self.walk(Some(seed), false, (depth, depth));
        let mut current: Option<PulledRow> = None;
        let mut probe: Option<(Path<'a>, u64, usize)> = None;
        Pull::new(
            move |budget: &mut WorkBudget| {
                if let Some(mut reverse) = build.take() {
                    loop {
                        match reverse.next(budget)? {
                            WalkStep::Path(path) => {
                                let hash = table.hash([path.point.identity()]);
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
                            if front.point.identity().is_some()
                                && front.point.identity() == back.point.identity()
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
                                let hash = table.hash([path.point.identity()]);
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
                        forward.start(Point::Identity(point), budget)?;
                        current = Some(seed);
                    }
                }
            },
            budget,
        )
    }
}
