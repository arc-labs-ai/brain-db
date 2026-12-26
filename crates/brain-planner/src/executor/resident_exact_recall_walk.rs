//! The graph walk of a cue's relation chain: from each bound subject, over
//! live claims, one relation at a time, to the value the chain ends on.
//!
//! The walk reads stored structure only. Each expansion is one index range,
//! one relation sense at one end of one entity, and never memory text. Its
//! depth is the number of relations the planner bound; its breadth is what
//! the recall's graph row allowance and the request deadline leave: each
//! depth may spend its equal share of the rows left, states expand best
//! first, and a state that does not fit is counted as pruned. The order the
//! chain's pending relations are taken in comes from the graph, never from
//! the cue's word order.
//!
//! A path's score is the product of its edges' support, each edge the
//! claim's confidence times `sources / (sources + 1)` over its admitted
//! citing memories (a claim stated directly counts as its own source). It
//! says how well stored evidence supports the path, not how similar the path
//! is to the cue. A walk never votes in rank fusion.

use std::collections::HashMap;
use std::time::Duration;

use brain_core::{EntityId, MemoryId, PredicateId, StatementId};
use brain_metadata::{RefusalCounts, StepEdge, StepEnd, StepFar, StepOutcome};
use brain_protocol::MAX_PATH_EDGES;

use crate::plan::recall::{
    AnswerTypeCandidate, ChainAnchor, ChainAnswer, RelationChain, SlotResolution, StepEnds,
};

/// The stored graph a walk reads, and the clock it reads it against.
pub trait WalkGraph {
    type Error;

    /// The live claims under `sense` holding `entity` at `end`, at most
    /// `take` index rows: one range read.
    fn step(
        &mut self,
        entity: EntityId,
        sense: PredicateId,
        end: StepEnd,
        take: u32,
        out: &mut Vec<StepEdge>,
    ) -> Result<StepOutcome, Self::Error>;

    /// Whether `entity` is of one of `classes`.
    fn of_class(
        &mut self,
        entity: EntityId,
        classes: &[AnswerTypeCandidate],
    ) -> Result<bool, Self::Error>;

    /// Whether the spellings of `bridge` in two evidence memories agree;
    /// `None` when either memory does not spell it.
    fn bridge_agrees(
        &mut self,
        bridge: EntityId,
        before: MemoryId,
        after: MemoryId,
    ) -> Result<Option<bool>, Self::Error>;

    /// Time left before the request's deadline.
    fn time_left(&mut self) -> Duration;
}

/// What a walk may spend: index rows, the event window its last relation
/// must fall in, and the time it keeps for one more read before the
/// deadline until it has measured one.
#[derive(Clone, Copy, Debug)]
pub struct WalkLimits {
    pub rows: u32,
    pub event_from_unix_nanos: Option<u64>,
    pub first_reserve: Duration,
    pub max_paths: usize,
}

/// Why a walk, or a path, stopped short.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkStop {
    Deadline,
    Rows,
    NoEdge,
    KindMismatch,
}

/// One claim a path crossed.
#[derive(Clone, Debug, PartialEq)]
pub struct PathEdge {
    statement: StatementId,
    predicate: PredicateId,
    end: StepEnd,
    from: EntityId,
    to: StepFar,
    evidence: Vec<MemoryId>,
    truncated: bool,
}

impl PathEdge {
    #[must_use]
    pub const fn statement(&self) -> StatementId {
        self.statement
    }

    #[must_use]
    pub const fn predicate(&self) -> PredicateId {
        self.predicate
    }

    /// The end of the claim `from` holds: `Subject` reads the claim forward.
    #[must_use]
    pub const fn end(&self) -> StepEnd {
        self.end
    }

    #[must_use]
    pub const fn from(&self) -> EntityId {
        self.from
    }

    #[must_use]
    pub const fn to(&self) -> &StepFar {
        &self.to
    }

    /// The claim's first admitted citing memories, in source order.
    #[must_use]
    pub fn evidence(&self) -> &[MemoryId] {
        &self.evidence
    }

    /// The edge came from a range read to its share with rows left unread.
    #[must_use]
    pub const fn truncated(&self) -> bool {
        self.truncated
    }
}

/// Whether a path took every relation of the chain.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WalkCompletion {
    Complete,
    Partial { reached: u8, of: u8, stop: WalkStop },
}

/// One path a walk found.
#[derive(Clone, Debug, PartialEq)]
pub struct WalkPath {
    anchor: ChainAnchor,
    edges: Vec<PathEdge>,
    completion: WalkCompletion,
    score: f64,
}

impl WalkPath {
    #[must_use]
    pub const fn anchor(&self) -> ChainAnchor {
        self.anchor
    }

    #[must_use]
    pub fn edges(&self) -> &[PathEdge] {
        &self.edges
    }

    #[must_use]
    pub const fn completion(&self) -> WalkCompletion {
        self.completion
    }

    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.completion == WalkCompletion::Complete
    }

    #[must_use]
    pub const fn score(&self) -> f64 {
        self.score
    }

    /// The far end of the last edge of a complete path.
    #[must_use]
    pub fn answer(&self) -> Option<&StepFar> {
        self.is_complete()
            .then(|| self.edges.last().map(PathEdge::to))
            .flatten()
    }

    #[must_use]
    pub fn truncated_steps(&self) -> usize {
        self.edges.iter().filter(|edge| edge.truncated).count()
    }

    /// The memories that place this path's evidence on the page: the first
    /// admitted evidence memory of each edge, last edge first, each once.
    #[must_use]
    pub fn reserved_memories(&self) -> Vec<MemoryId> {
        let mut memories = Vec::new();
        for edge in self.edges.iter().rev() {
            if let Some(&memory) = edge.evidence.first() {
                if !memories.contains(&memory) {
                    memories.push(memory);
                }
            }
        }
        memories
    }
}

/// What one depth of a walk spent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkDepth {
    pub rows_allowed: u32,
    pub rows_read: u32,
    pub states_expanded: u32,
    pub pruned: u32,
    pub truncated: u32,
}

/// Everything a walk found, and what it cost.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct WalkReport {
    paths: Vec<WalkPath>,
    depths: Vec<WalkDepth>,
    refused: RefusalCounts,
    out_of_window: u32,
    cycles_skipped: u32,
    witness_rejects: u32,
    stop: Option<(WalkStop, u8)>,
    reads: u32,
    rows: u32,
    elapsed: Duration,
    slowest_read: Duration,
}

impl WalkReport {
    /// Complete paths by descending score, then, only when none is
    /// complete, the deepest partial paths by descending score.
    #[must_use]
    pub fn paths(&self) -> &[WalkPath] {
        &self.paths
    }

    #[must_use]
    pub fn depths(&self) -> &[WalkDepth] {
        &self.depths
    }

    #[must_use]
    pub const fn refused(&self) -> RefusalCounts {
        self.refused
    }

    #[must_use]
    pub const fn out_of_window(&self) -> u32 {
        self.out_of_window
    }

    #[must_use]
    pub const fn cycles_skipped(&self) -> u32 {
        self.cycles_skipped
    }

    #[must_use]
    pub const fn witness_rejects(&self) -> u32 {
        self.witness_rejects
    }

    /// Why the walk stopped short, and the first depth affected by that stop.
    #[must_use]
    pub const fn stop(&self) -> Option<(WalkStop, u8)> {
        self.stop
    }

    /// Range reads made.
    #[must_use]
    pub const fn reads(&self) -> u32 {
        self.reads
    }

    /// Index rows read across every range.
    #[must_use]
    pub const fn rows(&self) -> u32 {
        self.rows
    }

    #[must_use]
    pub const fn elapsed(&self) -> Duration {
        self.elapsed
    }

    #[must_use]
    pub const fn slowest_read(&self) -> Duration {
        self.slowest_read
    }

    /// The best complete path whose answer is of the asked class.
    #[must_use]
    pub fn answer(&self) -> Option<&WalkPath> {
        self.paths.iter().find(|path| path.is_complete())
    }
}

/// One walking state: where it stands and how it got there.
#[derive(Clone, Debug)]
struct State {
    at: EntityId,
    anchor: usize,
    edges: Vec<PathEdge>,
    used: u64,
    score: f64,
}

impl State {
    fn visits(&self, entity: EntityId) -> bool {
        self.edges.first().map_or(self.at == entity, |first| {
            first.from == entity
                || self
                    .edges
                    .iter()
                    .any(|edge| edge.to == StepFar::Entity(entity))
        })
    }
}

/// Walks `chain` over `graph` within `limits`.
///
/// # Errors
/// The graph's read errors.
pub fn walk<G: WalkGraph>(
    graph: &mut G,
    chain: &RelationChain,
    limits: WalkLimits,
) -> Result<WalkReport, G::Error> {
    let depth = chain.depth();
    if depth > MAX_PATH_EDGES || chain.anchors().is_empty() {
        return Ok(WalkReport::default());
    }
    let classes = match chain.answer() {
        ChainAnswer::Any | ChainAnswer::Class(SlotResolution::Unknown) => None,
        ChainAnswer::Class(SlotResolution::Resolved(class)) => Some(vec![*class]),
        ChainAnswer::Class(SlotResolution::Ambiguous(classes)) => Some(classes.clone()),
    };
    let started = graph.time_left();
    let mut walker = Walker {
        graph,
        chain,
        all: (1_u64 << depth) - 1,
        classes,
        limits,
        reserve: limits.first_reserve,
        report: WalkReport::default(),
        rows_left: limits.rows,
        rows_truncated_at: None,
        buffer: Vec::new(),
        complete: Vec::new(),
        mismatched: Vec::new(),
    };
    let mut frontier: Vec<State> = chain
        .anchors()
        .iter()
        .enumerate()
        .map(|(anchor, start)| State {
            at: start.entity(),
            anchor,
            edges: Vec::new(),
            used: 0,
            score: 1.0,
        })
        .collect();
    let mut deepest: Vec<State> = Vec::new();
    for level in 1..=depth {
        frontier = walker.expand(&frontier, level, depth)?;
        if !frontier.is_empty() {
            deepest.clone_from(&frontier);
        }
        if walker.report.stop.is_some() {
            break;
        }
        if frontier.is_empty() {
            if walker.complete.is_empty() && walker.mismatched.is_empty() {
                walker.report.stop = Some((WalkStop::NoEdge, level_u8(level)));
            }
            break;
        }
    }
    let elapsed = started.saturating_sub(walker.graph.time_left());
    let Walker {
        mut report,
        rows_truncated_at,
        complete,
        mismatched,
        ..
    } = walker;
    report.elapsed = elapsed;
    if let Some(depth) = rows_truncated_at {
        if !matches!(report.stop, Some((WalkStop::Deadline, _))) {
            report.stop = Some((WalkStop::Rows, depth));
        }
    }
    report.paths = finish(
        chain,
        depth,
        (complete, mismatched, deepest),
        report.stop,
        limits.max_paths,
    );
    Ok(report)
}

struct Walker<'g, 'c, G> {
    graph: &'g mut G,
    chain: &'c RelationChain,
    all: u64,
    classes: Option<Vec<AnswerTypeCandidate>>,
    limits: WalkLimits,
    reserve: Duration,
    report: WalkReport,
    rows_left: u32,
    rows_truncated_at: Option<u8>,
    buffer: Vec<StepEdge>,
    complete: Vec<State>,
    mismatched: Vec<State>,
}

impl<G: WalkGraph> Walker<'_, '_, G> {
    /// Expands `frontier` (best first) by one relation, within this depth's
    /// share of the rows left; returns the states that still have relations
    /// to take, the best per (entity, relations taken, anchor).
    fn expand(
        &mut self,
        frontier: &[State],
        level: usize,
        depth: usize,
    ) -> Result<Vec<State>, G::Error> {
        let steps_left = u32::try_from(depth - level + 1).unwrap_or(u32::MAX);
        let depth_number = level_u8(level);
        let allowed = self.rows_left / steps_left;
        let mut depth_left = allowed;
        let mut stats = WalkDepth {
            rows_allowed: allowed,
            ..WalkDepth::default()
        };
        let mut next: HashMap<(EntityId, u64, usize), State> = HashMap::new();
        for (position, state) in frontier.iter().enumerate() {
            let waiting = u32::try_from(frontier.len() - position).unwrap_or(u32::MAX);
            if depth_left == 0 {
                stats.pruned += waiting;
                self.rows_truncated_at.get_or_insert(depth_number);
                break;
            }
            let reads = self.reads_of(state);
            let mut state_left = (depth_left / waiting).max(1);
            stats.states_expanded += 1;
            for (index, &(bit, sense, end)) in reads.iter().enumerate() {
                if state_left == 0 {
                    self.rows_truncated_at.get_or_insert(depth_number);
                    break;
                }
                let reads_left = u32::try_from(reads.len() - index).unwrap_or(u32::MAX);
                let take = (state_left / reads_left).max(1);
                let Some(outcome) = self.read(state.at, sense, end, take)? else {
                    self.report.stop = Some((WalkStop::Deadline, depth_number));
                    break;
                };
                stats.rows_read += outcome.rows;
                state_left = state_left.saturating_sub(outcome.rows);
                depth_left = depth_left.saturating_sub(outcome.rows);
                if outcome.more {
                    stats.truncated += 1;
                    self.rows_truncated_at.get_or_insert(depth_number);
                }
                let edges = std::mem::take(&mut self.buffer);
                for edge in &edges {
                    if let Some(reached) = self.extend(state, edge, end, outcome.more, bit)? {
                        let key = (reached.at, reached.used, reached.anchor);
                        match next.get(&key) {
                            Some(kept) if kept.score >= reached.score => {}
                            _ => {
                                next.insert(key, reached);
                            }
                        }
                    }
                }
                self.buffer = edges;
            }
            if self.report.stop.is_some() {
                stats.pruned += waiting - 1;
                break;
            }
        }
        self.report.depths.push(stats);
        let mut next: Vec<State> = next.into_values().collect();
        order(&mut next);
        Ok(next)
    }

    /// Every range a state may read next: each sense of each step it has not
    /// taken, at each end the step's entity may hold.
    fn reads_of(&self, state: &State) -> Vec<(u64, PredicateId, StepEnd)> {
        let mut reads = Vec::new();
        for (bit, senses, direction) in self.chain.steps(state.used) {
            for &sense in senses {
                for &end in ends(direction) {
                    reads.push((bit, sense, end));
                }
            }
        }
        reads
    }

    /// One range read into the buffer, or `None` when the deadline leaves
    /// less than the slowest read so far.
    fn read(
        &mut self,
        entity: EntityId,
        sense: PredicateId,
        end: StepEnd,
        take: u32,
    ) -> Result<Option<StepOutcome>, G::Error> {
        let before = self.graph.time_left();
        if before <= self.reserve {
            return Ok(None);
        }
        self.buffer.clear();
        let outcome = self
            .graph
            .step(entity, sense, end, take, &mut self.buffer)?;
        let spent = before.saturating_sub(self.graph.time_left());
        self.report.slowest_read = self.report.slowest_read.max(spent);
        self.reserve = self.limits.first_reserve.max(self.report.slowest_read);
        self.report.reads += 1;
        self.report.rows += outcome.rows;
        self.rows_left = self.rows_left.saturating_sub(outcome.rows);
        self.report.refused.add(outcome.refused);
        Ok(Some(outcome))
    }

    /// The state `edge` takes `state` to, or `None` when the edge revisits
    /// an entity of the path, its bridge spellings disagree, or it ends the
    /// chain outside the event window. A state that takes the chain's last
    /// relation is kept aside as complete, or as mismatched when its entity
    /// is not of the asked class, and continues nowhere.
    fn extend(
        &mut self,
        state: &State,
        edge: &StepEdge,
        end: StepEnd,
        truncated: bool,
        bit: u64,
    ) -> Result<Option<State>, G::Error> {
        if let StepFar::Entity(far) = edge.far() {
            if state.visits(*far) {
                self.report.cycles_skipped += 1;
                return Ok(None);
            }
        }
        if let (Some(previous), Some(&after)) = (state.edges.last(), edge.evidence().first()) {
            if let Some(&before) = previous.evidence.first() {
                if self.graph.bridge_agrees(state.at, before, after)? == Some(false) {
                    self.report.witness_rejects += 1;
                    return Ok(None);
                }
            }
        }
        let used = state.used | bit;
        let terminal = used == self.all;
        if terminal
            && edge.event_at_unix_nanos().is_some_and(|at| {
                self.limits
                    .event_from_unix_nanos
                    .is_some_and(|from| at < from)
            })
        {
            self.report.out_of_window += 1;
            return Ok(None);
        }
        let StepFar::Entity(far) = edge.far() else {
            if terminal {
                self.complete
                    .push(state.then(edge, end, truncated, used, state.at));
            }
            return Ok(None);
        };
        let reached = state.then(edge, end, truncated, used, *far);
        if !terminal {
            return Ok(Some(reached));
        }
        let matches = match &self.classes {
            Some(classes) => self.graph.of_class(*far, classes)?,
            None => true,
        };
        if matches {
            self.complete.push(reached);
        } else {
            self.mismatched.push(reached);
        }
        Ok(None)
    }
}

impl State {
    fn then(
        &self,
        edge: &StepEdge,
        end: StepEnd,
        truncated: bool,
        used: u64,
        at: EntityId,
    ) -> Self {
        let mut edges = self.edges.clone();
        edges.push(PathEdge {
            statement: edge.statement(),
            predicate: edge.predicate(),
            end,
            from: self.at,
            to: edge.far().clone(),
            evidence: edge.evidence().to_vec(),
            truncated,
        });
        Self {
            at,
            anchor: self.anchor,
            edges,
            used,
            score: self.score * weight(edge),
        }
    }
}

/// An edge's support: the claim's confidence times `s / (s + 1)` over its
/// admitted citing memories, a claim stated directly counting as one.
fn weight(edge: &StepEdge) -> f64 {
    let sources = f64::from(edge.sources().max(1));
    f64::from(edge.confidence().clamp(0.0, 1.0)) * sources / (sources + 1.0)
}

/// The ends a step's entity may hold.
fn ends(ends: StepEnds) -> &'static [StepEnd] {
    match ends {
        StepEnds::Subject => &[StepEnd::Subject],
        StepEnds::Object => &[StepEnd::Object],
        StepEnds::Either => &[StepEnd::Subject, StepEnd::Object],
    }
}

/// Best first; ties broken by stored identity so a walk is repeatable.
fn order(states: &mut [State]) {
    states.sort_by(|left, right| {
        right
            .score
            .total_cmp(&left.score)
            .then_with(|| left.anchor.cmp(&right.anchor))
            .then_with(|| left.at.to_bytes().cmp(&right.at.to_bytes()))
            .then_with(|| left.used.cmp(&right.used))
    });
}

fn level_u8(level: usize) -> u8 {
    u8::try_from(level).unwrap_or(u8::MAX)
}

/// The paths a walk reports: complete paths by descending score; when none
/// is complete, the terminals of another class, else the deepest states the
/// walk reached, by descending score.
fn finish(
    chain: &RelationChain,
    depth: usize,
    (mut complete, mismatched, deepest): (Vec<State>, Vec<State>, Vec<State>),
    stop: Option<(WalkStop, u8)>,
    max_paths: usize,
) -> Vec<WalkPath> {
    let of = level_u8(depth);
    let path = |state: State, completion| WalkPath {
        anchor: chain.anchors()[state.anchor],
        edges: state.edges,
        completion,
        score: state.score,
    };
    if !complete.is_empty() {
        order(&mut complete);
        return complete
            .into_iter()
            .take(max_paths)
            .map(|state| path(state, WalkCompletion::Complete))
            .collect();
    }
    let stop = stop.map_or(WalkStop::NoEdge, |(stop, _)| stop);
    let mut partial: Vec<(State, WalkStop)> = mismatched
        .into_iter()
        .map(|state| (state, WalkStop::KindMismatch))
        .collect();
    let reached = deepest
        .iter()
        .map(|state| state.edges.len())
        .max()
        .unwrap_or(0);
    if partial.is_empty() {
        partial.extend(
            deepest
                .into_iter()
                .filter(|state| reached > 0 && state.edges.len() == reached)
                .map(|state| (state, stop)),
        );
    }
    partial.sort_by(|(left, _), (right, _)| {
        right
            .edges
            .len()
            .cmp(&left.edges.len())
            .then_with(|| right.score.total_cmp(&left.score))
    });
    partial
        .into_iter()
        .take(max_paths)
        .map(|(state, stop)| {
            let reached = level_u8(state.edges.len());
            path(state, WalkCompletion::Partial { reached, of, stop })
        })
        .collect()
}

#[cfg(test)]
#[path = "resident_exact_recall_walk_tests.rs"]
mod tests;
