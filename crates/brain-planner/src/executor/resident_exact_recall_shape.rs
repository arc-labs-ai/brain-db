//! The shape of a cue recall, and the page it bounds: shape → bound → cap.
//!
//! Every cue recall decides how much memory belongs to its question before
//! the caller's page size is applied:
//!
//! 1. **Shape.** The answer is `single`, `multi` or `none`. Evidence
//!    cardinality follows the facts the planner's typed intent needs
//!    ([`EvidenceNeed`]), never the cardinality of the answer value. An
//!    answer that combines facts (the cue binds several entities, or the
//!    intent is a set, an aggregate, a path, or a state bounded in time) is
//!    `multi`: evidence for every operand, however many of them one memory
//!    mentions. A lookup of one attribute of one bound entity is `single`
//!    only on a bound fact: a member claim holding the entity in a role
//!    under the relation the cue binds, or the intent's proof, which placed
//!    exactly such a claim. Otherwise the evidence decides the shape, from
//!    the admitted set:
//!    - each retrieval lane is judged on its own raw scores (cosine, term
//!      score, walk score), which measure how well a candidate matches,
//!      where a fused score only records rank. Walking down a lane's scores,
//!      a candidate is admitted while its score lies above the
//!      robust-outlier floor ([`TopicFloor`]) of the lane's other scores;
//!      when those other scores are all one value, while it is at least that
//!      value, since nothing separates it from them; and when it is the
//!      lane's only candidate. The first candidate that is not admitted ends
//!      the lane, unless the other scores at that candidate have no
//!      measurable spread ([`TopicFloor::spread`]: none of them lies outside
//!      their central band), in which case the floor cannot separate it and
//!      the lane ends nowhere: that candidate and every one after it are
//!      still admitted, as unjudged. A candidate admitted by any lane is
//!      admitted, and the recall's relevance judgement can still refute it;
//!      candidates some lane set apart come before those only a lane that
//!      could not judge them admitted;
//!    - a member claim is admitted when membership found its topic above its
//!      entity's floor, its relation bound by the cue or its modality named
//!      by the cue. A claim of an entity whose floor separates nothing is
//!      admitted only when a lane set one of its memories apart.
//!
//!    A lane-admitted memory is exactly bound when a lane reached it through
//!    a structural binding to the cue (an entity, alias, key or claim the cue
//!    resolves to: [`Exact`](super::statements::AdmissionEvidence::Exact)),
//!    and similar otherwise.
//!    With admitted members the answer groups are the member claims, scored
//!    by topic, followed by one group for each exactly bound lane-admitted
//!    memory that backs no member claim, in the lane-admitted order
//!    (candidates some lane set apart, then those admitted unjudged, each
//!    part in weighted order). Such a memory is a competing answer: it is
//!    evidence of the cue's subject as exact as a member claim, and no
//!    member claim accounts for it. Its group carries no score, since a
//!    fused score and a topic score measure different things and never
//!    separate one another's groups. A similar memory never contradicts a
//!    member claim: it forms no group and decides nothing about the shape.
//!    Without admitted members each admitted
//!    lane candidate is its own group, scored by its weighted fused score
//!    with each lane vote ranked at the best rank its lane gave that raw
//!    score: candidates a lane scored alike share their place in it, so only
//!    weighing or another lane can set one of them apart, never its position
//!    in the tie. No group is `none`. With admitted members the answer is
//!    `single` only when every exactly bound lane-admitted memory is
//!    evidence of the top member claim: one in any other group, member or
//!    not, competes with it, and the answer is `multi`. Otherwise one group,
//!    or a top group above the floor of the other groups' scores while those
//!    scores have a measurable spread, is `single`. Anything else is
//!    `multi`: other groups without a measurable spread separate none of the
//!    groups, and another group scoring at least as the top one does, in
//!    whatever place the lane order left it, is not separated from it.
//! 2. **Bound.** The page holds only what the shape admits. `single` holds
//!    the answering group's evidence: the bound fact's memories, the claim's
//!    memories, or the one memory; when the bound intent's proof already
//!    placed the answer's evidence, the ranked page adds nothing. `multi` holds every admitted
//!    member's memories, members by topic first, then every other
//!    lane-admitted memory, in the lane-admitted order. Each memory the
//!    page holds brings, right behind it, the memories of its cell's history that weighing placed
//!    behind it: the earlier claims its current claim displaced, which a
//!    question about the earlier value is answered by. `none` holds nothing.
//!    No other candidate
//!    ever fills the page: a walk answer or an answered-question head is on
//!    the page only when a lane admitted it, and beside an admitted member
//!    it competes with the member only when exactly bound. With a said-at window, the
//!    page's memories said inside it, or evidencing a claim that occurred
//!    inside it, then come before its other memories, each part keeping its
//!    order; each memory's cell history still follows it. This ordering
//!    comes after the shape and the bound and changes neither them nor the
//!    admitted set: it never adds, removes or admits a memory.
//! 3. **Cap.** The caller's page size then keeps the first memories of the
//!    bounded page; it never adds one. Coverage selection applies it.
//!
//! The member claims a `multi` recall lists in its sets are exactly its
//! admitted members.
//!
//! The admitted set is every admitted group's evidence, members by topic
//! first and then every admitted lane candidate, each followed by its cell
//! history, whatever the shape; `none` admits nothing. Every judgement the
//! recall makes about its question reads the admitted set, never the bounded
//! or capped page: relevance is judged over it, and the premise reads its
//! strongest answering memories from it and then from the rest of the
//! weighed candidates in weighted order. The shape and the cap decide only
//! what is returned; a page size never changes a judgement.
//!
//! **Precision.** Scores within computation precision are equal
//! ([`same_score`]): every comparison the shape makes (a lane's uniform
//! scores, a floor, a spread, a group tied with the top) treats them as one
//! score, so numeric noise never decides a shape and a repeated recall
//! shapes the same candidates the same way.

use std::collections::{HashMap, HashSet};

use brain_core::{MemoryId, StatementId};
use brain_index::RankedItemId;

use super::membership::{HeldClaim, Membership, MembershipAdmission, TopicFloor};
use crate::plan::recall::EvidenceNeed;
use crate::retrieval::fusion::FusedItem;
use crate::retrieval::router::Retriever;

/// The rounding steps between the exact value of a shape score and the
/// `f32` the shape compares. A weighted candidate's score is its fused rank
/// score times its weight: the memory's salience at the read time and its
/// usage prior are each narrowed to `f32` once, its withdrawn share is
/// stored as an `f32`, and the weighted score is narrowed to `f32` once
/// more; the products between them are taken in `f64`, whose rounding lies
/// far below these. A raw lane score is one `f32` the lane computed from the
/// same stored inputs every time, so it has no more steps than this.
const SCORE_ROUNDINGS: f32 = 4.0;

/// The relative difference below which two shape scores are equal: each
/// rounding step moves a score by at most half an `f32` epsilon of its
/// magnitude, so two scores of one exact value differ by at most
/// [`SCORE_ROUNDINGS`] epsilons of the larger magnitude.
const SCORE_PRECISION: f32 = SCORE_ROUNDINGS * f32::EPSILON;

/// Whether `left` and `right` are one score: they differ by no more than
/// the precision of their own computation.
#[must_use]
pub fn same_score(left: f32, right: f32) -> bool {
    left == right || (left - right).abs() <= SCORE_PRECISION * left.abs().max(right.abs())
}

/// Whether `score` lies above `bound` by more than computation precision.
#[must_use]
pub fn above(score: f32, bound: f32) -> bool {
    score > bound && !same_score(score, bound)
}

/// How much memory answers a cue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecallShape {
    /// One claim or memory answers it.
    Single,
    /// Several claims or memories answer it.
    Multi,
    /// Nothing the space holds answers it.
    None,
}

impl RecallShape {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Single => "single",
            Self::Multi => "multi",
            Self::None => "none",
        }
    }
}

/// What decided a recall's shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShapeBasis {
    /// The facts the typed intent needs.
    Intent,
    /// The admitted set.
    Evidence,
}

impl ShapeBasis {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Intent => "intent",
            Self::Evidence => "evidence",
        }
    }
}

/// What the plan's typed intent requires of the cue's evidence.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundAnswer {
    /// Nothing typed decides how much evidence answers the cue.
    Open,
    /// The answer combines several facts: never one memory.
    Combined,
    /// A lookup of one attribute of one bound entity; `answered` when the
    /// intent's proof already placed the claim that answers it ahead of the
    /// ranked page.
    Lookup { answered: bool },
}

impl BoundAnswer {
    /// The plan's `need`, `answered` when the bound intent's proof placed
    /// its answer's evidence.
    #[must_use]
    pub const fn new(need: EvidenceNeed, answered: bool) -> Self {
        match need {
            EvidenceNeed::Open => Self::Open,
            EvidenceNeed::Combined => Self::Combined,
            EvidenceNeed::Lookup => Self::Lookup { answered },
        }
    }
}

/// What one recall's shape decided, for its trace and metrics.
#[derive(Clone, Debug, PartialEq)]
pub struct ShapeAccount {
    shape: RecallShape,
    basis: ShapeBasis,
    lane_candidates: u64,
    lane_admitted: u64,
    lanes: Vec<LaneFloor>,
    member_groups: u64,
    admitted: u64,
    capped: u64,
}

impl ShapeAccount {
    #[must_use]
    pub const fn shape(&self) -> RecallShape {
        self.shape
    }

    #[must_use]
    pub const fn basis(&self) -> ShapeBasis {
        self.basis
    }

    /// Weighted candidates at least one lane voted for.
    #[must_use]
    pub const fn lane_candidates(&self) -> u64 {
        self.lane_candidates
    }

    /// Lane candidates above the relevance floor.
    #[must_use]
    pub const fn lane_admitted(&self) -> u64 {
        self.lane_admitted
    }

    /// Each lane's judgement, in lane order.
    #[must_use]
    pub fn lanes(&self) -> &[LaneFloor] {
        &self.lanes
    }

    /// The floor `retriever`'s first candidate not admitted lay at or
    /// below; `None` when the lane voted for nothing or admitted every
    /// candidate.
    #[must_use]
    pub fn relevance_floor(&self, retriever: Retriever) -> Option<f32> {
        self.lanes
            .iter()
            .find(|lane| lane.retriever == retriever)
            .and_then(|lane| lane.floor)
    }

    /// Admitted member claims.
    #[must_use]
    pub const fn member_groups(&self) -> u64 {
        self.member_groups
    }

    /// Memories the bounded page holds, before the cap.
    #[must_use]
    pub const fn admitted(&self) -> u64 {
        self.admitted
    }

    /// Bounded memories the cap left off the page.
    #[must_use]
    pub const fn capped(&self) -> u64 {
        self.capped
    }

    /// Records that the cap kept `page` of the bounded memories.
    pub fn cap(&mut self, page: usize) {
        self.capped = self.admitted.saturating_sub(page as u64);
    }
}

/// How the lanes reached their candidates, beyond what their votes carry.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LaneReach {
    exactly_bound: HashSet<MemoryId>,
}

impl LaneReach {
    /// `exactly_bound`: the memories a lane reached through a structural
    /// binding to the cue.
    #[must_use]
    pub fn new(exactly_bound: HashSet<MemoryId>) -> Self {
        Self { exactly_bound }
    }
}

/// One retrieval lane's relevance judgement.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LaneFloor {
    pub retriever: Retriever,
    /// Candidates the lane voted for.
    pub candidates: u64,
    /// Candidates the lane admitted.
    pub admitted: u64,
    /// The floor of the first candidate the lane did not admit.
    pub floor: Option<f32>,
}

/// A recall's bounded page, in page order, with the members its sets list
/// and the admitted set its judgements read.
#[derive(Debug)]
pub struct ShapedPage {
    ranks: Vec<FusedItem>,
    admitted: Vec<MemoryId>,
    listed: HashSet<StatementId>,
    account: ShapeAccount,
}

impl ShapedPage {
    /// The bounded page, most relevant first; the cap keeps its first
    /// memories.
    #[must_use]
    pub fn ranks(&self) -> &[FusedItem] {
        &self.ranks
    }

    /// The admitted set, most relevant first: every memory the shape
    /// admits whatever it bounds the page to. It holds every page memory.
    #[must_use]
    pub fn admitted(&self) -> &[MemoryId] {
        &self.admitted
    }

    /// Whether the recall's sets list `claim`.
    #[must_use]
    pub fn lists(&self, claim: &HeldClaim) -> bool {
        self.listed.contains(&claim.statement)
    }

    #[must_use]
    pub fn account(&self) -> &ShapeAccount {
        &self.account
    }

    #[must_use]
    pub fn into_ranks(self) -> Vec<FusedItem> {
        self.ranks
    }
}

/// One answer group: a member claim's memories or one lane memory, with the
/// score its relevance is judged by.
enum Group {
    /// An admitted member claim's held memories, scored by its topic.
    Member {
        statement: StatementId,
        memories: Vec<MemoryId>,
        topic: Option<f32>,
        /// The claim is under a relation the cue binds: a bound fact.
        bound: bool,
        /// One of its memories is exactly bound and some lane admitted it.
        exact: bool,
    },
    /// An exactly bound lane-admitted memory that backs no member claim. It
    /// carries no score: a fused score never separates topic-scored groups.
    Competing { memory: MemoryId },
    /// A lane-admitted memory of a recall without admitted members, scored
    /// by its untied weighted fused score.
    Lane {
        memory: MemoryId,
        score: f32,
        /// The memory is exactly bound.
        exact: bool,
    },
}

impl Group {
    fn memories(&self) -> &[MemoryId] {
        match self {
            Self::Member { memories, .. } => memories,
            Self::Competing { memory } | Self::Lane { memory, .. } => std::slice::from_ref(memory),
        }
    }

    fn score(&self) -> Option<f32> {
        match self {
            Self::Member { topic, .. } => *topic,
            Self::Competing { .. } => None,
            Self::Lane { score, .. } => Some(*score),
        }
    }

    fn statement(&self) -> Option<StatementId> {
        match self {
            Self::Member { statement, .. } => Some(*statement),
            Self::Competing { .. } | Self::Lane { .. } => None,
        }
    }

    fn bound_fact(&self) -> bool {
        matches!(self, Self::Member { bound: true, .. })
    }

    /// Holds an exactly bound memory some lane admitted.
    fn exact(&self) -> bool {
        match self {
            Self::Member { exact, .. } | Self::Lane { exact, .. } => *exact,
            Self::Competing { .. } => true,
        }
    }
}

/// Shapes and bounds `ranks`, the recall's weighted candidates in weighted
/// order fused with smoothing `rrf_k`, from `membership`, the
/// `(holder, earlier)` cell `history` weighing placed, what the plan
/// bound, and how the lanes reached their candidates (`reach`); the
/// memories `in_window` of the recall's said-at window (empty without one)
/// then lead the bounded page.
#[must_use]
pub fn shape(
    ranks: Vec<FusedItem>,
    membership: Option<&Membership>,
    history: &[(MemoryId, MemoryId)],
    bound: BoundAnswer,
    rrf_k: u32,
    reach: &LaneReach,
    in_window: &HashSet<MemoryId>,
) -> ShapedPage {
    let tie_ranks = tie_ranks(&ranks);
    let lane: Vec<(MemoryId, f32)> = ranks
        .iter()
        .filter(|item| !item.contributing.is_empty())
        .filter_map(|item| match item.id {
            RankedItemId::Memory(id) => Some((id, untied_score(item, &tie_ranks, rrf_k))),
            _ => None,
        })
        .collect();
    let (judged, unjudged, lanes) = admit_lanes(&ranks);
    let lane_admitted: Vec<MemoryId> = lane
        .iter()
        .map(|&(memory, _)| memory)
        .filter(|memory| judged.contains(memory))
        .chain(
            lane.iter()
                .map(|&(memory, _)| memory)
                .filter(|memory| !judged.contains(memory) && unjudged.contains(memory)),
        )
        .collect();
    let exact_admitted: HashSet<MemoryId> = lane_admitted
        .iter()
        .copied()
        .filter(|memory| reach.exactly_bound.contains(memory))
        .collect();
    let held: HashSet<MemoryId> = ranks
        .iter()
        .filter_map(|item| match item.id {
            RankedItemId::Memory(id) => Some(id),
            _ => None,
        })
        .collect();

    let mut member_groups: Vec<Group> = membership
        .into_iter()
        .flat_map(Membership::admitted)
        .filter(|(claim, admission)| {
            *admission != MembershipAdmission::Unseparated
                || claim
                    .citations
                    .iter()
                    .any(|citation| judged.contains(&citation.memory))
        })
        .map(|(claim, admission)| {
            let memories: Vec<MemoryId> = claim
                .citations
                .iter()
                .map(|citation| citation.memory)
                .filter(|memory| held.contains(memory))
                .collect();
            Group::Member {
                bound: admission == MembershipAdmission::SlotBound,
                exact: memories
                    .iter()
                    .any(|memory| exact_admitted.contains(memory)),
                memories,
                topic: claim.topic,
                statement: claim.statement,
            }
        })
        .collect();
    member_groups.sort_by(|left, right| by_score(left.score(), right.score()));
    let member_count = member_groups.len() as u64;

    let groups: Vec<Group> = if member_groups.is_empty() {
        lane_admitted
            .iter()
            .filter_map(|&memory| {
                let &(_, score) = lane.iter().find(|(id, _)| *id == memory)?;
                Some(Group::Lane {
                    memory,
                    score,
                    exact: exact_admitted.contains(&memory),
                })
            })
            .collect()
    } else {
        let backed: HashSet<MemoryId> = member_groups
            .iter()
            .flat_map(|group| group.memories().iter().copied())
            .collect();
        let competing: Vec<Group> = lane_admitted
            .iter()
            .filter(|memory| exact_admitted.contains(memory) && !backed.contains(memory))
            .map(|&memory| Group::Competing { memory })
            .collect();
        member_groups.extend(competing);
        member_groups
    };

    let bound_fact = groups.iter().position(Group::bound_fact);
    let (shape, basis, answering) = match bound {
        BoundAnswer::Combined => (RecallShape::Multi, ShapeBasis::Intent, None),
        BoundAnswer::Lookup { answered: true } => (RecallShape::Single, ShapeBasis::Intent, None),
        BoundAnswer::Lookup { .. } if bound_fact.is_some() => {
            (RecallShape::Single, ShapeBasis::Intent, bound_fact)
        }
        BoundAnswer::Lookup { .. } | BoundAnswer::Open => {
            (evidence_shape(&groups), ShapeBasis::Evidence, Some(0))
        }
    };

    let mut admitted: Vec<MemoryId> = groups
        .iter()
        .flat_map(|group| group.memories().iter().copied())
        .collect();
    if member_count > 0 {
        admitted.extend(lane_admitted.iter().copied());
    }
    let (memories, listed): (Vec<MemoryId>, HashSet<StatementId>) = match shape {
        RecallShape::None => (Vec::new(), HashSet::new()),
        RecallShape::Single => (
            answering
                .and_then(|at| groups.get(at))
                .map(|group| group.memories().to_vec())
                .unwrap_or_default(),
            HashSet::new(),
        ),
        RecallShape::Multi => (
            admitted.clone(),
            groups.iter().filter_map(Group::statement).collect(),
        ),
    };
    let mut seen = HashSet::new();
    let admitted: Vec<MemoryId> = with_history(admitted, history)
        .into_iter()
        .filter(|memory| held.contains(memory) && seen.insert(*memory))
        .collect();

    let (mut memories, outside): (Vec<MemoryId>, Vec<MemoryId>) = memories
        .into_iter()
        .partition(|memory| in_window.contains(memory));
    memories.extend(outside);
    let memories = with_history(memories, history);
    let mut items: HashMap<RankedItemId, FusedItem> =
        ranks.into_iter().map(|item| (item.id, item)).collect();
    let page: Vec<FusedItem> = memories
        .into_iter()
        .filter_map(|memory| items.remove(&RankedItemId::Memory(memory)))
        .collect();
    let account = ShapeAccount {
        shape,
        basis,
        lane_candidates: lane.len() as u64,
        lane_admitted: lane_admitted.len() as u64,
        lanes,
        member_groups: member_count,
        admitted: page.len() as u64,
        capped: 0,
    };
    ShapedPage {
        ranks: page,
        admitted,
        listed,
        account,
    }
}

/// `memories` in order, each followed by the earlier memories `history`
/// pairs with it, each memory once.
fn with_history(memories: Vec<MemoryId>, history: &[(MemoryId, MemoryId)]) -> Vec<MemoryId> {
    if history.is_empty() {
        return memories;
    }
    let mut seen = HashSet::new();
    let mut out = Vec::with_capacity(memories.len());
    for memory in memories {
        if !seen.insert(memory) {
            continue;
        }
        out.push(memory);
        for &(_, earlier) in history.iter().filter(|(holder, _)| *holder == memory) {
            if seen.insert(earlier) {
                out.push(earlier);
            }
        }
    }
    out
}

/// The best rank each lane gave each raw score it voted, keyed by lane and
/// the score's bits.
fn tie_ranks(ranks: &[FusedItem]) -> HashMap<(Retriever, u32), u32> {
    let mut votes: Vec<(Retriever, f32, u32)> = ranks
        .iter()
        .flat_map(|item| &item.contributing)
        .filter(|vote| vote.raw_score.is_finite())
        .map(|vote| (vote.retriever, vote.raw_score, vote.rank))
        .collect();
    votes.sort_by(|left, right| {
        lane_order(left.0)
            .cmp(&lane_order(right.0))
            .then(right.1.total_cmp(&left.1))
    });
    let mut best: HashMap<(Retriever, u32), u32> = HashMap::new();
    // Runs of one lane's scores, highest first, each within precision of the
    // run's first score: the run shares its best rank.
    let mut start = 0;
    while start < votes.len() {
        let (retriever, head, _) = votes[start];
        let end = votes[start..]
            .iter()
            .position(|&(lane, score, _)| lane != retriever || !same_score(head, score))
            .map_or(votes.len(), |run| start + run);
        let rank = votes[start..end]
            .iter()
            .map(|&(_, _, rank)| rank)
            .min()
            .unwrap_or(u32::MAX);
        for &(lane, score, _) in &votes[start..end] {
            best.insert((lane, score.to_bits()), rank);
        }
        start = end;
    }
    best
}

/// A fixed order of the retrieval lanes, grouping one lane's votes.
fn lane_order(retriever: Retriever) -> u8 {
    match retriever {
        Retriever::Semantic => 0,
        Retriever::Lexical => 1,
        Retriever::Graph => 2,
        Retriever::Statement => 3,
    }
}

/// `item`'s weighted fused score with each lane vote's reciprocal rank taken
/// at the best rank its lane gave the vote's raw score (`tie_ranks`), so
/// candidates a lane scored alike keep only what weighing and the other
/// lanes made of them.
fn untied_score(item: &FusedItem, tie_ranks: &HashMap<(Retriever, u32), u32>, rrf_k: u32) -> f32 {
    let reciprocal = |rank: u32| 1.0 / (f64::from(rrf_k) + f64::from(rank));
    let (placed, shared) = item
        .contributing
        .iter()
        .fold((0.0, 0.0), |(placed, shared), vote| {
            let tied = tie_ranks
                .get(&(vote.retriever, vote.raw_score.to_bits()))
                .copied()
                .unwrap_or(vote.rank);
            (placed + reciprocal(vote.rank), shared + reciprocal(tied))
        });
    if placed > 0.0 {
        (item.fused_score * shared / placed) as f32
    } else {
        item.fused_score as f32
    }
}

/// The memories some retrieval lane of `ranks` sets apart as relevant, those
/// a lane admits only because it could not judge them, and each lane's
/// judgement.
fn admit_lanes(ranks: &[FusedItem]) -> (HashSet<MemoryId>, HashSet<MemoryId>, Vec<LaneFloor>) {
    let mut lanes: Vec<(Retriever, HashMap<MemoryId, f32>)> = Vec::new();
    for item in ranks {
        let RankedItemId::Memory(memory) = item.id else {
            continue;
        };
        for vote in &item.contributing {
            if !vote.raw_score.is_finite() {
                continue;
            }
            let at = match lanes.iter().position(|(lane, _)| *lane == vote.retriever) {
                Some(at) => at,
                None => {
                    lanes.push((vote.retriever, HashMap::new()));
                    lanes.len() - 1
                }
            };
            let best = lanes[at].1.entry(memory).or_insert(vote.raw_score);
            *best = best.max(vote.raw_score);
        }
    }
    let mut judged = HashSet::new();
    let mut unjudged = HashSet::new();
    let floors = lanes
        .into_iter()
        .map(|(retriever, scores)| {
            let mut scores: Vec<(MemoryId, f32)> = scores.into_iter().collect();
            scores.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
            let lane = admit_lane(&scores);
            judged.extend(lane.judged.iter().copied());
            unjudged.extend(lane.unjudged.iter().copied());
            LaneFloor {
                retriever,
                candidates: scores.len() as u64,
                admitted: (lane.judged.len() + lane.unjudged.len()) as u64,
                floor: lane.floor,
            }
        })
        .collect();
    (judged, unjudged, floors)
}

/// One lane's admitted candidates, highest score first.
struct LaneAdmission {
    /// Candidates the lane's scores set apart.
    judged: Vec<MemoryId>,
    /// Candidates admitted only because the lane's other scores had no
    /// measurable spread where its floor first failed to separate one.
    unjudged: Vec<MemoryId>,
    /// The floor of the first candidate the lane did not admit.
    floor: Option<f32>,
}

/// The leading candidates of one lane's `scores` (highest first) it admits,
/// and the floor of the first one it does not.
fn admit_lane(scores: &[(MemoryId, f32)]) -> LaneAdmission {
    let mut admitted = Vec::new();
    for (at, &(memory, score)) in scores.iter().enumerate() {
        let rest = || {
            scores
                .iter()
                .enumerate()
                .filter(move |&(other, _)| other != at)
                .map(|(_, &(_, score))| score)
        };
        let uniform = rest()
            .reduce(f32::max)
            .zip(rest().reduce(f32::min))
            .map(|(high, low)| {
                if same_score(high, low) {
                    high
                } else {
                    f32::NAN
                }
            });
        match (uniform, TopicFloor::of(rest())) {
            (None, _) => admitted.push(memory),
            (Some(value), _) if !value.is_nan() && !above(value, score) => admitted.push(memory),
            (_, Some(floor)) if floor.admits(score) => admitted.push(memory),
            (_, Some(floor)) if floor.spread() => {
                return LaneAdmission {
                    judged: admitted,
                    unjudged: Vec::new(),
                    floor: Some(floor.value()),
                }
            }
            _ => {
                return LaneAdmission {
                    judged: admitted,
                    unjudged: scores[at..].iter().map(|&(memory, _)| memory).collect(),
                    floor: None,
                }
            }
        }
    }
    LaneAdmission {
        judged: admitted,
        unjudged: Vec::new(),
        floor: None,
    }
}

/// The shape the admitted `groups` (member claims first, most relevant
/// first) evidence.
fn evidence_shape(groups: &[Group]) -> RecallShape {
    match groups {
        [] => RecallShape::None,
        [_] => RecallShape::Single,
        [Group::Member { .. }, rest @ ..] if rest.iter().any(Group::exact) => RecallShape::Multi,
        [top, rest @ ..]
            if top.score().is_some_and(|top| {
                rest.iter()
                    .filter_map(Group::score)
                    .any(|score| !above(top, score))
            }) =>
        {
            RecallShape::Multi
        }
        [top, rest @ ..] => {
            let scores: Option<Vec<f32>> = rest.iter().map(Group::score).collect();
            match (top.score(), scores.and_then(TopicFloor::of)) {
                (Some(score), Some(floor)) if floor.spread() && floor.admits(score) => {
                    RecallShape::Single
                }
                _ => RecallShape::Multi,
            }
        }
    }
}

/// Scored groups first, highest score first; unscored groups keep their
/// order after them.
fn by_score(left: Option<f32>, right: Option<f32>) -> std::cmp::Ordering {
    match (left, right) {
        (Some(left), Some(right)) => right.total_cmp(&left),
        (Some(_), None) => std::cmp::Ordering::Less,
        (None, Some(_)) => std::cmp::Ordering::Greater,
        (None, None) => std::cmp::Ordering::Equal,
    }
}

#[cfg(test)]
#[path = "resident_exact_recall_shape_tests.rs"]
mod tests;
