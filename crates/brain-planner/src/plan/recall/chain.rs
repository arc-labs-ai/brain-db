//! A chain of relations a cue asks the graph to walk from a bound subject.
//!
//! A chain starts with a span that joins a bound subject through a stored
//! claim reaching an entity. It can continue through every other relation
//! span, including one that also joins the anchor. The graph decides which
//! step follows which.

use std::ops::Range;

use brain_core::{EntityId, PredicateId};

use super::{AnswerTypeCandidate, SlotResolution, MAX_RELATION_SENSES};

/// Where the walking entity sits in a step's claims.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum StepEnds {
    /// The walking entity is each claim's subject; the step reaches objects.
    Subject,
    /// The walking entity is each claim's object; the step reaches subjects.
    Object,
    /// Either end; the step is read both ways.
    Either,
}

impl StepEnds {
    /// The ends that hold an entity under both `self` and `other`'s claims.
    #[must_use]
    pub fn union(self, other: Self) -> Self {
        if self == other {
            self
        } else {
            Self::Either
        }
    }
}

/// One bound subject a walk starts from. `alternatives` above one marks a
/// subject span naming several entities: each is a start of its own, and the
/// answers reached from them are never merged.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ChainAnchor {
    entity: EntityId,
    operand: usize,
    alternatives: u8,
}

impl ChainAnchor {
    #[must_use]
    pub fn new(entity: EntityId, operand: usize, alternatives: u8) -> Self {
        Self {
            entity,
            operand,
            alternatives: alternatives.max(1),
        }
    }

    #[must_use]
    pub const fn entity(&self) -> EntityId {
        self.entity
    }

    /// The position of the subject operand the anchor binds.
    #[must_use]
    pub const fn operand(&self) -> usize {
        self.operand
    }

    #[must_use]
    pub const fn is_ambiguous(&self) -> bool {
        self.alternatives > 1
    }
}

/// One relation step: the cue span naming it, its senses, and the end of
/// their claims the walking entity holds.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ChainStep {
    tokens: Range<usize>,
    senses: Vec<PredicateId>,
    ends: StepEnds,
}

impl ChainStep {
    /// The step of a span naming `senses`; `None` when it names none or more
    /// than [`MAX_RELATION_SENSES`].
    #[must_use]
    pub fn new(tokens: Range<usize>, mut senses: Vec<PredicateId>, ends: StepEnds) -> Option<Self> {
        senses.sort_unstable();
        senses.dedup();
        (!senses.is_empty() && senses.len() <= MAX_RELATION_SENSES).then_some(Self {
            tokens,
            senses,
            ends,
        })
    }

    /// Zero-based cue tokens of the span.
    #[must_use]
    pub fn tokens(&self) -> &Range<usize> {
        &self.tokens
    }

    /// The step's senses, sorted, each once.
    #[must_use]
    pub fn senses(&self) -> &[PredicateId] {
        &self.senses
    }

    #[must_use]
    pub const fn ends(&self) -> StepEnds {
        self.ends
    }
}

/// A first step and whether a claim it joined holds an entity at its far
/// end, so a walk can continue past it.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct JoinedStep {
    step: ChainStep,
    continuation: Option<ChainStep>,
    reaches_entity: bool,
}

impl JoinedStep {
    #[must_use]
    pub fn new(step: ChainStep, reaches_entity: bool) -> Self {
        Self {
            step,
            continuation: None,
            reaches_entity,
        }
    }
    /// Keeps all of the span's senses for a hop beyond the anchor.
    #[must_use]
    pub fn with_continuation(self, senses: Vec<PredicateId>) -> Option<Self> {
        let continuation = if self.step.senses == senses {
            None
        } else {
            Some(ChainStep::new(
                self.step.tokens.clone(),
                senses,
                StepEnds::Either,
            )?)
        };
        Some(Self {
            continuation,
            ..self
        })
    }
}

/// What the cue asks the walk to end on.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum ChainAnswer {
    /// No class is bound; any terminal value answers.
    Any,
    /// The classes the cue's class spans bind.
    Class(SlotResolution<AnswerTypeCandidate>),
}

impl ChainAnswer {
    #[must_use]
    pub fn of(class: &SlotResolution<AnswerTypeCandidate>) -> Self {
        match class {
            SlotResolution::Unknown => Self::Any,
            bound => Self::Class(bound.clone()),
        }
    }
}

/// The relations a cue chains from its bound subjects.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RelationChain {
    anchors: Vec<ChainAnchor>,
    first: Vec<JoinedStep>,
    pending: Vec<ChainStep>,
    answer: ChainAnswer,
}

impl RelationChain {
    /// Plan a chain from `anchors` through an entity-reaching first step
    /// and at least one distinct continuation. Each span must name
    /// disjoint cue words.
    #[must_use]
    pub fn plan(
        anchors: Vec<(ChainAnchor, Option<Range<usize>>)>,
        first: Vec<JoinedStep>,
        pending: Vec<ChainStep>,
        answer: ChainAnswer,
    ) -> Option<Self> {
        if anchors.is_empty()
            || first.is_empty()
            || !(2..=brain_protocol::MAX_PATH_EDGES).contains(&(first.len() + pending.len()))
            || !first.iter().any(|joined| joined.reaches_entity)
        {
            return None;
        }
        let mut words: Vec<&Range<usize>> = anchors
            .iter()
            .filter_map(|(_, tokens)| tokens.as_ref())
            .collect();
        let steps = first.iter().map(|joined| &joined.step).chain(&pending);
        for step in steps {
            if words.iter().any(|taken| overlaps(taken, &step.tokens)) {
                return None;
            }
            words.push(&step.tokens);
        }
        Some(Self {
            anchors: anchors.into_iter().map(|(anchor, _)| anchor).collect(),
            first,
            pending,
            answer,
        })
    }

    /// The bound subjects a walk starts from, one per alternative of an
    /// ambiguous subject.
    #[must_use]
    pub fn anchors(&self) -> &[ChainAnchor] {
        &self.anchors
    }

    /// The relation spans in a complete path.
    #[must_use]
    pub fn depth(&self) -> usize {
        self.first.len() + self.pending.len()
    }

    /// The span bit, senses and direction of each step available from the
    /// current position. The anchor's claims constrain only the first hop.
    pub fn steps(&self, used: u64) -> impl Iterator<Item = (u64, &[PredicateId], StepEnds)> {
        let starting = used == 0;
        let joined = self
            .first
            .iter()
            .enumerate()
            .filter_map(move |(i, joined)| {
                let bit = 1 << i;
                if starting {
                    Some((bit, joined.step.senses(), joined.step.ends()))
                } else if used & bit == 0 {
                    let step = joined.continuation.as_ref().unwrap_or(&joined.step);
                    Some((bit, step.senses(), StepEnds::Either))
                } else {
                    None
                }
            });
        let pending = self
            .pending
            .iter()
            .enumerate()
            .filter_map(move |(i, step)| {
                let bit = 1 << (self.first.len() + i);
                (!starting && used & bit == 0).then_some((bit, step.senses(), step.ends()))
            });
        joined.chain(pending)
    }

    #[must_use]
    pub fn answer(&self) -> &ChainAnswer {
        &self.answer
    }
}

fn overlaps(left: &Range<usize>, right: &Range<usize>) -> bool {
    left.start < right.end && right.start < left.end
}

#[cfg(test)]
#[path = "chain_tests.rs"]
mod tests;
