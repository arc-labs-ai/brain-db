//! A chain of relations a cue asks the graph to walk from a bound subject.
//!
//! A chain exists only when one relation span joins a bound subject through
//! a stored claim whose far end is an entity, and at least one more span
//! names relations that no stored claim joins to a subject. The joined spans
//! are the walk's first steps; the others are pending, in no order: the
//! graph decides which one follows which, never the cue's word order.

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
    reaches_entity: bool,
}

impl JoinedStep {
    #[must_use]
    pub fn new(step: ChainStep, reaches_entity: bool) -> Self {
        Self {
            step,
            reaches_entity,
        }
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
    first: Vec<ChainStep>,
    pending: Vec<ChainStep>,
    answer: ChainAnswer,
}

impl RelationChain {
    /// The chain from `anchors` through the `first` steps their claims join
    /// and the `pending` steps no claim joins. `None` unless there is an
    /// anchor, a first step and a pending step, at least one first step
    /// reaches an entity, and no two steps or a step and an anchor share a
    /// cue word.
    #[must_use]
    pub fn plan(
        anchors: Vec<(ChainAnchor, Option<Range<usize>>)>,
        first: Vec<JoinedStep>,
        pending: Vec<ChainStep>,
        answer: ChainAnswer,
    ) -> Option<Self> {
        if anchors.is_empty()
            || first.is_empty()
            || pending.is_empty()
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
            first: first.into_iter().map(|joined| joined.step).collect(),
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

    /// The steps a stored claim joins to an anchor, in cue order.
    #[must_use]
    pub fn first(&self) -> &[ChainStep] {
        &self.first
    }

    /// The steps no stored claim joins to an anchor, in no order.
    #[must_use]
    pub fn pending(&self) -> &[ChainStep] {
        &self.pending
    }

    /// The number of steps a complete walk takes.
    #[must_use]
    pub fn depth(&self) -> usize {
        1 + self.pending.len()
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
