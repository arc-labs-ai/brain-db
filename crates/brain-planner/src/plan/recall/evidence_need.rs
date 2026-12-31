//! How much evidence a cue's answer needs, from the planner's typed intent
//! and the entities the cue binds, never from the cue's words.

use std::collections::BTreeSet;

use brain_core::EntityId;

use super::{AnswerCardinality, RequiredIntent, RequiredProjection};
use crate::query::{IdentityType, Scalar};

/// What a cue's evidence must cover.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EvidenceNeed {
    /// The answer combines several facts: the cue binds an entity its intent
    /// does not, or the intent is a set, an aggregate, a path of several
    /// steps, several relation occurrences, or a state bounded in time.
    /// Evidence for every operand is gathered; one memory never answers it.
    Combined,
    /// A lookup of one attribute of one bound entity: one stored claim may
    /// answer it.
    Lookup,
    /// Nothing typed decides how much evidence answers the cue.
    Open,
}

impl EvidenceNeed {
    /// The need of a cue binding the distinct entities `operands`, bounded in
    /// event time when `timed`, under its bound `intent` if any.
    #[must_use]
    pub fn of(intent: Option<&RequiredIntent>, operands: &[EntityId], timed: bool) -> Self {
        let operands: BTreeSet<[u8; 16]> =
            operands.iter().map(|entity| entity.to_bytes()).collect();
        let Some(intent) = intent else {
            return if operands.len() > 1 || timed {
                Self::Combined
            } else {
                Self::Open
            };
        };
        let answer = intent.answer_requirements();
        if timed
            || matches!(
                answer.cardinality(),
                AnswerCardinality::Set | AnswerCardinality::Aggregate
            )
            || intent.projection() == RequiredProjection::Path
        {
            return Self::Combined;
        }
        let mut bound = BTreeSet::new();
        for branch in answer.branches() {
            if branch.occurrences().len() != 1
                || branch
                    .occurrences()
                    .iter()
                    .any(|occurrence| !occurrence.time().is_empty())
                || !branch.reduction().aggregates().is_empty()
            {
                return Self::Combined;
            }
            let operands = branch
                .premise()
                .map_or(&[][..], |premise| premise.operands());
            bound.extend(operands.iter().filter_map(|operand| match operand.value() {
                Scalar::Identity(IdentityType::Entity, entity) => Some(*entity),
                _ => None,
            }));
        }
        if !operands.is_subset(&bound) {
            return Self::Combined;
        }
        match (answer.cardinality(), intent.projection(), bound.len()) {
            (AnswerCardinality::Single, RequiredProjection::Claims, 1) => Self::Lookup,
            _ => Self::Open,
        }
    }
}
