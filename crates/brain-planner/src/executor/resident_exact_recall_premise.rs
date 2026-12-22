//! Whether a passage recall's evidence holds the cue's premise.
//!
//! The premise is what the cue presupposes: the entities it names (as the
//! recall's slots resolved them), the relation it asks and the specific words
//! it uses for what they hold or do (the cue terms that carry weight in the
//! space, the names' own words aside). Each element is checked against what
//! the space stores:
//!
//! - A specific word that no memory and no derived document of the space
//!   holds is a gap: the premise names something memory never mentions.
//!   A number is a value the record's times and values answer, never a gap.
//! - A fact bears on the premise when it is a live claim one of the
//!   strongest answering memories is evidence for and, when the cue asks a
//!   relation (resolved, or spelled by the cue), is of that relation.
//! - Only the named entities in the subject role hold the premise: by the
//!   asked relation's operand directions, else the ones the cue marks as
//!   possessors (`Nate's screenplay`), else every named entity. An affirming
//!   bearing fact of one of them supports it.
//! - Contradiction needs corroboration: the subject's denying bearing facts,
//!   in at least [`CORROBORATION`] memories, outnumber its supporting ones; or
//!   nothing supports the premise and another subject holds bearing facts in
//!   at least [`CORROBORATION`] memories. One claim about another subject
//!   never contradicts.
//! - A premise the cue gives nothing to check by — no resolved entity, or
//!   neither a relation nor a specific word — is not judged.

use std::collections::HashSet;

use brain_core::{EntityId, PredicateId};
use brain_index::tantivy_shard::tokenizer::lexical_terms;
use brain_metadata::attribution::MemoryClaim;
use brain_protocol::ops::memory::{PremiseStateWire, PremiseWire};

use super::WeightedCue;
use crate::plan::recall::{RecallSlots, SpelledRelation, SubjectOperand, TraversalDirection};

/// How many of the strongest answering memories the judgement reads.
pub const PREMISE_HITS: usize = 3;

/// The fewest memories whose facts must agree before evidence contradicts a
/// premise.
pub const CORROBORATION: usize = 2;

/// The confidence at which a memory answers the cue; see the relevance judgement.
const ANSWERS_CUE: f32 = 0.5;

/// The judgement of a premise.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PremiseState {
    /// A named entity in the subject role holds evidence bearing on the
    /// premise, nothing outweighs it, and memory mentions every specific word
    /// of the cue.
    Supported,
    /// Corroborated evidence conflicts with the premise: the named subject's
    /// own facts deny it, or only other subjects hold the facts it asks about.
    Contradicted,
    /// No fact bears on the premise.
    NoEvidence,
    /// The premise names something memory never mentions ([`PremiseCheck::gaps`]).
    Unsupported,
}

/// The premise judgement with the entities and words it compared.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PremiseCheck {
    state: PremiseState,
    asked: Vec<EntityId>,
    found: Vec<EntityId>,
    gaps: Vec<String>,
}

/// The elements of a cue's premise: the entities it names, and the specific
/// words it uses beyond their names, with those the space never holds.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PremiseCue {
    asked: Vec<EntityId>,
    specific: Vec<String>,
    gaps: Vec<String>,
}

impl PremiseCue {
    /// The premise of `cue`, whose slots are `slots`, as `weighted` weighed
    /// its terms against the space.
    ///
    /// - "How long has Nate had his snakes?" in a space that never mentions
    ///   snakes → asked Nate, gap `snake`.
    #[must_use]
    pub fn of(slots: &RecallSlots, cue: &str, weighted: &WeightedCue) -> Self {
        let names: HashSet<String> = slots
            .subjects()
            .iter()
            .filter(|operand| operand.entity().resolved().is_some())
            .filter_map(|operand| operand.spelling(cue))
            .flat_map(|spelling| lexical_terms(&spelling))
            .collect();
        Self::named(named_entities(slots), &names, weighted)
    }

    /// The premise naming `asked`, whose names analyze to `names`, as
    /// `weighted` weighed the cue's terms.
    fn named(asked: Vec<EntityId>, names: &HashSet<String>, weighted: &WeightedCue) -> Self {
        let mut specific: Vec<String> = weighted
            .index_terms()
            .iter()
            .filter(|term| !names.contains(*term))
            .cloned()
            .collect();
        specific.sort_unstable();
        let gaps = specific
            .iter()
            .filter(|term| weighted.absent_terms().contains(*term))
            .filter(|term| !term.chars().all(|ch| ch.is_ascii_digit()))
            .cloned()
            .collect();
        Self {
            asked,
            specific,
            gaps,
        }
    }

    /// Whether the cue gives something beyond its names to check.
    fn names_content(&self) -> bool {
        !self.specific.is_empty()
    }
}

/// One memory's evidence: the live claims it holds.
struct Evidence {
    claims: Vec<MemoryClaim>,
}

/// The relation a cue asks, as far as it can be read: the predicates it
/// resolved or spells; none when it asks none the evidence holds. Without
/// one, every fact of an answering memory bears on the premise (`answered`),
/// and none of a candidate that does not answer.
struct AskedRelation {
    predicates: Vec<PredicateId>,
    answered: bool,
}

impl AskedRelation {
    fn of(
        slots: &RecallSlots,
        spelled: impl Fn(PredicateId) -> Option<SpelledRelation>,
        (evidence, answered): (&[Evidence], bool),
    ) -> (Self, Option<Vec<EntityId>>) {
        if let Some(relation) = slots.relation().resolved() {
            let asked = Self {
                predicates: vec![*relation],
                answered,
            };
            return (asked, subject_role(slots, std::iter::empty()));
        }
        let mut predicates = Vec::new();
        let mut spellings = Vec::new();
        let mut read: Vec<PredicateId> = Vec::new();
        for fact in evidence.iter().flat_map(|evidence| &evidence.claims) {
            let predicate = fact.predicate;
            if read.contains(&predicate) {
                continue;
            }
            read.push(predicate);
            if let Some(spelling) = spelled(predicate) {
                predicates.push(predicate);
                spellings.push(spelling);
            }
        }
        let holders = subject_role(slots, spellings.into_iter());
        (
            Self {
                predicates,
                answered,
            },
            holders,
        )
    }

    fn is_asked(&self) -> bool {
        !self.predicates.is_empty()
    }

    /// Whether `claim` bears on the premise.
    fn bears(&self, claim: &MemoryClaim) -> bool {
        if self.predicates.is_empty() {
            self.answered
        } else {
            self.predicates.contains(&claim.predicate)
        }
    }
}

/// The memories, by their place in the evidence, in which each subject holds
/// a bearing fact, in first-seen order.
#[derive(Default)]
struct Holdings(Vec<(EntityId, Vec<usize>)>);

impl Holdings {
    fn add(&mut self, subject: EntityId, memory: usize) {
        match self.0.iter_mut().find(|(held, _)| *held == subject) {
            Some((_, memories)) => {
                if !memories.contains(&memory) {
                    memories.push(memory);
                }
            }
            None => self.0.push((subject, vec![memory])),
        }
    }

    fn memories(&self) -> HashSet<usize> {
        self.0
            .iter()
            .flat_map(|(_, memories)| memories.iter().copied())
            .collect()
    }

    fn subjects(&self) -> Vec<EntityId> {
        self.0.iter().map(|(subject, _)| *subject).collect()
    }

    fn corroborated(&self) -> Vec<EntityId> {
        self.0
            .iter()
            .filter(|(_, memories)| memories.len() >= CORROBORATION)
            .map(|(subject, _)| *subject)
            .collect()
    }
}

impl PremiseCheck {
    #[must_use]
    pub const fn state(&self) -> PremiseState {
        self.state
    }

    /// The entities the cue names.
    #[must_use]
    pub fn asked(&self) -> &[EntityId] {
        &self.asked
    }

    /// The named entities holding the supporting evidence when supported;
    /// the other subjects holding the corroborated facts when contradicted
    /// by them, and none when the named subject's own facts deny it.
    #[must_use]
    pub fn found(&self) -> &[EntityId] {
        &self.found
    }

    /// The specific words of the cue memory never mentions.
    #[must_use]
    pub fn gaps(&self) -> &[String] {
        &self.gaps
    }

    /// Judges the premise `cue` of a recall whose slots are `slots` against
    /// the strongest of `hits` that answer it, given in rank order with their
    /// confidence; `claims` reads the live claims a hit is evidence for.
    /// `spelled` gives where the cue spells a predicate, read when the cue's
    /// relation did not resolve. `None` when the premise gives nothing to
    /// check by.
    ///
    /// - "Did Caroline sign up for a pottery class?", Melanie's claims
    ///   `sign_up_for` in two answering memories → contradicted, found
    ///   Melanie.
    /// - "What are Nate's plans for his screenplay?", Joanna's claims in two
    ///   answering memories, none of Nate's → contradicted, found Joanna.
    /// - "How long has Nate had his snakes?", Nate's claim "had them for 3
    ///   years", no memory mentioning snakes → unsupported, gap `snake`.
    #[must_use]
    pub fn of_slots<H>(
        cue: &PremiseCue,
        slots: &RecallSlots,
        spelled: impl Fn(PredicateId) -> Option<SpelledRelation>,
        hits: impl IntoIterator<Item = (f32, H)>,
        claims: impl Fn(H) -> Vec<MemoryClaim>,
    ) -> Option<Self> {
        if cue.asked.is_empty() {
            return None;
        }
        let evidence: Vec<Evidence> = hits
            .into_iter()
            .filter(|(confidence, _)| *confidence >= ANSWERS_CUE)
            .take(PREMISE_HITS)
            .map(|(_, hit)| Evidence {
                claims: claims(hit),
            })
            .collect();
        let (relation, holders) = AskedRelation::of(slots, spelled, (&evidence, true));
        Self::judge(cue, &relation, holders, &evidence)
    }

    /// Judges the premise `cue` of a recall whose slots are `slots` when the
    /// recall found no memory that answers it. `claims` gives the live claims
    /// each of the strongest ranked candidates holds, in rank order before
    /// the cutoff; it is read only when the cue names a resolved entity. A
    /// candidate's confidence is not read: a claim of the asked relation held
    /// by another subject is what kept it from answering. `None` when the
    /// premise gives nothing to check by.
    ///
    /// - "What class did Caroline sign up for?", Melanie's claim
    ///   `sign_up_for` in two candidates → contradicted, found Melanie.
    /// - "What did Caroline bake?", the same candidates → no evidence.
    #[must_use]
    pub fn of_unanswered(
        cue: &PremiseCue,
        slots: &RecallSlots,
        spelled: impl Fn(PredicateId) -> Option<SpelledRelation>,
        claims: impl FnOnce() -> Vec<Vec<MemoryClaim>>,
    ) -> Option<Self> {
        if cue.asked.is_empty() {
            return None;
        }
        let evidence: Vec<Evidence> = claims()
            .into_iter()
            .take(PREMISE_HITS)
            .map(|claims| Evidence { claims })
            .collect();
        let (relation, holders) = AskedRelation::of(slots, spelled, (&evidence, false));
        Self::judge(cue, &relation, holders, &evidence)
    }

    /// Judges `cue` against `evidence`, one entry per memory. `holders` are
    /// the named entities the cue puts in the subject role of `relation`;
    /// `None` when it puts none there, and then every named entity may hold
    /// the premise. A fact held by a named entity outside the subject role
    /// neither supports nor contradicts.
    fn judge(
        cue: &PremiseCue,
        relation: &AskedRelation,
        holders: Option<Vec<EntityId>>,
        evidence: &[Evidence],
    ) -> Option<Self> {
        if cue.asked.is_empty() || !(relation.is_asked() || cue.names_content()) {
            return None;
        }
        let holds = holders.unwrap_or_else(|| cue.asked.clone());
        let mut support = Holdings::default();
        let mut denial = Holdings::default();
        let mut others = Holdings::default();
        for (memory, evidence) in evidence.iter().enumerate() {
            for claim in evidence.claims.iter().filter(|claim| relation.bears(claim)) {
                let subject = claim.subject;
                if holds.contains(&subject) {
                    if claim.denied {
                        denial.add(subject, memory);
                    } else {
                        support.add(subject, memory);
                    }
                } else if !cue.asked.contains(&subject) && !claim.denied {
                    others.add(subject, memory);
                }
            }
        }
        let supporting = support.memories().len();
        let denying = denial.memories().len();
        let gaps = cue.gaps.clone();
        let (state, found) = if denying >= CORROBORATION && denying > supporting {
            (PremiseState::Contradicted, Vec::new())
        } else if supporting > 0 && gaps.is_empty() {
            (PremiseState::Supported, support.subjects())
        } else if supporting == 0 && !others.corroborated().is_empty() {
            (PremiseState::Contradicted, others.corroborated())
        } else if !gaps.is_empty() {
            (PremiseState::Unsupported, Vec::new())
        } else {
            (PremiseState::NoEvidence, Vec::new())
        };
        Some(Self {
            state,
            asked: cue.asked.clone(),
            found,
            gaps,
        })
    }
}

/// The resolved entities a cue names, once each, in cue order.
fn named_entities(slots: &RecallSlots) -> Vec<EntityId> {
    let mut asked: Vec<EntityId> = Vec::new();
    for subject in slots.subjects() {
        if let Some(entity) = subject.entity().resolved() {
            if !asked.contains(entity) {
                asked.push(*entity);
            }
        }
    }
    asked
}

/// The named entities the cue puts in the subject role of the relation it
/// asks: by the resolved relation's operand directions, else by where the
/// cue spells each of `spelled`, else the operands it marks as possessors.
/// `None` when the cue puts none there.
fn subject_role(
    slots: &RecallSlots,
    spelled: impl Iterator<Item = SpelledRelation>,
) -> Option<Vec<EntityId>> {
    let mut holders: Vec<EntityId> = Vec::new();
    let mut hold = |direction: Option<TraversalDirection>, operand: &SubjectOperand| {
        if let Some(entity) = operand.entity().resolved() {
            if direction == Some(TraversalDirection::Outgoing) && !holders.contains(entity) {
                holders.push(*entity);
            }
        }
    };
    if slots.relation().resolved().is_some() {
        for operand in slots.subjects() {
            hold(operand.direction(), operand);
        }
    } else {
        for relation in spelled {
            for operand in slots.subjects() {
                hold(relation.direction(operand), operand);
            }
        }
    }
    if holders.is_empty() {
        for operand in slots
            .subjects()
            .iter()
            .filter(|operand| operand.is_possessor())
        {
            if let Some(entity) = operand.entity().resolved() {
                if !holders.contains(entity) {
                    holders.push(*entity);
                }
            }
        }
    }
    (!holders.is_empty()).then_some(holders)
}

impl From<&PremiseCheck> for PremiseWire {
    /// A premise naming something memory never mentions reaches the wire as
    /// no evidence: memory holds nothing for the premise as the cue states it.
    fn from(check: &PremiseCheck) -> Self {
        Self {
            state: match check.state {
                PremiseState::Supported => PremiseStateWire::Supported,
                PremiseState::Contradicted => PremiseStateWire::Contradicted,
                PremiseState::NoEvidence | PremiseState::Unsupported => {
                    PremiseStateWire::NoEvidence
                }
            },
            asked: check.asked.iter().map(|id| id.to_bytes()).collect(),
            found: check.found.iter().map(|id| id.to_bytes()).collect(),
        }
    }
}

#[cfg(test)]
#[path = "resident_exact_recall_premise_tests.rs"]
mod tests;
