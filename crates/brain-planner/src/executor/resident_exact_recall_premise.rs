//! Whether a passage recall's evidence holds the cue's premise.
//!
//! The premise is what the cue presupposes about stored things, as the
//! recall's slots parse it: the entities it names, which of them hold what it
//! asks (the subject role), the things it puts beside them, and the relation
//! it asks. The cue's other words are never premise elements: a word the
//! slots do not place names nothing the check can look up.
//!
//! - The holders are the named entities in the subject role: by the asked
//!   relation's operand directions, else the ones the cue marks as
//!   possessors (`Nate's screenplay`). The named entities outside that role
//!   are the premise's things.
//! - A cue that places no named entity in the subject role asks about named
//!   entities someone unnamed holds (`my visit to MoMA and the Met`): the
//!   premise presupposes each of them is held. It is supported when every one
//!   is the subject or object of a live claim, or is mentioned, in an
//!   answering memory; the memories read are the strongest
//!   [`PREMISE_HITS`] and one more for each further named entity.
//! - A fact bears on a holder's premise when it is a live claim of one of the
//!   strongest answering memories, of the asked relation when there is one,
//!   and about one of the premise's things when it has any.
//! - A holder's affirming bearing claim supports the premise, and so does a
//!   thing's own claim of the asked relation in a memory that mentions a
//!   holder (`Zane's firstborn arrived`). When the strongest answering
//!   memory supports it, nothing contradicts it.
//! - Contradiction needs corroboration: the named entities' denying bearing
//!   claims, in at least [`CORROBORATION`] memories, outnumber their
//!   supporting ones; or nothing supports a holder's premise and another
//!   subject holds claims about exactly the premise's thing in at least
//!   [`CORROBORATION`] memories that mention no holder. One claim of another
//!   subject never contradicts, and neither do other subjects' claims when
//!   the premise names no thing or no holder.
//! - A premise the slots give nothing to check by — no named entity, or one
//!   named entity with neither an asked relation nor a thing — is not judged.

use brain_core::{EntityId, PredicateId};
use brain_metadata::attribution::{MemoryClaim, MemoryClaims};
use brain_protocol::ops::memory::{PremiseStateWire, PremiseWire};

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
    /// A holder holds a live claim bearing on the premise and nothing
    /// outweighs it.
    Supported,
    /// Corroborated evidence conflicts with the premise: the holders' own
    /// claims deny it, or only another subject holds the premise's thing.
    Contradicted,
    /// The premise is checkable and no holder holds a claim bearing on it.
    NoEvidence,
}

/// The premise judgement with the entities it compared.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PremiseCheck {
    state: PremiseState,
    asked: Vec<EntityId>,
    found: Vec<EntityId>,
}

/// The entities a cue's premise names, as the recall's slots resolved them.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct PremiseCue {
    asked: Vec<EntityId>,
}

impl PremiseCue {
    /// The premise of a cue whose slots are `slots`: its resolved entities,
    /// once each, in cue order.
    #[must_use]
    pub fn of(slots: &RecallSlots) -> Self {
        let mut asked: Vec<EntityId> = Vec::new();
        for subject in slots.subjects() {
            if let Some(entity) = subject.entity().resolved() {
                if !asked.contains(entity) {
                    asked.push(*entity);
                }
            }
        }
        Self { asked }
    }
}

/// One memory's evidence: the live claims it holds and the entities it
/// mentions.
struct Evidence {
    claims: Vec<MemoryClaim>,
    mentions: Vec<EntityId>,
}

impl From<MemoryClaims> for Evidence {
    fn from(held: MemoryClaims) -> Self {
        Self {
            claims: held.claims,
            mentions: held.mentions,
        }
    }
}

/// Where the cue places its named entities.
enum Placement {
    /// Some named entities hold what the cue asks; the others are the things
    /// the premise puts beside them.
    Held {
        holders: Vec<EntityId>,
        things: Vec<EntityId>,
    },
    /// No named entity holds what the cue asks: each one is presupposed to be
    /// held by someone the cue does not name.
    Presupposed(Vec<EntityId>),
}

/// The checkable elements of a premise: where it places its named entities
/// and the relation it asks.
struct Elements {
    placement: Placement,
    relation: Vec<PredicateId>,
}

impl Elements {
    /// The elements of `cue`, whose slots are `slots`, against `evidence`.
    /// `spelled` gives where the cue spells a predicate the evidence holds,
    /// read when the cue's relation did not resolve.
    fn of(
        cue: &PremiseCue,
        slots: &RecallSlots,
        spelled: impl Fn(PredicateId) -> Option<SpelledRelation>,
        evidence: &[Evidence],
    ) -> Self {
        let (relation, spellings) = match slots.relation().resolved() {
            Some(relation) => (vec![*relation], Vec::new()),
            None => {
                let mut relation = Vec::new();
                let mut spellings = Vec::new();
                let mut read: Vec<PredicateId> = Vec::new();
                for claim in evidence.iter().flat_map(|evidence| &evidence.claims) {
                    if read.contains(&claim.predicate) {
                        continue;
                    }
                    read.push(claim.predicate);
                    if let Some(spelling) = spelled(claim.predicate) {
                        relation.push(claim.predicate);
                        spellings.push(spelling);
                    }
                }
                (relation, spellings)
            }
        };
        let placement = match subject_role(slots, spellings.into_iter()) {
            Some(holders) => Placement::Held {
                things: cue
                    .asked
                    .iter()
                    .filter(|entity| !holders.contains(entity))
                    .copied()
                    .collect(),
                holders,
            },
            None => Placement::Presupposed(cue.asked.clone()),
        };
        Self {
            placement,
            relation,
        }
    }

    /// Whether the premise gives something beyond one name to check by.
    fn checkable(&self) -> bool {
        !self.relation.is_empty()
            || match &self.placement {
                Placement::Held { things, .. } => !things.is_empty(),
                Placement::Presupposed(named) => named.len() > 1,
            }
    }

    /// How many answering memories the judgement reads.
    fn memories_read(&self) -> usize {
        match &self.placement {
            Placement::Held { .. } => PREMISE_HITS,
            Placement::Presupposed(named) => PREMISE_HITS + named.len().saturating_sub(1),
        }
    }

    /// Whether `claim` is of the asked relation, when the cue asks one.
    fn of_relation(&self, claim: &MemoryClaim) -> bool {
        self.relation.is_empty() || self.relation.contains(&claim.predicate)
    }
}

/// The holders, the things beside them and the asked relation of a premise
/// whose named entities are placed.
struct HeldPremise<'a> {
    holders: &'a [EntityId],
    things: &'a [EntityId],
    elements: &'a Elements,
}

impl HeldPremise<'_> {
    /// Whether `claim` is about one of the premise's things, when it has any.
    fn about_thing(&self, claim: &MemoryClaim) -> bool {
        self.things.is_empty()
            || claim
                .object
                .is_some_and(|object| object != claim.subject && self.things.contains(&object))
    }

    /// Whether `claim` bears on a holder's premise.
    fn bears(&self, claim: &MemoryClaim) -> bool {
        self.elements.of_relation(claim) && self.about_thing(claim)
    }

    /// Whether `claim` is a thing's own claim of the asked relation: the
    /// thing the premise puts beside its holders acts or is described.
    fn of_thing(&self, claim: &MemoryClaim) -> bool {
        self.things.contains(&claim.subject) && self.elements.of_relation(claim)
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

    fn memories(&self) -> Vec<usize> {
        let mut memories: Vec<usize> = self
            .0
            .iter()
            .flat_map(|(_, memories)| memories.iter().copied())
            .collect();
        memories.sort_unstable();
        memories.dedup();
        memories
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

    /// The holders holding the supporting evidence when supported; the other
    /// subjects holding the premise's thing when contradicted by them, and
    /// none when the holders' own claims deny it.
    #[must_use]
    pub fn found(&self) -> &[EntityId] {
        &self.found
    }

    /// Judges the premise `cue` of a recall whose slots are `slots` against
    /// the strongest of `hits` that answer it, given in rank order with their
    /// confidence; `claims` reads the live claims a hit is evidence for.
    /// `spelled` gives where the cue spells a predicate, read when the cue's
    /// relation did not resolve. `None` when the premise gives nothing to
    /// check by.
    ///
    /// - "Did Caroline sign up for a pottery class?", Melanie's claims
    ///   `sign_up_for` the pottery class in two answering memories →
    ///   contradicted, found Melanie.
    /// - "What are Nate's plans for his screenplay?", Joanna's claims about
    ///   the screenplay in two answering memories, none of Nate's →
    ///   contradicted, found Joanna.
    /// - "On what date was Yara's child born?", the answering memories
    ///   holding claims of a firstborn only → not judged: the slots name no
    ///   thing and no relation.
    /// - "How many days passed between my visit to MoMA and the Met?", the
    ///   speaker's claims of visiting each museum in two answering memories →
    ///   supported, found both museums.
    #[must_use]
    pub fn of_slots<H>(
        cue: &PremiseCue,
        slots: &RecallSlots,
        spelled: impl Fn(PredicateId) -> Option<SpelledRelation>,
        hits: impl IntoIterator<Item = (f32, H)>,
        claims: impl Fn(H) -> MemoryClaims,
    ) -> Option<Self> {
        if cue.asked.is_empty() {
            return None;
        }
        let mut answering = hits
            .into_iter()
            .filter(|(confidence, _)| *confidence >= ANSWERS_CUE)
            .map(|(_, hit)| Evidence::from(claims(hit)));
        let mut evidence: Vec<Evidence> = answering.by_ref().take(PREMISE_HITS).collect();
        let elements = Elements::of(cue, slots, spelled, &evidence);
        evidence.extend(answering.take(elements.memories_read().saturating_sub(PREMISE_HITS)));
        Self::judge(cue, &elements, &evidence)
    }

    /// Judges the premise `cue` of a recall whose slots are `slots` when the
    /// recall found no memory that answers it. `claims` gives the live claims
    /// each of the strongest ranked candidates holds, in rank order before
    /// the cutoff; it is read only when the cue names a resolved entity.
    /// `None` when the premise gives nothing to check by.
    ///
    /// - "Did Caroline sign up for a pottery class?", Melanie's claims about
    ///   the pottery class in two candidates → contradicted, found Melanie.
    /// - "What did Caroline bake?", the same candidates → not judged.
    #[must_use]
    pub fn of_unanswered(
        cue: &PremiseCue,
        slots: &RecallSlots,
        spelled: impl Fn(PredicateId) -> Option<SpelledRelation>,
        claims: impl FnOnce() -> Vec<MemoryClaims>,
    ) -> Option<Self> {
        if cue.asked.is_empty() {
            return None;
        }
        let evidence: Vec<Evidence> = claims()
            .into_iter()
            .take(PREMISE_HITS)
            .map(Evidence::from)
            .collect();
        let elements = Elements::of(cue, slots, spelled, &evidence);
        Self::judge(cue, &elements, &evidence)
    }

    /// Judges `cue` by `elements` against `evidence`, one entry per memory,
    /// strongest first.
    fn judge(cue: &PremiseCue, elements: &Elements, evidence: &[Evidence]) -> Option<Self> {
        if cue.asked.is_empty() || !elements.checkable() {
            return None;
        }
        let (state, found) = match &elements.placement {
            Placement::Held { holders, things } => Self::judge_held(
                cue,
                &HeldPremise {
                    holders,
                    things,
                    elements,
                },
                evidence,
            ),
            Placement::Presupposed(named) => Self::judge_presupposed(named, elements, evidence),
        };
        Some(Self {
            state,
            asked: cue.asked.clone(),
            found,
        })
    }

    /// The judgement of a premise whose holders the cue names. A fact held
    /// by a named entity that is not a holder supports only as a thing's own
    /// claim in a memory mentioning a holder; another subject's claims count
    /// against the premise only in memories that mention no holder.
    fn judge_held(
        cue: &PremiseCue,
        premise: &HeldPremise<'_>,
        evidence: &[Evidence],
    ) -> (PremiseState, Vec<EntityId>) {
        let mut support = Holdings::default();
        let mut denial = Holdings::default();
        let mut others = Holdings::default();
        for (memory, evidence) in evidence.iter().take(PREMISE_HITS).enumerate() {
            let mentioned: Vec<EntityId> = premise
                .holders
                .iter()
                .filter(|holder| evidence.mentions.contains(holder))
                .copied()
                .collect();
            for claim in &evidence.claims {
                let subject = claim.subject;
                if premise.holders.contains(&subject) {
                    if !premise.bears(claim) {
                        continue;
                    }
                    if claim.denied {
                        denial.add(subject, memory);
                    } else {
                        support.add(subject, memory);
                    }
                } else if premise.of_thing(claim) {
                    if !claim.denied {
                        for holder in &mentioned {
                            support.add(*holder, memory);
                        }
                    }
                } else if !cue.asked.contains(&subject)
                    && !claim.denied
                    && mentioned.is_empty()
                    && !premise.things.is_empty()
                    && premise.bears(claim)
                {
                    others.add(subject, memory);
                }
            }
        }
        let supporting = support.memories();
        let denying = denial.memories().len();
        let strongest_supports = supporting.first() == Some(&0);
        if !strongest_supports && denying >= CORROBORATION && denying > supporting.len() {
            (PremiseState::Contradicted, Vec::new())
        } else if !supporting.is_empty() {
            (PremiseState::Supported, support.subjects())
        } else if !others.corroborated().is_empty() {
            (PremiseState::Contradicted, others.corroborated())
        } else {
            (PremiseState::NoEvidence, Vec::new())
        }
    }

    /// The judgement of a premise presupposing each of `named` is held. A
    /// named entity is held in a memory where it is the subject or object of
    /// an affirming live claim, or where it is mentioned and no claim of the
    /// memory denies the premise. A denying claim bears on the premise when a
    /// named entity holds it, of the asked relation when there is one, and
    /// about another named entity when the cue names several. Supported
    /// names every named entity, in cue order.
    fn judge_presupposed(
        named: &[EntityId],
        elements: &Elements,
        evidence: &[Evidence],
    ) -> (PremiseState, Vec<EntityId>) {
        let mut held: Vec<EntityId> = Vec::new();
        let mut holding: Vec<usize> = Vec::new();
        let mut denial = Holdings::default();
        for (memory, evidence) in evidence.iter().enumerate() {
            let mut denies = false;
            let mut holds = false;
            let mut hold = |entity: EntityId| {
                if named.contains(&entity) {
                    holds = true;
                    if !held.contains(&entity) {
                        held.push(entity);
                    }
                }
            };
            for claim in &evidence.claims {
                if claim.denied {
                    let about_named = named.len() == 1
                        || claim.object.is_some_and(|object| {
                            object != claim.subject && named.contains(&object)
                        });
                    if named.contains(&claim.subject) && elements.of_relation(claim) && about_named
                    {
                        denial.add(claim.subject, memory);
                        denies = true;
                    }
                } else {
                    hold(claim.subject);
                    if let Some(object) = claim.object {
                        hold(object);
                    }
                }
            }
            if !denies {
                for mention in &evidence.mentions {
                    hold(*mention);
                }
            }
            if holds {
                holding.push(memory);
            }
        }
        let denying = denial.memories().len();
        let strongest_holds = holding.first() == Some(&0);
        if !strongest_holds && denying >= CORROBORATION && denying > holding.len() {
            (PremiseState::Contradicted, Vec::new())
        } else if named.iter().all(|entity| held.contains(entity)) {
            (PremiseState::Supported, named.to_vec())
        } else {
            (PremiseState::NoEvidence, Vec::new())
        }
    }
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
    fn from(check: &PremiseCheck) -> Self {
        Self {
            state: match check.state {
                PremiseState::Supported => PremiseStateWire::Supported,
                PremiseState::Contradicted => PremiseStateWire::Contradicted,
                PremiseState::NoEvidence => PremiseStateWire::NoEvidence,
            },
            asked: check.asked.iter().map(|id| id.to_bytes()).collect(),
            found: check.found.iter().map(|id| id.to_bytes()).collect(),
        }
    }
}

#[cfg(test)]
#[path = "resident_exact_recall_premise_tests.rs"]
mod tests;
