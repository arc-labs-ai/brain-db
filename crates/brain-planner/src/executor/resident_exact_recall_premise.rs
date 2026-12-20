//! Whether a passage recall's evidence holds the cue's premise.
//!
//! Judged by entity ids alone: the entities the cue names, as the recall's
//! slots resolved them, against the subjects of the facts that matched the
//! cue in the strongest answering memories. When the cue puts some of the
//! named entities in the subject role of the asked relation, only those can
//! hold the premise; the others it names are what the relation is asked
//! about. The role is read from where the cue spells the relation, never from
//! the cue's other words.

use brain_core::{EntityId, PredicateId};
use brain_protocol::ops::memory::{PremiseStateWire, PremiseWire};

use crate::plan::recall::{RecallSlots, SpelledRelation, SubjectOperand, TraversalDirection};

/// How many of the strongest answering memories the judgement reads.
pub const PREMISE_HITS: usize = 3;

/// The confidence at which a memory answers the cue; see the relevance judgement.
const ANSWERS_CUE: f32 = 0.5;

/// The subject and predicate of one fact that matched the cue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct FactKey {
    pub subject: EntityId,
    pub predicate: PredicateId,
}

/// The judgement of a premise.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PremiseState {
    /// A matching fact has a named entity in the asked subject role as its
    /// subject.
    Supported,
    /// The matching facts hold for other subjects and for none of the named
    /// entities.
    Contradicted,
    /// No fact matched the cue in the answering memories.
    NoEvidence,
}

/// The premise judgement with the entities it compared.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct PremiseCheck {
    state: PremiseState,
    asked: Vec<EntityId>,
    found: Vec<EntityId>,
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

    /// The named entities holding a matching fact when supported; the other
    /// subjects holding the matching facts when contradicted.
    #[must_use]
    pub fn found(&self) -> &[EntityId] {
        &self.found
    }

    /// Judges the premise of a cue whose slots are `slots` against the facts
    /// matched in `hits`, given in rank order with their confidence.
    /// `spelled` gives where the cue spells a predicate, read when the cue's
    /// relation did not resolve. `None` when the cue names no resolved entity.
    ///
    /// - "Did Caroline sign up for a pottery class?", matching facts
    ///   `Melanie sign_up_for class` and `pottery class start_on Monday`
    ///   → contradicted, found Melanie: the class is what the relation is
    ///   asked about, not who is asked to hold it.
    #[must_use]
    pub fn of_slots<'a>(
        slots: &RecallSlots,
        spelled: impl Fn(PredicateId) -> Option<SpelledRelation>,
        hits: impl IntoIterator<Item = (f32, &'a [FactKey])>,
    ) -> Option<Self> {
        Self::judge(
            Self::named_entities(slots),
            |facts| Self::subject_role(slots, distinct_predicates(facts).filter_map(&spelled)),
            slots.relation().resolved().copied(),
            hits,
        )
    }

    /// Judges the premise of a cue whose slots are `slots` when the recall
    /// found no memory that answers it. `claims` gives the live claims each
    /// of the strongest ranked candidates holds, in rank order before the
    /// cutoff; it is read only when the cue names a resolved entity. A claim
    /// counts when it is of the cue's resolved relation, or, when no relation
    /// resolved, of a predicate the cue spells (`spelled`). A candidate's
    /// confidence is not read: a claim of the asked relation held by another
    /// subject is what kept it from answering. `None` when the cue names no
    /// resolved entity.
    ///
    /// - "What class did Caroline sign up for?", candidate claim `Melanie sign_up_for class`
    ///   → contradicted, found Melanie.
    /// - "What did Caroline bake?", same candidate → no evidence.
    #[must_use]
    pub fn of_unanswered(
        slots: &RecallSlots,
        spelled: impl Fn(PredicateId) -> Option<SpelledRelation>,
        claims: impl FnOnce() -> Vec<Vec<FactKey>>,
    ) -> Option<Self> {
        let asked = Self::named_entities(slots);
        if asked.is_empty() {
            return None;
        }
        let ranked = claims();
        let ranked = ranked.iter().map(Vec::as_slice);
        match slots.relation().resolved().copied() {
            Some(relation) => Self::judge_unanswered(
                asked,
                |predicate| predicate == relation,
                |_| Self::subject_role(slots, std::iter::empty()),
                ranked,
            ),
            None => {
                let mut relations: Vec<(PredicateId, Option<SpelledRelation>)> = Vec::new();
                for facts in ranked.clone().take(PREMISE_HITS) {
                    for predicate in distinct_predicates(facts) {
                        if !relations.iter().any(|(seen, _)| *seen == predicate) {
                            relations.push((predicate, spelled(predicate)));
                        }
                    }
                }
                let spells = |predicate: PredicateId| {
                    relations
                        .iter()
                        .any(|(seen, relation)| *seen == predicate && relation.is_some())
                };
                Self::judge_unanswered(
                    asked,
                    spells,
                    |_| {
                        Self::subject_role(
                            slots,
                            relations
                                .iter()
                                .filter_map(|(_, relation)| relation.clone()),
                        )
                    },
                    ranked,
                )
            }
        }
    }

    /// [`Self::of_unanswered`] for the `asked` entities, counting the claims
    /// of the predicates `asks` accepts among the first [`PREMISE_HITS`]
    /// ranked candidates; `holders` is as in [`Self::judge`].
    #[must_use]
    pub fn judge_unanswered<'a>(
        asked: Vec<EntityId>,
        asks: impl Fn(PredicateId) -> bool,
        holders: impl FnOnce(&[FactKey]) -> Option<Vec<EntityId>>,
        ranked: impl IntoIterator<Item = &'a [FactKey]>,
    ) -> Option<Self> {
        let facts: Vec<FactKey> = ranked
            .into_iter()
            .take(PREMISE_HITS)
            .flat_map(|facts| facts.iter().copied())
            .filter(|fact| asks(fact.predicate))
            .collect();
        Self::judge(asked, holders, None, [(1.0, facts.as_slice())])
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
    /// asks: by the resolved relation's operand directions, else by where
    /// the cue spells each of `spelled`. `None` when the cue puts none there.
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
        (!holders.is_empty()).then_some(holders)
    }

    /// Judges whether the facts matched in `hits` hold for the `asked`
    /// entities; only facts of `relation` count when the cue resolved one.
    /// `holders` gives, from the counted facts, the named entities the cue
    /// puts in the subject role of the relation it asks; `None` when it puts
    /// none there, and then every named entity may hold a fact.
    ///
    /// - "What did Joanna win?", top fact `Nate win tournament` → contradicted, found Nate.
    /// - "What did Nate win?", top fact `Nate win tournament` → supported, found Nate.
    /// - "What did Joanna win?", answering memories hold no fact → no evidence.
    #[must_use]
    pub fn judge<'a>(
        asked: Vec<EntityId>,
        holders: impl FnOnce(&[FactKey]) -> Option<Vec<EntityId>>,
        relation: Option<PredicateId>,
        hits: impl IntoIterator<Item = (f32, &'a [FactKey])>,
    ) -> Option<Self> {
        if asked.is_empty() {
            return None;
        }
        let facts: Vec<FactKey> = hits
            .into_iter()
            .filter(|(confidence, _)| *confidence >= ANSWERS_CUE)
            .take(PREMISE_HITS)
            .flat_map(|(_, facts)| facts.iter().copied())
            .filter(|fact| relation.is_none_or(|relation| fact.predicate == relation))
            .collect();
        let holders = holders(&facts);
        Some(Self::classify(asked, holders.as_deref(), &facts))
    }

    /// Supported when a fact's subject is a named entity in the subject role
    /// (any named entity when `holders` is `None`); contradicted when only
    /// subjects the cue does not name hold the facts. A fact held by a named
    /// entity outside the subject role neither supports nor contradicts.
    fn classify(asked: Vec<EntityId>, holders: Option<&[EntityId]>, facts: &[FactKey]) -> Self {
        let holds = holders.unwrap_or(&asked);
        let mut supported = Vec::new();
        let mut others = Vec::new();
        for fact in facts {
            let bucket = if holds.contains(&fact.subject) {
                &mut supported
            } else if asked.contains(&fact.subject) {
                continue;
            } else {
                &mut others
            };
            if !bucket.contains(&fact.subject) {
                bucket.push(fact.subject);
            }
        }
        let (state, found) = if !supported.is_empty() {
            (PremiseState::Supported, supported)
        } else if !others.is_empty() {
            (PremiseState::Contradicted, others)
        } else {
            (PremiseState::NoEvidence, Vec::new())
        };
        Self {
            state,
            asked,
            found,
        }
    }
}

/// The predicates of `facts`, once each, in order.
fn distinct_predicates(facts: &[FactKey]) -> impl Iterator<Item = PredicateId> + '_ {
    facts.iter().enumerate().filter_map(|(at, fact)| {
        (!facts[..at]
            .iter()
            .any(|seen| seen.predicate == fact.predicate))
        .then_some(fact.predicate)
    })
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
mod tests {
    use brain_core::{EntityId, PredicateId};

    use super::{FactKey, PremiseCheck, PremiseState, PREMISE_HITS};

    fn entity(byte: u8) -> EntityId {
        EntityId::from_bytes([byte; 16])
    }

    fn fact(subject: u8, predicate: u32) -> FactKey {
        FactKey {
            subject: entity(subject),
            predicate: PredicateId::from(predicate),
        }
    }

    const JOANNA: u8 = 1;
    const NATE: u8 = 2;
    const CAROLINE: u8 = 3;
    const MELANIE: u8 = 4;
    const POTTERY_CLASS: u8 = 5;
    const WIN: u32 = 7;
    const BAKE: u32 = 8;
    const SIGN_UP_FOR: u32 = 9;
    const START_ON: u32 = 10;

    fn judged(asked: &[u8], relation: Option<u32>, hits: &[(f32, Vec<FactKey>)]) -> PremiseCheck {
        PremiseCheck::judge(
            asked.iter().copied().map(entity).collect(),
            |_| None,
            relation.map(PredicateId::from),
            hits.iter()
                .map(|(confidence, facts)| (*confidence, facts.as_slice())),
        )
        .expect("a cue naming an entity is judged")
    }

    #[test]
    fn a_question_about_one_person_answered_by_anothers_fact_is_contradicted() {
        let check = judged(&[JOANNA], None, &[(0.9, vec![fact(NATE, WIN)])]);
        assert_eq!(check.state(), PremiseState::Contradicted);
        assert_eq!(check.found(), [entity(NATE)]);
        assert_eq!(check.asked(), [entity(JOANNA)]);
    }

    #[test]
    fn a_fact_held_by_the_named_person_supports_the_premise() {
        let check = judged(
            &[NATE],
            None,
            &[(0.9, vec![fact(JOANNA, BAKE), fact(NATE, WIN)])],
        );
        assert_eq!(check.state(), PremiseState::Supported);
        assert_eq!(check.found(), [entity(NATE)]);
    }

    #[test]
    fn answering_memories_without_matched_facts_are_no_evidence() {
        let check = judged(&[JOANNA], None, &[(0.9, Vec::new())]);
        assert_eq!(check.state(), PremiseState::NoEvidence);
        assert!(check.found().is_empty());
    }

    #[test]
    fn a_resolved_relation_only_counts_facts_of_that_predicate() {
        let hits = [(0.9, vec![fact(JOANNA, BAKE), fact(NATE, WIN)])];
        assert_eq!(
            judged(&[JOANNA], Some(WIN), &hits).state(),
            PremiseState::Contradicted
        );
        assert_eq!(
            judged(&[JOANNA], Some(BAKE), &hits).state(),
            PremiseState::Supported
        );
    }

    #[test]
    fn memories_that_do_not_answer_the_cue_and_memories_past_the_strongest_are_not_read() {
        let mut hits = vec![(0.2, vec![fact(JOANNA, WIN)])];
        hits.extend((0..PREMISE_HITS).map(|_| (0.9, vec![fact(NATE, WIN)])));
        hits.push((0.9, vec![fact(JOANNA, WIN)]));
        assert_eq!(
            judged(&[JOANNA], None, &hits).state(),
            PremiseState::Contradicted
        );
    }

    fn unanswered(asked: &[u8], relation: Option<u32>, ranked: &[Vec<FactKey>]) -> PremiseCheck {
        PremiseCheck::judge_unanswered(
            asked.iter().copied().map(entity).collect(),
            |predicate| relation.map(PredicateId::from) == Some(predicate),
            |_| None,
            ranked.iter().map(Vec::as_slice),
        )
        .expect("a cue naming an entity is judged")
    }

    #[test]
    fn a_wrong_person_question_no_memory_answers_is_contradicted_by_the_ranked_holder() {
        let check = unanswered(
            &[JOANNA],
            Some(WIN),
            &[vec![fact(NATE, WIN), fact(NATE, BAKE)]],
        );
        assert_eq!(check.state(), PremiseState::Contradicted);
        assert_eq!(check.asked(), [entity(JOANNA)]);
        assert_eq!(check.found(), [entity(NATE)]);
    }

    #[test]
    fn an_unanswered_question_whose_relation_nobody_ranked_holds_has_no_evidence() {
        let check = unanswered(&[JOANNA], Some(WIN), &[vec![fact(NATE, BAKE)]]);
        assert_eq!(check.state(), PremiseState::NoEvidence);
        assert!(check.found().is_empty());
    }

    #[test]
    fn an_unanswered_question_asking_a_relation_no_candidate_holds_has_no_evidence() {
        let check = unanswered(&[JOANNA], None, &[vec![fact(NATE, WIN)]]);
        assert_eq!(check.state(), PremiseState::NoEvidence);
    }

    #[test]
    fn an_unanswered_question_reads_only_the_strongest_ranked_candidates() {
        let mut ranked: Vec<Vec<FactKey>> = (0..PREMISE_HITS).map(|_| Vec::new()).collect();
        ranked.push(vec![fact(NATE, WIN)]);
        assert_eq!(
            unanswered(&[JOANNA], Some(WIN), &ranked).state(),
            PremiseState::NoEvidence
        );
    }

    #[test]
    fn a_cue_naming_no_entity_is_not_judged() {
        let hits = [(0.9, vec![fact(NATE, WIN)])];
        assert!(PremiseCheck::judge(
            Vec::new(),
            |_| None,
            None,
            hits.iter()
                .map(|(confidence, facts)| (*confidence, facts.as_slice())),
        )
        .is_none());
    }

    /// "Did Caroline sign up for a pottery class?": the cue puts Caroline in
    /// the subject role of the relation it asks; the class is its object.
    fn caroline_holds(_: &[FactKey]) -> Option<Vec<EntityId>> {
        Some(vec![entity(CAROLINE)])
    }

    fn person_and_thing(facts: Vec<FactKey>) -> PremiseCheck {
        PremiseCheck::judge(
            vec![entity(CAROLINE), entity(POTTERY_CLASS)],
            caroline_holds,
            None,
            [(0.9, facts.as_slice())],
        )
        .expect("a cue naming an entity is judged")
    }

    #[test]
    fn a_person_and_thing_question_whose_fact_another_person_holds_is_contradicted() {
        let check = person_and_thing(vec![
            fact(MELANIE, SIGN_UP_FOR),
            fact(POTTERY_CLASS, START_ON),
        ]);
        assert_eq!(check.state(), PremiseState::Contradicted);
        assert_eq!(check.found(), [entity(MELANIE)]);
        assert_eq!(check.asked(), [entity(CAROLINE), entity(POTTERY_CLASS)]);
    }

    #[test]
    fn a_person_and_thing_question_whose_fact_the_named_person_holds_is_supported() {
        let check = person_and_thing(vec![
            fact(MELANIE, SIGN_UP_FOR),
            fact(POTTERY_CLASS, START_ON),
            fact(CAROLINE, SIGN_UP_FOR),
        ]);
        assert_eq!(check.state(), PremiseState::Supported);
        assert_eq!(check.found(), [entity(CAROLINE)]);
    }

    #[test]
    fn a_fact_held_only_by_the_thing_asked_about_is_no_evidence_for_the_named_person() {
        let check = person_and_thing(vec![fact(POTTERY_CLASS, START_ON)]);
        assert_eq!(check.state(), PremiseState::NoEvidence);
        assert!(check.found().is_empty());
    }

    #[test]
    fn a_question_naming_only_a_thing_is_supported_by_a_fact_the_thing_holds() {
        let check = PremiseCheck::judge(
            vec![entity(POTTERY_CLASS)],
            |_| None,
            None,
            [(
                0.9,
                [fact(MELANIE, SIGN_UP_FOR), fact(POTTERY_CLASS, START_ON)].as_slice(),
            )],
        )
        .expect("a cue naming an entity is judged");
        assert_eq!(check.state(), PremiseState::Supported);
        assert_eq!(check.found(), [entity(POTTERY_CLASS)]);
    }

    #[test]
    fn an_unanswered_person_and_thing_question_is_contradicted_by_the_other_holder_only() {
        let check = PremiseCheck::judge_unanswered(
            vec![entity(CAROLINE), entity(POTTERY_CLASS)],
            |predicate| predicate == PredicateId::from(SIGN_UP_FOR),
            caroline_holds,
            [[fact(POTTERY_CLASS, SIGN_UP_FOR), fact(MELANIE, SIGN_UP_FOR)].as_slice()],
        )
        .expect("a cue naming an entity is judged");
        assert_eq!(check.state(), PremiseState::Contradicted);
        assert_eq!(check.found(), [entity(MELANIE)]);
    }
}
