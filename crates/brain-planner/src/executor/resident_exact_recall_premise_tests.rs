use brain_core::{EntityId, PredicateId};
use brain_metadata::attribution::{MemoryClaim, MemoryClaims};
use brain_protocol::ops::memory::{PremiseStateWire, PremiseWire};

use super::{Elements, Evidence, Placement, PremiseCheck, PremiseCue, PremiseState};
use crate::plan::recall::RecallSlots;
use crate::query::RowPredicateSummary;

const JOANNA: u8 = 1;
const NATE: u8 = 2;
const CAROLINE: u8 = 3;
const MELANIE: u8 = 4;
const POTTERY_CLASS: u8 = 5;
const SCREENPLAY: u8 = 6;
const TURTLES: u8 = 7;
const YARA: u8 = 8;
const FIRSTBORN: u8 = 9;
const MARIA: u8 = 10;
const QADIR: u8 = 11;
const COOK: u8 = 12;
const SPEAKER: u8 = 13;
const MOMA: u8 = 14;
const MET: u8 = 15;
const BROOKLYN: u8 = 16;
const HAVE: u32 = 7;
const SIGN_UP_FOR: u32 = 9;
const START_ON: u32 = 10;
const SEE: u32 = 11;
const PLAN: u32 = 12;
const ARRIVE: u32 = 13;
const PROMOTE_TO: u32 = 14;
const ABIDE: u32 = 15;
const LEAVE_OFF: u32 = 16;
const TOUR: u32 = 17;
const ATTEND: u32 = 18;
const VISIT: u32 = 19;
const MENTOR: u32 = 20;

fn entity(byte: u8) -> EntityId {
    EntityId::from_bytes([byte; 16])
}

fn entities(bytes: &[u8]) -> Vec<EntityId> {
    bytes.iter().copied().map(entity).collect()
}

/// The premise of a cue naming `asked`.
fn cue(asked: &[u8]) -> PremiseCue {
    PremiseCue {
        asked: entities(asked),
    }
}

/// A claim of `subject` about nothing the cue can name.
fn fact(subject: u8, predicate: u32) -> MemoryClaim {
    MemoryClaim {
        subject: entity(subject),
        predicate: PredicateId::from(predicate),
        object: None,
        denied: false,
    }
}

/// A claim of `subject` about the entity `object`.
fn about(subject: u8, predicate: u32, object: u8) -> MemoryClaim {
    MemoryClaim {
        object: Some(entity(object)),
        ..fact(subject, predicate)
    }
}

fn denied(claim: MemoryClaim) -> MemoryClaim {
    MemoryClaim {
        denied: true,
        ..claim
    }
}

fn memory(claims: Vec<MemoryClaim>) -> Evidence {
    Evidence {
        claims,
        mentions: Vec::new(),
    }
}

/// A memory holding `claims` that mentions `mentions`.
fn mentioning(mentions: &[u8], claims: Vec<MemoryClaim>) -> Evidence {
    Evidence {
        claims,
        mentions: entities(mentions),
    }
}

/// The holders the cue puts in the subject role and the things beside them,
/// asking `relation` when it has one.
fn role(holders: &[u8], things: &[u8], relation: Option<u32>) -> Elements {
    Elements {
        placement: Placement::Held {
            holders: entities(holders),
            things: entities(things),
        },
        relation: relation.map(PredicateId::from).into_iter().collect(),
    }
}

/// Named entities the cue places outside the subject role, asking
/// `relation` when it has one.
fn unplaced(asked: &[u8], relation: Option<u32>) -> Elements {
    Elements {
        placement: Placement::Presupposed(entities(asked)),
        relation: relation.map(PredicateId::from).into_iter().collect(),
    }
}

fn judged(cue: &PremiseCue, elements: &Elements, evidence: &[Evidence]) -> PremiseCheck {
    PremiseCheck::judge(cue, elements, evidence)
        .expect("a cue naming an entity and a relation or a thing is judged")
}

#[test]
fn a_named_person_linked_to_the_named_thing_by_an_answering_memory_supports_the_premise() {
    // "How long has Nate had his turtles?"
    let check = judged(
        &cue(&[NATE, TURTLES]),
        &unplaced(&[NATE, TURTLES], None),
        &[memory(vec![about(NATE, HAVE, TURTLES)])],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    assert_eq!(check.found(), entities(&[NATE, TURTLES]));
}

#[test]
fn a_person_alone_with_no_relation_or_thing_the_slots_place_is_not_judged() {
    // "How long has Nate had his snakes?": snakes names nothing stored.
    let snakes = PremiseCheck::judge(
        &cue(&[NATE]),
        &unplaced(&[NATE], None),
        &[memory(vec![about(NATE, HAVE, TURTLES)])],
    );
    assert_eq!(snakes, None);
    // "What is Maria's role now?": role and now name nothing stored.
    let role_now = PremiseCheck::judge(
        &cue(&[MARIA]),
        &role(&[MARIA], &[], None),
        &[memory(vec![fact(MARIA, PROMOTE_TO)])],
    );
    assert_eq!(role_now, None);
}

#[test]
fn another_things_claims_in_a_memory_naming_the_possessor_never_contradict_its_premise() {
    // "On what date was Yara's child born?" over "Yara's firstborn arrived
    // on the night the year turns over" and "Xenia's firstborn arrived on
    // the longest day of the year": the firstborn holds the claims.
    let evidence = [
        memory(vec![fact(FIRSTBORN, ARRIVE)]),
        memory(vec![fact(FIRSTBORN, ARRIVE)]),
    ];
    assert_eq!(
        PremiseCheck::judge(&cue(&[YARA]), &role(&[YARA], &[], None), &evidence),
        None
    );
    let born = judged(&cue(&[YARA]), &role(&[YARA], &[], Some(ARRIVE)), &evidence);
    assert_eq!(born.state(), PremiseState::NoEvidence);
    assert!(born.found().is_empty());
}

#[test]
fn another_subjects_claims_about_a_thing_the_cue_does_not_name_never_contradict() {
    // "What food should we avoid serving Qadir?" over memories in which the
    // cook leaves things off the plate.
    let evidence = [
        memory(vec![denied(fact(QADIR, ABIDE)), fact(COOK, LEAVE_OFF)]),
        memory(vec![fact(COOK, LEAVE_OFF)]),
        memory(vec![fact(COOK, LEAVE_OFF)]),
    ];
    assert_eq!(
        PremiseCheck::judge(&cue(&[QADIR]), &unplaced(&[QADIR], None), &evidence),
        None
    );
    let asked = judged(
        &cue(&[QADIR]),
        &unplaced(&[QADIR], Some(LEAVE_OFF)),
        &evidence,
    );
    assert_ne!(asked.state(), PremiseState::Contradicted);
}

#[test]
fn another_holder_of_exactly_the_possessed_thing_in_two_memories_contradicts_the_premise() {
    // "What are Nate's plans for his screenplay?"
    let check = judged(
        &cue(&[NATE, SCREENPLAY]),
        &role(&[NATE], &[SCREENPLAY], None),
        &[
            memory(vec![about(JOANNA, PLAN, SCREENPLAY)]),
            memory(vec![about(JOANNA, SEE, SCREENPLAY)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Contradicted);
    assert_eq!(check.found(), [entity(JOANNA)]);
    assert_eq!(
        PremiseWire::from(&check).state,
        PremiseStateWire::Contradicted
    );
}

#[test]
fn another_subjects_claims_on_the_asked_relation_without_the_thing_never_contradict() {
    // "What did Nate plan?": Joanna's plans for her screenplay.
    let check = judged(
        &cue(&[NATE]),
        &role(&[NATE], &[], Some(PLAN)),
        &[
            memory(vec![about(JOANNA, PLAN, SCREENPLAY)]),
            memory(vec![about(JOANNA, PLAN, SCREENPLAY)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
    assert!(check.found().is_empty());
}

#[test]
fn a_single_claim_about_another_subject_never_contradicts() {
    let check = judged(
        &cue(&[NATE, SCREENPLAY]),
        &role(&[NATE], &[SCREENPLAY], None),
        &[
            memory(vec![about(JOANNA, PLAN, SCREENPLAY)]),
            memory(Vec::new()),
        ],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
    assert!(check.found().is_empty());
}

#[test]
fn the_holders_claim_about_the_thing_outweighs_another_subjects_corroborated_claims() {
    let check = judged(
        &cue(&[JOANNA, SCREENPLAY]),
        &role(&[JOANNA], &[SCREENPLAY], None),
        &[
            memory(vec![about(NATE, SEE, SCREENPLAY)]),
            memory(vec![about(JOANNA, PLAN, SCREENPLAY)]),
            memory(vec![about(NATE, SEE, SCREENPLAY)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    assert_eq!(check.found(), [entity(JOANNA)]);
}

#[test]
fn the_holders_own_denials_in_two_memories_contradict_its_premise() {
    let check = judged(
        &cue(&[NATE, TURTLES]),
        &unplaced(&[NATE, TURTLES], None),
        &[
            memory(vec![fact(JOANNA, SEE)]),
            memory(vec![denied(about(NATE, HAVE, TURTLES))]),
            memory(vec![denied(about(NATE, HAVE, TURTLES))]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Contradicted);
    assert!(check.found().is_empty());
}

#[test]
fn the_strongest_answering_memory_supporting_the_premise_is_never_outweighed() {
    let check = judged(
        &cue(&[NATE, TURTLES]),
        &unplaced(&[NATE, TURTLES], None),
        &[
            memory(vec![about(NATE, HAVE, TURTLES)]),
            memory(vec![denied(about(NATE, HAVE, TURTLES))]),
            memory(vec![denied(about(NATE, HAVE, TURTLES))]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    let weaker = judged(
        &cue(&[NATE, TURTLES]),
        &unplaced(&[NATE, TURTLES], None),
        &[
            memory(vec![denied(about(NATE, HAVE, TURTLES))]),
            memory(vec![about(NATE, HAVE, TURTLES)]),
            memory(vec![denied(about(NATE, HAVE, TURTLES))]),
        ],
    );
    assert_eq!(weaker.state(), PremiseState::Contradicted);
}

#[test]
fn named_entities_no_role_tells_apart_are_never_contradicted_by_a_third_subject() {
    let check = judged(
        &cue(&[NATE, TURTLES]),
        &unplaced(&[NATE, TURTLES], None),
        &[
            memory(vec![about(JOANNA, HAVE, TURTLES)]),
            memory(vec![about(JOANNA, HAVE, TURTLES)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
}

#[test]
fn an_asked_relation_counts_only_claims_of_that_predicate_about_the_thing() {
    // "Did Caroline sign up for a pottery class?"
    let premise = cue(&[CAROLINE, POTTERY_CLASS]);
    let melanie_signed_up = [
        memory(vec![
            about(MELANIE, SIGN_UP_FOR, POTTERY_CLASS),
            about(CAROLINE, START_ON, POTTERY_CLASS),
        ]),
        memory(vec![about(MELANIE, SIGN_UP_FOR, POTTERY_CLASS)]),
    ];
    let check = judged(
        &premise,
        &role(&[CAROLINE], &[POTTERY_CLASS], Some(SIGN_UP_FOR)),
        &melanie_signed_up,
    );
    assert_eq!(check.state(), PremiseState::Contradicted);
    assert_eq!(check.found(), [entity(MELANIE)]);
    let other_relation = judged(
        &premise,
        &role(&[CAROLINE], &[POTTERY_CLASS], Some(START_ON)),
        &melanie_signed_up,
    );
    assert_eq!(other_relation.state(), PremiseState::Supported);
    assert_eq!(other_relation.found(), [entity(CAROLINE)]);
}

#[test]
fn a_claim_held_by_the_thing_itself_is_no_evidence_for_the_holder() {
    let check = judged(
        &cue(&[CAROLINE, POTTERY_CLASS]),
        &role(&[CAROLINE], &[POTTERY_CLASS], Some(SIGN_UP_FOR)),
        &[
            memory(vec![about(POTTERY_CLASS, SIGN_UP_FOR, POTTERY_CLASS)]),
            memory(vec![fact(POTTERY_CLASS, SIGN_UP_FOR)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
    assert!(check.found().is_empty());
}

#[test]
fn a_cue_naming_no_entity_or_nothing_beyond_its_names_is_not_judged() {
    let evidence = [memory(vec![about(NATE, HAVE, TURTLES)])];
    assert!(PremiseCheck::judge(&cue(&[]), &unplaced(&[], Some(HAVE)), &evidence).is_none());
    assert!(PremiseCheck::judge(&cue(&[NATE]), &unplaced(&[NATE], None), &evidence).is_none());
    assert!(
        PremiseCheck::judge(&cue(&[NATE]), &unplaced(&[NATE], Some(HAVE)), &evidence).is_some()
    );
}

#[test]
fn a_things_own_claim_in_a_memory_mentioning_its_possessor_supports_the_possessor() {
    // "When did Yara's firstborn arrive?" over "Yara's firstborn arrived on
    // the night the year turns over".
    let premise = cue(&[YARA, FIRSTBORN]);
    let elements = role(&[YARA], &[FIRSTBORN], Some(ARRIVE));
    let check = judged(
        &premise,
        &elements,
        &[mentioning(
            &[YARA, FIRSTBORN],
            vec![fact(FIRSTBORN, ARRIVE)],
        )],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    assert_eq!(check.found(), [entity(YARA)]);
    let elsewhere = judged(
        &premise,
        &elements,
        &[mentioning(&[FIRSTBORN], vec![fact(FIRSTBORN, ARRIVE)])],
    );
    assert_eq!(elsewhere.state(), PremiseState::NoEvidence);
}

#[test]
fn another_subjects_claims_in_memories_mentioning_the_holder_never_contradict() {
    // "What are Nate's plans for his screenplay?" over memories in which
    // Joanna plans for the screenplay Nate is mentioned beside.
    let check = judged(
        &cue(&[NATE, SCREENPLAY]),
        &role(&[NATE], &[SCREENPLAY], None),
        &[
            mentioning(&[NATE, JOANNA], vec![about(JOANNA, PLAN, SCREENPLAY)]),
            mentioning(&[NATE, JOANNA], vec![about(JOANNA, PLAN, SCREENPLAY)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
    assert!(check.found().is_empty());
}

#[test]
fn places_the_speaker_visited_held_by_the_answering_memories_support_their_question() {
    // "How many days passed between my visit to MoMA and the Met?": the
    // speaker toured one and attended an exhibit at the other.
    let premise = cue(&[MOMA, MET]);
    let evidence = [
        memory(vec![about(SPEAKER, ATTEND, MET)]),
        memory(vec![about(SPEAKER, TOUR, MOMA)]),
    ];
    let check = judged(&premise, &unplaced(&[MOMA, MET], None), &evidence);
    assert_eq!(check.state(), PremiseState::Supported);
    assert_eq!(check.found(), entities(&[MOMA, MET]));
    // "When did I visit MoMA and the Met?": the held claims tell the visits
    // by other predicates.
    let visited = judged(&premise, &unplaced(&[MOMA, MET], Some(VISIT)), &evidence);
    assert_eq!(visited.state(), PremiseState::Supported);
    // A memory that only mentions the place holds it.
    let mentioned = judged(
        &premise,
        &unplaced(&[MOMA, MET], None),
        &[
            mentioning(&[MET], Vec::new()),
            mentioning(&[MOMA], vec![fact(SPEAKER, TOUR)]),
        ],
    );
    assert_eq!(mentioned.state(), PremiseState::Supported);
}

#[test]
fn a_place_no_answering_memory_holds_leaves_the_speakers_question_without_evidence() {
    // "When did I visit MoMA?" over the speaker's visit to Brooklyn.
    let alone = judged(
        &cue(&[MOMA]),
        &unplaced(&[MOMA], Some(VISIT)),
        &[memory(vec![about(SPEAKER, VISIT, BROOKLYN)])],
    );
    assert_eq!(alone.state(), PremiseState::NoEvidence);
    assert!(alone.found().is_empty());
    // "Which did I visit first, MoMA or the Met?" when only the Met is held.
    let one_of_two = judged(
        &cue(&[MOMA, MET]),
        &unplaced(&[MOMA, MET], None),
        &[
            memory(vec![about(SPEAKER, ATTEND, MET)]),
            mentioning(&[BROOKLYN], vec![about(SPEAKER, VISIT, BROOKLYN)]),
        ],
    );
    assert_eq!(one_of_two.state(), PremiseState::NoEvidence);
    assert!(one_of_two.found().is_empty());
}

#[test]
fn two_named_things_no_answering_memory_mentions_have_no_evidence() {
    let check = judged(
        &cue(&[MOMA, MET]),
        &unplaced(&[MOMA, MET], None),
        &[
            mentioning(&[BROOKLYN], vec![about(SPEAKER, VISIT, BROOKLYN)]),
            memory(vec![fact(JOANNA, SEE)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
    assert!(check.found().is_empty());
}

#[test]
fn a_mention_in_memories_denying_the_premise_never_holds_it() {
    // "How long has Nate had his turtles?" over memories saying he never had.
    let check = judged(
        &cue(&[NATE, TURTLES]),
        &unplaced(&[NATE, TURTLES], None),
        &[
            memory(vec![fact(JOANNA, SEE)]),
            mentioning(&[NATE, TURTLES], vec![denied(about(NATE, HAVE, TURTLES))]),
            mentioning(&[NATE, TURTLES], vec![denied(about(NATE, HAVE, TURTLES))]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Contradicted);
    assert!(check.found().is_empty());
}

#[test]
fn a_stated_relation_between_two_placed_names_is_judged_by_its_direction() {
    // "Does Caroline mentor Melanie?": Caroline is the subject, Melanie the
    // object.
    let premise = cue(&[CAROLINE, MELANIE]);
    let elements = role(&[CAROLINE], &[MELANIE], Some(MENTOR));
    let stated = judged(
        &premise,
        &elements,
        &[memory(vec![about(CAROLINE, MENTOR, MELANIE)])],
    );
    assert_eq!(stated.state(), PremiseState::Supported);
    assert_eq!(stated.found(), [entity(CAROLINE)]);
    let reversed = judged(
        &premise,
        &elements,
        &[memory(vec![about(MELANIE, MENTOR, CAROLINE)])],
    );
    assert_eq!(reversed.state(), PremiseState::NoEvidence);
}

/// Answering memories in rank order: each holds the speaker's visit to one
/// place, the first `before` of them to a place the cue does not name.
fn answering(before: usize, named: &[u8]) -> Vec<(f32, MemoryClaims)> {
    let mut hits: Vec<(f32, MemoryClaims)> = (0..before)
        .map(|_| {
            (
                0.9,
                MemoryClaims {
                    claims: vec![about(SPEAKER, VISIT, BROOKLYN)],
                    mentions: entities(&[BROOKLYN]),
                },
            )
        })
        .collect();
    for place in named {
        hits.push((
            0.9,
            MemoryClaims {
                claims: vec![about(SPEAKER, VISIT, *place)],
                mentions: entities(&[*place]),
            },
        ));
    }
    hits
}

#[test]
fn each_further_named_place_widens_the_answering_memories_read_by_one() {
    let slots = RecallSlots::unbound(RowPredicateSummary::Unfiltered);
    let premise = cue(&[MET, MOMA]);
    let judge = |hits: Vec<(f32, MemoryClaims)>| {
        PremiseCheck::of_slots(&premise, &slots, |_| None, hits, |claims| claims)
            .expect("two named places are judged")
            .state()
    };
    // Met first, MoMA fourth: the strongest three and one more for MoMA.
    let mut fourth = answering(0, &[MET]);
    fourth.extend(answering(2, &[MOMA]));
    assert_eq!(judge(fourth), PremiseState::Supported);
    // MoMA fifth is past the memories read.
    let mut fifth = answering(0, &[MET]);
    fifth.extend(answering(3, &[MOMA]));
    assert_eq!(judge(fifth), PremiseState::NoEvidence);
    // A memory that does not answer the cue is never read.
    let mut weak = answering(0, &[MET]);
    weak.push((0.1, answering(0, &[MOMA]).remove(0).1));
    assert_eq!(judge(weak), PremiseState::NoEvidence);
}
