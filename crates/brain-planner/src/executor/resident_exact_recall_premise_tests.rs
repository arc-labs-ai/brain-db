use std::collections::HashSet;

use brain_core::nodes::{DeclaredAgent, ReferenceLabel};
use brain_core::{ClaimModality, EntityId, MemoryId, Polarity, PredicateId, StatementId};
use brain_metadata::attribution::{
    BoundSubject, ClaimBinding, ClaimTime, ExtractionState, HoldingClaim, Literal, MemoryEvidence,
    Quantity, SubjectBasis, SubjectReferences, UnresolvedFact, UnresolvedRelation,
};
use brain_metadata::EntityStanding;
use brain_protocol::ops::assertion_read::{DeclaredAgentView, ReferenceLabelView};
use brain_protocol::ops::memory::{
    PremiseBasisWire, PremiseContradictionWire, PremiseExtractionWire, PremiseStateWire,
    PremiseUnknownWire, PremiseWire,
};

use super::{
    unreached, Claim, Contradiction, Elements, Evidence, Extraction, Kinds, Placement, Possession,
    PremiseCheck, PremiseClaim, PremiseCue, PremiseLexicon, PremiseMemory, PremiseState, ReadFault,
    Rivals, Tie, Unknown, Unresolved, UnresolvedAbout, Value,
};
use crate::plan::recall::{RecallSlots, SpelledRelation};
use crate::query::RowPredicateSummary;
use crate::retrieval::fusion::DEFAULT_K;

const JIVARA: u8 = 1;
const VELK: u8 = 2;
const CORAVINE: u8 = 3;
const VEYRANA: u8 = 4;
const WEAVING_CLASS: u8 = 5;
const MANUSCRIPT: u8 = 6;
const FERRETS: u8 = 7;
const YARA: u8 = 8;
const FIRSTBORN: u8 = 9;
const NERIA: u8 = 10;
const QADIR: u8 = 11;
const COOK: u8 = 12;
const SPEAKER: u8 = 13;
const MOMA: u8 = 14;
const MET: u8 = 15;
const BROOKLYN: u8 = 16;
const HAVE: u32 = 7;
const SIGN_UP_FOR: u32 = 9;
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
const WRITE: u32 = 21;
const IMPLEMENT: u32 = 22;
const INTEGRATE: u32 = 23;
const ROUTES: u8 = 17;
const LOGIN_MODULE: u8 = 18;
const FEEDBACK: u8 = 19;
const IMPROVEMENTS: u8 = 20;

/// A memory id no other fixture memory has.
fn next_memory() -> MemoryId {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    MemoryId::from_raw(u128::from(
        NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
    ))
}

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
        values: Vec::new(),
    }
}

/// Whether `check` judged its premise contradicted, in any way.
fn contradicted(check: &PremiseCheck) -> bool {
    matches!(check.state(), PremiseState::Contradicted(_))
}

/// A claim of `subject` about nothing the cue can name.
fn fact(subject: u8, predicate: u32) -> Claim {
    Claim {
        statement: StatementId::new(),
        subject: entity(subject),
        basis: SubjectBasis::Composer(Some(ReferenceLabel::Named)),
        predicate: PredicateId::from(predicate),
        object: None,
        value: Value::None,
        single: false,
        exclusive: false,
        denied: false,
        modality: ClaimModality::Actual,
        since: None,
    }
}

/// A claim of `subject` about the entity `object`.
fn about(subject: u8, predicate: u32, object: u8) -> Claim {
    Claim {
        object: Some(entity(object)),
        value: Value::Entity(entity(object)),
        ..fact(subject, predicate)
    }
}

fn denied(claim: Claim) -> Claim {
    Claim {
        denied: true,
        ..claim
    }
}

/// `claim` as an intent rather than an act.
fn intended(claim: Claim) -> Claim {
    Claim {
        modality: ClaimModality::Intended,
        ..claim
    }
}

/// `claim`, holding from the world-time instant `at`.
fn dated(claim: Claim, at: u64) -> Claim {
    Claim {
        since: Some(at),
        ..claim
    }
}

fn memory(claims: Vec<Claim>) -> Evidence {
    Evidence {
        memory: next_memory(),
        extraction: Extraction::Settled,
        claims,
        unresolved: Vec::new(),
    }
}

/// `claim` as the store reads it: a statement binding its subject, an agent.
fn bound(claim: Claim) -> ClaimBinding {
    ClaimBinding::new(
        claim.statement,
        BoundSubject::Entity {
            id: claim.subject,
            agent: true,
        },
        claim.predicate,
        claim.value,
        if claim.denied {
            Polarity::Denied
        } else {
            Polarity::Affirmed
        },
        claim.modality,
        claim.since,
    )
}

/// A settled memory holding `claims`.
fn settled(claims: Vec<Claim>) -> MemoryEvidence {
    MemoryEvidence::new(
        next_memory(),
        ExtractionState::Settled,
        claims.into_iter().map(bound).collect(),
    )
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
        beside: Vec::new(),
        possessions: Vec::new(),
        kinds: Kinds::default(),
    }
}

/// Named entities the cue places outside the subject role, asking
/// `relation` when it has one.
fn unplaced(asked: &[u8], relation: Option<u32>) -> Elements {
    Elements {
        placement: Placement::Presupposed(entities(asked)),
        relation: relation.map(PredicateId::from).into_iter().collect(),
        beside: Vec::new(),
        possessions: Vec::new(),
        kinds: Kinds::default(),
    }
}

fn judged(cue: &PremiseCue, elements: &Elements, evidence: &[Evidence]) -> PremiseCheck {
    PremiseCheck::judge(cue, elements, evidence)
        .expect("a cue naming an entity and a relation or a thing is judged")
}

#[test]
fn a_named_person_linked_to_the_named_thing_by_an_answering_memory_supports_the_premise() {
    // "How long has Velk had his ferrets?"
    let check = judged(
        &cue(&[VELK, FERRETS]),
        &unplaced(&[VELK, FERRETS], None),
        &[memory(vec![about(VELK, HAVE, FERRETS)])],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    assert_eq!(check.found(), entities(&[VELK, FERRETS]));
}

#[test]
fn a_person_alone_with_no_relation_or_thing_the_slots_place_is_not_judged() {
    // "How long has Velk had his snakes?": snakes names nothing stored.
    let snakes = PremiseCheck::judge(
        &cue(&[VELK]),
        &unplaced(&[VELK], None),
        &[memory(vec![about(VELK, HAVE, FERRETS)])],
    );
    assert_eq!(snakes, None);
    // "What is Neria's role now?": role and now name nothing stored.
    let role_now = PremiseCheck::judge(
        &cue(&[NERIA]),
        &role(&[NERIA], &[], None),
        &[memory(vec![fact(NERIA, PROMOTE_TO)])],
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
    // The firstborn's arrivals are another subject's acts: unknown, never a
    // contradiction.
    let born = judged(&cue(&[YARA]), &role(&[YARA], &[], Some(ARRIVE)), &evidence);
    assert_eq!(born.state(), PremiseState::Unknown(Unknown::OtherHolder));
    assert_eq!(born.found(), [entity(FIRSTBORN)]);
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
    assert!(!contradicted(&asked), "{:?}", asked.state());
}

#[test]
fn the_holders_claim_about_the_thing_outweighs_another_subjects_claims() {
    let check = judged(
        &cue(&[JIVARA, MANUSCRIPT]),
        &role(&[JIVARA], &[MANUSCRIPT], None),
        &[
            memory(vec![about(VELK, SEE, MANUSCRIPT)]),
            memory(vec![about(JIVARA, PLAN, MANUSCRIPT)]),
            memory(vec![about(VELK, SEE, MANUSCRIPT)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    assert_eq!(check.found(), [entity(JIVARA)]);
}

#[test]
fn the_holders_own_denials_in_two_memories_contradict_its_premise() {
    let check = judged(
        &cue(&[VELK, FERRETS]),
        &unplaced(&[VELK, FERRETS], None),
        &[
            memory(vec![fact(JIVARA, SEE)]),
            memory(vec![denied(about(VELK, HAVE, FERRETS))]),
            memory(vec![denied(about(VELK, HAVE, FERRETS))]),
        ],
    );
    assert!(contradicted(&check), "{:?}", check.state());
    assert!(check.found().is_empty());
}

#[test]
fn the_strongest_answering_memory_supporting_the_premise_is_never_outweighed() {
    // The affirmation holds from after both denials, so it ends them.
    let check = judged(
        &cue(&[VELK, FERRETS]),
        &unplaced(&[VELK, FERRETS], None),
        &[
            memory(vec![dated(about(VELK, HAVE, FERRETS), 30)]),
            memory(vec![dated(denied(about(VELK, HAVE, FERRETS)), 10)]),
            memory(vec![dated(denied(about(VELK, HAVE, FERRETS)), 20)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    assert!(check.contested().is_empty());
    // A later denial ends the affirmation, and two denials contradict.
    let weaker = judged(
        &cue(&[VELK, FERRETS]),
        &unplaced(&[VELK, FERRETS], None),
        &[
            memory(vec![dated(denied(about(VELK, HAVE, FERRETS)), 30)]),
            memory(vec![dated(about(VELK, HAVE, FERRETS), 10)]),
            memory(vec![dated(denied(about(VELK, HAVE, FERRETS)), 20)]),
        ],
    );
    assert!(contradicted(&weaker), "{:?}", weaker.state());
}

#[test]
fn named_entities_no_role_tells_apart_are_never_contradicted_by_a_third_subject() {
    let check = judged(
        &cue(&[VELK, FERRETS]),
        &unplaced(&[VELK, FERRETS], None),
        &[
            memory(vec![about(JIVARA, HAVE, FERRETS)]),
            memory(vec![about(JIVARA, HAVE, FERRETS)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
}

#[test]
fn a_claim_held_by_the_thing_itself_is_no_evidence_for_the_holder() {
    let check = judged(
        &cue(&[CORAVINE, WEAVING_CLASS]),
        &role(&[CORAVINE], &[WEAVING_CLASS], Some(SIGN_UP_FOR)),
        &[
            memory(vec![about(WEAVING_CLASS, SIGN_UP_FOR, WEAVING_CLASS)]),
            memory(vec![fact(WEAVING_CLASS, SIGN_UP_FOR)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
    assert!(check.found().is_empty());
}

#[test]
fn a_cue_naming_no_entity_or_nothing_beyond_its_names_is_not_judged() {
    let evidence = [memory(vec![about(VELK, HAVE, FERRETS)])];
    assert!(PremiseCheck::judge(&cue(&[]), &unplaced(&[], Some(HAVE)), &evidence).is_none());
    assert!(PremiseCheck::judge(&cue(&[VELK]), &unplaced(&[VELK], None), &evidence).is_none());
    assert!(
        PremiseCheck::judge(&cue(&[VELK]), &unplaced(&[VELK], Some(HAVE)), &evidence).is_some()
    );
}

#[test]
fn a_things_own_claim_binds_no_possessor() {
    // "When did Yara's firstborn arrive?" over "Yara's firstborn arrived on
    // the night the year turns over", Yara only named beside the claim.
    let check = judged(
        &cue(&[YARA, FIRSTBORN]),
        &role(&[YARA], &[FIRSTBORN], Some(ARRIVE)),
        &[memory(vec![fact(FIRSTBORN, ARRIVE)])],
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
    // A memory whose claims never place the place does not hold it.
    let unplaced_claims = judged(
        &premise,
        &unplaced(&[MOMA, MET], None),
        &[
            memory(vec![fact(SPEAKER, ATTEND)]),
            memory(vec![fact(SPEAKER, TOUR)]),
        ],
    );
    assert_eq!(unplaced_claims.state(), PremiseState::NoEvidence);
    // A memory stating nothing, or only committing to the place, holds
    // nothing.
    for met in [
        memory(Vec::new()),
        memory(vec![intended(about(SPEAKER, VISIT, MET))]),
    ] {
        let unheld = judged(
            &premise,
            &unplaced(&[MOMA, MET], None),
            &[met, memory(vec![fact(SPEAKER, TOUR)])],
        );
        assert_eq!(unheld.state(), PremiseState::NoEvidence);
    }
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
            memory(vec![about(SPEAKER, VISIT, BROOKLYN)]),
        ],
    );
    assert_eq!(one_of_two.state(), PremiseState::NoEvidence);
    assert!(one_of_two.found().is_empty());
}

#[test]
fn two_named_things_no_answering_memory_holds_have_no_evidence() {
    let check = judged(
        &cue(&[MOMA, MET]),
        &unplaced(&[MOMA, MET], None),
        &[
            memory(vec![about(SPEAKER, VISIT, BROOKLYN)]),
            memory(vec![fact(JIVARA, SEE)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
    assert!(check.found().is_empty());
}

#[test]
fn denials_in_two_memories_contradict_a_presupposed_holding() {
    // "How long has Velk had his ferrets?" over memories saying he never had.
    let check = judged(
        &cue(&[VELK, FERRETS]),
        &unplaced(&[VELK, FERRETS], None),
        &[
            memory(vec![fact(JIVARA, SEE)]),
            memory(vec![denied(about(VELK, HAVE, FERRETS))]),
            memory(vec![denied(about(VELK, HAVE, FERRETS))]),
        ],
    );
    assert!(contradicted(&check), "{:?}", check.state());
    assert!(check.found().is_empty());
}

#[test]
fn a_stated_relation_between_two_placed_names_is_judged_by_its_direction() {
    // "Does Coravine mentor Veyrana?": Coravine is the subject, Veyrana the
    // object.
    let premise = cue(&[CORAVINE, VEYRANA]);
    let elements = role(&[CORAVINE], &[VEYRANA], Some(MENTOR));
    let stated = judged(
        &premise,
        &elements,
        &[memory(vec![about(CORAVINE, MENTOR, VEYRANA)])],
    );
    assert_eq!(stated.state(), PremiseState::Supported);
    assert_eq!(stated.found(), [entity(CORAVINE)]);
    let reversed = judged(
        &premise,
        &elements,
        &[memory(vec![about(VEYRANA, MENTOR, CORAVINE)])],
    );
    assert_eq!(reversed.state(), PremiseState::NoEvidence);
}

/// Answering memories in rank order: each holds the speaker's visit to one
/// place, the first `before` of them to a place the cue does not name.
fn answering(before: usize, named: &[u8]) -> Vec<(f32, MemoryEvidence)> {
    let mut hits: Vec<(f32, MemoryEvidence)> = (0..before)
        .map(|_| (0.9, settled(vec![about(SPEAKER, VISIT, BROOKLYN)])))
        .collect();
    for place in named {
        hits.push((0.9, settled(vec![about(SPEAKER, VISIT, *place)])));
    }
    hits
}

#[test]
fn each_further_named_place_widens_the_answering_memories_read_by_one() {
    let slots = RecallSlots::unbound(RowPredicateSummary::Unfiltered);
    let premise = cue(&[MET, MOMA]);
    let judge = |hits: Vec<(f32, MemoryEvidence)>| {
        PremiseCheck::of_slots(&premise, &slots, &Unrecorded, hits, Ok)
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

#[test]
fn an_affirmed_and_a_denied_claim_nothing_orders_contest_the_premise_and_name_both_memories() {
    // "How did I build the routes?" over "I never wrote the routes" and "I
    // implemented the routes", said on one day.
    let never = memory(vec![dated(denied(about(SPEAKER, WRITE, ROUTES)), 5)]);
    let implemented = memory(vec![dated(about(SPEAKER, IMPLEMENT, ROUTES), 5)]);
    let memories = [never.memory, implemented.memory];
    let check = judged(
        &cue(&[ROUTES]),
        &unplaced(&[ROUTES], None),
        &[never, implemented],
    );
    assert_eq!(check.state(), PremiseState::Contested);
    assert_eq!(check.found(), [entity(ROUTES)]);
    assert_eq!(check.contested(), memories);
    assert_eq!(PremiseWire::from(&check).state, PremiseStateWire::Contested);
    // Undated claims are not ordered either.
    let undated = judged(
        &cue(&[ROUTES]),
        &unplaced(&[ROUTES], None),
        &[
            memory(vec![denied(about(SPEAKER, WRITE, ROUTES))]),
            memory(vec![about(SPEAKER, IMPLEMENT, ROUTES)]),
        ],
    );
    assert_eq!(undated.state(), PremiseState::Contested);
}

#[test]
fn a_named_holders_own_affirmation_and_denial_on_one_day_contest_its_premise() {
    // "How long has Velk had his ferrets?" over "Velk has ferrets" and "Velk
    // never had ferrets", said the same day.
    let check = judged(
        &cue(&[VELK, FERRETS]),
        &role(&[VELK], &[FERRETS], None),
        &[
            memory(vec![dated(denied(about(VELK, HAVE, FERRETS)), 5)]),
            memory(vec![fact(JIVARA, SEE)]),
            memory(vec![dated(about(VELK, HAVE, FERRETS), 5)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Contested);
    assert_eq!(check.found(), [entity(VELK)]);
    assert_eq!(check.contested().len(), 2);
}

#[test]
fn a_denied_property_value_contests_only_the_same_comparable_value() {
    let property = |value| Claim {
        value,
        ..fact(VELK, HAVE)
    };
    let literal = |text| Value::Literal(Literal::normalized(text).unwrap());
    for (given, other) in [
        (about(VELK, HAVE, FERRETS), about(VELK, HAVE, MANUSCRIPT)),
        (measured(VELK, HAVE, 5), measured(VELK, HAVE, 10)),
        (property(literal("automatic")), property(literal("manual"))),
        (property(Value::Flag(true)), property(Value::Flag(false))),
        (
            property(Value::Time(ClaimTime::Instant(5))),
            property(Value::Time(ClaimTime::Instant(10))),
        ),
    ] {
        let affirmed = Claim {
            single: true,
            ..given.clone()
        };
        let denied_other = Claim {
            single: true,
            ..denied(other)
        };
        let elements = role(&[VELK], &[], Some(HAVE));
        let check = |claims: &[Evidence]| judged(&cue(&[VELK]), &elements, claims);
        for claims in [
            vec![memory(vec![affirmed.clone(), denied_other.clone()])],
            vec![
                memory(vec![denied_other.clone()]),
                memory(vec![denied_other.clone()]),
                memory(vec![affirmed.clone()]),
            ],
        ] {
            let result = check(&claims);
            assert_eq!(result.state(), PremiseState::Supported);
            assert_eq!(result.found(), [entity(VELK)]);
            assert!(result.contested().is_empty());
            assert_eq!(result.claims()[0].statement(), affirmed.statement);
        }
        let opposite = Claim {
            single: true,
            ..denied(given)
        };
        let result = check(&[memory(vec![affirmed, opposite])]);
        assert_eq!(result.state(), PremiseState::Contested);
    }
}

#[test]
fn a_later_claim_ends_the_earlier_opposite_one_and_nothing_is_contested() {
    for (never_at, implemented_at, state) in [
        (5, 9, PremiseState::Supported),
        (9, 5, PremiseState::Contradicted(Contradiction::Denied)),
    ] {
        let check = judged(
            &cue(&[ROUTES]),
            &unplaced(&[ROUTES], None),
            &[
                memory(vec![dated(denied(about(SPEAKER, WRITE, ROUTES)), never_at)]),
                memory(vec![dated(
                    about(SPEAKER, IMPLEMENT, ROUTES),
                    implemented_at,
                )]),
            ],
        );
        assert_eq!(check.state(), state, "never at {never_at}");
        assert!(check.contested().is_empty());
    }
}

#[test]
fn an_intent_and_an_actual_claim_never_contest() {
    // "I'm trying to integrate the login module" beside "I never integrated
    // the login module", on one day.
    let elements = unplaced(&[LOGIN_MODULE], Some(INTEGRATE));
    let trying = intended(dated(about(SPEAKER, INTEGRATE, LOGIN_MODULE), 5));
    let never = dated(denied(about(SPEAKER, INTEGRATE, LOGIN_MODULE)), 5);
    let check = judged(
        &cue(&[LOGIN_MODULE]),
        &elements,
        &[memory(vec![trying]), memory(vec![never.clone()])],
    );
    assert_ne!(check.state(), PremiseState::Contested);
    assert!(check.contested().is_empty());
    // An intended denial never contests an actual affirmation either.
    let done = judged(
        &cue(&[LOGIN_MODULE]),
        &elements,
        &[
            memory(vec![intended(never)]),
            memory(vec![dated(about(SPEAKER, INTEGRATE, LOGIN_MODULE), 5)]),
        ],
    );
    assert_eq!(done.state(), PremiseState::Supported);
}

#[test]
fn an_act_held_only_as_an_intent_has_no_evidence() {
    // "How did I integrate the login module?" over "I'm trying to integrate
    // the login module".
    let trying = about(SPEAKER, INTEGRATE, LOGIN_MODULE);
    for elements in [
        unplaced(&[LOGIN_MODULE], Some(INTEGRATE)),
        unplaced(&[LOGIN_MODULE], None),
    ] {
        let intent = judged(
            &cue(&[LOGIN_MODULE]),
            &elements,
            &[memory(vec![intended(trying.clone())])],
        );
        assert_eq!(intent.state(), PremiseState::NoEvidence);
        let act = judged(
            &cue(&[LOGIN_MODULE]),
            &elements,
            &[memory(vec![trying.clone()])],
        );
        assert_eq!(act.state(), PremiseState::Supported);
    }
    // A holder's intent never supports the holder's premise.
    let held = judged(
        &cue(&[VELK, FERRETS]),
        &role(&[VELK], &[FERRETS], None),
        &[memory(vec![intended(about(VELK, HAVE, FERRETS))])],
    );
    assert_eq!(held.state(), PremiseState::NoEvidence);
}

#[test]
fn an_advised_or_possible_claim_never_supports_or_contradicts_a_premise() {
    // Ticket "Consider integrating the login module", chat "Velk might get
    // ferrets" and "Velk might not keep the ferrets": stored as modal claims,
    // evidence of what was said and never of what holds.
    for modality in [ClaimModality::Recommended, ClaimModality::Possible] {
        let modal = |claim: Claim| Claim { modality, ..claim };
        let advised = judged(
            &cue(&[LOGIN_MODULE]),
            &unplaced(&[LOGIN_MODULE], Some(INTEGRATE)),
            &[memory(vec![modal(about(SPEAKER, INTEGRATE, LOGIN_MODULE))])],
        );
        assert_eq!(advised.state(), PremiseState::NoEvidence, "{modality:?}");
        let held = judged(
            &cue(&[VELK, FERRETS]),
            &role(&[VELK], &[FERRETS], None),
            &[memory(vec![modal(about(VELK, HAVE, FERRETS))])],
        );
        assert_eq!(held.state(), PremiseState::NoEvidence, "{modality:?}");
        let doubted = judged(
            &cue(&[VELK, FERRETS]),
            &role(&[VELK], &[FERRETS], None),
            &[
                memory(vec![about(VELK, HAVE, FERRETS)]),
                memory(vec![modal(denied(about(VELK, HAVE, FERRETS)))]),
            ],
        );
        assert_eq!(doubted.state(), PremiseState::Supported, "{modality:?}");
    }
}

#[test]
fn things_held_only_in_a_wish_leave_the_speakers_question_without_evidence() {
    // "How did the feedback influence the improvements I made?" over "I want
    // improvements based on feedback": a wish files no claim, so nothing is
    // held.
    let wished = [memory(Vec::new())];
    let both = judged(
        &cue(&[FEEDBACK, IMPROVEMENTS]),
        &unplaced(&[FEEDBACK, IMPROVEMENTS], None),
        &wished,
    );
    assert_eq!(both.state(), PremiseState::NoEvidence);
    let one = judged(
        &cue(&[IMPROVEMENTS]),
        &unplaced(&[IMPROVEMENTS], None),
        &wished,
    );
    assert_eq!(one.state(), PremiseState::NoEvidence);
    // A thing someone unnamed actually made is held.
    let made = judged(
        &cue(&[IMPROVEMENTS]),
        &unplaced(&[IMPROVEMENTS], None),
        &[memory(vec![about(SPEAKER, IMPLEMENT, IMPROVEMENTS)])],
    );
    assert_eq!(made.state(), PremiseState::Supported);
}

#[test]
fn one_presupposed_name_that_holds_claims_of_its_own_is_not_judged_without_a_relation() {
    // "How long has Velk had his snakes?": Velk holds claims, so the cue asks
    // about a thing of his it does not place.
    let evidence = [memory(vec![about(VELK, HAVE, FERRETS)])];
    assert_eq!(
        PremiseCheck::judge(&cue(&[VELK]), &unplaced(&[VELK], None), &evidence),
        None
    );
    // The ferrets are held, never holding: someone unnamed has them.
    let ferrets = judged(&cue(&[FERRETS]), &unplaced(&[FERRETS], None), &evidence);
    assert_eq!(ferrets.state(), PremiseState::Supported);
}

#[test]
fn a_duty_in_force_bears_on_its_premise_and_never_contests_an_act() {
    // "How often must I rotate the routes?" over "You must rotate the routes
    // monthly": a duty is a norm in force, not a pending act.
    let duty = |claim: Claim| Claim {
        modality: ClaimModality::Required,
        ..claim
    };
    let rule = judged(
        &cue(&[ROUTES]),
        &unplaced(&[ROUTES], None),
        &[memory(vec![duty(about(SPEAKER, IMPLEMENT, ROUTES))])],
    );
    assert_eq!(rule.state(), PremiseState::Supported);
    // "You must rotate the routes" beside "I never rotated the routes".
    let unmet = judged(
        &cue(&[ROUTES]),
        &unplaced(&[ROUTES], None),
        &[
            memory(vec![dated(duty(about(SPEAKER, IMPLEMENT, ROUTES)), 5)]),
            memory(vec![dated(denied(about(SPEAKER, IMPLEMENT, ROUTES)), 5)]),
        ],
    );
    assert_ne!(unmet.state(), PremiseState::Contested);
    assert!(unmet.contested().is_empty());
}

const PERSON: &str = "person";
const WARFARIN: u8 = 50;
const HEPARIN: u8 = 51;
const DR_LEE: u8 = 52;
const DR_KIM: u8 = 53;
const PUMP: u8 = 54;
const MANUAL: u8 = 55;
const CAROL: u8 = 56;
const DARO: u8 = 57;
const FIRMWARE: u8 = 58;
const PHARMACY: u8 = 59;
const SHIPMENT: u8 = 60;
const RECEIVE: u32 = 50;
const PRIMARY_PHYSICIAN_OF: u32 = 51;
const DEVICES: u32 = 52;
const CLEAN: u32 = 53;
const ASSIGNED: u32 = 54;
const RUN: u32 = 55;
const COVERS: u32 = 56;
const STOP: u32 = 57;

/// A space that records nothing about the cue's words, predicates or entities.
struct Unrecorded;

impl PremiseLexicon for Unrecorded {
    fn spelled(&self, _: PredicateId) -> Option<SpelledRelation> {
        None
    }

    fn files_property(&self, _: PredicateId) -> bool {
        false
    }

    fn spells(&self, _: &str) -> bool {
        false
    }

    fn one_subject_per_object(&self, _: PredicateId) -> bool {
        false
    }

    fn kind(&self, _: EntityId) -> Option<String> {
        None
    }

    fn standing(&self, _: EntityId) -> EntityStanding {
        EntityStanding::Confirmed
    }

    fn asked(&self, _: EntityId) -> bool {
        false
    }

    fn claims_about(&self, _: EntityId, _: usize) -> Vec<Claim> {
        Vec::new()
    }

    fn holdings(&self, _: EntityId, _: usize) -> Vec<HoldingClaim> {
        Vec::new()
    }
}

/// A space holding `claims` and the holdings `held` of each thing, whose
/// `properties` file property values, whose `exclusive` predicates hold for
/// one subject per object, whose entities have the recorded `kinds`, whose
/// `open` entities are Open (every other entity is Confirmed), and whose cue
/// decides the `asked` entities.
#[derive(Default)]
struct Recorded {
    claims: Vec<Claim>,
    held: Vec<(u8, HoldingClaim)>,
    properties: Vec<u32>,
    exclusive: Vec<u32>,
    kinds: Vec<(u8, &'static str)>,
    open: Vec<u8>,
    asked: Vec<u8>,
}

impl PremiseLexicon for Recorded {
    fn spelled(&self, _: PredicateId) -> Option<SpelledRelation> {
        None
    }

    fn files_property(&self, predicate: PredicateId) -> bool {
        self.properties
            .iter()
            .any(|id| PredicateId::from(*id) == predicate)
    }

    fn spells(&self, _: &str) -> bool {
        false
    }

    fn one_subject_per_object(&self, predicate: PredicateId) -> bool {
        self.exclusive
            .iter()
            .any(|id| PredicateId::from(*id) == predicate)
    }

    fn kind(&self, id: EntityId) -> Option<String> {
        self.kinds
            .iter()
            .find(|(byte, _)| entity(*byte) == id)
            .map(|(_, kind)| (*kind).to_owned())
    }

    fn standing(&self, id: EntityId) -> EntityStanding {
        if self.open.iter().any(|byte| entity(*byte) == id) {
            EntityStanding::Open
        } else {
            EntityStanding::Confirmed
        }
    }

    fn asked(&self, id: EntityId) -> bool {
        self.asked.iter().any(|byte| entity(*byte) == id)
    }

    fn claims_about(&self, thing: EntityId, limit: usize) -> Vec<Claim> {
        self.claims
            .iter()
            .filter(|claim| claim.object == Some(thing))
            .take(limit)
            .cloned()
            .collect()
    }

    fn holdings(&self, thing: EntityId, limit: usize) -> Vec<HoldingClaim> {
        self.held
            .iter()
            .filter(|(held, _)| entity(*held) == thing)
            .map(|(_, holding)| *holding)
            .take(limit)
            .collect()
    }
}

/// `claim` of a relation the schema declares to hold for one subject per
/// object.
fn exclusive(claim: Claim) -> Claim {
    Claim {
        exclusive: true,
        ..claim
    }
}

/// The recorded kinds of `recorded` entities.
fn kinds(recorded: &[(u8, &str)]) -> Kinds {
    Kinds(
        recorded
            .iter()
            .map(|(byte, kind)| (entity(*byte), Some((*kind).to_owned())))
            .collect(),
    )
}

/// `holders` in the subject role of `relation`, beside `things`, with the
/// recorded `kinds` of the holders and the subjects read.
fn recorded_role(
    holders: &[u8],
    things: &[u8],
    relation: u32,
    recorded: &[(u8, &str)],
) -> Elements {
    Elements {
        kinds: kinds(recorded),
        ..role(holders, things, Some(relation))
    }
}

/// The statements of every claim in `evidence`, in evidence order.
fn statements(evidence: &[Evidence]) -> Vec<StatementId> {
    evidence
        .iter()
        .flat_map(|memory| memory.claims.iter().map(|claim| claim.statement))
        .collect()
}

/// Clinic notes: Alice received warfarin, then heparin, then warfarin again.
fn alice_received(memories: usize) -> Vec<Evidence> {
    [WARFARIN, HEPARIN, WARFARIN]
        .into_iter()
        .take(memories)
        .map(|drug| memory(vec![about(ALICE, RECEIVE, drug)]))
        .collect()
}

#[test]
fn a_patient_with_no_record_of_what_another_patient_received_is_unknown_and_names_that_patient() {
    // Clinic: "Which drug did Bob receive?" where only Alice's records rank,
    // however many of the answering memories they fill.
    let elements = recorded_role(&[BOB], &[], RECEIVE, &[(BOB, PERSON), (ALICE, PERSON)]);
    for memories in 1..=3 {
        let evidence = alice_received(memories);
        let check = judged(&cue(&[BOB]), &elements, &evidence);
        assert_eq!(
            check.state(),
            PremiseState::Unknown(Unknown::OtherHolder),
            "{memories} memories"
        );
        assert_eq!(check.found(), [entity(ALICE)]);
        assert_eq!(
            check
                .claims()
                .iter()
                .map(PremiseClaim::statement)
                .collect::<Vec<_>>(),
            statements(&evidence)
        );
        let wire = PremiseWire::from(&check);
        assert_eq!(wire.state, PremiseStateWire::Unknown);
        assert_eq!(wire.unknown, Some(PremiseUnknownWire::OtherHolder));
        assert_eq!(wire.contradiction, None);
        assert_eq!(wire.found, vec![entity(ALICE).to_bytes()]);
        assert_eq!(wire.claims.len(), memories);
    }
    // Bob's own record in a lower memory supports the premise.
    let mut evidence = alice_received(2);
    evidence.push(memory(vec![about(BOB, RECEIVE, HEPARIN)]));
    let own = judged(&cue(&[BOB]), &elements, &evidence);
    assert_eq!(own.state(), PremiseState::Supported);
    assert_eq!(own.found(), [entity(BOB)]);
}

#[test]
fn a_subject_of_another_recorded_kind_is_never_named_another_holder() {
    // "Which drug did Bob receive?" over the pharmacy receiving a shipment.
    let evidence = [
        memory(vec![about(PHARMACY, RECEIVE, SHIPMENT)]),
        memory(vec![about(PHARMACY, RECEIVE, SHIPMENT)]),
    ];
    let organization = judged(
        &cue(&[BOB]),
        &recorded_role(
            &[BOB],
            &[],
            RECEIVE,
            &[(BOB, PERSON), (PHARMACY, "organization")],
        ),
        &evidence,
    );
    assert_eq!(organization.state(), PremiseState::NoEvidence);
    assert!(organization.found().is_empty() && organization.claims().is_empty());
    // A space recording no kind for one of them tells no kinds apart.
    let unrecorded = judged(&cue(&[BOB]), &role(&[BOB], &[], Some(RECEIVE)), &evidence);
    assert_eq!(
        unrecorded.state(),
        PremiseState::Unknown(Unknown::OtherHolder)
    );
    assert_eq!(unrecorded.found(), [entity(PHARMACY)]);
    // A subject the cue names is never another holder: "Did Bob receive
    // warfarin with Alice?"
    let named = judged(
        &cue(&[BOB, ALICE]),
        &recorded_role(&[BOB], &[], RECEIVE, &[(BOB, PERSON), (ALICE, PERSON)]),
        &alice_received(2),
    );
    assert_eq!(named.state(), PremiseState::NoEvidence);
}

#[test]
fn another_physicians_claim_of_a_relation_held_once_per_patient_contradicts_the_premise() {
    // "Is Dr. Lee the primary physician of Bob?" over "Dr. Kim is Bob's
    // primary physician", a relation the schema declares one-to-many: one
    // physician per patient.
    let premise = cue(&[DR_LEE, BOB]);
    let elements = recorded_role(
        &[DR_LEE],
        &[BOB],
        PRIMARY_PHYSICIAN_OF,
        &[(DR_LEE, PERSON), (DR_KIM, PERSON)],
    );
    let kim = memory(vec![exclusive(about(DR_KIM, PRIMARY_PHYSICIAN_OF, BOB))]);
    let statement = kim.claims[0].statement;
    let check = judged(&premise, &elements, &[kim]);
    assert_eq!(
        check.state(),
        PremiseState::Contradicted(Contradiction::OtherSubject)
    );
    assert_eq!(check.found(), [entity(DR_KIM)]);
    assert_eq!(
        check
            .claims()
            .iter()
            .map(PremiseClaim::statement)
            .collect::<Vec<_>>(),
        [statement]
    );
    let wire = PremiseWire::from(&check);
    assert_eq!(wire.state, PremiseStateWire::Contradicted);
    assert_eq!(
        wire.contradiction,
        Some(PremiseContradictionWire::OtherSubject)
    );
    assert_eq!(wire.unknown, None);
    assert_eq!(wire.found, vec![entity(DR_KIM).to_bytes()]);
    // The same claim of a relation held by any number of physicians leaves
    // the premise unknown.
    let shared = judged(
        &premise,
        &elements,
        &[memory(vec![about(DR_KIM, PRIMARY_PHYSICIAN_OF, BOB)])],
    );
    assert_eq!(shared.state(), PremiseState::Unknown(Unknown::OtherHolder));
    assert_eq!(shared.found(), [entity(DR_KIM)]);
    // Only planned, or about another patient, it excludes nobody.
    for unbearing in [
        intended(exclusive(about(DR_KIM, PRIMARY_PHYSICIAN_OF, BOB))),
        exclusive(about(DR_KIM, PRIMARY_PHYSICIAN_OF, ALICE)),
    ] {
        let check = judged(&premise, &elements, &[memory(vec![unbearing.clone()])]);
        assert_eq!(check.state(), PremiseState::NoEvidence, "{unbearing:?}");
    }
    // Dr. Lee's own claim supports the premise beside Dr. Kim's.
    let both = judged(
        &premise,
        &elements,
        &[memory(vec![
            about(DR_LEE, PRIMARY_PHYSICIAN_OF, BOB),
            exclusive(about(DR_KIM, PRIMARY_PHYSICIAN_OF, BOB)),
        ])],
    );
    assert_eq!(both.state(), PremiseState::Supported);
}

#[test]
fn another_subjects_many_valued_claims_about_the_thing_leave_the_premise_unknown() {
    // "Did Bob adopt the dog?" over two memories of Alice adopting it: a
    // household may adopt a dog together, so Alice's adoption excludes
    // nobody.
    let first = memory(vec![about(ALICE, ADOPT, DOG)]);
    let second = memory(vec![about(ALICE, ADOPT, DOG)]);
    let evidence = [first, second];
    let check = judged(
        &cue(&[BOB, DOG]),
        &role(&[BOB], &[DOG], Some(ADOPT)),
        &evidence,
    );
    assert_eq!(check.state(), PremiseState::Unknown(Unknown::OtherHolder));
    assert_eq!(check.found(), [entity(ALICE)]);
    assert!(check
        .claims()
        .iter()
        .all(|claim| claim.subject() == entity(ALICE)));
    assert_eq!(
        check
            .claims()
            .iter()
            .map(PremiseClaim::statement)
            .collect::<Vec<_>>(),
        statements(&evidence)
    );
    // Several other subjects are each named.
    let several = judged(
        &cue(&[BOB, DOG]),
        &role(&[BOB], &[DOG], None),
        &[
            memory(vec![about(ALICE, ADOPT, DOG), about(CAROL, CLEAN, DOG)]),
            memory(vec![about(CAROL, ADOPT, DOG)]),
        ],
    );
    assert_eq!(several.state(), PremiseState::Unknown(Unknown::OtherHolder));
    assert_eq!(several.found(), entities(&[ALICE, CAROL]));
    // Another subject's claims of another relation bear on nothing.
    let other_relation = judged(
        &cue(&[BOB, DOG]),
        &role(&[BOB], &[DOG], Some(ADOPT)),
        &[memory(vec![about(ALICE, CLEAN, DOG)])],
    );
    assert_eq!(other_relation.state(), PremiseState::NoEvidence);
}

#[test]
fn a_holders_own_explicit_denial_contradicts_the_premise() {
    // Clinic: "When did Bob stop warfarin?" over "Bob has never stopped
    // warfarin", while Alice's records rank beside it.
    let never = memory(vec![denied(about(BOB, STOP, WARFARIN))]);
    let statement = never.claims[0].statement;
    let mut evidence = alice_received(1);
    evidence.push(never);
    let check = judged(
        &cue(&[BOB, WARFARIN]),
        &role(&[BOB], &[WARFARIN], Some(STOP)),
        &evidence,
    );
    assert_eq!(
        check.state(),
        PremiseState::Contradicted(Contradiction::Denied)
    );
    assert!(check.found().is_empty());
    assert_eq!(
        check
            .claims()
            .iter()
            .map(PremiseClaim::statement)
            .collect::<Vec<_>>(),
        [statement]
    );
    assert_eq!(
        PremiseWire::from(&check).contradiction,
        Some(PremiseContradictionWire::Denied)
    );
    // The holder's affirmation in the strongest memory is never outweighed.
    let stopped = judged(
        &cue(&[BOB, WARFARIN]),
        &role(&[BOB], &[WARFARIN], Some(STOP)),
        &[
            memory(vec![dated(about(BOB, STOP, WARFARIN), 9)]),
            memory(vec![dated(denied(about(BOB, STOP, WARFARIN)), 5)]),
        ],
    );
    assert_eq!(stopped.state(), PremiseState::Supported);
}

#[test]
fn a_question_in_another_language_is_judged_by_its_stored_claims_alone() {
    // Clínica: "¿Qué medicamento recibió Bob?" sobre "Alice recibió
    // warfarina" dos veces, y "¿Es la Dra. Lee la médica de cabecera de
    // Bob?" sobre "La Dra. Kim es la médica de cabecera de Bob", una
    // relación que el esquema declara de una médica por paciente.
    let received = judged(
        &cue(&[BOB]),
        &recorded_role(&[BOB], &[], RECEIVE, &[(BOB, PERSON), (ALICE, PERSON)]),
        &[
            memory(vec![about(ALICE, RECEIVE, WARFARIN)]),
            memory(vec![about(ALICE, RECEIVE, WARFARIN)]),
        ],
    );
    assert_eq!(
        received.state(),
        PremiseState::Unknown(Unknown::OtherHolder)
    );
    assert_eq!(received.found(), [entity(ALICE)]);
    let physician = judged(
        &cue(&[DR_LEE, BOB]),
        &role(&[DR_LEE], &[BOB], Some(PRIMARY_PHYSICIAN_OF)),
        &[memory(vec![exclusive(about(
            DR_KIM,
            PRIMARY_PHYSICIAN_OF,
            BOB,
        ))])],
    );
    assert_eq!(
        physician.state(),
        PremiseState::Contradicted(Contradiction::OtherSubject)
    );
    assert_eq!(physician.found(), [entity(DR_KIM)]);
}

#[test]
fn stored_evidence_reads_whether_each_predicate_holds_for_one_subject_per_object() {
    let lexicon = Recorded {
        exclusive: vec![PRIMARY_PHYSICIAN_OF],
        ..Recorded::default()
    };
    let evidence = Evidence::read(
        Ok(settled(vec![
            about(DR_KIM, PRIMARY_PHYSICIAN_OF, BOB),
            about(ALICE, RECEIVE, WARFARIN),
        ])),
        &lexicon,
    );
    assert_eq!(
        evidence
            .claims
            .iter()
            .map(|claim| claim.exclusive)
            .collect::<Vec<_>>(),
        [true, false]
    );
}

#[test]
fn only_a_subject_of_a_holders_recorded_kind_or_of_no_recorded_kind_is_its_rival() {
    let recorded = kinds(&[(BOB, PERSON), (ALICE, PERSON), (PHARMACY, "organization")]);
    assert!(recorded.rival(&entities(&[BOB]), entity(ALICE)));
    assert!(!recorded.rival(&entities(&[BOB]), entity(PHARMACY)));
    assert!(recorded.rival(&entities(&[BOB]), entity(CAROL)));
    assert!(recorded.rival(&entities(&[CAROL]), entity(PHARMACY)));
    assert!(recorded.rival(&entities(&[PHARMACY, BOB]), entity(ALICE)));
}

/// `entity` tied to a possessed thing, holding it when `holds`, of `kind`.
fn tie(entity: u8, holds: bool, kind: &str) -> Tie {
    Tie {
        entity: self::entity(entity),
        holds,
        exclusive: false,
        kind: Some(kind.to_owned()),
    }
}

/// `tie` holding its thing under a relation held for one subject per object.
fn sole(tie: Tie) -> Tie {
    Tie {
        holds: true,
        exclusive: true,
        ..tie
    }
}

/// "<possessor>'s <thing>", the possessor a person and the thing tied to
/// `ties`: the possessor holds what the cue asks and the thing is beside it,
/// no relation asked.
fn possessive(possessor: u8, thing: u8, ties: Vec<Tie>) -> Elements {
    Elements {
        possessions: vec![Possession {
            possessor: entity(possessor),
            kind: Some(PERSON.to_owned()),
            thing: entity(thing),
            ties,
        }],
        ..role(&[possessor], &[thing], None)
    }
}

/// The answering memories of "What firmware does <possessor>'s infusion
/// pump run?": the pump runs its firmware.
fn pump_runs() -> Vec<Evidence> {
    vec![memory(vec![about(PUMP, RUN, FIRMWARE)])]
}

#[test]
fn a_thing_another_person_holds_leaves_a_possessive_question_unknown_and_names_the_holder() {
    // Clinic: "What firmware does Bob's infusion pump run?" when Alice holds
    // the pump among her devices and Bob holds no claim about it.
    let check = judged(
        &cue(&[BOB, PUMP]),
        &possessive(BOB, PUMP, vec![tie(ALICE, true, PERSON)]),
        &pump_runs(),
    );
    assert_eq!(check.state(), PremiseState::Unknown(Unknown::OtherHolder));
    assert_eq!(check.found(), [entity(ALICE)]);
    let wire = PremiseWire::from(&check);
    assert_eq!(wire.unknown, Some(PremiseUnknownWire::OtherHolder));
    assert_eq!(wire.found, vec![entity(ALICE).to_bytes()]);
    // Several holders are each named.
    let several = judged(
        &cue(&[BOB, PUMP]),
        &possessive(
            BOB,
            PUMP,
            vec![tie(ALICE, true, PERSON), tie(CAROL, true, PERSON)],
        ),
        &pump_runs(),
    );
    assert_eq!(several.state(), PremiseState::Unknown(Unknown::OtherHolder));
    assert_eq!(several.found(), entities(&[ALICE, CAROL]));
}

#[test]
fn a_thing_another_person_holds_under_a_relation_held_once_per_thing_contradicts_a_possessive_question(
) {
    // The pump is assigned to Alice, and the schema declares one patient per
    // assigned pump.
    let check = judged(
        &cue(&[BOB, PUMP]),
        &possessive(
            BOB,
            PUMP,
            vec![sole(tie(ALICE, true, PERSON)), tie(CAROL, true, PERSON)],
        ),
        &pump_runs(),
    );
    assert_eq!(
        check.state(),
        PremiseState::Contradicted(Contradiction::OtherSubject)
    );
    assert_eq!(check.found(), [entity(ALICE)]);
    // Bob relating to the pump, cleaning it, is no holding: still excluded.
    let cleans = judged(
        &cue(&[BOB, PUMP]),
        &possessive(
            BOB,
            PUMP,
            vec![tie(BOB, false, PERSON), sole(tie(ALICE, true, PERSON))],
        ),
        &[memory(vec![about(BOB, CLEAN, PUMP)])],
    );
    assert_eq!(
        cleans.state(),
        PremiseState::Contradicted(Contradiction::OtherSubject)
    );
    // Bob holding the pump himself is never contradicted by a rival.
    let held = judged(
        &cue(&[BOB, PUMP]),
        &possessive(
            BOB,
            PUMP,
            vec![tie(BOB, true, PERSON), sole(tie(ALICE, true, PERSON))],
        ),
        &[memory(vec![about(BOB, DEVICES, PUMP)])],
    );
    assert_eq!(held.state(), PremiseState::Supported);
    assert_eq!(held.found(), [entity(BOB)]);
}

#[test]
fn a_possessor_relating_to_a_thing_another_holds_is_judged_as_without_the_possessive() {
    // Bob cleans the pump Alice holds among her devices: a holding is
    // many-valued, so the possessive changes nothing.
    let evidence = [
        memory(vec![about(BOB, CLEAN, PUMP)]),
        memory(vec![about(PUMP, RUN, FIRMWARE)]),
    ];
    let plain = judged(&cue(&[BOB, PUMP]), &role(&[BOB], &[PUMP], None), &evidence);
    assert_eq!(plain.state(), PremiseState::Supported);
    for alice in [tie(ALICE, true, PERSON), tie(ALICE, false, PERSON)] {
        let check = judged(
            &cue(&[BOB, PUMP]),
            &possessive(BOB, PUMP, vec![tie(BOB, false, PERSON), alice]),
            &evidence,
        );
        assert_eq!(check, plain);
    }
}

#[test]
fn a_tie_of_another_kind_or_no_recorded_kind_or_without_a_holding_is_never_a_rival() {
    // A manual whose subject matter is the pump holds no one's device.
    for ties in [
        vec![sole(tie(MANUAL, true, "thing"))],
        vec![Tie {
            kind: None,
            ..sole(tie(ALICE, true, PERSON))
        }],
        vec![tie(ALICE, false, PERSON)],
    ] {
        let check = judged(
            &cue(&[BOB, PUMP]),
            &possessive(BOB, PUMP, ties.clone()),
            &pump_runs(),
        );
        assert_eq!(check.state(), PremiseState::NoEvidence, "{ties:?}");
        assert!(check.found().is_empty());
    }
}

#[test]
fn a_contested_possessive_premise_stays_contested() {
    // Bob both holds and never held the pump, nothing ordering the two,
    // while it is assigned to Alice alone.
    let check = judged(
        &cue(&[BOB, PUMP]),
        &possessive(
            BOB,
            PUMP,
            vec![tie(BOB, false, PERSON), sole(tie(ALICE, true, PERSON))],
        ),
        &[
            memory(vec![about(BOB, DEVICES, PUMP)]),
            memory(vec![denied(about(BOB, DEVICES, PUMP))]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Contested);
}

/// `holder` holding a thing, affirmed and actual.
fn holding(holder: u8) -> HoldingClaim {
    HoldingClaim {
        holder: entity(holder),
        denied: false,
        modality: ClaimModality::Actual,
    }
}

#[test]
fn a_possessions_ties_hold_by_a_property_a_holding_or_a_relation_held_once_per_thing() {
    let lexicon = Recorded {
        claims: vec![
            about(ALICE, CLEAN, PUMP),
            about(ALICE, DEVICES, PUMP),
            about(CAROL, ASSIGNED, PUMP),
            Claim {
                modality: ClaimModality::Possible,
                ..about(DARO, ASSIGNED, PUMP)
            },
            denied(about(DR_KIM, ASSIGNED, PUMP)),
            intended(about(DR_LEE, DEVICES, PUMP)),
            about(MANUAL, COVERS, PUMP),
            about(PUMP, RUN, FIRMWARE),
        ],
        held: vec![
            (PUMP, holding(BOB)),
            (
                PUMP,
                HoldingClaim {
                    denied: true,
                    ..holding(DR_KIM)
                },
            ),
            (
                PUMP,
                HoldingClaim {
                    modality: ClaimModality::Intended,
                    ..holding(DR_LEE)
                },
            ),
            (MANUAL, holding(DARO)),
        ],
        properties: vec![DEVICES, COVERS],
        exclusive: vec![ASSIGNED],
        kinds: vec![
            (ALICE, PERSON),
            (CAROL, PERSON),
            (BOB, PERSON),
            (MANUAL, "thing"),
        ],
        open: Vec::new(),
        asked: Vec::new(),
    };
    let ties = Possession::ties(entity(PUMP), &lexicon);
    assert_eq!(
        ties,
        [
            tie(ALICE, true, PERSON),
            sole(tie(CAROL, true, PERSON)),
            tie(MANUAL, true, "thing"),
            tie(BOB, true, PERSON),
        ]
    );
    let possession = |possessor: u8| Possession {
        possessor: entity(possessor),
        kind: Some(PERSON.to_owned()),
        thing: entity(PUMP),
        ties: ties.clone(),
    };
    assert_eq!(possession(BOB).rivals(), Rivals::default());
    assert_eq!(
        possession(DARO).rivals(),
        Rivals {
            excluding: entities(&[CAROL]),
            holding: entities(&[ALICE, BOB]),
        }
    );
}

const ALICE: u8 = 40;
const BOB: u8 = 41;
const DOG: u8 = 42;
const METFORMIN: u8 = 43;
const PAYMENTS_API: u8 = 44;
const CONNECTIONS: u8 = 45;
const CAT: u8 = 46;
const ADOPT: u32 = 40;
const START: u32 = 41;
const DOSE: u32 = 42;
const LEAK: u32 = 43;

/// `claim` with its subject decided on `basis`.
fn on(basis: SubjectBasis, claim: Claim) -> Claim {
    Claim { basis, ..claim }
}

/// A claim of `subject`'s single-valued property `predicate` holding the
/// number `value`.
fn measured(subject: u8, predicate: u32, value: i64) -> Claim {
    Claim {
        value: Value::Quantity(Quantity::Integer(value)),
        single: true,
        ..fact(subject, predicate)
    }
}

/// A memory read as `extraction` holding `claims` and the facts `unresolved`
/// whose subject no reference resolved.
fn read_as(extraction: Extraction, claims: Vec<Claim>, unresolved: Vec<Unresolved>) -> Evidence {
    Evidence {
        extraction,
        unresolved,
        ..memory(claims)
    }
}

/// A fact of the declared `predicate` about `object` whose subject no
/// reference resolved.
fn unresolved(predicate: u32, object: u8) -> Unresolved {
    Unresolved {
        predicate: Some(PredicateId::from(predicate)),
        spelled: false,
        about: UnresolvedAbout::Stored(Some(entity(object))),
    }
}

/// A space that records nothing but the open predicates the cue spells.
struct Spelling(&'static [&'static str]);

impl PremiseLexicon for Spelling {
    fn spelled(&self, _: PredicateId) -> Option<SpelledRelation> {
        None
    }

    fn files_property(&self, _: PredicateId) -> bool {
        false
    }

    fn spells(&self, name: &str) -> bool {
        self.0.contains(&name)
    }

    fn one_subject_per_object(&self, _: PredicateId) -> bool {
        false
    }

    fn kind(&self, _: EntityId) -> Option<String> {
        None
    }

    fn standing(&self, _: EntityId) -> EntityStanding {
        EntityStanding::Confirmed
    }

    fn asked(&self, _: EntityId) -> bool {
        false
    }

    fn claims_about(&self, _: EntityId, _: usize) -> Vec<Claim> {
        Vec::new()
    }

    fn holdings(&self, _: EntityId, _: usize) -> Vec<HoldingClaim> {
        Vec::new()
    }
}

/// A settled memory holding no claim whose receipt records a refused fact of
/// each open relation in `refused`, read under a cue spelling `spells`.
fn refusing(refused: &[&str], spells: &'static [&'static str]) -> Evidence {
    let held = MemoryEvidence::new(next_memory(), ExtractionState::Settled, Vec::new())
        .with_references(SubjectReferences::new(
            Vec::new(),
            refused
                .iter()
                .map(|relation| {
                    UnresolvedFact::refused(UnresolvedRelation::Open((*relation).into()))
                })
                .collect(),
        ));
    Evidence::read(Ok(held), &Spelling(spells))
}

#[test]
fn a_refused_fact_of_the_asked_relation_leaves_the_premise_unknown() {
    // Clinical note: "When did Neria Lopez start metformin?" over "She
    // started metformin", refused because nothing names her.
    let clinical = judged(
        &cue(&[NERIA, METFORMIN]),
        &role(&[NERIA], &[METFORMIN], Some(START)),
        &[refusing(&["start"], &["start"])],
    );
    assert_eq!(clinical.state(), PremiseState::Unknown(Unknown::Unresolved));
    assert!(clinical.found().is_empty() && clinical.claims().is_empty());
    assert_eq!(
        PremiseWire::from(&clinical).unknown,
        Some(PremiseUnknownWire::Unresolved)
    );
    // Support ticket: "Did payments-api leak connections?" over "You leaked
    // the connections", no declared audience resolving "you".
    let support = judged(
        &cue(&[PAYMENTS_API, CONNECTIONS]),
        &role(&[PAYMENTS_API], &[CONNECTIONS], Some(LEAK)),
        &[memory(Vec::new()), refusing(&["leak"], &["leak"])],
    );
    assert_eq!(support.state(), PremiseState::Unknown(Unknown::Unresolved));
    // A bound claim still decides beside a refusal.
    let bound = judged(
        &cue(&[NERIA, METFORMIN]),
        &role(&[NERIA], &[METFORMIN], Some(START)),
        &[
            memory(vec![about(NERIA, START, METFORMIN)]),
            refusing(&["start"], &["start"]),
        ],
    );
    assert_eq!(bound.state(), PremiseState::Supported);
}

#[test]
fn a_refused_fact_of_another_relation_or_nothing_refused_is_no_evidence() {
    // Clinical note: "When did Neria Lopez start metformin?" over "She
    // raised the dose", refused; the cue binds no relation of it.
    let other = judged(
        &cue(&[NERIA, METFORMIN]),
        &role(&[NERIA], &[METFORMIN], Some(START)),
        &[refusing(&["raise"], &["start"])],
    );
    assert_eq!(other.state(), PremiseState::NoEvidence);
    // Support ticket: nothing refused, nothing bound.
    let nothing = judged(
        &cue(&[PAYMENTS_API, CONNECTIONS]),
        &role(&[PAYMENTS_API], &[CONNECTIONS], Some(LEAK)),
        &[refusing(&[], &["leak"])],
    );
    assert_eq!(nothing.state(), PremiseState::NoEvidence);
    // A cue binding no relation of the refusal is no evidence, even when it
    // asks no relation at all.
    let unasked = judged(
        &cue(&[NERIA, METFORMIN]),
        &role(&[NERIA], &[METFORMIN], None),
        &[refusing(&["start"], &[])],
    );
    assert_ne!(unasked.state(), PremiseState::Unknown(Unknown::Unresolved));
}

#[test]
fn evidence_only_through_an_unresolved_reference_leaves_the_premise_unknown() {
    // Clinical note: "Did Neria start metformin?" over "She started
    // metformin", nothing naming her, in each of two memories.
    let premise = cue(&[NERIA, METFORMIN]);
    let elements = role(&[NERIA], &[METFORMIN], Some(START));
    let she = || {
        read_as(
            Extraction::Settled,
            Vec::new(),
            vec![unresolved(START, METFORMIN)],
        )
    };
    let check = judged(&premise, &elements, &[she(), she()]);
    assert_eq!(check.state(), PremiseState::Unknown(Unknown::Unresolved));
    assert!(check.found().is_empty() && check.claims().is_empty());
    assert_eq!(
        check
            .memories()
            .iter()
            .map(PremiseMemory::unresolved)
            .collect::<Vec<_>>(),
        [1, 1]
    );
    let wire = PremiseWire::from(&check);
    assert_eq!(wire.state, PremiseStateWire::Unknown);
    assert_eq!(wire.unknown, Some(PremiseUnknownWire::Unresolved));
    // An unresolved fact of another relation or thing bears on nothing.
    let unrelated = judged(
        &premise,
        &elements,
        &[read_as(
            Extraction::Settled,
            Vec::new(),
            vec![unresolved(DOSE, METFORMIN), unresolved(START, DOG)],
        )],
    );
    assert_eq!(unrelated.state(), PremiseState::NoEvidence);
    // A bound claim still decides beside an unresolved one.
    let bound = judged(
        &premise,
        &elements,
        &[read_as(
            Extraction::Settled,
            vec![about(NERIA, START, METFORMIN)],
            vec![unresolved(START, METFORMIN)],
        )],
    );
    assert_eq!(bound.state(), PremiseState::Supported);
}

#[test]
fn a_claim_whose_subject_reference_is_unresolved_is_never_support() {
    // Clinical note: the store binds a subject the reference record marks
    // unresolved; the claim is read as no evidence about anyone.
    let claim = about(NERIA, START, METFORMIN);
    let held = MemoryEvidence::new(
        next_memory(),
        ExtractionState::Settled,
        vec![bound(claim.clone())],
    )
    .with_references(SubjectReferences::new(
        vec![(claim.statement, SubjectBasis::Unresolved)],
        vec![UnresolvedFact::new(
            UnresolvedRelation::Declared(PredicateId::from(START)),
            Some(entity(METFORMIN)),
            false,
        )],
    ));
    let evidence = Evidence::read(Ok(held), &Unrecorded);
    assert!(evidence.claims.is_empty());
    let check = judged(
        &cue(&[NERIA, METFORMIN]),
        &role(&[NERIA], &[METFORMIN], Some(START)),
        &[evidence],
    );
    assert_eq!(check.state(), PremiseState::Unknown(Unknown::Unresolved));
}

#[test]
fn a_memory_whose_extraction_failed_leaves_the_premise_unknown_never_without_evidence() {
    // Code review: "Did payments-api leak connections?" over a memory whose
    // extraction failed.
    let premise = cue(&[PAYMENTS_API, CONNECTIONS]);
    let elements = role(&[PAYMENTS_API], &[CONNECTIONS], Some(LEAK));
    let failed = judged(
        &premise,
        &elements,
        &[read_as(Extraction::Failed, Vec::new(), Vec::new())],
    );
    assert_eq!(
        failed.state(),
        PremiseState::Unknown(Unknown::ExtractionFailed)
    );
    assert_eq!(
        PremiseWire::from(&failed).unknown,
        Some(PremiseUnknownWire::ExtractionFailed)
    );
    // Pending above the settled memory, or a read fault, is unknown too.
    let pending = judged(
        &premise,
        &elements,
        &[
            read_as(Extraction::Pending, Vec::new(), Vec::new()),
            memory(Vec::new()),
        ],
    );
    assert_eq!(
        pending.state(),
        PremiseState::Unknown(Unknown::ExtractionPending)
    );
    let fault = Evidence::read(Err(ReadFault::new(next_memory())), &Unrecorded);
    let unreadable = judged(&premise, &elements, &[fault]);
    assert_eq!(
        unreadable.state(),
        PremiseState::Unknown(Unknown::ReadFault)
    );
    // A settled memory ranking first judges the premise without evidence.
    let below = judged(
        &premise,
        &elements,
        &[
            memory(Vec::new()),
            read_as(Extraction::Failed, Vec::new(), Vec::new()),
        ],
    );
    assert_eq!(below.state(), PremiseState::NoEvidence);
    // A bound claim of a failed memory's neighbour still supports.
    let supported = judged(
        &premise,
        &elements,
        &[
            read_as(Extraction::Failed, Vec::new(), Vec::new()),
            memory(vec![about(PAYMENTS_API, LEAK, CONNECTIONS)]),
        ],
    );
    assert_eq!(supported.state(), PremiseState::Supported);
}

#[test]
fn the_verdict_reports_each_claim_with_its_declared_or_model_derived_basis() {
    // Code review: "Did payments-api leak connections?" — the service's own
    // deploy note ("I leak connections under load", creator declared) and a
    // review ("it leaks connections", it → payments-api by the composer).
    let declared = memory(vec![on(
        SubjectBasis::Declared(DeclaredAgent::Creator),
        about(PAYMENTS_API, LEAK, CONNECTIONS),
    )]);
    let composer = memory(vec![on(
        SubjectBasis::Composer(Some(ReferenceLabel::ProForm)),
        about(PAYMENTS_API, LEAK, CONNECTIONS),
    )]);
    let check = judged(
        &cue(&[PAYMENTS_API, CONNECTIONS]),
        &role(&[PAYMENTS_API], &[CONNECTIONS], Some(LEAK)),
        &[declared, composer],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    let bases: Vec<SubjectBasis> = check.claims().iter().map(PremiseClaim::basis).collect();
    assert_eq!(
        bases,
        [
            SubjectBasis::Declared(DeclaredAgent::Creator),
            SubjectBasis::Composer(Some(ReferenceLabel::ProForm)),
        ]
    );
    let wire = PremiseWire::from(&check);
    let wire_bases: Vec<PremiseBasisWire> = wire.claims.iter().map(|claim| claim.basis).collect();
    assert_eq!(
        wire_bases,
        [
            PremiseBasisWire::Declared {
                agent: DeclaredAgentView::Creator
            },
            PremiseBasisWire::Composer {
                label: Some(ReferenceLabelView::ProForm)
            },
        ]
    );
    assert!(wire
        .claims
        .iter()
        .all(|claim| claim.subject == entity(PAYMENTS_API).to_bytes()));
    assert_eq!(wire.memories.len(), 2);
    assert!(wire
        .memories
        .iter()
        .all(|memory| memory.extraction == PremiseExtractionWire::Settled));
}

#[test]
fn a_claim_read_from_the_store_takes_the_basis_its_memory_records() {
    // Chat: Alice's "I adopted a dog", declared creator; a claim no
    // assertion of the memory records is unrecorded.
    let recorded = about(ALICE, ADOPT, DOG);
    let written = about(ALICE, ADOPT, DOG);
    let held = MemoryEvidence::new(
        next_memory(),
        ExtractionState::Settled,
        vec![bound(recorded.clone()), bound(written)],
    )
    .with_references(SubjectReferences::new(
        vec![(
            recorded.statement,
            SubjectBasis::Declared(DeclaredAgent::Creator),
        )],
        Vec::new(),
    ));
    let evidence = Evidence::read(Ok(held), &Unrecorded);
    let bases: Vec<SubjectBasis> = evidence.claims.iter().map(|claim| claim.basis).collect();
    assert_eq!(
        bases,
        [
            SubjectBasis::Declared(DeclaredAgent::Creator),
            SubjectBasis::Unrecorded
        ]
    );
}

#[test]
fn a_single_valued_property_holding_another_value_contradicts_the_premise_by_value() {
    // Clinical note: "Is Neria's dose 20 mg?" over "Neria's dose is 10 mg".
    let premise = PremiseCue {
        values: vec![Quantity::Integer(20)],
        ..cue(&[NERIA])
    };
    let elements = role(&[NERIA], &[], Some(DOSE));
    let ten = memory(vec![measured(NERIA, DOSE, 10)]);
    let statement = ten.claims[0].statement;
    let check = judged(&premise, &elements, &[ten]);
    assert_eq!(
        check.state(),
        PremiseState::Contradicted(Contradiction::Value)
    );
    assert_eq!(
        check
            .claims()
            .iter()
            .map(PremiseClaim::statement)
            .collect::<Vec<_>>(),
        [statement]
    );
    assert_eq!(
        PremiseWire::from(&check).contradiction,
        Some(PremiseContradictionWire::Value)
    );
    // The same number as a decimal is the same value: supported.
    let decimal = PremiseCue {
        values: vec![Quantity::Decimal(10.0)],
        ..cue(&[NERIA])
    };
    let same = judged(
        &decimal,
        &elements,
        &[memory(vec![measured(NERIA, DOSE, 10)])],
    );
    assert_eq!(same.state(), PremiseState::Supported);
    // A relation that holds many values at once never contradicts by value.
    let many = judged(
        &premise,
        &elements,
        &[memory(vec![Claim {
            single: false,
            ..measured(NERIA, DOSE, 10)
        }])],
    );
    assert_eq!(many.state(), PremiseState::NoEvidence);
    // An entity value is compared by id: Bob's one adopted pet being a cat
    // contradicts "Did Bob adopt the dog?" by value.
    let pet = Claim {
        single: true,
        ..about(BOB, ADOPT, CAT)
    };
    let other = judged(
        &cue(&[BOB, DOG]),
        &role(&[BOB], &[DOG], Some(ADOPT)),
        &[memory(vec![pet])],
    );
    assert_eq!(
        other.state(),
        PremiseState::Contradicted(Contradiction::Value)
    );
}

/// The premise guarantee over any stored claims: a held premise is
/// contradicted exactly when a stored claim excludes the asked holder — the
/// holder's own denial, or another subject's actual claim of a relation held
/// for one subject per object about the premise's thing — and otherwise,
/// without the holder's support, unknown with every other subject holding a
/// bearing claim found, or without evidence when there is none.
mod premise_guarantee {
    use proptest::collection::vec as pvec;
    use proptest::prelude::*;

    use super::*;

    const HOLDER: u8 = 1;
    const THING: u8 = 10;
    const ASKED: u32 = 1;

    /// One generated claim: subject (the holder or one of two others),
    /// predicate (the asked one or another), object (the thing, another
    /// entity or none), polarity, whether it is actual or only intended,
    /// and whether its relation holds for one subject per object.
    fn claim() -> impl Strategy<Value = Claim> {
        (
            prop_oneof![Just(HOLDER), Just(2u8), Just(3u8)],
            prop_oneof![Just(ASKED), Just(2u32)],
            prop_oneof![Just(Some(THING)), Just(Some(11u8)), Just(None)],
            any::<bool>(),
            any::<bool>(),
            any::<bool>(),
        )
            .prop_map(|(subject, predicate, object, denied, actual, exclusive)| {
                let claim = match object {
                    Some(object) => about(subject, predicate, object),
                    None => fact(subject, predicate),
                };
                Claim {
                    denied,
                    exclusive,
                    modality: if actual {
                        ClaimModality::Actual
                    } else {
                        ClaimModality::Intended
                    },
                    ..claim
                }
            })
    }

    /// Whether `claim` bears on the premise: actual, of the asked relation,
    /// about the thing.
    fn bears(claim: &Claim) -> bool {
        claim.modality.is_actual()
            && claim.predicate == PredicateId::from(ASKED)
            && claim.object == Some(entity(THING))
    }

    proptest! {
        #[test]
        fn a_premise_is_contradicted_exactly_when_a_stored_claim_excludes_its_holder(
            memories in pvec(pvec(claim(), 0..4), 1..=3),
        ) {
            let evidence: Vec<Evidence> = memories.into_iter().map(memory).collect();
            let check = judged(
                &cue(&[HOLDER, THING]),
                &role(&[HOLDER], &[THING], Some(ASKED)),
                &evidence,
            );
            let claims: Vec<&Claim> = evidence.iter().flat_map(|m| &m.claims).collect();
            let holder = entity(HOLDER);
            let affirms = claims.iter().any(|c| c.subject == holder && bears(c) && !c.denied);
            let denies = claims.iter().any(|c| c.subject == holder && bears(c) && c.denied);
            let excluding: Vec<EntityId> = claims
                .iter()
                .filter(|c| c.subject != holder && bears(c) && !c.denied && c.exclusive)
                .map(|c| c.subject)
                .collect();
            let mut others: Vec<EntityId> = claims
                .iter()
                .filter(|c| c.subject != holder && bears(c) && !c.denied)
                .map(|c| c.subject)
                .collect();
            others.sort_unstable();
            others.dedup();
            let state = check.state();
            match (affirms, denies) {
                (true, true) => prop_assert_eq!(state, PremiseState::Contested),
                (true, false) => prop_assert_eq!(state, PremiseState::Supported),
                (false, true) => prop_assert_eq!(
                    state,
                    PremiseState::Contradicted(Contradiction::Denied)
                ),
                (false, false) if !excluding.is_empty() => {
                    prop_assert_eq!(
                        state,
                        PremiseState::Contradicted(Contradiction::OtherSubject)
                    );
                    for found in check.found() {
                        prop_assert!(excluding.contains(found));
                    }
                }
                (false, false) if !others.is_empty() => {
                    prop_assert_eq!(state, PremiseState::Unknown(Unknown::OtherHolder));
                    let mut found = check.found().to_vec();
                    found.sort_unstable();
                    prop_assert_eq!(found, others);
                }
                (false, false) => prop_assert_eq!(state, PremiseState::NoEvidence),
            }
        }
    }
}

/// "When does Acme's warehouse open?" asked of a space where the
/// warehouse's openings hold no entity: the warehouse holds the asked
/// relation and Acme is beside it, presupposed linked to it.
fn beside_role(holders: &[u8], beside: &[u8], relation: u32) -> Elements {
    Elements {
        beside: entities(beside),
        ..role(holders, beside, Some(relation))
    }
}

const ACME: u8 = 40;
const WAREHOUSE: u8 = 41;
const GLOBEX: u8 = 42;
const OPEN: u32 = 40;
const OPERATE: u32 = 41;
const BELONG_TO: u32 = 42;

#[test]
fn a_thing_beside_the_holder_linked_to_it_by_a_claim_of_any_relation_is_supported() {
    // "When does Acme's warehouse open?" over "Acme operates the warehouse,
    // which opens at 6 am": the opening holds no entity, so Acme is beside
    // the warehouse, and operating it links them.
    let opens = fact(WAREHOUSE, OPEN);
    for link in [
        about(ACME, OPERATE, WAREHOUSE),
        about(WAREHOUSE, BELONG_TO, ACME),
    ] {
        for asked in [[ACME, WAREHOUSE], [WAREHOUSE, ACME]] {
            let check = judged(
                &cue(&asked),
                &beside_role(&[WAREHOUSE], &[ACME], OPEN),
                &[memory(vec![opens.clone(), link.clone()])],
            );
            assert_eq!(check.state(), PremiseState::Supported, "{link:?}");
            assert_eq!(check.found(), [entity(ACME)]);
            assert_eq!(check.claims().len(), 1);
            assert_eq!(check.claims()[0].statement(), link.statement);
        }
    }
    // Globex, linked to nothing, has no evidence: the warehouse's own
    // opening binds no one beside it.
    let check = judged(
        &cue(&[GLOBEX, WAREHOUSE]),
        &beside_role(&[WAREHOUSE], &[GLOBEX], OPEN),
        &[memory(vec![opens])],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
}

#[test]
fn another_subject_linked_to_the_holder_leaves_a_beside_thing_unknown_and_is_named() {
    // "When does Globex's warehouse open?" while Acme operates it: Acme is
    // another holder, never a contradiction of a many-valued link.
    let organization = "organization";
    let elements = Elements {
        kinds: kinds(&[(GLOBEX, organization), (ACME, organization)]),
        ..beside_role(&[WAREHOUSE], &[GLOBEX], OPEN)
    };
    let evidence = [memory(vec![
        fact(WAREHOUSE, OPEN),
        about(ACME, OPERATE, WAREHOUSE),
    ])];
    let check = judged(&cue(&[GLOBEX, WAREHOUSE]), &elements, &evidence);
    assert_eq!(check.state(), PremiseState::Unknown(Unknown::OtherHolder));
    assert_eq!(check.found(), [entity(ACME)]);
    // Declared one operator per warehouse, Acme's operating excludes Globex.
    let sole = judged(
        &cue(&[GLOBEX, WAREHOUSE]),
        &elements,
        &[memory(vec![exclusive(about(ACME, OPERATE, WAREHOUSE))])],
    );
    assert_eq!(
        sole.state(),
        PremiseState::Contradicted(Contradiction::OtherSubject)
    );
    assert_eq!(sole.found(), [entity(ACME)]);
    // A subject of another recorded kind is no other holder.
    let elsewhere = Elements {
        kinds: kinds(&[(GLOBEX, organization), (ACME, "person")]),
        ..beside_role(&[WAREHOUSE], &[GLOBEX], OPEN)
    };
    let check = judged(&cue(&[GLOBEX, WAREHOUSE]), &elsewhere, &evidence);
    assert_eq!(check.state(), PremiseState::NoEvidence);
    // Globex's own link supports it whatever Acme holds.
    let both = judged(
        &cue(&[GLOBEX, WAREHOUSE]),
        &elements,
        &[memory(vec![
            exclusive(about(ACME, OPERATE, WAREHOUSE)),
            about(GLOBEX, BELONG_TO, WAREHOUSE),
        ])],
    );
    assert_eq!(both.state(), PremiseState::Supported);
}

#[test]
fn a_link_held_only_as_an_intent_or_ended_by_a_later_denial_never_supports() {
    let planned = judged(
        &cue(&[ACME, WAREHOUSE]),
        &beside_role(&[WAREHOUSE], &[ACME], OPEN),
        &[memory(vec![intended(about(ACME, OPERATE, WAREHOUSE))])],
    );
    assert_eq!(planned.state(), PremiseState::NoEvidence);
    let ended = judged(
        &cue(&[ACME, WAREHOUSE]),
        &beside_role(&[WAREHOUSE], &[ACME], OPEN),
        &[memory(vec![
            dated(about(ACME, OPERATE, WAREHOUSE), 10),
            dated(denied(about(ACME, OPERATE, WAREHOUSE)), 20),
        ])],
    );
    assert_eq!(
        ended.state(),
        PremiseState::Contradicted(Contradiction::Denied)
    );
}

#[test]
fn only_a_thing_a_resolved_relation_cannot_reach_is_beside_the_holders() {
    let things = entities(&[ACME, GLOBEX]);
    // The opening's claims hold no entity and hold neither name: both beside.
    assert_eq!(unreached(&things, true, false, &[]), things);
    // A name some claim of the relation holds is the relation's to judge.
    assert_eq!(
        unreached(&things, true, false, &entities(&[GLOBEX])),
        entities(&[ACME])
    );
    // A relation whose claims hold an entity opposite an operand may have a
    // named thing as that end ("Did Bob receive warfarin?"), and a relation
    // that did not resolve places nothing beside.
    assert!(unreached(&things, true, true, &[]).is_empty());
    assert!(unreached(&things, false, false, &[]).is_empty());
}

/// The support guarantee over any stored claims: a premise whose holder and
/// thing are bound is supported exactly when a live, affirmed, actual claim
/// of a strongest answering memory links them — of the asked relation with
/// the holder as subject, or, for a thing beside the holder, of any
/// relation with either one as subject — and nothing standing denies it.
/// The verdict is the same whichever order the cue names them in and
/// whichever end of a link is its subject.
mod premise_support_guarantee {
    use proptest::collection::vec as pvec;
    use proptest::prelude::*;

    use super::*;

    const HOLDER: u8 = 1;
    const THING: u8 = 10;
    const OTHER: u8 = 20;
    const ASKED: u32 = 1;
    const ANOTHER: u32 = 2;

    /// One generated claim: subject and object among the holder, the thing
    /// and a third entity (or no object), the asked predicate or another,
    /// polarity, actual or only intended, and an instant it holds from.
    fn claim() -> impl Strategy<Value = Claim> {
        let end = || prop_oneof![Just(HOLDER), Just(THING), Just(OTHER)];
        (
            end(),
            prop_oneof![end().prop_map(Some), Just(None)],
            prop_oneof![Just(ASKED), Just(ANOTHER)],
            any::<bool>(),
            any::<bool>(),
            prop_oneof![Just(None), Just(Some(1u64)), Just(Some(2u64))],
        )
            .prop_map(|(subject, object, predicate, denied, actual, since)| {
                let claim = match object {
                    Some(object) => about(subject, predicate, object),
                    None => fact(subject, predicate),
                };
                Claim {
                    denied,
                    since,
                    modality: if actual {
                        ClaimModality::Actual
                    } else {
                        ClaimModality::Intended
                    },
                    ..claim
                }
            })
    }

    /// `claim` with its subject and object exchanged, when it has an object.
    fn mirrored(claim: &Claim) -> Claim {
        match claim.object {
            Some(object) => Claim {
                subject: object,
                object: Some(claim.subject),
                value: Value::Entity(claim.subject),
                ..claim.clone()
            },
            None => claim.clone(),
        }
    }

    /// The claims bearing on the premise: actual, and either the holder's
    /// claim of the asked relation about the thing or, when the thing is
    /// beside the holder, a claim of any relation linking the two.
    fn bears(claim: &Claim, beside: bool) -> bool {
        let (holder, thing) = (entity(HOLDER), entity(THING));
        let link = (claim.subject == holder && claim.object == Some(thing))
            || (claim.subject == thing && claim.object == Some(holder));
        claim.modality.is_actual()
            && if beside {
                link
            } else {
                claim.subject == holder
                    && claim.object == Some(thing)
                    && claim.predicate == PredicateId::from(ASKED)
            }
    }

    /// The bearing claims no later bearing claim of the opposite polarity
    /// ends.
    fn standing(claims: &[Claim], beside: bool) -> Vec<Claim> {
        let bearing: Vec<&Claim> = claims.iter().filter(|c| bears(c, beside)).collect();
        bearing
            .iter()
            .filter(|claim| {
                !bearing.iter().any(|later| {
                    later.denied != claim.denied
                        && matches!((claim.since, later.since), (Some(a), Some(b)) if b > a)
                })
            })
            .map(|claim| (*claim).clone())
            .collect()
    }

    fn elements(beside: bool) -> Elements {
        if beside {
            beside_role(&[HOLDER], &[THING], ASKED)
        } else {
            role(&[HOLDER], &[THING], Some(ASKED))
        }
    }

    proptest! {
        #[test]
        fn a_bound_premise_is_supported_exactly_when_a_standing_affirmed_claim_links_holder_and_thing(
            memories in pvec(pvec(claim(), 0..5), 1..=3),
            beside in any::<bool>(),
        ) {
            let evidence: Vec<Evidence> = memories.iter().cloned().map(memory).collect();
            let check = judged(&cue(&[HOLDER, THING]), &elements(beside), &evidence);
            let claims: Vec<Claim> = memories.iter().flatten().cloned().collect();
            let standing = standing(&claims, beside);
            let affirms = standing.iter().any(|c| !c.denied);
            let denies = standing.iter().any(|c| c.denied);
            let state = check.state();
            match (affirms, denies) {
                (true, true) => prop_assert_eq!(state, PremiseState::Contested),
                (true, false) => {
                    prop_assert_eq!(state, PremiseState::Supported);
                    let found = if beside { THING } else { HOLDER };
                    prop_assert_eq!(check.found(), [entity(found)]);
                    let statements: Vec<StatementId> =
                        standing.iter().map(|c| c.statement).collect();
                    for claim in check.claims() {
                        prop_assert!(statements.contains(&claim.statement()));
                    }
                }
                (false, true) => prop_assert_ne!(state, PremiseState::Supported),
                (false, false) => {
                    // Another subject's actual claim about the thing of the
                    // asked relation, or about the holder when the thing is
                    // beside it, names another holder; nothing else does.
                    let other = claims.iter().any(|c| {
                        c.subject == entity(OTHER)
                            && c.modality.is_actual()
                            && !c.denied
                            && ((c.object == Some(entity(THING))
                                && c.predicate == PredicateId::from(ASKED))
                                || (beside && c.object == Some(entity(HOLDER))))
                    });
                    if other {
                        prop_assert_eq!(state, PremiseState::Unknown(Unknown::OtherHolder));
                        prop_assert_eq!(check.found(), [entity(OTHER)]);
                    } else {
                        prop_assert_eq!(state, PremiseState::NoEvidence);
                    }
                }
            }
        }

        #[test]
        fn a_beside_premise_verdict_ignores_word_order_and_which_end_a_link_names_first(
            memories in pvec(pvec(claim(), 0..5), 1..=3),
        ) {
            let elements = elements(true);
            let evidence: Vec<Evidence> = memories.iter().cloned().map(memory).collect();
            let given = judged(&cue(&[HOLDER, THING]), &elements, &evidence).state();
            let reordered = judged(&cue(&[THING, HOLDER]), &elements, &evidence).state();
            prop_assert_eq!(given, reordered);
            let mirrored: Vec<Evidence> = memories
                .iter()
                .map(|claims| {
                    memory(
                        claims
                            .iter()
                            .map(|claim| {
                                let linked = [entity(HOLDER), entity(THING)];
                                let links = linked.contains(&claim.subject)
                                    && claim.object.is_some_and(|o| linked.contains(&o));
                                if links { mirrored(claim) } else { claim.clone() }
                            })
                            .collect(),
                    )
                })
                .collect();
            let flipped = judged(&cue(&[HOLDER, THING]), &elements, &mirrored).state();
            prop_assert_eq!(given, flipped);
        }
    }
}

#[test]
fn historical_required_reads_use_retained_rows_and_current_custody() {
    use std::sync::{atomic::AtomicBool, Arc};
    use std::time::{Duration, Instant};

    use brain_core::{
        EvidenceEntry, EvidenceRef, ExtractorId, SourceGroup, Statement, StatementKind,
        StatementObject, SubjectRef, TrustTier, WriterChannel,
    };
    use brain_metadata::query_access::{CursorItem, IndexKey, ReadAdmission, ScopedRead};
    use brain_metadata::tables::memory::MEMORIES_TABLE;
    use brain_metadata::tables::statement::{metadata_from_statement, StatementVersion};
    use brain_metadata::{RecordStamp, RowScope, VersionWriter};
    use redb::ReadableTable;

    use super::super::{ExactRecallInputs, RecallEvidence, RecallWeigher};
    use crate::executor::claim_text::MatchedStatement;
    use crate::executor::resident_space_vectors::fixture::{
        id, keys, space, Generation, Memory, AT, NAMESPACE,
    };
    use crate::executor::{
        QueryDeadline, RecallReadPolicy, RecordsPhaseSnapshot, RequiredResidentReadError,
        ResidentReadFamily, ResidentRecallRead,
    };

    let generation = Generation::new(1);
    generation.add(&[Memory::new(1, [1.0; brain_core::VECTOR_DIM])]);
    let scope = RowScope::new(NAMESPACE, space());
    let keys = keys();
    let memory = id(1);
    let subject = EntityId::new();
    let original = EntityId::new();
    let revised = EntityId::new();
    let statement = StatementId::new();
    let predicate = PredicateId::from(1);
    let claim = Statement::new_root(
        statement,
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Entity(original),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            memory,
            SourceGroup::from_group_id(1),
            0.9,
            AT,
            ExtractorId::from(0),
        )]),
        ExtractorId::from(0),
        AT,
        1,
    );
    for (at, lsn, object) in [(AT, 4, original), (AT + 1, 5, revised)] {
        let write = generation.db.write_txn().unwrap();
        {
            let mut writer = VersionWriter::open(&write, scope).unwrap();
            let mut row = metadata_from_statement(&claim, scope);
            row.object_blob =
                brain_metadata::tables::statement::encode_object(&StatementObject::Entity(object));
            row.event_at_unix_nanos = Some(at);
            StatementVersion::publish(
                &write,
                &mut writer,
                RecordStamp::new(at, lsn, 0),
                row,
                &keys,
            )
            .unwrap();
        }
        write.commit().unwrap();
    }

    let txn = generation.db.read_txn().unwrap();
    let rows = txn.open_table(MEMORIES_TABLE).unwrap();
    let row = rows.get(memory.to_be_bytes()).unwrap().unwrap().value();
    let deadline = QueryDeadline::new(
        Instant::now() + Duration::from_secs(10),
        Arc::new(AtomicBool::new(false)),
    );
    let matched = [MatchedStatement {
        statement,
        text: String::new(),
        subject: String::new(),
        event_at_unix_nanos: None,
        polarity: brain_core::nodes::Polarity::Positive,
    }];
    let phase = RecordsPhaseSnapshot {
        txn: &txn,
        identity: generation.identity,
        namespace: NAMESPACE,
    };
    let custody = std::cell::Cell::new(true);
    let admit = |_: &_| custody.get();
    for (cutoff, expected) in [
        (Some(AT), original),
        (Some(AT + 1), revised),
        (None, revised),
    ] {
        custody.set(true);
        let pin = ScopedRead::open(
            &txn,
            scope,
            cutoff,
            Some(AT + 1),
            ReadAdmission::new(&keys, &|_, _| true, &admit)
                .with_evidence_limit(brain_core::INLINE_EVIDENCE_CAP),
        )
        .unwrap();
        let read = ResidentRecallRead::from_pin(
            &phase,
            &pin,
            RecallReadPolicy::new(&keys, &|_, _| true, &admit, &deadline, AT + 1),
        )
        .unwrap();
        assert_eq!(read.scoped().identity(), pin.identity());
        assert_eq!(read.record_cutoff(), cutoff);
        let mut budget = read.cursor_budget(8, 128);
        let CursorItem::Claim(selected) = pin
            .claim(IndexKey::Claim(statement), statement, None, &mut budget)
            .unwrap()
        else {
            panic!("selected claim should be available");
        };
        assert_eq!(selected.object().as_entity(), Some(expected));
        let (source, _) = pin.required_source(memory, &mut budget).unwrap().unwrap();
        let premise = read
            .required_premise(selected.id(), source, &mut budget)
            .unwrap()
            .unwrap();
        assert_eq!(premise.id(), selected.id());
        use crate::query::{Scalar, TimeAxis, TimeForm};
        assert_eq!(
            read.required_claim_time(selected.id(), TimeAxis::Event, TimeForm::Point, &mut budget)
                .unwrap(),
            Some(Scalar::Time(
                TimeAxis::Event,
                selected.id().recorded_from().recorded_at()
            ))
        );
        if cutoff.is_some() {
            for family in [
                ResidentReadFamily::Events,
                ResidentReadFamily::Classes,
                ResidentReadFamily::Frames,
                ResidentReadFamily::PremiseDerivation,
            ] {
                assert!(matches!(
                    read.required_pin(family),
                    Err(RequiredResidentReadError::HistoryUnavailable(found)) if found == family
                ));
            }
        }
        let weigher = RecallWeigher::open(&txn, scope, &ExactRecallInputs::new("", None, 0.0))
            .unwrap()
            .with_claims(Some(read.scoped()), deadline.expires_at());
        let ranked = weigher.claims_for(memory, 8, false).unwrap();
        assert_eq!(ranked.len(), 1);
        assert_eq!(ranked[0].object().as_entity(), Some(expected));

        let evidence =
            RecallEvidence::read(&read, None, [(&row, matched.as_slice())], None, Vec::new());
        let evidence = evidence.claim(statement).unwrap();
        assert_eq!(evidence.value.as_entity(), Some(expected));
        assert_eq!(evidence.sources, [memory]);

        let held = read
            .scoped()
            .memory_evidence(memory, &mut read.cursor_budget(8, 64))
            .unwrap();
        let premise = Claim::of(held.claims()[0].clone(), SubjectBasis::Unrecorded).unwrap();
        assert_eq!(premise.statement, statement);
        assert_eq!(premise.object, Some(expected));

        custody.set(false);
        assert!(read.reopen_source(source, &mut budget).unwrap().is_none());
        assert!(read
            .required_premise(selected.id(), source, &mut budget)
            .unwrap()
            .is_none());
    }
}

/// Page sizes a caller may ask for, from below any answer to far above it.
const TOP_KS: [usize; 4] = [1, 3, 10, 1000];

/// A recall's weighted candidates in which `answers` stand out, in order,
/// from thirty background memories in the semantic lane.
fn standing_out(answers: &[MemoryId]) -> Vec<crate::retrieval::fusion::FusedItem> {
    use crate::retrieval::fusion::{FusedItem, RetrieverContribution};
    let lane = |memory: MemoryId, score: f64| FusedItem {
        id: brain_index::RankedItemId::Memory(memory),
        fused_score: score,
        contributing: vec![RetrieverContribution {
            retriever: crate::retrieval::router::Retriever::Semantic,
            rank: 1,
            raw_score: score as f32,
        }],
        rerank_score: None,
    };
    answers
        .iter()
        .enumerate()
        .map(|(at, &memory)| lane(memory, 0.090 - at as f64 * 0.002))
        .chain((0..30).map(|at| lane(next_memory(), 0.03 - at as f64 * 0.001)))
        .collect()
}

/// `answers` and eight more memories every lane admits alike, the first
/// answer set far above the rest by weighing: a single answer whose admitted
/// set holds every one of them.
fn one_standing_out(answers: &[MemoryId]) -> Vec<crate::retrieval::fusion::FusedItem> {
    use crate::retrieval::fusion::{FusedItem, RetrieverContribution};
    let others: Vec<MemoryId> = (0..8).map(|_| next_memory()).collect();
    answers
        .iter()
        .chain(&others)
        .enumerate()
        .map(|(at, &memory)| FusedItem {
            id: brain_index::RankedItemId::Memory(memory),
            fused_score: if at == 0 {
                0.090
            } else {
                0.040 - at as f64 * 0.001
            },
            contributing: vec![RetrieverContribution {
                retriever: crate::retrieval::router::Retriever::Semantic,
                rank: 1,
                raw_score: 0.080,
            }],
            rerank_score: None,
        })
        .collect()
}

/// The memories of `shaped`'s page the caller receives at `top_k`.
fn capped(shaped: &super::super::shape::ShapedPage, top_k: usize) -> Vec<MemoryId> {
    shaped
        .ranks()
        .iter()
        .take(top_k)
        .map(|item| match item.id {
            brain_index::RankedItemId::Memory(id) => id,
            _ => unreachable!("memory items only"),
        })
        .collect()
}

/// What a judgement decided, apart from the ids of the claims it read.
fn verdict(check: &PremiseCheck) -> (PremiseState, Vec<EntityId>, Vec<MemoryId>, Vec<MemoryId>) {
    (
        check.state(),
        check.found().to_vec(),
        check.contested().to_vec(),
        check.memories().iter().map(|read| read.memory).collect(),
    )
}

/// Builds the evidence a memory holds, stamped with that memory's id.
type ReadEvidence = fn(MemoryId) -> Evidence;

/// `evidence` in the order of `memories`, each memory once.
fn read_in(memories: &[MemoryId], evidence: &[(MemoryId, ReadEvidence)]) -> Vec<Evidence> {
    memories
        .iter()
        .filter_map(|memory| {
            evidence
                .iter()
                .find(|(held, _)| held == memory)
                .map(|(held, read)| read(*held))
        })
        .collect()
}

#[test]
fn a_one_memory_single_answer_page_still_judges_the_premise_from_an_admitted_memory_off_it() {
    use super::super::shape::{shape, BoundAnswer, LaneReach, RecallShape};
    let single = BoundAnswer::Lookup { answered: false };
    // Clinical note: "When did Neria start metformin?" over a visit note
    // and "Someone started metformin". Infrastructure: "When did
    // payments-api leak connections?" over a deploy note and "it leaked
    // connections", nothing naming it.
    let cases: [(u8, u8, u32, ReadEvidence, ReadEvidence); 2] = [
        (
            NERIA,
            METFORMIN,
            START,
            |id| Evidence {
                memory: id,
                ..memory(vec![about(NERIA, VISIT, METFORMIN)])
            },
            |id| Evidence {
                memory: id,
                ..read_as(
                    Extraction::Settled,
                    Vec::new(),
                    vec![unresolved(START, METFORMIN)],
                )
            },
        ),
        (
            PAYMENTS_API,
            CONNECTIONS,
            LEAK,
            |id| Evidence {
                memory: id,
                ..memory(vec![about(PAYMENTS_API, RUN, CONNECTIONS)])
            },
            |id| Evidence {
                memory: id,
                ..read_as(
                    Extraction::Settled,
                    Vec::new(),
                    vec![unresolved(LEAK, CONNECTIONS)],
                )
            },
        ),
    ];
    for (holder, thing, relation, top, generic) in cases {
        let premise = cue(&[holder, thing]);
        let elements = role(&[holder], &[thing], Some(relation));
        let memories = [next_memory(), next_memory()];
        let evidence = [(memories[0], top), (memories[1], generic)];
        let shaped = shape(
            one_standing_out(&memories),
            None,
            &[],
            single,
            DEFAULT_K,
            &LaneReach::default(),
            &HashSet::new(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::Single);
        assert_eq!(shaped.admitted()[..2], memories);

        let over_admitted = judged(&premise, &elements, &read_in(shaped.admitted(), &evidence));
        assert_eq!(
            over_admitted.state(),
            PremiseState::Unknown(Unknown::Unresolved)
        );
        for top_k in TOP_KS {
            let page = capped(&shaped, top_k);
            assert_eq!(page, [memories[0]], "top_k {top_k}");
            // The page alone holds nothing bearing on the premise.
            let over_page = judged(&premise, &elements, &read_in(&page, &evidence));
            assert_eq!(over_page.state(), PremiseState::NoEvidence, "top_k {top_k}");
            assert_eq!(
                verdict(&judged(
                    &premise,
                    &elements,
                    &read_in(shaped.admitted(), &evidence)
                )),
                verdict(&over_admitted),
                "top_k {top_k}"
            );
        }
    }
}

#[test]
fn a_page_size_never_changes_a_contested_premise_over_the_admitted_set() {
    use super::super::shape::{shape, BoundAnswer, LaneReach, RecallShape};
    // Pet adoption: "Did Alice adopt the dog?" over "Alice adopted the dog"
    // and "Alice never adopted the dog". Clinical: "Did Neria start
    // metformin?" over "Neria started metformin" and "Neria never started
    // metformin".
    let cases: [(u8, u8, u32, ReadEvidence, ReadEvidence); 2] = [
        (
            ALICE,
            DOG,
            ADOPT,
            |id| Evidence {
                memory: id,
                ..memory(vec![about(ALICE, ADOPT, DOG)])
            },
            |id| Evidence {
                memory: id,
                ..memory(vec![denied(about(ALICE, ADOPT, DOG))])
            },
        ),
        (
            NERIA,
            METFORMIN,
            START,
            |id| Evidence {
                memory: id,
                ..memory(vec![about(NERIA, START, METFORMIN)])
            },
            |id| Evidence {
                memory: id,
                ..memory(vec![denied(about(NERIA, START, METFORMIN))])
            },
        ),
    ];
    for (holder, thing, relation, affirmed, denial) in cases {
        let premise = cue(&[holder, thing]);
        let elements = role(&[holder], &[thing], Some(relation));
        let memories = [next_memory(), next_memory()];
        let evidence = [(memories[0], affirmed), (memories[1], denial)];
        let shaped = shape(
            standing_out(&memories),
            None,
            &[],
            BoundAnswer::Open,
            DEFAULT_K,
            &LaneReach::default(),
            &HashSet::new(),
        );
        assert_eq!(shaped.account().shape(), RecallShape::Multi);
        assert_eq!(shaped.admitted(), memories);

        let at = |top_k: usize| {
            assert_eq!(capped(&shaped, top_k).len(), top_k.min(memories.len()));
            judged(&premise, &elements, &read_in(shaped.admitted(), &evidence))
        };
        let widest = at(1000);
        assert_eq!(widest.state(), PremiseState::Contested);
        assert_eq!(widest.contested(), memories);
        for top_k in TOP_KS {
            assert_eq!(verdict(&at(top_k)), verdict(&widest), "top_k {top_k}");
        }
        // The one-memory page alone would read the denial as unheard.
        let over_page = judged(
            &premise,
            &elements,
            &read_in(&capped(&shaped, 1), &evidence),
        );
        assert_eq!(over_page.state(), PremiseState::Supported);
    }
}

// An Open entity — created from a name or description nothing matched — the
// cue does not decide is an unresolved reference: its claims are facts whose
// subject no reference resolved. One the cue decides is asked like a
// Confirmed entity.

const NEW_WORKER: u8 = 61;

#[test]
fn an_open_subjects_exclusive_claim_never_contradicts_a_premise() {
    // Clinical note: "Is Dr. Lee Bob's primary physician?" over "the new
    // doctor is Bob's primary physician", the new doctor an Open entity.
    let read = |open: Vec<u8>| {
        Evidence::read(
            Ok(settled(vec![about(DR_KIM, PRIMARY_PHYSICIAN_OF, BOB)])),
            &Recorded {
                exclusive: vec![PRIMARY_PHYSICIAN_OF],
                open,
                ..Recorded::default()
            },
        )
    };
    let premise = cue(&[DR_LEE, BOB]);
    let elements = role(&[DR_LEE], &[BOB], Some(PRIMARY_PHYSICIAN_OF));

    let open = read(vec![DR_KIM]);
    assert!(open.claims.is_empty());
    assert_eq!(
        open.unresolved,
        [Unresolved {
            predicate: Some(PredicateId::from(PRIMARY_PHYSICIAN_OF)),
            spelled: false,
            about: UnresolvedAbout::Stored(Some(entity(BOB))),
        }]
    );
    let check = judged(&premise, &elements, &[open]);
    assert!(!contradicted(&check));
    assert_eq!(check.state(), PremiseState::Unknown(Unknown::Unresolved));
    assert!(check.found().is_empty());
    assert!(check.claims().is_empty());

    let confirmed = judged(&premise, &elements, &[read(Vec::new())]);
    assert_eq!(
        confirmed.state(),
        PremiseState::Contradicted(Contradiction::OtherSubject)
    );
    assert_eq!(confirmed.found(), [entity(DR_KIM)]);
}

#[test]
fn an_open_subject_is_never_found_as_another_holder() {
    // Code review: "Did payments-api leak connections?" over two memories of
    // "the new worker leaked connections", the new worker an Open entity.
    let read = |open: Vec<u8>| {
        let lexicon = Recorded {
            open,
            ..Recorded::default()
        };
        vec![
            Evidence::read(
                Ok(settled(vec![about(NEW_WORKER, LEAK, CONNECTIONS)])),
                &lexicon,
            ),
            Evidence::read(
                Ok(settled(vec![about(NEW_WORKER, LEAK, CONNECTIONS)])),
                &lexicon,
            ),
        ]
    };
    let premise = cue(&[PAYMENTS_API]);
    let elements = recorded_role(
        &[PAYMENTS_API],
        &[],
        LEAK,
        &[(PAYMENTS_API, "service"), (NEW_WORKER, "service")],
    );

    let open = judged(&premise, &elements, &read(vec![NEW_WORKER]));
    assert_eq!(open.state(), PremiseState::Unknown(Unknown::Unresolved));
    assert!(open.found().is_empty());
    assert!(open.claims().is_empty());

    let confirmed = judged(&premise, &elements, &read(Vec::new()));
    assert_eq!(
        confirmed.state(),
        PremiseState::Unknown(Unknown::OtherHolder)
    );
    assert_eq!(confirmed.found(), [entity(NEW_WORKER)]);
}

#[test]
fn a_confirmed_holders_claim_decides_beside_an_open_subjects_claim() {
    // Pharmacy: "Did Alice receive warfarin?" over one memory holding
    // "Alice received warfarin" and "the walk-in patient received
    // warfarin", the walk-in patient an Open entity.
    let evidence = Evidence::read(
        Ok(settled(vec![
            about(ALICE, RECEIVE, WARFARIN),
            denied(about(DARO, RECEIVE, WARFARIN)),
        ])),
        &Recorded {
            open: vec![DARO],
            ..Recorded::default()
        },
    );
    assert_eq!(
        evidence
            .claims
            .iter()
            .map(|claim| claim.subject)
            .collect::<Vec<_>>(),
        [entity(ALICE)]
    );
    let check = judged(
        &cue(&[ALICE, WARFARIN]),
        &role(&[ALICE], &[WARFARIN], Some(RECEIVE)),
        &[evidence],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    assert!(check.found().contains(&entity(ALICE)));
    assert!(!check.found().contains(&entity(DARO)));
    assert!(check
        .claims()
        .iter()
        .all(|claim| claim.subject == entity(ALICE)));
}

#[test]
fn an_open_entity_is_never_a_possessors_rival() {
    // Household: "Are these Velk's ferrets?" over "the neighbour's kid
    // keeps the ferrets", a relation of one keeper per animal, the kid an
    // Open entity.
    let ties = |open: Vec<u8>| {
        Possession::ties(
            entity(FERRETS),
            &Recorded {
                claims: vec![about(YARA, HAVE, FERRETS)],
                exclusive: vec![HAVE],
                open,
                ..Recorded::default()
            },
        )
        .into_iter()
        .map(|tie| tie.entity)
        .collect::<Vec<_>>()
    };
    assert!(ties(vec![YARA]).is_empty());
    assert_eq!(ties(Vec::new()), [entity(YARA)]);
}

#[test]
fn an_open_entity_the_cue_decides_is_evidence_like_a_confirmed_one() {
    // Clinical note: "Is the new doctor Bob's primary physician?", the new
    // doctor an Open entity the cue reaches through a description only it
    // holds; Ops: "Did the standby generator trip?"; Household: "Does the
    // neighbour's kid keep the ferrets?".
    for (domain, subject, relation, object) in [
        ("medical", DR_KIM, PRIMARY_PHYSICIAN_OF, BOB),
        ("ops", NEW_WORKER, LEAK, CONNECTIONS),
        ("household", YARA, HAVE, FERRETS),
    ] {
        let evidence = Evidence::read(
            Ok(settled(vec![about(subject, relation, object)])),
            &Recorded {
                open: vec![subject],
                asked: vec![subject],
                ..Recorded::default()
            },
        );
        assert_eq!(
            evidence
                .claims
                .iter()
                .map(|claim| claim.subject)
                .collect::<Vec<_>>(),
            [entity(subject)],
            "{domain}"
        );
        assert!(evidence.unresolved.is_empty(), "{domain}");
        let check = judged(
            &cue(&[subject, object]),
            &role(&[subject], &[object], Some(relation)),
            &[evidence],
        );
        assert_eq!(check.state(), PremiseState::Supported, "{domain}");
        assert!(check.found().contains(&entity(subject)), "{domain}");
    }
}

#[test]
fn an_open_holder_the_cue_decides_ties_a_possessed_thing() {
    // Household: "Are these the neighbour's kid's ferrets?", the kid an Open
    // entity the cue decides.
    let ties = Possession::ties(
        entity(FERRETS),
        &Recorded {
            claims: vec![about(YARA, HAVE, FERRETS)],
            exclusive: vec![HAVE],
            open: vec![YARA],
            asked: vec![YARA],
            ..Recorded::default()
        },
    );
    assert_eq!(
        ties.into_iter().map(|tie| tie.entity).collect::<Vec<_>>(),
        [entity(YARA)]
    );
}
