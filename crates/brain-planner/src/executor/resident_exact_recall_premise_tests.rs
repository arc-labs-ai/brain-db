use brain_core::nodes::{DeclaredAgent, ReferenceLabel};
use brain_core::{ClaimModality, EntityId, MemoryId, Polarity, PredicateId, StatementId};
use brain_metadata::attribution::{
    AgentKinds, BoundSubject, ClaimBinding, ClaimValue, ExtractionState, HoldingClaim,
    MemoryEvidence, Quantity, SubjectBasis, SubjectReferences, UnresolvedFact, UnresolvedRelation,
};
use brain_protocol::ops::assertion_read::{DeclaredAgentView, ReferenceLabelView};
use brain_protocol::ops::memory::{
    PremiseBasisWire, PremiseContradictionWire, PremiseExtractionWire, PremiseStateWire,
    PremiseUnknownWire, PremiseWire,
};

use super::{
    ActHolder, Claim, Contradiction, Elements, Evidence, Extraction, Placement, Possession,
    PremiseCheck, PremiseClaim, PremiseCue, PremiseLexicon, PremiseMemory, PremiseState, ReadFault,
    Tie, Unknown, Unresolved, Value,
};
use crate::plan::recall::{RecallSlots, SpelledRelation};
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
        value: Value::Other,
        single: false,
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
        claim.object.map_or(ClaimValue::None, ClaimValue::Entity),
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
        possessions: Vec::new(),
        act: None,
    }
}

/// Named entities the cue places outside the subject role, asking
/// `relation` when it has one.
fn unplaced(asked: &[u8], relation: Option<u32>) -> Elements {
    Elements {
        placement: Placement::Presupposed(entities(asked)),
        relation: relation.map(PredicateId::from).into_iter().collect(),
        possessions: Vec::new(),
        act: None,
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
    assert!(!contradicted(&asked), "{:?}", asked.state());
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
    assert!(contradicted(&check), "{:?}", check.state());
    assert_eq!(check.found(), [entity(JOANNA)]);
    assert_eq!(
        PremiseWire::from(&check).state,
        PremiseStateWire::Contradicted
    );
}

#[test]
fn another_subjects_claims_on_the_asked_relation_without_recorded_kinds_never_contradict() {
    // "What did Nate plan?": Joanna's plans for her screenplay, in a space
    // recording no kind for either of them.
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
    assert!(contradicted(&check), "{:?}", check.state());
    assert!(check.found().is_empty());
}

#[test]
fn the_strongest_answering_memory_supporting_the_premise_is_never_outweighed() {
    // The affirmation holds from after both denials, so it ends them.
    let check = judged(
        &cue(&[NATE, TURTLES]),
        &unplaced(&[NATE, TURTLES], None),
        &[
            memory(vec![dated(about(NATE, HAVE, TURTLES), 30)]),
            memory(vec![dated(denied(about(NATE, HAVE, TURTLES)), 10)]),
            memory(vec![dated(denied(about(NATE, HAVE, TURTLES)), 20)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    assert!(check.contested().is_empty());
    // A later denial ends the affirmation, and two denials contradict.
    let weaker = judged(
        &cue(&[NATE, TURTLES]),
        &unplaced(&[NATE, TURTLES], None),
        &[
            memory(vec![dated(denied(about(NATE, HAVE, TURTLES)), 30)]),
            memory(vec![dated(about(NATE, HAVE, TURTLES), 10)]),
            memory(vec![dated(denied(about(NATE, HAVE, TURTLES)), 20)]),
        ],
    );
    assert!(contradicted(&weaker), "{:?}", weaker.state());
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
    assert!(contradicted(&check), "{:?}", check.state());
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
fn another_subjects_claims_contradict_though_the_holder_is_named_beside_them() {
    // "What are Nate's plans for his screenplay?" over two memories in which
    // Joanna plans for the screenplay, addressing Nate.
    let check = judged(
        &cue(&[NATE, SCREENPLAY]),
        &role(&[NATE], &[SCREENPLAY], None),
        &[
            memory(vec![about(JOANNA, PLAN, SCREENPLAY)]),
            memory(vec![about(JOANNA, PLAN, SCREENPLAY)]),
        ],
    );
    assert!(contradicted(&check), "{:?}", check.state());
    assert_eq!(check.found(), [entity(JOANNA)]);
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
            memory(vec![fact(JOANNA, SEE)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
    assert!(check.found().is_empty());
}

#[test]
fn denials_in_two_memories_contradict_a_presupposed_holding() {
    // "How long has Nate had his turtles?" over memories saying he never had.
    let check = judged(
        &cue(&[NATE, TURTLES]),
        &unplaced(&[NATE, TURTLES], None),
        &[
            memory(vec![fact(JOANNA, SEE)]),
            memory(vec![denied(about(NATE, HAVE, TURTLES))]),
            memory(vec![denied(about(NATE, HAVE, TURTLES))]),
        ],
    );
    assert!(contradicted(&check), "{:?}", check.state());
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
    // "How long has Nate had his turtles?" over "Nate has turtles" and "Nate
    // never had turtles", said the same day.
    let check = judged(
        &cue(&[NATE, TURTLES]),
        &role(&[NATE], &[TURTLES], None),
        &[
            memory(vec![dated(denied(about(NATE, HAVE, TURTLES)), 5)]),
            memory(vec![fact(JOANNA, SEE)]),
            memory(vec![dated(about(NATE, HAVE, TURTLES), 5)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Contested);
    assert_eq!(check.found(), [entity(NATE)]);
    assert_eq!(check.contested().len(), 2);
}

#[test]
fn a_later_claim_ends_the_earlier_opposite_one_and_nothing_is_contested() {
    for (never_at, implemented_at, state) in [
        (5, 9, PremiseState::Supported),
        (9, 5, PremiseState::NoEvidence),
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
        &[memory(vec![trying]), memory(vec![never])],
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
            &[memory(vec![intended(trying)])],
        );
        assert_eq!(intent.state(), PremiseState::NoEvidence);
        let act = judged(&cue(&[LOGIN_MODULE]), &elements, &[memory(vec![trying])]);
        assert_eq!(act.state(), PremiseState::Supported);
    }
    // A holder's intent never supports the holder's premise.
    let held = judged(
        &cue(&[NATE, TURTLES]),
        &role(&[NATE], &[TURTLES], None),
        &[memory(vec![intended(about(NATE, HAVE, TURTLES))])],
    );
    assert_eq!(held.state(), PremiseState::NoEvidence);
}

#[test]
fn an_advised_or_possible_claim_never_supports_or_contradicts_a_premise() {
    // Ticket "Consider integrating the login module", chat "Nate might get
    // turtles" and "Nate might not keep the turtles": stored as modal claims,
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
            &cue(&[NATE, TURTLES]),
            &role(&[NATE], &[TURTLES], None),
            &[memory(vec![modal(about(NATE, HAVE, TURTLES))])],
        );
        assert_eq!(held.state(), PremiseState::NoEvidence, "{modality:?}");
        let doubted = judged(
            &cue(&[NATE, TURTLES]),
            &role(&[NATE], &[TURTLES], None),
            &[
                memory(vec![about(NATE, HAVE, TURTLES)]),
                memory(vec![modal(denied(about(NATE, HAVE, TURTLES)))]),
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
    // "How long has Nate had his snakes?": Nate holds claims, so the cue asks
    // about a thing of his it does not place.
    let evidence = [memory(vec![about(NATE, HAVE, TURTLES)])];
    assert_eq!(
        PremiseCheck::judge(&cue(&[NATE]), &unplaced(&[NATE], None), &evidence),
        None
    );
    // The turtles are held, never holding: someone unnamed has them.
    let turtles = judged(&cue(&[TURTLES]), &unplaced(&[TURTLES], None), &evidence);
    assert_eq!(turtles.state(), PremiseState::Supported);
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

const EAT: u32 = 24;
const PETS: u32 = 25;
const LOVE: u32 = 26;
const FEED: u32 = 27;
const SUBJECT_MATTER: u32 = 28;
const STORY: u8 = 21;
const INSECTS: u8 = 22;
const PERSON: &str = "person";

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

    fn kind(&self, _: EntityId) -> Option<String> {
        None
    }

    fn names_agent(&self, _: &str) -> bool {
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
/// `properties` file property values and whose entities have the recorded
/// `kinds`.
struct Recorded {
    claims: Vec<Claim>,
    held: Vec<(u8, HoldingClaim)>,
    properties: Vec<u32>,
    kinds: Vec<(u8, &'static str)>,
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

    fn kind(&self, id: EntityId) -> Option<String> {
        self.kinds
            .iter()
            .find(|(byte, _)| entity(*byte) == id)
            .map(|(_, kind)| (*kind).to_owned())
    }

    fn names_agent(&self, kind: &str) -> bool {
        let system = brain_metadata::system_schema::system_declarations().expect("system schema");
        AgentKinds::declared(system.schema().as_schema()).names_agent(kind)
    }

    fn claims_about(&self, thing: EntityId, limit: usize) -> Vec<Claim> {
        self.claims
            .iter()
            .filter(|claim| claim.object == Some(thing))
            .take(limit)
            .copied()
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

/// `entity` tied to a possessed thing, holding it when `holds`, of `kind`.
fn tie(entity: u8, holds: bool, kind: &str) -> Tie {
    Tie {
        entity: self::entity(entity),
        holds,
        sources: 0,
        kind: Some(kind.to_owned()),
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

/// The answering memories of "What do <possessor>'s turtles eat?": the
/// turtles eat insects.
fn turtles_eat() -> Vec<Evidence> {
    vec![memory(vec![about(TURTLES, EAT, INSECTS)])]
}

#[test]
fn a_thing_another_person_alone_holds_contradicts_a_possessive_question_and_names_its_holder() {
    // "What type of diet do Joanna's turtles have?" when Nate keeps the
    // turtles as pets and Joanna says nothing of them.
    let check = judged(
        &cue(&[JOANNA, TURTLES]),
        &possessive(JOANNA, TURTLES, vec![tie(NATE, true, PERSON)]),
        &turtles_eat(),
    );
    assert!(contradicted(&check), "{:?}", check.state());
    assert_eq!(check.found(), [entity(NATE)]);
    assert_eq!(
        PremiseWire::from(&check).found,
        [entity(NATE).to_bytes()].to_vec()
    );
}

#[test]
fn loving_or_feeding_a_thing_others_keep_or_love_leaves_the_judgement_as_without_the_possessive() {
    // "What do Joanna's turtles eat?" when Joanna loves and feeds turtles
    // that Nate keeps, or that Nate only loves too: tied to them herself,
    // Joanna is never contradicted, and the claims are judged as they would
    // be without the possessive.
    let evidence = [
        memory(vec![about(JOANNA, LOVE, TURTLES)]),
        memory(vec![
            about(JOANNA, FEED, TURTLES),
            about(TURTLES, EAT, INSECTS),
        ]),
    ];
    let plain = judged(
        &cue(&[JOANNA, TURTLES]),
        &role(&[JOANNA], &[TURTLES], None),
        &evidence,
    );
    assert_eq!(plain.state(), PremiseState::Supported);
    for nate in [tie(NATE, true, PERSON), tie(NATE, false, PERSON)] {
        let check = judged(
            &cue(&[JOANNA, TURTLES]),
            &possessive(JOANNA, TURTLES, vec![tie(JOANNA, false, PERSON), nate]),
            &evidence,
        );
        assert_eq!(check, plain);
    }
}

#[test]
fn the_possessor_alone_related_to_the_thing_keeps_the_judgement() {
    // Joanna loves the turtles and no one else is tied to them: no stored
    // class tells loving them from keeping them.
    let check = judged(
        &cue(&[JOANNA, TURTLES]),
        &possessive(JOANNA, TURTLES, vec![tie(JOANNA, false, PERSON)]),
        &[memory(vec![about(JOANNA, LOVE, TURTLES)])],
    );
    assert_eq!(check.state(), PremiseState::Supported);
}

#[test]
fn the_possessor_holding_the_thing_keeps_a_possessive_question_supported() {
    // "What do Nate's turtles eat?": Nate keeps the turtles and Joanna loves
    // them.
    let check = judged(
        &cue(&[NATE, TURTLES]),
        &possessive(
            NATE,
            TURTLES,
            vec![tie(JOANNA, false, PERSON), tie(NATE, true, PERSON)],
        ),
        &[memory(vec![about(NATE, LOVE, TURTLES)])],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    assert_eq!(check.found(), [entity(NATE)]);
}

#[test]
fn two_people_keeping_things_of_one_name_never_contradict_either_possessive() {
    let both = vec![tie(JOANNA, true, PERSON), tie(NATE, true, PERSON)];
    for possessor in [JOANNA, NATE] {
        let check = judged(
            &cue(&[possessor, TURTLES]),
            &possessive(possessor, TURTLES, both.clone()),
            &[memory(vec![about(possessor, LOVE, TURTLES)])],
        );
        assert_eq!(check.state(), PremiseState::Supported, "{possessor}");
    }
    // Two other people keep turtles: whose the asked ones are is unknown.
    let rivals = judged(
        &cue(&[JOANNA, TURTLES]),
        &possessive(
            JOANNA,
            TURTLES,
            vec![tie(NATE, true, PERSON), tie(MARIA, true, PERSON)],
        ),
        &turtles_eat(),
    );
    assert!(!contradicted(&rivals), "{:?}", rivals.state());
}

#[test]
fn a_tie_of_another_kind_or_no_recorded_kind_never_contradicts_a_possessive_question() {
    // A story whose subject matter is turtles keeps no one's pets.
    let story = judged(
        &cue(&[NATE, TURTLES]),
        &possessive(NATE, TURTLES, vec![tie(STORY, true, "thing")]),
        &turtles_eat(),
    );
    assert!(!contradicted(&story), "{:?}", story.state());
    let unknown = judged(
        &cue(&[JOANNA, TURTLES]),
        &possessive(
            JOANNA,
            TURTLES,
            vec![Tie {
                kind: None,
                ..tie(NATE, true, PERSON)
            }],
        ),
        &turtles_eat(),
    );
    assert!(!contradicted(&unknown), "{:?}", unknown.state());
    // Another person only related to the thing contradicts nothing.
    let related = judged(
        &cue(&[NATE, TURTLES]),
        &possessive(NATE, TURTLES, vec![tie(JOANNA, false, PERSON)]),
        &turtles_eat(),
    );
    assert!(!contradicted(&related), "{:?}", related.state());
}

#[test]
fn a_possessions_ties_are_the_affirmed_acts_about_the_thing_and_hold_only_by_a_property() {
    let lexicon = Recorded {
        claims: vec![
            about(NATE, LOVE, TURTLES),
            about(NATE, PETS, TURTLES),
            about(JOANNA, LOVE, TURTLES),
            denied(about(MARIA, PETS, TURTLES)),
            intended(about(QADIR, PETS, TURTLES)),
            about(STORY, SUBJECT_MATTER, TURTLES),
            about(TURTLES, EAT, INSECTS),
        ],
        held: Vec::new(),
        properties: vec![PETS, SUBJECT_MATTER],
        kinds: vec![(NATE, PERSON), (JOANNA, PERSON), (STORY, "thing")],
    };
    let ties = Possession::ties(entity(TURTLES), &lexicon);
    assert_eq!(
        ties,
        [
            tie(NATE, true, PERSON),
            tie(JOANNA, false, PERSON),
            tie(STORY, true, "thing"),
        ]
    );
    let possession = |possessor: u8| Possession {
        possessor: entity(possessor),
        kind: Some(PERSON.to_owned()),
        thing: entity(TURTLES),
        ties: ties.clone(),
    };
    assert_eq!(possession(NATE).held_by_rival(), None);
    assert_eq!(possession(JOANNA).held_by_rival(), None);
    assert_eq!(possession(CAROLINE).held_by_rival(), Some(entity(NATE)));
}

#[test]
fn several_other_subjects_holding_facts_about_the_thing_never_contradict() {
    // "What are Nate's plans for his screenplay?" when Joanna and Maria both
    // hold facts about it in two memories each.
    let check = judged(
        &cue(&[NATE, SCREENPLAY]),
        &role(&[NATE], &[SCREENPLAY], None),
        &[
            memory(vec![
                about(JOANNA, PLAN, SCREENPLAY),
                about(MARIA, SEE, SCREENPLAY),
            ]),
            memory(vec![
                about(JOANNA, SEE, SCREENPLAY),
                about(MARIA, PLAN, SCREENPLAY),
            ]),
        ],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
    assert!(check.found().is_empty());
}

#[test]
fn a_contested_possessive_premise_stays_contested() {
    // Nate both has and never had turtles, nothing ordering the two, while
    // Maria keeps turtles.
    let check = judged(
        &cue(&[NATE, TURTLES]),
        &possessive(
            NATE,
            TURTLES,
            vec![tie(NATE, false, PERSON), tie(MARIA, true, PERSON)],
        ),
        &[
            memory(vec![about(NATE, HAVE, TURTLES)]),
            memory(vec![denied(about(NATE, HAVE, TURTLES))]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Contested);
}

/// `holder` holding a thing, affirmed and actual, cited by `sources`
/// memories.
fn holding(holder: u8, sources: u32) -> HoldingClaim {
    HoldingClaim {
        holder: entity(holder),
        denied: false,
        modality: ClaimModality::Actual,
        sources,
    }
}

/// `tie`, its holding cited by `sources` memories.
fn cited(tie: Tie, sources: u32) -> Tie {
    Tie { sources, ..tie }
}

/// The answering memories of "What do Joanna's turtles eat?" in which Joanna
/// loves and feeds the turtles.
fn joanna_feeds_turtles() -> Vec<Evidence> {
    vec![
        memory(vec![about(JOANNA, LOVE, TURTLES)]),
        memory(vec![
            about(JOANNA, FEED, TURTLES),
            about(TURTLES, EAT, INSECTS),
        ]),
    ]
}

#[test]
fn a_rival_holding_two_memories_cite_contradicts_a_possessor_who_only_relates_to_the_thing() {
    // "What do Joanna's turtles eat?" when Joanna feeds the turtles and two
    // memories say they are Nate's ("my turtles").
    let check = judged(
        &cue(&[JOANNA, TURTLES]),
        &possessive(
            JOANNA,
            TURTLES,
            vec![
                tie(JOANNA, false, PERSON),
                cited(tie(NATE, true, PERSON), 2),
            ],
        ),
        &joanna_feeds_turtles(),
    );
    assert!(contradicted(&check), "{:?}", check.state());
    assert_eq!(check.found(), [entity(NATE)]);
}

#[test]
fn a_rival_holding_one_memory_cites_never_contradicts_a_possessor_related_to_the_thing() {
    // One memory says "my turtles" by Nate; Joanna feeds them: the holding
    // is uncorroborated, so the judgement is as without the possessive.
    let evidence = joanna_feeds_turtles();
    let plain = judged(
        &cue(&[JOANNA, TURTLES]),
        &role(&[JOANNA], &[TURTLES], None),
        &evidence,
    );
    for sources in [0, 1] {
        let check = judged(
            &cue(&[JOANNA, TURTLES]),
            &possessive(
                JOANNA,
                TURTLES,
                vec![
                    tie(JOANNA, false, PERSON),
                    cited(tie(NATE, true, PERSON), sources),
                ],
            ),
            &evidence,
        );
        assert_eq!(check, plain, "{sources} sources");
    }
}

#[test]
fn a_possessor_holding_the_thing_is_never_contradicted_by_a_corroborated_rival() {
    // Joanna and Nate both keep turtles, Nate's holding cited five times.
    let check = judged(
        &cue(&[JOANNA, TURTLES]),
        &possessive(
            JOANNA,
            TURTLES,
            vec![
                cited(tie(JOANNA, true, PERSON), 1),
                cited(tie(NATE, true, PERSON), 5),
            ],
        ),
        &joanna_feeds_turtles(),
    );
    assert_eq!(check.state(), PremiseState::Supported);
}

#[test]
fn two_corroborated_rival_holders_never_contradict_a_possessor_related_to_the_thing() {
    let check = judged(
        &cue(&[JOANNA, TURTLES]),
        &possessive(
            JOANNA,
            TURTLES,
            vec![
                tie(JOANNA, false, PERSON),
                cited(tie(NATE, true, PERSON), 3),
                cited(tie(MARIA, true, PERSON), 2),
            ],
        ),
        &joanna_feeds_turtles(),
    );
    assert_eq!(check.state(), PremiseState::Supported);
}

#[test]
fn a_corroborated_rival_holding_leaves_a_contested_possessive_premise_contested() {
    let check = judged(
        &cue(&[NATE, TURTLES]),
        &possessive(
            NATE,
            TURTLES,
            vec![tie(NATE, false, PERSON), cited(tie(MARIA, true, PERSON), 4)],
        ),
        &[
            memory(vec![about(NATE, HAVE, TURTLES)]),
            memory(vec![denied(about(NATE, HAVE, TURTLES))]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Contested);
}

#[test]
fn stored_holdings_tie_their_affirmed_actual_holders_and_count_the_memories_citing_them() {
    let lexicon = Recorded {
        claims: vec![about(JOANNA, LOVE, TURTLES), about(NATE, LOVE, TURTLES)],
        held: vec![
            (TURTLES, holding(NATE, 1)),
            (TURTLES, holding(NATE, 3)),
            (TURTLES, holding(QADIR, 2)),
            (
                TURTLES,
                HoldingClaim {
                    denied: true,
                    ..holding(MARIA, 4)
                },
            ),
            (
                TURTLES,
                HoldingClaim {
                    modality: ClaimModality::Intended,
                    ..holding(CAROLINE, 4)
                },
            ),
            (STORY, holding(JOANNA, 9)),
        ],
        properties: Vec::new(),
        kinds: vec![(NATE, PERSON), (JOANNA, PERSON), (QADIR, PERSON)],
    };
    let ties = Possession::ties(entity(TURTLES), &lexicon);
    assert_eq!(
        ties,
        [
            tie(JOANNA, false, PERSON),
            cited(tie(NATE, true, PERSON), 3),
            cited(tie(QADIR, true, PERSON), 2),
        ]
    );
}

#[test]
fn a_space_storing_no_holding_ties_a_possessed_thing_as_by_property_values_alone() {
    let claims = vec![about(NATE, PETS, TURTLES), about(JOANNA, LOVE, TURTLES)];
    let lexicon = Recorded {
        claims,
        held: Vec::new(),
        properties: vec![PETS],
        kinds: vec![(NATE, PERSON), (JOANNA, PERSON)],
    };
    let possession = Possession {
        possessor: entity(JOANNA),
        kind: Some(PERSON.to_owned()),
        thing: entity(TURTLES),
        ties: Possession::ties(entity(TURTLES), &lexicon),
    };
    assert_eq!(
        possession.ties,
        [tie(NATE, true, PERSON), tie(JOANNA, false, PERSON)]
    );
    assert_eq!(possession.held_by_rival(), None);
}

const WATCH: u32 = 29;
const INVITE: u32 = 30;
const LITTLE_WOMEN: u8 = 23;
const PARTY: u8 = 24;

/// The cue's one agent `holder`, a person, and the answering subjects with
/// their recorded kinds.
fn act(holder: u8, subjects: &[(u8, &str)]) -> ActHolder {
    ActHolder {
        holder: entity(holder),
        kind: PERSON.to_owned(),
        subjects: subjects
            .iter()
            .map(|(subject, kind)| (entity(*subject), Some((*kind).to_owned())))
            .collect(),
    }
}

/// `holder` in the subject role of `relation`, an agent whose answering
/// subjects have the recorded `subjects` kinds.
fn acted(holder: u8, relation: u32, subjects: &[(u8, &str)]) -> Elements {
    Elements {
        act: Some(act(holder, subjects)),
        ..role(&[holder], &[], Some(relation))
    }
}

/// Answering memories addressed to Joanna in which Nate watched a movie.
fn nate_watched(memories: usize) -> Vec<Evidence> {
    (0..memories)
        .map(|_| memory(vec![about(NATE, WATCH, LITTLE_WOMEN)]))
        .collect()
}

#[test]
fn another_person_alone_doing_what_the_cue_asks_in_two_answering_memories_contradicts_it() {
    // "What movie did Joanna recently watch?" over Nate telling Joanna he
    // watched "Little Women".
    let check = judged(
        &cue(&[JOANNA]),
        &acted(JOANNA, WATCH, &[(NATE, PERSON)]),
        &nate_watched(2),
    );
    assert!(contradicted(&check), "{:?}", check.state());
    assert_eq!(check.found(), [entity(NATE)]);
    // An organization the cue places, another organization alone answering.
    let check = judged(
        &cue(&[QADIR]),
        &Elements {
            act: Some(ActHolder {
                kind: "Organization".to_owned(),
                subjects: vec![(entity(COOK), Some("Organization".to_owned()))],
                ..act(QADIR, &[])
            }),
            ..role(&[QADIR], &[], Some(LEAVE_OFF))
        },
        &[
            memory(vec![fact(COOK, LEAVE_OFF)]),
            memory(vec![fact(COOK, LEAVE_OFF)]),
        ],
    );
    assert!(contradicted(&check), "{:?}", check.state());
    assert_eq!(check.found(), [entity(COOK)]);
}

#[test]
fn one_answering_memory_of_another_person_never_contradicts_the_named_person() {
    let elements = acted(JOANNA, WATCH, &[(NATE, PERSON)]);
    let one = judged(&cue(&[JOANNA]), &elements, &nate_watched(1));
    assert_eq!(one.state(), PremiseState::NoEvidence);
    // A second answering memory holding no claim that answers the cue.
    let mut evidence = nate_watched(1);
    evidence.push(memory(vec![fact(NATE, SEE)]));
    let unanswered = judged(&cue(&[JOANNA]), &elements, &evidence);
    assert_eq!(unanswered.state(), PremiseState::NoEvidence);
}

#[test]
fn the_named_person_in_any_role_of_the_answering_claims_keeps_the_judgement() {
    // "Who invited Nate to the party?" over Joanna inviting Nate, twice.
    let invited = judged(
        &cue(&[NATE]),
        &acted(NATE, INVITE, &[(JOANNA, PERSON)]),
        &[
            memory(vec![about(JOANNA, INVITE, NATE)]),
            memory(vec![about(JOANNA, INVITE, NATE)]),
        ],
    );
    assert_eq!(invited.state(), PremiseState::NoEvidence);
    // Joanna meant to watch it too: she does something in the hit.
    let mut evidence = nate_watched(2);
    evidence[1]
        .claims
        .push(intended(about(JOANNA, WATCH, LITTLE_WOMEN)));
    let intends = judged(
        &cue(&[JOANNA]),
        &acted(JOANNA, WATCH, &[(NATE, PERSON)]),
        &evidence,
    );
    assert!(!contradicted(&intends), "{:?}", intends.state());
}

#[test]
fn several_answering_subjects_or_one_of_another_kind_never_contradict_the_named_person() {
    let mut evidence = nate_watched(2);
    evidence[1].claims.push(about(MARIA, WATCH, LITTLE_WOMEN));
    let several = judged(
        &cue(&[JOANNA]),
        &acted(JOANNA, WATCH, &[(NATE, PERSON), (MARIA, PERSON)]),
        &evidence,
    );
    assert_eq!(several.state(), PremiseState::NoEvidence);
    for subjects in [
        [(NATE, "thing")].as_slice(),
        [].as_slice(),
        [(NATE, "organization")].as_slice(),
    ] {
        let other_kind = judged(
            &cue(&[JOANNA]),
            &acted(JOANNA, WATCH, subjects),
            &nate_watched(2),
        );
        assert_eq!(other_kind.state(), PremiseState::NoEvidence, "{subjects:?}");
    }
    // A subject the cue names is never the rival: "Did Joanna watch it with
    // Nate?"
    let named = judged(
        &cue(&[JOANNA, NATE]),
        &acted(JOANNA, WATCH, &[(NATE, PERSON)]),
        &nate_watched(2),
    );
    assert!(!contradicted(&named), "{:?}", named.state());
}

#[test]
fn the_named_persons_own_answering_claim_supports_the_premise_over_another_persons() {
    let mut evidence = nate_watched(2);
    evidence.insert(0, memory(vec![about(JOANNA, WATCH, LITTLE_WOMEN)]));
    let check = judged(
        &cue(&[JOANNA]),
        &acted(JOANNA, WATCH, &[(NATE, PERSON)]),
        &evidence,
    );
    assert_eq!(check.state(), PremiseState::Supported);
    assert_eq!(check.found(), [entity(JOANNA)]);
}

#[test]
fn the_act_holder_is_one_placed_agent_and_its_answering_subjects_kinds() {
    let lexicon = Recorded {
        claims: Vec::new(),
        held: Vec::new(),
        properties: Vec::new(),
        kinds: vec![
            (JOANNA, PERSON),
            (NATE, PERSON),
            (STORY, "thing"),
            (QADIR, "organization"),
        ],
    };
    let evidence = [
        memory(vec![about(NATE, WATCH, LITTLE_WOMEN), fact(JOANNA, SEE)]),
        memory(vec![about(STORY, SUBJECT_MATTER, PARTY)]),
    ];
    assert_eq!(
        ActHolder::of(&entities(&[JOANNA]), &lexicon, &evidence),
        Some(act(JOANNA, &[(NATE, PERSON), (STORY, "thing")]))
    );
    assert!(ActHolder::of(&entities(&[QADIR]), &lexicon, &evidence).is_some());
    assert_eq!(
        ActHolder::of(&entities(&[STORY]), &lexicon, &evidence),
        None
    );
    assert_eq!(
        ActHolder::of(&entities(&[MARIA]), &lexicon, &evidence),
        None
    );
    assert_eq!(
        ActHolder::of(&entities(&[JOANNA, NATE]), &lexicon, &evidence),
        None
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
        object: Some(entity(object)),
    }
}

#[test]
fn a_holder_swapped_premise_is_contradicted_by_the_other_subject_with_its_claims() {
    // Conversation: "Did Bob adopt the dog?" over two memories of Alice
    // adopting it.
    let first = memory(vec![about(ALICE, ADOPT, DOG)]);
    let second = memory(vec![about(ALICE, ADOPT, DOG)]);
    let statements = [first.claims[0].statement, second.claims[0].statement];
    let check = judged(
        &cue(&[BOB, DOG]),
        &role(&[BOB], &[DOG], Some(ADOPT)),
        &[first, second],
    );
    assert_eq!(
        check.state(),
        PremiseState::Contradicted(Contradiction::OtherSubject)
    );
    assert_eq!(check.found(), [entity(ALICE)]);
    let rests_on: Vec<StatementId> = check
        .claims()
        .iter()
        .map(|claim| claim.statement())
        .collect();
    assert_eq!(rests_on, statements);
    assert!(check
        .claims()
        .iter()
        .all(|claim| claim.subject() == entity(ALICE)));
    let wire = PremiseWire::from(&check);
    assert_eq!(wire.state, PremiseStateWire::Contradicted);
    assert_eq!(
        wire.contradiction,
        Some(PremiseContradictionWire::OtherSubject)
    );
    assert_eq!(wire.found, vec![entity(ALICE).to_bytes()]);
}

#[test]
fn evidence_only_through_an_unresolved_reference_leaves_the_premise_unknown() {
    // Clinical note: "Did Maria start metformin?" over "She started
    // metformin", nothing naming her, in each of two memories.
    let premise = cue(&[MARIA, METFORMIN]);
    let elements = role(&[MARIA], &[METFORMIN], Some(START));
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
            vec![about(MARIA, START, METFORMIN)],
            vec![unresolved(START, METFORMIN)],
        )],
    );
    assert_eq!(bound.state(), PremiseState::Supported);
}

#[test]
fn a_claim_whose_subject_reference_is_unresolved_is_never_support() {
    // Clinical note: the store binds a subject the reference record marks
    // unresolved; the claim is read as no evidence about anyone.
    let claim = about(MARIA, START, METFORMIN);
    let held = MemoryEvidence::new(next_memory(), ExtractionState::Settled, vec![bound(claim)])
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
        &cue(&[MARIA, METFORMIN]),
        &role(&[MARIA], &[METFORMIN], Some(START)),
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
        vec![bound(recorded), bound(written)],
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
    // Clinical note: "Is Maria's dose 20 mg?" over "Maria's dose is 10 mg".
    let premise = PremiseCue {
        values: vec![Quantity::Integer(20)],
        ..cue(&[MARIA])
    };
    let elements = role(&[MARIA], &[], Some(DOSE));
    let ten = memory(vec![measured(MARIA, DOSE, 10)]);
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
        ..cue(&[MARIA])
    };
    let same = judged(
        &decimal,
        &elements,
        &[memory(vec![measured(MARIA, DOSE, 10)])],
    );
    assert_eq!(same.state(), PremiseState::Supported);
    // A relation that holds many values at once never contradicts by value.
    let many = judged(
        &premise,
        &elements,
        &[memory(vec![Claim {
            single: false,
            ..measured(MARIA, DOSE, 10)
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
