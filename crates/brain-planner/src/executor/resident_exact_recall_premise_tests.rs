use std::collections::{HashMap, HashSet};

use brain_core::{EntityId, PredicateId};
use brain_index::tantivy_shard::tokenizer::lexical_terms;
use brain_metadata::attribution::MemoryClaim;
use brain_protocol::ops::memory::{PremiseStateWire, PremiseWire};

use super::{AskedRelation, Evidence, PremiseCheck, PremiseCue, PremiseState, WeightedCue};

const JOANNA: u8 = 1;
const NATE: u8 = 2;
const CAROLINE: u8 = 3;
const MELANIE: u8 = 4;
const POTTERY_CLASS: u8 = 5;
const HAVE: u32 = 7;
const SIGN_UP_FOR: u32 = 9;
const START_ON: u32 = 10;
const SEE: u32 = 11;

fn entity(byte: u8) -> EntityId {
    EntityId::from_bytes([byte; 16])
}

/// A space of conversation turns whose memories, with their derived
/// documents, are `texts`; the cue's words are weighed against them.
fn weighed(cue: &str, texts: &[&str]) -> WeightedCue {
    let mut held: HashMap<String, u64> = HashMap::new();
    for text in texts {
        let terms: HashSet<String> = lexical_terms(text).into_iter().collect();
        for term in terms {
            *held.entry(term).or_insert(0) += 1;
        }
    }
    WeightedCue::weigh(cue, texts.len() as u64, |term| {
        held.get(term).copied().unwrap_or(0)
    })
}

const TURNS: &[&str] = &[
    "How long have you had them? I've had my two turtles for three years now.",
    "His turtles bring him tons of joy, and he has walked them by the lake.",
    "Did Melanie sign up for a pottery class? Yes, one that starts on Monday.",
    "Where are the games? Did you go?",
    "I made coconut milk ice cream last week and it was rich and creamy.",
    "Joanna finished her first screenplay and sent it to a film festival.",
    "What plans does she have for the screenplay? She hopes to see it filmed.",
    "Her favorite movie is a romantic drama about memory.",
    "We played video games all night at the tournament in the city.",
    "The weather in the city was cold and rainy all week.",
];

/// The premise of `cue` naming `asked`, whose names spell `names`.
fn cue(text: &str, asked: &[u8], names: &str) -> PremiseCue {
    let names: HashSet<String> = lexical_terms(names).into_iter().collect();
    PremiseCue::named(
        asked.iter().copied().map(entity).collect(),
        &names,
        &weighed(text, TURNS),
    )
}

fn fact(subject: u8, predicate: u32) -> MemoryClaim {
    MemoryClaim {
        subject: entity(subject),
        predicate: PredicateId::from(predicate),
        denied: false,
    }
}

fn denied(subject: u8, predicate: u32) -> MemoryClaim {
    MemoryClaim {
        denied: true,
        ..fact(subject, predicate)
    }
}

fn memory(claims: Vec<MemoryClaim>) -> Evidence {
    Evidence { claims }
}

/// A cue asking no relation, answered by the memories judged.
fn answered() -> AskedRelation {
    AskedRelation {
        predicates: Vec::new(),
        answered: true,
    }
}

fn asking(predicate: u32) -> AskedRelation {
    AskedRelation {
        predicates: vec![PredicateId::from(predicate)],
        answered: true,
    }
}

fn judged(
    cue: &PremiseCue,
    relation: &AskedRelation,
    holders: Option<&[u8]>,
    evidence: &[Evidence],
) -> PremiseCheck {
    PremiseCheck::judge(
        cue,
        relation,
        holders.map(|holders| holders.iter().copied().map(entity).collect()),
        evidence,
    )
    .expect("a cue naming an entity and something more is judged")
}

#[test]
fn a_word_the_space_never_mentions_is_a_gap_of_the_premise_and_numbers_never_are() {
    let premise = cue("How long has Nate had his snakes in 2022?", &[NATE], "Nate");
    assert_eq!(premise.gaps, ["snake"]);
    assert!(premise.specific.contains(&"snake".to_owned()));
    let held = cue("How long has Nate had his turtles?", &[NATE], "Nate");
    assert!(held.gaps.is_empty(), "{held:?}");
}

#[test]
fn the_names_a_cue_resolves_are_not_specific_words_of_its_premise() {
    let premise = cue("Where did Joanna's screenplay go?", &[JOANNA], "Joanna's");
    assert!(!premise.specific.iter().any(|term| term == "joanna"));
    assert!(premise.specific.contains(&"screenplay".to_owned()));
}

#[test]
fn the_named_persons_fact_in_an_answering_memory_supports_the_premise() {
    let premise = cue("How long has Nate had his turtles?", &[NATE], "Nate");
    let check = judged(
        &premise,
        &answered(),
        None,
        &[memory(vec![fact(NATE, HAVE)])],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    assert_eq!(check.found(), [entity(NATE)]);
    assert!(check.gaps().is_empty());
}

#[test]
fn a_possessed_thing_memory_never_mentions_leaves_the_premise_unsupported() {
    let premise = cue("How long has Nate had his snakes?", &[NATE], "Nate");
    let check = judged(
        &premise,
        &answered(),
        None,
        &[memory(vec![fact(NATE, HAVE)])],
    );
    assert_eq!(check.state(), PremiseState::Unsupported);
    assert_eq!(check.gaps(), ["snake"]);
    assert!(check.found().is_empty());
    assert_eq!(
        PremiseWire::from(&check).state,
        PremiseStateWire::NoEvidence
    );
}

#[test]
fn another_subjects_facts_in_two_memories_contradict_a_premise_the_possessor_never_holds() {
    let premise = cue(
        "What are Nate's plans for his finished screenplay?",
        &[NATE],
        "Nate's",
    );
    let check = judged(
        &premise,
        &answered(),
        Some(&[NATE]),
        &[
            memory(vec![fact(JOANNA, SEE)]),
            memory(vec![fact(JOANNA, HAVE)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Contradicted);
    assert_eq!(check.found(), [entity(JOANNA)]);
}

#[test]
fn corroborated_evidence_for_another_subject_contradicts_even_a_premise_with_a_gap() {
    let premise = cue("What are Nate's plans for his novella?", &[NATE], "Nate's");
    assert_eq!(premise.gaps, ["novella"]);
    let check = judged(
        &premise,
        &answered(),
        Some(&[NATE]),
        &[
            memory(vec![fact(JOANNA, SEE)]),
            memory(vec![fact(JOANNA, HAVE)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Contradicted);
    assert_eq!(check.gaps(), ["novella"]);
}

#[test]
fn a_single_claim_about_another_subject_never_contradicts() {
    let premise = cue(
        "What is one of Joanna's favorite movies?",
        &[JOANNA],
        "Joanna's",
    );
    let check = judged(
        &premise,
        &answered(),
        Some(&[JOANNA]),
        &[memory(vec![fact(NATE, SEE)]), memory(Vec::new())],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
    assert!(check.found().is_empty());
}

#[test]
fn the_named_persons_fact_outweighs_another_subjects_corroborated_claims() {
    let premise = cue(
        "What is one of Joanna's favorite movies?",
        &[JOANNA],
        "Joanna's",
    );
    let check = judged(
        &premise,
        &answered(),
        Some(&[JOANNA]),
        &[
            memory(vec![fact(JOANNA, SEE)]),
            memory(vec![fact(NATE, SEE)]),
            memory(vec![fact(NATE, SEE)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Supported);
    assert_eq!(check.found(), [entity(JOANNA)]);
}

#[test]
fn the_named_subjects_own_denials_in_two_memories_contradict_its_premise() {
    let premise = cue("How long has Nate had his turtles?", &[NATE], "Nate");
    let check = judged(
        &premise,
        &answered(),
        None,
        &[
            memory(vec![denied(NATE, HAVE)]),
            memory(vec![denied(NATE, HAVE)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Contradicted);
    assert!(check.found().is_empty());
}

#[test]
fn one_denial_does_not_outweigh_the_named_subjects_support() {
    let premise = cue("How long has Nate had his turtles?", &[NATE], "Nate");
    let check = judged(
        &premise,
        &answered(),
        None,
        &[
            memory(vec![fact(NATE, HAVE)]),
            memory(vec![denied(NATE, HAVE)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::Supported);
}

#[test]
fn an_asked_relation_counts_only_facts_of_that_predicate() {
    let premise = cue(
        "Did Caroline sign up for a pottery class?",
        &[CAROLINE],
        "Caroline",
    );
    let melanie_signed_up = [
        memory(vec![fact(MELANIE, SIGN_UP_FOR), fact(CAROLINE, START_ON)]),
        memory(vec![fact(MELANIE, SIGN_UP_FOR)]),
    ];
    let check = judged(
        &premise,
        &asking(SIGN_UP_FOR),
        Some(&[CAROLINE]),
        &melanie_signed_up,
    );
    assert_eq!(check.state(), PremiseState::Contradicted);
    assert_eq!(check.found(), [entity(MELANIE)]);
    let other_relation = judged(
        &premise,
        &asking(START_ON),
        Some(&[CAROLINE]),
        &melanie_signed_up,
    );
    assert_eq!(other_relation.state(), PremiseState::Supported);
    assert_eq!(other_relation.found(), [entity(CAROLINE)]);
}

#[test]
fn a_fact_held_only_by_the_thing_asked_about_is_no_evidence_for_the_named_person() {
    let premise = cue(
        "Did Caroline sign up for a pottery class?",
        &[CAROLINE, POTTERY_CLASS],
        "Caroline pottery class",
    );
    let check = judged(
        &premise,
        &asking(SIGN_UP_FOR),
        Some(&[CAROLINE]),
        &[
            memory(vec![fact(POTTERY_CLASS, SIGN_UP_FOR)]),
            memory(vec![fact(POTTERY_CLASS, SIGN_UP_FOR)]),
        ],
    );
    assert_eq!(check.state(), PremiseState::NoEvidence);
    assert!(check.found().is_empty());
}

#[test]
fn candidates_that_do_not_answer_bear_on_the_premise_only_through_the_asked_relation() {
    let premise = cue("What did Caroline bake?", &[CAROLINE], "Caroline");
    let unanswered = AskedRelation {
        predicates: Vec::new(),
        answered: false,
    };
    let check = judged(
        &premise,
        &unanswered,
        None,
        &[
            memory(vec![fact(MELANIE, SIGN_UP_FOR)]),
            memory(vec![fact(MELANIE, SIGN_UP_FOR)]),
        ],
    );
    assert_ne!(check.state(), PremiseState::Contradicted);
    assert!(check.found().is_empty());
}

#[test]
fn a_cue_naming_no_entity_or_nothing_beyond_its_names_is_not_judged() {
    let nobody = cue("What did someone bake?", &[], "");
    assert!(PremiseCheck::judge(&nobody, &answered(), None, &[]).is_none());
    let names_only = PremiseCue::named(
        vec![entity(NATE)],
        &HashSet::new(),
        &WeightedCue::unweighed(""),
    );
    let evidence = [memory(vec![fact(NATE, HAVE)])];
    assert!(PremiseCheck::judge(&names_only, &answered(), None, &evidence).is_none());
    assert!(PremiseCheck::judge(&names_only, &asking(HAVE), None, &evidence).is_some());
}
