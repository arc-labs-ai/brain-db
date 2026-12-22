//! Every read index answers the cues it holds and only those.
//!
//! Each positive scenario writes a memory reachable by a cue that one lane
//! holds — a rare token in the memory text (memory lexical), a name only the
//! composed fact states (statement lexical), synonyms only a meaning model
//! relates (semantic), a paraphrase of an answered question (HyPE), the
//! words of a composed fact (statement vectors) — and checks by the recall
//! trace that this lane ranked it. Each negative scenario guards the lane
//! against over-reach: a contrast question never answers, a lane never ranks
//! a memory that lacks what it indexes, a forgotten memory and another
//! space's memory are never returned.

use brain_protocol::ops::memory::{RecallRelevanceWire, RecallTraceLane};

use crate::harness::reads::recall_request;
use crate::harness::{Composition, Fact, Kind, Lab, Memory, Role, Setup, OTHER};
use crate::support_derived::Space;

/// One stated fact quoting `quote`: `subject` (a proper name of `kind`)
/// `base_form` the literal `object`.
fn stated(quote: &str, subject: (&str, Kind), base_form: &str, object: &str) -> Fact {
    Fact::new(quote, base_form, base_form)
        .subject(Role::named(subject.0, subject.1))
        .object(Role::literal(object))
}

const VALVE: &str = "Ticket QX7741 closed after the vendor shipped the replacement valve.";
const PUMP: &str = "The vendor shipped a replacement pump for the cooling loop.";

fn valve() -> Composition {
    Composition::new()
        .fact(
            Fact::new(
                "the vendor shipped the replacement valve",
                "ship",
                "send goods",
            )
            .subject(Role::literal("the vendor"))
            .object(Role::literal("the replacement valve")),
        )
        .question("Which part did the vendor ship?", "the replacement valve")
        .question("Which ticket closed?", "Ticket QX7741")
}

fn pump() -> Composition {
    Composition::new()
        .fact(
            Fact::new(
                "The vendor shipped a replacement pump for the cooling loop",
                "ship",
                "send goods",
            )
            .subject(Role::literal("The vendor"))
            .object(Role::literal("a replacement pump")),
        )
        .question("Which part went to the cooling loop?", "a replacement pump")
}

/// A ticket code written only in one memory's text is found by the memory
/// lexical index.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_token_only_the_memory_text_holds_is_ranked_by_the_memory_lexical_lane() {
    let mut lab = Lab::boot(Setup::default()).await;
    let valve = lab.write(&Memory::new(VALVE), &valve()).await.settled();
    lab.write(&Memory::new(PUMP), &pump()).await.settled();

    let recalled = lab.recall("QX7741").await;
    assert!(
        recalled.lane_ranked(RecallTraceLane::MemoryLexical, valve.memory),
        "the memory lexical lane ranks the memory holding the token: {:?}",
        recalled.lanes_of(valve.memory)
    );
    recalled.assert_within(valve.memory, 1);
    lab.stop().await;
}

/// The memory lexical lane never ranks a memory whose text lacks the token.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_memory_lexical_lane_never_ranks_a_memory_without_the_token() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(&Memory::new(VALVE), &valve()).await.settled();
    let pump = lab.write(&Memory::new(PUMP), &pump()).await.settled();

    let recalled = lab.recall("QX7741").await;
    assert!(
        !recalled.lane_ranked(RecallTraceLane::MemoryLexical, pump.memory),
        "a memory without the token is not a lexical hit: {:?}",
        recalled.lanes_of(pump.memory)
    );
    lab.stop().await;
}

/// An earlier turn of the lease's session, which names the signer.
const TOUR: &str = "On Monday the broker showed Marta Ilves the warehouse.";
const LEASE: &str = "She signed the warehouse lease on Tuesday.";
const MARTA: &str = "Marta Ilves";
const LEASE_SESSION: u64 = 11;

fn tour() -> Composition {
    Composition::new()
        .fact(
            Fact::new(
                "the broker showed Marta Ilves the warehouse",
                "show",
                "let someone see",
            )
            .subject(Role::literal("the broker"))
            .role("recipient", Role::named(MARTA, Kind::Person))
            .object(Role::literal("the warehouse")),
        )
        .name(MARTA, Kind::Person)
}

fn lease() -> Composition {
    Composition::new().fact(
        Fact::new(
            "She signed the warehouse lease",
            "sign",
            "put a signature on",
        )
        .subject(Role::resolved("She", MARTA, Kind::Person))
        .object(Role::literal("the warehouse lease")),
    )
}

/// A name the composer resolved a pronoun to, from an earlier turn of the
/// memory's session, is held by the composed fact, not by the memory text:
/// the statement lexical lane finds the memory by it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_name_only_the_composed_fact_states_is_ranked_by_the_statement_lexical_lane() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(&Memory::new(TOUR).session(LEASE_SESSION), &tour())
        .await
        .settled();
    let lease = lab
        .write(&Memory::new(LEASE).session(LEASE_SESSION), &lease())
        .await
        .settled();

    let recalled = lab.recall("Marta Ilves").await;
    assert!(
        recalled.lane_ranked(RecallTraceLane::StatementLexical, lease.memory),
        "the statement lexical lane ranks the fact naming Marta Ilves: {:?}",
        recalled.lanes_of(lease.memory)
    );
    assert!(
        !recalled.lane_ranked(RecallTraceLane::MemoryLexical, lease.memory),
        "the memory text never names Marta Ilves: {:?}",
        recalled.lanes_of(lease.memory)
    );
    lab.stop().await;
}

const RECITAL: &str = "The violinist rehearsed the sonata in the east hall.";
const RECITAL_SYNONYMS: &[(&str, usize)] = &[
    ("violin", 1),
    ("fiddl", 1),
    ("rehears", 2),
    ("practi", 2),
    ("sonata", 3),
    ("piece", 3),
];

fn recital() -> Composition {
    Composition::new().fact(
        Fact::new(
            "The violinist rehearsed the sonata",
            "rehearse",
            "practise a performance",
        )
        .subject(Role::literal("The violinist"))
        .object(Role::literal("the sonata")),
    )
}

/// A cue sharing only meaning, no word, with a memory is answered by the
/// semantic lane and not by any lexical one.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cue_sharing_only_synonyms_is_ranked_by_the_semantic_lane() {
    let mut lab = Lab::boot(Setup::default().synonyms(RECITAL_SYNONYMS)).await;
    let recital = lab.write(&Memory::new(RECITAL), &recital()).await.settled();

    let recalled = lab.recall("fiddler practising a piece").await;
    assert!(
        recalled.lane_ranked(RecallTraceLane::Semantic, recital.memory),
        "the semantic lane ranks the synonymous memory: {:?}",
        recalled.lanes_of(recital.memory)
    );
    assert!(
        !recalled.lane_ranked(RecallTraceLane::MemoryLexical, recital.memory),
        "no cue word is in the memory text: {:?}",
        recalled.lanes_of(recital.memory)
    );
    recalled.assert_within(recital.memory, 1);
    lab.stop().await;
}

const APIARY: &str = "Jonas Berg keeps the bees behind the pear trees.";
const APIARY_QUESTION: &str = "Who tends the apiary?";

fn apiary() -> Composition {
    Composition::new()
        .fact(stated(
            "Jonas Berg keeps the bees",
            ("Jonas Berg", Kind::Person),
            "keep",
            "the bees",
        ))
        .name("Jonas Berg", Kind::Person)
        .question(APIARY_QUESTION, "Jonas Berg")
        .question("Who keeps the bees?", "Jonas Berg")
        .contrast("Which ferry leaves the harbour at dawn?")
}

/// A paraphrase of a question the memory answers, in words the memory never
/// uses, reaches the memory through its stored answered question.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_paraphrase_of_an_answered_question_is_ranked_by_the_hype_lane() {
    let mut lab = Lab::boot(Setup::default()).await;
    let apiary = lab.write(&Memory::new(APIARY), &apiary()).await.settled();
    lab.write(&Memory::new(VALVE), &valve()).await.settled();

    let recalled = lab.recall("Who tends the apiary these days?").await;
    assert!(
        recalled.lane_ranked(RecallTraceLane::Hype, apiary.memory),
        "the answered-question lane ranks the memory: {:?}",
        recalled.lanes_of(apiary.memory)
    );
    recalled.assert_within(apiary.memory, 1);
    assert_eq!(recalled.relevance(), RecallRelevanceWire::Matched);
    lab.stop().await;
}

/// A contrast question names a subject the memory does not mention: asking
/// it is never question evidence for the memory and never makes the recall a
/// match. Whether the recall is no match or unjudged rests on whether the
/// space's few question pairs can separate the cue from an answering pair.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_contrast_question_is_never_answered_by_its_memory() {
    let mut lab = Lab::boot(Setup::default()).await;
    let apiary = lab.write(&Memory::new(APIARY), &apiary()).await.settled();
    lab.write(&Memory::new(VALVE), &valve()).await.settled();

    let recalled = lab.recall("Which ferry leaves the harbour at dawn?").await;
    let evidence = recalled
        .frame
        .trace
        .as_ref()
        .and_then(|trace| trace.diagnostics.relevance.as_ref())
        .expect("a traced recall reports its relevance evidence");
    assert!(
        evidence
            .hits
            .iter()
            .filter(|hit| hit.memory_id == apiary.memory)
            .all(|hit| hit.question.is_none_or(|confidence| confidence < 0.5)),
        "a contrast question is never question evidence: {evidence:?}"
    );
    assert_ne!(
        recalled.relevance(),
        RecallRelevanceWire::Matched,
        "nothing in the space answers the contrast question: {:?}",
        recalled.ids()
    );
    lab.stop().await;
}

/// One memory's answered question never ranks another memory through the
/// answered-question lane.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answered_question_never_ranks_another_memory_through_the_hype_lane() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(&Memory::new(APIARY), &apiary()).await.settled();
    let valve = lab.write(&Memory::new(VALVE), &valve()).await.settled();

    let recalled = lab.recall("Who tends the apiary these days?").await;
    assert!(
        !recalled.lane_ranked(RecallTraceLane::Hype, valve.memory),
        "the apiary question is not the valve memory's: {:?}",
        recalled.lanes_of(valve.memory)
    );
    lab.stop().await;
}

const CLINIC: &str = "Dr. Okafor moved the clinic hours to the afternoon shift.";

fn clinic() -> Composition {
    Composition::new()
        .fact(
            Fact::new(
                "Dr. Okafor moved the clinic hours to the afternoon shift",
                "reschedule",
                "move to another time",
            )
            .subject(Role::named("Dr. Okafor", Kind::Person))
            .object(Role::literal("the clinic hours"))
            .role("destination", Role::literal("the afternoon shift")),
        )
        .name("Dr. Okafor", Kind::Person)
}

/// The words of a composed fact are embedded as a statement vector, and a
/// cue in those words is ranked by the statement-vector lane.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_words_of_a_composed_fact_are_ranked_by_the_statement_vector_lane() {
    let mut lab = Lab::boot(Setup::default()).await;
    let clinic = lab.write(&Memory::new(CLINIC), &clinic()).await.settled();
    lab.write(&Memory::new(PUMP), &pump()).await.settled();

    let recalled = lab.recall("Okafor reschedule clinic hours").await;
    assert!(
        recalled.lane_ranked(RecallTraceLane::StatementVector, clinic.memory),
        "the statement-vector lane ranks the fact: {:?}",
        recalled.lanes_of(clinic.memory)
    );
    recalled.assert_within(clinic.memory, 1);
    lab.stop().await;
}

/// A memory with no composed fact holds no statement vector, so the
/// statement-vector lane never ranks it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_statement_vector_lane_never_ranks_a_memory_without_facts() {
    let mut lab = Lab::boot(Setup::default()).await;
    let bare = lab
        .write(
            &Memory::new("Clinic hours notes, afternoon shift, nothing decided."),
            &Composition::new(),
        )
        .await
        .settled();
    lab.write(&Memory::new(CLINIC), &clinic()).await.settled();

    let recalled = lab.recall("clinic hours afternoon shift").await;
    assert!(
        !recalled.lane_ranked(RecallTraceLane::StatementVector, bare.memory),
        "a memory without facts has no statement vector: {:?}",
        recalled.lanes_of(bare.memory)
    );
    lab.stop().await;
}

/// A forgotten memory leaves every index: no lane ranks it and recall never
/// returns it, by its token, its fact or its answered question.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_forgotten_memory_is_returned_by_no_lane() {
    let mut lab = Lab::boot(Setup::default()).await;
    let apiary = lab.write(&Memory::new(APIARY), &apiary()).await.settled();
    lab.write(&Memory::new(VALVE), &valve()).await.settled();
    lab.client
        .forget(
            crate::harness::SPACE,
            crate::harness::lab::SUBJECT,
            apiary.memory,
        )
        .await;

    for cue in [
        "Jonas Berg",
        "Who tends the apiary these days?",
        "bees behind the pear trees",
    ] {
        let recalled = lab.recall(cue).await;
        recalled.assert_absent(apiary.memory);
        assert!(
            recalled.lanes_of(apiary.memory).is_empty(),
            "no lane ranks the forgotten memory for {cue:?}: {:?}",
            recalled.lanes_of(apiary.memory)
        );
    }
    lab.stop().await;
}

/// A memory of one space is never returned by a recall of another space of
/// the same namespace, whatever lane holds it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn another_spaces_memory_is_never_returned() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.create_other_space().await;
    let neighbour = lab
        .write_in(OTHER, &Memory::new(APIARY), &apiary())
        .await
        .settled();
    lab.write(&Memory::new(VALVE), &valve()).await.settled();

    for cue in ["Jonas Berg", "Who tends the apiary these days?"] {
        let recalled = lab.recall(cue).await;
        recalled.assert_absent(neighbour.memory);
    }
    let own = lab
        .recall_with(recall_request(OTHER, "Who tends the apiary these days?"))
        .await;
    own.assert_within(neighbour.memory, 1);
    lab.stop().await;
}

/// Each index holds only its own space: an identical memory written into two
/// spaces is returned once per space, each time its own copy.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_same_memory_in_two_spaces_is_indexed_once_per_space() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.create_other_space().await;
    let here = lab.write(&Memory::new(VALVE), &valve()).await.settled();
    let there = lab
        .write_in(OTHER, &Memory::new(VALVE), &valve())
        .await
        .settled();
    assert_ne!(here.memory, there.memory, "each space holds its own memory");

    for (space, own, foreign) in [
        (crate::harness::SPACE, here.memory, there.memory),
        (OTHER, there.memory, here.memory),
    ] {
        let recalled = recall_in(&mut lab, space, "QX7741").await;
        recalled.assert_within(own, 1);
        recalled.assert_absent(foreign);
    }
    lab.stop().await;
}

async fn recall_in(lab: &mut Lab, space: Space, cue: &str) -> crate::harness::Recalled {
    lab.recall_with(recall_request(space, cue)).await
}
