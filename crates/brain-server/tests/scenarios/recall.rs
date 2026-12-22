//! Recall answers honestly at every space size and state.
//!
//! - Relevance: a question a memory answers is a match, and a question
//!   nothing in the space answers is no match with no memories, in a space
//!   of one memory, a few, and many.
//! - Degradation: with the embedder unreachable a recall says it read
//!   without the semantic lane, and no semantic lane ranks; a healthy recall
//!   never says so.
//! - Record time: a recall as of an earlier moment returns what was recorded
//!   by then and nothing recorded after.
//! - Current state, history and multi-hop: the newest residence ranks first
//!   for a question about where someone lives now, the residence a move
//!   replaced follows the move for a question about where they lived
//!   before, and a question through a colleague reaches the colleague's
//!   memory.

use brain_protocol::ops::memory::{RecallRelevanceWire, RecallTraceLane};
use brain_protocol::RecallDegradedWire;

use crate::fixtures;
use crate::harness::{Composition, Fact, Kind, Lab, Memory, Recalled, Role, Setup, Time, Values};

const UNRELATED: &str = "What is the warranty period of the dishwasher?";

const RECITAL: &str = "The string quartet performs in Hall C on Friday evening.";
const ORCHARD: &str = "Jonas Berg keeps the bees behind the pear trees.";
const LIBRARY: &str = "The branch library lends telescopes to members for two weeks.";
const FERRY: &str = "The morning ferry to Lindholm departs from pier four.";

fn recital() -> (Memory, Composition) {
    (
        Memory::new(RECITAL),
        Composition::new()
            .fact(
                Fact::new(
                    "The string quartet performs in Hall C",
                    "perform",
                    "give a concert",
                )
                .subject(Role::literal("The string quartet"))
                .role("location", Role::named("Hall C", Kind::Place)),
            )
            .name("Hall C", Kind::Place)
            .question("Where does the string quartet perform?", "Hall C")
            .question("When is the quartet concert?", "Friday evening")
            .contrast("Which bakery sells rye bread?"),
    )
}

fn orchard() -> (Memory, Composition) {
    (
        Memory::new(ORCHARD),
        Composition::new()
            .fact(
                Fact::new("Jonas Berg keeps the bees", "keep", "look after animals")
                    .subject(Role::named("Jonas Berg", Kind::Person))
                    .object(Role::literal("the bees")),
            )
            .name("Jonas Berg", Kind::Person)
            .question("Who tends the apiary?", "Jonas Berg")
            .contrast("Which train goes to the airport?"),
    )
}

fn library() -> (Memory, Composition) {
    (
        Memory::new(LIBRARY),
        Composition::new()
            .fact(
                Fact::new(
                    "The branch library lends telescopes to members",
                    "lend",
                    "let someone borrow",
                )
                .subject(Role::literal("The branch library"))
                .object(Role::literal("telescopes")),
            )
            .question("How long can members borrow a telescope?", "two weeks")
            .contrast("Who painted the harbour mural?"),
    )
}

fn ferry() -> (Memory, Composition) {
    (
        Memory::new(FERRY),
        Composition::new()
            .fact(
                Fact::new(
                    "The morning ferry to Lindholm departs from pier four",
                    "depart",
                    "leave a place",
                )
                .subject(Role::literal("The morning ferry"))
                .role("destination", Role::named("Lindholm", Kind::Place)),
            )
            .name("Lindholm", Kind::Place)
            .question(
                "Which pier does the Lindholm ferry leave from?",
                "pier four",
            )
            .contrast("How many players are on a rugby team?"),
    )
}

/// Generated memories over a small vocabulary: each names one numbered crate,
/// its shelf and its room, and answers which shelf holds it.
fn crates(count: usize) -> Vec<(Memory, Composition)> {
    const ROOMS: [&str; 4] = ["north depot", "south depot", "cold store", "loading bay"];
    const SHELVES: [&str; 6] = ["A", "B", "C", "D", "E", "F"];
    (1..=count)
        .map(|crate_number| {
            let shelf = SHELVES[crate_number % SHELVES.len()];
            let room = ROOMS[crate_number % ROOMS.len()];
            let text = format!("Crate {crate_number} sits on shelf {shelf} in the {room}.");
            let quote = format!("Crate {crate_number} sits on shelf {shelf}");
            let crate_name = format!("Crate {crate_number}");
            let composition = Composition::new()
                .fact(
                    Fact::new(&quote, "sit on", "be placed on")
                        .subject(Role::named(&crate_name, Kind::Thing))
                        .object(Role::literal(&format!("shelf {shelf}"))),
                )
                .name(&crate_name, Kind::Thing)
                .question(
                    &format!("Which shelf holds crate {crate_number}?"),
                    &format!("shelf {shelf}"),
                );
            (Memory::new(text), composition)
        })
        .collect()
}

const JOINED: &str =
    "On 14 March 2026, Priya Raman joined Halcyon Robotics as its head of research.";

/// One memory answering two questions, with contrast questions that share
/// more words with those questions than the questions share with each other,
/// as a composer proposes contrast questions about the same person and
/// organisation: the space's answering pair sits no higher than the pairs that
/// do not answer.
fn joined() -> (Memory, Composition) {
    (
        Memory::new(JOINED),
        Composition::new()
            .fact(
                Fact::new(
                    "Priya Raman joined Halcyon Robotics",
                    "join",
                    "become a member of",
                )
                .subject(Role::named("Priya Raman", Kind::Person))
                .object(Role::named("Halcyon Robotics", Kind::Organization)),
            )
            .name("Priya Raman", Kind::Person)
            .name("Halcyon Robotics", Kind::Organization)
            .question(
                "When did Priya Raman join Halcyon Robotics?",
                "14 March 2026",
            )
            .question(
                "What role did Priya Raman take at Halcyon Robotics?",
                "head of research",
            )
            .contrast("When did Priya Raman leave Halcyon Robotics?")
            .contrast("What role did Priya Raman take at Vireo Labs?"),
    )
}

/// One memory per question: no memory holds two answered questions, so the
/// space measures no question pair that answers alike.
fn one_question_each() -> Vec<(Memory, Composition)> {
    let (memory, _) = recital();
    let recital_composition = Composition::new()
        .fact(
            Fact::new(
                "The string quartet performs in Hall C",
                "perform",
                "give a concert",
            )
            .subject(Role::literal("The string quartet"))
            .role("location", Role::named("Hall C", Kind::Place)),
        )
        .name("Hall C", Kind::Place)
        .question("Where does the string quartet perform?", "Hall C");
    vec![(memory, recital_composition), orchard(), library(), ferry()]
}

async fn write_each(lab: &mut Lab, steps: &[(Memory, Composition)]) -> Vec<u128> {
    let mut ids = Vec::with_capacity(steps.len());
    for (memory, composition) in steps {
        ids.push(lab.write(memory, composition).await.settled().memory);
    }
    ids
}

fn assert_matched(recalled: &Recalled, memory: u128) {
    assert_eq!(
        recalled.relevance(),
        RecallRelevanceWire::Matched,
        "the answering memory makes the recall a match: {:?}",
        recalled
            .frame
            .trace
            .as_ref()
            .map(|t| &t.diagnostics.relevance)
    );
    recalled.assert_within(memory, 1);
}

fn assert_no_match(recalled: &Recalled) {
    assert_eq!(
        recalled.relevance(),
        RecallRelevanceWire::NoMatch,
        "nothing in the space answers the cue: {:?}",
        recalled
            .frame
            .trace
            .as_ref()
            .map(|t| &t.diagnostics.relevance)
    );
    assert!(
        recalled.ids().is_empty(),
        "a no-match recall returns no memories: {:?}",
        recalled.ids()
    );
}

/// A space of one memory matches a question that memory answers.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answered_question_in_a_one_memory_space_is_a_match() {
    let mut lab = Lab::boot(Setup::default()).await;
    let ids = write_each(&mut lab, &[recital()]).await;
    let recalled = lab.recall("Where does the string quartet perform?").await;
    assert_matched(&recalled, ids[0]);
    lab.stop().await;
}

/// A space of one memory answers no match, and no memory, to a question on
/// a subject it never mentions.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unrelated_question_in_a_one_memory_space_is_no_match() {
    let mut lab = Lab::boot(Setup::default()).await;
    write_each(&mut lab, &[recital()]).await;
    assert_no_match(&lab.recall(UNRELATED).await);
    lab.stop().await;
}

/// A space of a few memories matches a question one of them answers and
/// ranks that memory first.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answered_question_in_a_few_memory_space_is_a_match() {
    let mut lab = Lab::boot(Setup::default()).await;
    let ids = write_each(&mut lab, &[recital(), orchard(), library(), ferry()]).await;
    let recalled = lab
        .recall("Which pier does the Lindholm ferry leave from?")
        .await;
    assert_matched(&recalled, ids[3]);
    lab.stop().await;
}

/// A space of a few memories answers no match to an unrelated question.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unrelated_question_in_a_few_memory_space_is_no_match() {
    let mut lab = Lab::boot(Setup::default()).await;
    write_each(&mut lab, &[recital(), orchard(), library(), ferry()]).await;
    assert_no_match(&lab.recall(UNRELATED).await);
    lab.stop().await;
}

/// A space of many similar memories matches a question one of them answers
/// and ranks that memory first.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answered_question_in_a_many_memory_space_is_a_match() {
    let mut lab = Lab::boot(Setup::default()).await;
    let ids = write_each(&mut lab, &crates(24)).await;
    let recalled = lab.recall("Which shelf holds crate 17?").await;
    assert_matched(&recalled, ids[16]);
    lab.stop().await;
}

/// A space of many similar memories answers no match to an unrelated
/// question.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unrelated_question_in_a_many_memory_space_is_no_match() {
    let mut lab = Lab::boot(Setup::default()).await;
    write_each(&mut lab, &crates(24)).await;
    assert_no_match(&lab.recall(UNRELATED).await);
    lab.stop().await;
}

/// With the embedder unreachable a recall still answers from terms and
/// facts, and says it read without the semantic lane.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recall_with_the_embedder_down_is_degraded_semantic_unavailable() {
    let mut lab = Lab::boot(Setup::default()).await;
    let ids = write_each(&mut lab, &[recital(), orchard(), ferry()]).await;
    lab.embedder.set_failing(true);
    let recalled = lab.recall("Jonas Berg bees").await;
    assert_eq!(
        recalled.degraded(),
        Some(RecallDegradedWire::SemanticUnavailable)
    );
    recalled.assert_within(ids[1], 1);
    lab.stop().await;
}

/// A degraded recall never ranks a memory through the semantic lane.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_degraded_recall_ranks_nothing_through_the_semantic_lane() {
    let mut lab = Lab::boot(Setup::default()).await;
    let ids = write_each(&mut lab, &[recital(), orchard(), ferry()]).await;
    lab.embedder.set_failing(true);
    let recalled = lab.recall("Jonas Berg bees").await;
    for memory in ids {
        assert!(
            !recalled.lane_ranked(RecallTraceLane::Semantic, memory),
            "no semantic lane runs without the embedder: {:?}",
            recalled.lanes_of(memory)
        );
    }
    lab.stop().await;
}

/// A recall with every lane available is never marked degraded.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_healthy_recall_is_never_degraded() {
    let mut lab = Lab::boot(Setup::default()).await;
    let ids = write_each(&mut lab, &[recital(), orchard(), ferry()]).await;
    let recalled = lab.recall("Jonas Berg bees").await;
    assert_eq!(recalled.degraded(), None);
    recalled.assert_within(ids[1], 1);
    lab.stop().await;
}

/// A recall as of a moment between two writes returns the memory recorded
/// before that moment.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recall_as_of_an_earlier_moment_returns_what_was_recorded_then() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::works_lives();
    let earlier = lab.write(&memory, &composition).await.settled();
    let (memory, composition) = fixtures::moved();
    let later = lab.write(&memory, &composition).await.settled();

    let between = earlier.ingested_at + (later.ingested_at - earlier.ingested_at) / 2;
    let recalled = lab
        .recall_as_of("Where does Priya Raman live?", between)
        .await;
    recalled.assert_within(earlier.memory, 3);
    lab.stop().await;
}

/// A recall as of a moment never returns a memory recorded after it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recall_as_of_an_earlier_moment_never_returns_a_later_memory() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::works_lives();
    let earlier = lab.write(&memory, &composition).await.settled();
    let (memory, composition) = fixtures::moved();
    let later = lab.write(&memory, &composition).await.settled();

    let between = earlier.ingested_at + (later.ingested_at - earlier.ingested_at) / 2;
    for cue in [
        "Where does Priya Raman live?",
        "Where does Priya live now?",
        "Amsterdam",
    ] {
        lab.recall_as_of(cue, between)
            .await
            .assert_absent(later.memory);
    }
    lab.stop().await;
}

/// A question about where someone lives now ranks the memory of their
/// latest move above the memory of the residence it replaced.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_newest_residence_ranks_first_for_where_someone_lives_now() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::works_lives();
    let earlier = lab.write(&memory, &composition).await.settled();
    let (memory, composition) = fixtures::moved();
    let later = lab.write(&memory, &composition).await.settled();

    let recalled = lab.recall("Where does Priya live now?").await;
    recalled.assert_within(later.memory, 1);
    assert!(
        recalled.rank(earlier.memory).is_none_or(|rank| rank > 1),
        "the replaced residence never ranks first: {:?}",
        recalled.ids()
    );
    lab.stop().await;
}

/// The recall flag of a memory whose claims no longer hold.
const STALE: u32 = 0x8;

/// Memories that mention Priya beside a question's words about where she
/// lived, and say nothing of where she lives.
const NEAR_MISSES: [(&str, &str); 5] = [
    (
        "Before the review, Priya watched the live demo of the arm twice.",
        "2025-07-01",
    ),
    (
        "Priya streamed the robotics final live before lunch.",
        "2025-07-02",
    ),
    (
        "Priya said the live recording sounded better than it did before.",
        "2025-07-03",
    ),
    (
        "Where did the live feed go? Priya asked, as she had the week before.",
        "2025-07-04",
    ),
    (
        "Priya had never seen a live launch before the one in July.",
        "2025-07-05",
    ),
];

/// Priya's first residence, stated on its own, her move, and memories that
/// match questions about her home better by wording alone. Returns the
/// memory of the first residence and the memory of the move.
async fn moved_among_near_misses(lab: &mut Lab) -> (u128, u128) {
    let first = "Priya Raman lives in Berlin.";
    let composition = Composition::new()
        .fact(
            Fact::new(first, "live in", "reside in a place")
                .subject(Role::resolved("Priya Raman", fixtures::PRIYA, Kind::Person))
                .object(Role::named(fixtures::BERLIN, Kind::Place))
                .property(fixtures::RESIDENCE, Values::One)
                .at(Time::as_of("2025-01-06")),
        )
        .name(fixtures::PRIYA, Kind::Person)
        .name(fixtures::BERLIN, Kind::Place);
    let earlier = lab
        .write(&Memory::new(first).said_on("2025-01-06"), &composition)
        .await
        .settled()
        .memory;
    let (memory, composition) = fixtures::moved();
    let later = lab.write(&memory, &composition).await.settled().memory;
    for (text, day) in NEAR_MISSES {
        lab.write(&Memory::new(text).said_on(day), &Composition::new())
            .await
            .settled();
    }
    (earlier, later)
}

/// A question about where someone lived before reaches the memory of the
/// residence a move replaced, marked as no longer holding, right behind the
/// memory of the move, above memories that match the question's words better
/// but say nothing of it.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_about_the_previous_residence_reaches_it_behind_the_move() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (earlier, later) = moved_among_near_misses(&mut lab).await;

    let recalled = lab.recall("Where did Priya live before?").await;
    let moved_at = recalled.rank(later).unwrap_or_else(|| {
        panic!(
            "the move is returned for the earlier residence: {:?}",
            recalled.ids()
        )
    });
    assert_eq!(
        recalled.rank(earlier),
        Some(moved_at + 1),
        "the replaced residence follows the move: {:?}",
        recalled.ids()
    );
    let replaced = recalled
        .frame
        .memories
        .iter()
        .find(|hit| hit.memory_id == earlier)
        .expect("the replaced residence is returned");
    assert_eq!(
        replaced.flags & STALE,
        STALE,
        "the replaced residence is marked as no longer holding"
    );
    lab.stop().await;
}

/// A question about where someone lives now never ranks the residence a
/// move replaced ahead of the move, and the memory of the move is not
/// marked stale.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_about_the_current_residence_puts_the_move_ahead_of_the_replaced_one() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (earlier, later) = moved_among_near_misses(&mut lab).await;

    let recalled = lab.recall("Where does Priya live now?").await;
    let moved_at = recalled.rank(later).unwrap_or_else(|| {
        panic!(
            "the move is returned for the current residence: {:?}",
            recalled.ids()
        )
    });
    assert!(
        recalled.rank(earlier).is_none_or(|rank| rank > moved_at),
        "the replaced residence never ranks ahead of the move: {:?}",
        recalled.ids()
    );
    let moved = recalled
        .frame
        .memories
        .iter()
        .find(|hit| hit.memory_id == later)
        .expect("the move is returned");
    assert_eq!(
        moved.flags & STALE,
        0,
        "the move holds the current residence"
    );
    lab.stop().await;
}

/// A question through a colleague reaches the memory that names the
/// colleague and where the colleague lives.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_through_a_colleague_recalls_the_colleagues_memory() {
    let mut lab = Lab::boot(Setup::default()).await;
    let mut ids = Vec::new();
    for (memory, composition) in fixtures::ladder() {
        ids.push(lab.write(&memory, &composition).await.settled().memory);
    }
    let recalled = lab.recall("Where does Priya's colleague live?").await;
    recalled.assert_within(ids[1], 3);
    assert_eq!(recalled.relevance(), RecallRelevanceWire::Matched);
    lab.stop().await;
}

/// A question about a person the space never mentions is not answered by
/// memories of other people.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_about_a_person_never_written_is_not_a_match() {
    let mut lab = Lab::boot(Setup::default()).await;
    for (memory, composition) in fixtures::ladder() {
        lab.write(&memory, &composition).await.settled();
    }
    let recalled = lab
        .recall("What instrument does Ingrid Solberg play?")
        .await;
    assert_no_match(&recalled);
    lab.stop().await;
}

/// A paraphrase of what a one-memory space answers, whose contrast questions
/// sit as close to its answered questions as those questions sit to each
/// other, is never no match: the evidence cannot separate it, so the recall
/// keeps the memory.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_paraphrase_in_a_one_memory_space_with_close_contrast_questions_keeps_the_memory() {
    let mut lab = Lab::boot(Setup::default()).await;
    let ids = write_each(&mut lab, &[joined()]).await;
    let recalled = lab.recall("Where does Priya Raman work?").await;
    assert_ne!(
        recalled.relevance(),
        RecallRelevanceWire::NoMatch,
        "a paraphrase is never refuted by a two-question sample: {:?}",
        recalled
            .frame
            .trace
            .as_ref()
            .map(|t| &t.diagnostics.relevance)
    );
    recalled.assert_within(ids[0], 1);
    lab.stop().await;
}

/// The same one-memory space answers no match, and no memory, to a question
/// on a subject it never mentions.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unrelated_question_in_a_one_memory_space_with_close_contrast_questions_is_no_match() {
    let mut lab = Lab::boot(Setup::default()).await;
    write_each(&mut lab, &[joined()]).await;
    assert_no_match(&lab.recall(UNRELATED).await);
    lab.stop().await;
}

/// In a space where every memory answers one question, a paraphrase of one
/// of them is never no match and ranks its memory first.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_paraphrase_in_a_space_of_one_question_per_memory_keeps_its_memory_first() {
    let mut lab = Lab::boot(Setup::default()).await;
    let ids = write_each(&mut lab, &one_question_each()).await;
    let recalled = lab.recall("Where does the boat to Lindholm leave?").await;
    assert_ne!(
        recalled.relevance(),
        RecallRelevanceWire::NoMatch,
        "a paraphrase is never refuted: {:?}",
        recalled
            .frame
            .trace
            .as_ref()
            .map(|t| &t.diagnostics.relevance)
    );
    recalled.assert_within(ids[3], 1);
    lab.stop().await;
}

/// In a space where every memory answers one question, an unrelated
/// question is no match.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unrelated_question_in_a_space_of_one_question_per_memory_is_no_match() {
    let mut lab = Lab::boot(Setup::default()).await;
    write_each(&mut lab, &one_question_each()).await;
    assert_no_match(&lab.recall(UNRELATED).await);
    lab.stop().await;
}
