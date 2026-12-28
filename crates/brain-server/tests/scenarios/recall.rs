//! Recall answers honestly at every space size and state.
//!
//! - Relevance: a question a memory answers is a match, and a question
//!   nothing in the space answers is no match with no memories, in a space
//!   of one memory, a few, and many.
//! - Statements: a paraphrase a memory's statements answer is a match
//!   however many questions the composer proposed for it, judged on cosines a
//!   real model measured; an unrelated question or one about another person
//!   never is.
//! - Degradation: a recall without an admitted query vector says it read
//!   without the semantic lane, and no semantic lane ranks.
//! - Record time: a recall as of an earlier moment returns what was recorded
//!   by then and nothing recorded after.
//! - Current state, history and multi-hop: the newest residence ranks first
//!   for a question about where someone lives now, the residence a move
//!   replaced follows the move for a question about where they lived
//!   before, and a question through a colleague reaches the colleague's
//!   memory.
//! - Restatement: in a space whose similarity calibration relates the pair, a
//!   memory one speaker restated at the same time with the same claims takes
//!   one slot of a page, and the freed slot goes to the
//!   next distinct memory; the same words with another value, or said on
//!   another day, are two memories on the page.
//! - Reserved place: an answer whose words only its answered question
//!   shares with the cue keeps a place on the page when the answered-question
//!   lane ranks it first, however many memories the broad lanes rank above it.

use brain_core::similarity_calibration::SAMPLE;
use brain_protocol::ops::memory::{RecallRelevanceWire, RecallTraceLane};
use brain_protocol::{LifecycleStage, RecallDegradedWire};

use serde_json::json;

use crate::fixtures;
use crate::harness::reads::recall_request;
use crate::harness::{
    Composition, Fact, Kind, Lab, Memory, Recalled, Reply, Role, Setup, Time, Values, SPACE,
};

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

/// Panics if the recall matches. It answers no match unless a hit is judged
/// on the space's statement scale: a few memories with one or two answered
/// questions each sample answering statement pairs that may lie among the
/// pairs that do not answer, so that scale need not refute a cue the other
/// scales refute, and then the recall keeps its hits unjudged.
fn assert_never_matched(recalled: &Recalled) {
    let judged_on_statements = recalled
        .frame
        .trace
        .as_ref()
        .and_then(|trace| trace.diagnostics.relevance.as_ref())
        .is_some_and(|relevance| {
            relevance.statement_scale.is_some()
                && relevance
                    .hits
                    .iter()
                    .any(|hit| hit.statement_cosine.is_some())
        });
    if judged_on_statements {
        assert_ne!(
            recalled.relevance(),
            RecallRelevanceWire::Matched,
            "nothing in the space answers the cue: {}",
            relevance_of(recalled)
        );
    } else {
        assert_no_match(recalled);
    }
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

/// A space of a few memories never matches an unrelated question.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unrelated_question_in_a_few_memory_space_is_never_a_match() {
    let mut lab = Lab::boot(Setup::default()).await;
    write_each(&mut lab, &[recital(), orchard(), library(), ferry()]).await;
    assert_never_matched(&lab.recall(UNRELATED).await);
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

/// A cold cue still answers from terms and facts during a provider outage.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_recall_provider_outage_marks_the_missing_semantic_lane() {
    let mut lab = Lab::boot(Setup::default()).await;
    let ids = write_each(&mut lab, &[recital(), orchard(), ferry()]).await;
    lab.embedder.set_failing(true);
    let embed_calls = lab.embedder.calls();
    let recalled = lab.recall("Jonas Berg bees").await;
    assert_eq!(
        recalled.degraded(),
        Some(RecallDegradedWire::SemanticUnavailable)
    );
    recalled.assert_within(ids[1], 1);
    assert_eq!(lab.embedder.calls(), embed_calls);
    lab.stop().await;
}

/// The deterministic fixture supplies a vector in process.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_recall_provider_fixture_vector_ranks_without_dispatch() {
    let mut lab = Lab::boot(Setup::default()).await;
    let ids = write_each(&mut lab, &[recital(), orchard(), ferry()]).await;
    let embed_calls = lab.embedder.calls();
    let recalled = lab.recall("Jonas Berg bees").await;
    let embed = &recalled.frame.trace.as_ref().unwrap().embed;
    assert!(!embed.semantic_unavailable);
    assert!(!embed.query_hedge_fired);
    assert_eq!(recalled.degraded(), None);
    assert!(recalled.lane_ranked(RecallTraceLane::Semantic, ids[1]));
    assert_eq!(lab.embedder.calls(), embed_calls);
    lab.stop().await;
}

/// An explicit checked request has the same local cue boundary as discovery.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn local_recall_provider_checked_request_keeps_the_cold_cue_local() {
    let mut lab = Lab::boot(Setup::default()).await;
    let ids = write_each(&mut lab, &[recital(), orchard(), ferry()]).await;
    lab.embedder.set_failing(true);
    let embed_calls = lab.embedder.calls();
    let mut request = recall_request(SPACE, "Jonas Berg bees");
    request.want = Some(brain_protocol::WantWire::Checked);
    let recalled = lab.recall_with(request).await;
    assert_eq!(
        recalled.degraded(),
        Some(RecallDegradedWire::SemanticUnavailable)
    );
    recalled.assert_within(ids[1], 1);
    assert_eq!(lab.embedder.calls(), embed_calls);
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

/// The same one-memory space never matches a question on a subject it never
/// mentions.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unrelated_question_in_a_one_memory_space_with_close_contrast_questions_is_never_a_match(
) {
    let mut lab = Lab::boot(Setup::default()).await;
    write_each(&mut lab, &[joined()]).await;
    assert_never_matched(&lab.recall(UNRELATED).await);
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
/// question is never a match.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unrelated_question_in_a_space_of_one_question_per_memory_is_never_a_match() {
    let mut lab = Lab::boot(Setup::default()).await;
    write_each(&mut lab, &one_question_each()).await;
    assert_never_matched(&lab.recall(UNRELATED).await);
    lab.stop().await;
}

/// Writes [`SAMPLE`] memories on no topic any restatement cue asks about.
///
/// A pair is restated only when the space's similarity calibration relates
/// its link, and the calibration decides nothing until it has measured
/// [`SAMPLE`] arbitrary pairs; a space of `n` memories holds `n(n-1)/2`
/// pairs, so these memories fill it before a pair is written. Once it is
/// full a write measures one arbitrary pair, so the later memory of a pair
/// measures its partner with probability `1 / n` and that score enters the
/// sample with probability `SAMPLE / observed`: about one run in a hundred
/// here, when the pair's own score is the bar and is not related.
async fn calibrated(lab: &mut Lab) {
    let unrelated: Vec<_> = (0..SAMPLE)
        .map(|entry| {
            (
                Memory::new(format!("Ledger entry L{entry} was archived.")),
                Composition::new(),
            )
        })
        .collect();
    for written in lab.write_all(&unrelated).await {
        written.settled();
    }
}

/// Writes `pair` in order and answers both ids, once the space's
/// calibration related them: the later is linked to the earlier as similar.
async fn write_related_pair(lab: &mut Lab, pair: [(Memory, Composition); 2]) -> Vec<u128> {
    let [earlier, later] = pair;
    let earlier = lab.write(&earlier.0, &earlier.1).await.settled();
    let later = lab.write(&later.0, &later.1).await.settled();
    assert!(
        later.completed_count(LifecycleStage::AutoEdges) > 0,
        "the calibrated space relates the pair: {:?}",
        later.events
    );
    vec![earlier.memory, later.memory]
}

const CRATE_TEN: &str = "Crate 10 sits on shelf E in the cold store.";
const CRATE_TEN_AGAIN: &str = "Crate 10 sits on shelf E in the cold store!";

/// Crate 10 on shelf E, stated in `text`, said on `day`.
fn crate_ten(text: &str, day: &'static str) -> (Memory, Composition) {
    (
        Memory::new(text).said_on(day),
        Composition::new()
            .fact(
                Fact::new("Crate 10 sits on shelf E", "sit on", "be placed on")
                    .subject(Role::named("Crate 10", Kind::Thing))
                    .object(Role::literal("shelf E")),
            )
            .name("Crate 10", Kind::Thing)
            .question("Which shelf holds crate 10?", "shelf E"),
    )
}

/// The Lisbon office's marketing budget of `amount` euros, in a sentence long
/// enough that the two amounts' texts embed closer than any arbitrary pair.
fn budget(amount: &str, day: &'static str) -> (Memory, Composition) {
    let text = format!(
        "The quarterly marketing budget of the Lisbon harbour office, covering print flyers, \
         radio spots, trade fair booths, sponsored newsletters, podcast adverts, billboard \
         rentals, street banners, team travel, studio photography, translation fees, \
         conference tickets and customer gifts, is {amount} euros."
    );
    let value = format!("{amount} euros");
    let quote = "The quarterly marketing budget of the Lisbon harbour office";
    (
        Memory::new(&text).said_on(day),
        Composition::new()
            .fact(
                Fact::new(quote, "have", "hold a value of a property")
                    .subject(Role::named("Lisbon harbour office", Kind::Organization))
                    .object(Role::literal(&value))
                    .property("quarterly marketing budget", Values::One),
            )
            .name("Lisbon harbour office", Kind::Organization)
            .question(
                "What is the marketing budget of the Lisbon harbour office?",
                &value,
            ),
    )
}

/// Two memories one speaker said on one day with the same claim take one
/// slot of a ten-hit page, and the other crates, which do not answer, never
/// pad the page.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restated_memory_takes_one_slot_and_other_crates_never_pad_the_page() {
    let mut lab = Lab::boot(Setup::default()).await;
    calibrated(&mut lab).await;
    let distinct = write_each(&mut lab, &crates(9)).await;
    let pair = write_related_pair(
        &mut lab,
        [
            crate_ten(CRATE_TEN, "2026-03-14"),
            crate_ten(CRATE_TEN_AGAIN, "2026-03-14"),
        ],
    )
    .await;
    let recalled = lab.recall("Which shelf holds crate 10?").await;
    let ids = recalled.ids();
    assert_eq!(
        pair.iter().filter(|id| ids.contains(id)).count(),
        1,
        "one of the restated pair is on the page: {ids:?}"
    );
    for id in &distinct {
        assert!(
            !ids.contains(id),
            "crate {id}, which does not answer, is not on the page: {ids:?}"
        );
    }
    assert_eq!(ids.len(), 1, "{ids:?}");
    lab.stop().await;
}

/// The same words with another value are a changed fact, not a restatement:
/// both memories are on the page.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_same_words_with_another_value_keep_both_memories() {
    let mut lab = Lab::boot(Setup::default()).await;
    calibrated(&mut lab).await;
    let pair = [budget("500", "2026-03-14"), budget("600", "2026-03-14")];
    let ids = write_related_pair(&mut lab, pair).await;
    let recalled = lab
        .recall("What is the marketing budget of the Lisbon harbour office?")
        .await;
    for id in &ids {
        assert!(
            recalled.ids().contains(id),
            "{id} is on the page: {:?}",
            recalled.ids()
        );
    }
    lab.stop().await;
}

/// The same claim said on two days is two pieces of evidence: both
/// memories are on the page.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_same_claim_said_on_two_days_keeps_both_memories() {
    let mut lab = Lab::boot(Setup::default()).await;
    calibrated(&mut lab).await;
    let ids = write_related_pair(
        &mut lab,
        [
            crate_ten(CRATE_TEN, "2026-03-14"),
            crate_ten(CRATE_TEN_AGAIN, "2026-04-02"),
        ],
    )
    .await;
    let recalled = lab.recall("Which shelf holds crate 10?").await;
    for id in &ids {
        assert!(
            recalled.ids().contains(id),
            "{id} is on the page: {:?}",
            recalled.ids()
        );
    }
    lab.stop().await;
}

/// The live paraphrase of what Priya Raman's memory answers, and two cues it
/// does not answer, all in [`crate::harness::measured::MEASURED`].
const WORK: &str = "Where does Priya Raman work?";
const MARS: &str = "What colour is the sky on Mars?";
const ARJUN: &str = "Where does Arjun Mehta work?";

const JOINED_QUESTIONS: [(&str, &str); 3] = [
    (
        "When did Priya Raman join Halcyon Robotics?",
        "14 March 2026",
    ),
    (
        "What role did Priya Raman take at Halcyon Robotics?",
        "head of research",
    ),
    (
        "Who is the head of research at Halcyon Robotics?",
        "Priya Raman",
    ),
];

/// Priya Raman's memory as the live composer stated it, two statements
/// (joined Halcyon Robotics; role head of research), with the first
/// `questions` of its answered questions and two contrast questions about the
/// same person and organisation.
fn joined_measured(questions: usize) -> (Memory, Composition) {
    let priya = || Role::named("Priya Raman", Kind::Person);
    let mut composition = Composition::new()
        .fact(
            Fact::new(
                "Priya Raman joined Halcyon Robotics",
                "join",
                "become a member of",
            )
            .subject(priya())
            .object(Role::named("Halcyon Robotics", Kind::Organization)),
        )
        .fact(
            Fact::new(
                "joined Halcyon Robotics as its head of research",
                "role",
                "the position someone holds",
            )
            .subject(priya())
            .object(Role::literal("head of research")),
        )
        .name("Priya Raman", Kind::Person)
        .name("Halcyon Robotics", Kind::Organization);
    for (question, answer) in &JOINED_QUESTIONS[..questions] {
        composition = composition.question(question, answer);
    }
    let composition = composition
        .contrast("When did Priya Raman leave Halcyon Robotics?")
        .contrast("What role did Priya Raman take at Vireo Labs?");
    (Memory::new(JOINED), composition)
}

const GARDEN: &str =
    "The community garden on Elm Street harvested forty kilos of tomatoes this summer.";

/// A memory on another subject, with three answered questions.
fn garden_measured() -> (Memory, Composition) {
    let garden = || Role::named("community garden", Kind::Place);
    (
        Memory::new(GARDEN),
        Composition::new()
            .fact(
                Fact::new(
                    "The community garden on Elm Street harvested forty kilos of tomatoes",
                    "harvest",
                    "gather a crop",
                )
                .subject(garden())
                .object(Role::literal("forty kilos of tomatoes")),
            )
            .fact(
                Fact::new(
                    "The community garden on Elm Street",
                    "location",
                    "where something is",
                )
                .subject(garden())
                .object(Role::named("Elm Street", Kind::Place)),
            )
            .name("community garden", Kind::Place)
            .name("Elm Street", Kind::Place)
            .question(
                "How many kilos of tomatoes did the Elm Street garden harvest?",
                "forty kilos of tomatoes",
            )
            .question(
                "What did the community garden on Elm Street harvest this summer?",
                "tomatoes",
            )
            .question("Where is the community garden?", "on Elm Street")
            .contrast("Who runs the community garden?")
            .contrast("What other vegetables grow in the garden?"),
    )
}

/// The judged relevance of a recall, for assertion messages.
fn relevance_of(recalled: &Recalled) -> String {
    format!(
        "{:?}",
        recalled
            .frame
            .trace
            .as_ref()
            .map(|t| &t.diagnostics.relevance)
    )
}

/// The statement evidence the recall's trace holds for `memory`: its cosine
/// and its confidence.
fn statement_evidence(recalled: &Recalled, memory: u128) -> (Option<f32>, Option<f32>) {
    recalled
        .frame
        .trace
        .as_ref()
        .and_then(|trace| trace.diagnostics.relevance.as_ref())
        .and_then(|relevance| relevance.hits.iter().find(|hit| hit.memory_id == memory))
        .map_or((None, None), |hit| (hit.statement_cosine, hit.statement))
}

/// Panics unless every text of `memory`'s statements and questions was
/// embedded with its measured vector, so the verdict rests on the model's
/// geometry.
fn assert_measured(lab: &Lab, texts: &[&str]) {
    let measured = lab.embedder.measured_texts();
    let missing: Vec<&&str> = texts
        .iter()
        .filter(|text| !measured.contains(**text))
        .collect();
    assert!(
        missing.is_empty(),
        "embedded without their measured vectors: {missing:?}"
    );
}

const JOINED_STATEMENTS: [&str; 2] = [
    "Priya Raman join Halcyon Robotics",
    "Priya Raman role head of research",
];

/// The live rung: one memory whose composer proposed two questions, so its
/// questions measure a single answering pair that sits above the paraphrase.
/// Its statements answer the paraphrase, and the recall is a match.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_paraphrase_of_a_two_question_memory_matches_on_its_statements() {
    let mut lab = Lab::boot(Setup::default().measured()).await;
    let ids = write_each(&mut lab, &[joined_measured(2)]).await;
    let recalled = lab.recall(WORK).await;
    assert_measured(&lab, &JOINED_STATEMENTS);
    assert_measured(
        &lab,
        &[JOINED, WORK, JOINED_QUESTIONS[0].0, JOINED_QUESTIONS[1].0],
    );
    assert_matched(&recalled, ids[0]);
    let (cosine, confidence) = statement_evidence(&recalled, ids[0]);
    assert!(
        cosine.is_some_and(|cosine| (cosine - 0.748).abs() < 0.01),
        "the cue's closest statement is the measured one: {}",
        relevance_of(&recalled)
    );
    assert!(
        confidence.is_some_and(|confidence| confidence >= 0.5),
        "the statement evidence clears the hit: {}",
        relevance_of(&recalled)
    );
    lab.stop().await;
}

/// Whether the composer proposed one question, three, or two of which one
/// names an answer the memory does not hold beside malformed contrast
/// entries, the paraphrase its statements answer is a match.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_paraphrase_its_statements_answer_matches_whatever_questions_the_composer_proposed() {
    for questions in [1, 3] {
        let mut lab = Lab::boot(Setup::default().measured()).await;
        let ids = write_each(&mut lab, &[joined_measured(questions)]).await;
        let recalled = lab.recall(WORK).await;
        assert_measured(&lab, &JOINED_STATEMENTS);
        assert_eq!(
            recalled.relevance(),
            RecallRelevanceWire::Matched,
            "{questions} questions: {}",
            relevance_of(&recalled)
        );
        recalled.assert_within(ids[0], 1);
        lab.stop().await;
    }

    let mut lab = Lab::boot(Setup::default().measured()).await;
    let (memory, composition) = joined_measured(1);
    let mut document = composition.document();
    document["questions"]
        .as_array_mut()
        .expect("questions")
        .push(json!({"question": JOINED_QUESTIONS[1].0, "answer": "chief of staff"}));
    document["contrast_questions"]
        .as_array_mut()
        .expect("contrast questions")
        .extend([json!(7), json!(null)]);
    let id = lab
        .write_reply(&memory, Reply::Document(document))
        .await
        .settled()
        .memory;
    let recalled = lab.recall(WORK).await;
    assert_eq!(
        recalled.relevance(),
        RecallRelevanceWire::Matched,
        "malformed: {}",
        relevance_of(&recalled)
    );
    recalled.assert_within(id, 1);
    lab.stop().await;
}

/// A memory whose composer proposed no question is judged on the pairs the
/// space's other memories measured: its statements answer the paraphrase.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_memory_without_questions_matches_on_the_pairs_other_memories_measured() {
    let mut lab = Lab::boot(Setup::default().measured()).await;
    let ids = write_each(&mut lab, &[joined_measured(0), garden_measured()]).await;
    let recalled = lab.recall(WORK).await;
    assert_measured(
        &lab,
        &[
            "community garden harvest forty kilos of tomatoes",
            "community garden location Elm Street",
        ],
    );
    assert_matched(&recalled, ids[0]);
    lab.stop().await;
}

/// A space of one memory with no answered question measures no population
/// on any scale: a paraphrase keeps the memory, unjudged.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_one_memory_space_without_questions_keeps_a_paraphrase_unjudged() {
    let mut lab = Lab::boot(Setup::default().measured()).await;
    let ids = write_each(&mut lab, &[joined_measured(0)]).await;
    let recalled = lab.recall(WORK).await;
    assert_eq!(
        recalled.relevance(),
        RecallRelevanceWire::Unjudged,
        "{}",
        relevance_of(&recalled)
    );
    recalled.assert_within(ids[0], 1);
    lab.stop().await;
}

/// In the same one-memory space, a question on a subject the memory never
/// mentions is no match, and one about another person is never a match.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unrelated_question_or_one_about_another_person_never_matches_the_memory() {
    for questions in [1, 2, 3] {
        let mut lab = Lab::boot(Setup::default().measured()).await;
        write_each(&mut lab, &[joined_measured(questions)]).await;
        let unrelated = lab.recall(MARS).await;
        assert_eq!(
            unrelated.relevance(),
            RecallRelevanceWire::NoMatch,
            "{questions} questions: {}",
            relevance_of(&unrelated)
        );
        assert!(unrelated.ids().is_empty(), "{:?}", unrelated.ids());
        let other_person = lab.recall(ARJUN).await;
        assert_ne!(
            other_person.relevance(),
            RecallRelevanceWire::Matched,
            "{questions} questions: {}",
            relevance_of(&other_person)
        );
        lab.stop().await;
    }
}

const GENRE_CUE: &str = "What genre is Jivara's first manuscript?";
const GENRE_ANSWER: &str = "It's a blend of farce and mystery!";
const DRAFTS: [(&str, &str, &str); 4] = [
    (
        "Jivara finished her first manuscript draft on Friday.",
        "finished her first manuscript draft",
        "When did Jivara finish the draft?",
    ),
    (
        "Jivara printed her first manuscript at the library.",
        "printed her first manuscript",
        "Where did Jivara print the pages?",
    ),
    (
        "Jivara mailed her first manuscript to a festival.",
        "mailed her first manuscript",
        "Which festival got the mailed pages?",
    ),
    (
        "Jivara rewrote the opening scene of her first manuscript.",
        "rewrote the opening scene of her first manuscript",
        "Which scene was rewritten?",
    ),
];

/// A memory naming Jivara's first manuscript in the cue's own words, which
/// every broad lane ranks above the elliptical answer.
fn draft((text, quote, question): (&str, &str, &str)) -> (Memory, Composition) {
    (
        Memory::new(text),
        Composition::new()
            .fact(
                Fact::new(&format!("Jivara {quote}"), "work on", "work on a piece")
                    .subject(Role::named("Jivara", Kind::Person))
                    .object(Role::literal("her first manuscript")),
            )
            .name("Jivara", Kind::Person)
            .question(question, "Jivara")
            .contrast("Which train goes to the airport?"),
    )
}

/// An answer that holds none of the cue's words: only its answered question
/// says what it answers.
fn genre() -> (Memory, Composition) {
    (
        Memory::new(GENRE_ANSWER),
        Composition::new()
            .question(GENRE_CUE, "a blend of farce and mystery")
            .question("Which genres does the manuscript mix?", "farce and mystery")
            .contrast("How many players are on a rugby team?"),
    )
}

/// Four memories name the cue's words and the answer names none of them, so
/// rank fusion puts the answer below a page of two. The answered-question
/// lane's score sets it apart from the lane's other candidates, so the shape
/// admits it and it is on the page; the page never grows past what the
/// shape admits.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_answer_only_the_answered_question_lane_ranks_is_admitted_to_the_page() {
    const PAGE: u32 = 2;
    let mut lab = Lab::boot(Setup::default()).await;
    let mut steps: Vec<_> = DRAFTS.into_iter().map(draft).collect();
    steps.push(genre());
    let ids = write_each(&mut lab, &steps).await;
    let answer = ids[DRAFTS.len()];

    let mut request = recall_request(SPACE, GENRE_CUE);
    request.max_results = PAGE;
    let recalled = lab.recall_with(request).await;

    assert!(
        recalled.lane_ranked(RecallTraceLane::Hype, answer),
        "the answered-question lane ranks the answer: {:?}",
        recalled.lanes_of(answer)
    );
    assert!(
        recalled.ids().len() <= PAGE as usize,
        "{:?}",
        recalled.ids()
    );
    recalled.assert_within(answer, PAGE as usize);
    lab.stop().await;
}
