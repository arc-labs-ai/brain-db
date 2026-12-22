//! Stored holdings judge a possessive premise, and the one agent answering a
//! cue judges the person it names.
//!
//! - "What diet do Joanna's turtles have?" while Joanna only feeds the
//!   turtles and two memories mark them "my turtles" in Nate's turns →
//!   contradicted, found Nate.
//! - Joanna marking them hers as well, a rival holding only one memory
//!   cites, or no holding at all leave the verdict exactly as a space
//!   without holdings gives it.
//! - "What movie did Joanna watch?" answered only by Nate's watching in two
//!   memories that never place Joanna → contradicted, found Nate; Joanna as
//!   the one Nate invited to watch leaves it uncontradicted.

use brain_protocol::ops::memory::{PremiseStateWire, PremiseWire};

use crate::harness::{Composition, Fact, Kind, Lab, Memory, Recalled, Role, Setup};

const DIET_CUE: &str = "What diet do Joanna's turtles have?";
const MOVIE_CUE: &str = "What movie did Joanna watch?";

const FEEDS: &str = "Joanna feeds the turtles at the pond every morning.";
const LAKE: &str = "I took my turtles to the lake this morning.";
const GREENS: &str = "My turtles eat leafy greens and insects.";
const HER_FOOD: &str = "I bought new food for my turtles.";
const GREETING: &str = "Hi Nate, long time no see!";
const SCI_FI: &str = "I watched a movie on Friday, a sci-fi movie.";
const HORROR: &str = "I watched a movie on Sunday, a horror movie.";
const INVITED: &str = "I invited you to watch a movie on Sunday. I watched a horror movie.";

fn person(name: &str) -> Role {
    Role::named(name, Kind::Person)
}

fn speaker(quote: &str) -> Role {
    Role::raw(serde_json::json!({"quote": quote, "ref": "speaker"}))
}

/// The turtles as `quote` describes them, marked the speaker's by `my` when
/// `marked`.
fn turtles(quote: &str, my: &str, marked: bool) -> Role {
    let role = Role::resolved(quote, "turtles", Kind::Thing).class("turtle");
    if marked {
        role.held_by(my, "speaker", None)
    } else {
        role
    }
}

fn feeds() -> (Memory, Composition) {
    (
        Memory::new(FEEDS).said_on("2022-02-01"),
        Composition::new()
            .fact(
                Fact::new("Joanna feeds the turtles", "feed", "give food to")
                    .subject(person("Joanna"))
                    .object(Role::resolved("the turtles", "turtles", Kind::Thing).class("turtle")),
            )
            .name("Joanna", Kind::Person)
            .name("turtles", Kind::Thing)
            .question("Who feeds the turtles at the pond?", "Joanna")
            .contrast("Where does Diego live?"),
    )
}

/// Nate's turn taking the turtles to the lake.
fn lake(marked: bool) -> (Memory, Composition) {
    (
        Memory::new(LAKE)
            .turn("Nate", "Joanna")
            .said_on("2022-02-02"),
        Composition::new()
            .fact(
                Fact::new("I took my turtles to the lake", "take", "bring along")
                    .subject(speaker("I"))
                    .object(turtles("my turtles", "my", marked)),
            )
            .name("turtles", Kind::Thing)
            .question("Where did Nate take his turtles?", "to the lake")
            .contrast("Where does Diego live?"),
    )
}

/// Nate's turn on what the turtles eat.
fn greens(marked: bool) -> (Memory, Composition) {
    (
        Memory::new(GREENS)
            .turn("Nate", "Joanna")
            .said_on("2022-02-03"),
        Composition::new()
            .fact(
                Fact::new(
                    "My turtles eat leafy greens and insects",
                    "eat",
                    "consume as food",
                )
                .subject(turtles("My turtles", "My", marked))
                .object(Role::literal("leafy greens and insects")),
            )
            .name("turtles", Kind::Thing)
            .question("What do Nate's turtles eat?", "leafy greens and insects")
            .contrast("Where does Diego live?"),
    )
}

/// Joanna's turn buying food for the turtles.
fn her_food(marked: bool) -> (Memory, Composition) {
    (
        Memory::new(HER_FOOD)
            .turn("Joanna", "Nate")
            .said_on("2022-02-04"),
        Composition::new()
            .fact(
                Fact::new("I bought new food for my turtles", "buy", "purchase")
                    .subject(speaker("I"))
                    .object(Role::literal("new food"))
                    .role("beneficiary", turtles("my turtles", "my", marked)),
            )
            .name("turtles", Kind::Thing)
            .question("What did Joanna buy for her turtles?", "new food")
            .contrast("Where does Diego live?"),
    )
}

async fn space(writes: Vec<(Memory, Composition)>) -> Lab {
    let mut lab = Lab::boot(Setup::default()).await;
    for (memory, composition) in writes {
        lab.write(&memory, &composition).await.settled();
    }
    lab
}

fn premise<'a>(recalled: &'a Recalled, cue: &str) -> &'a PremiseWire {
    recalled
        .premise()
        .unwrap_or_else(|| panic!("{cue:?} is checked: {:?}", recalled.frame.trace))
}

/// The premise state `DIET_CUE` gets over `writes`.
async fn diet_verdict(writes: Vec<(Memory, Composition)>) -> Option<PremiseStateWire> {
    let mut lab = space(writes).await;
    let state = lab
        .recall(DIET_CUE)
        .await
        .premise()
        .map(|premise| premise.state);
    lab.stop().await;
    state
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_rival_holding_two_memories_cite_contradicts_a_possessor_who_only_feeds_the_turtles() {
    let mut lab = space(vec![feeds(), lake(true), greens(true)]).await;
    let nate = lab.entity("Nate").await.entity_id;
    let joanna = lab.entity("Joanna").await.entity_id;
    let recalled = lab.recall(DIET_CUE).await;
    let given = premise(&recalled, DIET_CUE);
    assert_eq!(given.state, PremiseStateWire::Contradicted, "{given:?}");
    assert!(given.asked.contains(&joanna), "{given:?}");
    assert_eq!(given.found, [nate], "{given:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn without_stored_holdings_the_possessive_verdict_is_unchanged() {
    let unmarked = diet_verdict(vec![feeds(), lake(false), greens(false)]).await;
    assert_eq!(
        unmarked,
        Some(PremiseStateWire::Supported),
        "feeding and taking the turtles tell no owner from admirer"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_rival_holding_one_memory_cites_leaves_the_verdict_as_without_holdings() {
    let unmarked = diet_verdict(vec![feeds(), lake(false), greens(false)]).await;
    let once = diet_verdict(vec![feeds(), lake(true), greens(false)]).await;
    assert_eq!(once, unmarked);
    assert_ne!(once, Some(PremiseStateWire::Contradicted));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_possessor_who_also_holds_the_turtles_is_never_contradicted_by_a_rival_holding() {
    let unmarked = diet_verdict(vec![feeds(), lake(false), greens(false), her_food(false)]).await;
    let both = diet_verdict(vec![feeds(), lake(true), greens(true), her_food(true)]).await;
    assert_eq!(both, unmarked);
    assert_ne!(both, Some(PremiseStateWire::Contradicted));
}

/// Nate's turn to Joanna telling he watched `movie`, quoted `quote`, on
/// `day`.
fn watched(text: &str, quote: &str, movie: &str, day: &'static str) -> (Memory, Composition) {
    (
        Memory::new(text).turn("Nate", "Joanna").said_on(day),
        Composition::new()
            .fact(
                Fact::new(quote, "watch", "look at a film")
                    .subject(speaker("I"))
                    .object(Role::literal(movie)),
            )
            .question("What movie did Nate watch?", movie)
            .contrast("What did Joanna finish?"),
    )
}

/// Nate's turn inviting Joanna, the addressee, to watch a movie with him.
fn invited() -> (Memory, Composition) {
    (
        Memory::new(INVITED)
            .turn("Nate", "Joanna")
            .said_on("2022-02-06"),
        Composition::new()
            .fact(
                Fact::new(
                    "I invited you to watch a movie",
                    "invite",
                    "ask to come along",
                )
                .subject(speaker("I"))
                .object(Role::raw(
                    serde_json::json!({"quote": "you", "ref": "addressee"}),
                )),
            )
            .fact(
                Fact::new("I watched a horror movie", "watch", "look at a film")
                    .subject(speaker("I"))
                    .object(Role::literal("a horror movie")),
            )
            .question("What movie did Nate watch?", "a horror movie")
            .contrast("What did Joanna finish?"),
    )
}

/// Joanna's greeting to Nate: a speech act that states no claim.
fn greeting() -> (Memory, Composition) {
    (
        Memory::new(GREETING)
            .turn("Joanna", "Nate")
            .said_on("2022-02-01"),
        Composition::new().contrast("What movie did Nate watch?"),
    )
}

/// Joanna greeting Nate, Nate's turn telling the sci-fi movie he watched,
/// then `second`. A first name tells little about a movie question, as a
/// sentence embedder reads it: the two names share one meaning.
async fn movies(second: (Memory, Composition)) -> Lab {
    let mut lab = Lab::boot(Setup::default().synonyms(&[("nate", 1), ("joanna", 1)])).await;
    for (memory, composition) in [
        greeting(),
        watched(SCI_FI, "I watched a movie", "a sci-fi movie", "2022-02-05"),
        second,
    ] {
        lab.write(&memory, &composition).await.settled();
    }
    lab
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn another_person_alone_answering_what_the_named_person_watched_contradicts_it() {
    let mut lab = movies(watched(
        HORROR,
        "I watched a movie",
        "a horror movie",
        "2022-02-06",
    ))
    .await;
    let nate = lab.entity("Nate").await.entity_id;
    let joanna = lab.entity("Joanna").await.entity_id;
    let recalled = lab.recall(MOVIE_CUE).await;
    let given = premise(&recalled, MOVIE_CUE);
    assert_eq!(given.state, PremiseStateWire::Contradicted, "{given:?}");
    assert!(given.asked.contains(&joanna), "{given:?}");
    assert_eq!(given.found, [nate], "{given:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_named_person_invited_to_watch_is_never_contradicted_by_the_one_who_invited_them() {
    let mut lab = movies(invited()).await;
    let recalled = lab.recall(MOVIE_CUE).await;
    if let Some(premise) = recalled.premise() {
        assert_ne!(premise.state, PremiseStateWire::Contradicted, "{premise:?}");
    }
    lab.stop().await;
}
