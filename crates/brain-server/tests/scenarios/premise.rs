//! The premise check reads only what a question presupposes about stored
//! things — the entities it names, which of them holds what it asks, the
//! things beside them and the relation it asks — and says only what the
//! space's claims show about those.
//!
//! - Supported: the named person holds a claim linking them to the named
//!   thing, or a claim of the asked relation.
//! - Contradicted: another person holds exactly the possessed thing in
//!   several memories and the named one holds nothing of it.
//! - Not judged: a question whose words beyond its names place no stored
//!   thing or relation (snakes no memory mentions, a role "now", a child
//!   memory calls a firstborn) — the check never turns those words into a
//!   verdict.
//! - Supported, presupposed: a question in the speaker's own words naming
//!   things they visited ("my visit to the Museum of Modern Art and the
//!   Metropolitan Museum of Art") is supported when the answering memories
//!   hold every named thing.
//! - Guards: one claim about another person never contradicts a question;
//!   another thing's claims in a memory about the named person never do; a
//!   question naming no stored entity is not judged.

use brain_protocol::ops::memory::{PremiseStateWire, PremiseWire};

use crate::harness::{Composition, Fact, Kind, Lab, Memory, Recalled, Role, Setup};

const TURTLES: &str = "Nate has had his two turtles for three years now.";
const LAKE: &str = "Nate walks his turtles by the lake every morning.";
const FINISHED: &str = "Joanna finished her first screenplay last Friday.";
const FESTIVAL: &str = "Joanna plans to send her finished screenplay to a film festival.";
const REWRITE: &str = "Joanna plans to rewrite her finished screenplay over the summer.";
const SCI_FI: &str = "Nate's favorite movie is a sci-fi thriller about space.";
const ROLE_BEFORE: &str = "Earlier, Maria's role at the company was junior analyst.";
const PROMOTED: &str = "Maria was later promoted to engineering manager.";
const LIVED: &str = "Earlier, Diego was living in Lisbon.";
const MOVED: &str = "Diego has since moved to Porto.";
const YARA_BIRTH: &str = "Yara's firstborn arrived on the night the year turns over.";
const XENIA_BIRTH: &str = "Xenia's firstborn arrived on the longest day of the year.";
const ZANE_BIRTH: &str = "Zane's firstborn arrived on the first stroke of the new year.";
const MOMA_TOUR: &str =
    "I just got back from a guided tour at the Museum of Modern Art focused on cubism.";
const MET_EXHIBIT: &str =
    "I attended the Ancient Civilizations exhibit at the Metropolitan Museum of Art today.";

fn person(name: &str) -> Role {
    Role::named(name, Kind::Person)
}

fn thing(name: &str) -> Role {
    Role::named(name, Kind::Thing)
}

fn turtles() -> (Memory, Composition) {
    (
        Memory::new(TURTLES).said_on("2022-01-23"),
        Composition::new()
            .fact(
                Fact::new("Nate has had his two turtles", "have", "own an animal")
                    .subject(person("Nate"))
                    .object(thing("turtles")),
            )
            .name("Nate", Kind::Person)
            .question("How long has Nate had his turtles?", "three years")
            .contrast("What did Joanna write?"),
    )
}

fn lake() -> (Memory, Composition) {
    (
        Memory::new(LAKE).said_on("2022-01-24"),
        Composition::new()
            .fact(
                Fact::new(
                    "Nate walks his turtles by the lake",
                    "walk",
                    "take for a walk",
                )
                .subject(person("Nate"))
                .object(thing("turtles")),
            )
            .name("Nate", Kind::Person)
            .question("Where does Nate walk his turtles?", "by the lake")
            .contrast("What did Joanna write?"),
    )
}

fn finished() -> (Memory, Composition) {
    (
        Memory::new(FINISHED).said_on("2022-01-25"),
        Composition::new()
            .fact(
                Fact::new("Joanna finished her first screenplay", "finish", "complete")
                    .subject(person("Joanna"))
                    .object(thing("screenplay")),
            )
            .name("Joanna", Kind::Person)
            .question(
                "What did Joanna finish last Friday?",
                "her first screenplay",
            )
            .contrast("How long has Nate had his turtles?"),
    )
}

fn festival() -> (Memory, Composition) {
    (
        Memory::new(FESTIVAL).said_on("2022-01-26"),
        Composition::new()
            .fact(
                Fact::new(
                    "Joanna plans to send her finished screenplay to a film festival",
                    "plan",
                    "intend",
                )
                .subject(person("Joanna"))
                .object(thing("screenplay")),
            )
            .name("Joanna", Kind::Person)
            .question(
                "What are Joanna's plans for her screenplay?",
                "send it to a film festival",
            )
            .contrast("How long has Nate had his turtles?"),
    )
}

fn rewrite() -> (Memory, Composition) {
    (
        Memory::new(REWRITE).said_on("2022-01-28"),
        Composition::new()
            .fact(
                Fact::new(
                    "Joanna plans to rewrite her finished screenplay",
                    "plan",
                    "intend",
                )
                .subject(person("Joanna"))
                .object(thing("screenplay")),
            )
            .name("Joanna", Kind::Person)
            .question(
                "What will Joanna do with her finished screenplay?",
                "rewrite it over the summer",
            )
            .contrast("Where does Nate walk his turtles?"),
    )
}

fn sci_fi() -> (Memory, Composition) {
    (
        Memory::new(SCI_FI).said_on("2022-01-27"),
        Composition::new()
            .fact(
                Fact::new("Nate's favorite movie is a sci-fi thriller", "be", "equal")
                    .subject(person("Nate"))
                    .object(Role::literal("a sci-fi thriller")),
            )
            .name("Nate", Kind::Person)
            .question("What is Nate's favorite movie?", "a sci-fi thriller")
            .contrast("What did Joanna finish?"),
    )
}

/// A conversation space: Nate's turtles, Joanna's screenplay, Nate's movie.
async fn conversation() -> Lab {
    let mut lab = Lab::boot(Setup::default()).await;
    for (memory, composition) in [
        turtles(),
        lake(),
        finished(),
        festival(),
        rewrite(),
        sci_fi(),
    ] {
        lab.write(&memory, &composition).await.settled();
    }
    lab
}

/// One update family each: Maria's role, Diego's city.
async fn updates() -> Lab {
    let mut lab = Lab::boot(Setup::default()).await;
    let writes = [
        (
            Memory::new(ROLE_BEFORE).said_on("2022-03-01"),
            Composition::new()
                .fact(
                    Fact::new(
                        "Maria's role at the company was junior analyst",
                        "be",
                        "equal",
                    )
                    .subject(person("Maria"))
                    .object(Role::literal("junior analyst")),
                )
                .name("Maria", Kind::Person)
                .question("What was Maria's role?", "junior analyst")
                .contrast("Where does Diego live?"),
        ),
        (
            Memory::new(PROMOTED).said_on("2022-06-01"),
            Composition::new()
                .fact(
                    Fact::new(
                        "Maria was later promoted to engineering manager",
                        "promote to",
                        "raise to a higher position",
                    )
                    .subject(person("Maria"))
                    .object(Role::literal("engineering manager")),
                )
                .name("Maria", Kind::Person)
                .question("What was Maria promoted to?", "engineering manager")
                .contrast("Where does Diego live?"),
        ),
        (
            Memory::new(LIVED).said_on("2022-03-02"),
            Composition::new()
                .fact(
                    Fact::new("Diego was living in Lisbon", "live in", "reside in")
                        .subject(person("Diego"))
                        .object(Role::named("Lisbon", Kind::Place)),
                )
                .name("Diego", Kind::Person)
                .question("Where did Diego live?", "Lisbon")
                .contrast("What is Maria's role?"),
        ),
        (
            Memory::new(MOVED).said_on("2022-06-02"),
            Composition::new()
                .fact(
                    Fact::new("Diego has since moved to Porto", "move to", "relocate to")
                        .subject(person("Diego"))
                        .object(Role::named("Porto", Kind::Place)),
                )
                .name("Diego", Kind::Person)
                .question("Where did Diego move?", "Porto")
                .contrast("What is Maria's role?"),
        ),
    ];
    for (memory, composition) in writes {
        lab.write(&memory, &composition).await.settled();
    }
    lab
}

/// Three births, each told as a firstborn that arrived.
async fn births() -> Lab {
    let mut lab = Lab::boot(Setup::default()).await;
    for (text, parent, day) in [
        (YARA_BIRTH, "Yara", "2022-04-01"),
        (XENIA_BIRTH, "Xenia", "2022-04-02"),
        (ZANE_BIRTH, "Zane", "2022-04-03"),
    ] {
        let quote = text.trim_end_matches('.');
        let when = quote
            .split_once(" arrived ")
            .map_or(quote, |(_, when)| when);
        let composition = Composition::new()
            .fact(
                Fact::new(quote, "arrive", "be born")
                    .subject(thing("firstborn"))
                    .object(Role::literal(when)),
            )
            .name(parent, Kind::Person)
            .question(&format!("When did {parent}'s firstborn arrive?"), quote)
            .contrast("Where does Diego live?");
        lab.write(&Memory::new(text).said_on(day), &composition)
            .await
            .settled();
    }
    lab
}

/// The speaker, as a fact in their own words fills a role with them.
fn speaker(quote: &str) -> Role {
    Role::raw(serde_json::json!({"quote": quote, "ref": "speaker"}))
}

/// Two museum visits the speaker tells in their own words, a week apart.
async fn visits() -> Lab {
    let mut lab = Lab::boot(Setup::default()).await;
    let writes = [
        (
            Memory::new(MOMA_TOUR)
                .turn("Sam", "Ada")
                .said_on("2023-01-08"),
            Composition::new()
                .fact(
                    Fact::new(
                        "I just got back from a guided tour at the Museum of Modern Art",
                        "tour",
                        "visit with a guide",
                    )
                    .subject(speaker("I"))
                    .object(Role::named("Museum of Modern Art", Kind::Place)),
                )
                .name("Museum of Modern Art", Kind::Place)
                .question(
                    "Where did I take a guided tour?",
                    "the Museum of Modern Art",
                )
                .contrast("What did Joanna write?"),
        ),
        (
            Memory::new(MET_EXHIBIT)
                .turn("Sam", "Ada")
                .said_on("2023-01-15"),
            Composition::new()
                .fact(
                    Fact::new(
                        "I attended the Ancient Civilizations exhibit at the Metropolitan Museum of Art",
                        "attend",
                        "be present at",
                    )
                    .subject(speaker("I"))
                    .object(Role::named("Metropolitan Museum of Art", Kind::Place)),
                )
                .name("Metropolitan Museum of Art", Kind::Place)
                .question(
                    "Which exhibit did I attend?",
                    "the Ancient Civilizations exhibit",
                )
                .contrast("What did Joanna write?"),
        ),
    ];
    for (memory, composition) in writes {
        lab.write(&memory, &composition).await.settled();
    }
    lab
}

fn premise<'a>(recalled: &'a Recalled, cue: &str) -> &'a PremiseWire {
    recalled.premise().unwrap_or_else(|| {
        panic!(
            "{cue:?} names a stored person and is checked: {:?}",
            recalled.frame.trace.as_ref().map(|t| &t.diagnostics)
        )
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_linking_the_named_person_to_their_stored_thing_is_supported() {
    let mut lab = conversation().await;
    let nate = lab.entity("Nate").await.entity_id;
    for cue in [
        "How long has Nate had his turtles?",
        "How long has Nate had his first two turtles?",
    ] {
        let recalled = lab.recall(cue).await;
        let premise = premise(&recalled, cue);
        assert_eq!(
            premise.state,
            PremiseStateWire::Supported,
            "{cue:?} {premise:?}"
        );
        assert!(premise.asked.contains(&nate), "{cue:?} {premise:?}");
        assert!(premise.found.contains(&nate), "{cue:?} {premise:?}");
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_thing_memory_never_mentions_is_never_judged_supported() {
    let mut lab = conversation().await;
    let cue = "How long has Nate had his snakes?";
    let recalled = lab.recall(cue).await;
    assert_eq!(recalled.premise(), None, "{cue:?} places no stored thing");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_possessive_question_about_anothers_screenplay_is_contradicted_by_its_holder() {
    let mut lab = conversation().await;
    let nate = lab.entity("Nate").await.entity_id;
    let joanna = lab.entity("Joanna").await.entity_id;
    let cue = "What are Nate's plans for his finished screenplay?";
    let recalled = lab.recall(cue).await;
    let premise = premise(&recalled, cue);
    assert_eq!(premise.state, PremiseStateWire::Contradicted, "{premise:?}");
    assert_eq!(premise.asked.first(), Some(&nate), "{premise:?}");
    assert_eq!(premise.found, [joanna], "{premise:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_claim_about_another_person_does_not_contradict_a_question() {
    let mut lab = conversation().await;
    let cue = "What is Joanna's favorite movie?";
    let recalled = lab.recall(cue).await;
    if let Some(premise) = recalled.premise() {
        assert_ne!(premise.state, PremiseStateWire::Contradicted, "{premise:?}");
        assert_ne!(premise.state, PremiseStateWire::Supported, "{premise:?}");
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_naming_no_stored_entity_is_not_judged() {
    let mut lab = conversation().await;
    let recalled = lab.recall("How long has someone had the turtles?").await;
    assert_eq!(recalled.premise(), None);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_updated_value_asked_in_words_memory_never_uses_is_not_judged() {
    let mut lab = updates().await;
    for cue in [
        "What is Maria's role now?",
        "What was Maria's role before the promotion?",
    ] {
        let recalled = lab.recall(cue).await;
        assert_eq!(recalled.premise(), None, "{cue:?} places no stored thing");
    }
    let diego = lab.entity("Diego").await.entity_id;
    let cue = "Which city does Diego live in now?";
    let recalled = lab.recall(cue).await;
    let premise = premise(&recalled, cue);
    assert_eq!(premise.state, PremiseStateWire::Supported, "{premise:?}");
    assert_eq!(premise.found, [diego], "{premise:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_birth_told_of_the_named_parents_firstborn_never_contradicts_a_question_about_their_child(
) {
    let mut lab = births().await;
    let cue = "On what date was Yara's child born?";
    let recalled = lab.recall(cue).await;
    assert_eq!(recalled.premise(), None, "{cue:?} places no stored thing");
    let firstborn = lab.entity("firstborn").await.entity_id;
    let cue = "When did Zane's firstborn arrive?";
    let recalled = lab.recall(cue).await;
    let premise = premise(&recalled, cue);
    assert_eq!(premise.state, PremiseStateWire::Supported, "{premise:?}");
    assert_eq!(premise.found, [firstborn], "{premise:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_in_the_speakers_words_about_places_they_visited_is_supported() {
    let mut lab = visits().await;
    let moma = lab.entity("Museum of Modern Art").await.entity_id;
    let met = lab.entity("Metropolitan Museum of Art").await.entity_id;
    for cue in [
        "How many days passed between my visit to the Museum of Modern Art and the Ancient Civilizations exhibit at the Metropolitan Museum of Art?",
        "Which did I visit first, the Museum of Modern Art or the Metropolitan Museum of Art?",
    ] {
        let recalled = lab.recall(cue).await;
        let premise = premise(&recalled, cue);
        assert_eq!(
            premise.state,
            PremiseStateWire::Supported,
            "{cue:?} {premise:?}"
        );
        for museum in [moma, met] {
            assert!(premise.asked.contains(&museum), "{cue:?} {premise:?}");
            assert!(premise.found.contains(&museum), "{cue:?} {premise:?}");
        }
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_in_the_speakers_words_about_places_never_stored_is_never_supported() {
    let mut lab = visits().await;
    let cue = "How many days passed between my visit to the Louvre and the Prado?";
    let recalled = lab.recall(cue).await;
    assert_eq!(recalled.premise(), None, "{cue:?} names no stored place");
    lab.stop().await;
}
