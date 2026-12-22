//! The premise check reads every element a question presupposes against what
//! the space stores, and says only what that evidence shows.
//!
//! - Supported: the named person holds the fact the question asks about.
//! - A thing the question attributes to someone that memory never mentions
//!   (snakes, where memory only has turtles) leaves the premise without
//!   evidence, never supported.
//! - Contradicted: another person holds the asked facts in several memories
//!   and the named one holds none.
//! - Guards: one claim about another person never contradicts a question;
//!   a question naming no stored entity is not judged.

use brain_protocol::ops::memory::{PremiseStateWire, PremiseWire};

use crate::harness::{Composition, Fact, Kind, Lab, Memory, Recalled, Role, Setup};

const TURTLES: &str = "Nate has had his two turtles for three years now.";
const LAKE: &str = "Nate walks his turtles by the lake every morning.";
const FINISHED: &str = "Joanna finished her first screenplay last Friday.";
const FESTIVAL: &str = "Joanna plans to send her finished screenplay to a film festival.";
const REWRITE: &str = "Joanna plans to rewrite her finished screenplay over the summer.";
const SCI_FI: &str = "Nate's favorite movie is a sci-fi thriller about space.";

fn person(name: &str) -> Role {
    Role::named(name, Kind::Person)
}

fn turtles() -> (Memory, Composition) {
    (
        Memory::new(TURTLES).said_on("2022-01-23"),
        Composition::new()
            .fact(
                Fact::new("Nate has had his two turtles", "have", "own an animal")
                    .subject(person("Nate"))
                    .object(Role::literal("his two turtles")),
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
                .object(Role::literal("his turtles")),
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
                    .object(Role::literal("her first screenplay")),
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
                .object(Role::literal("her finished screenplay")),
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
                .object(Role::literal("her finished screenplay")),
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

fn premise<'a>(recalled: &'a Recalled, cue: &str) -> &'a PremiseWire {
    recalled.premise().unwrap_or_else(|| {
        panic!(
            "{cue:?} names a stored person and is checked: {:?}",
            recalled.frame.trace.as_ref().map(|t| &t.diagnostics)
        )
    })
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_whose_named_person_holds_the_asked_fact_is_supported() {
    let mut lab = conversation().await;
    let nate = lab.entity("Nate").await.entity_id;
    let cue = "How long has Nate had his turtles?";
    let recalled = lab.recall(cue).await;
    let premise = premise(&recalled, cue);
    assert_eq!(premise.state, PremiseStateWire::Supported, "{premise:?}");
    assert!(premise.asked.contains(&nate), "{premise:?}");
    assert!(premise.found.contains(&nate), "{premise:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_thing_memory_never_mentions_leaves_the_premise_without_evidence() {
    let mut lab = conversation().await;
    let nate = lab.entity("Nate").await.entity_id;
    let cue = "How long has Nate had his snakes?";
    let recalled = lab.recall(cue).await;
    let premise = premise(&recalled, cue);
    assert_eq!(premise.state, PremiseStateWire::NoEvidence, "{premise:?}");
    assert!(premise.asked.contains(&nate), "{premise:?}");
    assert!(premise.found.is_empty(), "{premise:?}");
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
    assert_eq!(premise.asked, [nate], "{premise:?}");
    assert_eq!(premise.found, [joanna], "{premise:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn one_claim_about_another_person_does_not_contradict_a_question() {
    let mut lab = conversation().await;
    let joanna = lab.entity("Joanna").await.entity_id;
    let cue = "What is Joanna's favorite movie?";
    let recalled = lab.recall(cue).await;
    let premise = premise(&recalled, cue);
    assert_ne!(premise.state, PremiseStateWire::Contradicted, "{premise:?}");
    assert_ne!(premise.state, PremiseStateWire::Supported, "{premise:?}");
    assert_eq!(premise.asked, [joanna], "{premise:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_naming_no_stored_entity_is_not_judged() {
    let mut lab = conversation().await;
    let recalled = lab.recall("How long has someone had the turtles?").await;
    assert_eq!(recalled.premise(), None);
    lab.stop().await;
}
