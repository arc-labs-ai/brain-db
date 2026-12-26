//! The premise check reads only what a question presupposes about stored
//! things — the entities it names, which of them holds what it asks, the
//! things beside them and the relation it asks — and says only what the
//! space's claims show about those.
//!
//! - Supported: the named person holds a claim linking them to the named
//!   thing, or a claim of the asked relation.
//! - Unknown, never contradicted: another holds the possessed thing and the
//!   named one holds nothing of it; the other holder is found.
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
//! - Contested: the speaker never baked sourdough bread and made one, said
//!   the same day, or a named person works and no longer works somewhere, on
//!   one day: the premise is contested and every memory holding either side
//!   carries the `CONTESTED` hit flag. Said months apart, the later claim
//!   ends the earlier one: nothing is contested and the ended memory is
//!   stale.
//! - Intent: trying to integrate a payment gateway is no evidence it was
//!   integrated, and never contests "I never integrated it". Something only
//!   wished for ("I want improvements based on feedback") leaves a question
//!   about the improvements made without evidence.
//! - Possession: a possessive question ("What does Lena's portable
//!   ultrasound need?", "When does Globex's Riverside warehouse open?") is
//!   unknown when another of the possessor's kind keeps the thing as a
//!   property value and the possessor holds no claim about it, found the
//!   keeper: a many-valued holding excludes nobody. Loving and feeding
//!   turtles another person has, neither kept as a property, leaves both
//!   people's questions supported; two people each keeping a dog are each
//!   supported.

use brain_protocol::ops::memory::recall_hit_flags::{CONTESTED, STALE};
use brain_protocol::ops::memory::{PremiseStateWire, PremiseUnknownWire, PremiseWire};

use crate::harness::{Composition, Fact, Kind, Lab, Memory, Recalled, Role, Setup, Time, Values};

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
    let recalled = lab.recall("How long has someone had the iguanas?").await;
    assert_eq!(recalled.premise(), None);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_placing_only_a_held_thing_is_judged_by_whoever_holds_it() {
    let mut lab = conversation().await;
    let turtles = lab.entity("turtles").await.entity_id;
    let cue = "How long has someone had the turtles?";
    let recalled = lab.recall(cue).await;
    let premise = premise(&recalled, cue);
    assert_eq!(premise.state, PremiseStateWire::Supported, "{premise:?}");
    assert_eq!(premise.found, [turtles], "{premise:?}");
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

const NEVER_BAKED: &str = "I have never baked sourdough bread.";
const MADE_BREAD: &str = "I made a sourdough bread for the party.";
const BREAD: &str = "sourdough bread";

/// The speaker's account of a sourdough bread: never baked, then made, each
/// said on its day and dated by it.
async fn bread(never_on: &'static str, made_on: &'static str) -> (Lab, u128, u128) {
    let mut lab = Lab::boot(Setup::default()).await;
    let never = lab
        .write(
            &Memory::new(NEVER_BAKED)
                .turn("Sam", "Ada")
                .said_on(never_on),
            &Composition::new()
                .fact(
                    Fact::new(
                        "I have never baked sourdough bread",
                        "bake",
                        "cook in an oven",
                    )
                    .subject(speaker("I"))
                    .object(thing(BREAD))
                    .at(Time::as_of(never_on))
                    .negative(),
                )
                .name(BREAD, Kind::Thing)
                .question("What have I never baked?", "sourdough bread")
                .contrast("Where does Nate walk his turtles?"),
        )
        .await
        .settled()
        .memory;
    let made = lab
        .write(
            &Memory::new(MADE_BREAD).turn("Sam", "Ada").said_on(made_on),
            &Composition::new()
                .fact(
                    Fact::new("I made a sourdough bread for the party", "make", "create")
                        .subject(speaker("I"))
                        .object(thing(BREAD))
                        .at(Time::as_of(made_on)),
                )
                .name(BREAD, Kind::Thing)
                .question("What did I make for the party?", "a sourdough bread")
                .contrast("Where does Nate walk his turtles?"),
        )
        .await
        .settled()
        .memory;
    (lab, never, made)
}

/// The wire flags of `memory` in `recalled`.
fn flags(recalled: &Recalled, memory: u128) -> u32 {
    recalled
        .frame
        .memories
        .iter()
        .find(|hit| hit.memory_id == memory)
        .unwrap_or_else(|| panic!("memory {memory} is recalled: {:?}", recalled.ids()))
        .flags
}

const BREAD_CUE: &str = "How did my sourdough bread turn out?";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_denial_and_an_affirmation_said_the_same_day_contest_the_premise_and_flag_both_memories()
{
    let (mut lab, never, made) = bread("2024-04-05", "2024-04-05").await;
    let bread = lab.entity(BREAD).await.entity_id;
    let recalled = lab.recall(BREAD_CUE).await;
    let premise = premise(&recalled, BREAD_CUE);
    assert_eq!(premise.state, PremiseStateWire::Contested, "{premise:?}");
    assert_eq!(premise.found, [bread], "{premise:?}");
    for memory in [never, made] {
        assert_ne!(
            flags(&recalled, memory) & CONTESTED,
            0,
            "{memory} is contested"
        );
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_later_affirmation_ends_an_earlier_denial_and_nothing_is_contested() {
    let (mut lab, never, made) = bread("2024-01-05", "2024-04-05").await;
    let recalled = lab.recall(BREAD_CUE).await;
    let premise = premise(&recalled, BREAD_CUE);
    assert_eq!(premise.state, PremiseStateWire::Supported, "{premise:?}");
    for memory in [never, made] {
        if recalled.rank(memory).is_some() {
            assert_eq!(
                flags(&recalled, memory) & CONTESTED,
                0,
                "{memory} is not contested"
            );
        }
    }
    lab.stop().await;
}

const ORCHID: &str = "Orchid Labs";
const MARA: &str = "Mara Ilic";

/// Mara's employment at Orchid Labs, affirmed or denied, as a one-valued
/// employer property.
fn employment(quote: &str, negative: bool) -> Composition {
    let fact = Fact::new(quote, "work at", "be employed by an organization")
        .subject(person(MARA))
        .object(Role::named(ORCHID, Kind::Organization))
        .property("employer", Values::One);
    Composition::new()
        .fact(if negative { fact.negative() } else { fact })
        .name(MARA, Kind::Person)
        .name(ORCHID, Kind::Organization)
        .question("Where does Mara Ilic work?", ORCHID)
        .contrast("Where does Nate walk his turtles?")
}

/// "Mara Ilic works at Orchid Labs" and "Mara Ilic no longer works at Orchid
/// Labs", each said on its day.
async fn employed(works_on: &'static str, left_on: &'static str) -> (Lab, u128, u128) {
    let mut lab = Lab::boot(Setup::default()).await;
    let works = lab
        .write(
            &Memory::new("Mara Ilic works at Orchid Labs.").said_on(works_on),
            &employment("Mara Ilic works at Orchid Labs", false),
        )
        .await
        .settled()
        .memory;
    let left = lab
        .write(
            &Memory::new("Mara Ilic no longer works at Orchid Labs.").said_on(left_on),
            &employment("Mara Ilic no longer works at Orchid Labs", true),
        )
        .await
        .settled()
        .memory;
    (lab, works, left)
}

const WORK_CUE: &str = "Does Mara Ilic work at Orchid Labs?";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_holders_affirmation_and_denial_on_one_day_contest_the_premise() {
    let (mut lab, works, left) = employed("2025-04-01", "2025-04-01").await;
    let mara = lab.entity(MARA).await.entity_id;
    let recalled = lab.recall(WORK_CUE).await;
    let premise = premise(&recalled, WORK_CUE);
    assert_eq!(premise.state, PremiseStateWire::Contested, "{premise:?}");
    assert!(premise.found.contains(&mara), "{premise:?}");
    for memory in [works, left] {
        assert_ne!(
            flags(&recalled, memory) & CONTESTED,
            0,
            "{memory} is contested"
        );
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_later_denial_supersedes_the_affirmation_which_is_stale_and_never_contested() {
    let (mut lab, works, left) = employed("2025-01-15", "2025-06-15").await;
    let recalled = lab.recall(WORK_CUE).await;
    if let Some(premise) = recalled.premise() {
        assert_ne!(premise.state, PremiseStateWire::Contested, "{premise:?}");
        assert_ne!(premise.state, PremiseStateWire::Supported, "{premise:?}");
    }
    assert_eq!(flags(&recalled, left) & (CONTESTED | STALE), 0);
    let ended = flags(&recalled, works);
    assert_ne!(ended & STALE, 0, "the superseded affirmation is stale");
    assert_eq!(
        ended & CONTESTED,
        0,
        "the superseded affirmation is not contested"
    );
    lab.stop().await;
}

const TRYING: &str = "I'm trying to integrate the payment gateway.";
const NEVER_INTEGRATED: &str = "I have never actually integrated the payment gateway.";
const GATEWAY: &str = "payment gateway";
const GATEWAY_CUE: &str = "How did I integrate the payment gateway?";

/// The speaker integrating the payment gateway, dated by the day it was
/// said.
fn integration(quote: &str) -> Fact {
    Fact::new(quote, "integrate", "combine into a system")
        .subject(speaker("I"))
        .object(thing(GATEWAY))
        .at(Time::as_of("2024-04-05"))
}

fn gateway(fact: Fact) -> Composition {
    Composition::new()
        .fact(fact)
        .name(GATEWAY, Kind::Thing)
        .question("What am I working on?", "the payment gateway")
        .contrast("Where does Nate walk his turtles?")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_integration_held_only_as_an_attempt_has_no_evidence() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(TRYING).turn("Sam", "Ada").said_on("2024-04-05"),
        &gateway(integration("I'm trying to integrate the payment gateway").modality("intended")),
    )
    .await
    .settled();
    let recalled = lab.recall(GATEWAY_CUE).await;
    let premise = premise(&recalled, GATEWAY_CUE);
    assert_eq!(premise.state, PremiseStateWire::NoEvidence, "{premise:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_attempt_and_a_denial_of_the_act_never_contest() {
    let mut lab = Lab::boot(Setup::default()).await;
    let trying = lab
        .write(
            &Memory::new(TRYING).turn("Sam", "Ada").said_on("2024-04-05"),
            &gateway(
                integration("I'm trying to integrate the payment gateway").modality("intended"),
            ),
        )
        .await
        .settled()
        .memory;
    let never = lab
        .write(
            &Memory::new(NEVER_INTEGRATED)
                .turn("Sam", "Ada")
                .said_on("2024-04-05"),
            &gateway(
                integration("I have never actually integrated the payment gateway").negative(),
            ),
        )
        .await
        .settled()
        .memory;
    let recalled = lab.recall(GATEWAY_CUE).await;
    if let Some(premise) = recalled.premise() {
        assert_ne!(premise.state, PremiseStateWire::Contested, "{premise:?}");
        assert_ne!(premise.state, PremiseStateWire::Supported, "{premise:?}");
    }
    for memory in [trying, never] {
        if recalled.rank(memory).is_some() {
            assert_eq!(
                flags(&recalled, memory) & CONTESTED,
                0,
                "{memory} is not contested"
            );
        }
    }
    let gateway = lab.entity(GATEWAY).await.entity_id;
    let claims: Vec<_> = lab
        .statements()
        .await
        .into_iter()
        .filter(|claim| crate::harness::object_entity(claim) == Some(gateway))
        .collect();
    assert_eq!(
        claims.len(),
        2,
        "the attempt and the denial are both claims: {claims:#?}"
    );
    assert!(
        claims
            .iter()
            .all(|claim| claim.state != brain_protocol::ClaimStateWire::Contested),
        "an attempt and a denial of the act coexist: {claims:#?}"
    );
    lab.stop().await;
}

const WISHED: &str = "I want the dashboard improvements to be based on user feedback.";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn improvements_only_wished_for_leave_a_question_about_their_making_without_evidence() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(WISHED).turn("Sam", "Ada").said_on("2024-04-05"),
        &Composition::new()
            .fact(
                Fact::new(
                    "I want the dashboard improvements to be based on user feedback",
                    "base on",
                    "use as the foundation for",
                )
                .subject(thing("dashboard improvements"))
                .object(thing("user feedback"))
                .modality("desired"),
            )
            .name("dashboard improvements", Kind::Thing)
            .name("user feedback", Kind::Thing)
            .question(
                "What should the dashboard improvements be based on?",
                "user feedback",
            )
            .contrast("Where does Nate walk his turtles?"),
    )
    .await
    .settled();
    let cue = "How did the user feedback influence the dashboard improvements I made?";
    let recalled = lab.recall(cue).await;
    let premise = premise(&recalled, cue);
    assert_eq!(premise.state, PremiseStateWire::NoEvidence, "{premise:?}");
    lab.stop().await;
}

const LOVES_TURTLES: &str = "Joanna loves the turtles at the pond.";
const FEEDS_TURTLES: &str =
    "Joanna feeds the turtles at the pond every morning; they eat insects and leafy greens.";
const TURTLES_EAT: &str = "they eat insects and leafy greens";
const JOANNAS_DOG: &str = "Joanna keeps a dog as a pet.";
const NATES_DOG: &str = "Nate keeps a dog as a pet too.";
const ACME_WAREHOUSE: &str = "Acme operates the Riverside warehouse, which opens at 6 am.";
const GLOBEX_CFO: &str = "Globex hired a new chief financial officer.";
const TURTLES_CUE: &str = "What do Joanna's turtles eat?";
const LAB_RESULTS: &str = "Lena reviewed the morning lab results.";
const AMARAS_ULTRASOUND: &str =
    "Amara keeps the portable ultrasound among her devices; it needs a new probe.";
const ULTRASOUND_CUE: &str = "What does Lena's portable ultrasound need?";
const WAREHOUSE_CUE: &str = "When does Globex's Riverside warehouse open?";

/// `holder` keeps `pet` as a pet: the pet is a value of the holder's pets.
fn keeps(quote: &str, holder: &str, pet: &str) -> Fact {
    Fact::new(quote, "keep", "have as a pet")
        .subject(person(holder))
        .object(thing(pet))
        .property("pets", Values::Many)
}

/// The turtles eat insects and leafy greens.
fn turtles_eat() -> Fact {
    Fact::new(TURTLES_EAT, "eat", "consume as food")
        .subject(Role::pro_form("they", "turtles", Kind::Thing))
        .object(Role::literal("insects and leafy greens"))
}

/// Amara keeps the portable ultrasound among her devices, and it needs a new
/// probe; Lena reviewed the morning lab results and holds no claim about it.
async fn kept_ultrasound() -> Lab {
    let mut lab = Lab::boot(Setup::default()).await;
    let writes = [
        (
            Memory::new(LAB_RESULTS).said_on("2024-04-01"),
            Composition::new()
                .fact(
                    Fact::new("Lena reviewed the morning lab results", "review", "examine")
                        .subject(person("Lena"))
                        .object(Role::literal("the morning lab results")),
                )
                .name("Lena", Kind::Person)
                .question("What did Lena review?", "the morning lab results")
                .contrast("What does the portable ultrasound need?"),
        ),
        (
            Memory::new(AMARAS_ULTRASOUND).said_on("2024-04-02"),
            Composition::new()
                .fact(
                    Fact::new(
                        "Amara keeps the portable ultrasound among her devices",
                        "keep",
                        "have in one's charge",
                    )
                    .subject(person("Amara"))
                    .object(thing("portable ultrasound"))
                    .property("devices", Values::Many),
                )
                .fact(
                    Fact::new("it needs a new probe", "need", "require")
                        .subject(Role::pro_form("it", "portable ultrasound", Kind::Thing))
                        .object(Role::literal("a new probe")),
                )
                .name("Amara", Kind::Person)
                .name("portable ultrasound", Kind::Thing)
                .question("What does Amara's portable ultrasound need?", "a new probe")
                .contrast("What did Lena review?"),
        ),
    ];
    for (memory, composition) in writes {
        lab.write(&memory, &composition).await.settled();
    }
    lab
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_device_question_is_supported_for_its_keeper_and_unknown_naming_the_keeper_for_another() {
    let mut lab = kept_ultrasound().await;
    let amara = lab.entity("Amara").await.entity_id;
    let lena = lab.entity("Lena").await.entity_id;
    let recalled = lab.recall(ULTRASOUND_CUE).await;
    let given = premise(&recalled, ULTRASOUND_CUE);
    assert_eq!(given.state, PremiseStateWire::Unknown, "{given:?}");
    assert_eq!(
        given.unknown,
        Some(PremiseUnknownWire::OtherHolder),
        "{given:?}"
    );
    assert!(given.asked.contains(&lena), "{given:?}");
    assert_eq!(given.found, [amara], "{given:?}");
    let cue = "What does Amara's portable ultrasound need?";
    let recalled = lab.recall(cue).await;
    let kept = premise(&recalled, cue);
    assert_eq!(kept.state, PremiseStateWire::Supported, "{kept:?}");
    assert!(kept.asked.contains(&amara), "{kept:?}");
    assert_eq!(kept.found, [amara], "{kept:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn loving_and_feeding_turtles_another_person_has_leaves_either_possessive_question_supported()
{
    let mut lab = Lab::boot(Setup::default()).await;
    let writes = [
        turtles(),
        (
            Memory::new(LOVES_TURTLES).said_on("2022-02-02"),
            Composition::new()
                .fact(
                    Fact::new(
                        "Joanna loves the turtles",
                        "love",
                        "feel deep affection for",
                    )
                    .subject(person("Joanna"))
                    .object(thing("turtles")),
                )
                .name("Joanna", Kind::Person)
                .name("turtles", Kind::Thing)
                .question("What does Joanna love?", "the turtles at the pond")
                .contrast("Where does Diego live?"),
        ),
        (
            Memory::new(FEEDS_TURTLES).said_on("2022-02-03"),
            Composition::new()
                .fact(
                    Fact::new("Joanna feeds the turtles", "feed", "give food to")
                        .subject(person("Joanna"))
                        .object(thing("turtles")),
                )
                .fact(turtles_eat())
                .name("Joanna", Kind::Person)
                .name("turtles", Kind::Thing)
                .question(
                    "What do the turtles at the pond eat?",
                    "insects and leafy greens",
                )
                .contrast("Where does Diego live?"),
        ),
    ];
    for (memory, composition) in writes {
        lab.write(&memory, &composition).await.settled();
    }
    // Joanna loves and feeds the turtles, Nate has them, neither as a
    // property: no claim tells owner from admirer, so both stay supported.
    for cue in [TURTLES_CUE, "What do Nate's turtles eat?"] {
        let recalled = lab.recall(cue).await;
        let premise = premise(&recalled, cue);
        assert_eq!(
            premise.state,
            PremiseStateWire::Supported,
            "{cue:?} {premise:?}"
        );
        assert!(!premise.claims.is_empty(), "{cue:?} {premise:?}");
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_people_keeping_a_dog_each_never_contradicts_a_question_about_either_dog() {
    let mut lab = Lab::boot(Setup::default()).await;
    for (text, holder, quote, day) in [
        (
            JOANNAS_DOG,
            "Joanna",
            "Joanna keeps a dog as a pet",
            "2022-03-01",
        ),
        (NATES_DOG, "Nate", "Nate keeps a dog as a pet", "2022-03-02"),
    ] {
        let composition = Composition::new()
            .fact(keeps(quote, holder, "dog"))
            .name(holder, Kind::Person)
            .name("dog", Kind::Thing)
            .question(&format!("What pet does {holder} keep?"), "a dog")
            .contrast("Where does Diego live?");
        lab.write(&Memory::new(text).said_on(day), &composition)
            .await
            .settled();
    }
    for holder in ["Joanna", "Nate"] {
        let id = lab.entity(holder).await.entity_id;
        let cue = format!("How old is {holder}'s dog?");
        let recalled = lab.recall(&cue).await;
        let premise = premise(&recalled, &cue);
        assert_eq!(
            premise.state,
            PremiseStateWire::Supported,
            "{cue:?} {premise:?}"
        );
        assert!(premise.found.contains(&id), "{cue:?} {premise:?}");
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_giving_one_companys_warehouse_to_another_is_unknown_and_names_its_operator() {
    let mut lab = Lab::boot(Setup::default()).await;
    let writes = [
        (
            Memory::new(ACME_WAREHOUSE).said_on("2023-05-02"),
            Composition::new()
                .fact(
                    Fact::new(
                        "Acme operates the Riverside warehouse",
                        "operate",
                        "run a facility",
                    )
                    .subject(Role::named("Acme", Kind::Organization))
                    .object(Role::named("Riverside warehouse", Kind::Place))
                    .property("facilities", Values::Many),
                )
                .fact(
                    Fact::new("which opens at 6 am", "open", "begin daily operation")
                        .subject(Role::pro_form("which", "Riverside warehouse", Kind::Place))
                        .object(Role::literal("6 am")),
                )
                .name("Acme", Kind::Organization)
                .name("Riverside warehouse", Kind::Place)
                .question("When does the Riverside warehouse open?", "6 am")
                .contrast("Who did Globex hire?"),
        ),
        (
            Memory::new(GLOBEX_CFO).said_on("2023-05-03"),
            Composition::new()
                .fact(
                    Fact::new(
                        "Globex hired a new chief financial officer",
                        "hire",
                        "employ for wages",
                    )
                    .subject(Role::named("Globex", Kind::Organization))
                    .object(Role::literal("a new chief financial officer")),
                )
                .name("Globex", Kind::Organization)
                .question("Who did Globex hire?", "a new chief financial officer")
                .contrast("When does the Riverside warehouse open?"),
        ),
    ];
    for (memory, composition) in writes {
        lab.write(&memory, &composition).await.settled();
    }
    let acme = lab.entity("Acme").await.entity_id;
    let recalled = lab.recall(WAREHOUSE_CUE).await;
    let given = premise(&recalled, WAREHOUSE_CUE);
    assert_eq!(given.state, PremiseStateWire::Unknown, "{given:?}");
    assert_eq!(
        given.unknown,
        Some(PremiseUnknownWire::OtherHolder),
        "{given:?}"
    );
    assert_eq!(given.found, [acme], "{given:?}");
    let cue = "When does Acme's Riverside warehouse open?";
    let recalled = lab.recall(cue).await;
    let premise = premise(&recalled, cue);
    assert_eq!(premise.state, PremiseStateWire::Supported, "{premise:?}");
    assert!(premise.asked.contains(&acme), "{premise:?}");
    lab.stop().await;
}
