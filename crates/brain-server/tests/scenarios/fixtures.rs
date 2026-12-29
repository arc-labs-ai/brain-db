//! Compose replies in the shapes a live composer returned, as dumped from
//! the eval ladder's runs (`.work/scratchpad/eval-ladder/runs/*/artifacts`,
//! `.work/scratchpad/moved-from-live/m5-assertions.json`): the five-memory
//! ladder of a person, a colleague, a recurring call, a dated event and a
//! move between cities.

use crate::harness::{Composition, Fact, Kind, Memory, Role, Time, Values};

pub const PRIYA: &str = "Priya Raman";
pub const TOMASZ: &str = "Tomasz Novak";
pub const HALCYON: &str = "Halcyon Robotics";
pub const ROBOT: &str = "Halcyon Robotics warehouse robot";
pub const BERLIN: &str = "Berlin";
pub const LISBON: &str = "Lisbon";
pub const AMSTERDAM: &str = "Amsterdam";
pub const MUNICH: &str = "Munich";

pub const WORKS_LIVES: &str =
    "Priya Raman works at Halcyon Robotics as a robotics engineer, and she lives in Berlin.";
pub const COLLEAGUE: &str =
    "Priya first met Tomasz Novak in 2023; he is her colleague at Halcyon Robotics and he lives in Lisbon.";
pub const RECURRING_CALL: &str =
    "Priya and Tomasz have a book club call every first Monday of the month.";
pub const DATED_EVENT: &str =
    "On 14 March 2025, Priya presented the Halcyon Robotics warehouse robot at a conference in Munich.";
pub const MOVED: &str = "Priya has moved from Berlin to Amsterdam; she no longer lives in Berlin.";

pub const RESIDENCE: &str = "place of residence";

/// Priya by her full name, or by a short name citing the known Priya Raman.
fn priya(quote: &str) -> Role {
    if quote == PRIYA {
        Role::named(PRIYA, Kind::Person)
    } else {
        Role::named(quote, Kind::Person).citing(PRIYA)
    }
}

/// Tomasz by his full name, or by a short name citing the known Tomasz Novak.
fn tomasz(quote: &str) -> Role {
    if quote == TOMASZ {
        Role::named(TOMASZ, Kind::Person)
    } else {
        Role::named(quote, Kind::Person).citing(TOMASZ)
    }
}

/// A pronoun standing in for Priya, citing her when she is known.
fn priya_pronoun(quote: &str) -> Role {
    Role::pro_form(quote, PRIYA, Kind::Person).citing(PRIYA)
}

/// A pronoun standing in for Tomasz, citing him when he is known.
fn tomasz_pronoun(quote: &str) -> Role {
    Role::pro_form(quote, TOMASZ, Kind::Person).citing(TOMASZ)
}

/// A person works at an organisation and lives in a city.
pub fn works_lives() -> (Memory, Composition) {
    let composition = Composition::new()
        .fact(
            Fact::new(
                "Priya Raman works at Halcyon Robotics",
                "work at",
                "be employed by an organization",
            )
            .subject(priya(PRIYA))
            .object(Role::named(HALCYON, Kind::Organization))
            .property("employer", Values::One)
            .at(Time::as_of("2025-01-06")),
        )
        .fact(
            Fact::new(
                "Priya Raman works at Halcyon Robotics as a robotics engineer",
                "work as",
                "hold a job title",
            )
            .subject(priya(PRIYA))
            .object(Role::literal("a robotics engineer"))
            .property("job title", Values::One)
            .at(Time::as_of("2025-01-06")),
        )
        .fact(
            Fact::new("she lives in Berlin", "live in", "reside in a place")
                .subject(priya_pronoun("she"))
                .object(Role::named(BERLIN, Kind::Place))
                .property(RESIDENCE, Values::One)
                .at(Time::as_of("2025-01-06")),
        )
        .name(PRIYA, Kind::Person)
        .name(HALCYON, Kind::Organization)
        .name(BERLIN, Kind::Place)
        .question("Where does Priya Raman work?", HALCYON)
        .question("Where does Priya Raman live?", BERLIN)
        .contrast("What is the warranty period of the dishwasher?");
    (Memory::new(WORKS_LIVES).said_on("2025-01-06"), composition)
}

/// A first-name mention, a colleague introduced by full name, and pronouns
/// resolved to both.
pub fn colleague() -> (Memory, Composition) {
    let composition = Composition::new()
        .fact(
            Fact::new(
                "Priya first met Tomasz Novak in 2023",
                "meet",
                "encounter someone for the first time",
            )
            .symmetric()
            .subject(priya("Priya"))
            .object(Role::named(TOMASZ, Kind::Person))
            .at(Time::year("2023", "2023")),
        )
        .fact(
            Fact::new(
                "he is her colleague at Halcyon Robotics",
                "colleague",
                "work at the same organization as someone",
            )
            .symmetric()
            .subject(tomasz_pronoun("he"))
            .object(priya_pronoun("her"))
            .role("location", Role::named(HALCYON, Kind::Organization))
            .at(Time::as_of("2025-01-20")),
        )
        .fact(
            Fact::new("he lives in Lisbon", "live in", "reside in a place")
                .subject(tomasz_pronoun("he"))
                .object(Role::named(LISBON, Kind::Place))
                .property(RESIDENCE, Values::One)
                .at(Time::as_of("2025-01-20")),
        )
        .name("Priya", Kind::Person)
        .name(TOMASZ, Kind::Person)
        .name(HALCYON, Kind::Organization)
        .name(LISBON, Kind::Place)
        .question("Who is Priya's colleague?", TOMASZ)
        .question("Where does Tomasz Novak live?", LISBON)
        .contrast("Which train leaves the harbour station first?");
    (Memory::new(COLLEAGUE).said_on("2025-01-20"), composition)
}

/// A recurring shared event between two people, stated by a rule only.
pub fn recurring_call() -> (Memory, Composition) {
    let composition = Composition::new()
        .fact(
            Fact::new(
                "Priya and Tomasz have a book club call every first Monday of the month",
                "have",
                "take part in a scheduled event",
            )
            .subject(priya("Priya"))
            .role("participant", tomasz("Tomasz"))
            .object(Role::literal("a book club call"))
            .at(Time::recurring(
                "FREQ=MONTHLY;BYDAY=1MO",
                "every first Monday of the month",
            )),
        )
        .name("Priya", Kind::Person)
        .name("Tomasz", Kind::Person)
        .question(
            "When is the book club call?",
            "every first Monday of the month",
        )
        .contrast("Who repaired the garden fence?");
    (
        Memory::new(RECURRING_CALL).said_on("2025-02-03"),
        composition,
    )
}

/// A dated event at a place, presenting a product named after its maker.
pub fn dated_event() -> (Memory, Composition) {
    let composition = Composition::new()
        .fact(
            Fact::new(
                "On 14 March 2025, Priya presented the Halcyon Robotics warehouse robot at a conference in Munich",
                "present",
                "show something to an audience",
            )
            .subject(priya("Priya"))
            .object(Role::called("the Halcyon Robotics warehouse robot", ROBOT, Kind::Thing))
            .role("location", Role::named(MUNICH, Kind::Place))
            .at(Time::day("2025-03-14", "14 March 2025")),
        )
        .fact(
            Fact::new(
                "Halcyon Robotics warehouse robot",
                "related_to",
                "be associated with",
            )
            .subject(Role::named(HALCYON, Kind::Organization))
            .object(Role::named(ROBOT, Kind::Thing))
            .at(Time::day("2025-03-14", "14 March 2025")),
        )
        .name("Priya", Kind::Person)
        .name(HALCYON, Kind::Organization)
        .name(ROBOT, Kind::Thing)
        .name(MUNICH, Kind::Place)
        .question("What did Priya present in Munich?", "the Halcyon Robotics warehouse robot")
        .contrast("How much does the ferry ticket cost?");
    (Memory::new(DATED_EVENT).said_on("2025-03-17"), composition)
}

/// The live "moved from A to B" shape: the move event with origin and
/// destination, the resulting residence inferred as of the said-at day, and
/// the old residence both denied ("no longer") and affirmed as it held before.
pub fn moved() -> (Memory, Composition) {
    let composition = Composition::new()
        .fact(
            Fact::new(
                "Priya has moved from Berlin to Amsterdam",
                "move",
                "relocate from one place to another",
            )
            .subject(priya("Priya"))
            .role("origin", Role::named(BERLIN, Kind::Place))
            .role("destination", Role::named(AMSTERDAM, Kind::Place)),
        )
        .fact(
            Fact::new(
                "Priya has moved from Berlin to Amsterdam",
                "live in",
                "reside in a place",
            )
            .subject(priya("Priya"))
            .object(Role::named(AMSTERDAM, Kind::Place))
            .property(RESIDENCE, Values::One)
            .inferred()
            .at(Time::as_of("2025-06-30")),
        )
        .fact(
            Fact::new(
                "she no longer lives in Berlin",
                "live in",
                "reside in a place",
            )
            .subject(priya_pronoun("she"))
            .object(Role::named(BERLIN, Kind::Place))
            .property(RESIDENCE, Values::One)
            .negative()
            .at(Time::raw(serde_json::json!({
                "value": "2025-06-30", "precision": "day",
                "anchor": "no longer, as of created_at", "quote": "no longer", "rule": null
            }))),
        )
        .fact(
            Fact::new(
                "she no longer lives in Berlin",
                "live in",
                "reside in a place",
            )
            .subject(priya_pronoun("she"))
            .object(Role::named(BERLIN, Kind::Place))
            .property(RESIDENCE, Values::One)
            .inferred()
            .at(Time::unresolved("no longer")),
        )
        .name("Priya", Kind::Person)
        .name(BERLIN, Kind::Place)
        .name(AMSTERDAM, Kind::Place)
        .question("Where does Priya live now?", AMSTERDAM)
        .question("Where did Priya move from?", BERLIN)
        .contrast("What is the capital of the moon colony?");
    (Memory::new(MOVED).said_on("2025-06-30"), composition)
}

/// The five ladder memories in their said-at order.
pub fn ladder() -> Vec<(Memory, Composition)> {
    vec![
        works_lives(),
        colleague(),
        recurring_call(),
        dated_event(),
        moved(),
    ]
}
