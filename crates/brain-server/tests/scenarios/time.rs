//! Time: when each stored fact happened or holds, as its composer dated it.
//!
//! - A dated event keeps its stated day at day precision; a stated year
//!   keeps year precision.
//! - A recurring fact keeps its RFC 5545 rule and is marked recurring.
//! - A state dated "as of" the source keeps the day the source said it.
//! - A cue naming a date recalls the memory of that date first.
//!
//! And the guards: a recurring time is never one of its occurrences; a cue
//! for another date does not match a dated event; an unstated time stays
//! unknown; time words without a value are never resolved to the said-at
//! day; the said-at day never re-dates an explicitly dated past event.

use serde_json::Value;

use brain_protocol::ops::memory::RecallRelevanceWire;

use crate::fixtures::{self, PRIYA};
use crate::harness::{noon_nanos, Composition, Fact, Kind, Lab, Memory, Role, Setup, Time};

/// The time circumstance of each stored assertion of a memory, as
/// `(assertion, time)` JSON.
fn times(assertions: &[Value]) -> Vec<(&Value, &Value)> {
    assertions
        .iter()
        .flat_map(|assertion| {
            assertion["circumstances"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(move |circumstance| {
                    let time = &circumstance["value"]["time"];
                    time.is_object().then_some((assertion, time))
                })
        })
        .collect()
}

/// The first time of the assertion whose text is `text`.
fn time_of<'a>(assertions: &'a [Value], text: &str) -> &'a Value {
    times(assertions)
        .into_iter()
        .find(|(assertion, _)| assertion["text"] == text)
        .map(|(_, time)| time)
        .unwrap_or_else(|| panic!("an assertion {text:?} with a time: {assertions:#?}"))
}

/// Whether `value` is one calendar day, `YYYY-MM-DD`.
fn is_single_day(value: &Value) -> bool {
    value.as_str().is_some_and(|day| {
        day.len() == 10
            && day.bytes().enumerate().all(|(index, byte)| match index {
                4 | 7 => byte == b'-',
                _ => byte.is_ascii_digit(),
            })
    })
}

/// Every string in `value` held under a key named `key`.
fn strings_under<'a>(value: &'a Value, key: &str, out: &mut Vec<&'a str>) {
    match value {
        Value::Object(fields) => {
            for (name, field) in fields {
                if name == key {
                    if let Some(text) = field.as_str() {
                        out.push(text);
                    }
                }
                strings_under(field, key, out);
            }
        }
        Value::Array(items) => items.iter().for_each(|item| strings_under(item, key, out)),
        _ => {}
    }
}

const CLINIC: &str = "The Northside clinic holds a vaccination day every other Wednesday.";
const CLINIC_QUOTE: &str = "The Northside clinic holds a vaccination day every other Wednesday";
const CLINIC_RULE: &str = "FREQ=WEEKLY;INTERVAL=2;BYDAY=WE";

fn clinic() -> (Memory, Composition) {
    (
        Memory::new(CLINIC).said_on("2025-02-12"),
        Composition::new()
            .fact(
                Fact::new(CLINIC_QUOTE, "hold", "organise a recurring event")
                    .subject(Role::named("Northside clinic", Kind::Organization))
                    .object(Role::literal("a vaccination day"))
                    .at(Time::recurring(CLINIC_RULE, "every other Wednesday")),
            )
            .name("Northside clinic", Kind::Organization)
            .question("When is the vaccination day?", "every other Wednesday"),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_dated_event_keeps_its_stated_day_at_day_precision() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::dated_event();
    let written = lab.write(&memory, &composition).await.settled();
    let assertions = lab.assertions(written.memory).await;
    let time = time_of(
        &assertions,
        "On 14 March 2025, Priya presented the Halcyon Robotics warehouse robot at a conference in Munich",
    );
    assert_eq!(time["value"], "2025-03-14", "{time:#}");
    assert_eq!(time["precision"], "Day", "{time:#}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stated_year_keeps_year_precision() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::colleague();
    let written = lab.write(&memory, &composition).await.settled();
    let assertions = lab.assertions(written.memory).await;
    let time = time_of(&assertions, "Priya first met Tomasz Novak in 2023");
    assert_eq!(
        (&time["value"], &time["precision"]),
        (&Value::from("2023"), &Value::from("Year")),
        "{time:#}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recurring_fact_keeps_its_rfc_5545_rule_and_is_marked_recurring() {
    let mut lab = Lab::boot(Setup::default()).await;
    for (memory, composition, quote, rule) in [
        {
            let (memory, composition) = fixtures::recurring_call();
            (
                memory,
                composition,
                "Priya and Tomasz have a book club call every first Monday of the month",
                "FREQ=MONTHLY;BYDAY=1MO",
            )
        },
        {
            let (memory, composition) = clinic();
            (memory, composition, CLINIC_QUOTE, CLINIC_RULE)
        },
    ] {
        let written = lab.write(&memory, &composition).await.settled();
        let assertions = lab.assertions(written.memory).await;
        let assertion = assertions
            .iter()
            .find(|assertion| assertion["text"] == quote)
            .unwrap_or_else(|| panic!("the recurring fact is stored: {assertions:#?}"));
        assert_eq!(assertion["recurrence"], "recurring", "{assertion:#}");
        let mut rules = Vec::new();
        strings_under(&assertion["circumstances"], "rule", &mut rules);
        assert_eq!(rules, [rule], "the fact keeps its rule: {assertion:#}");
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_state_dated_as_of_its_source_keeps_the_said_at_day() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::works_lives();
    let written = lab.write(&memory, &composition).await.settled();
    let assertions = lab.assertions(written.memory).await;
    let time = time_of(&assertions, "she lives in Berlin");
    assert_eq!(time["value"], "2025-01-06", "{time:#}");
    let priya = lab.entity(PRIYA).await.entity_id;
    let berlin = lab.entity(fixtures::BERLIN).await.entity_id;
    let claims = lab.claims_between(priya, berlin).await;
    assert!(
        claims
            .iter()
            .any(|claim| claim.valid_from_unix_nanos == Some(noon_nanos("2025-01-06"))),
        "the residence holds from the said-at day: {claims:#?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cue_naming_a_date_recalls_the_memory_of_that_date_first() {
    let mut lab = Lab::boot(Setup::default()).await;
    let mut written = Vec::new();
    for (memory, composition) in fixtures::ladder() {
        written.push(lab.write(&memory, &composition).await.settled().memory);
    }
    let dated = written[3];
    let recalled = lab.recall("What happened on 14 March 2025?").await;
    assert_eq!(recalled.rank(dated), Some(1), "{:?}", recalled.ids());
    assert_eq!(recalled.relevance(), RecallRelevanceWire::Matched);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recurring_time_is_never_stored_as_a_single_date() {
    let mut lab = Lab::boot(Setup::default()).await;
    for (memory, composition) in [fixtures::recurring_call(), clinic()] {
        let written = lab.write(&memory, &composition).await.settled();
        let assertions = lab.assertions(written.memory).await;
        for (assertion, time) in times(&assertions) {
            assert!(
                !is_single_day(&time["value"]),
                "a repetition is never one of its occurrences: {assertion:#}"
            );
        }
        for claim in lab.statements().await {
            assert_eq!(
                claim.event_at_unix_nanos, None,
                "no claim of a recurring fact happens at one instant: {claim:#?}"
            );
        }
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cue_for_another_date_does_not_match_a_dated_event() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::dated_event();
    let dated = lab.write(&memory, &composition).await.settled();
    let recalled = lab.recall("What happened on 2 August 2024?").await;
    assert!(
        recalled.relevance() != RecallRelevanceWire::Matched
            || recalled.rank(dated.memory).is_none(),
        "an event of 14 March 2025 never answers a cue for 2 August 2024: {:?} {:?}",
        recalled.relevance(),
        recalled.ids()
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_unstated_time_stays_unknown() {
    let mut lab = Lab::boot(Setup::default()).await;
    let text = "The hallway lamp at Brook House broke.";
    let written = lab
        .write(
            &Memory::new(text).said_on("2025-05-20"),
            &Composition::new()
                .fact(
                    Fact::new(
                        "The hallway lamp at Brook House broke",
                        "break",
                        "stop working",
                    )
                    .subject(Role::literal("The hallway lamp"))
                    .role("location", Role::named("Brook House", Kind::Place)),
                )
                .name("Brook House", Kind::Place),
        )
        .await
        .settled();
    let assertions = lab.assertions(written.memory).await;
    let time = time_of(&assertions, "The hallway lamp at Brook House broke");
    assert!(time["value"].is_null(), "no date is invented: {time:#}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn time_words_without_a_value_are_not_resolved_to_the_said_at_day() {
    let mut lab = Lab::boot(Setup::default()).await;
    let text = "Kai repaired the Brook House gate recently.";
    let written = lab
        .write(
            &Memory::new(text).said_on("2025-05-20"),
            &Composition::new()
                .fact(
                    Fact::new(
                        "Kai repaired the Brook House gate recently",
                        "repair",
                        "fix something broken",
                    )
                    .subject(Role::named("Kai", Kind::Person))
                    .object(Role::literal("the Brook House gate"))
                    .at(Time::unresolved("recently")),
                )
                .name("Kai", Kind::Person),
        )
        .await
        .settled();
    let assertions = lab.assertions(written.memory).await;
    let time = time_of(&assertions, "Kai repaired the Brook House gate recently");
    assert!(
        !is_single_day(&time["value"]),
        "\"recently\" is never resolved to a day the composer did not give: {time:#}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_said_at_day_does_not_redate_an_explicitly_dated_past_event() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::dated_event();
    let said_on = memory.said_on.expect("the fixture is said on a day");
    let written = lab.write(&memory, &composition).await.settled();
    let assertions = lab.assertions(written.memory).await;
    for (assertion, time) in times(&assertions) {
        assert_ne!(
            time["value"], said_on,
            "the event keeps its stated day, not the said-at day: {assertion:#}"
        );
    }
    let said_at = noon_nanos(said_on);
    let day = 24 * 3_600 * 1_000_000_000;
    for claim in lab.statements().await {
        for at in [claim.event_at_unix_nanos, claim.valid_from_unix_nanos] {
            assert!(
                at.is_none_or(|at| at.abs_diff(said_at) >= day),
                "no claim of the 14 March event is dated on the said-at day: {claim:#?}"
            );
        }
    }
    lab.stop().await;
}
