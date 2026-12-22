//! Truth maintenance: what a space holds as current when memories change,
//! deny, contest or accumulate the values of one property.
//!
//! - A one-valued property's later value supersedes the earlier one: the
//!   earlier claim is no longer current, names its successor, and both stay
//!   in the chain's history.
//! - A move ("moved from A to B", as a live composer shapes it) ends the
//!   residence at A and makes B current.
//! - A later denial ends an earlier affirmation of the same value.
//! - An as-of read answers from the record as it stood then.
//!
//! - A rule restated with a new value (a retention period, an approver)
//!   supersedes the old value in one cell, as the live composer shapes it:
//!   the period beside the restated records, the approver as the value of
//!   the governed organisation's property.
//!
//! And the guards against over-applying each rule: two disagreeing memories
//! with no order between them stay contested; an earlier denial never ends a
//! later affirmation; a many-valued property accumulates; a denial of one
//! value never ends a claim of another; an as-of read never sees a record
//! made after it; a different attribute of the same thing (a deletion period
//! beside a retention period, a requester beside an approver) never
//! supersedes it; facts that state no property are never merged.

use brain_protocol::{ClaimStateWire, StatementObjectWire, StatementValueWire, StatementView};
use serde_json::json;

use crate::fixtures::{self, AMSTERDAM, BERLIN, PRIYA};
use crate::harness::{
    is_affirmed, is_current, object_entity, Composition, Fact, Kind, Lab, Memory, Role, Setup,
    Time, Values,
};

/// Whether a claim's validity window is still open.
fn window_open(statement: &StatementView) -> bool {
    matches!(statement.valid_to_unix_nanos, 0 | u64::MAX)
}

/// Whether a claim affirms its value as holding now: current, affirmed, open.
fn holds_now(statement: &StatementView) -> bool {
    is_current(statement) && is_affirmed(statement) && window_open(statement)
}

/// The text value a claim states, when its object is text.
fn text_object(statement: &StatementView) -> Option<&str> {
    match &statement.object {
        StatementObjectWire::Value(StatementValueWire::Text(text)) => Some(text),
        _ => None,
    }
}

/// The claims of `subject` whose text object is `value`.
fn stating<'a>(claims: &'a [StatementView], value: &str) -> Vec<&'a StatementView> {
    claims
        .iter()
        .filter(|claim| text_object(claim) == Some(value))
        .collect()
}

/// The one claim among `claims` stating `value`.
fn the_claim<'a>(claims: &'a [StatementView], value: &str) -> &'a StatementView {
    let found = stating(claims, value);
    assert_eq!(found.len(), 1, "one claim states {value:?}: {claims:#?}");
    found[0]
}

/// A one-valued property of a named thing, stated with a literal value.
fn property_value(
    text: &str,
    quote: &str,
    holder: &str,
    value: &str,
    property: &str,
    values: Values,
) -> Composition {
    Composition::new()
        .fact(
            Fact::new(quote, "have", "hold a value of a property")
                .subject(Role::named(holder, Kind::Thing))
                .object(Role::literal(value))
                .property(property, values),
        )
        .name(holder, Kind::Thing)
        .question(&format!("What about {holder}?"), value)
        .contrast(if text.contains("kPa") {
            "Who painted the lighthouse?"
        } else {
            "Which bus goes to the airport?"
        })
}

/// A person's residence stated as a current state.
fn residence(quote: &str, subject: Role, city: &str, day: &str) -> Fact {
    Fact::new(quote, "live in", "reside in a place")
        .subject(subject)
        .object(Role::named(city, Kind::Place))
        .property(fixtures::RESIDENCE, Values::One)
        .at(Time::as_of(day))
}

const PRICE: &str = "subscription price";
const STREAMLY_JANUARY: &str = "The Streamly subscription costs $12 a month.";
const STREAMLY_APRIL: &str = "The Streamly subscription now costs $15 a month.";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_later_value_of_a_one_valued_property_supersedes_the_earlier_one() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(STREAMLY_JANUARY).said_on("2025-01-10"),
        &property_value(
            STREAMLY_JANUARY,
            "The Streamly subscription costs $12 a month",
            "Streamly",
            "$12 a month",
            PRICE,
            Values::One,
        ),
    )
    .await
    .settled();
    lab.write(
        &Memory::new(STREAMLY_APRIL).said_on("2025-04-10"),
        &property_value(
            STREAMLY_APRIL,
            "The Streamly subscription now costs $15 a month",
            "Streamly",
            "$15 a month",
            PRICE,
            Values::One,
        ),
    )
    .await
    .settled();

    let streamly = lab.entity("Streamly").await.entity_id;
    let claims = lab.claims_of(streamly).await;
    let old = the_claim(&claims, "$12 a month");
    let new = the_claim(&claims, "$15 a month");
    assert_eq!(old.state, ClaimStateWire::Superseded, "{old:#?}");
    assert_eq!(
        old.superseded_by, new.statement_id,
        "the old price names its successor"
    );
    assert!(holds_now(new), "the new price holds now: {new:#?}");
    assert_eq!(
        new.supersedes, old.statement_id,
        "the new price names what it replaced"
    );

    let history: Vec<[u8; 16]> = lab
        .history(new.statement_id)
        .await
        .iter()
        .map(|version| version.statement_id)
        .collect();
    assert!(
        history.contains(&old.statement_id) && history.contains(&new.statement_id),
        "the chain's history holds both prices: {history:02x?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_live_moved_from_shape_ends_the_old_residence_and_makes_the_new_one_current() {
    let mut lab = Lab::boot(Setup::default()).await;
    for (memory, composition) in [fixtures::works_lives(), fixtures::moved()] {
        lab.write(&memory, &composition).await.settled();
    }
    let priya = lab.entity(PRIYA).await.entity_id;
    let berlin = lab.entity(BERLIN).await.entity_id;
    let amsterdam = lab.entity(AMSTERDAM).await.entity_id;
    let claims = lab.claims_of(priya).await;
    let in_berlin: Vec<_> = claims
        .iter()
        .filter(|claim| object_entity(claim) == Some(berlin) && is_affirmed(claim))
        .collect();
    assert!(
        !in_berlin.is_empty(),
        "the old residence is kept: {claims:#?}"
    );
    assert!(
        in_berlin.iter().all(|claim| !holds_now(claim)),
        "no affirmed Berlin residence holds now: {in_berlin:#?}"
    );
    let in_amsterdam: Vec<_> = claims
        .iter()
        .filter(|claim| object_entity(claim) == Some(amsterdam) && holds_now(claim))
        .collect();
    assert!(!in_amsterdam.is_empty(), "Amsterdam holds now: {claims:#?}");
    let superseded = in_berlin
        .iter()
        .find(|claim| claim.state == ClaimStateWire::Superseded)
        .unwrap_or_else(|| {
            panic!("the first-stated Berlin residence is superseded: {in_berlin:#?}")
        });
    assert!(
        in_amsterdam
            .iter()
            .any(|claim| claim.statement_id == superseded.superseded_by),
        "the superseded Berlin residence names the Amsterdam one: {superseded:#?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_move_stated_only_by_origin_and_destination_ends_the_old_residence() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::works_lives();
    lab.write(&memory, &composition).await.settled();
    let text = "Priya relocated from Berlin to Amsterdam.";
    lab.write(
        &Memory::new(text).said_on("2025-06-30"),
        &Composition::new()
            .fact(
                Fact::new(
                    "Priya relocated from Berlin to Amsterdam",
                    "relocate",
                    "move from one place to another",
                )
                .subject(Role::resolved("Priya", PRIYA, Kind::Person))
                .role("origin", Role::named(BERLIN, Kind::Place))
                .role("destination", Role::named(AMSTERDAM, Kind::Place))
                .property(fixtures::RESIDENCE, Values::One)
                .at(Time::as_of("2025-06-30")),
            )
            .name("Priya", Kind::Person)
            .name(BERLIN, Kind::Place)
            .name(AMSTERDAM, Kind::Place),
    )
    .await
    .settled();
    let priya = lab.entity(PRIYA).await.entity_id;
    let berlin = lab.entity(BERLIN).await.entity_id;
    let claims = lab.claims_of(priya).await;
    let still_berlin: Vec<_> = claims
        .iter()
        .filter(|claim| object_entity(claim) == Some(berlin) && holds_now(claim))
        .collect();
    assert!(
        still_berlin.is_empty(),
        "a move away from Berlin leaves no Berlin residence holding now: {still_berlin:#?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_resulting_state_alone_supersedes_the_old_residence() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::works_lives();
    lab.write(&memory, &composition).await.settled();
    let text = "Priya now lives in Amsterdam.";
    lab.write(
        &Memory::new(text).said_on("2025-06-30"),
        &Composition::new()
            .fact(residence(
                "Priya now lives in Amsterdam",
                Role::resolved("Priya", PRIYA, Kind::Person),
                AMSTERDAM,
                "2025-06-30",
            ))
            .name("Priya", Kind::Person)
            .name(AMSTERDAM, Kind::Place),
    )
    .await
    .settled();
    let priya = lab.entity(PRIYA).await.entity_id;
    let berlin = lab.entity(BERLIN).await.entity_id;
    let amsterdam = lab.entity(AMSTERDAM).await.entity_id;
    let claims = lab.claims_of(priya).await;
    let old = claims
        .iter()
        .find(|claim| object_entity(claim) == Some(berlin))
        .expect("the Berlin residence is kept");
    let new = claims
        .iter()
        .find(|claim| object_entity(claim) == Some(amsterdam))
        .expect("the Amsterdam residence is stored");
    assert_eq!(old.state, ClaimStateWire::Superseded, "{old:#?}");
    assert_eq!(old.superseded_by, new.statement_id);
    assert!(holds_now(new), "{new:#?}");
    lab.stop().await;
}

const ORCHID: &str = "Orchid Labs";
const MARA: &str = "Mara Ilic";

fn employment(text: &str, quote: &str, negative: bool) -> Composition {
    let fact = Fact::new(quote, "work at", "be employed by an organization")
        .subject(Role::resolved(
            if quote.starts_with("Mara Ilic") {
                MARA
            } else {
                "Mara"
            },
            MARA,
            Kind::Person,
        ))
        .object(Role::named(ORCHID, Kind::Organization))
        .property("employer", Values::One);
    let fact = if negative { fact.negative() } else { fact };
    let first = if text.contains("Mara Ilic") {
        MARA
    } else {
        "Mara"
    };
    Composition::new()
        .fact(fact)
        .name(first, Kind::Person)
        .name(ORCHID, Kind::Organization)
}

const AFFIRMED: &str = "Mara Ilic works at Orchid Labs.";
const DENIED: &str = "Mara no longer works at Orchid Labs.";

/// The affirmed employment claims of Mara at Orchid Labs.
async fn employed(lab: &mut Lab) -> Vec<StatementView> {
    let mara = lab.entity(MARA).await.entity_id;
    let orchid = lab.entity(ORCHID).await.entity_id;
    lab.claims_between(mara, orchid)
        .await
        .into_iter()
        .filter(is_affirmed)
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_later_denial_ends_an_earlier_affirmation() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(AFFIRMED).said_on("2025-01-15"),
        &employment(AFFIRMED, "Mara Ilic works at Orchid Labs", false),
    )
    .await
    .settled();
    lab.write(
        &Memory::new(DENIED).said_on("2025-06-15"),
        &employment(DENIED, "Mara no longer works at Orchid Labs", true),
    )
    .await
    .settled();
    let affirmed = employed(&mut lab).await;
    assert!(!affirmed.is_empty(), "the affirmation is kept");
    assert!(
        affirmed.iter().all(|claim| !holds_now(claim)),
        "a later denial leaves no affirmation holding now: {affirmed:#?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_earlier_denial_does_not_end_a_later_affirmation() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(AFFIRMED).said_on("2025-06-15"),
        &employment(AFFIRMED, "Mara Ilic works at Orchid Labs", false),
    )
    .await
    .settled();
    lab.write(
        &Memory::new(DENIED).said_on("2025-01-15"),
        &employment(DENIED, "Mara no longer works at Orchid Labs", true),
    )
    .await
    .settled();
    let affirmed = employed(&mut lab).await;
    assert!(
        affirmed.iter().any(holds_now),
        "the affirmation said after the denial holds now: {affirmed:#?}"
    );
    lab.stop().await;
}

const PRESSURE: &str = "outlet pressure";
const READING_A: &str = "Pump P-7 outlet pressure reads 7 kPa.";
const READING_B: &str = "Pump P-7 outlet pressure reads 9 kPa.";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_unordered_disagreeing_values_stay_contested() {
    let mut lab = Lab::boot(Setup::default()).await;
    for (text, value) in [(READING_A, "7 kPa"), (READING_B, "9 kPa")] {
        lab.write(
            &Memory::new(text).said_on("2025-04-01"),
            &property_value(
                text,
                text.trim_end_matches('.'),
                "Pump P-7",
                value,
                PRESSURE,
                Values::One,
            ),
        )
        .await
        .settled();
    }
    let pump = lab.entity("Pump P-7").await.entity_id;
    let claims = lab.claims_of(pump).await;
    let seven = the_claim(&claims, "7 kPa");
    let nine = the_claim(&claims, "9 kPa");
    assert_eq!(
        (seven.state, nine.state),
        (ClaimStateWire::Contested, ClaimStateWire::Contested),
        "two readings said at once with no order disagree, and neither is silently chosen: {claims:#?}"
    );
    lab.stop().await;
}

const CELLO: &str = "Ravi plays the cello.";
const VIOLIN: &str = "Ravi also plays the violin.";

fn instrument(quote: &str, subject: &str, value: &str) -> Composition {
    Composition::new()
        .fact(
            Fact::new(quote, "play", "perform music on an instrument")
                .subject(Role::named(subject, Kind::Person))
                .object(Role::literal(value))
                .property("instrument played", Values::Many),
        )
        .name("Ravi", Kind::Person)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_many_valued_property_is_not_superseded_by_a_new_value() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(CELLO).said_on("2025-02-01"),
        &instrument("Ravi plays the cello", "Ravi", "the cello"),
    )
    .await
    .settled();
    lab.write(
        &Memory::new(VIOLIN).said_on("2025-05-01"),
        &instrument("Ravi also plays the violin", "Ravi", "the violin"),
    )
    .await
    .settled();
    let ravi = lab.entity("Ravi").await.entity_id;
    let claims = lab.claims_of(ravi).await;
    for value in ["the cello", "the violin"] {
        let claim = the_claim(&claims, value);
        assert!(
            holds_now(claim),
            "{value} still holds: values of a many-valued property accumulate: {claim:#?}"
        );
    }
    lab.stop().await;
}

const SPANISH: &str = "Lena speaks Spanish.";
const NO_FRENCH: &str = "Lena does not speak French.";

fn speaks(quote: &str, language: &str, negative: bool) -> Composition {
    let fact = Fact::new(quote, "speak", "be able to use a language")
        .subject(Role::named("Lena", Kind::Person))
        .object(Role::literal(language));
    Composition::new()
        .fact(if negative { fact.negative() } else { fact })
        .name("Lena", Kind::Person)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_denial_of_another_value_does_not_end_a_stable_fact() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(SPANISH).said_on("2025-01-05"),
        &speaks("Lena speaks Spanish", "Spanish", false),
    )
    .await
    .settled();
    lab.write(
        &Memory::new(NO_FRENCH).said_on("2025-03-05"),
        &speaks("Lena does not speak French", "French", true),
    )
    .await
    .settled();
    let lena = lab.entity("Lena").await.entity_id;
    let claims = lab.claims_of(lena).await;
    let spanish = the_claim(&claims, "Spanish");
    assert!(
        holds_now(spanish),
        "denying French never ends speaking Spanish: {spanish:#?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_as_of_read_answers_from_the_record_as_it_stood_then() {
    let mut lab = Lab::boot(Setup::default().synonyms(&[("live", 1), ("reside", 1)])).await;
    let (memory, composition) = fixtures::works_lives();
    let first = lab.write(&memory, &composition).await.settled();
    let (memory, composition) = fixtures::moved();
    let moved = lab.write(&memory, &composition).await.settled();

    let then = lab
        .recall_as_of("Where does Priya Raman live?", moved.ingested_at - 1)
        .await;
    then.assert_within(first.memory, 3);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_as_of_read_does_not_see_a_memory_recorded_after_it() {
    let mut lab = Lab::boot(Setup::default().synonyms(&[("live", 1), ("reside", 1)])).await;
    let (memory, composition) = fixtures::works_lives();
    lab.write(&memory, &composition).await.settled();
    let (memory, composition) = fixtures::moved();
    let moved = lab.write(&memory, &composition).await.settled();

    let then = lab
        .recall_as_of("Where does Priya live now?", moved.ingested_at - 1)
        .await;
    then.assert_absent(moved.memory);
    let now = lab.recall("Where does Priya live now?").await;
    now.assert_within(moved.memory, 1);
    lab.stop().await;
}

/// A records rule as the live composer shaped it (rule-execution
/// retention-01): the rule's own `require` fact naming its content, and the
/// retention fact holding the property, with the period either quoted as the
/// object or only beside a restating object as a stated duration.
fn records_rule(text: &str, period: &str, folded: bool, property: &str, verb: &str) -> Composition {
    let content = text
        .split_once(" requires ")
        .map(|(_, content)| content.trim_end_matches('.'))
        .unwrap();
    let retention = Fact::new(content, verb, "keep records for a specified period")
        .id("content")
        .subject(Role::named("Atlas", Kind::Thing))
        .property(property, Values::One)
        .modality("required")
        .at(Time::as_of("2026-12-22"));
    let retention = if folded {
        retention.object(Role::literal("source records")).with(
            "circumstances",
            json!([{"kind": "duration", "quote": period}]),
        )
    } else {
        retention.object(Role::literal(period)).with(
            "circumstances",
            json!([{"kind": "scope", "quote": "source records"}, {"kind": "duration", "quote": period}]),
        )
    };
    Composition::new()
        .fact(
            Fact::new(
                text.trim_end_matches('.'),
                "require",
                "impose an obligation",
            )
            .subject(Role::resolved(
                "The records rule for Atlas",
                "records rule",
                Kind::Thing,
            ))
            .role("qualifiers", Role::named("Atlas", Kind::Thing))
            .link("content", "content")
            .at(Time::as_of("2026-12-22")),
        )
        .fact(retention)
        .name("Atlas", Kind::Thing)
        .question("How long must Atlas source records be retained?", period)
        .contrast("Who painted the lighthouse?")
}

const RETENTION: &str = "source records retention period";
const RETAINED_90_DAYS: &str =
    "The records rule for Atlas requires source records to be retained for 90 days.";
const RETAINED_7_YEARS: &str =
    "The records rule for Atlas requires source records to be retained for 7 years.";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_restated_rule_with_a_new_period_supersedes_the_old_period_in_one_cell() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(RETAINED_90_DAYS).said_on("2026-12-20"),
        &records_rule(RETAINED_90_DAYS, "90 days", false, RETENTION, "retain"),
    )
    .await
    .settled();
    // The live reply for the new period quoted the retained records as the
    // object and gave the period only as a duration beside them.
    lab.write(
        &Memory::new(RETAINED_7_YEARS).said_on("2026-12-21"),
        &records_rule(RETAINED_7_YEARS, "7 years", true, RETENTION, "retain"),
    )
    .await
    .settled();

    let atlas = lab.entity("Atlas").await.entity_id;
    let claims = lab.claims_of(atlas).await;
    let old = the_claim(&claims, "90 days");
    let new = the_claim(&claims, "7 years");
    assert_eq!(new.predicate, old.predicate, "one cell: {claims:#?}");
    assert_eq!(old.state, ClaimStateWire::Superseded, "{old:#?}");
    assert_eq!(old.superseded_by, new.statement_id, "{old:#?}");
    assert!(holds_now(new), "the new period holds now: {new:#?}");
    assert!(
        stating(&claims, "source records").is_empty(),
        "the retained records are never the period: {claims:#?}"
    );
    assert_eq!(
        stating(&claims, "7 years").len(),
        1,
        "the period files once, never again as an amount beside it: {claims:#?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_different_period_of_the_same_records_never_supersedes_the_retention_period() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(RETAINED_90_DAYS).said_on("2026-12-20"),
        &records_rule(RETAINED_90_DAYS, "90 days", false, RETENTION, "retain"),
    )
    .await
    .settled();
    let deleted = "The records rule for Atlas requires source records to be deleted after 30 days.";
    lab.write(
        &Memory::new(deleted).said_on("2026-12-21"),
        &records_rule(
            deleted,
            "30 days",
            true,
            "source records deletion period",
            "delete",
        ),
    )
    .await
    .settled();

    let atlas = lab.entity("Atlas").await.entity_id;
    let claims = lab.claims_of(atlas).await;
    let retained = the_claim(&claims, "90 days");
    let deletion = the_claim(&claims, "30 days");
    assert_ne!(retained.predicate, deletion.predicate, "{claims:#?}");
    assert!(holds_now(retained), "retention still holds: {retained:#?}");
    assert!(
        holds_now(deletion),
        "deletion holds beside it: {deletion:#?}"
    );
    lab.stop().await;
}

/// A purchasing rule naming the approver of requests above its threshold.
/// `as_value` is the shape the compose contract asks for (the governed
/// organisation holds the approval property, the approver is its value);
/// otherwise the live rule-execution shape (the approver is the subject of
/// `approve`, the organisation only a referent beside it, no property).
fn approval_rule(text: &str, approver: &str, as_value: bool) -> Composition {
    let quote = text
        .split_once(" requires ")
        .map(|(_, content)| content.trim_end_matches('.'))
        .unwrap();
    let fact = Fact::new(quote, "approve", "give formal authorization to a request")
        .modality("required")
        .at(Time::as_of("2026-12-22"));
    // A definite description of one individual ("the procurement lead").
    let party = Role::resolved(&format!("the {approver}"), approver, Kind::Person);
    let fact = if as_value {
        fact.subject(Role::named("Bluebird", Kind::Organization))
            .object(party)
            .property("approval of requests above the threshold", Values::One)
    } else {
        fact.subject(party)
            .object(Role::literal("requests above the threshold"))
            .role("qualifiers", Role::named("Bluebird", Kind::Organization))
    };
    Composition::new()
        .fact(fact)
        .name("Bluebird", Kind::Organization)
        .question(
            "Who approves Bluebird requests above the threshold?",
            approver,
        )
        .contrast("Which bus goes to the airport?")
}

const BY_CONTROLLER: &str = "The purchasing rule for Bluebird requires requests above the threshold to be approved by the regional controller.";
const BY_PROCUREMENT: &str = "The purchasing rule for Bluebird requires requests above the threshold to be approved by the procurement lead.";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_rules_new_approver_held_as_its_value_supersedes_the_old_approver() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(BY_CONTROLLER).said_on("2026-12-20"),
        &approval_rule(BY_CONTROLLER, "regional controller", true),
    )
    .await
    .settled();
    lab.write(
        &Memory::new(BY_PROCUREMENT).said_on("2026-12-21"),
        &approval_rule(BY_PROCUREMENT, "procurement lead", true),
    )
    .await
    .settled();

    let bluebird = lab.entity("Bluebird").await.entity_id;
    let controller = lab.entity("regional controller").await.entity_id;
    let procurement = lab.entity("procurement lead").await.entity_id;
    let claims = lab.claims_of(bluebird).await;
    let approved_by = |approver| {
        claims
            .iter()
            .find(|claim| object_entity(claim) == Some(approver))
            .unwrap_or_else(|| panic!("an approval claim: {claims:#?}"))
    };
    let old = approved_by(controller);
    let new = approved_by(procurement);
    assert_eq!(old.predicate, new.predicate, "{claims:#?}");
    assert_eq!(old.state, ClaimStateWire::Superseded, "{old:#?}");
    assert_eq!(old.superseded_by, new.statement_id, "{old:#?}");
    assert!(holds_now(new), "{new:#?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn approvers_stated_as_doers_with_no_property_are_never_merged_or_superseded() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(BY_CONTROLLER).said_on("2026-12-20"),
        &approval_rule(BY_CONTROLLER, "regional controller", false),
    )
    .await
    .settled();
    lab.write(
        &Memory::new(BY_PROCUREMENT).said_on("2026-12-21"),
        &approval_rule(BY_PROCUREMENT, "procurement lead", false),
    )
    .await
    .settled();

    for approver in ["regional controller", "procurement lead"] {
        let id = lab.entity(approver).await.entity_id;
        let claims = lab.claims_of(id).await;
        let approval = the_claim(&claims, "requests above the threshold");
        assert!(
            holds_now(approval),
            "an approval no property makes one-valued stays current: {approval:#?}"
        );
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_requester_of_a_rule_never_supersedes_its_approver() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(BY_CONTROLLER).said_on("2026-12-20"),
        &approval_rule(BY_CONTROLLER, "regional controller", true),
    )
    .await
    .settled();
    let submitted =
        "The purchasing rule for Bluebird requires requests above the threshold to be submitted by the team lead.";
    lab.write(
        &Memory::new(submitted).said_on("2026-12-21"),
        &Composition::new()
            .fact(
                Fact::new(
                    "requests above the threshold to be submitted by the team lead",
                    "submit",
                    "hand in a request for a decision",
                )
                .subject(Role::named("Bluebird", Kind::Organization))
                .object(Role::resolved("the team lead", "team lead", Kind::Person))
                .property("submission of requests above the threshold", Values::One)
                .modality("required")
                .at(Time::as_of("2026-12-22")),
            )
            .name("Bluebird", Kind::Organization)
            .question(
                "Who submits Bluebird requests above the threshold?",
                "team lead",
            )
            .contrast("Which bus goes to the airport?"),
    )
    .await
    .settled();

    let bluebird = lab.entity("Bluebird").await.entity_id;
    let controller = lab.entity("regional controller").await.entity_id;
    let lead = lab.entity("team lead").await.entity_id;
    let claims = lab.claims_of(bluebird).await;
    for (party, role) in [(controller, "approver"), (lead, "requester")] {
        let claim = claims
            .iter()
            .find(|claim| object_entity(claim) == Some(party))
            .unwrap_or_else(|| panic!("the {role}: {claims:#?}"));
        assert!(holds_now(claim), "the {role} holds now: {claim:#?}");
    }
    lab.stop().await;
}
