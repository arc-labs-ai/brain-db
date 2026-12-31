//! Who a stored claim binds is decided by Brain at write, from the source's
//! declared roles and the holding's kinds:
//!
//! - "I" with no declared speaker names no entity. The fact is listed as a
//!   statement about the words "I" while its source is live.
//! - A holding that violates the range the schema declares for
//!   `brain:holds` ("Writing holds Jivara": a thing holding a person) files no
//!   holding, while its assertion stays stored and a thing still holds its
//!   parts ("the tart holds raspberries").
//! - A fact the composer labels asked asserts nothing about the one it asks:
//!   it files no claim, while the same exchange's statements still do.

use brain_metadata::schema::predicate::OpenPredicateName;
use brain_protocol::{EvidenceRefWire, StatementKindWire, StatementObjectWire, StatementValueWire};

use crate::harness::{object_entity, Composition, Fact, Kind, Lab, Memory, Role, Setup};

const HOLDS: &str = "brain:holds";
const REPAIRS: &str = "brain_derivation_binding_repairs_total";
const REFUSED: &str = "brain_derivation_claims_refused_total";

fn person(name: &str) -> Role {
    Role::named(name, Kind::Person)
}

/// Words the composer labels as referring to `reference`.
fn labelled(quote: &str, reference: &str) -> Role {
    Role::raw(serde_json::json!({"quote": quote, "ref": reference}))
}

/// The thing `quote` names by itself, or describes as `description`.
fn thing(quote: &str, description: &str) -> Role {
    if quote == description {
        Role::named(quote, Kind::Thing)
    } else {
        Role::described(quote, description)
    }
}

/// The number of `brain:holds` claims of `holder` about `held`.
async fn holdings(lab: &mut Lab, holder: &str, held: &str) -> usize {
    let holder = lab.entity(holder).await.entity_id;
    let held = lab.entity(held).await.entity_id;
    lab.statements()
        .await
        .iter()
        .filter(|statement| {
            statement.predicate == HOLDS
                && statement.subject == holder
                && object_entity(statement) == Some(held)
        })
        .count()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_holding_violating_the_declared_range_files_no_holding_and_keeps_its_assertion() {
    let mut lab = Lab::boot(Setup::default()).await;
    let before = lab
        .metric(REPAIRS, "repair=\"holding_range_violated\"")
        .await;
    let violating = lab
        .write(
            &Memory::new("Writing holds Jivara.").said_on("2022-04-01"),
            &Composition::new()
                .fact(
                    Fact::new("Writing holds Jivara", "hold", "keep in a state")
                        .subject(Role::named("Writing", Kind::Thing))
                        .object(person("Jivara"))
                        .holding(),
                )
                .name("Writing", Kind::Thing)
                .name("Jivara", Kind::Person),
        )
        .await
        .settled();
    assert_eq!(
        lab.assertions(violating.memory).await.len(),
        1,
        "the violating assertion stays stored"
    );
    lab.write(
        &Memory::new("The tart holds raspberries.").said_on("2022-04-02"),
        &Composition::new()
            .fact(
                Fact::new("The tart holds raspberries", "hold", "contain")
                    .subject(thing("The tart", "tart"))
                    .object(thing("raspberries", "raspberries"))
                    .holding(),
            )
            .name("tart", Kind::Thing)
            .name("raspberries", Kind::Thing),
    )
    .await
    .settled();
    assert_eq!(holdings(&mut lab, "Writing", "Jivara").await, 0);
    assert_eq!(holdings(&mut lab, "tart", "raspberries").await, 1);
    let after = lab
        .metric(REPAIRS, "repair=\"holding_range_violated\"")
        .await;
    assert!(after > before, "the range violation is counted");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn first_person_words_with_no_declared_speaker_bind_no_one_and_file_a_statement_about_the_words(
) {
    let mut lab = Lab::boot(Setup::default().alone()).await;
    let before = lab.metric(REFUSED, "check=\"unbound\"").await;
    let written = lab
        .write(
            &Memory::new("I paid the rent today.").said_on("2022-04-04"),
            &Composition::new().fact(
                Fact::new("I paid the rent", "pay", "give money owed")
                    .subject(labelled("I", "speaker"))
                    .object(Role::literal("the rent")),
            ),
        )
        .await
        .settled();
    let listed = lab.statements().await;
    let [statement] = listed.as_slice() else {
        panic!("one statement about the words \"I\": {listed:?}");
    };
    assert_eq!(statement.flags & 4, 4, "the subject is literal");
    assert!(lab.entities().await.is_empty(), "the words name no entity");
    let predicate = OpenPredicateName::new("pay", "give money owed");
    assert_eq!(statement.predicate, format!("brain:{}", predicate.as_str()));
    assert_eq!(statement.kind, StatementKindWire::Event);
    assert_eq!(
        statement.object,
        StatementObjectWire::Value(StatementValueWire::Text("the rent".into()))
    );
    assert_eq!(
        statement.evidence,
        EvidenceRefWire::Inline(vec![written.memory.to_be_bytes()])
    );
    assert_eq!(
        written.extracted(),
        Some((0, 1)),
        "the fact files one statement, about the words \"I\""
    );
    assert_eq!(
        lab.metric(REFUSED, "check=\"unbound\"").await,
        before,
        "a fact filing a statement about its words is not refused as unbound"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_asked_fact_files_no_claim_about_the_one_it_asks_and_a_statement_still_does() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new("What about you – any shop builds you're working on?")
            .turn("Jivara", "Velk")
            .said_on("2022-04-05"),
        &Composition::new().fact(
            Fact::new(
                "any shop builds you're working on",
                "work on",
                "be busy with",
            )
            .subject(labelled("you", "addressee"))
            .object(Role::literal("any shop builds"))
            .holding()
            .modality("asked"),
        ),
    )
    .await
    .settled();
    let velk = lab.entity("Velk").await.entity_id;
    assert!(
        lab.claims_of(velk).await.is_empty(),
        "a question asserts nothing about Velk"
    );
    lab.write(
        &Memory::new("I'm working on a manuscript.")
            .turn("Velk", "Jivara")
            .said_on("2022-04-06"),
        &Composition::new()
            .fact(
                Fact::new("I'm working on a manuscript", "work on", "be busy with")
                    .subject(labelled("I", "speaker"))
                    .object(thing("a manuscript", "manuscript")),
            )
            .name("manuscript", Kind::Thing),
    )
    .await
    .settled();
    assert_eq!(
        lab.claims_of(velk).await.len(),
        1,
        "Velk's own statement is filed"
    );
    lab.stop().await;
}
