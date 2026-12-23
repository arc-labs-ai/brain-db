//! Who a stored claim binds is decided by Brain at write, not taken from the
//! composer's labels:
//!
//! - "I" and "my" bind the turn's speaker, whatever reference label the
//!   composer gave them; a contradicted label is counted.
//! - "I" with no declared speaker binds no one: the fact files no claim and
//!   counts as unbound.
//! - A thing never holds a person ("Writing holds Joanna"), while a thing
//!   still holds its parts ("the tart holds raspberries").
//! - A question asserts nothing about the one it asks: it files no claim,
//!   while the same exchange's statements still do.

use crate::harness::{object_entity, Composition, Fact, Kind, Lab, Memory, Role, Setup};

const HOLDS: &str = "brain:holds";
const REPAIRS: &str = "brain_derivation_binding_repairs_total";
const UNBOUND: &str = "brain_derivation_claims_unbound_total";

fn person(name: &str) -> Role {
    Role::named(name, Kind::Person)
}

/// Words the composer labels as referring to `reference`.
fn labelled(quote: &str, reference: &str) -> Role {
    Role::raw(serde_json::json!({"quote": quote, "ref": reference}))
}

fn thing(quote: &str, name: &str) -> Role {
    Role::resolved(quote, name, Kind::Thing)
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
async fn a_thing_never_holds_a_person_while_a_thing_still_holds_its_parts() {
    let mut lab = Lab::boot(Setup::default()).await;
    let before = lab
        .metric(REPAIRS, "repair=\"holding_dropped_non_agent_holder\"")
        .await;
    lab.write(
        &Memory::new("Writing holds Joanna.").said_on("2022-04-01"),
        &Composition::new()
            .fact(
                Fact::new("Writing holds Joanna", "hold", "keep in a state")
                    .subject(Role::named("Writing", Kind::Thing))
                    .object(person("Joanna"))
                    .holding(),
            )
            .name("Writing", Kind::Thing)
            .name("Joanna", Kind::Person),
    )
    .await
    .settled();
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
    assert_eq!(holdings(&mut lab, "Writing", "Joanna").await, 0);
    assert_eq!(holdings(&mut lab, "tart", "raspberries").await, 1);
    let after = lab
        .metric(REPAIRS, "repair=\"holding_dropped_non_agent_holder\"")
        .await;
    assert!(after > before, "the dropped holding is counted");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn first_person_words_bind_the_speaker_even_when_the_label_names_the_addressee() {
    let mut lab = Lab::boot(Setup::default()).await;
    let before = lab
        .metric(REPAIRS, "repair=\"deixis_label_overruled\"")
        .await;
    lab.write(
        &Memory::new("I adopted a dog last week.")
            .turn("Joanna", "Nate")
            .said_on("2022-04-03"),
        &Composition::new()
            .fact(
                Fact::new("I adopted a dog", "adopt", "take into one's home")
                    .subject(labelled("I", "addressee"))
                    .object(thing("a dog", "dog")),
            )
            .name("dog", Kind::Thing),
    )
    .await
    .settled();
    let joanna = lab.entity("Joanna").await.entity_id;
    let nate = lab.entity("Nate").await.entity_id;
    assert_eq!(lab.claims_of(joanna).await.len(), 1, "the speaker adopted");
    assert!(
        lab.claims_of(nate).await.is_empty(),
        "the addressee did not"
    );
    let after = lab
        .metric(REPAIRS, "repair=\"deixis_label_overruled\"")
        .await;
    assert!(after > before, "the overruled label is counted");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn first_person_words_with_no_declared_speaker_file_no_claim_and_count_as_unbound() {
    let mut lab = Lab::boot(Setup::default()).await;
    let before = lab.metric(UNBOUND, "").await;
    lab.write(
        &Memory::new("I paid the rent today.").said_on("2022-04-04"),
        &Composition::new().fact(
            Fact::new("I paid the rent", "pay", "give money owed")
                .subject(labelled("I", "speaker"))
                .object(Role::literal("the rent")),
        ),
    )
    .await
    .settled();
    assert!(lab.statements().await.is_empty(), "no one paid on record");
    assert!(
        lab.metric(UNBOUND, "").await > before,
        "the claim is unbound"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_question_files_no_claim_about_the_one_it_asks_and_a_statement_still_does() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new("What about you – any projects you're working on?")
            .turn("Joanna", "Nate")
            .said_on("2022-04-05"),
        &Composition::new().fact(
            Fact::new("any projects you're working on", "work on", "be busy with")
                .subject(labelled("you", "addressee"))
                .object(Role::literal("any projects"))
                .holding(),
        ),
    )
    .await
    .settled();
    let nate = lab.entity("Nate").await.entity_id;
    assert!(
        lab.claims_of(nate).await.is_empty(),
        "a question asserts nothing about Nate"
    );
    lab.write(
        &Memory::new("I'm working on a screenplay.")
            .turn("Nate", "Joanna")
            .said_on("2022-04-06"),
        &Composition::new()
            .fact(
                Fact::new("I'm working on a screenplay", "work on", "be busy with")
                    .subject(labelled("I", "speaker"))
                    .object(thing("a screenplay", "screenplay")),
            )
            .name("screenplay", Kind::Thing),
    )
    .await
    .settled();
    assert_eq!(
        lab.claims_of(nate).await.len(),
        1,
        "Nate's own statement is filed"
    );
    lab.stop().await;
}
