//! A composed holder or a stated holding is stored as a `brain:holds` claim of
//! the holder, and a composed class tags the entity it names.
//!
//! - "my turtles" in Nate's turn → Nate holds the turtles, affirmed, actual;
//!   the turtles carry the class "turtle".
//! - "Nate's dog" → Nate holds the dog; whoever walks it holds nothing.
//! - "I have two turtles" (a stated holding) → the speaker holds them, with
//!   the fact's polarity: "I don't have a dog" files a denied holding.
//! - "I never fed your dog" → the addressee holds the dog, affirmed: a
//!   possessive is presupposed whatever the fact denies.
//! - "I plan to get a dog" stated as a holding → the holding keeps the
//!   fact's intended modality.
//! - Organizations hold too: "Acme's subsidiary Globex" → Acme holds Globex;
//!   "Initech owns the Riverside warehouse" → Initech holds the warehouse.
//! - The possessor is kept wherever the fact places it, in any language:
//!   "Nate's dog", "the dog of Nate", "el perro de Nate" and "犬はネイトの"
//!   each file Nate (ネイト) holding the dog.
//! - A holder that is absent, garbled, quoted outside its fact or quoting
//!   another role's words stores no holding; the fact is stored exactly as
//!   without it.
//! - A recalled holding carries its holder, relation class, entity value with
//!   its classes, currency and citing memories; a cue binding a holder and a
//!   class returns the holder's members as a set, one member per value, and a
//!   large set keeps its exact total within one response payload.

use brain_core::nodes::{Modality, Polarity};
use brain_protocol::ops::memory::{
    encoded_len, ClaimCurrencyWire, ClaimValueWire, HitClaim, RelationClassWire,
    SetReadingKindWire, SetView,
};
use brain_protocol::ops::statement::StatementView;

use crate::harness::{
    is_affirmed, is_current, object_entity, Composition, Fact, Kind, Lab, Memory, Recalled, Role,
    Setup,
};

/// The system predicate holdings are filed under.
const HOLDS: &str = "brain:holds";

const MY_TURTLES: &str = "I took my turtles to the lake this morning.";
const NATES_DOG: &str = "Joanna walked Nate's dog in the park.";
const TWO_TURTLES: &str = "I have two turtles at home.";
const GOT_DOG: &str = "I got a dog last week.";
const GOT_CAT: &str = "I got a cat as well.";
const NO_DOG: &str = "I don't have a dog.";
const NEVER_FED: &str = "I never fed your dog.";
const PLANNED_DOG: &str = "I plan to get a dog next spring.";
const SUBSIDIARY: &str = "Acme's subsidiary Globex reported record revenue.";
const WAREHOUSE: &str = "Initech owns the Riverside warehouse.";

fn person(name: &str) -> Role {
    Role::named(name, Kind::Person)
}

fn organization(name: &str) -> Role {
    Role::named(name, Kind::Organization)
}

/// The speaker, as a fact in their own words fills a role with them.
fn speaker(quote: &str) -> Role {
    Role::raw(serde_json::json!({"quote": quote, "ref": "speaker"}))
}

/// The thing `quote` describes, named `name`, of class `class`.
fn described(quote: &str, name: &str, class: &str) -> Role {
    Role::resolved(quote, name, Kind::Thing).class(class)
}

/// Every `brain:holds` claim of the space.
async fn holdings(lab: &mut Lab) -> Vec<StatementView> {
    lab.statements()
        .await
        .into_iter()
        .filter(|statement| statement.predicate == HOLDS)
        .collect()
}

/// The space's `brain:holds` claims of `holder` about the entity `held`.
async fn holdings_of(lab: &mut Lab, holder: [u8; 16], held: [u8; 16]) -> Vec<StatementView> {
    holdings(lab)
        .await
        .into_iter()
        .filter(|statement| statement.subject == holder && object_entity(statement) == Some(held))
        .collect()
}

/// The one affirmed, current holding of `holder` about `held`.
async fn affirmed_holding(lab: &mut Lab, holder: &str, held: &str) -> StatementView {
    let holder_id = lab.entity(holder).await.entity_id;
    let held_id = lab.entity(held).await.entity_id;
    let found = holdings_of(lab, holder_id, held_id).await;
    assert_eq!(
        found.len(),
        1,
        "{holder} holds {held} once: {found:?}\nall: {:?}",
        lab.statements()
            .await
            .iter()
            .map(|statement| (
                &statement.predicate,
                &statement.subject_caption,
                &statement.object
            ))
            .collect::<Vec<_>>()
    );
    let holding = found.into_iter().next().expect("one holding");
    assert!(is_affirmed(&holding), "{holding:?}");
    assert!(is_current(&holding), "{holding:?}");
    holding
}

/// The holding claims `recalled` carries on its hits.
fn recalled_holdings(recalled: &Recalled) -> Vec<&HitClaim> {
    recalled
        .frame
        .memories
        .iter()
        .flat_map(|hit| hit.claims.iter())
        .filter(|claim| claim.relation.class == RelationClassWire::Holding)
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn my_turtles_in_a_speakers_turn_files_the_speaker_holding_the_turtles_of_class_turtle() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(MY_TURTLES)
            .turn("Nate", "Joanna")
            .said_on("2022-03-01"),
        &Composition::new()
            .fact(
                Fact::new("I took my turtles to the lake", "take", "bring along")
                    .subject(speaker("I"))
                    .object(
                        described("my turtles", "turtles", "turtle").held_by("my", "speaker", None),
                    ),
            )
            .name("turtles", Kind::Thing)
            .question("Where did Nate take his turtles?", "to the lake")
            .contrast("What did Joanna write?"),
    )
    .await
    .settled();
    affirmed_holding(&mut lab, "Nate", "turtles").await;
    let turtles = lab.entity("turtles").await.entity_id;
    let recalled = lab.recall("Which turtles does Nate have?").await;
    let claims = recalled_holdings(&recalled);
    let claim = claims
        .iter()
        .find(|claim| {
            matches!(&claim.value, ClaimValueWire::Entity { entity, .. } if entity.id == turtles)
        })
        .unwrap_or_else(|| panic!("the turtles holding is recalled: {:?}", recalled.frame));
    let ClaimValueWire::Entity { classes, .. } = &claim.value else {
        unreachable!("matched an entity value");
    };
    assert_eq!(classes.to_vec(), ["turtle"], "{claim:?}");
    assert_eq!(claim.polarity, Polarity::Positive, "{claim:?}");
    assert_eq!(claim.modality, Modality::Actual, "{claim:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_named_possessor_holds_the_dog_and_the_one_walking_it_holds_nothing() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(NATES_DOG).said_on("2022-03-02"),
        &Composition::new()
            .fact(
                Fact::new("Joanna walked Nate's dog", "walk", "take for a walk")
                    .subject(person("Joanna"))
                    .object(described("Nate's dog", "dog", "dog").held_by(
                        "Nate's",
                        "named",
                        Some("Nate"),
                    )),
            )
            .name("Joanna", Kind::Person)
            .name("Nate", Kind::Person)
            .name("dog", Kind::Thing)
            .question("Whose dog did Joanna walk?", "Nate's dog")
            .contrast("What did Nate write?"),
    )
    .await
    .settled();
    affirmed_holding(&mut lab, "Nate", "dog").await;
    let joanna = lab.entity("Joanna").await.entity_id;
    let dog = lab.entity("dog").await.entity_id;
    assert!(
        holdings_of(&mut lab, joanna, dog).await.is_empty(),
        "walking a dog is no holding of it"
    );
    assert!(
        !lab.claims_between(joanna, dog).await.is_empty(),
        "the walk itself is stored"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stated_holding_files_the_speaker_holding_with_the_facts_polarity() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(TWO_TURTLES)
            .turn("Nate", "Joanna")
            .said_on("2022-03-03"),
        &Composition::new()
            .fact(
                Fact::new("I have two turtles", "have", "own")
                    .subject(speaker("I"))
                    .object(described("two turtles", "turtles", "turtle"))
                    .holding(),
            )
            .name("turtles", Kind::Thing)
            .question("How many turtles does Nate have?", "two")
            .contrast("What did Joanna write?"),
    )
    .await
    .settled();
    lab.write(
        &Memory::new(NO_DOG)
            .turn("Nate", "Joanna")
            .said_on("2022-03-04"),
        &Composition::new()
            .fact(
                Fact::new("I don't have a dog", "have", "own")
                    .subject(speaker("I"))
                    .object(described("a dog", "dog", "dog"))
                    .negative()
                    .holding(),
            )
            .name("dog", Kind::Thing)
            .question("Does Nate have a dog?", "no")
            .contrast("What did Joanna write?"),
    )
    .await
    .settled();
    affirmed_holding(&mut lab, "Nate", "turtles").await;
    let nate = lab.entity("Nate").await.entity_id;
    let dog = lab.entity("dog").await.entity_id;
    let denied = holdings_of(&mut lab, nate, dog).await;
    assert_eq!(denied.len(), 1, "{denied:?}");
    assert!(!is_affirmed(&denied[0]), "a denied holding: {denied:?}");
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_second_thing_held_never_contests_or_retires_the_first() {
    let mut lab = Lab::boot(Setup::default()).await;
    for (text, quote, name, day) in [
        (TWO_TURTLES, "I have two turtles", "turtles", "2022-03-03"),
        (GOT_DOG, "I got a dog", "dog", "2022-03-03"),
        (GOT_CAT, "I got a cat", "cat", "2022-05-10"),
    ] {
        let object = match name {
            "turtles" => described("two turtles", "turtles", "turtle"),
            "dog" => described("a dog", "dog", "dog"),
            _ => described("a cat", "cat", "cat"),
        };
        lab.write(
            &Memory::new(text).turn("Nate", "Joanna").said_on(day),
            &Composition::new()
                .fact(
                    Fact::new(quote, "have", "own")
                        .subject(speaker("I"))
                        .object(object)
                        .holding(),
                )
                .name(name, Kind::Thing)
                .question("What pets does Nate have?", name)
                .contrast("What did Joanna write?"),
        )
        .await
        .settled();
    }
    for held in ["turtles", "dog", "cat"] {
        affirmed_holding(&mut lab, "Nate", held).await;
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn your_dog_in_a_denied_fact_still_files_the_addressee_holding_the_dog_affirmed() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(NEVER_FED)
            .turn("Joanna", "Nate")
            .said_on("2022-03-05"),
        &Composition::new()
            .fact(
                Fact::new("I never fed your dog", "feed", "give food to")
                    .subject(speaker("I"))
                    .object(described("your dog", "dog", "dog").held_by("your", "addressee", None))
                    .negative(),
            )
            .name("dog", Kind::Thing)
            .question("Did Joanna feed Nate's dog?", "never")
            .contrast("What did Nate write?"),
    )
    .await
    .settled();
    affirmed_holding(&mut lab, "Nate", "dog").await;
    let joanna = lab.entity("Joanna").await.entity_id;
    let dog = lab.entity("dog").await.entity_id;
    assert!(holdings_of(&mut lab, joanna, dog).await.is_empty());
    let fed = lab.claims_between(joanna, dog).await;
    assert!(
        !fed.is_empty() && fed.iter().all(|claim| !is_affirmed(claim)),
        "the feeding stays denied: {fed:?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_holding_stated_only_as_a_plan_keeps_the_intended_modality() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(PLANNED_DOG)
            .turn("Nate", "Joanna")
            .said_on("2022-03-06"),
        &Composition::new()
            .fact(
                Fact::new("I plan to get a dog", "get", "acquire")
                    .subject(speaker("I"))
                    .object(described("a dog", "dog", "dog"))
                    .modality("intended")
                    .holding(),
            )
            .name("dog", Kind::Thing)
            .question("What does Nate plan to get?", "a dog")
            .contrast("What did Joanna write?"),
    )
    .await
    .settled();
    let nate = lab.entity("Nate").await.entity_id;
    let dog = lab.entity("dog").await.entity_id;
    let planned = holdings_of(&mut lab, nate, dog).await;
    assert_eq!(planned.len(), 1, "{planned:?}");
    let recalled = lab.recall("Which dog does Nate have?").await;
    let claims = recalled_holdings(&recalled);
    assert!(!claims.is_empty(), "{:?}", recalled.frame);
    for claim in claims {
        assert_eq!(claim.modality, Modality::Intended, "{claim:?}");
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn organizations_hold_their_subsidiaries_and_facilities() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new(SUBSIDIARY).said_on("2023-04-01"),
        &Composition::new()
            .fact(
                Fact::new(
                    "Acme's subsidiary Globex reported record revenue",
                    "report",
                    "announce a result",
                )
                .subject(
                    Role::resolved("Acme's subsidiary Globex", "Globex", Kind::Organization)
                        .class("subsidiary")
                        .held_by("Acme's", "named", Some("Acme")),
                )
                .object(Role::literal("record revenue")),
            )
            .name("Acme", Kind::Organization)
            .name("Globex", Kind::Organization)
            .question("What did Globex report?", "record revenue")
            .contrast("Who owns the Riverside warehouse?"),
    )
    .await
    .settled();
    lab.write(
        &Memory::new(WAREHOUSE).said_on("2023-04-02"),
        &Composition::new()
            .fact(
                Fact::new("Initech owns the Riverside warehouse", "own", "possess")
                    .subject(organization("Initech"))
                    .object(Role::named("Riverside warehouse", Kind::Place).class("warehouse"))
                    .holding(),
            )
            .name("Initech", Kind::Organization)
            .name("Riverside warehouse", Kind::Place)
            .question("What does Initech own?", "the Riverside warehouse")
            .contrast("What did Globex report?"),
    )
    .await
    .settled();
    affirmed_holding(&mut lab, "Acme", "Globex").await;
    affirmed_holding(&mut lab, "Initech", "Riverside warehouse").await;
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_possessor_before_after_or_apart_from_the_held_words_files_its_holding_in_each_language()
{
    // (memory, fact, held words, held name, holder words, holder name)
    for (text, fact, held, thing, holder, owner) in [
        (
            "Joanna walked Nate's dog.",
            "Joanna walked Nate's dog",
            "Nate's dog",
            "dog",
            "Nate's",
            "Nate",
        ),
        (
            "Joanna walked the dog of Nate.",
            "Joanna walked the dog of Nate",
            "the dog",
            "dog",
            "Nate",
            "Nate",
        ),
        (
            "Joanna paseó el perro de Nate.",
            "Joanna paseó el perro de Nate",
            "el perro",
            "perro",
            "Nate",
            "Nate",
        ),
        (
            "犬はネイトのです。",
            "犬はネイトのです",
            "犬",
            "犬",
            "ネイト",
            "ネイト",
        ),
    ] {
        let dog = described(held, thing, "dog").held_by(holder, "named", Some(owner));
        // The walk in the chats; the predicative "the dog is ネイト's" holds
        // the dog as its subject.
        let fact = if text.contains("Joanna") {
            Fact::new(fact, "walk", "take for a walk")
                .subject(person("Joanna"))
                .object(dog)
        } else {
            Fact::new(fact, "belong", "be the property of").subject(dog)
        };
        let mut lab = Lab::boot(Setup::default()).await;
        lab.write(
            &Memory::new(text).said_on("2022-03-02"),
            &Composition::new()
                .fact(fact)
                .name("Joanna", Kind::Person)
                .name(owner, Kind::Person)
                .name(thing, Kind::Thing)
                .question("Whose dog is it?", holder)
                .contrast("Where does Diego live?"),
        )
        .await
        .settled();
        affirmed_holding(&mut lab, owner, thing).await;
        lab.stop().await;
    }
}

/// "Omar fixed the boat" with the object's holder as `holder`.
fn boat_fixed(
    holder: Option<serde_json::Value>,
    holding: Option<serde_json::Value>,
) -> Composition {
    let mut boat = Role::resolved("the boat", "boat", Kind::Thing);
    if let Some(holder) = holder {
        boat = boat.with("holder", holder);
    }
    let mut fact = Fact::new("Omar fixed the boat", "fix", "repair")
        .subject(person("Omar"))
        .object(boat);
    if let Some(holding) = holding {
        fact = fact.with("holding", holding);
    }
    Composition::new()
        .fact(fact)
        .name("Omar", Kind::Person)
        .name("Leah", Kind::Person)
        .name("boat", Kind::Thing)
        .question("What did Omar fix?", "the boat")
        .contrast("Where does Diego live?")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_absent_garbled_outside_or_participant_holder_stores_the_fact_and_no_holding() {
    let text = "Leah said Omar fixed the boat.";
    for (case, composition) in [
        ("absent", boat_fixed(None, None)),
        (
            "garbled",
            boat_fixed(
                Some(serde_json::json!("Leah")),
                Some(serde_json::json!("yes")),
            ),
        ),
        (
            "outside its fact",
            boat_fixed(
                Some(serde_json::json!({"quote": "Leah", "ref": "named", "name": "Leah"})),
                None,
            ),
        ),
        (
            "another role's words",
            boat_fixed(
                Some(serde_json::json!({"quote": "Omar", "ref": "named", "name": "Omar"})),
                None,
            ),
        ),
    ] {
        let mut lab = Lab::boot(Setup::default()).await;
        lab.write(&Memory::new(text).said_on("2023-06-01"), &composition)
            .await
            .settled();
        let omar = lab.entity("Omar").await.entity_id;
        let boat = lab.entity("boat").await.entity_id;
        assert!(
            holdings(&mut lab).await.is_empty(),
            "{case}: no holding is stored"
        );
        let fixed = lab.claims_between(omar, boat).await;
        assert!(
            fixed
                .iter()
                .any(|claim| is_affirmed(claim) && is_current(claim)),
            "{case}: the fact is stored as without a holder: {fixed:?}"
        );
        lab.stop().await;
    }
}

/// Nate keeps `count` turtles named in one memory each, every one marked
/// "my <name>" and of class "turtle".
async fn named_turtles(count: usize) -> Lab {
    let mut lab = Lab::boot(Setup::default()).await;
    for index in 0..count {
        let name = format!("Shell{index}");
        let text = format!("I fed my turtle {name} this morning.");
        let quote = format!("my turtle {name}");
        let composition = Composition::new()
            .fact(
                Fact::new(&format!("I fed my turtle {name}"), "feed", "give food to")
                    .subject(speaker("I"))
                    .object(
                        Role::resolved(&quote, &name, Kind::Thing)
                            .class("turtle")
                            .held_by("my", "speaker", None),
                    ),
            )
            .name(&name, Kind::Thing)
            .question("Which turtle did Nate feed?", &name)
            .contrast("What did Joanna write?");
        lab.write(
            &Memory::new(text)
                .turn("Nate", "Joanna")
                .said_on("2022-04-01"),
            &composition,
        )
        .await
        .settled();
    }
    lab
}

/// The frame's set of `holder` with a kept class span.
fn class_set(recalled: &Recalled, holder: [u8; 16]) -> &SetView {
    recalled
        .frame
        .sets
        .iter()
        .find(|set| {
            set.holder().id == holder
                && set.spans().iter().any(|span| {
                    !span.relaxed
                        && span
                            .readings
                            .iter()
                            .any(|reading| reading.kind == SetReadingKindWire::Class)
                })
        })
        .unwrap_or_else(|| panic!("Nate's turtles set: {:?}", recalled.frame.sets))
}

fn omitted_evidence(recalled: &Recalled) -> usize {
    recalled
        .frame
        .trace
        .as_ref()
        .map_or(0, |trace| trace.diagnostics.omitted_evidence.len())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_cue_binding_a_holder_and_a_class_returns_the_holders_members_as_a_current_sourced_set() {
    let mut lab = named_turtles(2).await;
    let nate = lab.entity("Nate").await.entity_id;
    let recalled = lab.recall("Which turtles does Nate have?").await;
    let set = class_set(&recalled, nate);
    assert!(set
        .spans()
        .iter()
        .flat_map(|span| &span.readings)
        .any(|reading| reading.label == "turtle"));
    assert_eq!(set.truncation(), None);
    assert_eq!(set.total() as usize, set.members().len());
    // A member is a value: each turtle is one member, whether told through
    // its feeding, its holding or both.
    let mut turtles: Vec<[u8; 16]> = set
        .members()
        .iter()
        .filter_map(|member| match &member.claim().value {
            ClaimValueWire::Entity { entity, .. } => Some(entity.id),
            _ => None,
        })
        .collect();
    turtles.sort_unstable();
    assert_eq!(turtles.len(), 2, "{set:?}");
    turtles.dedup();
    assert_eq!(turtles.len(), 2, "one member per turtle: {set:?}");
    for member in set.members() {
        assert_eq!(
            member.claim().currency,
            ClaimCurrencyWire::Current,
            "{member:?}"
        );
        assert_eq!(member.claim().sources.count(), 1, "{member:?}");
        assert_eq!(member.occurrences().len(), 1, "{member:?}");
    }
    assert_eq!(omitted_evidence(&recalled), 0);
    for turtle in ["Shell0", "Shell1"] {
        affirmed_holding(&mut lab, "Nate", turtle).await;
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_large_set_keeps_its_exact_total_within_one_payload_and_is_never_omitted() {
    let count = 34;
    let mut lab = named_turtles(count).await;
    let nate = lab.entity("Nate").await.entity_id;
    let recalled = lab.recall("Which turtles does Nate have?").await;
    let set = class_set(&recalled, nate);
    assert_eq!(set.total() as usize, count, "{}", set.total());
    assert!(set.members().len() <= count);
    assert_eq!(
        set.truncation().is_none(),
        set.members().len() == count,
        "a listing is marked exactly when it is short"
    );
    let mut rest = recalled.frame.clone();
    rest.sets = Default::default();
    assert!(
        encoded_len(&rest)
            + encoded_len(&recalled.frame.sets)
            + brain_ops::handlers::recall::RECALL_ENVELOPE_RESERVE_BYTES
            <= brain_protocol::MAX_PAYLOAD_BYTES,
        "the frame with its sets fits one payload"
    );
    assert_eq!(omitted_evidence(&recalled), 0);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_recalled_holding_names_its_holder_and_the_memories_citing_it() {
    let mut lab = named_turtles(1).await;
    let nate = lab.entity("Nate").await.entity_id;
    let shell = lab.entity("Shell0").await.entity_id;
    let recalled = lab.recall("Which turtles does Nate have?").await;
    let claim = recalled_holdings(&recalled)
        .into_iter()
        .find(|claim| {
            matches!(&claim.value, ClaimValueWire::Entity { entity, .. } if entity.id == shell)
        })
        .unwrap_or_else(|| panic!("Nate's holding of Shell0 is recalled: {:?}", recalled.frame));
    assert_eq!(claim.holder.as_ref().map(|holder| holder.id), Some(nate));
    assert_eq!(claim.currency, ClaimCurrencyWire::Current);
    assert_eq!(claim.sources.count(), 1);
    assert_eq!(claim.sources.first().len(), 1);
    assert_eq!(
        Some(claim.sources.first()[0].memory_id),
        recalled.ids().first().copied()
    );
    lab.stop().await;
}
