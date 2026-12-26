//! References: words that point at a referent instead of naming it, and
//! names the composer gives without a kind.
//!
//! Guarantees: a memory of a session is composed with the turns its session
//! held just before it, oldest first, so a pronoun in a later turn ("I've had
//! her for 3 years") takes the name an earlier turn spelled ("Shelly"); a
//! memory of another session is offered none. A pro-form the composer names
//! by its own words ("They" named `They`), or by a name no turn spells, never
//! becomes an entity. A name the composer gives no referent kind becomes an
//! entity only when the space already knows it; otherwise the words stay a
//! literal of the fact. A detector's or composer's `person` stands only for
//! a name the writing grounds as one individual's: a pronoun or a word for
//! several people ("They", "friends", "people") stays words however they
//! label it. A thing the conversation names and then refers back to by
//! other words ("The turtles … both") is an entity. Whatever the composer
//! returns, the write settles and the memory stays recallable by its own
//! words.

use serde_json::json;

use crate::harness::{Composition, Fact, Kind, Lab, Memory, Role, Setup};

/// An earlier turn naming the referent a later turn points back to.
const PHOTO: &str = "Here's a photo of my turtle Shelly, Joanna!";
/// The later turn, which names nothing itself.
const YEARS: &str = "I've had her for 3 years.";
/// Two sessions of one space.
const SESSION: u64 = 7;
const OTHER_SESSION: u64 = 8;

/// The earlier turn's composition: Shelly, as words of the photo fact.
fn photo() -> Composition {
    Composition::new().fact(
        Fact::new(
            "Here's a photo of my turtle Shelly",
            "show",
            "present a picture",
        )
        .object(Role::literal("a photo of my turtle Shelly")),
    )
}

/// The later turn's composition: `her` stands in for `name`.
fn years(name: &str) -> Composition {
    Composition::new().fact(
        Fact::new("I've had her for 3 years", "have", "keep as one's own").object(Role::pro_form(
            "her",
            name,
            Kind::Thing,
        )),
    )
}

/// The object role value of the memory's one stored fact, when it has one.
async fn object_of(lab: &mut Lab, memory: u128) -> Option<serde_json::Value> {
    let assertions = lab.assertions(memory).await;
    assert_eq!(assertions.len(), 1, "one fact is stored: {assertions:?}");
    assertions[0]["roles"]
        .as_array()?
        .iter()
        .find(|role| role["slot"] == "object")
        .map(|role| role["value"].clone())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pronoun_takes_the_name_an_earlier_turn_of_its_session_spells() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(&Memory::new(PHOTO).session(SESSION), &photo())
        .await
        .settled();
    let written = lab
        .write(&Memory::new(YEARS).session(SESSION), &years("Shelly"))
        .await
        .settled();

    let offered = lab
        .composer
        .preceding_turns_for(YEARS)
        .expect("the later turn is composed with its session's earlier turn");
    assert_eq!(offered, json!([{"speaker": null, "text": PHOTO}]));
    assert!(
        lab.composer.preceding_turns_for(PHOTO).is_none(),
        "the first turn of a session has nothing before it"
    );
    let shelly = lab.entity("Shelly").await;
    assert_eq!(shelly.kind.as_deref(), Some(Kind::Thing.key()));
    let object = object_of(&mut lab, written.memory).await;
    assert!(
        object
            .as_ref()
            .is_some_and(|value| value.get("entity").is_some()),
        "the pronoun's role holds the entity its session named: {object:?}"
    );
    assert!(
        lab.entities_named("her").await.is_empty(),
        "the pronoun is never a spelling of its own"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_turn_of_another_session_is_never_offered_and_its_name_never_binds() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(&Memory::new(PHOTO).session(SESSION), &photo())
        .await
        .settled();
    // The composer names Shelly anyway, from nothing it was offered.
    let written = lab
        .write(&Memory::new(YEARS).session(OTHER_SESSION), &years("Shelly"))
        .await
        .settled();

    assert!(
        lab.composer.preceding_turns_for(YEARS).is_none(),
        "another session's turn is not this memory's context"
    );
    let object = object_of(&mut lab, written.memory).await;
    assert_eq!(
        object,
        Some(json!({"literal": "her"})),
        "a name nothing offered spells is never the pronoun's referent; the pro-form keeps its words"
    );
    assert!(lab.entities_named("Shelly").await.is_empty());
    assert!(lab.entities_named("her").await.is_empty());
    assert!(
        written.extracted().is_some(),
        "the write settles and yields"
    );
    lab.recall("had her years")
        .await
        .assert_within(written.memory, 1);
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pronoun_named_by_its_own_words_or_a_generic_group_is_never_an_entity() {
    let mut lab = Lab::boot(Setup::default()).await;
    let text = "They are so cute, I hang out with friends there.";
    // Live shapes from a LoCoMo conv-42 run: the pronoun named by itself as a
    // person, and a generic group named as a person with no proper name.
    let composition = Composition::new()
        .fact(
            Fact::new(
                "They are so cute",
                "be cute",
                "be attractive in a sweet way",
            )
            .subject(Role::pro_form("They", "They", Kind::Person)),
        )
        .fact(
            Fact::new(
                "I hang out with friends there",
                "hang out with",
                "spend leisure time with",
            )
            .object(Role::raw(json!({
                "quote": "friends", "name": "friends", "kind": "", "ref": "described"
            }))),
        );
    let written = lab.write(&Memory::new(text), &composition).await.settled();

    assert!(lab.entities_named("They").await.is_empty());
    assert!(lab.entities_named("friends").await.is_empty());
    assert!(
        written.extracted().is_some(),
        "the write settles and yields"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_name_without_a_kind_binds_only_an_entity_the_space_already_knows() {
    let mut lab = Lab::boot(Setup::default().without_hints()).await;
    // A proper name the composer gave no kind and the memory's names omit:
    // no entity is created for it.
    let kindless =
        |quote: &str| Role::raw(json!({"quote": quote, "name": quote, "kind": "", "ref": "named"}));
    lab.write(
        &Memory::new("Nate won his first tournament."),
        &Composition::new().fact(
            Fact::new(
                "Nate won his first tournament",
                "win",
                "come first in a contest",
            )
            .subject(kindless("Nate")),
        ),
    )
    .await
    .settled();
    assert!(lab.entities_named("Nate").await.is_empty());

    // Once a memory names Nate as a person, a kindless naming binds him.
    lab.write(
        &Memory::new("Nate plays video games."),
        &Composition::new()
            .fact(
                Fact::new("Nate plays video games", "play", "take part in a game")
                    .subject(Role::named("Nate", Kind::Person)),
            )
            .name("Nate", Kind::Person),
    )
    .await
    .settled();
    lab.write(
        &Memory::new("Nate trains every evening."),
        &Composition::new().fact(
            Fact::new("Nate trains every evening", "train", "practise a skill")
                .subject(kindless("Nate")),
        ),
    )
    .await
    .settled();
    let nate = lab.entity("Nate").await;
    assert_eq!(nate.kind.as_deref(), Some(Kind::Person.key()));
    assert!(
        nate.mention_count >= 2,
        "both memories naming the known Nate mention him: {nate:?}"
    );
    lab.stop().await;
}

/// The speaker role of a fact, as a live composer leaves it unquoted.
fn speaker(slot_quote: &str) -> Role {
    Role::raw(json!({"quote": slot_quote, "ref": "speaker"}))
}

/// Live LoCoMo conv-42 turns whose detector labelled a pronoun and group
/// words `person`, with the composer's replies as recorded, and variants
/// where the composer itself names the bare words as persons.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_pronoun_or_a_word_for_several_people_is_never_a_person_whoever_labels_it() {
    let mut lab = Lab::boot(Setup::default()).await;
    let they = "They sure look like they do! Adorable!";
    let friends =
        "Writing and hanging with friends! That way I can just have a good time with people.";
    let some =
        "Some people are more competitive than others, so I stick around the chill people here.";
    let named = |quote: &str| {
        Role::raw(json!({"quote": quote, "name": quote, "kind": "person", "ref": "named"}))
    };
    let steps = [
        (
            Memory::new(they).turn("Joanna", "Nate").session(SESSION),
            Composition::new()
                .fact(
                    Fact::new(
                        "They sure look like they do",
                        "look like",
                        "appear to be so",
                    )
                    .subject(Role::raw(json!({"quote": "They", "ref": "pro_form"}))),
                )
                .detected("They", Kind::Person),
        ),
        (
            Memory::new(friends).turn("Joanna", "Nate").session(SESSION),
            Composition::new()
                .fact(
                    Fact::new(
                        "Writing and hanging with friends",
                        "bring joy",
                        "make happy",
                    )
                    .subject(Role::literal("hanging with friends"))
                    .role("experiencer", speaker("")),
                )
                .fact(
                    Fact::new(
                        "just have a good time with people",
                        "have a good time",
                        "enjoy oneself",
                    )
                    .subject(speaker(""))
                    .role("participant", named("people")),
                )
                .fact(
                    Fact::new(
                        "hanging with friends",
                        "hang out with",
                        "spend leisure time with",
                    )
                    .subject(speaker(""))
                    .object(named("friends")),
                )
                .detected("friends", Kind::Person)
                .detected("people", Kind::Person),
        ),
        (
            Memory::new(some).turn("Joanna", "Nate").session(SESSION),
            Composition::new()
                .fact(
                    Fact::new(
                        "Some people are more competitive than others",
                        "be more competitive",
                        "compete more",
                    )
                    .subject(Role::literal("Some people")),
                )
                .fact(
                    Fact::new(
                        "I stick around the chill people here",
                        "stick around",
                        "stay near",
                    )
                    .subject(speaker("I"))
                    .object(Role::literal("the chill people")),
                )
                .detected("people", Kind::Person),
        ),
    ];
    let mut written = Vec::new();
    for (memory, composition) in &steps {
        written.push(lab.write(memory, composition).await.settled());
    }

    for words in [
        "They",
        "they",
        "friends",
        "people",
        "Some people",
        "chill people",
    ] {
        assert!(
            lab.entities_named(words).await.is_empty(),
            "{words:?} is no individual's name"
        );
    }
    let joanna = lab.entity("Joanna").await;
    assert_eq!(
        joanna.kind.as_deref(),
        Some(Kind::Person.key()),
        "{joanna:?}"
    );
    lab.recall("hanging with friends")
        .await
        .assert_within(written[1].memory, 1);
    lab.stop().await;
}

/// Live LoCoMo conv-42 turn: the composer names "The turtles" as a thing and
/// refers back to them by "both" and "these little guys".
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_thing_the_conversation_refers_back_to_by_other_words_is_an_entity() {
    let mut lab = Lab::boot(Setup::default()).await;
    let text = "Thanks! The turtles might be small, but both sure have big personalities. \
                I really recommend having something like these little guys for times of stress.";
    let composition = Composition::new()
        .fact(
            Fact::new("The turtles might be small", "be small", "have little size")
                .subject(Role::resolved("The turtles", "turtles", Kind::Thing))
                .object(Role::literal("small")),
        )
        .fact(
            Fact::new(
                "both sure have big personalities",
                "have",
                "possess a quality",
            )
            .subject(Role::pro_form("both", "turtles", Kind::Thing))
            .object(Role::literal("big personalities")),
        )
        .fact(
            Fact::new(
                "I really recommend having something like these little guys for times of stress",
                "recommend",
                "advise as good",
            )
            .subject(speaker("I"))
            .object(Role::literal("having something like these little guys"))
            .role(
                "comparison",
                Role::pro_form("these little guys", "turtles", Kind::Thing),
            ),
        );
    lab.write(&Memory::new(text).turn("Joanna", "Nate"), &composition)
        .await
        .settled();

    let turtles = lab.entity("turtles").await;
    assert_eq!(
        turtles.kind.as_deref(),
        Some(Kind::Thing.key()),
        "{turtles:?}"
    );
    for words in ["both", "these little guys"] {
        assert!(
            lab.entities_named(words).await.is_empty(),
            "{words:?} refers to the turtles and is never a name of its own"
        );
    }

    // A thing the memory mentions once, by a common noun, stays words.
    let once = "The kettle broke this morning.";
    lab.write(
        &Memory::new(once),
        &Composition::new().fact(
            Fact::new("The kettle broke", "break", "stop working").subject(Role::resolved(
                "The kettle",
                "kettle",
                Kind::Thing,
            )),
        ),
    )
    .await
    .settled();
    assert!(lab.entities_named("kettle").await.is_empty());
    lab.stop().await;
}

/// A chat participant is first met as the person a turn addresses, which
/// declares no kind for her; her own turn, by a person, gives her one.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_participant_first_met_as_the_audience_takes_the_kind_her_own_turn_declares() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.write(
        &Memory::new("Long time no see! I won my first tournament.").turn("Nate", "Joanna"),
        &Composition::new().fact(
            Fact::new(
                "I won my first tournament",
                "win",
                "come first in a contest",
            )
            .subject(speaker("I"))
            .object(Role::literal("my first tournament")),
        ),
    )
    .await
    .settled();
    lab.write(
        &Memory::new("Congrats! I finished my screenplay.").turn("Joanna", "Nate"),
        &Composition::new().fact(
            Fact::new("I finished my screenplay", "finish", "bring to an end")
                .subject(speaker("I"))
                .object(Role::literal("my screenplay")),
        ),
    )
    .await
    .settled();

    for person in ["Nate", "Joanna"] {
        let entities = lab.entities_named(person).await;
        assert_eq!(entities.len(), 1, "{person} is one entity: {entities:?}");
        assert_eq!(
            entities[0].kind.as_deref(),
            Some(Kind::Person.key()),
            "{entities:?}"
        );
    }
    lab.stop().await;
}

/// The relations from the space's `from` entity to `to` holding `to` in `slot`.
async fn edges_in(
    lab: &mut Lab,
    from: &str,
    to: &str,
    slot: brain_core::nodes::relation::GenericRelationSlot,
) -> usize {
    let from = lab.entity(from).await.entity_id;
    let to = lab.entity(to).await.entity_id;
    lab.relations_between(from, to)
        .await
        .iter()
        .filter(|edge| {
            edge.to_entity == to
                && edge
                    .identity
                    .open_label
                    .as_ref()
                    .and_then(|label| label.role.as_ref())
                    .is_some_and(|role| role.slot() == slot)
        })
        .count()
}

/// Live LongMemEval turns, as composed: the user returns boots they refer
/// back to by "them", and in a later session picks up the replacement pair.
/// "them" is the boots; "the new pair" is a pair of its own, never the boots
/// it replaces, so the pair to collect and the boots to return stay two
/// things; the store the boots came from is their origin, never what was got.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_thing_referred_back_to_is_one_entity_and_its_replacement_another() {
    use brain_core::nodes::relation::GenericRelationSlot::{Object, Origin, Recipient};
    let mut lab = Lab::boot(Setup::default()).await;
    let returned = "I need to return some boots to Zara, actually. I got them on February 5th, \
                    but they were too small, so I exchanged them for a larger size.";
    lab.write(
        &Memory::new(returned)
            .turn("user", "assistant")
            .session(SESSION),
        &Composition::new()
            .fact(
                Fact::new(
                    "I need to return some boots to Zara",
                    "return",
                    "give merchandise back to the retailer",
                )
                .modality("required")
                .subject(speaker("I"))
                .object(Role::resolved("some boots", "boots", Kind::Thing))
                .role("recipient", Role::named("Zara", Kind::Organization)),
            )
            .fact(
                Fact::new("I got them on February 5th", "get", "obtain an item")
                    .subject(speaker("I"))
                    .object(Role::pro_form("them", "boots", Kind::Thing)),
            )
            .fact(
                Fact::new(
                    "I exchanged them for a larger size",
                    "exchange",
                    "trade an item for a replacement",
                )
                .subject(speaker("I"))
                .object(Role::pro_form("them", "boots", Kind::Thing))
                .role("replacement", Role::literal("a larger size")),
            )
            .name("Zara", Kind::Organization),
    )
    .await
    .settled();
    let collect = "By the way, I just exchanged a pair of boots I got from Zara on 2/5, \
                   and I still need to pick up the new pair.";
    lab.write(
        &Memory::new(collect)
            .turn("user", "assistant")
            .session(OTHER_SESSION),
        &Composition::new()
            .fact(
                Fact::new(
                    "I just exchanged a pair of boots",
                    "exchange",
                    "trade an item for a replacement",
                )
                .subject(speaker("I"))
                .object(Role::resolved("a pair of boots", "boots", Kind::Thing))
                .role(
                    "replacement",
                    Role::resolved("the new pair", "new pair", Kind::Thing),
                ),
            )
            .fact(
                Fact::new(
                    "boots I got from Zara on 2/5",
                    "get",
                    "acquire an item from a source",
                )
                .subject(speaker("I"))
                .object(Role::named("boots", Kind::Thing))
                .role("origin", Role::named("Zara", Kind::Organization)),
            )
            .fact(
                Fact::new(
                    "I still need to pick up the new pair",
                    "pick up",
                    "collect an item awaiting retrieval",
                )
                .modality("required")
                .subject(speaker("I"))
                .object(Role::resolved("the new pair", "new pair", Kind::Thing)),
            )
            .name("Zara", Kind::Organization),
    )
    .await
    .settled();

    let boots = lab.entities_named("boots").await;
    assert_eq!(boots.len(), 1, "the boots are one entity: {boots:?}");
    let pair = lab.entities_named("new pair").await;
    assert_eq!(pair.len(), 1, "the new pair is an entity: {pair:?}");
    assert_ne!(
        boots[0].entity_id, pair[0].entity_id,
        "the replacement is never the boots"
    );
    for words in ["them", "they"] {
        assert!(lab.entities_named(words).await.is_empty(), "{words:?}");
    }
    assert!(edges_in(&mut lab, "user", "boots", Object).await >= 2);
    assert_eq!(edges_in(&mut lab, "user", "new pair", Object).await, 1);
    assert_eq!(edges_in(&mut lab, "user", "Zara", Object).await, 0);
    assert_eq!(edges_in(&mut lab, "user", "Zara", Recipient).await, 1);
    assert_eq!(edges_in(&mut lab, "user", "Zara", Origin).await, 1);
    lab.stop().await;
}
