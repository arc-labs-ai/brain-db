//! Entities: the referents a space knows, by name, kind and spelling.
//!
//! Guarantees: every named referent of a composed fact becomes one entity of
//! the kind the composer gave it; every later spelling of the same referent
//! (a first name, a nickname the memory states) resolves to that entity and
//! is listed as its alias; words that only refer to a referent (pronouns,
//! descriptions) never become its spellings; and the guards — different
//! referents are never merged because they share a word, a literal value is
//! never an entity, a space never lists another space's entities, and a
//! repeated write never counts its mentions twice.

use crate::fixtures::{self, HALCYON, PRIYA, ROBOT, TOMASZ};
use crate::harness::{Composition, Fact, Kind, Lab, Memory, Role, Setup, WriteEnd, OTHER};

/// One fact `subject` `base_form` `object`, quoting `quote`.
fn pair(quote: &str, base_form: &str, subject: Role, object: Role) -> Fact {
    Fact::new(quote, base_form, base_form)
        .subject(subject)
        .object(object)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn each_named_referent_becomes_one_entity_of_its_kind() {
    let mut lab = Lab::boot(Setup::default()).await;
    let text = "Dana Ruiz of Northwind Freight shipped the Atlas Scanner to Porto.";
    let composition = Composition::new()
        .fact(
            Fact::new(text.trim_end_matches('.'), "ship", "send goods to a place")
                .subject(Role::named("Dana Ruiz", Kind::Person))
                .object(Role::called(
                    "the Atlas Scanner",
                    "Atlas Scanner",
                    Kind::Thing,
                ))
                .role("destination", Role::named("Porto", Kind::Place))
                .role(
                    "qualifiers",
                    Role::named("Northwind Freight", Kind::Organization),
                ),
        )
        .name("Dana Ruiz", Kind::Person)
        .name("Northwind Freight", Kind::Organization)
        .name("Atlas Scanner", Kind::Thing)
        .name("Porto", Kind::Place);
    lab.write(&Memory::new(text), &composition).await.settled();

    for (name, kind) in [
        ("Dana Ruiz", Kind::Person),
        ("Northwind Freight", Kind::Organization),
        ("Atlas Scanner", Kind::Thing),
        ("Porto", Kind::Place),
    ] {
        let entity = lab.entity(name).await;
        assert_eq!(
            entity.kind.as_deref(),
            Some(kind.key()),
            "{name} is a {}: {entity:?}",
            kind.key()
        );
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_first_name_mention_resolves_to_the_full_name_entity_as_its_alias() {
    let mut lab = Lab::boot(Setup::default()).await;
    for (memory, composition) in [fixtures::works_lives(), fixtures::colleague()] {
        lab.write(&memory, &composition).await.settled();
    }

    let priya = lab.entity(PRIYA).await;
    assert_eq!(priya.kind.as_deref(), Some("person"));
    assert!(
        priya
            .aliases
            .iter()
            .any(|alias| alias.eq_ignore_ascii_case("Priya")),
        "the first name is an alias of the full-name entity: {priya:?}"
    );
    assert_eq!(
        lab.entity("Priya").await.entity_id,
        priya.entity_id,
        "the first name names the same entity"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_nickname_the_memory_states_joins_the_entity_it_names() {
    let mut lab = Lab::boot(Setup::default()).await;
    let text = "Robert Mensah, whom everyone calls Bobby, runs the Harbor Clinic.";
    let composition = Composition::new()
        .fact(pair(
            "Robert Mensah, whom everyone calls Bobby, runs the Harbor Clinic",
            "run",
            Role::named("Robert Mensah", Kind::Person),
            Role::called("the Harbor Clinic", "Harbor Clinic", Kind::Organization),
        ))
        .fact(pair(
            "everyone calls Bobby",
            "call",
            Role::literal("everyone"),
            Role::called("Bobby", "Robert Mensah", Kind::Person),
        ))
        .name("Robert Mensah", Kind::Person)
        .name("Bobby", Kind::Person)
        .name("Harbor Clinic", Kind::Organization);
    lab.write(&Memory::new(text), &composition).await.settled();
    let later = "Bobby also volunteers at the Harbor Clinic on weekends.";
    let composition = Composition::new()
        .fact(pair(
            "Bobby also volunteers at the Harbor Clinic",
            "volunteer at",
            // Only the nickname is spelled: it names the known Robert Mensah.
            Role::named("Bobby", Kind::Person).citing("Robert Mensah"),
            Role::called("the Harbor Clinic", "Harbor Clinic", Kind::Organization),
        ))
        .name("Bobby", Kind::Person)
        .name("Harbor Clinic", Kind::Organization);
    lab.write(&Memory::new(later), &composition).await.settled();

    let robert = lab.entity("Robert Mensah").await;
    assert_eq!(
        lab.entity("Bobby").await.entity_id,
        robert.entity_id,
        "the nickname names Robert Mensah: {robert:?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pronouns_resolve_to_their_referent_and_never_become_its_spellings() {
    let mut lab = Lab::boot(Setup::default()).await;
    for (memory, composition) in [fixtures::works_lives(), fixtures::colleague()] {
        lab.write(&memory, &composition).await.settled();
    }

    let priya = lab.entity(PRIYA).await;
    let tomasz = lab.entity(TOMASZ).await;
    // "he is her colleague": the claim joins the two people the pronouns name.
    assert!(
        !lab.relations_between(tomasz.entity_id, priya.entity_id)
            .await
            .is_empty(),
        "the pronoun fact joins Tomasz and Priya"
    );
    for pronoun in ["she", "he", "her"] {
        assert!(
            lab.entities_named(pronoun).await.is_empty(),
            "{pronoun:?} became a spelling of an entity"
        );
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn coordinated_subjects_both_become_entities_joined_by_their_fact() {
    let mut lab = Lab::boot(Setup::default()).await;
    let text = "Ana and Kai rebuilt the greenhouse in Tartu.";
    let composition = Composition::new()
        .fact(
            Fact::new(
                "Ana and Kai rebuilt the greenhouse in Tartu",
                "rebuild",
                "build again",
            )
            .subject(Role::named("Ana", Kind::Person))
            .role("participant", Role::named("Kai", Kind::Person))
            .object(Role::literal("the greenhouse"))
            .role("location", Role::named("Tartu", Kind::Place)),
        )
        .name("Ana", Kind::Person)
        .name("Kai", Kind::Person)
        .name("Tartu", Kind::Place);
    lab.write(&Memory::new(text), &composition).await.settled();

    let ana = lab.entity("Ana").await;
    let kai = lab.entity("Kai").await;
    assert_ne!(ana.entity_id, kai.entity_id);
    assert_eq!(ana.kind.as_deref(), Some("person"));
    assert_eq!(kai.kind.as_deref(), Some("person"));
    assert!(
        !lab.relations_between(ana.entity_id, kai.entity_id)
            .await
            .is_empty(),
        "the shared act joins both subjects"
    );
    lab.stop().await;
}

/// The person entities of the space, by canonical name.
async fn people(lab: &mut Lab) -> Vec<Option<String>> {
    let mut names: Vec<_> = lab
        .entities()
        .await
        .into_iter()
        .filter(|entity| entity.kind.as_deref() == Some("person"))
        .map(|entity| entity.canonical_name)
        .collect();
    names.sort_unstable();
    names
}

/// A memory that only says "Priya" while its role names the referent by a
/// full name the memory never spells (the ladder's recurring-call shape,
/// written first): the uncited fuller name is ignored, and the listed name
/// and the role are one referent named by the quoted words.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_listed_name_a_role_resolves_to_a_fuller_name_is_one_entity() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::recurring_call();
    lab.write(&memory, &composition).await.settled();

    let priya = lab.entity("Priya").await;
    assert_eq!(priya.canonical_name.as_deref(), Some("Priya"));
    assert!(lab.entities_named(PRIYA).await.is_empty());
    assert_eq!(
        lab.entity("Tomasz").await.canonical_name.as_deref(),
        Some("Tomasz")
    );
    assert_eq!(
        people(&mut lab).await,
        [Some("Priya".to_owned()), Some("Tomasz".to_owned())],
        "each person is one entity"
    );
    lab.stop().await;
}

/// A fuller name the memory never spells is ignored: each role is the person
/// its own quoted words name, and the fact is kept.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_fuller_name_a_role_gives_a_short_name_the_composer_does_not_list_is_one_entity() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, _) = fixtures::recurring_call();
    let composition = Composition::new().fact(
        Fact::new(
            "Priya and Tomasz have a book club call every first Monday of the month",
            "have",
            "take part in a scheduled event",
        )
        .subject(Role::called("Priya", PRIYA, Kind::Person))
        .role("participant", Role::called("Tomasz", TOMASZ, Kind::Person))
        .object(Role::literal("a book club call")),
    );
    lab.write(&memory, &composition).await.settled();

    assert_eq!(
        people(&mut lab).await,
        [Some("Priya".to_owned()), Some("Tomasz".to_owned())],
        "an uncited fuller name is ignored; each role is named by its quoted words"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_listed_short_name_a_role_names_by_itself_is_one_entity_of_that_name() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, _) = fixtures::recurring_call();
    let composition = Composition::new()
        .fact(
            Fact::new(
                "Priya and Tomasz have a book club call every first Monday of the month",
                "have",
                "take part in a scheduled event",
            )
            .subject(Role::named("Priya", Kind::Person))
            .role("participant", Role::named("Tomasz", Kind::Person))
            .object(Role::literal("a book club call")),
        )
        .name("Priya", Kind::Person)
        .name("Tomasz", Kind::Person);
    lab.write(&memory, &composition).await.settled();

    assert_eq!(
        people(&mut lab).await,
        [Some("Priya".to_owned()), Some("Tomasz".to_owned())]
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_listed_name_a_role_quotes_without_naming_is_one_entity_by_that_name() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, _) = fixtures::recurring_call();
    let composition = Composition::new()
        .fact(
            Fact::new(
                "Priya and Tomasz have a book club call every first Monday of the month",
                "have",
                "take part in a scheduled event",
            )
            .subject(Role::literal("Priya"))
            .role("participant", Role::literal("Tomasz"))
            .object(Role::literal("a book club call")),
        )
        .name("Priya", Kind::Person)
        .name("Tomasz", Kind::Person);
    lab.write(&memory, &composition).await.settled();

    assert_eq!(
        people(&mut lab).await,
        [Some("Priya".to_owned()), Some("Tomasz".to_owned())],
        "with no name from the composer each listed name is its own spelling"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn every_mention_of_a_short_name_one_memory_names_one_way_is_one_entity() {
    let mut lab = Lab::boot(Setup::default()).await;
    let text = "Priya booked the boardroom. Priya and Tomasz host the review.";
    let composition = Composition::new()
        .fact(pair(
            "Priya booked the boardroom",
            "book",
            Role::called("Priya", PRIYA, Kind::Person),
            Role::literal("the boardroom"),
        ))
        .fact(pair(
            "Priya and Tomasz host the review",
            "host",
            Role::named("Tomasz", Kind::Person),
            Role::literal("the review"),
        ))
        .name("Priya", Kind::Person)
        .name("Tomasz", Kind::Person);
    lab.write(&Memory::new(text), &composition).await.settled();

    let priya = lab.entity("Priya").await;
    assert_eq!(
        priya.canonical_name.as_deref(),
        Some("Priya"),
        "a fuller name the memory never spells is ignored"
    );
    assert_eq!(
        people(&mut lab).await,
        [Some("Priya".to_owned()), Some("Tomasz".to_owned())],
        "every mention of Priya is one entity"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn names_the_composer_gives_without_detector_hints_still_become_entities() {
    let mut lab = Lab::boot(Setup::default().without_hints()).await;
    let (memory, composition) = fixtures::works_lives();
    lab.write(&memory, &composition).await.settled();

    assert_eq!(lab.entity(PRIYA).await.kind.as_deref(), Some("person"));
    assert_eq!(
        lab.entity(HALCYON).await.kind.as_deref(),
        Some("organization")
    );
    assert_eq!(lab.entity("Berlin").await.kind.as_deref(), Some("place"));
    lab.stop().await;
}

// ---------------------------------------------------------------------------
// Guards: what entity resolution must never do.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn different_people_sharing_a_first_name_are_not_merged() {
    let mut lab = Lab::boot(Setup::default()).await;
    let first = "Neria Chen leads the procurement team.";
    let composition = Composition::new()
        .fact(pair(
            "Neria Chen leads the procurement team",
            "lead",
            Role::named("Neria Chen", Kind::Person),
            Role::literal("the procurement team"),
        ))
        .name("Neria Chen", Kind::Person);
    lab.write(&Memory::new(first), &composition).await.settled();
    let second = "Neria Lopez repairs the delivery vans.";
    let composition = Composition::new()
        .fact(pair(
            "Neria Lopez repairs the delivery vans",
            "repair",
            Role::named("Neria Lopez", Kind::Person),
            Role::literal("the delivery vans"),
        ))
        .name("Neria Lopez", Kind::Person);
    lab.write(&Memory::new(second), &composition)
        .await
        .settled();

    let chen = lab.entity("Neria Chen").await;
    let lopez = lab.entity("Neria Lopez").await;
    assert_ne!(
        chen.entity_id, lopez.entity_id,
        "two people with one first name stay two entities"
    );
    assert!(
        !lab.entity("Neria Lopez")
            .await
            .aliases
            .iter()
            .any(|alias| alias.eq_ignore_ascii_case("Neria Chen")),
        "neither person takes the other's name"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn two_people_one_memory_calls_by_one_first_name_stay_two_entities() {
    let mut lab = Lab::boot(Setup::default()).await;
    let text =
        "Neria Chen and Neria Lopez share an office. Neria waters the plants and Neria orders lunch.";
    let composition = Composition::new()
        .fact(
            Fact::new(
                "Neria Chen and Neria Lopez share an office",
                "share",
                "use together",
            )
            .subject(Role::named("Neria Chen", Kind::Person))
            .role("participant", Role::named("Neria Lopez", Kind::Person))
            .object(Role::literal("an office")),
        )
        .fact(pair(
            "Neria waters the plants",
            "water",
            Role::called("Neria", "Neria Chen", Kind::Person),
            Role::literal("the plants"),
        ))
        .fact(pair(
            "Neria orders lunch",
            "order",
            Role::called("Neria", "Neria Lopez", Kind::Person),
            Role::literal("lunch"),
        ))
        .name("Neria Chen", Kind::Person)
        .name("Neria Lopez", Kind::Person)
        .name("Neria", Kind::Person);
    lab.write(&Memory::new(text), &composition).await.settled();

    let chen = lab.entity("Neria Chen").await;
    let lopez = lab.entity("Neria Lopez").await;
    assert_ne!(
        chen.entity_id, lopez.entity_id,
        "one first name shared in one memory keeps two people"
    );
    for (person, other) in [(&chen, "Neria Lopez"), (&lopez, "Neria Chen")] {
        assert!(
            !person
                .aliases
                .iter()
                .any(|alias| alias.eq_ignore_ascii_case(other)),
            "neither person takes the other's name: {person:?}"
        );
    }
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_product_named_after_its_organisation_is_not_the_organisation() {
    let mut lab = Lab::boot(Setup::default()).await;
    for (memory, composition) in [fixtures::works_lives(), fixtures::dated_event()] {
        lab.write(&memory, &composition).await.settled();
    }

    let organisation = lab.entity(HALCYON).await;
    let product = lab.entity(ROBOT).await;
    assert_ne!(organisation.entity_id, product.entity_id);
    assert_eq!(organisation.kind.as_deref(), Some("organization"));
    assert_eq!(product.kind.as_deref(), Some("thing"));
    assert!(
        !product
            .aliases
            .iter()
            .any(|alias| alias.eq_ignore_ascii_case(HALCYON)),
        "the product is not spelled as its maker: {product:?}"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_literal_role_value_does_not_become_an_entity() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::works_lives();
    lab.write(&memory, &composition).await.settled();

    for literal in ["a robotics engineer", "robotics engineer"] {
        assert!(
            lab.entities_named(literal).await.is_empty(),
            "the job title {literal:?} became an entity"
        );
    }
    assert_eq!(
        lab.entities().await.len(),
        3,
        "only the three named referents are entities: {:?}",
        lab.entities()
            .await
            .iter()
            .map(|entity| &entity.canonical_name)
            .collect::<Vec<_>>()
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_entity_of_one_space_is_not_listed_in_another() {
    let mut lab = Lab::boot(Setup::default()).await;
    lab.create_other_space().await;
    let text = "Ingrid Holm audits the Fjordline ferries.";
    let composition = Composition::new()
        .fact(pair(
            "Ingrid Holm audits the Fjordline ferries",
            "audit",
            Role::named("Ingrid Holm", Kind::Person),
            Role::called("the Fjordline ferries", "Fjordline", Kind::Organization)
                .describe("ferries"),
        ))
        .name("Ingrid Holm", Kind::Person)
        .name("Fjordline", Kind::Organization);
    lab.write_in(OTHER, &Memory::new(text), &composition)
        .await
        .settled();

    assert!(
        lab.entities_in(OTHER)
            .await
            .iter()
            .any(|entity| entity.canonical_name.as_deref() == Some("Ingrid Holm")),
        "the writing space lists its entity"
    );
    assert!(
        lab.entities().await.is_empty(),
        "the neighbouring space lists none of its entities"
    );
    lab.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deduplicated_write_does_not_count_its_mentions_again() {
    let mut lab = Lab::boot(Setup::default()).await;
    let (memory, composition) = fixtures::works_lives();
    lab.write(&memory, &composition).await.settled();
    let before = lab.entity(PRIYA).await.mention_count;
    let entities = lab.entities().await.len();

    let again = lab.write(&memory, &composition).await;
    assert_eq!(again.end, WriteEnd::Deduplicated);
    assert_eq!(
        lab.entity(PRIYA).await.mention_count,
        before,
        "a repeated memory is not a second mention"
    );
    assert_eq!(lab.entities().await.len(), entities);
    lab.stop().await;
}

/// Real names keep their person kind under the evidence a person needs: a
/// name written as one mid-sentence, a name only ever written capitalised
/// even at a sentence start, and a speaker the chat declares, whose turn
/// spells their name in lowercase.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_real_name_stays_a_person_wherever_the_sentence_puts_it() {
    let mut lab = Lab::boot(Setup::default()).await;
    let steps = [
        (
            Memory::new("Hey Velk! Glad you're back, how is Imani doing?").turn("jivara", "Velk"),
            Composition::new()
                .fact(
                    Fact::new("how is Imani doing", "be doing", "fare")
                        .subject(Role::named("Imani", Kind::Person)),
                )
                .name("Velk", Kind::Person)
                .name("Imani", Kind::Person),
        ),
        (
            Memory::new("Kai hurt his knee on Monday."),
            Composition::new()
                .fact(
                    Fact::new("Kai hurt his knee", "hurt", "injure")
                        .subject(Role::named("Kai", Kind::Person))
                        .object(Role::literal("his knee")),
                )
                .name("Kai", Kind::Person),
        ),
        (
            Memory::new("lol jivara here, back from the trip."),
            Composition::new().fact(
                Fact::new(
                    "jivara here, back from the trip",
                    "be back",
                    "have returned",
                )
                .subject(Role::named("jivara", Kind::Person)),
            ),
        ),
    ];
    for (memory, composition) in &steps {
        lab.write(memory, composition).await.settled();
    }
    for name in ["Imani", "Kai", "jivara"] {
        let entity = lab.entity(name).await;
        assert_eq!(
            entity.kind.as_deref(),
            Some(Kind::Person.key()),
            "{name}: {entity:?}"
        );
    }
    lab.stop().await;
}
