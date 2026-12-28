//! An update lands in the cell of the fact it updates: the owner offers a
//! memory the single-valued properties the space records for the entities the
//! memory names, and a fact restated into one of those cells supersedes the
//! earlier value, however the update worded its holder or property.

use super::liveness::{vocabulary, FixtureExtraction};
use super::*;
use crate::entity::ops::OPEN_ASSERTION_ENTITY_TYPE;
use crate::statement::statement_get;
use brain_core::nodes::{KnownProperties, Polarity, PropertyValues, StateProperty};
use brain_core::truth::Currency;

/// One memory stating one value: its text, predicate surface, the holder and
/// value quotes, the timestamp quote and the property name it words.
struct Stated {
    text: &'static str,
    surface: &'static str,
    holder: &'static str,
    value: &'static str,
    at: &'static str,
    property: &'static str,
}

/// One domain's earlier fact and the update that words it differently.
struct Domain {
    label: &'static str,
    earlier: Stated,
    later: Stated,
}

const DOMAINS: [Domain; 3] = [
    Domain {
        label: "thing",
        earlier: Stated {
            text: "On 2023-03-01T00:00:00Z the team standup moved to 10:00.",
            surface: "moved",
            holder: "team standup",
            value: "10:00",
            at: "2023-03-01T00:00:00Z",
            property: "start time",
        },
        later: Stated {
            text: "On 2023-03-08T00:00:00Z our team standup is at 9:30, not 9:00.",
            surface: "is",
            holder: "team standup",
            value: "9:30",
            at: "2023-03-08T00:00:00Z",
            property: "scheduled time",
        },
    },
    Domain {
        label: "organization",
        earlier: Stated {
            text: "On 2023-03-03T00:00:00Z Acme Corp renewed at $48,000 per year.",
            surface: "renewed",
            holder: "Acme Corp",
            value: "$48,000 per year",
            at: "2023-03-03T00:00:00Z",
            property: "annual price",
        },
        later: Stated {
            text: "On 2023-04-10T00:00:00Z Acme Corp reduced the renewal to $45,000 per year.",
            surface: "reduced",
            holder: "Acme Corp",
            value: "$45,000 per year",
            at: "2023-04-10T00:00:00Z",
            property: "renewal price",
        },
    },
    Domain {
        label: "person",
        earlier: Stated {
            text: "On 2023-05-01T00:00:00Z the tenant must give 60 days notice.",
            surface: "give",
            holder: "tenant",
            value: "60 days",
            at: "2023-05-01T00:00:00Z",
            property: "notice period",
        },
        later: Stated {
            text: "On 2023-06-01T00:00:00Z the landlord accepted 30 days notice from this tenant.",
            surface: "accepted",
            holder: "tenant",
            value: "30 days",
            at: "2023-06-01T00:00:00Z",
            property: "agreed notice period",
        },
    },
];

fn one(name: &str) -> StateProperty {
    StateProperty::new(name, PropertyValues::One).unwrap()
}

/// Publishes `stated` under `property` and returns its statement's id.
fn publish(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    label: &str,
    stated: &Stated,
    property: StateProperty,
) -> StatementId {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let mut input = FixtureExtraction::new(vocabulary, stated.text, &[(stated.holder, label)]);
    input.stated_value(
        stated.surface,
        &[stated.holder, stated.value],
        Some(stated.at),
        property,
    );
    let (applied, _) = input.publish(db, memory_id, lsn);
    applied.into_documents()[0].id
}

fn offered(db: &crate::MetadataDb, text: &str) -> KnownProperties {
    offered_with_actors(db, text, &[])
}

fn offered_with_actors(db: &crate::MetadataDb, text: &str, actors: &[&str]) -> KnownProperties {
    known_properties(
        &db.read_txn().unwrap(),
        &keys(),
        scope(),
        &[OPEN_ASSERTION_ENTITY_TYPE],
        text,
        actors,
    )
    .unwrap()
}

fn statement(db: &crate::MetadataDb, id: StatementId) -> Statement {
    statement_get(&db.read_txn().unwrap(), id).unwrap().unwrap()
}

#[test]
fn a_memory_is_offered_the_single_valued_properties_of_the_entities_it_names_in_each_domain() {
    for domain in &DOMAINS {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        publish(
            &db,
            &vocabulary,
            first,
            10,
            domain.label,
            &domain.earlier,
            one(domain.earlier.property),
        );
        let known = offered(&db, domain.later.text);
        let cells: Vec<_> = known
            .as_slice()
            .iter()
            .map(|cell| (cell.holder(), cell.property().name()))
            .collect();
        assert_eq!(
            cells,
            [(domain.later.holder, domain.earlier.property)],
            "{}",
            domain.later.text
        );
        assert!(known.as_slice()[0].value().is_some());
        assert!(
            offered(&db, "Nothing here names a known referent.").is_empty(),
            "a memory naming no entity is offered nothing"
        );
    }
}

#[test]
fn a_many_valued_property_is_not_offered_as_a_cell() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let stated = &DOMAINS[0].earlier;
    let mut input = FixtureExtraction::new(&vocabulary, stated.text, &[(stated.holder, "thing")]);
    input.stated_value(
        stated.surface,
        &[stated.holder, stated.value],
        Some(stated.at),
        StateProperty::new("agenda item", PropertyValues::Many).unwrap(),
    );
    input.publish(&db, first, 10);
    assert!(offered(&db, DOMAINS[0].later.text).is_empty());
}

#[test]
fn an_update_restated_into_its_offered_cell_supersedes_the_earlier_value_in_each_domain() {
    for domain in &DOMAINS {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let old = publish(
            &db,
            &vocabulary,
            first,
            10,
            domain.label,
            &domain.earlier,
            one(domain.earlier.property),
        );
        let known = offered(&db, domain.later.text);
        let cited = known.cited(&KnownProperties::key(0)).unwrap();
        let new = publish(
            &db,
            &vocabulary,
            memory(2),
            11,
            domain.label,
            &domain.later,
            cited.property().clone(),
        );
        let (old_row, new_row) = (statement(&db, old), statement(&db, new));
        assert_eq!(old_row.subject, new_row.subject, "{}", domain.later.text);
        assert_eq!(
            old_row.predicate, new_row.predicate,
            "{}",
            domain.later.text
        );
        assert_eq!(
            old_row.currency,
            Currency::Superseded,
            "{}",
            domain.later.text
        );
        assert_eq!(old_row.superseded_by, Some(new));
        assert_eq!(new_row.currency, Currency::Current);
    }
}

#[test]
fn an_update_in_its_own_words_misses_the_earlier_cell_in_each_domain() {
    for domain in &DOMAINS {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let old = publish(
            &db,
            &vocabulary,
            first,
            10,
            domain.label,
            &domain.earlier,
            one(domain.earlier.property),
        );
        let new = publish(
            &db,
            &vocabulary,
            memory(2),
            11,
            domain.label,
            &domain.later,
            one(domain.later.property),
        );
        let (old_row, new_row) = (statement(&db, old), statement(&db, new));
        assert_ne!(old_row.predicate, new_row.predicate);
        assert_eq!(old_row.currency, Currency::Current, "{}", domain.later.text);
    }
}

/// A value of `holder`, stated as `<holder> <property> is <value>.`.
fn value_of(holder: &'static str, property: &'static str, value: &'static str) -> Stated {
    let text: &'static str = Box::leak(
        format!("On 2023-03-01T00:00:00Z {holder} {property} is {value}.").into_boxed_str(),
    );
    Stated {
        text,
        surface: "is",
        holder,
        value,
        at: "2023-03-01T00:00:00Z",
        property,
    }
}

#[test]
fn a_word_only_one_longer_name_holds_offers_that_holder_in_each_domain() {
    for (label, holder, property, value, update) in [
        (
            "thing",
            "Pump P-7",
            "outlet pressure",
            "7 kPa",
            "P-7 is now pushing 9 kPa.",
        ),
        (
            "organization",
            "Hotel Miramar",
            "nightly rate",
            "180 EUR",
            "Miramar now charges 210 EUR.",
        ),
        (
            "person",
            "Hannah Wu",
            "salary",
            "$92,000",
            "Wu now earns $101,000.",
        ),
    ] {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        publish(
            &db,
            &vocabulary,
            first,
            10,
            label,
            &value_of(holder, property, value),
            one(property),
        );
        let cells: Vec<_> = offered(&db, update)
            .as_slice()
            .iter()
            .map(|cell| (cell.holder().to_owned(), cell.property().name().to_owned()))
            .collect();
        assert_eq!(
            cells,
            [(holder.to_owned(), property.to_owned())],
            "{update}"
        );
    }
}

#[test]
fn a_word_several_names_hold_offers_no_holder() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    publish(
        &db,
        &vocabulary,
        first,
        10,
        "person",
        &value_of("Jordan Lee", "salary", "$92,000"),
        one("salary"),
    );
    publish(
        &db,
        &vocabulary,
        memory(2),
        11,
        "person",
        &value_of("Kim Lee", "salary", "$70,000"),
        one("salary"),
    );
    assert!(offered(&db, "Lee now earns $101,000.").is_empty());
    assert_eq!(
        offered(&db, "Kim Lee now earns $75,000.").as_slice().len(),
        1
    );
}

/// Publishes `holder` holding the place `city` under `property`, affirmed or
/// denied.
fn place_of(
    db: &crate::MetadataDb,
    vocabulary: &ActiveVocabulary,
    memory_id: MemoryId,
    lsn: u64,
    (holder, city, property): (&str, &str, &str),
    polarity: Polarity,
) {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let text: &'static str =
        Box::leak(format!("On 2025-01-06T00:00:00Z {holder} lives in {city}.").into_boxed_str());
    let mut input =
        FixtureExtraction::new(vocabulary, text, &[(holder, "person"), (city, "place")]);
    input.with_polarity(polarity);
    input.stated_value(
        "lives",
        &[holder, city],
        Some("2025-01-06T00:00:00Z"),
        one(property),
    );
    input.publish(db, memory_id, lsn);
}

#[test]
fn an_entity_valued_cell_offers_the_entitys_recorded_name_and_kind() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    place_of(
        &db,
        &vocabulary,
        first,
        10,
        ("Priya Raman", "Berlin", "place of residence"),
        Polarity::Positive,
    );
    let known = offered(&db, "Priya Raman has moved from Berlin to Amsterdam.");
    let residence = known
        .as_slice()
        .iter()
        .find(|cell| cell.holder() == "Priya Raman")
        .expect("Priya Raman's residence is offered");
    assert_eq!(residence.property().name(), "place of residence");
    assert_eq!(residence.value(), Some("Berlin"));
    assert_eq!(
        residence.value_kind().map(|kind| kind.as_str()),
        Some("place")
    );
    assert_eq!(
        residence.holder_names().collect::<Vec<_>>(),
        ["Priya Raman"],
        "the recorded name equal to the spelling is not repeated"
    );
}

#[test]
fn a_cell_whose_current_claim_denies_its_value_offers_no_value() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    place_of(
        &db,
        &vocabulary,
        first,
        10,
        ("Priya Raman", "Berlin", "place of residence"),
        Polarity::Negative,
    );
    let known = offered(&db, "Priya Raman now lives in Amsterdam.");
    let cells: Vec<_> = known
        .as_slice()
        .iter()
        .map(|cell| (cell.property().name(), cell.value()))
        .collect();
    assert_eq!(cells, [("place of residence", None)]);
}

#[test]
fn the_speakers_cells_are_offered_to_a_first_person_memory_that_never_names_them() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let stated = Stated {
        text: "On 2023-05-23T00:00:00Z user set a personal best of 27:12.",
        surface: "set",
        holder: "user",
        value: "27:12",
        at: "2023-05-23T00:00:00Z",
        property: "charity 5K personal best time",
    };
    publish(
        &db,
        &vocabulary,
        first,
        10,
        "person",
        &stated,
        one(stated.property),
    );
    let later = "I'm hoping to beat my personal best time of 25:50 this time around.";
    assert!(
        offered(&db, later).is_empty(),
        "no word of the memory names the speaker"
    );
    let known = offered_with_actors(&db, later, &["user", "assistant"]);
    let cells: Vec<_> = known
        .as_slice()
        .iter()
        .map(|cell| (cell.holder(), cell.property().name(), cell.value()))
        .collect();
    assert_eq!(
        cells,
        [("user", "charity 5k personal best time", Some("27:12"))]
    );
}

/// One domain's earlier relation, told about a named holder.
struct Related {
    label: &'static str,
    text: &'static str,
    holder: &'static str,
    other: &'static str,
    surface: &'static str,
    later: &'static str,
}

const RELATED: [Related; 3] = [
    Related {
        label: "person",
        text: "Leah avoids reptiles.",
        holder: "Leah",
        other: "reptiles",
        surface: "avoids",
        later: "Leah steers clear of cockroaches as well.",
    },
    Related {
        label: "thing",
        text: "Build 41 blocks the release.",
        holder: "Build 41",
        other: "the release",
        surface: "blocks",
        later: "Build 41 also held up the hotfix.",
    },
    Related {
        label: "organization",
        text: "Acme Corp supplies the hospital.",
        holder: "Acme Corp",
        other: "the hospital",
        surface: "supplies",
        later: "Acme Corp now provides the clinic too.",
    },
];

fn offered_relations(db: &crate::MetadataDb, text: &str) -> brain_core::nodes::KnownRelations {
    known_relations(
        &db.read_txn().unwrap(),
        &keys(),
        scope(),
        &[OPEN_ASSERTION_ENTITY_TYPE],
        text,
        &[],
    )
    .unwrap()
}

#[test]
fn a_memory_is_offered_the_relations_the_space_records_for_the_entities_it_names_in_each_domain() {
    for related in &RELATED {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(
            &vocabulary,
            related.text,
            &[(related.holder, related.label), (related.other, "thing")],
        );
        input.candidate(
            brain_core::nodes::AssertionKind::State,
            related.surface,
            &[related.holder, related.other],
        );
        input.publish(&db, first, 10);
        let offered = offered_relations(&db, related.later);
        let senses: Vec<_> = offered
            .as_slice()
            .iter()
            .map(|relation| (relation.base_form(), relation.definition()))
            .collect();
        assert_eq!(
            senses,
            [(related.surface, "fixture predicate")],
            "{}",
            related.later
        );
        assert!(
            offered_relations(&db, "Nothing here names a known referent.").is_empty(),
            "a memory naming no entity is offered no relation"
        );
    }
}

#[test]
fn a_single_valued_property_is_offered_as_a_cell_and_not_as_a_relation() {
    let (_dir, db, first) = fixture();
    let vocabulary = vocabulary(&db);
    let domain = &DOMAINS[0];
    publish(
        &db,
        &vocabulary,
        first,
        10,
        domain.label,
        &domain.earlier,
        one(domain.earlier.property),
    );
    assert!(!offered(&db, domain.later.text).is_empty());
    assert!(offered_relations(&db, domain.later.text).is_empty());
}

/// One domain's earlier memory naming an entity by a detected name and an
/// alias, and later wordings that mention it.
struct Called {
    label: &'static str,
    text: &'static str,
    surface: &'static str,
    name: &'static str,
    alias: &'static str,
    other: &'static str,
    by_alias: &'static str,
    by_name: &'static str,
}

const CALLED: [Called; 3] = [
    Called {
        label: "person",
        text: "Joanna Reyes joined the climbing club.",
        surface: "joined",
        name: "Joanna Reyes",
        alias: "Jo",
        other: "the climbing club",
        by_alias: "Jo said the club meets on Friday.",
        by_name: "JOANNA REYES said the club meets on Friday.",
    },
    Called {
        label: "thing",
        text: "Pump P-7 tripped the breaker.",
        surface: "tripped",
        name: "Pump P-7",
        alias: "P7",
        other: "the breaker",
        by_alias: "P7 restarted overnight.",
        by_name: "pump p-7 restarted overnight.",
    },
    Called {
        label: "organization",
        text: "Northwind Holdings filed the motion.",
        surface: "filed",
        name: "Northwind Holdings",
        alias: "Northwind",
        other: "the motion",
        by_alias: "Northwind withdrew the motion.",
        by_name: "Northwind Holdings withdrew the motion.",
    },
];

fn publish_called(db: &crate::MetadataDb, memory_id: MemoryId, lsn: u64, called: &Called) {
    if memory_id != memory(1) {
        seed_memory(db, memory_id, Some(SUBJECT));
    }
    let vocabulary = vocabulary(db);
    let mut input =
        FixtureExtraction::new(&vocabulary, called.text, &[(called.name, called.label)])
            .with_resolved_subject(called.alias);
    input.candidate(
        brain_core::nodes::AssertionKind::State,
        called.surface,
        &[called.name, called.other],
    );
    input.publish(db, memory_id, lsn);
}

fn offered_entities(
    db: &crate::MetadataDb,
    text: &str,
    preceding: &[&str],
    earlier: &[MemoryId],
) -> brain_core::nodes::KnownEntities {
    known_entities(
        &db.read_txn().unwrap(),
        &keys(),
        scope(),
        &[OPEN_ASSERTION_ENTITY_TYPE],
        text,
        preceding,
        earlier,
    )
    .unwrap()
}

fn names(offered: &brain_core::nodes::KnownEntities) -> Vec<(&str, &str)> {
    offered
        .iter()
        .map(|entity| (entity.name(), entity.kind()))
        .collect()
}

#[test]
fn a_memory_is_offered_the_entities_it_mentions_by_name_or_alias_in_each_domain() {
    for called in &CALLED {
        let (_dir, db, first) = fixture();
        publish_called(&db, first, 10, called);
        for later in [called.by_alias, called.by_name] {
            let offered = offered_entities(&db, later, &[], &[]);
            assert_eq!(
                names(&offered),
                [(called.name, called.label)],
                "{later}: the entity it mentions"
            );
            let entity = offered
                .cited(&brain_core::nodes::KnownEntities::key(0))
                .unwrap();
            assert_eq!(
                entity.also_called(),
                [Box::<str>::from(called.alias)],
                "{later}: offered with its other recorded name"
            );
        }
        assert_eq!(
            names(&offered_entities(
                &db,
                "Nothing here names a known referent.",
                &[],
                &[]
            )),
            names(&offered_entities(&db, "", &[], &[])),
            "{}: a memory mentioning no entity of a session with no earlier turn is offered \
             only the space's most mentioned entities",
            called.name
        );
    }
}

#[test]
fn a_memory_is_offered_the_entities_its_session_mentions_in_each_domain() {
    for called in &CALLED {
        let (_dir, db, first) = fixture();
        publish_called(&db, first, 10, called);
        let quiet = "It happened again today.";
        assert_eq!(
            names(&offered_entities(&db, quiet, &[called.by_alias], &[])),
            [(called.name, called.label)],
            "{}: an entity a preceding turn mentions",
            called.name
        );
        assert_eq!(
            names(&offered_entities(&db, quiet, &[], &[first])),
            [(called.name, called.label)],
            "{}: an entity an earlier memory of the session cites",
            called.name
        );
        assert_eq!(
            names(&offered_entities(
                &db,
                called.by_name,
                &[called.by_alias],
                &[first]
            ))
            .len(),
            1,
            "{}: one entity mentioned and cited several ways is offered once",
            called.name
        );
    }
}

#[test]
fn a_memory_using_the_plural_is_offered_the_entity_named_in_the_singular_in_each_domain() {
    let cases = [
        (
            "The turtle ate lettuce.",
            "turtle",
            "ate",
            "lettuce",
            "Both turtles are asleep.",
        ),
        (
            "The failing build blocked the release.",
            "failing build",
            "blocked",
            "the release",
            "Two failing builds are green now.",
        ),
        (
            "The blood panel showed anemia.",
            "blood panel",
            "showed",
            "anemia",
            "Both BLOOD PANELS were repeated.",
        ),
    ];
    for (text, name, surface, other, later) in cases {
        let (_dir, db, first) = fixture();
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, text, &[(name, "thing")]);
        input.candidate(
            brain_core::nodes::AssertionKind::State,
            surface,
            &[name, other],
        );
        input.publish(&db, first, 10);
        assert_eq!(
            names(&offered_entities(&db, later, &[], &[])),
            [(name, "thing")],
            "{later}"
        );
        if name != "turtle" {
            assert_eq!(
                names(&offered_entities(
                    &db,
                    "The second turtle bed is empty.",
                    &[],
                    &[]
                )),
                names(&offered_entities(&db, "", &[], &[])),
                "{name}: a memory not mentioning it is offered it only as one of the space's \
                 most mentioned entities"
            );
        }
    }
}

#[test]
fn the_entities_offered_to_one_memory_are_bounded() {
    let (_dir, db, first) = fixture();
    let count = brain_core::nodes::KnownEntities::MAX + 6;
    let spelled: Vec<String> = (0..count).map(|index| format!("Sensor S{index}")).collect();
    let mut cited = Vec::with_capacity(count);
    for (index, name) in spelled.iter().enumerate() {
        let memory_id = if index == 0 {
            first
        } else {
            memory(index as u64 + 1)
        };
        if index > 0 {
            seed_memory(&db, memory_id, Some(SUBJECT));
        }
        let text = format!("{name} tripped the breaker.");
        let vocabulary = vocabulary(&db);
        let mut input = FixtureExtraction::new(&vocabulary, &text, &[(name.as_str(), "thing")]);
        input.candidate(
            brain_core::nodes::AssertionKind::State,
            "tripped",
            &[name.as_str(), "the breaker"],
        );
        input.publish(&db, memory_id, 10 + index as u64);
        cited.push(memory_id);
    }
    let every_name = spelled.join(", ");
    let offered = offered_entities(&db, &every_name, &[], &[]);
    assert_eq!(offered.len(), brain_core::nodes::KnownEntities::MAX);
    assert_eq!(offered.iter().next().unwrap().name(), "Sensor S0");
    let session = offered_entities(&db, "It happened again.", &[], &cited);
    assert_eq!(session.len(), brain_core::nodes::KnownEntities::MAX);
}

#[test]
fn a_memory_of_an_empty_space_is_offered_no_entity() {
    let (_dir, db, _first) = fixture();
    for text in [
        "Joanna Reyes joined the climbing club.",
        "Pump P-7 tripped the breaker.",
        "",
    ] {
        assert!(
            offered_entities(&db, text, &[text], &[memory(1)]).is_empty(),
            "{text}"
        );
    }
}

/// Publishes `called` from each of `memories`, its first at `lsn`.
fn publish_called_from(db: &crate::MetadataDb, memories: &[MemoryId], lsn: u64, called: &Called) {
    for (offset, &memory_id) in memories.iter().enumerate() {
        publish_called(db, memory_id, lsn + offset as u64, called);
    }
}

#[test]
fn a_memory_mentioning_nothing_is_offered_the_most_mentioned_entities_of_its_space_in_each_domain()
{
    // (more mentioned, less mentioned): a club member over a filed party,
    // and a pump over a club member.
    for (more, less) in [(&CALLED[0], &CALLED[2]), (&CALLED[1], &CALLED[0])] {
        let (_dir, db, first) = fixture();
        publish_called_from(&db, &[first, memory(2), memory(3)], 10, more);
        publish_called_from(&db, &[memory(4)], 20, less);
        let quiet = "It happened again today.";
        assert_eq!(
            names(&offered_entities(&db, quiet, &[], &[])),
            [(more.name, more.label), (less.name, less.label)],
            "{}: the most mentioned first",
            more.name
        );
        // A mentioned entity still comes before the space's ranking, and is
        // offered once.
        assert_eq!(
            names(&offered_entities(&db, less.by_alias, &[], &[])),
            [(less.name, less.label), (more.name, more.label)],
            "{}: mentioned before ranked",
            less.name
        );
        // A session's cited entity comes before the ranking too.
        assert_eq!(
            names(&offered_entities(&db, quiet, &[], &[memory(4)])),
            [(less.name, less.label), (more.name, more.label)],
            "{}: cited by the session before ranked",
            less.name
        );
    }
}

#[test]
fn a_tombstoned_entity_leaves_its_spaces_mention_ranking_in_each_domain() {
    use crate::tables::entity::ENTITIES_TABLE;
    use crate::tables::entity_mention::EntityMentionRanking;
    use redb::ReadableTable;

    for called in [&CALLED[1], &CALLED[2]] {
        let (_dir, db, first) = fixture();
        publish_called_from(&db, &[first, memory(2)], 10, called);
        let ranked = |db: &crate::MetadataDb| {
            let read = db.read_txn().unwrap();
            EntityMentionRanking::open(&read, scope())
                .unwrap()
                .most_mentioned(8)
                .unwrap()
        };
        let ranking = ranked(&db);
        assert_eq!(ranking.len(), 1, "{}: {ranking:?}", called.name);
        assert_eq!(ranking[0].1, 2, "{}: cited by two memories", called.name);
        let id = ranking[0].0;
        let read = db.read_txn().unwrap();
        assert!(read
            .open_table(ENTITIES_TABLE)
            .unwrap()
            .get(id.to_bytes())
            .unwrap()
            .is_some());
        drop(read);
        let write = db.write_txn().unwrap();
        crate::entity::ops::entity_tombstone(&write, &keys(), id).unwrap();
        write.commit().unwrap();
        assert!(ranked(&db).is_empty(), "{}", called.name);
        assert!(
            offered_entities(&db, "It happened again today.", &[], &[]).is_empty(),
            "{}: a tombstoned entity is not offered",
            called.name
        );
    }
}
