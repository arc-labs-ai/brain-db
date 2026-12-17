//! An update lands in the cell of the fact it updates: the owner offers a
//! memory the single-valued properties the space records for the entities the
//! memory names, and a fact restated into one of those cells supersedes the
//! earlier value, however the update worded its holder or property.

use super::liveness::{vocabulary, FixtureExtraction};
use super::*;
use crate::entity::ops::OPEN_ASSERTION_ENTITY_TYPE;
use crate::statement::statement_get;
use brain_core::nodes::{KnownProperties, PropertyValues, StateProperty};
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
    known_properties(
        &db.read_txn().unwrap(),
        &keys(),
        scope(),
        &[OPEN_ASSERTION_ENTITY_TYPE],
        text,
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
