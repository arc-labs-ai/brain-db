//! Recall's subject lookup obeys the single-holder rule for descriptions:
//! a question describing the one entity holding it names it, confirmed or
//! open, two confirmed holders name neither, and an open co-holder of a
//! confirmed entity is an unresolved reference beside it.

use brain_core::{Entity, EntityId, SessionId};

use super::{InventoryBudget, InventoryMatch, ScopedRecallInventory};
use crate::entity::descriptions::hold_description;
use crate::entity::ops::{entity_put_named, normalize_name};
use crate::open_reference::OpenReferenceKey;
use crate::tables::entity::{OpenIdentity, ENTITIES_TABLE};
use crate::tables::entity_mention::fixture_entity_keys;
use crate::tables::scope::RowScope;
use crate::test_support::FixtureGraphWrite;
use redb::ReadableTable;

const SPACE: [u8; 16] = [0xD4; 16];
const T0: u64 = 1_700_000_000_000_000_000;
const PROBES: usize = 16_384;

/// One domain: the fixture entity type, two entities' names and the
/// description a question uses for one of them.
const DOMAINS: [(&str, &str, &str, &str); 3] = [
    ("Concept", "Biscuit", "Pepper", "the dog"),
    ("Person", "Ruth Adeyemi", "Omar Haddad", "the team lead"),
    ("Concept", "gen-b2", "gen-c4", "the standby generator"),
];

fn scope() -> RowScope {
    RowScope::from_bytes(1, SPACE)
}

fn open() -> (tempfile::TempDir, crate::MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("inventory.redb")).unwrap();
    (dir, db)
}

/// Live confirmed entities of `entity_type` named `names`, mentioned by
/// one published source memory.
fn put_entities(db: &crate::MetadataDb, entity_type: &str, names: &[&str]) -> Vec<EntityId> {
    let keys = fixture_entity_keys();
    let scope = scope();
    let ids: Vec<EntityId> = names.iter().map(|_| EntityId::new()).collect();
    let source = brain_core::MemoryId::pack(1, 1, 1);
    let txn = FixtureGraphWrite::begin(db, scope, T0);
    let kind = crate::test_support::fixture_entity_type(&txn, scope.namespace_id, entity_type);
    crate::test_support::write_memory(&txn, scope, source).unwrap();
    for (id, name) in ids.iter().zip(names) {
        entity_put_named(
            &txn,
            &keys,
            scope,
            &Entity::new_active(*id, kind, (*name).into(), normalize_name(name), T0),
            None,
            SessionId::NONE,
            source,
            T0,
        )
        .unwrap();
    }
    txn.track_memory(source);
    txn.publish();
    ids
}

/// Holds `entity` under the description `words`.
fn describe(db: &crate::MetadataDb, entity: EntityId, words: &str) {
    let key =
        OpenReferenceKey::description(&fixture_entity_keys(), crate::TagGeneration::FIRST, words)
            .unwrap()
            .unwrap();
    let txn = db.write_txn().unwrap();
    hold_description(&txn, scope(), entity, key, key.tag()).unwrap();
    txn.commit().unwrap();
}

/// Turns `entity` into an open entity, as one created for a referring role
/// no identity resolved.
fn reopen(db: &crate::MetadataDb, entity: EntityId) {
    let txn = db.write_txn().unwrap();
    {
        let mut table = txn.open_table(ENTITIES_TABLE).unwrap();
        let row = table.get(&entity.to_bytes()).unwrap().unwrap().value();
        table
            .insert(&entity.to_bytes(), row.opened(OpenIdentity::Described))
            .unwrap();
    }
    txn.commit().unwrap();
}

fn lookup(db: &crate::MetadataDb, span: &str) -> InventoryMatch<EntityId> {
    let read = db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let inventory = ScopedRecallInventory::new(&read, scope(), &keys, &|_, _| true, &|_| true);
    let mut budget = InventoryBudget::new(256, PROBES, 128);
    inventory.lookup_subjects(span, &mut budget).unwrap()
}

#[test]
fn a_question_describing_the_one_holder_names_it_and_two_holders_name_neither() {
    for (entity_type, first, second, description) in DOMAINS {
        let (_dir, db) = open();
        let ids = put_entities(&db, entity_type, &[first, second]);
        assert_eq!(
            lookup(&db, description),
            InventoryMatch::Unknown,
            "{description}: a description no entity holds names nothing"
        );

        describe(&db, ids[0], description);
        assert_eq!(
            lookup(&db, description),
            InventoryMatch::Unique(ids[0]),
            "{description}: the one holder is named"
        );
        assert_eq!(
            lookup(&db, first),
            InventoryMatch::Unique(ids[0]),
            "{first}: names still resolve first"
        );

        describe(&db, ids[1], description);
        assert_eq!(
            lookup(&db, description),
            InventoryMatch::Unknown,
            "{description}: two holders name neither"
        );
    }
}

#[test]
fn an_open_co_holder_of_a_description_leaves_its_confirmed_holder_named_at_recall() {
    for (entity_type, first, second, description) in DOMAINS {
        let (_dir, db) = open();
        let ids = put_entities(&db, entity_type, &[first, second]);
        describe(&db, ids[0], description);
        describe(&db, ids[1], description);
        reopen(&db, ids[1]);
        assert_eq!(
            lookup(&db, description),
            InventoryMatch::Unique(ids[0]),
            "{description}: only the confirmed holder counts"
        );
    }
}

#[test]
fn an_open_entity_alone_holding_a_description_is_named_at_recall() {
    for (entity_type, first, second, description) in DOMAINS {
        let (_dir, db) = open();
        let ids = put_entities(&db, entity_type, &[first, second]);
        describe(&db, ids[0], description);
        reopen(&db, ids[0]);
        assert_eq!(
            lookup(&db, description),
            InventoryMatch::Unique(ids[0]),
            "{description}: the only holder is named, open or not"
        );
        describe(&db, ids[1], description);
        reopen(&db, ids[1]);
        assert_eq!(
            lookup(&db, description),
            InventoryMatch::Unknown,
            "{description}: two open holders name neither"
        );
    }
}
