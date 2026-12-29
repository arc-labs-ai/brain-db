//! Recall's subject lookup obeys the single-holder rule for spellings a
//! memory stated: one live holder is named, two holders name neither, and a
//! demoted spelling, a spelling whose memory is gone, or one recorded after
//! the read's pin names nothing.

use brain_core::nodes::entity::AliasEvidence;
use brain_core::{
    Entity, EntityId, MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier,
};

use super::{InventoryBudget, InventoryMatch, ScopedRecallInventory};
use crate::entity::ops::{
    entity_put_named, entity_record_resolved_alias, normalize_name, MentionOrder, MentionWrite,
};
use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use crate::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
use crate::tables::scope::RowScope;
use crate::test_support::FixtureGraphWrite;

const SPACE: [u8; 16] = [0xC3; 16];
const T0: u64 = 1_700_000_000_000_000_000;
const PROBES: usize = 16_384;

/// One domain: the fixture entity type, the entity a memory states a
/// spelling for, the spelling, and another entity's name.
const DOMAINS: [(&str, &str, &str, &str); 3] = [
    ("Person", "Imani Okafor", "IO", "Ines Ortega"),
    ("Organization", "Lindgren Textiles", "LT", "Lakeside Tiles"),
    ("Concept", "rtr-07", "Seven", "sw-07"),
];

fn scope() -> RowScope {
    RowScope::from_bytes(1, SPACE)
}

fn memory(slot: u64) -> MemoryId {
    MemoryId::pack(1, slot, 1)
}

fn open() -> (tempfile::TempDir, crate::MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = crate::MetadataDb::open(dir.path().join("inventory.redb")).unwrap();
    (dir, db)
}

/// An active memory of the space.
fn seed_memory(db: &crate::MetadataDb, id: MemoryId) {
    let txn = db.write_txn().unwrap();
    let row = MemoryMetadata::new_active(
        id,
        NamespaceId(1),
        SpaceId::from(SPACE),
        SessionId(4),
        id.slot(),
        id.version(),
        None,
        TrustTier::Observed,
        MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        T0,
    );
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(&id.to_be_bytes(), row)
        .unwrap();
    txn.commit().unwrap();
}

fn remove_memory(db: &crate::MetadataDb, id: MemoryId) {
    let txn = db.write_txn().unwrap();
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .remove(&id.to_be_bytes())
        .unwrap();
    txn.commit().unwrap();
}

/// Live entities of `entity_type` named `names`, mentioned by the published
/// source memory 1 and recorded at `at`.
fn put_entities(
    db: &crate::MetadataDb,
    entity_type: &str,
    names: &[&str],
    at: u64,
) -> Vec<EntityId> {
    let keys = fixture_entity_keys();
    let scope = scope();
    let txn = FixtureGraphWrite::begin(db, scope, at);
    let kind = crate::test_support::fixture_entity_type(&txn, scope.namespace_id, entity_type);
    let ids: Vec<EntityId> = names.iter().map(|_| EntityId::new()).collect();
    crate::test_support::write_memory(&txn, scope, memory(1)).unwrap();
    for (id, name) in ids.iter().zip(names) {
        entity_put_named(
            &txn,
            &keys,
            scope,
            &Entity::new_active(*id, kind, (*name).into(), normalize_name(name), at),
            None,
            SessionId::NONE,
            memory(1),
            at,
        )
        .unwrap();
    }
    txn.track_memory(memory(1));
    txn.publish();
    ids
}

/// Records that `memory_id` stated `spelling` for `entity` at `at`.
fn state(db: &crate::MetadataDb, entity: EntityId, spelling: &str, memory_id: MemoryId, at: u64) {
    let keys = fixture_entity_keys();
    let txn = db.write_txn().unwrap();
    entity_record_resolved_alias(
        &txn,
        &keys,
        entity,
        AliasEvidence::Stated,
        &MentionWrite::named(FIXTURE_SUBJECT, SessionId::NONE, memory_id, at, spelling),
        MentionOrder::Arrival,
    )
    .unwrap();
    txn.commit().unwrap();
}

fn lookup(db: &crate::MetadataDb, span: &str, cutoff: Option<u64>) -> InventoryMatch<EntityId> {
    let read = db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let inventory = ScopedRecallInventory::new(&read, scope(), &keys, &|_, _| true, &|_| true);
    let mut budget = InventoryBudget::new(256, PROBES, 128);
    match cutoff {
        None => inventory.lookup_subjects(span, &mut budget),
        Some(cutoff) => inventory.lookup_subjects_at_record(span, cutoff, &mut budget),
    }
    .unwrap()
}

#[test]
fn recall_names_the_one_holder_of_a_stated_spelling_and_neither_of_two() {
    for (entity_type, name, spelling, other) in DOMAINS {
        let (_dir, db) = open();
        seed_memory(&db, memory(2));
        seed_memory(&db, memory(3));
        let ids = put_entities(&db, entity_type, &[name, other], T0);
        let (first, second) = (ids[0], ids[1]);

        state(&db, first, spelling, memory(2), T0 + 1);
        assert_eq!(
            lookup(&db, spelling, None),
            InventoryMatch::Unique(first),
            "{spelling}: the one stated holder is named"
        );
        assert_eq!(
            lookup(&db, spelling, Some(T0)),
            InventoryMatch::Unknown,
            "{spelling}: a spelling stated after the pin names nothing"
        );

        state(&db, second, spelling, memory(3), T0 + 2);
        assert_eq!(
            lookup(&db, spelling, None),
            InventoryMatch::Unknown,
            "{spelling}: two stated holders name neither"
        );
    }
}

#[test]
fn recall_names_nothing_through_a_demoted_or_unsupported_stated_spelling() {
    for (entity_type, name, spelling, _) in DOMAINS {
        let (_dir, db) = open();
        seed_memory(&db, memory(2));
        let stated = put_entities(&db, entity_type, &[name], T0)[0];
        state(&db, stated, spelling, memory(2), T0 + 1);
        let named = put_entities(&db, entity_type, &[spelling], T0 + 2)[0];
        assert_eq!(
            lookup(&db, spelling, None),
            InventoryMatch::Unique(named),
            "{spelling}: the confirmed name binds and the demoted spelling does not"
        );

        let (_dir, db) = open();
        seed_memory(&db, memory(2));
        let stated = put_entities(&db, entity_type, &[name], T0)[0];
        state(&db, stated, spelling, memory(2), T0 + 1);
        assert_eq!(lookup(&db, spelling, None), InventoryMatch::Unique(stated));
        remove_memory(&db, memory(2));
        assert_eq!(
            lookup(&db, spelling, None),
            InventoryMatch::Unknown,
            "{spelling}: a spelling whose memory is gone names nothing"
        );
    }
}
