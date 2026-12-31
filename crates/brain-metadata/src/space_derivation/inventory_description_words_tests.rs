//! Recall's subject lookup reads a description's words across anchors: a
//! cue naming no anchor ("the build server") names the one entity holding
//! those words whichever entity each description is scoped to ("my build
//! server" said by one speaker). The unscoped description answers first;
//! several holders, or more rows than a lookup reads, name none. Bindings
//! never read across anchors: each anchored description keeps its own
//! single holder.

use std::sync::Arc;

use brain_core::{Entity, EntityId, MemoryId, SessionId};
use redb::ReadableTable;

use super::{InventoryBudget, InventoryMatch, ScopedRecallInventory};
use crate::entity::descriptions::{describe_entity, description_holder, DescriptionHolder};
use crate::entity::duplicates::MAX_REFERENCE_HOLDERS;
use crate::entity::key_words::{description_tag, keep_words, StatedBy, Words};
use crate::entity::merge::{confirm_open_entity, merge_entity, unmerge_entity, MergeActor};
use crate::entity::ops::{entity_put_named, entity_tombstone, normalize_name};
use crate::open_reference::OpenReferenceKey;
use crate::tables::entity::{
    KeyWordsUse, OpenIdentity, ENTITIES_TABLE, ENTITY_DESCRIPTION_WORDS_TABLE,
};
use crate::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
use crate::tables::scope::RowScope;
use crate::test_support::FixtureGraphWrite;

const SPACE: [u8; 16] = [0xD5; 16];
const T0: u64 = 1_700_000_000_000_000_000;
const PROBES: usize = 16_384;

/// One domain: the type of the described entities, two of their names, two
/// speakers' names, and the description each speaker gives one of them.
struct Domain {
    entity_type: &'static str,
    held: [&'static str; 2],
    speakers: [&'static str; 2],
    words: &'static str,
}

const DOMAINS: [Domain; 3] = [
    Domain {
        entity_type: "Concept",
        held: ["bld-07", "bld-12"],
        speakers: ["Tomasz Wolak", "Priya Raman"],
        words: "build server",
    },
    Domain {
        entity_type: "Person",
        held: ["Ruth Adeyemi", "Omar Haddad"],
        speakers: ["Imani Okafor", "Kofi Mensah"],
        words: "night nurse",
    },
    Domain {
        entity_type: "Organization",
        held: ["Harlow Pike LLP", "Marsh Quill LLP"],
        speakers: ["Harriet Vance", "Lena Dorsey"],
        words: "opposing firm",
    },
];

fn scope() -> RowScope {
    RowScope::from_bytes(1, SPACE)
}

fn open() -> (tempfile::TempDir, crate::MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let mut db = crate::MetadataDb::open(dir.path().join("inventory.redb")).unwrap();
    db.set_entity_keys(Arc::new(fixture_entity_keys()));
    (dir, db)
}

/// Live confirmed entities of `entity_type` named `names`, mentioned by the
/// published source memory in `slot`.
fn put_entities(
    db: &crate::MetadataDb,
    slot: u64,
    entity_type: &str,
    names: &[&str],
) -> Vec<EntityId> {
    let keys = fixture_entity_keys();
    let scope = scope();
    let ids: Vec<EntityId> = names.iter().map(|_| EntityId::new()).collect();
    let source = MemoryId::pack(1, slot, 1);
    let txn = FixtureGraphWrite::begin(db, scope, T0 + slot);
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
            T0 + slot,
        )
        .unwrap();
    }
    txn.track_memory(source);
    txn.publish();
    ids
}

/// The described entities and the speakers of `domain`.
fn cast(db: &crate::MetadataDb, domain: &Domain) -> (Vec<EntityId>, Vec<EntityId>) {
    let held = put_entities(db, 1, domain.entity_type, &domain.held);
    let speakers = put_entities(db, 2, "Person", &domain.speakers);
    (held, speakers)
}

/// Holds `entity` under `words` scoped to `anchor`, or unscoped.
fn describe(db: &crate::MetadataDb, entity: EntityId, words: &str, anchor: Option<EntityId>) {
    let txn = db.write_txn().unwrap();
    describe_entity(
        &txn,
        &fixture_entity_keys(),
        scope(),
        entity,
        words,
        anchor,
        StatedBy {
            memory: MemoryId::pack(1, 1, 1),
            subject: Some(FIXTURE_SUBJECT),
        },
    )
    .unwrap()
    .expect("a description");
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

fn merge(db: &crate::MetadataDb, survivor: EntityId, merged: EntityId, at: u64) {
    let txn = FixtureGraphWrite::begin(db, scope(), at);
    merge_entity(
        &txn,
        survivor,
        merged,
        1.0,
        "reviewed".into(),
        MergeActor::System,
        crate::entity::merge::MergeAuthority::Reviewer,
        60,
        at,
    )
    .unwrap();
    txn.publish();
}

fn unmerge(db: &crate::MetadataDb, merged: EntityId, at: u64) {
    let txn = FixtureGraphWrite::begin(db, scope(), at);
    unmerge_entity(&txn, merged, MergeActor::System, at).unwrap();
    txn.publish();
}

fn tombstone(db: &crate::MetadataDb, entity: EntityId, at: u64) {
    let txn = FixtureGraphWrite::begin(db, scope(), at);
    entity_tombstone(&txn, &fixture_entity_keys(), entity).unwrap();
    txn.publish();
}

fn lookup(db: &crate::MetadataDb, span: &str) -> InventoryMatch<EntityId> {
    let read = db.read_txn().unwrap();
    let keys = fixture_entity_keys();
    let inventory = ScopedRecallInventory::new(&read, scope(), &keys, &|_, _| true, &|_| true);
    let mut budget = InventoryBudget::new(256, PROBES, 128);
    inventory.lookup_subjects(span, &mut budget).unwrap()
}

/// The single-holder verdict of `words` scoped to `anchor`, as a binding
/// reads it.
fn bound(db: &crate::MetadataDb, words: &str, anchor: Option<EntityId>) -> DescriptionHolder {
    let tag = OpenReferenceKey::anchored_description(
        &fixture_entity_keys(),
        crate::TagGeneration::FIRST,
        words,
        anchor,
    )
    .unwrap()
    .unwrap()
    .tag();
    let txn = db.write_txn().unwrap();
    let found = description_holder(&txn, scope(), tag).unwrap();
    txn.abort().unwrap();
    found
}

/// The words rows naming `entity` under `words`.
fn words_rows(db: &crate::MetadataDb, words: &str, entity: EntityId) -> usize {
    let tag =
        OpenReferenceKey::description(&fixture_entity_keys(), crate::TagGeneration::FIRST, words)
            .unwrap()
            .unwrap()
            .tag();
    let (ns, space) = (scope().namespace_id, scope().space_id_bytes);
    let read = db.read_txn().unwrap();
    let table = read.open_table(ENTITY_DESCRIPTION_WORDS_TABLE).unwrap();
    let id = entity.to_bytes();
    table
        .range((ns, space, tag, id, [0; 32])..=(ns, space, tag, id, [0xFF; 32]))
        .unwrap()
        .count()
}

#[test]
fn a_cue_naming_no_anchor_names_the_one_holder_of_a_description_scoped_to_an_anchor() {
    for domain in DOMAINS {
        let (_dir, db) = open();
        let (held, speakers) = cast(&db, &domain);
        assert_eq!(lookup(&db, domain.words), InventoryMatch::Unknown);
        describe(&db, held[0], domain.words, Some(speakers[0]));
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unique(held[0]),
            "{}: the one holder across anchors is named",
            domain.words
        );
        reopen(&db, held[0]);
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unique(held[0]),
            "{}: open or confirmed, the only holder is named",
            domain.words
        );
    }
}

#[test]
fn holders_of_the_same_words_under_two_anchors_name_neither_and_each_binding_keeps_its_own() {
    for domain in DOMAINS {
        let (_dir, db) = open();
        let (held, speakers) = cast(&db, &domain);
        describe(&db, held[0], domain.words, Some(speakers[0]));
        describe(&db, held[1], domain.words, Some(speakers[1]));
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unknown,
            "{}: two speakers' holders name neither",
            domain.words
        );
        assert_eq!(
            bound(&db, domain.words, Some(speakers[0])),
            DescriptionHolder::One(held[0]),
            "{}: the first speaker's description binds its own holder",
            domain.words
        );
        assert_eq!(
            bound(&db, domain.words, Some(speakers[1])),
            DescriptionHolder::One(held[1]),
            "{}: the second speaker's description binds its own holder",
            domain.words
        );
        assert_eq!(
            bound(&db, domain.words, None),
            DescriptionHolder::Absent,
            "{}: no binding reads the words across anchors",
            domain.words
        );
    }
}

#[test]
fn the_unscoped_description_answers_before_any_anchored_one() {
    for domain in DOMAINS {
        let (_dir, db) = open();
        let (held, speakers) = cast(&db, &domain);
        describe(&db, held[0], domain.words, None);
        describe(&db, held[1], domain.words, Some(speakers[0]));
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unique(held[0]),
            "{}: the unscoped holder is named",
            domain.words
        );

        // Two unscoped holders are ambiguous; no anchored holder decides.
        let (_dir, db) = open();
        let (held, speakers) = cast(&db, &domain);
        describe(&db, held[0], domain.words, None);
        describe(&db, held[1], domain.words, None);
        describe(&db, held[0], domain.words, Some(speakers[0]));
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unknown,
            "{}: an ambiguous unscoped description names none",
            domain.words
        );
    }
}

#[test]
fn merging_two_anchored_holders_names_the_survivor_and_unmerging_names_neither_again() {
    for domain in DOMAINS {
        let (_dir, db) = open();
        let (held, speakers) = cast(&db, &domain);
        describe(&db, held[0], domain.words, Some(speakers[0]));
        describe(&db, held[1], domain.words, Some(speakers[1]));
        merge(&db, held[0], held[1], T0 + 10);
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unique(held[0]),
            "{}: one survivor holds both speakers' descriptions",
            domain.words
        );
        unmerge(&db, held[1], T0 + 11);
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unknown,
            "{}: unmerged, two holders again",
            domain.words
        );
    }
}

#[test]
fn merging_an_anchor_rekeys_its_descriptions_under_the_same_words() {
    for domain in DOMAINS {
        let (_dir, db) = open();
        let (held, speakers) = cast(&db, &domain);
        describe(&db, held[0], domain.words, Some(speakers[1]));
        merge(&db, speakers[0], speakers[1], T0 + 10);
        assert_eq!(
            bound(&db, domain.words, Some(speakers[0])),
            DescriptionHolder::One(held[0]),
            "{}: the description is scoped to the surviving anchor",
            domain.words
        );
        assert_eq!(lookup(&db, domain.words), InventoryMatch::Unique(held[0]));
        assert_eq!(
            words_rows(&db, domain.words, held[0]),
            1,
            "{}: one words row follows the re-keyed description",
            domain.words
        );
        unmerge(&db, speakers[1], T0 + 11);
        assert_eq!(
            bound(&db, domain.words, Some(speakers[1])),
            DescriptionHolder::One(held[0]),
            "{}: unmerged, the description is scoped to its anchor again",
            domain.words
        );
        assert_eq!(lookup(&db, domain.words), InventoryMatch::Unique(held[0]));
        assert_eq!(words_rows(&db, domain.words, held[0]), 1);
    }
}

#[test]
fn a_tombstoned_holder_holds_its_words_no_more() {
    for domain in DOMAINS {
        let (_dir, db) = open();
        let (held, speakers) = cast(&db, &domain);
        describe(&db, held[0], domain.words, Some(speakers[0]));
        describe(&db, held[1], domain.words, Some(speakers[1]));
        tombstone(&db, held[1], T0 + 10);
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unique(held[0]),
            "{}: the remaining holder is named",
            domain.words
        );
        tombstone(&db, held[0], T0 + 11);
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unknown,
            "{}: no live holder names nothing",
            domain.words
        );
    }
}

#[test]
fn a_lookup_reads_the_words_rows_up_to_its_cap_and_one_row_past_it_names_none() {
    for domain in DOMAINS {
        let (_dir, db) = open();
        let names: Vec<String> = (0..=MAX_REFERENCE_HOLDERS)
            .map(|index| format!("{} {index}", domain.speakers[0]))
            .collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let anchors = put_entities(&db, 3, "Person", &names);
        let held = put_entities(&db, 1, domain.entity_type, &domain.held);
        for anchor in &anchors[..MAX_REFERENCE_HOLDERS] {
            describe(&db, held[0], domain.words, Some(*anchor));
        }
        assert_eq!(
            words_rows(&db, domain.words, held[0]),
            MAX_REFERENCE_HOLDERS
        );
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unique(held[0]),
            "{}: every row read names one holder",
            domain.words
        );
        describe(
            &db,
            held[0],
            domain.words,
            Some(anchors[MAX_REFERENCE_HOLDERS]),
        );
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unknown,
            "{}: one row past the cap names none",
            domain.words
        );
    }
}

#[test]
fn confirming_an_open_entity_holds_its_anchored_words_for_recall() {
    for domain in DOMAINS {
        let (_dir, db) = open();
        let (held, speakers) = cast(&db, &domain);
        reopen(&db, held[0]);
        let keys = fixture_entity_keys();
        let txn = db.write_txn().unwrap();
        let tag = description_tag(
            &keys,
            crate::TagGeneration::FIRST,
            domain.words,
            Some(speakers[0]),
        )
        .unwrap()
        .unwrap();
        keep_words(
            &txn,
            &keys,
            scope(),
            held[0],
            KeyWordsUse::DescriptionKey,
            tag,
            Words {
                text: domain.words,
                anchor: Some(speakers[0]),
                shape: None,
            },
            StatedBy {
                memory: MemoryId::pack(1, 1, 1),
                subject: Some(FIXTURE_SUBJECT),
            },
        )
        .unwrap();
        txn.commit().unwrap();
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unknown,
            "{}: words an open entity keeps are held by nothing",
            domain.words
        );
        let txn = FixtureGraphWrite::begin(&db, scope(), T0 + 10);
        confirm_open_entity(&txn, scope(), held[0], T0 + 10).unwrap();
        txn.publish();
        assert_eq!(
            bound(&db, domain.words, Some(speakers[0])),
            DescriptionHolder::One(held[0])
        );
        assert_eq!(
            lookup(&db, domain.words),
            InventoryMatch::Unique(held[0]),
            "{}: confirmed, it holds the words across anchors",
            domain.words
        );
    }
}
