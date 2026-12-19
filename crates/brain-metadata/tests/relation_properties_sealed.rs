//! A relation's properties are payload, through the real write path.
//!
//! §9a's PAYLOAD list names relation rows, and §6b says a relation row
//! belongs to the subject whose memory asserted it. These tests take the
//! whole route — `relation_create` into the store, then a read back out
//! of `relation_metadata` — and assert the three things that make
//! "payload" mean something:
//!
//! - the properties are readable only under the contributing subject's
//!   data key, and only against this row's own associated data;
//! - destroying that key makes them unreadable while the row's **shape**
//!   is still enumerable, because erasure has to be able to find what to
//!   remove;
//! - a write that cannot name a contributing subject is refused rather
//!   than storing properties in the clear.
//!
//! The projection assertions in `tables::relation` pin the same
//! properties at the row level; these pin them after a commit, where a
//! plaintext column would actually be on disk.

use brain_core::{
    Cardinality, Entity, EntityId, EntityType, ExtractorId, MemoryId, NamespaceId, Relation,
    RelationId, RelationTypeId, SessionId,
};
use brain_metadata::entity::ops::{entity_put_named, normalize_name};
use brain_metadata::relation::types::relation_type_intern;
use brain_metadata::tables::entity_mention::{InMemoryEntityKeys, SubjectId, KEY_LEN};
use brain_metadata::tables::relation::RELATION_METADATA_TABLE;
use brain_metadata::{
    relation_create, relation_properties, relation_with_properties, DeclScope, InMemorySpaceKeys,
    MentionKeyError, MetadataDb, RelationAttribution, RelationMetadata, RelationOpError,
    RelationPropertyError, RowScope,
};
use redb::ReadableTable;

const T0: u64 = 1_700_000_000_000_000_000;
const PROPERTIES: &[u8] = b"since=2024-03-01;weight=0.80";

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16])
}

fn other_scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xCD; 16])
}

fn alice() -> SubjectId {
    SubjectId::from_bytes([0xA1; 16])
}

fn bob() -> SubjectId {
    SubjectId::from_bytes([0xB0; 16])
}

/// A key source holding both subjects' data keys, with a fixed tag key
/// so a tag computed in one transaction matches one computed in the next.
fn keys() -> InMemoryEntityKeys {
    let mut k = InMemoryEntityKeys::new([0x5A; KEY_LEN]);
    k.mint_subject(alice()).unwrap();
    k.mint_subject(bob()).unwrap();
    k
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("md.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
    .with_space_keys(std::sync::Arc::new(InMemorySpaceKeys::new()));
    (dir, db)
}

fn make_entity(db: &MetadataDb, keys: &InMemoryEntityKeys, name: &str) -> EntityId {
    let id = EntityId::new();
    let e = Entity::new_active(
        id,
        EntityType::PERSON_ID,
        name.into(),
        normalize_name(name),
        T0,
    );
    let wtxn = db.write_txn().unwrap();
    entity_put_named(
        &wtxn,
        keys,
        scope(),
        &e,
        Some(alice()),
        SessionId::DEFAULT,
        MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn intern_type(db: &MetadataDb, name: &str) -> RelationTypeId {
    let wtxn = db.write_txn().unwrap();
    let id = relation_type_intern(
        &wtxn,
        DeclScope::base("test"),
        name,
        None,
        None,
        Cardinality::ManyToMany,
        false,
        1,
        "",
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn relation(t: RelationTypeId, from: EntityId, to: EntityId, properties: &[u8]) -> Relation {
    let mut r = Relation::new_root(
        RelationId::new(),
        t,
        from,
        to,
        0.9,
        vec![MemoryId::from_raw(1)],
        ExtractorId::from(0),
        T0,
        false,
    );
    r.properties_blob = properties.to_vec();
    r
}

/// The committed sidecar row for `id`.
fn stored(db: &MetadataDb, id: RelationId) -> RelationMetadata {
    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    let guard = t.get(&id.to_bytes()).unwrap().unwrap();
    guard.value()
}

/// A world with one relation asserted by Alice, carrying `PROPERTIES`.
struct World {
    _dir: tempfile::TempDir,
    db: MetadataDb,
    keys: InMemoryEntityKeys,
    relation_id: RelationId,
    from: EntityId,
    to: EntityId,
    relation_type: RelationTypeId,
}

fn world() -> World {
    let (dir, db) = open_db();
    let keys = keys();
    let from = make_entity(&db, &keys, "Priya");
    let to = make_entity(&db, &keys, "Acme Corp");
    let relation_type = intern_type(&db, "works_at");
    let r = relation(relation_type, from, to, PROPERTIES);

    let wtxn = db.write_txn().unwrap();
    let relation_id = relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Subject {
            subject: alice(),
            keys: &keys,
        },
        SessionId::from(31),
        &r,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();

    World {
        _dir: dir,
        db,
        keys,
        relation_id,
        from,
        to,
        relation_type,
    }
}

#[test]
fn a_committed_relations_properties_are_ciphertext_under_the_asserting_subjects_key() {
    let w = world();
    let row = stored(&w.db, w.relation_id);

    assert_eq!(
        row.asserted_by(),
        Some(alice()),
        "the row names its asserter"
    );
    assert!(row.has_properties());
    let encoded = <RelationMetadata as redb::Value>::as_bytes(&row);
    assert!(
        !encoded.windows(PROPERTIES.len()).any(|c| c == PROPERTIES),
        "the properties plaintext is in the committed row's bytes"
    );
    assert_eq!(
        relation_properties(&w.keys, scope(), w.relation_id, &row)
            .unwrap()
            .map(|p| p.to_vec()),
        Some(PROPERTIES.to_vec()),
        "and they open under the asserting subject's data key"
    );
    assert_eq!(
        relation_with_properties(&w.keys, scope(), w.relation_id, &row)
            .unwrap()
            .properties_blob,
        PROPERTIES.to_vec(),
    );
}

#[test]
fn a_relations_properties_do_not_open_under_another_subjects_key() {
    // Two subjects asserting the same edge produce two rows a walk
    // unions, so one subject's key is never the other's route in.
    let w = world();
    let row = stored(&w.db, w.relation_id);
    let mut moved = row.clone();
    moved.asserted_by_bytes = Some(bob().to_bytes());
    assert_eq!(
        relation_properties(&w.keys, scope(), w.relation_id, &moved).err(),
        Some(MentionKeyError::Unreadable),
    );
}

#[test]
fn a_relations_properties_do_not_open_against_another_row_space_or_instant() {
    // The seal's associated data is the scope-qualified relation row, so
    // relocating the ciphertext fails to open rather than decrypting as
    // the destination row's properties.
    let w = world();
    let row = stored(&w.db, w.relation_id);

    for (what, scope_, id, at) in [
        ("another row", scope(), RelationId::new(), T0),
        ("another space", other_scope(), w.relation_id, T0),
        ("another instant", scope(), w.relation_id, T0 + 1),
    ] {
        let mut moved = row.clone();
        moved.extracted_at_unix_nanos = at;
        assert_eq!(
            relation_properties(&w.keys, scope_, id, &moved).err(),
            Some(MentionKeyError::Unreadable),
            "the properties opened against {what}"
        );
    }

    // And a row phase 1 unnamed keeps ciphertext under a key it no longer
    // names. The read refuses rather than opening it under the
    // space-level key, which would be cover an erasure does not reach.
    let mut unattributed = row.clone();
    unattributed.asserted_by_bytes = None;
    assert_eq!(
        relation_properties(&w.keys, scope(), w.relation_id, &unattributed).err(),
        Some(MentionKeyError::VariantMismatch)
    );
}

#[test]
fn erasing_the_asserting_subject_hides_the_properties_and_keeps_the_shape_enumerable() {
    // Erasure phase 1 destroys the key; phase 2 collects. Between them
    // the row must still be findable by every index an erasure walks, or
    // there is nothing to collect.
    let mut w = world();
    let row = stored(&w.db, w.relation_id);
    assert!(relation_properties(&w.keys, scope(), w.relation_id, &row).is_ok());

    assert!(w.keys.destroy_subject(alice()));

    let row = stored(&w.db, w.relation_id);
    assert_eq!(
        relation_properties(&w.keys, scope(), w.relation_id, &row).err(),
        Some(MentionKeyError::NoSubjectKey),
        "the properties are unreadable the instant the key is gone"
    );

    // Everything an erasure needs to find this row is intact.
    assert_eq!(row.asserted_by(), Some(alice()));
    assert!(row.has_properties(), "the row still says it holds payload");
    assert_eq!(row.scope(), scope());
    assert_eq!(row.session(), SessionId::from(31));
    assert_eq!(row.entity_endpoints(), Some((w.from, w.to)));
    assert_eq!(
        row.relation_type_id,
        w.relation_type.raw(),
        "the edge's type survives, so the graph can be rebuilt without it"
    );
    assert_eq!(
        row.evidence_inline,
        vec![MemoryId::from_raw(1).to_be_bytes()]
    );

    // And the erasure enumeration still names it.
    let wtxn = w.db.write_txn().unwrap();
    assert_eq!(
        brain_metadata::relations_asserted_by(&wtxn, scope(), alice()).unwrap(),
        vec![w.relation_id],
        "a relation stays in its asserter's enumeration after the key dies"
    );
    drop(wtxn);
}

#[test]
fn a_create_that_names_no_subject_refuses_properties_rather_than_storing_them() {
    let (_dir, db) = open_db();
    let keys = keys();
    let from = make_entity(&db, &keys, "Priya");
    let to = make_entity(&db, &keys, "Acme Corp");
    let ty = intern_type(&db, "works_at");
    let r = relation(ty, from, to, PROPERTIES);

    let wtxn = db.write_txn().unwrap();
    let err = relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::from(31),
        &r,
        T0,
    )
    .expect_err("properties with no subject have no key to seal them under");
    assert!(matches!(
        err,
        RelationOpError::Properties(RelationPropertyError::Unattributed)
    ));
    drop(wtxn);

    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    assert!(
        t.get(&r.id.to_bytes()).unwrap().is_none(),
        "a refused create writes no row, so no plaintext lands"
    );
}

#[test]
fn an_edge_with_no_properties_needs_no_subject_and_joins_no_enumeration() {
    // A relation is still an edge without an asserter named: the shape
    // is written, and it is deliberately absent from every subject's
    // erasure enumeration so no erasure deletes a row nobody claimed.
    let (_dir, db) = open_db();
    let keys = keys();
    let from = make_entity(&db, &keys, "Priya");
    let to = make_entity(&db, &keys, "Acme Corp");
    let ty = intern_type(&db, "works_at");
    let r = relation(ty, from, to, b"");

    let wtxn = db.write_txn().unwrap();
    let id = relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::from(31),
        &r,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();

    let row = stored(&db, id);
    assert_eq!(row.asserted_by(), None);
    assert!(!row.has_properties());
    assert!(
        relation_properties(&keys, scope(), id, &row)
            .unwrap()
            .is_none(),
        "no properties is Ok(None), not a refusal"
    );

    let wtxn = db.write_txn().unwrap();
    for subject in [alice(), bob()] {
        assert!(
            brain_metadata::relations_asserted_by(&wtxn, scope(), subject)
                .unwrap()
                .is_empty(),
            "an unattributed edge belongs to no subject's erasure"
        );
    }
    drop(wtxn);
}

#[test]
fn a_create_under_a_destroyed_subjects_key_is_refused() {
    // An erased subject writes nothing more: there is no key left to
    // seal under, so the create refuses instead of landing a row whose
    // payload nobody can read.
    let (_dir, db) = open_db();
    let mut keys = keys();
    let from = make_entity(&db, &keys, "Priya");
    let to = make_entity(&db, &keys, "Acme Corp");
    let ty = intern_type(&db, "works_at");
    assert!(keys.destroy_subject(alice()));
    let r = relation(ty, from, to, PROPERTIES);

    let wtxn = db.write_txn().unwrap();
    let err = relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Subject {
            subject: alice(),
            keys: &keys,
        },
        SessionId::from(31),
        &r,
        T0,
    )
    .expect_err("a destroyed data key seals nothing");
    assert!(matches!(
        err,
        RelationOpError::Properties(RelationPropertyError::Key(MentionKeyError::NoSubjectKey))
    ));
}

#[test]
fn a_second_subject_asserting_the_same_edge_joins_the_existing_rows_enumeration() {
    // The write path folds a byte-identical edge onto the existing row,
    // and that fold is keyed on content with no subject in it. So the
    // second asserter joins the row rather than producing a duplicate,
    // and the row's properties stay the first asserter's.
    let w = world();
    let same = relation(w.relation_type, w.from, w.to, PROPERTIES);

    let wtxn = w.db.write_txn().unwrap();
    let folded = relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Subject {
            subject: bob(),
            keys: &w.keys,
        },
        SessionId::from(31),
        &same,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    assert_eq!(folded, w.relation_id, "one row, two contributors");

    let wtxn = w.db.write_txn().unwrap();
    assert_eq!(
        brain_metadata::relations_asserted_by(&wtxn, scope(), bob()).unwrap(),
        vec![w.relation_id],
    );
    assert_eq!(
        brain_metadata::relations_asserted_by(&wtxn, scope(), alice()).unwrap(),
        vec![w.relation_id],
    );
    drop(wtxn);

    let row = stored(&w.db, w.relation_id);
    assert_eq!(
        row.asserted_by(),
        Some(alice()),
        "the row's properties stay under the subject that wrote them"
    );
}

#[test]
fn a_shape_read_renders_no_properties_with_or_without_a_key() {
    // Every keyless read path projects the shape and never the payload,
    // so a listing cannot leak properties and cannot be made to look
    // like it lost them when a key dies.
    let mut w = world();
    let got = {
        let rtxn = w.db.read_txn().unwrap();
        brain_metadata::relation_get(&rtxn, w.relation_id)
            .unwrap()
            .unwrap()
    };
    assert!(got.properties_blob.is_empty());
    assert_eq!(got.id, w.relation_id);

    assert!(w.keys.destroy_subject(alice()));
    let after = {
        let rtxn = w.db.read_txn().unwrap();
        brain_metadata::relation_get(&rtxn, w.relation_id)
            .unwrap()
            .unwrap()
    };
    assert_eq!(
        after, got,
        "the shape a read renders does not depend on a key"
    );
}
