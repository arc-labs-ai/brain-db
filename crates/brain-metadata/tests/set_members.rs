//! Set membership: each holder's distinct values under a relation sense, a
//! class or one object, kept exact by the statement lifecycle itself.
//!
//! The fixtures are deliberately from different domains and languages — a
//! patient's prescriptions, a team's services, a conversation's speakers and a
//! Spanish record — because nothing in the index may depend on one domain's
//! words.

use brain_core::{
    Entity, EntityId, EntityType, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId,
    NamespaceId, Polarity, PredicateId, SessionId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TombstoneReason, TrustTier, WriterChannel,
};
use brain_metadata::entity::merge::{merge_entity, MergeActor};
use brain_metadata::entity::ops::{entity_put_named, normalize_name};
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::{statement_create, statement_tombstone, write_statement_rows};
use brain_metadata::tables::entity_class::ClassTagWriter;
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::set_members::{
    member_claims, set_bounds, set_len, set_rows, SetEntry, SetKey, SetMember, SetRow,
    SET_MEMBERS_TABLE, SET_MEMBER_CLAIMS_TABLE,
};
use brain_metadata::{DeclScope, MetadataDb, RowScope};
use redb::ReadableTable;

const T0: u64 = 1_700_000_000_000_000_000;
const DAY: u64 = 86_400_000_000_000;
const DRUG: EntityTypeId = EntityTypeId(41);
const SERVICE: EntityTypeId = EntityTypeId(42);

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16])
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    (dir, db)
}

fn put_entity(db: &MetadataDb, name: &str) -> EntityId {
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &Entity::new_active(
            id,
            EntityType::PERSON_ID,
            name.into(),
            normalize_name(name),
            T0,
        ),
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::NONE,
        MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn intern(db: &MetadataDb, name: &str) -> PredicateId {
    let wtxn = db.write_txn().unwrap();
    let id = predicate_intern_or_get(&wtxn, DeclScope::base("test"), name, 0, T0).unwrap();
    wtxn.commit().unwrap();
    id
}

fn tag(db: &MetadataDb, entity: EntityId, class: EntityTypeId) {
    let wtxn = db.write_txn().unwrap();
    ClassTagWriter::open(&wtxn)
        .unwrap()
        .tag(scope(), entity, class)
        .unwrap();
    wtxn.commit().unwrap();
}

fn untag(db: &MetadataDb, entity: EntityId, class: EntityTypeId) {
    let wtxn = db.write_txn().unwrap();
    ClassTagWriter::open(&wtxn)
        .unwrap()
        .untag(scope(), entity, class)
        .unwrap();
    wtxn.commit().unwrap();
}

fn text(value: &str) -> StatementObject {
    StatementObject::Value(StatementValue::Text(value.into()))
}

/// A claim the memory in `slot` tells: `subject predicate object`.
fn claim(
    db: &MetadataDb,
    slot: u32,
    subject: EntityId,
    predicate: PredicateId,
    object: StatementObject,
    valid_to: Option<u64>,
) -> StatementId {
    let wtxn = db.statement_write_txn().unwrap();
    let memory = MemoryId::pack(slot, SessionId::NONE.into(), 0);
    let row = MemoryMetadata::new_active(
        memory,
        scope().namespace(),
        scope().space(),
        SessionId::NONE,
        memory.slot(),
        memory.version(),
        None,
        TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        T0,
    );
    wtxn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(&memory.to_be_bytes(), &row)
        .unwrap();
    memory_scope_index_put(
        &wtxn,
        scope().namespace_id,
        scope().space_id_bytes,
        memory.to_be_bytes(),
    )
    .unwrap();
    let evidence = EvidenceEntry {
        memory_id: memory,
        source_group: brain_core::SourceGroup::from_group_id(1),
        confidence_milli: 0,
        timestamp_unix_nanos: 0,
        extractor_id: ExtractorId::default(),
    };
    let mut statement = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        object,
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[evidence]),
        ExtractorId::default(),
        T0,
        1,
    );
    statement.valid_from_unix_nanos = Some(T0 - 30 * DAY);
    statement.valid_to_unix_nanos = valid_to;
    let id = statement_create(&wtxn, scope(), SessionId::NONE, &statement, T0).unwrap();
    wtxn.commit().unwrap();
    id
}

fn set(db: &MetadataDb, holder: EntityId, key: SetKey) -> Vec<SetRow> {
    let rtxn = db.read_txn().unwrap();
    let table = rtxn.open_table(SET_MEMBERS_TABLE).unwrap();
    set_rows(&table, scope(), holder, key, None, usize::MAX).unwrap()
}

fn members(db: &MetadataDb, holder: EntityId, key: SetKey) -> Vec<SetMember> {
    set(db, holder, key)
        .into_iter()
        .map(|row| row.member)
        .collect()
}

fn count(db: &MetadataDb, holder: EntityId, key: SetKey) -> u32 {
    let rtxn = db.read_txn().unwrap();
    let table = rtxn.open_table(SET_MEMBERS_TABLE).unwrap();
    set_len(&table, scope(), holder, key).unwrap()
}

fn value(object: &StatementObject) -> SetMember {
    SetMember::of_object(object)
}

fn sorted(mut members: Vec<SetMember>) -> Vec<SetMember> {
    members.sort();
    members
}

/// Every drug prescribed to Neria is a member of her `prescribe` set, once,
/// whether the drug is a literal or an entity, and the count is exact; the
/// entity drug tagged a drug is also in her drug class set.
#[test]
fn every_drug_prescribed_to_neria_is_a_member_and_counted_once() {
    let (_dir, db) = open_db();
    let neria = put_entity(&db, "Neria");
    let lisinopril = put_entity(&db, "Lisinopril");
    let prescribe = intern(&db, "prescribe");
    tag(&db, lisinopril, DRUG);
    claim(&db, 1, neria, prescribe, text("metformin 500 mg"), None);
    claim(
        &db,
        2,
        neria,
        prescribe,
        StatementObject::Entity(lisinopril),
        None,
    );
    claim(&db, 3, neria, prescribe, text("atorvastatin"), None);

    let key = SetKey::Relation(prescribe);
    assert_eq!(
        sorted(members(&db, neria, key)),
        sorted(vec![
            value(&text("metformin 500 mg")),
            SetMember::Entity(lisinopril),
            value(&text("atorvastatin")),
        ])
    );
    assert_eq!(count(&db, neria, key), 3);
    assert_eq!(
        members(&db, neria, SetKey::Class(DRUG)),
        vec![SetMember::Entity(lisinopril)]
    );
    assert_eq!(
        members(&db, neria, SetKey::Between(lisinopril)),
        vec![SetMember::Relation(prescribe)]
    );
}

/// Restating a prescription on another day, in other case and spacing, adds
/// support to the member it names and never a second member.
#[test]
fn restating_a_prescription_adds_an_occurrence_not_a_member() {
    let (_dir, db) = open_db();
    let neria = put_entity(&db, "Neria");
    let prescribe = intern(&db, "prescribe");
    claim(&db, 1, neria, prescribe, text("Metformin 500 mg"), None);
    claim(&db, 2, neria, prescribe, text("metformin  500 MG"), None);
    claim(&db, 3, neria, prescribe, text("metformin 500 mg"), None);

    let rows = set(&db, neria, SetKey::Relation(prescribe));
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].member, value(&text("metformin 500 mg")));
    assert!(rows[0].claims >= 1);
    assert_eq!(count(&db, neria, SetKey::Relation(prescribe)), 1);
}

/// Another patient's prescriptions are never members of Neria's set, even
/// when both are prescribed the same drug entity.
#[test]
fn a_drug_prescribed_to_another_patient_is_not_in_marias_set() {
    let (_dir, db) = open_db();
    let neria = put_entity(&db, "Neria");
    let juan = put_entity(&db, "Juan");
    let warfarin = put_entity(&db, "Warfarin");
    let prescribe = intern(&db, "prescribe");
    tag(&db, warfarin, DRUG);
    claim(&db, 1, neria, prescribe, text("metformin"), None);
    claim(
        &db,
        2,
        juan,
        prescribe,
        StatementObject::Entity(warfarin),
        None,
    );

    let key = SetKey::Relation(prescribe);
    assert_eq!(members(&db, neria, key), vec![value(&text("metformin"))]);
    assert_eq!(members(&db, juan, key), vec![SetMember::Entity(warfarin)]);
    assert!(members(&db, neria, SetKey::Class(DRUG)).is_empty());
    assert!(members(&db, neria, SetKey::Between(warfarin)).is_empty());
}

/// A drug whose prescription ended stays a member: the set read marks it
/// ended rather than the index dropping it.
#[test]
fn a_discontinued_drug_is_listed_as_ended() {
    let (_dir, db) = open_db();
    let neria = put_entity(&db, "Neria");
    let prescribe = intern(&db, "prescribe");
    claim(&db, 1, neria, prescribe, text("metformin"), Some(T0 - DAY));
    claim(&db, 2, neria, prescribe, text("insulin"), None);

    assert_eq!(count(&db, neria, SetKey::Relation(prescribe)), 2);
}

/// Forgetting the only claim of a member removes the member and its claim row
/// in the same write; a member with another claim stays.
#[test]
fn forgetting_the_only_prescription_removes_the_member() {
    let (_dir, db) = open_db();
    let neria = put_entity(&db, "Neria");
    let lisinopril = put_entity(&db, "Lisinopril");
    let prescribe = intern(&db, "prescribe");
    tag(&db, lisinopril, DRUG);
    let only = claim(
        &db,
        1,
        neria,
        prescribe,
        StatementObject::Entity(lisinopril),
        None,
    );
    claim(&db, 2, neria, prescribe, text("insulin"), None);

    let wtxn = db.statement_write_txn().unwrap();
    statement_tombstone(&wtxn, only, TombstoneReason::Retract, T0 + DAY).unwrap();
    wtxn.commit().unwrap();

    assert_eq!(
        members(&db, neria, SetKey::Relation(prescribe)),
        vec![value(&text("insulin"))]
    );
    assert!(members(&db, neria, SetKey::Class(DRUG)).is_empty());
    assert!(members(&db, neria, SetKey::Between(lisinopril)).is_empty());
    let rtxn = db.read_txn().unwrap();
    let claims = rtxn.open_table(SET_MEMBER_CLAIMS_TABLE).unwrap();
    let entry = SetEntry::new(SetKey::Relation(prescribe), SetMember::Entity(lisinopril)).unwrap();
    assert!(member_claims(&claims, scope(), neria, entry, 8)
        .unwrap()
        .is_empty());
}

/// Two spellings of one service merged into one: every owner's sets name the
/// survivor, a team that owned both spellings has one member supported by both
/// claims, and the class set follows the merged tags.
#[test]
fn merging_two_spellings_of_a_service_unions_its_owners() {
    let (_dir, db) = open_db();
    let atlas = put_entity(&db, "Atlas");
    let orion = put_entity(&db, "Orion");
    let billing = put_entity(&db, "billing-svc");
    let billing_alias = put_entity(&db, "billing service");
    let own = intern(&db, "own");
    tag(&db, billing_alias, SERVICE);
    claim(&db, 1, atlas, own, StatementObject::Entity(billing), None);
    claim(
        &db,
        2,
        atlas,
        own,
        StatementObject::Entity(billing_alias),
        None,
    );
    claim(
        &db,
        3,
        orion,
        own,
        StatementObject::Entity(billing_alias),
        None,
    );
    assert_eq!(count(&db, atlas, SetKey::Relation(own)), 2);

    let wtxn = db.statement_write_txn().unwrap();
    merge_entity(
        &wtxn,
        billing,
        billing_alias,
        0.99,
        "one service".into(),
        MergeActor::Space([1; 16]),
        brain_metadata::entity::merge::MergeAuthority::Reviewer,
        7 * 24 * 60 * 60,
        T0 + DAY,
    )
    .unwrap();
    wtxn.commit().unwrap();

    let atlas_owns = set(&db, atlas, SetKey::Relation(own));
    assert_eq!(atlas_owns.len(), 1);
    assert_eq!(atlas_owns[0].member, SetMember::Entity(billing));
    assert_eq!(atlas_owns[0].claims, 2);
    assert_eq!(
        members(&db, orion, SetKey::Relation(own)),
        vec![SetMember::Entity(billing)]
    );
    for team in [atlas, orion] {
        assert_eq!(
            members(&db, team, SetKey::Class(SERVICE)),
            vec![SetMember::Entity(billing)]
        );
        assert!(members(&db, team, SetKey::Between(billing_alias)).is_empty());
        assert_eq!(
            members(&db, team, SetKey::Between(billing)),
            vec![SetMember::Relation(own)]
        );
    }
}

/// A class tagged after the claims about its entity files them into their
/// holders' class sets, and removing the tag takes them out again.
#[test]
fn every_service_owned_by_a_team_joins_its_class_set_when_tagged_later() {
    let (_dir, db) = open_db();
    let atlas = put_entity(&db, "Atlas");
    let ledger = put_entity(&db, "ledger");
    let gateway = put_entity(&db, "gateway");
    let own = intern(&db, "own");
    claim(&db, 1, atlas, own, StatementObject::Entity(ledger), None);
    claim(&db, 2, atlas, own, StatementObject::Entity(gateway), None);
    claim(&db, 3, atlas, own, text("a parking spot"), None);
    assert!(members(&db, atlas, SetKey::Class(SERVICE)).is_empty());

    tag(&db, ledger, SERVICE);
    tag(&db, gateway, SERVICE);
    assert_eq!(
        sorted(members(&db, atlas, SetKey::Class(SERVICE))),
        sorted(vec![SetMember::Entity(ledger), SetMember::Entity(gateway)])
    );

    untag(&db, gateway, SERVICE);
    assert_eq!(
        members(&db, atlas, SetKey::Class(SERVICE)),
        vec![SetMember::Entity(ledger)]
    );
    assert_eq!(count(&db, atlas, SetKey::Relation(own)), 3);
}

/// Each speaker of a conversation holds their own set under one relation: a
/// value both speakers like is a member of both sets, each counted once.
#[test]
fn two_speakers_liking_one_film_each_hold_it_once() {
    let (_dir, db) = open_db();
    let jivara = put_entity(&db, "Jivara");
    let velk = put_entity(&db, "Velk");
    let film = put_entity(&db, "Copper Kites");
    let like = intern(&db, "like");
    claim(&db, 1, jivara, like, StatementObject::Entity(film), None);
    claim(&db, 2, velk, like, StatementObject::Entity(film), None);
    claim(&db, 3, velk, like, text("video games"), None);

    assert_eq!(
        members(&db, jivara, SetKey::Relation(like)),
        vec![SetMember::Entity(film)]
    );
    assert_eq!(count(&db, velk, SetKey::Relation(like)), 2);
}

/// A Spanish record folds case beyond ASCII: "Ácido fólico" and "ÁCIDO
/// FÓLICO" are one member of Nería's `recetar` set.
#[test]
fn a_spanish_prescription_folds_case_beyond_ascii() {
    let (_dir, db) = open_db();
    let neria = put_entity(&db, "Nería");
    let recetar = intern(&db, "recetar");
    claim(&db, 1, neria, recetar, text("Ácido fólico"), None);
    claim(&db, 2, neria, recetar, text("ÁCIDO  FÓLICO"), None);
    claim(&db, 3, neria, recetar, text("metformina"), None);

    assert_eq!(count(&db, neria, SetKey::Relation(recetar)), 2);
    assert!(members(&db, neria, SetKey::Relation(recetar)).contains(&value(&text("ácido fólico"))));
}

/// A holder with ten thousand claims under other relations reads only its set:
/// the set's range holds exactly its members, whatever else the holder has.
#[test]
fn a_holder_with_ten_thousand_unrelated_claims_reads_only_its_set() {
    let (_dir, db) = open_db();
    let neria = put_entity(&db, "Neria");
    let prescribe = intern(&db, "prescribe");
    let observe = intern(&db, "observe");
    let wtxn = db.statement_write_txn().unwrap();
    for index in 0..10_000u32 {
        let statement = Statement::new_root(
            StatementId::new(),
            StatementKind::Fact,
            SubjectRef::Entity(neria),
            observe,
            text(&format!("reading {index}")),
            Polarity::Affirmed,
            TrustTier::Observed,
            WriterChannel::first_party(1),
            0.9,
            EvidenceRef::default(),
            ExtractorId::default(),
            T0,
            1,
        );
        write_statement_rows(&wtxn, scope(), SessionId::NONE, &statement).unwrap();
    }
    wtxn.commit().unwrap();
    for (slot, drug) in ["metformin", "insulin", "lisinopril"].iter().enumerate() {
        claim(&db, slot as u32 + 1, neria, prescribe, text(drug), None);
    }

    let rtxn = db.read_txn().unwrap();
    let table = rtxn.open_table(SET_MEMBERS_TABLE).unwrap();
    let (low, high) = set_bounds(scope(), neria, SetKey::Relation(prescribe));
    assert_eq!(table.range(low..=high).unwrap().count(), 3);
    assert_eq!(
        set_rows(
            &table,
            scope(),
            neria,
            SetKey::Relation(prescribe),
            None,
            usize::MAX
        )
        .unwrap()
        .len(),
        3
    );
    assert_eq!(count(&db, neria, SetKey::Relation(observe)), 10_000);
}
