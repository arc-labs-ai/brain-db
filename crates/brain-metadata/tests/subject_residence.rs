//! A claim's subject must **reside** in the writing scope, and the refusal is
//! indistinguishable from the subject not existing at all.
//!
//! §3c: an entity lives at a **space** and crosses one only by reference to a
//! KB entity. "Cross-space entity merge is not offered: spaces reconcile to the
//! KB, they do not merge into each other — merging across the boundary means
//! one space's write mutating another's rows, which is the boundary itself." A
//! claim whose subject resides elsewhere is that same crossing wearing a by-id
//! disguise: the primary entity table is a flat keyspace keyed by a globally
//! unique `EntityId` with the scope on the row, so a handle that decodes to a
//! raw id decodes to the same raw id in every space of the namespace, and a
//! write that checks only existence lets two spaces put claims in one
//! `(subject, predicate)` cell.
//!
//! **I5**: "One code for every authorisation-or-existence failure:
//! `not_found` … A namespace typo, an absent `act_as`, a space the key cannot
//! reach and a row that does not exist are indistinguishable." So the refusal
//! must carry no more than the absent-subject refusal does. A refusal that said
//! "wrong space" would tell the caller that an id exists in a space it cannot
//! see, which is the oracle the single code exists to close.

use brain_core::{
    Entity, EntityId, EntityType, EvidenceRef, ExtractorId, MemoryId, NamespaceId, Polarity,
    PredicateId, SessionId, Statement, StatementId, StatementKind, StatementObject, StatementValue,
    SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::entity::ops::{entity_put_named, normalize_name};
use brain_metadata::schema::predicate::predicate_intern;
use brain_metadata::statement::{statement_cell_read, statement_create, StatementOpError};
use brain_metadata::test_support::FixtureGraphWrite;
use brain_metadata::{DeclScope, MetadataDb, RowScope};

const T0: u64 = 1_700_000_000_000_000_000;

fn space_a() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xA1; 16])
}

fn space_b() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xB2; 16])
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("md.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    (dir, db)
}

fn put_entity(db: &MetadataDb, scope: RowScope, id: EntityId, name: &str) {
    let e = Entity::new_active(
        id,
        EntityType::PERSON_ID,
        name.into(),
        normalize_name(name),
        T0,
    );
    let wtxn = FixtureGraphWrite::begin(db, scope, T0);
    entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope,
        &e,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::NONE,
        MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
    wtxn.publish();
}

fn intern_single(db: &MetadataDb, name: &str) -> PredicateId {
    let wtxn = db.write_txn().unwrap();
    let id = predicate_intern(
        &wtxn,
        DeclScope::base("test"),
        name,
        Some(StatementKind::Fact),
        2,
        1,
        "",
        true,
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn claim(subject: EntityId, predicate: PredicateId, value: &str) -> Statement {
    Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text(value.into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::default(),
        ExtractorId::from(0),
        T0,
        1,
    )
}

/// Attempt the write and return the refusal, rendered exactly as a caller
/// would see it plus the variant it carries.
fn refusal(
    db: &MetadataDb,
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
) -> (String, std::mem::Discriminant<StatementOpError>) {
    let s = claim(subject, predicate, "engineer");
    let wtxn = db.statement_write_txn().unwrap();
    let err = statement_create(&wtxn, scope, SessionId::NONE, &s, T0)
        .expect_err("the write must be refused");
    drop(wtxn);
    (format!("{err}"), std::mem::discriminant(&err))
}

/// A claim naming a subject resident in another space is refused, and the
/// refusal cannot be told apart from the subject not existing anywhere.
///
/// Both halves are measured on **one** id, so the comparison is of the refusals
/// and not of their payloads: the absent case is taken before the entity is
/// created, the non-resident case after.
#[test]
fn a_subject_resident_in_another_space_is_refused_as_if_it_did_not_exist() {
    let (_dir, db) = open_db();
    let predicate = intern_single(&db, "role");
    let subject = EntityId::new();

    // The subject exists nowhere yet.
    let absent = refusal(&db, space_b(), subject, predicate);

    // Now it exists — in space A, which space B cannot see.
    put_entity(&db, space_a(), subject, "priya");
    let non_resident = refusal(&db, space_b(), subject, predicate);

    assert_eq!(
        absent.1, non_resident.1,
        "a non-resident subject and an absent one must be one refusal, not two",
    );
    assert_eq!(
        absent.0, non_resident.0,
        "the rendered refusal must be byte-identical: anything that differs tells the caller \
         that the id exists in a space it cannot see (I5)",
    );

    // And nothing landed: space B's cell for the pair was never opened.
    let rtxn = db.read_txn().unwrap();
    assert!(
        !statement_cell_read(&rtxn, space_b(), subject, predicate, 0)
            .unwrap()
            .exists(),
        "a refused write leaves no row and no cell",
    );
}

/// The resident write still succeeds, so the guard is residence and not a
/// blanket refusal.
#[test]
fn the_resident_space_may_still_claim_about_its_own_subject() {
    let (_dir, db) = open_db();
    let predicate = intern_single(&db, "role");
    let subject = EntityId::new();
    put_entity(&db, space_a(), subject, "priya");

    let s = claim(subject, predicate, "engineer");
    let wtxn = FixtureGraphWrite::begin(&db, space_a(), T0);
    statement_create(&wtxn, space_a(), SessionId::NONE, &s, T0).unwrap();
    wtxn.publish();

    let rtxn = db.read_txn().unwrap();
    let readout = statement_cell_read(&rtxn, space_a(), subject, predicate, 0).unwrap();
    assert_eq!(readout.current(T0 + 1).count(), 1);
}

/// Two spaces cannot put claims in one `(subject, predicate)` cell.
///
/// This is the defect the scoped contest-index key treated as a symptom: with
/// the residence guard the state is unreachable from the write path, because an
/// entity row is keyed by its globally unique id and therefore has exactly one
/// scope.
#[test]
fn two_spaces_cannot_share_one_cell() {
    let (_dir, db) = open_db();
    let predicate = intern_single(&db, "role");
    let subject = EntityId::new();
    put_entity(&db, space_a(), subject, "priya");

    {
        let s = claim(subject, predicate, "engineer");
        let wtxn = FixtureGraphWrite::begin(&db, space_a(), T0);
        statement_create(&wtxn, space_a(), SessionId::NONE, &s, T0).unwrap();
        wtxn.publish();
    }
    {
        let s = claim(subject, predicate, "auditor");
        let wtxn = db.statement_write_txn().unwrap();
        assert!(
            matches!(
                statement_create(&wtxn, space_b(), SessionId::NONE, &s, T0 + 1),
                Err(StatementOpError::UnknownSubject(_)),
            ),
            "the second space's claim on the same cell is refused",
        );
    }

    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        statement_cell_read(&rtxn, space_a(), subject, predicate, 0)
            .unwrap()
            .claims
            .len(),
        1,
        "the resident space's cell holds its own claim and nothing else",
    );
    assert!(
        !statement_cell_read(&rtxn, space_b(), subject, predicate, 0)
            .unwrap()
            .exists(),
    );
}
