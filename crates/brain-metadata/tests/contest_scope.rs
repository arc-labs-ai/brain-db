//! The contest index is keyed on a cell **in a scope**.
//!
//! §5b says the contest index is keyed on the same `(subject, predicate)` as
//! the cell index — and the cell index's stored key is `(ns, space, subject,
//! predicate, is_current, statement_id)`, whose leading prefix is the tenant
//! wall. A contest row without that prefix is one row for every space that
//! ever contests the pair, so opening a contest in one space overwrites the
//! row the other space's contest wrote, and closing it in one closes it in
//! both — while `statements_contesting` reads nothing for the space whose
//! claims the surviving row does not name.
//!
//! §6c: "The same fact with different values in two spaces is not a conflict
//! at all. Spaces are different worlds by construction, nothing joins them."
//! That is as true of the disagreement as of the claims that produced it.
//!
//! ## What changed, and why these tests did
//!
//! This file used to stage its two-space contest **through the write path**:
//! one entity row, and `statement_create` under each of two scopes, because
//! the write path validated the subject entity's existence and not its
//! residence. That is no longer reachable. An entity lives at a space (§3c)
//! and an entity row is keyed by its globally unique id with the scope on the
//! row, so a subject has exactly one residence and `statement_create` now
//! refuses a claim written from anywhere else — see
//! `tests/subject_residence.rs`, which is where that write path's behaviour is
//! now asserted.
//!
//! The scope prefix is still load-bearing and still tested, at the level where
//! it is still reachable: a **caller** naming a scope. `contest_record`,
//! `statements_contesting` and `contest_claims` each take one, a space purge
//! range-deletes its own prefix so a contest row cannot outlive its space, and
//! the admin pending-contradictions listing narrows to one tenant by ranging
//! it. The old test's assertion was not weakened to keep it passing; the case
//! it staged cannot occur, so it was replaced by the two below.

use brain_core::{
    AuditId, Currency, Entity, EntityId, EntityType, EvidenceRef, ExtractorId, MemoryId,
    NamespaceId, Polarity, PredicateId, SessionId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::entity::ops::{entity_put_named, normalize_name};
use brain_metadata::schema::predicate::predicate_intern;
use brain_metadata::statement::resolve::{
    contest_audit_id, contest_claims, contest_record, contest_resolve,
};
use brain_metadata::statement::{statement_create, statement_get, statements_contesting};
use brain_metadata::tables::contradiction::{
    contest_index_key, contradiction_outcome, ContradictionAudit,
    STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use brain_metadata::{DeclScope, MetadataDb, RowScope};
use redb::ReadableTable;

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

/// One subject, resident in `scope`. A claim written from any other space is
/// refused (§3c), so this id addresses a cell in exactly one space.
fn make_subject(db: &MetadataDb, scope: RowScope, name: &str) -> EntityId {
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
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope,
        &e,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::DEFAULT,
        MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

/// A single-valued Fact predicate: two differing objects cannot both be
/// current, so the pair runs past the refinement rung.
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

fn claim(subject: EntityId, predicate: PredicateId, value: &str, writer_key: u64) -> Statement {
    Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text(value.into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(writer_key),
        0.9,
        EvidenceRef::default(),
        ExtractorId::from(0),
        T0,
        1,
    )
}

/// Two claims from two writer channels, differing objects, a single-valued
/// predicate nobody declared volatile: rung 3 does not order them and the
/// ladder reaches rung 4, so no row in the cell is current and a contest row
/// opens.
fn contest_the_cell(
    db: &MetadataDb,
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
    values: (&str, &str),
) -> (StatementId, StatementId) {
    let first = claim(subject, predicate, values.0, 1);
    let second = claim(subject, predicate, values.1, 2);
    let wtxn = db.statement_write_txn().unwrap();
    statement_create(&wtxn, scope, SessionId::DEFAULT, &first, T0).unwrap();
    statement_create(&wtxn, scope, SessionId::DEFAULT, &second, T0 + 1).unwrap();
    wtxn.commit().unwrap();
    (first.id, second.id)
}

fn contest_row(
    db: &MetadataDb,
    scope: RowScope,
    subject: EntityId,
    predicate: PredicateId,
) -> Option<ContradictionAudit> {
    let rtxn = db.read_txn().unwrap();
    let t = rtxn
        .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
        .unwrap();
    t.get(&contest_index_key(scope, subject, predicate))
        .unwrap()
        .map(|g| g.value())
}

/// Opening a contest over one `(subject, predicate)` under two scopes writes
/// **two rows**, and neither overwrites the other.
///
/// Addressed by a caller rather than staged by two writes, because the write
/// path no longer reaches this state. The property the prefix carries is
/// unchanged: a space purge range-deletes its own prefix, so a contest row
/// cannot outlive the space that produced it, and the admin listing narrows to
/// one tenant by ranging it instead of scanning every row in the file.
#[test]
fn one_cell_contested_under_two_scopes_is_two_rows() {
    let (_dir, db) = open_db();
    let subject = make_subject(&db, space_a(), "priya");
    let predicate = intern_single(&db, "role");

    let a_claims = [StatementId::new(), StatementId::new()];
    let b_claims = [StatementId::new(), StatementId::new()];
    let a_id: AuditId = contest_audit_id(subject, predicate, a_claims[0], T0);
    let b_id: AuditId = contest_audit_id(subject, predicate, b_claims[0], T0 + 5);

    {
        let wtxn = db.write_txn().unwrap();
        contest_record(&wtxn, space_a(), subject, predicate, &a_claims, a_id, T0).unwrap();
        contest_record(
            &wtxn,
            space_b(),
            subject,
            predicate,
            &b_claims,
            b_id,
            T0 + 5,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    let row_a = contest_row(&db, space_a(), subject, predicate).expect("space A holds a contest");
    let row_b = contest_row(&db, space_b(), subject, predicate).expect("space B holds a contest");

    assert_eq!(
        row_a.audit_id_bytes,
        a_id.to_bytes(),
        "the row keeps the id the opening write derived",
    );
    assert_eq!(row_b.audit_id_bytes, b_id.to_bytes());
    assert_ne!(
        row_a.audit_id_bytes, row_b.audit_id_bytes,
        "two spaces disagreeing about one pair are two disagreements",
    );
    assert_eq!(
        row_a.contradicting_statement_ids,
        a_claims.iter().map(|i| i.to_bytes()).collect::<Vec<_>>(),
        "space A's contest names space A's claims and nothing else",
    );
    assert_eq!(
        row_b.contradicting_statement_ids,
        b_claims.iter().map(|i| i.to_bytes()).collect::<Vec<_>>(),
        "space B's contest names space B's claims and nothing else",
    );
    assert_eq!(row_a.outcome, contradiction_outcome::PENDING);
    assert_eq!(row_b.outcome, contradiction_outcome::PENDING);
}

/// A contest is addressed under the caller's scope, so the claims of a
/// contest in another space are not reachable by naming the cell from here.
/// Returning them would hand one tenant another's statement ids, and
/// `contest_resolve` would then retire rows outside the caller's scope.
#[test]
fn a_contest_in_another_space_is_not_this_cells_contest() {
    let (_dir, db) = open_db();
    let subject = make_subject(&db, space_a(), "ada");
    let predicate = intern_single(&db, "works_in");

    contest_the_cell(&db, space_a(), subject, predicate, ("payments", "platform"));

    assert!(
        contest_row(&db, space_b(), subject, predicate).is_none(),
        "space B holds no contest over a pair only space A disagreed about"
    );
    let wtxn = db.write_txn().unwrap();
    assert!(
        contest_claims(&wtxn, space_b(), subject, predicate)
            .unwrap()
            .is_empty(),
        "naming another space's cell names no claims"
    );
    assert_eq!(
        contest_claims(&wtxn, space_a(), subject, predicate)
            .unwrap()
            .len(),
        2
    );
    drop(wtxn);

    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        statements_contesting(&rtxn, space_a(), subject, predicate)
            .unwrap()
            .len(),
        2,
        "the resident space's cell is contested and returns both claims",
    );
    assert!(statements_contesting(&rtxn, space_b(), subject, predicate)
        .unwrap()
        .is_empty(),);
}

#[test]
fn a_single_valued_cell_takes_new_claims_into_its_open_dispute_until_resolution() {
    let (_dir, db) = open_db();
    let scope = space_a();
    let subject = make_subject(&db, scope, "ada");
    let predicate = intern_single(&db, "role");
    let (a, b) = contest_the_cell(&db, scope, subject, predicate, ("engineer", "designer"));
    let opening = contest_row(&db, scope, subject, predicate).unwrap();
    let c = claim(subject, predicate, "manager", 3);

    let wtxn = db.statement_write_txn().unwrap();
    assert_eq!(
        statement_create(&wtxn, scope, SessionId::DEFAULT, &c, T0 + 2).unwrap(),
        c.id
    );
    wtxn.commit().unwrap();

    let joined = contest_row(&db, scope, subject, predicate).unwrap();
    assert_eq!(joined.audit_id_bytes, opening.audit_id_bytes);
    assert_eq!(joined.outcome, contradiction_outcome::PENDING);
    let rtxn = db.read_txn().unwrap();
    let contested = statements_contesting(&rtxn, scope, subject, predicate).unwrap();
    assert_eq!(
        contested.iter().map(|row| row.id).collect::<Vec<_>>(),
        vec![a, b, c.id]
    );
    for row in contested {
        assert_eq!(row.currency, Currency::Contested);
        assert!(!row.is_current(T0 + 2));
    }
    drop(rtxn);

    let wtxn = db.statement_write_txn().unwrap();
    contest_resolve(&wtxn, scope, subject, predicate, c.id, T0 + 3).unwrap();
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    let survivor = statement_get(&rtxn, c.id).unwrap().unwrap();
    assert!(survivor.is_current(T0 + 3));
    drop(rtxn);

    let mut next = claim(subject, predicate, "director", 3);
    next.tier = TrustTier::Asserted;
    let wtxn = db.statement_write_txn().unwrap();
    assert_eq!(
        statement_create(&wtxn, scope, SessionId::DEFAULT, &next, T0 + 4).unwrap(),
        next.id
    );
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    let next_row = statement_get(&rtxn, next.id).unwrap().unwrap();
    assert_eq!(next_row.currency, Currency::Current);
    assert!(next_row.is_current(T0 + 4));
    assert!(statements_contesting(&rtxn, scope, subject, predicate)
        .unwrap()
        .is_empty());
}
