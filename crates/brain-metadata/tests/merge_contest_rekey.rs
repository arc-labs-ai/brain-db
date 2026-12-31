//! A merge re-keys the contest over every cell it re-subjects, and the merge
//! audit id survives a replay.
//!
//! §5b: the contest index is keyed on **the same cell as the cell index**, and
//! separating `EMPTY` from `CONTESTED` needs it — "a contested cell presents to
//! that index as exactly 'the cell exists and nothing is current', which is
//! `EMPTY`'s own condition." A merge re-points a claim's subject, which re-keys
//! its cell; a merge that moved the claims and left the contest row keyed on the
//! merged-away subject leaves `statements_contesting(survivor)` answering
//! nothing while the rows read `Contested`, so §5b's cell read answers `EMPTY`
//! for a contested cell — the one confusion the contest index exists to resolve.
//!
//! §6c: a conflict id is a handle an operator passes back, so it is derived from
//! the write that opened the contest rather than minted. **I1** says the same of
//! the merge audit id, which the merge response returns: replay re-executes the
//! merge, so a minted id makes a restored corpus answer to a different one.

use brain_core::{
    Currency, Entity, EntityId, EntityType, EvidenceRef, ExtractorId, MemoryId, NamespaceId,
    Polarity, PredicateId, SessionId, Statement, StatementId, StatementKind, StatementObject,
    StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::entity::merge::{merge_audit_id, merge_entity, unmerge_entity, MergeActor};
use brain_metadata::entity::ops::{entity_put_named, normalize_name};
use brain_metadata::schema::predicate::predicate_intern;
use brain_metadata::statement::{
    statement_cell_read, statement_create, statement_get, statements_contesting,
};
use brain_metadata::tables::contradiction::{
    contest_index_key, contradiction_outcome, ContradictionAudit,
    STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use brain_metadata::test_support::FixtureGraphWrite;
use brain_metadata::{DeclScope, MetadataDb, RowScope};
use redb::ReadableTable;

const T0: u64 = 1_700_000_000_000_000_000;
const GRACE_SECONDS: u64 = 7 * 24 * 60 * 60;

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xA1; 16])
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("md.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    (dir, db)
}

fn put_entity(db: &MetadataDb, id: EntityId, name: &str) {
    let e = Entity::new_active(
        id,
        EntityType::PERSON_ID,
        name.into(),
        normalize_name(name),
        T0,
    );
    let wtxn = FixtureGraphWrite::begin(db, scope(), T0);
    entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &e,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::NONE,
        MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
    wtxn.publish();
}

/// A single-valued `Fact` predicate nobody declared volatile: two differing
/// objects from two writer channels run past rung 3 and contest.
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

fn claim(
    id: StatementId,
    subject: EntityId,
    predicate: PredicateId,
    value: &str,
    writer_key: u64,
) -> Statement {
    Statement::new_root(
        id,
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

/// Open a contest over `(subject, predicate)` by writing two differing claims
/// from two writer channels. Returns both ids in the order they joined.
fn contest_the_cell(
    db: &MetadataDb,
    subject: EntityId,
    predicate: PredicateId,
    values: (&str, &str),
    at: u64,
) -> (StatementId, StatementId) {
    let first = claim(StatementId::new(), subject, predicate, values.0, 1);
    let second = claim(StatementId::new(), subject, predicate, values.1, 2);
    let wtxn = FixtureGraphWrite::begin(db, scope(), at + 1);
    statement_create(&wtxn, scope(), SessionId::NONE, &first, at).unwrap();
    statement_create(&wtxn, scope(), SessionId::NONE, &second, at + 1).unwrap();
    wtxn.publish();
    (first.id, second.id)
}

fn contest_row(
    db: &MetadataDb,
    subject: EntityId,
    predicate: PredicateId,
) -> Option<ContradictionAudit> {
    let rtxn = db.read_txn().unwrap();
    let t = rtxn
        .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
        .unwrap();
    t.get(&contest_index_key(scope(), subject, predicate))
        .unwrap()
        .map(|g| g.value())
}

fn currency(db: &MetadataDb, id: StatementId) -> Currency {
    let rtxn = db.read_txn().unwrap();
    statement_get(&rtxn, id).unwrap().expect("row").currency
}

/// The shape §5b resolves for one cell, from the two reads it specifies: the
/// cell index answers membership and currency, the contest index answers
/// whether a disagreement is why nothing is current, and **when the two
/// disagree the contest index wins.**
#[derive(Debug, PartialEq, Eq)]
enum Shape {
    /// The cell index holds no row at all.
    EmptyNoCell,
    /// The cell exists and nothing in it is current — `EMPTY`'s own condition.
    EmptyNothingCurrent,
    Contested,
    Singular,
    Set,
}

fn shape_of(db: &MetadataDb, subject: EntityId, predicate: PredicateId, now: u64) -> Shape {
    let rtxn = db.read_txn().unwrap();
    let readout = statement_cell_read(&rtxn, scope(), subject, predicate, 0).unwrap();
    // The contest index is read second and wins: a live contest row means the
    // ladder voided the cell's currency.
    if !statements_contesting(&rtxn, scope(), subject, predicate)
        .unwrap()
        .is_empty()
    {
        return Shape::Contested;
    }
    let current = readout.current(now).count();
    match (readout.exists(), current) {
        (false, _) => Shape::EmptyNoCell,
        (true, 0) => Shape::EmptyNothingCurrent,
        (true, 1) => Shape::Singular,
        (true, _) => Shape::Set,
    }
}

/// A merge moves the contest over every cell it re-subjects, so the survivor's
/// cell reads `CONTESTED` and not `EMPTY`.
///
/// The shape is the assertion, because the shape is the bug: the cell index
/// alone reports the survivor's cell as "exists, nothing current", which is
/// `EMPTY`'s own condition, and only the contest row separates the two.
#[test]
fn merge_re_keys_the_contest_so_the_survivors_cell_reads_contested() {
    let (_dir, db) = open_db();
    let survivor = EntityId::new();
    let merged = EntityId::new();
    put_entity(&db, survivor, "acme");
    put_entity(&db, merged, "acme holdings");
    let predicate = intern_single(&db, "role");

    let (m1, m2) = contest_the_cell(&db, merged, predicate, ("auditor", "analyst"), T0);
    let before =
        contest_row(&db, merged, predicate).expect("the merged entity's cell is contested");
    assert_eq!(before.outcome, contradiction_outcome::PENDING);

    {
        let wtxn = db.statement_write_txn().unwrap();
        merge_entity(
            &wtxn,
            survivor,
            merged,
            0.95,
            "test".to_string(),
            MergeActor::System,
            brain_metadata::entity::merge::MergeAuthority::Reviewer,
            GRACE_SECONDS,
            T0 + 100,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    // The claims are in the survivor's cell and still contested.
    assert_eq!(currency(&db, m1), Currency::Contested);
    assert_eq!(currency(&db, m2), Currency::Contested);
    {
        let rtxn = db.read_txn().unwrap();
        let readout = statement_cell_read(&rtxn, scope(), survivor, predicate, 0).unwrap();
        assert!(
            readout.exists(),
            "the absorbed claims are in the survivor's cell",
        );
        assert_eq!(
            readout.current(T0 + 200).count(),
            0,
            "a contested cell has no current row, which is EMPTY's own condition",
        );
    }

    // And the contest moved with them, which is the only thing that stops
    // that cell reading EMPTY.
    {
        let rtxn = db.read_txn().unwrap();
        let contesting = statements_contesting(&rtxn, scope(), survivor, predicate).unwrap();
        let mut ids: Vec<StatementId> = contesting.iter().map(|c| c.id).collect();
        ids.sort_by_key(|i| i.to_bytes());
        let mut want = vec![m1, m2];
        want.sort_by_key(|i| i.to_bytes());
        assert_eq!(
            ids, want,
            "statements_contesting(survivor) returns the contest the merge absorbed",
        );
        assert!(
            statements_contesting(&rtxn, scope(), merged, predicate)
                .unwrap()
                .is_empty(),
            "nothing is left addressed by the merged-away subject",
        );
    }

    assert_eq!(
        shape_of(&db, survivor, predicate, T0 + 200),
        Shape::Contested,
        "§5b's cell read must answer CONTESTED, not EMPTY",
    );

    // The row keeps the id an operator was given for this disagreement.
    let after = contest_row(&db, survivor, predicate).expect("the survivor's cell holds it now");
    assert_eq!(
        after.audit_id_bytes, before.audit_id_bytes,
        "a merge moves a contest; it does not open a new one",
    );
    assert_eq!(after.subject_bytes, survivor.to_bytes());
    assert!(contest_row(&db, merged, predicate).is_none());
}

/// Both sides holding a contest produce **one** contest after the merge, over
/// the union of the two claim lists — not two rows, which the one-row-per-cell
/// key cannot hold, and not none, which would leave four `Contested` claims
/// with nothing for a resolve to act on.
#[test]
fn both_sides_contesting_produce_one_contest_after_the_merge() {
    let (_dir, db) = open_db();
    let survivor = EntityId::new();
    let merged = EntityId::new();
    put_entity(&db, survivor, "acme");
    put_entity(&db, merged, "acme holdings");
    let predicate = intern_single(&db, "role");

    let (s1, s2) = contest_the_cell(&db, survivor, predicate, ("engineer", "manager"), T0);
    let (m1, m2) = contest_the_cell(&db, merged, predicate, ("auditor", "analyst"), T0 + 10);

    let survivor_before = contest_row(&db, survivor, predicate).expect("survivor's own contest");
    let merged_before = contest_row(&db, merged, predicate).expect("merged entity's contest");
    assert_ne!(survivor_before.audit_id_bytes, merged_before.audit_id_bytes);

    {
        let wtxn = db.statement_write_txn().unwrap();
        merge_entity(
            &wtxn,
            survivor,
            merged,
            0.95,
            "test".to_string(),
            MergeActor::System,
            brain_metadata::entity::merge::MergeAuthority::Reviewer,
            GRACE_SECONDS,
            T0 + 100,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    let after = contest_row(&db, survivor, predicate).expect("one row, on the survivor's cell");
    assert_eq!(after.outcome, contradiction_outcome::PENDING);
    assert!(
        contest_row(&db, merged, predicate).is_none(),
        "exactly one contest survives the merge",
    );
    assert_eq!(
        after.audit_id_bytes, survivor_before.audit_id_bytes,
        "widening an open contest keeps the id its operator already holds",
    );
    assert_eq!(
        after.detected_at_unix_nanos, survivor_before.detected_at_unix_nanos,
        "the earlier detection is when this cell first disagreed",
    );

    let mut got = after.contradicting_statement_ids.clone();
    got.sort_unstable();
    let mut want = vec![s1.to_bytes(), s2.to_bytes(), m1.to_bytes(), m2.to_bytes()];
    want.sort_unstable();
    assert_eq!(got, want, "the one contest names every contesting claim");

    {
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            statements_contesting(&rtxn, scope(), survivor, predicate)
                .unwrap()
                .len(),
            4,
        );
    }
    assert_eq!(
        shape_of(&db, survivor, predicate, T0 + 200),
        Shape::Contested,
    );
}

/// An unmerge puts the moved contest back under the id it carried, and splits a
/// union back into the two rows it was made from.
#[test]
fn unmerge_returns_each_contest_to_the_cell_it_came_from() {
    let (_dir, db) = open_db();
    let survivor = EntityId::new();
    let merged = EntityId::new();
    put_entity(&db, survivor, "acme");
    put_entity(&db, merged, "acme holdings");
    let predicate = intern_single(&db, "role");

    let (s1, s2) = contest_the_cell(&db, survivor, predicate, ("engineer", "manager"), T0);
    let (m1, m2) = contest_the_cell(&db, merged, predicate, ("auditor", "analyst"), T0 + 10);
    let survivor_before = contest_row(&db, survivor, predicate).unwrap();
    let merged_before = contest_row(&db, merged, predicate).unwrap();

    {
        let wtxn = db.statement_write_txn().unwrap();
        merge_entity(
            &wtxn,
            survivor,
            merged,
            0.95,
            "test".to_string(),
            MergeActor::System,
            brain_metadata::entity::merge::MergeAuthority::Reviewer,
            GRACE_SECONDS,
            T0 + 100,
        )
        .unwrap();
        wtxn.commit().unwrap();
    }
    {
        let wtxn = db.statement_write_txn().unwrap();
        unmerge_entity(&wtxn, merged, MergeActor::System, T0 + 200).unwrap();
        wtxn.commit().unwrap();
    }

    let survivor_after = contest_row(&db, survivor, predicate).expect("the survivor's own contest");
    let merged_after = contest_row(&db, merged, predicate).expect("the merged entity's, restored");

    assert_eq!(
        survivor_after.audit_id_bytes,
        survivor_before.audit_id_bytes
    );
    assert_eq!(
        merged_after.audit_id_bytes, merged_before.audit_id_bytes,
        "the restored row carries the id its operator held before the merge",
    );
    assert_eq!(
        merged_after.detected_at_unix_nanos,
        merged_before.detected_at_unix_nanos,
    );

    let mut survivor_ids = survivor_after.contradicting_statement_ids.clone();
    survivor_ids.sort_unstable();
    let mut want_survivor = vec![s1.to_bytes(), s2.to_bytes()];
    want_survivor.sort_unstable();
    assert_eq!(survivor_ids, want_survivor);

    let mut merged_ids = merged_after.contradicting_statement_ids.clone();
    merged_ids.sort_unstable();
    let mut want_merged = vec![m1.to_bytes(), m2.to_bytes()];
    want_merged.sort_unstable();
    assert_eq!(merged_ids, want_merged);
}

/// The merge audit id **survives a replay**: a corpus rebuilt by re-executing
/// the merge from the record that pins source, target, scope and instant hands
/// the operator the id the live merge gave them.
///
/// Asserted as equality against the first merge's id, not as "some id exists":
/// `MergeId::new()` satisfies the second and fails the first, which is the
/// whole defect.
#[test]
fn the_merge_audit_id_survives_a_replay() {
    let survivor = EntityId::new();
    let merged = EntityId::new();

    let run = || -> brain_core::MergeId {
        let (dir, db) = open_db();
        put_entity(&db, survivor, "acme");
        put_entity(&db, merged, "acme holdings");
        let wtxn = db.statement_write_txn().unwrap();
        let outcome = merge_entity(
            &wtxn,
            survivor,
            merged,
            0.95,
            "replayed".to_string(),
            MergeActor::System,
            brain_metadata::entity::merge::MergeAuthority::Reviewer,
            GRACE_SECONDS,
            T0 + 100,
        )
        .unwrap();
        wtxn.commit().unwrap();
        drop(dir);
        outcome.merge_id
    };

    let live = run();
    let replayed = run();
    assert_eq!(
        live, replayed,
        "replaying the merge must reproduce the audit id it returned to the caller",
    );
    assert_eq!(
        live,
        merge_audit_id(survivor, merged, scope(), T0 + 100),
        "and the id is the derivation of the four inputs the record pins",
    );
}

/// Each pinned input moves the derived id, so the derivation cannot collapse
/// two different merges onto one audit row by accident.
#[test]
fn every_pinned_input_moves_the_merge_audit_id() {
    let survivor = EntityId::new();
    let merged = EntityId::new();
    let other = EntityId::new();
    let base = merge_audit_id(survivor, merged, scope(), T0);

    let other_scope = RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xB2; 16]);
    let other_namespace = RowScope::from_bytes(NamespaceId::SYSTEM.raw() + 1, [0xA1; 16]);
    for (what, id) in [
        ("the survivor", merge_audit_id(other, merged, scope(), T0)),
        (
            "the merged entity",
            merge_audit_id(survivor, other, scope(), T0),
        ),
        (
            "the space",
            merge_audit_id(survivor, merged, other_scope, T0),
        ),
        (
            "the namespace",
            merge_audit_id(survivor, merged, other_namespace, T0),
        ),
        (
            "the instant",
            merge_audit_id(survivor, merged, scope(), T0 + 1_000_000),
        ),
    ] {
        assert_ne!(base, id, "changing {what} must change the audit id");
    }
    // Direction is part of the identity: merging A into B is not merging B
    // into A, and the two must not share an audit row.
    assert_ne!(base, merge_audit_id(merged, survivor, scope(), T0));
}
