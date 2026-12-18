//! The cell index: a declared `(subject, predicate)` is addressable.
//!
//! §5b resolves a cell the caller declared, and the architecture is explicit
//! that resolving it is a **lookup, not a scan** — §6c's ladder already
//! decided currency at write time, so there is nothing left to search. These
//! tests assert the mechanism that makes that true: which index served the
//! read, how many of its rows the range touched, and which column decided
//! currency.

use brain_core::{
    Entity, EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, NamespaceId,
    Polarity, PredicateId, SessionId, Statement, StatementId, StatementKind, StatementObject,
    StatementValue, SubjectRef, TombstoneReason, TrustTier, WriterChannel,
};
use brain_metadata::entity::ops::entity_put_named;
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::{
    cell_index_resubject, statement_cell_read, statement_create, statement_list_accessed,
    statement_tombstone, ListIndex, StatementListFilter,
};
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::statement::{cell_index_bounds, STATEMENTS_BY_CELL_TABLE};
use brain_metadata::{DeclScope, MetadataDb, RowScope};
use redb::{ReadableDatabase, ReadableTable};

const T0: u64 = 1_700_000_000_000_000_000;
const DAY: u64 = 86_400_000_000_000;

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), [0xAB; 16])
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let md = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    (dir, md)
}

fn put_entity(db: &redb::Database, name: &str) -> EntityId {
    let id = EntityId::new();
    let wtxn = db.begin_write().unwrap();
    entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &Entity::new_active(id, EntityTypeId(1), name.into(), name.into(), T0),
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::DEFAULT,
        MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn intern(db: &redb::Database, name: &str) -> PredicateId {
    let wtxn = db.begin_write().unwrap();
    let pid = predicate_intern_or_get(&wtxn, DeclScope::base("test"), name, 0, T0).unwrap();
    wtxn.commit().unwrap();
    pid
}

/// Write one claim. `valid` is the claim's `[valid_from, valid_to)`.
fn claim(
    db: &redb::Database,
    subject: EntityId,
    predicate: PredicateId,
    kind: StatementKind,
    object: &str,
    valid: (Option<u64>, Option<u64>),
) -> StatementId {
    let id = StatementId::new();
    let wtxn = brain_metadata::StatementWriteTransaction::begin(db, None).unwrap();
    let memory = MemoryId::pack(1, SessionId::DEFAULT.into(), 0);
    let row = MemoryMetadata::new_active(
        memory,
        scope().namespace(),
        scope().space(),
        SessionId::DEFAULT,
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
    {
        let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
        memories.insert(&memory.to_be_bytes(), &row).unwrap();
    }
    memory_scope_index_put(
        &wtxn,
        scope().namespace_id,
        scope().space_id_bytes,
        memory.to_be_bytes(),
    )
    .unwrap();
    // `confidence_milli = 0` marks "no per-evidence metadata", which keeps
    // the explicit confidence from being recomputed by noisy-OR.
    let evidence = EvidenceEntry {
        memory_id: memory,
        source_group: brain_core::SourceGroup::from_group_id(1),
        confidence_milli: 0,
        timestamp_unix_nanos: 0,
        extractor_id: ExtractorId::default(),
    };
    let mut stmt = Statement::new_root(
        id,
        kind,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text(object.into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[evidence]),
        ExtractorId::default(),
        T0,
        1,
    );
    stmt.valid_from_unix_nanos = valid.0;
    stmt.valid_to_unix_nanos = valid.1;
    let written =
        statement_create(&wtxn, scope(), SessionId::DEFAULT, &stmt, T0).expect("create claim");
    wtxn.commit().unwrap();
    written
}

/// Every cell-index row of one cell, as `(is_current_bit, statement_id)`.
fn cell_index_rows(
    db: &redb::Database,
    subject: EntityId,
    predicate: PredicateId,
) -> Vec<(u8, [u8; 16])> {
    let rtxn = db.begin_read().unwrap();
    let t = rtxn.open_table(STATEMENTS_BY_CELL_TABLE).unwrap();
    let (lo, hi) = cell_index_bounds(scope(), subject.to_bytes(), predicate.raw());
    t.range(lo..=hi)
        .unwrap()
        .map(|e| {
            let (k, _) = e.unwrap();
            let (_, _, _, _, bit, sid) = k.value();
            (bit, sid)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The declared cell is addressed, not walked.
// ---------------------------------------------------------------------------

/// A cell declared without a kind is served by a bounded range over that one
/// cell, and the range never reaches the subject's other predicates.
///
/// Asserted on the mechanism rather than the answer: one subject carries
/// claims on five predicates, and the read of one of them must visit exactly
/// that cell's index rows. A key with `kind` above `predicate` cannot do this
/// — an unnamed kind leaves the predicate unbound, so the range degrades to
/// the subject's whole prefix — and the row count is what tells the two
/// apart, because both return the same rows.
#[test]
fn a_cell_declared_without_a_kind_visits_only_that_cell() {
    let (_dir, md) = open_db();
    let db = md.db();
    let subject = put_entity(db, "anchor");

    let predicates: Vec<PredicateId> = (0..5).map(|i| intern(db, &format!("p{i}"))).collect();
    // Two claims in the cell under test, one in each of the other four.
    claim(
        db,
        subject,
        predicates[2],
        StatementKind::Fact,
        "here",
        (None, None),
    );
    claim(
        db,
        subject,
        predicates[2],
        StatementKind::Preference,
        "liked",
        (None, None),
    );
    for p in [predicates[0], predicates[1], predicates[3], predicates[4]] {
        claim(db, subject, p, StatementKind::Fact, "other", (None, None));
    }

    let rtxn = db.begin_read().unwrap();

    // The subject really does carry the other predicates' rows: the
    // subject-anchored read walks all six.
    let (subject_rows, subject_access) = statement_list_accessed(
        &rtxn,
        scope(),
        &StatementListFilter {
            subject: Some(subject),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(subject_access.index, ListIndex::Subject);
    assert_eq!(subject_access.index_rows_visited, 6);
    assert_eq!(subject_rows.len(), 6);

    // The declared cell, with no kind named.
    let (cell_rows, cell_access) = statement_list_accessed(
        &rtxn,
        scope(),
        &StatementListFilter {
            subject: Some(subject),
            predicate: Some(predicates[2]),
            kind: None,
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(
        cell_access.index,
        ListIndex::Cell,
        "a declared (subject, predicate) must be served by the cell index"
    );
    assert_eq!(
        cell_access.index_rows_visited, 2,
        "the range must touch the cell's two rows and none of the subject's \
         other four predicates"
    );
    assert_eq!(cell_rows.len(), 2);

    // And the dedicated cell read reports the same bound.
    let readout = statement_cell_read(&rtxn, scope(), subject, predicates[2], 0).unwrap();
    assert_eq!(readout.index_rows_visited, 2);
    assert!(readout.exists());
}

/// A cell holding several kinds for one predicate returns every one of them.
///
/// The kinds are not a key column and are not enumerable — `Custom` is open
/// from byte 6 up — so the cell cannot be assembled by fanning out over them.
/// The read returns the cell's whole membership and lets the caller filter.
#[test]
fn a_cell_returns_every_kind_it_holds() {
    let (_dir, md) = open_db();
    let db = md.db();
    let subject = put_entity(db, "anchor");
    let predicate = intern(db, "located_in");

    let kinds = [
        StatementKind::Fact,
        StatementKind::Preference,
        StatementKind::Attribute,
        StatementKind::Directive,
    ];
    for (i, kind) in kinds.iter().enumerate() {
        claim(
            db,
            subject,
            predicate,
            *kind,
            &format!("value-{i}"),
            (None, None),
        );
    }

    let rtxn = db.begin_read().unwrap();
    let readout = statement_cell_read(&rtxn, scope(), subject, predicate, 0).unwrap();
    assert_eq!(readout.index_rows_visited, kinds.len());
    let mut got: Vec<StatementKind> = readout.claims.iter().map(|s| s.kind).collect();
    got.sort_by_key(|k| k.as_u8());
    assert_eq!(got, kinds.to_vec());

    // And through the listing surface, with no kind declared.
    let (rows, access) = statement_list_accessed(
        &rtxn,
        scope(),
        &StatementListFilter {
            subject: Some(subject),
            predicate: Some(predicate),
            ..Default::default()
        },
    )
    .unwrap();
    assert_eq!(access.index, ListIndex::Cell);
    assert_eq!(rows.len(), kinds.len());
}

// ---------------------------------------------------------------------------
// The `is_current` bit is a pre-filter and never the answer.
// ---------------------------------------------------------------------------

/// A claim whose validity window has lapsed is excluded by
/// `Statement::is_current(now)` although the cell index's `is_current` bit
/// says current.
///
/// I7: time eligibility is never stored. A lapsed lease is a `CURRENT` row a
/// read declines to report, so the stored bit and the answer disagree by
/// construction — and the test asserts that disagreement directly, on the
/// index row, rather than inferring it from the result.
#[test]
fn the_current_bit_is_a_prefilter_and_the_window_decides() {
    let (_dir, md) = open_db();
    let db = md.db();
    let subject = put_entity(db, "anchor");
    let predicate = intern(db, "leases");

    // A lease that ran from T0 to T0 + 1 day.
    let lapsed = claim(
        db,
        subject,
        predicate,
        StatementKind::Fact,
        "flat-2b",
        (Some(T0), Some(T0 + DAY)),
    );

    // The index bit says current.
    let rows = cell_index_rows(db, subject, predicate);
    assert_eq!(rows, vec![(1u8, lapsed.to_bytes())]);

    let rtxn = db.begin_read().unwrap();
    let readout = statement_cell_read(&rtxn, scope(), subject, predicate, 0).unwrap();
    assert_eq!(readout.claims.len(), 1);
    assert!(readout.claims[0].currency.reportable());

    // Inside the window the claim is reportable.
    assert_eq!(readout.current(T0 + DAY / 2).count(), 1);
    // Past it, the authority excludes it — with the bit unchanged.
    assert_eq!(
        readout.current(T0 + 2 * DAY).count(),
        0,
        "a lapsed window must not be reportable, whatever the key bit says"
    );
    assert_eq!(
        cell_index_rows(db, subject, predicate),
        vec![(1u8, lapsed.to_bytes())],
        "reading must not have rewritten the bit; the window is computed, \
         never stored"
    );
}

/// A cell that does not exist is distinguishable from a cell whose claims are
/// all displaced.
///
/// §5b answers `EMPTY` for both and the two carry different states: one names
/// the I7 state that emptied the cell, the other names none. Collapsing them
/// turns "I had this and it is no longer current" into "I never had this".
#[test]
fn an_absent_cell_is_distinguishable_from_an_emptied_one() {
    let (_dir, md) = open_db();
    let db = md.db();
    let subject = put_entity(db, "anchor");
    let emptied = intern(db, "emptied");
    let never = intern(db, "never_written");

    let id = claim(
        db,
        subject,
        emptied,
        StatementKind::Fact,
        "gone",
        (None, None),
    );
    {
        let wtxn = brain_metadata::StatementWriteTransaction::begin(db, None).unwrap();
        statement_tombstone(&wtxn, id, TombstoneReason::UserRequest, T0 + 1).unwrap();
        wtxn.commit().unwrap();
    }

    // The displaced claim stays in the cell, in the other half of the bit.
    assert_eq!(
        cell_index_rows(db, subject, emptied),
        vec![(0u8, id.to_bytes())],
        "a displaced claim must stay in its cell — it is the only evidence \
         the cell ever held anything"
    );

    let rtxn = db.begin_read().unwrap();

    let emptied_cell = statement_cell_read(&rtxn, scope(), subject, emptied, 0).unwrap();
    assert!(
        emptied_cell.exists(),
        "a cell holding a displaced claim exists"
    );
    assert_eq!(emptied_cell.current(T0 + 2).count(), 0);

    let absent_cell = statement_cell_read(&rtxn, scope(), subject, never, 0).unwrap();
    assert!(!absent_cell.exists(), "a cell never written does not exist");
    assert_eq!(absent_cell.index_rows_visited, 0);
    assert_eq!(absent_cell.current(T0 + 2).count(), 0);
}

// ---------------------------------------------------------------------------
// Re-keying a cell.
// ---------------------------------------------------------------------------

/// Moving a claim's subject moves its cell row, so the destination subject's
/// cell answers with the claim and the source subject's no longer does.
///
/// This is the operation an entity merge owes the cell index: a merge
/// re-points a statement's subject, which re-keys the cell it belongs to.
#[test]
fn resubjecting_a_claim_moves_it_between_cells() {
    let (_dir, md) = open_db();
    let db = md.db();
    let merged = put_entity(db, "merged");
    let survivor = put_entity(db, "survivor");
    let predicate = intern(db, "works_at");

    let id = claim(
        db,
        merged,
        predicate,
        StatementKind::Fact,
        "arc",
        (None, None),
    );

    {
        let wtxn = brain_metadata::StatementWriteTransaction::begin(db, None).unwrap();
        cell_index_resubject(
            &wtxn,
            scope(),
            merged.to_bytes(),
            survivor.to_bytes(),
            predicate.raw(),
            1,
            &id.to_bytes(),
        )
        .unwrap();
        // The primary row's own subject must follow, or the cell read drops
        // the claim as a row the index misplaced.
        let mut t = wtxn.open_statement_rows_mut().unwrap();
        let mut row = t.get(id.to_bytes()).unwrap().unwrap().value();
        row.subject_entity_bytes = survivor.to_bytes();
        t.put_graph_row(&id.to_bytes(), &row).unwrap();
        drop(t);
        wtxn.commit().unwrap();
    }

    assert!(cell_index_rows(db, merged, predicate).is_empty());
    assert_eq!(
        cell_index_rows(db, survivor, predicate),
        vec![(1u8, id.to_bytes())]
    );

    let rtxn = db.begin_read().unwrap();
    assert!(!statement_cell_read(&rtxn, scope(), merged, predicate, 0)
        .unwrap()
        .exists());
    let moved = statement_cell_read(&rtxn, scope(), survivor, predicate, 0).unwrap();
    assert_eq!(moved.claims.len(), 1);
    assert_eq!(moved.current(T0 + 1).count(), 1);
}

/// A cell row whose primary row names a different cell is not reported.
///
/// The index is a pointer and the row is the fact. A write that moved a
/// claim's subject or predicate without carrying its cell row leaves a
/// pointer into a cell the claim does not belong to, and answering from it
/// would report another subject's value as this subject's.
#[test]
fn a_cell_row_contradicted_by_its_statement_is_not_reported() {
    let (_dir, md) = open_db();
    let db = md.db();
    let subject = put_entity(db, "anchor");
    let other = put_entity(db, "other");
    let predicate = intern(db, "works_at");

    let id = claim(
        db,
        subject,
        predicate,
        StatementKind::Fact,
        "arc",
        (None, None),
    );

    // Point `other`'s cell at a claim whose row names `subject`, without
    // touching the row — exactly the residue a reroute that skipped the cell
    // index leaves behind.
    {
        let wtxn = db.begin_write().unwrap();
        cell_index_resubject(
            &wtxn,
            scope(),
            subject.to_bytes(),
            other.to_bytes(),
            predicate.raw(),
            1,
            &id.to_bytes(),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }

    let rtxn = db.begin_read().unwrap();
    let stale = statement_cell_read(&rtxn, scope(), other, predicate, 0).unwrap();
    assert_eq!(
        stale.index_rows_visited, 1,
        "the stale pointer is there to be visited"
    );
    assert!(
        stale.claims.is_empty(),
        "and it must not become one of the cell's claims"
    );
    assert!(!stale.exists());
}
