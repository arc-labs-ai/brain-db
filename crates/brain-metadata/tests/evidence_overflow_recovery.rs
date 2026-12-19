//! Recovery for a statement whose evidence outgrew the inline cap.
//!
//! Past `INLINE_EVIDENCE_CAP` (8) a statement's evidence entries do not fit
//! on its row: they live in one `evidence_overflow` row, and the statement
//! cites it by `EvidenceOverflowId`. That row is allocated by the caller
//! **before** `statement_create`, in a step that journals nothing of its
//! own — so replay re-executes a `statement_create` that READS the row and
//! never one that WRITES it.
//!
//! **What that cost, measured before the fix.** Replay returned `Ok(())`
//! and logged "no longer applies; skipping", and the store it left was:
//!
//! | | live | after replay |
//! |---|---|---|
//! | statement row | present | present |
//! | overflow row | 9 entries | **absent** |
//! | `statements_by_evidence` | 9 | **0** |
//! | `statement_chain` | 1 | **0** |
//!
//! Not a dangling reference but a **half-committed statement**: the primary
//! row went in at step 1 of `insert_new_statement`, step 7 failed on the
//! missing overflow row with a rejection recovery classifies as replayable,
//! and the transaction committed anyway. A claim in that state cites
//! nothing, is unreachable from the memories it was extracted from (so a
//! `FORGET` of a source never strips its evidence and it keeps answering
//! after its grounds are gone), has no chain row for `statement_history` to
//! walk, and is never embedded.
//!
//! **The design the tests pin.** The record carries the ENTRIES and not
//! their id. The id is already in the record — `meta.evidence_overflow_id_bytes`
//! is the statement row's own column — so a second field would be a second
//! source of truth for one value, which is what the `StatementCreate` body
//! already refuses for the contest id. Replay writes the row under the
//! pinned id, which keeps the statement's citation from dangling, makes a
//! second replay an overwrite rather than an orphan, and leaves the
//! replayed row byte-identical to the live one.
//!
//! The re-assertion fold stays on the other side of that line: it spills
//! inside `statement_create`, which replay re-executes, so it mints its own
//! id and is re-derived rather than pinned.

use brain_core::{
    Entity, EntityId, EntityTypeId, EvidenceEntry, EvidenceOverflowId, EvidenceRef, ExtractorId,
    MemoryId, NamespaceId, Polarity, PredicateId, SessionId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::entity::ops::entity_put_named;
use brain_metadata::recovery::phase_bodies::{
    encode_statement_create, encode_statement_supersede, StatementCreateBody,
    StatementSupersedeBody,
};
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::{
    allocate_evidence_overflow, evidence_overflow_load, statement_create, statement_supersede,
};
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::statement::{
    metadata_from_statement, OpenStatementRows, StatementMetadata, EVIDENCE_OVERFLOW_TABLE,
    STATEMENTS_BY_EVIDENCE_TABLE, STATEMENT_CHAIN_TABLE,
};
use brain_metadata::{DeclScope, MetadataDb, RowScope};
use brain_storage::recovery::{MetadataSink, MetadataSinkError};
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::payload::{PhaseBodyRecord, WalPayload};
use redb::{ReadableDatabase, ReadableTable, ReadableTableMetadata};

const T0: u64 = 1_700_000_000_000_000_000;
const SPACE: [u8; 16] = [0xAB; 16];

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), SPACE)
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let md = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
    .with_entity_keys(std::sync::Arc::new(
        brain_metadata::tables::entity_mention::fixture_entity_keys(),
    ));
    (dir, md)
}

/// A store seeded with the subject, resident evidence and predicate the claims use.
/// Both sides of every comparison start from this, so the only difference
/// between them is how the claim arrived.
fn seeded(
    subject: EntityId,
    evidence: &[EvidenceEntry],
) -> (tempfile::TempDir, MetadataDb, PredicateId) {
    let (dir, md) = open_db();
    let wtxn = md.db().begin_write().unwrap();
    for entry in evidence {
        let memory = entry.memory_id;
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
        brain_metadata::test_support::write_memory_text(&wtxn, memory, "Acme employs the claimant");
    }
    entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &Entity::new_active(subject, EntityTypeId(1), "Acme".into(), "Acme".into(), T0),
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::DEFAULT,
        MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();

    let wtxn = md.db().begin_write().unwrap();
    let pid = predicate_intern_or_get(&wtxn, DeclScope::base("test"), "employer", 0, T0).unwrap();
    wtxn.commit().unwrap();
    (dir, md, pid)
}

/// `n` distinct evidence entries, each with its own memory, confidence,
/// timestamp and extractor — so a test that loses per-entry metadata fails
/// on more than the count.
fn entries(n: usize) -> Vec<EvidenceEntry> {
    (0..n)
        .map(|i| {
            EvidenceEntry::from_parts(
                MemoryId::pack(NamespaceId::SYSTEM.raw(), i as u64 + 1, 0),
                brain_core::SourceGroup::from_group_id(1),
                0.5 + (i as f32) * 0.01,
                T0 + i as u64 + 1,
                ExtractorId::from(i as u32 + 1),
            )
        })
        .collect()
}

fn claim(
    id: StatementId,
    subject: EntityId,
    predicate: PredicateId,
    object: &str,
    ev: EvidenceRef,
) -> Statement {
    let mut s = Statement::new_root(
        id,
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text(object.into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        ev,
        ExtractorId::from(1),
        T0,
        1,
    );
    s.valid_from_unix_nanos = Some(T0);
    s
}

/// The live write of a claim with `ev` evidence entries: the caller
/// allocates the overflow row in its own transaction, then creates the
/// statement citing it — the two-transaction shape the write path has, and
/// the reason a statement row's presence says nothing about the row it
/// cites.
fn live_create(
    md: &MetadataDb,
    s_id: StatementId,
    subject: EntityId,
    predicate: PredicateId,
    object: &str,
    ev: &[EvidenceEntry],
) -> Statement {
    let reference = if ev.len() > brain_core::INLINE_EVIDENCE_CAP {
        let wtxn = md.db().begin_write().unwrap();
        let oid = allocate_evidence_overflow(&wtxn, scope(), ev, T0).unwrap();
        wtxn.commit().unwrap();
        EvidenceRef::Overflow(oid)
    } else {
        EvidenceRef::inline_from_slice(ev)
    };
    let s = claim(s_id, subject, predicate, object, reference);
    let wtxn = md.statement_write_txn().unwrap();
    statement_create(&wtxn, scope(), SessionId::DEFAULT, &s, T0).expect("live create");
    wtxn.commit().unwrap();
    s
}

fn create_body(s: &Statement, ev: &[EvidenceEntry]) -> StatementCreateBody {
    let meta = metadata_from_statement(s, scope());
    let overflow = if meta.evidence_overflow_id_bytes.is_some() {
        ev.iter()
            .map(brain_metadata::tables::statement::EvidenceEntryRow::from_entry)
            .collect()
    } else {
        Vec::new()
    };
    StatementCreateBody {
        meta,
        predicate_intern_hint: None,
        evidence_overflow: overflow,
    }
}

fn replay(
    md: &mut MetadataDb,
    lsn: u64,
    kind: WalRecordKind,
    body: Vec<u8>,
) -> Result<(), MetadataSinkError> {
    md.apply(
        lsn,
        T0,
        &WalPayload::PhaseBody(PhaseBodyRecord::new(
            kind,
            brain_core::SpaceId::from(SPACE),
            body,
        )),
    )
}

fn row(db: &redb::Database, id: StatementId) -> Option<StatementMetadata> {
    let rtxn = db.begin_read().unwrap();
    let t = rtxn.open_statement_rows().unwrap();
    t.get(&id.to_bytes()).unwrap().map(|g| g.value())
}

/// The evidence entries a stored statement actually resolves to — inline or
/// through its overflow row. `None` means the row cites an overflow id
/// nothing backs, which is the condition `brain-ops` counts as
/// `ReadDegradeReason::EvidenceOverflowMissing`.
fn resolved_evidence(db: &redb::Database, id: StatementId) -> Option<Vec<EvidenceEntry>> {
    let m = row(db, id).expect("statement row present");
    match m.evidence_overflow_id_bytes {
        None => Some(m.evidence_inline.iter().map(|e| e.to_entry()).collect()),
        Some(b) => {
            let rtxn = db.begin_read().unwrap();
            evidence_overflow_load(&rtxn, scope(), EvidenceOverflowId::from(b)).unwrap()
        }
    }
}

/// Counts the overflow, reverse-evidence and chain rows.
fn evidence_tables(db: &redb::Database) -> (usize, usize, usize) {
    let rtxn = db.begin_read().unwrap();
    let count = |n: usize| n;
    (
        count(
            rtxn.open_table(EVIDENCE_OVERFLOW_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
        ),
        count(
            rtxn.open_table(STATEMENTS_BY_EVIDENCE_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
        ),
        count(
            rtxn.open_table(STATEMENT_CHAIN_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
        ),
    )
}

// ---------------------------------------------------------------------------
// The property: every entry survives a restore.
// ---------------------------------------------------------------------------

/// A statement with MORE THAN eight evidence entries comes back from a
/// replay citing every one of them, with per-entry confidence, timestamp
/// and extractor intact.
///
/// Asserted on the entries themselves, not on an overflow row existing: a
/// row present and empty, or present with the count right and the metadata
/// zeroed, is the same loss.
#[test]
fn a_statement_over_the_inline_cap_keeps_every_evidence_entry_through_a_replay() {
    let subject = EntityId::new();
    let sid = StatementId::new();
    let ev = entries(9);

    let (_dl, live, pid) = seeded(subject, &ev);
    let s = live_create(&live, sid, subject, pid, "acme", &ev);
    let live_ev = resolved_evidence(live.db(), sid).expect("live evidence resolves");
    assert_eq!(live_ev, ev, "the live write stores every entry");

    let (_dr, mut rep, pid2) = seeded(subject, &ev);
    assert_eq!(pid, pid2, "both stores must intern the same predicate");
    replay(
        &mut rep,
        1,
        WalRecordKind::StatementCreate,
        encode_statement_create(&create_body(&s, &ev)),
    )
    .expect("replay the create");

    let replayed_ev = resolved_evidence(rep.db(), sid)
        .expect("the replayed claim must resolve its evidence, not dangle");
    assert_eq!(
        replayed_ev, ev,
        "every entry, with its own confidence / timestamp / extractor"
    );
}

/// The replayed overflow row is keyed by the SAME id the live write pinned,
/// so the statement row's reference resolves rather than dangling.
///
/// A replay that re-packed and minted a fresh id would also resolve — but
/// only after overriding the id the record already carries, which would
/// make the two stores disagree in a column and leave the record with two
/// sources of truth for one value.
#[test]
fn the_replayed_overflow_row_is_keyed_by_the_id_the_live_write_pinned() {
    let subject = EntityId::new();
    let sid = StatementId::new();
    let ev = entries(12);

    let (_dl, live, pid) = seeded(subject, &ev);
    let s = live_create(&live, sid, subject, pid, "acme", &ev);
    let live_row = row(live.db(), sid).unwrap();
    let pinned = live_row
        .evidence_overflow_id_bytes
        .expect("twelve entries spill");

    let (_dr, mut rep, _) = seeded(subject, &ev);
    replay(
        &mut rep,
        1,
        WalRecordKind::StatementCreate,
        encode_statement_create(&create_body(&s, &ev)),
    )
    .expect("replay the create");

    let replayed_row = row(rep.db(), sid).expect("the replayed statement row");
    assert_eq!(
        replayed_row.evidence_overflow_id_bytes,
        Some(pinned),
        "the replayed row must cite the id the live row cites"
    );
    let rtxn = rep.db().begin_read().unwrap();
    assert!(
        evidence_overflow_load(&rtxn, scope(), EvidenceOverflowId::from(pinned))
            .unwrap()
            .is_some(),
        "and that id must name a row"
    );
}

/// A statement with EIGHT OR FEWER entries writes no overflow row, on
/// either path.
///
/// The common case is the one a fix for the overflow case can regress: a
/// replay that wrote a row whenever the body carried entries would put one
/// behind every inline statement, and every test that only exercises the
/// spill would still pass.
#[test]
fn eight_or_fewer_evidence_entries_write_no_overflow_row_on_either_path() {
    let subject = EntityId::new();
    let sid = StatementId::new();
    let ev = entries(8);

    let (_dl, live, pid) = seeded(subject, &ev);
    let s = live_create(&live, sid, subject, pid, "acme", &ev);
    assert_eq!(
        row(live.db(), sid).unwrap().evidence_overflow_id_bytes,
        None,
        "eight entries stay inline on the live path"
    );

    let (_dr, mut rep, _) = seeded(subject, &ev);
    let body = create_body(&s, &ev);
    assert!(
        body.evidence_overflow.is_empty(),
        "an inline statement carries no overflow entries in its record"
    );
    replay(
        &mut rep,
        1,
        WalRecordKind::StatementCreate,
        encode_statement_create(&body),
    )
    .expect("replay the create");

    assert_eq!(
        row(rep.db(), sid).unwrap().evidence_overflow_id_bytes,
        None,
        "and stay inline on the replay path"
    );
    assert_eq!(
        evidence_tables(rep.db()).0,
        0,
        "no overflow row is written for an inline statement"
    );
    assert_eq!(
        resolved_evidence(rep.db(), sid).unwrap(),
        ev,
        "and the eight entries are all there"
    );
}

/// A clean replay leaves no statement citing an overflow row the store does
/// not have — the condition `brain-ops` counts as
/// `ReadDegradeReason::EvidenceOverflowMissing` before projecting a claim
/// with its citations stripped.
///
/// The counter lives in `brain-ops` and cannot be read from here, so the
/// assertion is on the condition that increments it, checked over every row
/// in the store rather than the one the test wrote.
#[test]
fn a_clean_replay_leaves_no_statement_citing_a_missing_overflow_row() {
    let subject = EntityId::new();
    let ids = [StatementId::new(), StatementId::new(), StatementId::new()];
    let evs = [entries(3), entries(9), entries(40)];

    let (_dl, live, pid) = seeded(subject, &evs.concat());
    let (_dr, mut rep, _) = seeded(subject, &evs.concat());
    for (i, (id, ev)) in ids.iter().zip(evs.iter()).enumerate() {
        let s = live_create(&live, *id, subject, pid, &format!("acme-{i}"), ev);
        replay(
            &mut rep,
            i as u64 + 1,
            WalRecordKind::StatementCreate,
            encode_statement_create(&create_body(&s, ev)),
        )
        .expect("replay the create");
    }

    let rtxn = rep.db().begin_read().unwrap();
    let t = rtxn.open_statement_rows().unwrap();
    let mut checked = 0;
    for e in t.iter().unwrap() {
        let (_, m) = e.unwrap();
        let m = m.value();
        if let Some(b) = m.evidence_overflow_id_bytes {
            assert!(
                evidence_overflow_load(&rtxn, scope(), EvidenceOverflowId::from(b))
                    .unwrap()
                    .is_some(),
                "statement {:?} cites an overflow row the replayed store does not hold",
                m.statement_id()
            );
            checked += 1;
        }
    }
    assert_eq!(checked, 2, "the 9- and 40-entry claims spilled");
}

/// Replaying an overflow create rebuilds the same evidence indexes as a live write.
#[test]
fn a_replayed_overflow_create_rebuilds_every_index_the_live_write_wrote() {
    let subject = EntityId::new();
    let sid = StatementId::new();
    let ev = entries(9);

    let (_dl, live, pid) = seeded(subject, &ev);
    let s = live_create(&live, sid, subject, pid, "acme", &ev);
    let want = evidence_tables(live.db());
    assert_eq!(
        want,
        (1, 9, 1),
        "the live write: one overflow row, nine by-evidence rows, one chain row"
    );

    let (_dr, mut rep, _) = seeded(subject, &ev);
    replay(
        &mut rep,
        1,
        WalRecordKind::StatementCreate,
        encode_statement_create(&create_body(&s, &ev)),
    )
    .expect("replay the create");

    assert_eq!(
        evidence_tables(rep.db()),
        want,
        "a replayed claim that is in no by-evidence row is a claim no FORGET \
         of its sources can reach"
    );
}

/// Replaying one overflow create twice leaves one overflow row.
///
/// Writing under the pinned id is what makes this hold: the second write is
/// an overwrite of the same key. A replay that minted a fresh id would
/// leave an orphan per replay, and the statement row would keep citing the
/// first.
#[test]
fn replaying_an_overflow_create_twice_leaves_one_overflow_row() {
    let subject = EntityId::new();
    let sid = StatementId::new();
    let ev = entries(9);

    let (_dl, live, pid) = seeded(subject, &ev);
    let s = live_create(&live, sid, subject, pid, "acme", &ev);
    let body = encode_statement_create(&create_body(&s, &ev));

    let (_dr, mut rep, _) = seeded(subject, &ev);
    replay(&mut rep, 1, WalRecordKind::StatementCreate, body.clone()).expect("first replay");
    let after_one = evidence_tables(rep.db());
    replay(&mut rep, 1, WalRecordKind::StatementCreate, body).expect("second replay");

    assert_eq!(
        evidence_tables(rep.db()),
        after_one,
        "a second replay is indistinguishable from the first"
    );
    assert_eq!(
        resolved_evidence(rep.db(), sid).unwrap(),
        ev,
        "and the evidence is still the evidence"
    );
}

#[test]
fn statement_maintenance_is_idempotent_under_replay() {
    const POSTINGS: redb::TableDefinition<'static, [u8; 16], u32> =
        redb::TableDefinition::new("statement_replay_test_postings");
    struct Postings;
    impl brain_metadata::StatementIndexMaintainer for Postings {
        fn maintain(
            &self,
            txn: &redb::WriteTransaction,
            change: &brain_metadata::StatementChange,
        ) -> Result<(), redb::StorageError> {
            let mut postings = txn
                .open_table(POSTINGS)
                .map_err(|error| redb::StorageError::Io(std::io::Error::other(error)))?;
            if let Some(before) = change.before() {
                postings.remove(before.statement_id_bytes)?;
            }
            if let Some(after) = change.after() {
                postings.insert(after.statement_id_bytes, after.predicate_id)?;
            }
            Ok(())
        }
    }

    let subject = EntityId::new();
    let sid = StatementId::new();
    let ev = entries(9);
    let (_live_dir, live, pid) = seeded(subject, &ev);
    let claim = live_create(&live, sid, subject, pid, "acme", &ev);
    let body = encode_statement_create(&create_body(&claim, &ev));
    let (_replay_dir, db, _) = seeded(subject, &ev);
    let mut db = db.with_statement_maintainers(std::sync::Arc::new(
        brain_metadata::StatementMaintainers::new(
            vec![std::sync::Arc::new(Postings)],
            Vec::new(),
            0,
        ),
    ));
    for _ in 0..2 {
        replay(&mut db, 1, WalRecordKind::StatementCreate, body.clone()).unwrap();
        let snapshot = db.read_txn().unwrap();
        let postings = snapshot.open_table(POSTINGS).unwrap();
        assert_eq!(postings.len().unwrap(), 1);
        assert_eq!(
            postings.get(sid.to_bytes()).unwrap().unwrap().value(),
            pid.raw()
        );
    }
}

/// A record that pins an overflow id and carries no entries is REFUSED, and
/// nothing is written.
///
/// Both halves are produced in one step by one build, so neither can be
/// present alone. Admitting it would re-open exactly the gap the field
/// closes — a claim replayed citing nothing — and admitting it as a
/// "replayable rejection" is what committed the half-statement.
#[test]
fn a_record_pinning_an_overflow_id_with_no_entries_is_refused() {
    let subject = EntityId::new();
    let sid = StatementId::new();
    let ev = entries(9);

    let (_dl, live, pid) = seeded(subject, &ev);
    let s = live_create(&live, sid, subject, pid, "acme", &ev);
    let mut body = create_body(&s, &ev);
    body.evidence_overflow.clear();

    let (_dr, mut rep, _) = seeded(subject, &ev);
    let before = evidence_tables(rep.db());
    let err = replay(
        &mut rep,
        1,
        WalRecordKind::StatementCreate,
        encode_statement_create(&body),
    )
    .expect_err("a record missing the entries its statement cites is corruption");
    assert!(
        matches!(err, MetadataSinkError::Corruption(_)),
        "refused as corruption, not skipped: {err:?}"
    );
    assert!(
        row(rep.db(), sid).is_none(),
        "and no statement row is committed"
    );
    assert_eq!(evidence_tables(rep.db()), before, "and no index row either");
}

/// The mirror case: entries carried for a statement whose row pins no
/// overflow id. Refused for the same reason, so a producer cannot write an
/// orphan row by sending the wrong half.
#[test]
fn a_record_carrying_overflow_entries_for_an_inline_statement_is_refused() {
    let subject = EntityId::new();
    let sid = StatementId::new();
    let ev = entries(3);

    let (_dl, live, pid) = seeded(subject, &ev);
    let s = live_create(&live, sid, subject, pid, "acme", &ev);
    let mut body = create_body(&s, &ev);
    body.evidence_overflow = ev
        .iter()
        .map(brain_metadata::tables::statement::EvidenceEntryRow::from_entry)
        .collect();

    let (_dr, mut rep, _) = seeded(subject, &ev);
    let err = replay(
        &mut rep,
        1,
        WalRecordKind::StatementCreate,
        encode_statement_create(&body),
    )
    .expect_err("entries with no id to write them under is corruption");
    assert!(matches!(err, MetadataSinkError::Corruption(_)), "{err:?}");
    assert_eq!(
        evidence_tables(rep.db()).0,
        0,
        "no overflow row is written under an invented id"
    );
}

// ---------------------------------------------------------------------------
// Supersession carries the same obligation.
// ---------------------------------------------------------------------------

/// A supersession whose REPLACEMENT spilled keeps the replacement's
/// evidence through a replay.
///
/// `statement_supersede` inserts the new row through the same
/// `insert_new_statement` a create goes through, so the replacement's
/// overflow row is read on the same terms — and a body that carried only
/// the id would lose it the same way.
#[test]
fn a_replayed_supersession_keeps_the_replacements_overflow_evidence() {
    let subject = EntityId::new();
    let old_id = StatementId::new();
    let new_id = StatementId::new();
    let old_ev = entries(2);
    let new_ev = entries(11);

    let (_dl, live, pid) = seeded(subject, &new_ev);
    let old = live_create(&live, old_id, subject, pid, "acme", &old_ev);

    let wtxn = live.db().begin_write().unwrap();
    let oid = allocate_evidence_overflow(&wtxn, scope(), &new_ev, T0).unwrap();
    wtxn.commit().unwrap();
    let new = claim(
        new_id,
        subject,
        pid,
        "acme-holdings",
        EvidenceRef::Overflow(oid),
    );
    let wtxn = live.statement_write_txn().unwrap();
    statement_supersede(&wtxn, scope(), SessionId::DEFAULT, old_id, &new, T0).expect("supersede");
    wtxn.commit().unwrap();
    assert_eq!(
        resolved_evidence(live.db(), new_id).unwrap(),
        new_ev,
        "the live replacement cites all eleven"
    );

    let (_dr, mut rep, _) = seeded(subject, &new_ev);
    replay(
        &mut rep,
        1,
        WalRecordKind::StatementCreate,
        encode_statement_create(&create_body(&old, &old_ev)),
    )
    .expect("replay the create");
    let new_meta = metadata_from_statement(&new, scope());
    replay(
        &mut rep,
        2,
        WalRecordKind::StatementSupersede,
        encode_statement_supersede(&StatementSupersedeBody {
            old_id: old_id.to_bytes(),
            new: new_meta,
            at_unix_nanos: T0,
            evidence_overflow: new_ev
                .iter()
                .map(brain_metadata::tables::statement::EvidenceEntryRow::from_entry)
                .collect(),
        }),
    )
    .expect("replay the supersession");

    assert_eq!(
        resolved_evidence(rep.db(), new_id)
            .expect("the replayed replacement must resolve its evidence"),
        new_ev,
        "and so does the replayed one"
    );
    assert_eq!(
        row(rep.db(), new_id).unwrap().evidence_overflow_id_bytes,
        Some(oid.to_bytes()),
        "under the id the live supersession pinned"
    );
}

// ---------------------------------------------------------------------------
// The other side of the rule: a row the write re-derives.
// ---------------------------------------------------------------------------

/// A re-assertion that pushes a claim's evidence past the inline cap spills
/// on BOTH paths without the record carrying anything, because the spill
/// happens inside `statement_create` — which replay re-executes.
///
/// The overflow id the two paths mint differ, and that is correct: an
/// `EvidenceOverflowId` crosses no tenant surface, so nothing outside the
/// engine holds one to pass back, and the row and its only reference are
/// written in one transaction. What must match is the EVIDENCE.
#[test]
fn a_fold_that_spills_is_re_derived_by_replay_rather_than_pinned() {
    let subject = EntityId::new();
    let first_id = StatementId::new();
    let second_id = StatementId::new();
    let first_ev = entries(8);
    // Eight already-cited entries plus five new sources: the fold appends
    // the ones the target does not know and the merged list spills.
    let second_ev: Vec<EvidenceEntry> = entries(13)[8..].to_vec();

    let (_dl, live, pid) = seeded(subject, &entries(13));
    let first = live_create(&live, first_id, subject, pid, "acme", &first_ev);
    let second = live_create(&live, second_id, subject, pid, "acme", &second_ev);
    let live_row = row(live.db(), first_id).unwrap();
    let live_oid = live_row
        .evidence_overflow_id_bytes
        .expect("the fold pushed the target past the cap, so it spilled");
    let live_ev = resolved_evidence(live.db(), first_id).unwrap();
    assert_eq!(live_ev.len(), 13, "eight plus five distinct sources");

    let (_dr, mut rep, _) = seeded(subject, &entries(13));
    for (lsn, (s, ev)) in [(&first, &first_ev), (&second, &second_ev)]
        .into_iter()
        .enumerate()
    {
        let body = create_body(s, ev);
        assert!(
            body.evidence_overflow.is_empty(),
            "neither record carries overflow entries: both claims are inline \
             when written, and the spill is the fold's own doing"
        );
        replay(
            &mut rep,
            lsn as u64 + 1,
            WalRecordKind::StatementCreate,
            encode_statement_create(&body),
        )
        .expect("replay the create");
    }

    let replayed_ev =
        resolved_evidence(rep.db(), first_id).expect("the re-derived overflow row must be there");
    assert_eq!(
        replayed_ev, live_ev,
        "the re-derived row carries the same thirteen entries"
    );
    assert_ne!(
        row(rep.db(), first_id).unwrap().evidence_overflow_id_bytes,
        Some(live_oid),
        "and it is deliberately under a FRESH id: a re-derived row has no \
         pinned id to honour, and nothing outside the engine holds one"
    );
}
