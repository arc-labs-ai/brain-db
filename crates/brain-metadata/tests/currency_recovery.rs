//! Recovery for the three operations that move a claim's currency without
//! retracting it: `resolve_conflict`, retroactive invalidation and `re-tier`
//! (§6c).
//!
//! All three used to map to no WAL payload, so their durability rode the
//! redb commit's fsync alone. A restore replays the log forward, and a
//! record that does not exist cannot be re-executed (§4b) — so a claim an
//! operator voided came back **not voided**, a contest an operator resolved
//! came back **contested**, and a re-tiered claim came back at its **old
//! tier**.
//!
//! Each test below is named for the property it protects and asserts the
//! stored state, not that replay returned `Ok`.
//!
//! **What "the live apply" means here.** The write path's apply lives in
//! `brain-ops`, which depends on this crate and so cannot be called from
//! it. The live side of each comparison therefore drives the same
//! brain-metadata primitive the ops apply path calls — `contest_resolve`
//! for the resolution, `recovery::currency::{void_statement,
//! retier_statement}` for the other two — while the replay side goes
//! through the `MetadataSink` dispatch on a `WalPayload::PhaseBody`. What
//! the comparison proves is the thing that was broken: that the record
//! carries enough for the dispatch to land the same rows.

use brain_core::{
    Currency, Entity, EntityId, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId,
    NamespaceId, Polarity, PredicateId, SessionId, Statement, StatementId, StatementKind,
    StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::entity::ops::entity_put_named;
use brain_metadata::recovery::currency::{
    retier_statement, void_statement, RetierOutcome, VoidOutcome, RETROACTIVELY_VOIDED,
};
use brain_metadata::recovery::phase_bodies::{
    encode_statement_create, encode_statement_resolve_conflict, encode_statement_retier,
    encode_statement_void, StatementCreateBody, StatementResolveConflictBody, StatementRetierBody,
    StatementVoidBody,
};
use brain_metadata::schema::predicate::predicate_intern_or_get;
use brain_metadata::statement::resolve::{contest_resolve, currency_from_byte, tier_to_byte};
use brain_metadata::statement::{statement_create, statement_supersede};
use brain_metadata::tables::contradiction::{
    contradiction_outcome, ContradictionAudit, STATEMENT_CONTRADICTION_AUDIT_TABLE,
};
use brain_metadata::tables::statement::{
    cell_index_bounds, metadata_from_statement, OpenStatementRows, StatementMetadata,
    STATEMENTS_BY_CELL_TABLE,
};
use brain_metadata::{DeclScope, MetadataDb, RowScope};
use brain_storage::recovery::{MetadataSink, MetadataSinkError};
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::payload::{PhaseBodyRecord, WalPayload};
use redb::{ReadableDatabase, ReadableTable};

mod resident_memory {
    use brain_metadata as metadata;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/resident_memory.rs"
    ));
}

const T0: u64 = 1_700_000_000_000_000_000;
const DAY: u64 = 86_400_000_000_000;
/// When the operator performed the operation.
const T_OP: u64 = T0 + 10 * DAY;
const SPACE: [u8; 16] = [0xAB; 16];

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), SPACE)
}

fn space_id() -> brain_core::SpaceId {
    brain_core::SpaceId::from(SPACE)
}

/// A fresh store. Every test builds two of these and compares them.
fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let md = brain_metadata::test_support::open_fixture_store(
        dir.path().join("metadata.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
    .with_entity_keys(std::sync::Arc::new(
        brain_metadata::tables::entity_mention::fixture_entity_keys(),
    ));
    // Every claim in this suite cites one resident evidence memory; the fixture
    // seeds it with the store so a claim builder needs no write access.
    let wtxn = md.db().begin_write().unwrap();
    let evidence = MemoryId::pack(NamespaceId::SYSTEM.raw(), SessionId::NONE.into(), 0);
    resident_memory::write_memory(&wtxn, scope(), evidence).unwrap();
    resident_memory::write_memory_text(&wtxn, evidence, "ada works at acme");
    wtxn.commit().unwrap();
    (dir, md)
}

fn put_entity(db: &redb::Database, id: EntityId, name: &str) {
    let wtxn = db.begin_write().unwrap();
    entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &Entity::new_active(id, EntityTypeId(1), name.into(), name.into(), T0),
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::NONE,
        MemoryId::from_raw(1),
        T0,
    )
    .unwrap();
    wtxn.commit().unwrap();
}

fn intern(db: &redb::Database, name: &str) -> PredicateId {
    let wtxn = db.begin_write().unwrap();
    let pid = predicate_intern_or_get(&wtxn, DeclScope::base("test"), name, 0, T0).unwrap();
    wtxn.commit().unwrap();
    pid
}

/// One unstored claim whose evidence memory is resident in its writing scope.
fn claim(
    id: StatementId,
    subject: EntityId,
    predicate: PredicateId,
    object: &str,
    polarity: Polarity,
    tier: TrustTier,
    valid_from: Option<u64>,
) -> Statement {
    let memory = MemoryId::pack(NamespaceId::SYSTEM.raw(), SessionId::NONE.into(), 0);
    let evidence = EvidenceEntry {
        memory_id: memory,
        source_group: brain_core::SourceGroup::from_group_id(1),
        confidence_milli: 0,
        timestamp_unix_nanos: 0,
        extractor_id: ExtractorId::default(),
    };
    let mut s = Statement::new_root(
        id,
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text(object.into())),
        polarity,
        tier,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::inline_from_slice(&[evidence]),
        ExtractorId::default(),
        T0,
        1,
    );
    s.valid_from_unix_nanos = valid_from;
    s
}

fn create(db: &redb::Database, s: &Statement) {
    let wtxn = brain_metadata::StatementWriteTransaction::begin(db, None).unwrap();
    statement_create(&wtxn, scope(), SessionId::NONE, s, T0).expect("create");
    wtxn.commit().unwrap();
}

fn row(db: &redb::Database, id: StatementId) -> StatementMetadata {
    let rtxn = db.begin_read().unwrap();
    let t = rtxn.open_statement_rows().unwrap();
    let guard = t.get(&id.to_bytes()).unwrap().expect("row present");
    guard.value()
}

/// Every statement row in the store, keyed by id. The comparison surface
/// for "replay landed the same state".
fn all_rows(db: &redb::Database) -> Vec<([u8; 16], StatementMetadata)> {
    let rtxn = db.begin_read().unwrap();
    let t = rtxn.open_statement_rows().unwrap();
    let mut out: Vec<_> = t
        .iter()
        .unwrap()
        .map(|e| {
            let (k, v) = e.unwrap();
            (k.value(), v.value())
        })
        .collect();
    out.sort_by_key(|(k, _)| *k);
    out
}

/// The cell index's rows for one cell, as `(is_current_bit, statement_id)`.
/// A currency move that leaves this stale is a currency move a read does not
/// see.
fn cell_rows(
    db: &redb::Database,
    subject: EntityId,
    predicate: PredicateId,
) -> Vec<(u8, [u8; 16])> {
    let rtxn = db.begin_read().unwrap();
    let t = rtxn.open_table(STATEMENTS_BY_CELL_TABLE).unwrap();
    let (lo, hi) = cell_index_bounds(scope(), subject.to_bytes(), predicate.raw());
    let mut out: Vec<(u8, [u8; 16])> = t
        .range(lo..=hi)
        .unwrap()
        .map(|e| {
            let (k, _) = e.unwrap();
            let (_, _, _, _, bit, sid) = k.value();
            (bit, sid)
        })
        .collect();
    out.sort();
    out
}

fn contest_row(
    db: &redb::Database,
    subject: EntityId,
    predicate: PredicateId,
) -> Option<ContradictionAudit> {
    let rtxn = db.begin_read().unwrap();
    let t = rtxn
        .open_table(STATEMENT_CONTRADICTION_AUDIT_TABLE)
        .unwrap();
    t.get(&brain_metadata::tables::contradiction::contest_index_key(
        scope(),
        subject,
        predicate,
    ))
    .unwrap()
    .map(|g| g.value())
}

fn currency(m: &StatementMetadata) -> Currency {
    currency_from_byte(m.currency).expect("a nameable stored state")
}

fn phase_body(kind: WalRecordKind, body: Vec<u8>) -> WalPayload {
    WalPayload::PhaseBody(PhaseBodyRecord::new(kind, space_id(), body))
}

// ---------------------------------------------------------------------------
// Fixtures: the three starting states.
// ---------------------------------------------------------------------------

/// A contested cell. Rung 0: the same `(S, P, O)` at opposite polarity is a
/// contest at once, so neither claim is current and the contest row names
/// both.
struct Contested {
    subject: EntityId,
    predicate: PredicateId,
    affirmed: StatementId,
    denied: StatementId,
}

fn seed_contest(md: &MetadataDb, subject: EntityId, ids: (StatementId, StatementId)) -> Contested {
    seed_contest_at_tiers(md, subject, ids, TrustTier::Observed, TrustTier::Observed)
}

/// The same contest with a tier per side. Rung 0 contests on polarity alone,
/// so the tiers are free — which is what lets a contest exist at UNEQUAL
/// tiers and gives §6c's maximum-tier gate something to bite on.
fn seed_contest_at_tiers(
    md: &MetadataDb,
    subject: EntityId,
    ids: (StatementId, StatementId),
    affirmed_tier: TrustTier,
    denied_tier: TrustTier,
) -> Contested {
    let db = md.db();
    put_entity(db, subject, "ada");
    let predicate = intern(db, "works_at");
    let affirmed = claim(
        ids.0,
        subject,
        predicate,
        "acme",
        Polarity::Affirmed,
        affirmed_tier,
        Some(T0),
    );
    let denied = claim(
        ids.1,
        subject,
        predicate,
        "acme",
        Polarity::Denied,
        denied_tier,
        Some(T0),
    );
    create(db, &affirmed);
    create(db, &denied);
    let c = Contested {
        subject,
        predicate,
        affirmed: ids.0,
        denied: ids.1,
    };
    // The fixture is only a fixture if it really contested.
    assert_eq!(
        currency(&row(db, c.affirmed)),
        Currency::Contested,
        "rung 0 must contest the claim already on record"
    );
    assert_eq!(currency(&row(db, c.denied)), Currency::Contested);
    assert_eq!(
        contest_row(db, subject, predicate).unwrap().outcome,
        contradiction_outcome::PENDING
    );
    c
}

/// A displaced claim: `loser` was current, `winner` superseded it, and §7
/// wrote `winner.valid_from` onto `loser.valid_to`.
struct Displaced {
    predicate: PredicateId,
    loser: StatementId,
    winner: StatementId,
    /// The end the winner wrote onto the loser.
    caused_end: u64,
}

fn seed_displacement(
    md: &MetadataDb,
    subject: EntityId,
    ids: (StatementId, StatementId),
) -> Displaced {
    let db = md.db();
    put_entity(db, subject, "ada");
    let predicate = intern(db, "lives_in");
    let loser = claim(
        ids.0,
        subject,
        predicate,
        "berlin",
        Polarity::Affirmed,
        TrustTier::Observed,
        Some(T0),
    );
    create(db, &loser);
    let caused_end = T0 + DAY;
    let winner = claim(
        ids.1,
        subject,
        predicate,
        "lisbon",
        Polarity::Affirmed,
        TrustTier::Observed,
        Some(caused_end),
    );
    {
        let wtxn = brain_metadata::StatementWriteTransaction::begin(db, None).unwrap();
        statement_supersede(&wtxn, scope(), SessionId::NONE, ids.0, &winner, T0 + DAY)
            .expect("supersede");
        wtxn.commit().unwrap();
    }
    let l = row(db, ids.0);
    assert_eq!(
        l.valid_to_unix_nanos,
        Some(caused_end),
        "§7 ends the displaced claim at the winner's valid_from"
    );
    assert_eq!(l.superseded_by_bytes, Some(ids.1.to_bytes()));
    Displaced {
        predicate,
        loser: ids.0,
        winner: ids.1,
        caused_end,
    }
}

fn seed_one_claim(md: &MetadataDb, subject: EntityId, id: StatementId, tier: TrustTier) {
    let db = md.db();
    put_entity(db, subject, "ada");
    let predicate = intern(db, "role");
    let s = claim(
        id,
        subject,
        predicate,
        "curator",
        Polarity::Affirmed,
        tier,
        Some(T0),
    );
    create(db, &s);
}

// ---------------------------------------------------------------------------
// resolve_conflict
// ---------------------------------------------------------------------------

/// A contest an operator resolved must not come back contested.
///
/// The live store resolves through `contest_resolve`; the replay store
/// reaches the same point from the WAL record alone. Every statement row and
/// every cell-index row must match, and the contest row must read closed on
/// both sides — a resolution that left the contest row `PENDING` would be
/// reported as an open contest by the next read.
#[test]
fn a_resolved_contest_replays_to_the_same_closed_state() {
    let subject = EntityId::new();
    let ids = (StatementId::new(), StatementId::new());

    let (_live_dir, live) = open_db();
    let c = seed_contest(&live, subject, ids);
    {
        let wtxn = live.statement_write_txn().unwrap();
        contest_resolve(&wtxn, scope(), c.subject, c.predicate, c.affirmed, T_OP)
            .expect("live resolve");
        wtxn.commit().unwrap();
    }

    let (_replay_dir, replay) = open_db();
    seed_contest(&replay, subject, ids);
    let body = encode_statement_resolve_conflict(&StatementResolveConflictBody {
        namespace_id: scope().namespace_id,
        space_id: SPACE,
        subject: subject.to_bytes(),
        predicate_id: c.predicate.raw(),
        survivor: c.affirmed.to_bytes(),
        at_unix_nanos: T_OP,
    });
    replay
        .apply(
            9,
            T_OP,
            &phase_body(WalRecordKind::StatementResolveConflict, body),
        )
        .expect("replay the resolution");

    // The mechanism, stated before the bulk comparison so a failure names
    // the property rather than a row.
    let survivor = row(replay.db(), c.affirmed);
    assert_eq!(
        currency(&survivor),
        Currency::Current,
        "the survivor must come back current, not contested"
    );
    assert_eq!(survivor.is_current, 1);
    let loser = row(replay.db(), c.denied);
    assert_eq!(
        currency(&loser),
        Currency::Superseded,
        "the losing claim is superseded by the survivor, never deleted"
    );
    assert_eq!(loser.superseded_by_bytes, Some(c.affirmed.to_bytes()));
    assert_eq!(
        contest_row(replay.db(), subject, c.predicate)
            .unwrap()
            .outcome,
        contradiction_outcome::RESOLVED,
        "a contest left PENDING is reported as still open"
    );

    assert_eq!(
        all_rows(replay.db()),
        all_rows(live.db()),
        "replay must land the rows the live resolution landed"
    );
    assert_eq!(
        cell_rows(replay.db(), subject, c.predicate),
        cell_rows(live.db(), subject, c.predicate),
        "the cell index must come back with the same current prefix"
    );
    // Every column of the closed contest row, the id included.
    //
    // **I1** lists the conflict id among the handles whose "stability is
    // deliberate (a caller must be able to pass one back)", so the id is
    // part of the comparison and not asserted around: `contest_record` is
    // handed an id derived from the opening write rather than minting one,
    // and both stores reach it from the same claim over the same cell.
    let (r, l) = (
        contest_row(replay.db(), subject, c.predicate).unwrap(),
        contest_row(live.db(), subject, c.predicate).unwrap(),
    );
    assert_eq!(
        r.audit_id_bytes, l.audit_id_bytes,
        "the conflict id must survive a restore: an operator who holds one \
         must be able to pass it back"
    );
    assert_eq!(r.subject_bytes, l.subject_bytes);
    assert_eq!(r.predicate_id, l.predicate_id);
    assert_eq!(r.contradicting_statement_ids, l.contradicting_statement_ids);
    assert_eq!(r.detected_at_unix_nanos, l.detected_at_unix_nanos);
    assert_eq!(r.resolved_at_unix_nanos, l.resolved_at_unix_nanos);
    assert_eq!(r.outcome, l.outcome);
}

/// Replaying the resolution twice is indistinguishable from once.
#[test]
fn resolving_the_same_contest_twice_is_indistinguishable_from_once() {
    let subject = EntityId::new();
    let ids = (StatementId::new(), StatementId::new());
    let (_dir, db) = open_db();
    let c = seed_contest(&db, subject, ids);
    let body = encode_statement_resolve_conflict(&StatementResolveConflictBody {
        namespace_id: scope().namespace_id,
        space_id: SPACE,
        subject: subject.to_bytes(),
        predicate_id: c.predicate.raw(),
        survivor: c.affirmed.to_bytes(),
        at_unix_nanos: T_OP,
    });
    let record = phase_body(WalRecordKind::StatementResolveConflict, body);

    db.apply(9, T_OP, &record).expect("first replay");
    let once = (
        all_rows(db.db()),
        cell_rows(db.db(), subject, c.predicate),
        contest_row(db.db(), subject, c.predicate),
    );
    db.apply(9, T_OP, &record).expect("second replay");
    let twice = (
        all_rows(db.db()),
        cell_rows(db.db(), subject, c.predicate),
        contest_row(db.db(), subject, c.predicate),
    );
    assert_eq!(once, twice, "a closed contest must not be re-resolved");
}

/// The conflict id a replayed `StatementCreate` opens is the one the live
/// write opened.
///
/// **I1** lists the conflict id among the handles whose stability is
/// deliberate, "a caller must be able to pass one back", and §6c states the
/// consequence: replay re-executes the write that opens a contest, so a
/// minted id makes a restored corpus answer to a different id and the one an
/// operator holds names nothing.
///
/// The live store opens its contest by writing two claims; the replay store
/// opens the same contest from the two `StatementCreate` records alone. The
/// id must be byte-identical, and the opening claim is the lever: a contest
/// over the same cell opened by a DIFFERENT claim is a different
/// disagreement and must not reuse the id.
#[test]
fn the_conflict_id_a_replayed_create_opens_is_the_one_the_live_write_opened() {
    let subject = EntityId::new();
    let ids = (StatementId::new(), StatementId::new());

    let (_live_dir, live) = open_db();
    let c = seed_contest(&live, subject, ids);
    let live_id = contest_row(live.db(), subject, c.predicate)
        .expect("the live write opened a contest")
        .audit_id_bytes;

    // The replay store reaches the same contest from the WAL records the two
    // creates journalled — not from a second call to the write path.
    let (_replay_dir, replay) = open_db();
    put_entity(replay.db(), subject, "ada");
    let predicate = intern(replay.db(), "works_at");
    assert_eq!(
        predicate, c.predicate,
        "the fixture only compares contests if both stores interned the same \
         predicate"
    );
    for (lsn, (id, polarity)) in [(ids.0, Polarity::Affirmed), (ids.1, Polarity::Denied)]
        .into_iter()
        .enumerate()
    {
        let s = claim(
            id,
            subject,
            predicate,
            "acme",
            polarity,
            TrustTier::Observed,
            Some(T0),
        );
        let body = encode_statement_create(&StatementCreateBody {
            meta: metadata_from_statement(&s, scope()),
            predicate_intern_hint: None,
            evidence_overflow: Vec::new(),
        });
        replay
            .apply(
                lsn as u64 + 1,
                T0,
                &phase_body(WalRecordKind::StatementCreate, body),
            )
            .expect("replay the create");
    }

    let replayed = contest_row(replay.db(), subject, predicate)
        .expect("replaying the creates must reopen the contest");
    assert_eq!(
        replayed.outcome,
        contradiction_outcome::PENDING,
        "the replayed creates must leave the contest open, as the live ones did"
    );
    assert_eq!(
        replayed.audit_id_bytes, live_id,
        "the conflict id must be the one the live write opened: an operator \
         holding it must still be able to pass it back after a restore"
    );

    // The opening claim is in the derivation, so a contest over the same cell
    // opened by a different claim is a different id.
    let (_other_dir, other) = open_db();
    let other_c = seed_contest(&other, subject, (StatementId::new(), StatementId::new()));
    assert_ne!(
        contest_row(other.db(), subject, other_c.predicate)
            .unwrap()
            .audit_id_bytes,
        live_id,
        "a different disagreement over the same cell must not reuse the id"
    );
}

/// A resolution record naming a survivor that is not one of the contesting
/// claims closes nothing.
///
/// The conflict id being reproducible is not permission to skip the
/// post-append refusals: §6c's resolution still requires that the survivor
/// be a claim in the contest, and `contest_resolve` refuses otherwise. Replay
/// reproduces that refusal from the record rather than closing the contest in
/// favour of a claim that was never in it.
#[test]
fn a_replayed_resolution_naming_a_non_contesting_survivor_closes_nothing() {
    let subject = EntityId::new();
    let ids = (StatementId::new(), StatementId::new());
    let (_dir, db) = open_db();
    let c = seed_contest(&db, subject, ids);

    // A claim on another cell of the same subject — on record, current, and
    // not a party to the contest.
    let outsider = StatementId::new();
    let other_predicate = intern(db.db(), "lives_in");
    create(
        db.db(),
        &claim(
            outsider,
            subject,
            other_predicate,
            "berlin",
            Polarity::Affirmed,
            TrustTier::Curated,
            Some(T0),
        ),
    );

    let before = (
        all_rows(db.db()),
        cell_rows(db.db(), subject, c.predicate),
        contest_row(db.db(), subject, c.predicate),
    );
    db.apply(
        9,
        T_OP,
        &phase_body(
            WalRecordKind::StatementResolveConflict,
            encode_statement_resolve_conflict(&StatementResolveConflictBody {
                namespace_id: scope().namespace_id,
                space_id: SPACE,
                subject: subject.to_bytes(),
                predicate_id: c.predicate.raw(),
                survivor: outsider.to_bytes(),
                at_unix_nanos: T_OP,
            }),
        ),
    )
    .expect("the refusal is the record's own illegality, so replay skips it");

    assert_eq!(
        contest_row(db.db(), subject, c.predicate).unwrap().outcome,
        contradiction_outcome::PENDING,
        "a contest must stay open when the named survivor was never in it"
    );
    assert_eq!(
        currency(&row(db.db(), outsider)),
        Currency::Current,
        "the outsider must not be drawn into a contest it was not party to"
    );
    assert_eq!(
        (
            all_rows(db.db()),
            cell_rows(db.db(), subject, c.predicate),
            contest_row(db.db(), subject, c.predicate),
        ),
        before,
        "a refused resolution must move nothing at all"
    );
}

/// Replay closes a contest whose claims sit at UNEQUAL tiers without
/// re-taking §6c's tier gate.
///
/// The gate — the highest tier present in the contest — is an AUTHORISATION
/// decision, taken before the append where **I5** puts every authorisation
/// failure, so the record's existence IS the decision and no currency-moving
/// record carries a tier to re-decide it against. This resolution closes an
/// `OBSERVED`-vs-`CURATED` contest in favour of the `OBSERVED` claim: the
/// record carries no tier, replay consults none, and the contest closes. A
/// replay that re-took the gate would have to read a tier the operator may
/// since have moved, and would refuse what the live path admitted.
#[test]
fn replay_closes_an_unequal_tier_contest_without_re_taking_the_tier_gate() {
    let subject = EntityId::new();
    let ids = (StatementId::new(), StatementId::new());
    let (_dir, db) = open_db();
    let c = seed_contest_at_tiers(&db, subject, ids, TrustTier::Observed, TrustTier::Curated);

    db.apply(
        9,
        T_OP,
        &phase_body(
            WalRecordKind::StatementResolveConflict,
            encode_statement_resolve_conflict(&StatementResolveConflictBody {
                namespace_id: scope().namespace_id,
                space_id: SPACE,
                subject: subject.to_bytes(),
                predicate_id: c.predicate.raw(),
                // The LOWER-tier claim survives. Only a replay that re-took
                // the gate could refuse this.
                survivor: c.affirmed.to_bytes(),
                at_unix_nanos: T_OP,
            }),
        ),
    )
    .expect("replay the resolution");

    assert_eq!(
        currency(&row(db.db(), c.affirmed)),
        Currency::Current,
        "the survivor the record names must come back current, whatever its tier"
    );
    assert_eq!(
        currency(&row(db.db(), c.denied)),
        Currency::Superseded,
        "the higher-tier claim loses because the record says so, not because \
         replay re-ranked the tiers"
    );
    assert_eq!(
        contest_row(db.db(), subject, c.predicate).unwrap().outcome,
        contradiction_outcome::RESOLVED,
    );
}

// ---------------------------------------------------------------------------
// Retroactive invalidation
// ---------------------------------------------------------------------------

/// A claim an operator retroactively voided must not come back un-voided,
/// and the rows it displaced must not come back truncated by an interval
/// that never existed (§7a).
#[test]
fn a_void_replays_to_the_same_state_and_reproduces_its_valid_to_reverts() {
    let subject = EntityId::new();
    let ids = (StatementId::new(), StatementId::new());

    let (_live_dir, live) = open_db();
    let d = seed_displacement(&live, subject, ids);
    let displaced = vec![d.loser.to_bytes()];
    {
        let wtxn = live.statement_write_txn().unwrap();
        let outcome = void_statement(
            &wtxn,
            scope(),
            d.winner,
            Some(d.caused_end),
            &displaced,
            T_OP,
        )
        .expect("live void");
        assert_eq!(
            outcome,
            VoidOutcome::Voided {
                reverted_valid_to_count: 1
            },
            "the void must revert the one end it caused"
        );
        wtxn.commit().unwrap();
    }

    let (_replay_dir, replay) = open_db();
    seed_displacement(&replay, subject, ids);
    let body = encode_statement_void(&StatementVoidBody {
        namespace_id: scope().namespace_id,
        space_id: SPACE,
        id: d.winner.to_bytes(),
        caused_end_unix_nanos: Some(d.caused_end),
        displaced: displaced.clone(),
        at_unix_nanos: T_OP,
    });
    replay
        .apply(9, T_OP, &phase_body(WalRecordKind::StatementVoid, body))
        .expect("replay the void");

    // The void itself.
    let voided = row(replay.db(), d.winner);
    assert_ne!(
        voided.flags & RETROACTIVELY_VOIDED,
        0,
        "the never-valid marker must come back set"
    );
    assert_eq!(
        voided.valid_to_unix_nanos,
        Some(d.caused_end),
        "the voided interval collapses to [valid_from, valid_from) — reportable at no world_t"
    );
    assert_eq!(voided.valid_from_unix_nanos, Some(d.caused_end));
    assert_eq!(voided.is_current, 0);
    // "Was never true" is its own state, not a retraction with a flag beside it:
    // a world-time read must exclude the interval rather than report an interval
    // that ended, and it decides that from the stored state.
    assert_eq!(currency(&voided), Currency::Voided);
    assert!(Currency::Voided.is_void());
    assert!(!Currency::Retracted.is_void());

    // The revert — the half §7a adds and the half a replay would lose.
    let restored = row(replay.db(), d.loser);
    assert_eq!(
        restored.valid_to_unix_nanos, None,
        "the displaced claim must get back the valid_to the void erased"
    );
    assert_eq!(restored.superseded_by_bytes, None);
    assert_eq!(
        currency(&restored),
        Currency::Current,
        "the displaced claim must read current again, or the cell has no current member at all"
    );
    assert_eq!(restored.is_current, 1);
    assert!(
        cell_rows(replay.db(), subject, d.predicate).contains(&(1, d.loser.to_bytes())),
        "the restored claim must be back in the cell index's current prefix"
    );

    assert_eq!(
        all_rows(replay.db()),
        all_rows(live.db()),
        "replay must land the rows the live void landed"
    );
    assert_eq!(
        cell_rows(replay.db(), subject, d.predicate),
        cell_rows(live.db(), subject, d.predicate),
    );
}

/// Replaying a void twice must not run the revert twice.
///
/// The revert is not idempotent by shape — it clears a `valid_to` and a
/// `superseded_by`, and a second pass over a restored row would re-stamp its
/// `state_since` and re-file its index entry. The guard is the never-valid
/// marker: a row that already carries it ends the operation before the
/// reverts.
#[test]
fn replaying_a_void_twice_does_not_run_the_revert_twice() {
    let subject = EntityId::new();
    let ids = (StatementId::new(), StatementId::new());
    let (_dir, db) = open_db();
    let d = seed_displacement(&db, subject, ids);
    let body = encode_statement_void(&StatementVoidBody {
        namespace_id: scope().namespace_id,
        space_id: SPACE,
        id: d.winner.to_bytes(),
        caused_end_unix_nanos: Some(d.caused_end),
        displaced: vec![d.loser.to_bytes()],
        at_unix_nanos: T_OP,
    });
    let record = phase_body(WalRecordKind::StatementVoid, body);

    db.apply(9, T_OP, &record).expect("first replay");
    let once = (all_rows(db.db()), cell_rows(db.db(), subject, d.predicate));
    db.apply(9, T_OP, &record).expect("second replay");
    let twice = (all_rows(db.db()), cell_rows(db.db(), subject, d.predicate));
    assert_eq!(once, twice, "a second void must change nothing");
}

/// A second void is a conflict for the live caller, not a second revert.
///
/// §6c's operations each record who performed them, so the write path has to
/// be able to tell an operator that the claim was already voided; the same
/// `AlreadyVoided` answer is what recovery reads as "the record already
/// landed".
#[test]
fn a_second_void_reports_already_voided_rather_than_reverting_again() {
    let subject = EntityId::new();
    let ids = (StatementId::new(), StatementId::new());
    let (_dir, db) = open_db();
    let d = seed_displacement(&db, subject, ids);
    let displaced = vec![d.loser.to_bytes()];
    for expected in [
        VoidOutcome::Voided {
            reverted_valid_to_count: 1,
        },
        VoidOutcome::AlreadyVoided,
    ] {
        let wtxn = db.statement_write_txn().unwrap();
        let got = void_statement(
            &wtxn,
            scope(),
            d.winner,
            Some(d.caused_end),
            &displaced,
            T_OP,
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_eq!(got, expected);
    }
}

// ---------------------------------------------------------------------------
// re-tier
// ---------------------------------------------------------------------------

/// A re-tiered claim must come back at the tier the operator set, not the
/// tier it was written with.
///
/// §12a makes a tier immutable after write, so the record is the only thing
/// that can restore the operator's decision — and a tier gates directive
/// creation and the engine's prompt fence, so a lost re-tier restores a
/// security state, not a label.
#[test]
fn a_retier_replays_to_the_new_tier_not_the_original() {
    let subject = EntityId::new();
    let id = StatementId::new();
    let original = TrustTier::Curated;
    let new_tier = TrustTier::Reported;

    let (_live_dir, live) = open_db();
    seed_one_claim(&live, subject, id, original);
    {
        let wtxn = live.statement_write_txn().unwrap();
        let got = retier_statement(&wtxn, scope(), id, new_tier, T_OP).expect("live retier");
        assert_eq!(
            got,
            RetierOutcome::Retiered {
                previous_tier: original
            }
        );
        wtxn.commit().unwrap();
    }

    let (_replay_dir, replay) = open_db();
    seed_one_claim(&replay, subject, id, original);
    assert_eq!(
        row(replay.db(), id).tier,
        tier_to_byte(original),
        "the fixture must start at the original tier, or the test proves nothing"
    );
    let body = encode_statement_retier(&StatementRetierBody {
        namespace_id: scope().namespace_id,
        space_id: SPACE,
        id: id.to_bytes(),
        new_tier: tier_to_byte(new_tier),
        at_unix_nanos: T_OP,
    });
    replay
        .apply(9, T_OP, &phase_body(WalRecordKind::StatementRetier, body))
        .expect("replay the re-tier");

    assert_eq!(
        row(replay.db(), id).tier,
        tier_to_byte(new_tier),
        "the claim must come back at the tier the operator set"
    );
    assert_eq!(
        all_rows(replay.db()),
        all_rows(live.db()),
        "replay must land the rows the live re-tier landed"
    );
}

/// Replaying a re-tier twice is indistinguishable from once, and a row
/// already at the tier is left alone rather than re-stamped.
#[test]
fn replaying_a_retier_twice_is_indistinguishable_from_once() {
    let subject = EntityId::new();
    let id = StatementId::new();
    let (_dir, db) = open_db();
    seed_one_claim(&db, subject, id, TrustTier::Curated);
    let body = encode_statement_retier(&StatementRetierBody {
        namespace_id: scope().namespace_id,
        space_id: SPACE,
        id: id.to_bytes(),
        new_tier: tier_to_byte(TrustTier::Reported),
        at_unix_nanos: T_OP,
    });
    let record = phase_body(WalRecordKind::StatementRetier, body);
    db.apply(9, T_OP, &record).expect("first replay");
    let once = all_rows(db.db());
    db.apply(9, T_OP, &record).expect("second replay");
    assert_eq!(once, all_rows(db.db()));

    let wtxn = db.statement_write_txn().unwrap();
    let got = retier_statement(&wtxn, scope(), id, TrustTier::Reported, T_OP).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(got, RetierOutcome::AlreadyAtTier(TrustTier::Reported));
}

// ---------------------------------------------------------------------------
// The tenant wall, and the unknown-kind refusal.
// ---------------------------------------------------------------------------

/// A currency-moving record naming another tenant's row moves nothing.
///
/// The gate that authorises the operation ran against the issuing tenant's
/// scope, so a record carrying one scope and naming a row in another is
/// refused on replay exactly as the write path refused it (**I5**).
#[test]
fn a_currency_record_from_another_tenant_moves_nothing() {
    let subject = EntityId::new();
    let id = StatementId::new();
    let (_dir, db) = open_db();
    seed_one_claim(&db, subject, id, TrustTier::Curated);
    let before = all_rows(db.db());

    let body = encode_statement_retier(&StatementRetierBody {
        namespace_id: scope().namespace_id,
        space_id: [0x11; 16],
        id: id.to_bytes(),
        new_tier: tier_to_byte(TrustTier::Reported),
        at_unix_nanos: T_OP,
    });
    db.apply(9, T_OP, &phase_body(WalRecordKind::StatementRetier, body))
        .expect("a refused re-tier must not fail the boot");
    assert_eq!(
        all_rows(db.db()),
        before,
        "a record from another tenant must not move a tier"
    );

    let void_body = encode_statement_void(&StatementVoidBody {
        namespace_id: scope().namespace_id,
        space_id: [0x11; 16],
        id: id.to_bytes(),
        caused_end_unix_nanos: Some(T0),
        displaced: Vec::new(),
        at_unix_nanos: T_OP,
    });
    db.apply(
        10,
        T_OP,
        &phase_body(WalRecordKind::StatementVoid, void_body),
    )
    .expect("a refused void must not fail the boot");
    assert_eq!(
        all_rows(db.db()),
        before,
        "a record from another tenant must not void a claim"
    );
}

/// A phase-body record kind this build does not replay is **refused**, not
/// skipped.
///
/// Advancing `next_lsn` past an unrecognised kind is the defect this closes:
/// a record that moves a claim's currency, skipped in silence, restores a
/// claim to a state an operator deliberately left. There is no dual-read and
/// no unknown-kind tolerance — the kind set is the format.
#[test]
fn an_unreplayable_phase_body_kind_is_refused_not_skipped() {
    let (_dir, db) = open_db();
    // `RelationCreate` has an opaque-body kind byte but its durable records
    // ride a first-class payload, so a phase body carrying it is a record
    // this sink cannot replay.
    let err = db
        .apply(
            5,
            T_OP,
            &phase_body(WalRecordKind::RelationCreate, vec![0u8; 8]),
        )
        .expect_err("an unreplayable phase body must refuse the boot");
    assert!(
        matches!(err, MetadataSinkError::Corruption(ref m) if m.contains("does not replay")),
        "got {err:?}"
    );

    // And the refusal is a refusal, not a silent watermark advance.
    let rtxn = db.read_txn().unwrap();
    let next = rtxn
        .open_table(brain_metadata::tables::next_lsn::NEXT_LSN_TABLE)
        .unwrap()
        .get(&())
        .unwrap()
        .map_or(0, |a| a.value());
    assert_eq!(
        next, 0,
        "a refused record must not advance next_lsn past itself"
    );
}

#[test]
fn replayed_void_settles_the_contest_like_live_void() {
    let subject = EntityId::new();
    let ids = (StatementId::new(), StatementId::new());
    let (_live_dir, live) = open_db();
    let (_replay_dir, replay) = open_db();
    let contest = seed_contest(&live, subject, ids);
    seed_contest(&replay, subject, ids);

    let txn = live.statement_write_txn().unwrap();
    assert_eq!(
        void_statement(&txn, scope(), contest.denied, Some(T0), &[], T_OP).unwrap(),
        VoidOutcome::Voided {
            reverted_valid_to_count: 0,
        }
    );
    txn.commit().unwrap();

    let body = encode_statement_void(&StatementVoidBody {
        namespace_id: scope().namespace_id,
        space_id: SPACE,
        id: contest.denied.to_bytes(),
        caused_end_unix_nanos: Some(T0),
        displaced: Vec::new(),
        at_unix_nanos: T_OP,
    });
    replay
        .apply(9, T_OP, &phase_body(WalRecordKind::StatementVoid, body))
        .unwrap();

    for (mode, db) in [("replay", replay.db()), ("live", live.db())] {
        let survivor = row(db, contest.affirmed);
        assert_eq!(currency(&survivor), Currency::Current, "{mode} survivor");
        assert!(survivor.is_current(), "{mode} current bit");
        assert_eq!(
            currency(&row(db, contest.denied)),
            Currency::Voided,
            "{mode} target"
        );
        let audit = contest_row(db, subject, contest.predicate).unwrap();
        assert_eq!(
            audit.outcome,
            contradiction_outcome::RESOLVED,
            "{mode} contest"
        );
        assert_eq!(
            audit.resolved_at_unix_nanos,
            Some(T_OP),
            "{mode} resolution time"
        );
    }
}
