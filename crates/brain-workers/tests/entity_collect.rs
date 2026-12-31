//! The scheduled half of §9's entity lifecycle.
//!
//! Storage decides what may be collected; these tests prove the two
//! passes that drive it do not schedule around either rule, and that
//! each pass says what it did.
//!
//! Each test names the property it protects and asserts the mechanism:
//! the mention rows' residency, the entity row's resolvability, the
//! citing statement's currency, and the durable checkpoint row a missed
//! deadline writes.

use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::Duration;

use brain_core::{
    Currency, EntityId, EntityType, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId,
    MemoryId, MemoryKind, NamespaceId, Polarity, PredicateId, SessionId, SpaceId, Statement,
    StatementId, StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier,
    WriterChannel,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::tables::entity::flags as entity_flags;
use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::worker_checkpoints::{self, CheckpointSubject};
use brain_metadata::{
    entity_forget_memory, entity_identity_get, entity_put, entity_recoverable_name,
    entity_resolve_or_create, statement_create, statement_get, try_collect, Collected,
    InMemoryEntityKeys, MentionWrite, MetadataDb, RowScope, SubjectId,
};
use brain_ops::RealWriterHandle;
use brain_planner::{ExecutorContext, WriterHandle};
use brain_workers::workers::entity_collect::{
    erasure_phase1_resume_pass, erasure_phase2_pass, forget_grace_expire_pass, EntityCollectWorker,
    WORKER_ID,
};
use brain_workers::{Worker, WorkerContext};
use smallvec::SmallVec;

const NOW: u64 = 1_700_000_000_000_000_000;
const SEC: u64 = 1_000_000_000;
const GRACE: u64 = 7 * 24 * 3600 * SEC;
const DEADLINE: u64 = 24 * 3600 * SEC;
const TAG_KEY: [u8; 32] = [0x5A; 32];
const SPACE: [u8; 16] = [0xAB; 16];

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), SPACE)
}

fn alice() -> SubjectId {
    SubjectId::from_bytes([1; 16])
}

fn test_dk(subject: SubjectId) -> [u8; 32] {
    [subject.to_bytes()[0]; 32]
}

fn person() -> EntityTypeId {
    EntityType::PERSON_ID
}

fn keyring(subjects: &[SubjectId]) -> Arc<InMemoryEntityKeys> {
    let mut keys = InMemoryEntityKeys::new(TAG_KEY);
    for s in subjects {
        keys.admit_subject(*s, test_dk(*s));
    }
    Arc::new(keys)
}

/// A key source holding `live`'s data keys, with a **recorded**
/// destruction for each of `erased`.
///
/// Phase 1 refuses a key that is merely absent — a purged space and a
/// keystore opened behind its destruction log look exactly like that —
/// so a post-erasure ring has to carry the record, not just the gap.
fn keyring_erasing(live: &[SubjectId], erased: &[SubjectId]) -> Arc<InMemoryEntityKeys> {
    let mut keys = InMemoryEntityKeys::new(TAG_KEY);
    for s in live {
        keys.admit_subject(*s, test_dk(*s));
    }
    for s in erased {
        keys.destroy_subject(*s);
    }
    Arc::new(keys)
}

/// A fresh store whose key source holds `subjects`' data keys.
fn store(subjects: &[SubjectId]) -> (tempfile::TempDir, MetadataDb, Arc<InMemoryEntityKeys>) {
    let dir = tempfile::tempdir().unwrap();
    let keys = keyring(subjects);
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("meta.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
    .with_entity_keys(keys.clone());
    (dir, db, keys)
}

fn mention(subject: SubjectId, memory: u128, at: u64, spelling: &str) -> MentionWrite {
    MentionWrite::named(
        subject,
        SessionId::NONE,
        MemoryId::from_raw(memory),
        at,
        spelling,
    )
}

/// A resident memory and its membership entry share the statement's scope.
fn seed_memory(
    wtxn: &redb::WriteTransaction,
    memory: u128,
    tombstoned_at: Option<u64>,
) -> MemoryId {
    let id = MemoryId::from_raw(memory);
    let mut row = MemoryMetadata::new_active(
        id,
        NamespaceId::SYSTEM,
        SpaceId::from(SPACE),
        SessionId::NONE,
        u64::try_from(memory).unwrap(),
        0,
        None,
        brain_core::TrustTier::Observed,
        MemoryKind::Episodic,
        [0u8; 16],
        1.0,
        16,
        NOW,
    );
    row.forgot_at_unix_nanos = tombstoned_at;
    row.tombstoned_at_unix_nanos = tombstoned_at;
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
        t.insert(&id.to_be_bytes(), &row).unwrap();
    }
    memory_scope_index_put(
        wtxn,
        scope().namespace_id,
        scope().space_id_bytes,
        id.to_be_bytes(),
    )
    .unwrap();
    id
}

/// A memory row forgotten at `tombstoned_at`. The grace pass reads this
/// row to decide whether the window has closed.
fn seed_forgotten_memory(db: &MetadataDb, memory: u128, tombstoned_at: u64) {
    let wtxn = db.write_txn().unwrap();
    seed_memory(&wtxn, memory, Some(tombstoned_at));
    wtxn.commit().unwrap();
}

fn forget(db: &MetadataDb, keys: &Arc<InMemoryEntityKeys>, memory: u128) {
    let wtxn = db.write_txn().unwrap();
    entity_forget_memory(&wtxn, keys.as_ref(), scope(), MemoryId::from_raw(memory)).unwrap();
    wtxn.commit().unwrap();
}

fn row_exists(db: &MetadataDb, id: EntityId) -> bool {
    let rtxn = db.read_txn().unwrap();
    entity_identity_get(&rtxn, id).unwrap().is_some()
}

fn recoverable_name(
    db: &MetadataDb,
    keys: &Arc<InMemoryEntityKeys>,
    id: EntityId,
) -> Option<String> {
    let rtxn = db.read_txn().unwrap();
    entity_recoverable_name(&rtxn, keys.as_ref(), id)
        .unwrap()
        .map(|n| n.canonical_name)
}

fn fact(
    wtxn: &redb::WriteTransaction,
    id: StatementId,
    subject: EntityId,
    predicate: PredicateId,
    evidence: u128,
) -> Statement {
    let mut entries: SmallVec<[EvidenceEntry; brain_core::INLINE_EVIDENCE_CAP]> = SmallVec::new();
    entries.push(EvidenceEntry::from_parts(
        seed_memory(wtxn, evidence, None),
        brain_core::SourceGroup::from_group_id(1),
        0.9,
        NOW,
        ExtractorId::from(1),
    ));
    Statement::new_root(
        id,
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text("Acme".into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::Inline(Box::new(entries)),
        ExtractorId::from(1),
        NOW,
        1,
    )
}

// ---------------------------------------------------------------------------
// FORGET grace expiry.
// ---------------------------------------------------------------------------

#[test]
fn an_entity_whose_mentions_are_all_archived_survives_a_window_that_has_not_closed() {
    // Collection is on unrecoverability, never on residency. Inside the
    // window every archived mention is ciphertext under a live key, so
    // the pass must expire nothing and the entity must still be NAMED —
    // asserted on the recoverable name and on the collection predicate
    // itself, not on the row merely still being there.
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 7, NOW, "Priya Patel"),
    )
    .unwrap();
    entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope(),
        EntityId::new(),
        person(),
        &mention(alice(), 8, NOW + SEC, "Priya Patel"),
    )
    .unwrap();
    wtxn.commit().unwrap();

    forget(&db, &keys, 7);
    forget(&db, &keys, 8);
    // Both forgotten one hour ago, against a seven-day window.
    let now = NOW + 10 * SEC;
    seed_forgotten_memory(&db, 7, now - 3600 * SEC);
    seed_forgotten_memory(&db, 8, now - 3600 * SEC);

    let report = forget_grace_expire_pass(&db, now, GRACE, 16).unwrap();
    assert_eq!(report.deferred_in_grace, 2, "both windows are still open");
    assert_eq!(report.memories_expired, 0);
    assert_eq!(report.deleted_mentions, 0, "nothing restorable was deleted");
    assert_eq!(report.collected, 0);

    assert!(row_exists(&db, id));
    assert_eq!(
        recoverable_name(&db, &keys, id).as_deref(),
        Some("Priya Patel"),
        "the name is archived, not gone",
    );
    let wtxn = db.write_txn().unwrap();
    assert_eq!(
        try_collect(&wtxn, keys.as_ref(), scope(), id).unwrap(),
        Collected::StillNamed,
        "an archived mention is a recoverable name, so the row is still named",
    );
    drop(wtxn);
}

#[test]
fn the_last_archived_mention_expiring_is_what_collects_the_row() {
    // Two windows on one entity. Closing the first deletes its archived
    // mention and the row survives BECAUSE the second mention is merely
    // archived — the pass reports that as `kept_named_archived`, which is
    // the count that distinguishes the residency rule being honoured from
    // there being no such row. Closing the second collects it.
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 7, NOW, "Priya Patel"),
    )
    .unwrap();
    entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope(),
        EntityId::new(),
        person(),
        &mention(alice(), 8, NOW + SEC, "Priya Patel"),
    )
    .unwrap();
    wtxn.commit().unwrap();
    forget(&db, &keys, 7);
    forget(&db, &keys, 8);

    let now = NOW + GRACE + 10 * SEC;
    seed_forgotten_memory(&db, 7, now - GRACE - SEC); // closed
    seed_forgotten_memory(&db, 8, now - 3600 * SEC); // still open

    let first = forget_grace_expire_pass(&db, now, GRACE, 16).unwrap();
    assert_eq!(first.memories_expired, 1);
    assert_eq!(first.deferred_in_grace, 1);
    assert_eq!(first.deleted_mentions, 1);
    assert_eq!(first.collected, 0, "a restorable name is not collectable");
    assert_eq!(
        first.kept_named_archived, 1,
        "the row was kept because its remaining mention is merely archived",
    );
    assert_eq!(first.kept_named_live, 0);
    assert_eq!(first.kept_cited, 0);
    assert!(row_exists(&db, id));
    assert_eq!(
        recoverable_name(&db, &keys, id).as_deref(),
        Some("Priya Patel"),
    );

    // Close the second window and run again.
    seed_forgotten_memory(&db, 8, now - GRACE - SEC);
    let second = forget_grace_expire_pass(&db, now, GRACE, 16).unwrap();
    assert_eq!(second.memories_expired, 1);
    assert_eq!(second.deleted_mentions, 1);
    assert_eq!(second.collected, 1, "nothing recoverable names it now");
    assert_eq!(second.kept_named_archived, 0);
    assert!(
        !row_exists(&db, id),
        "the id has stopped resolving, which is what collection means",
    );

    // Idempotent: the archived rows are gone, so there is no candidate.
    let third = forget_grace_expire_pass(&db, now, GRACE, 16).unwrap();
    assert_eq!(third.memories_expired, 0);
    assert_eq!(third.collected, 0);
}

#[test]
fn a_statement_citing_the_entity_keeps_the_row_unnamed_and_stays_current() {
    // A row is collected only when nothing readable cites it. The grace
    // pass must leave the row — unnamed — rather than let a citation
    // point at nothing, and the citing statement must NOT become
    // Unsupported: its evidence is its own memory, which is intact.
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let statement_id = StatementId::new();

    let wtxn = db.statement_write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 7, NOW, "Priya Patel"),
    )
    .unwrap();
    let predicate = brain_metadata::predicate_intern(
        &wtxn,
        brain_metadata::DeclScope::base("test"),
        "works_at",
        Some(StatementKind::Fact),
        0u8,
        1,
        "",
        false,
        NOW,
    )
    .unwrap();
    // Evidenced by a DIFFERENT memory, so forgetting memory 7 takes the
    // entity's name and nothing of the statement's grounds.
    statement_create(
        &wtxn,
        scope(),
        SessionId::NONE,
        &fact(&wtxn, statement_id, id, predicate, 9),
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();

    forget(&db, &keys, 7);
    let now = NOW + GRACE + 10 * SEC;
    seed_forgotten_memory(&db, 7, now - GRACE - SEC);

    let report = forget_grace_expire_pass(&db, now, GRACE, 16).unwrap();
    assert_eq!(report.memories_expired, 1);
    assert_eq!(report.deleted_mentions, 1);
    assert_eq!(
        report.collected, 0,
        "never collected while something cites it"
    );
    assert_eq!(report.kept_cited, 1, "kept, and reported as kept");
    assert_eq!(report.kept_named_archived, 0, "nothing names it any more");

    assert!(row_exists(&db, id), "the citation still resolves");
    assert_eq!(
        recoverable_name(&db, &keys, id),
        None,
        "and it resolves to an UNNAMED entity",
    );

    let rtxn = db.read_txn().unwrap();
    let s = statement_get(&rtxn, statement_id).unwrap().unwrap();
    assert_eq!(
        s.currency,
        Currency::Current,
        "citing a nameless entity is not losing evidence",
    );
    assert!(!s.tombstoned);
}

// ---------------------------------------------------------------------------
// Erasure phase 2.
// ---------------------------------------------------------------------------

/// Seed one entity, then erase its only contributor so phase 1 marks the
/// row `ORPHANED`. Returns the id and a key source without that subject.
fn orphan_one(db: &MetadataDb) -> EntityId {
    let keys = keyring(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 7, NOW, "Priya Patel"),
    )
    .unwrap();
    wtxn.commit().unwrap();

    // Phase 1 refuses while the subject's key is still loaded, so the
    // destruction comes first — which is the whole ordering guarantee.
    let erased = keyring_erasing(&[], &[alice()]);
    let wtxn = db.write_txn().unwrap();
    let report =
        brain_metadata::entity_erase_subject_phase1(&wtxn, erased.as_ref(), scope(), alice())
            .unwrap();
    wtxn.commit().unwrap();
    assert_eq!(report.orphaned, vec![id], "phase 1 orphaned the row");
    id
}

// ---------------------------------------------------------------------------
// Erasure phase 1, resumed.
// ---------------------------------------------------------------------------

/// Seed one entity named by Alice, then hand the store back with `keys`
/// as its key source. Nothing is erased here: the live-store half is
/// what the pass under test has to perform.
fn seeded_store(dir: &tempfile::TempDir, keys: Arc<InMemoryEntityKeys>) -> (MetadataDb, EntityId) {
    let path = dir.path().join("meta.redb");
    let id = EntityId::new();
    {
        let db = brain_metadata::test_support::open_fixture_store(
            &path,
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        )
        .with_entity_keys(keyring(&[alice()]));
        let wtxn = db.write_txn().unwrap();
        entity_put(
            &wtxn,
            keyring(&[alice()]).as_ref(),
            scope(),
            id,
            person(),
            &mention(alice(), 7, NOW, "Priya Patel"),
        )
        .unwrap();
        wtxn.commit().unwrap();
    }
    (
        brain_metadata::test_support::open_fixture_store(
            &path,
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        )
        .with_entity_keys(keys),
        id,
    )
}

#[test]
fn the_resume_pass_finishes_a_phase_1_whose_key_half_already_happened() {
    // This is the state a crash inside phase 1 leaves: the destruction is
    // recorded and the key is gone, so the payload is unrecoverable in
    // every copy a key reaches — and the live store still states that
    // this subject held rows, in this space, at this instant. Nothing
    // else in the engine closes that, which is why the worker drives it.
    let dir = tempfile::tempdir().unwrap();
    let (db, id) = seeded_store(&dir, keyring_erasing(&[], &[alice()]));
    assert!(!is_orphaned(&db, id), "the live-store half has not run yet",);

    let report = erasure_phase1_resume_pass(&db, 16).unwrap();

    assert_eq!(report.subjects_resumed, 1);
    assert_eq!(report.mentions_removed, 1, "the mention row is gone");
    assert_eq!(report.orphaned, 1, "and the row it left nameless is marked");
    assert!(report.failed.is_empty());
    assert!(is_orphaned(&db, id));
    assert_eq!(
        entity_recoverable_name(
            &db.read_txn().unwrap(),
            &*db.entity_keys(scope()).unwrap(),
            id
        )
        .unwrap(),
        None,
        "no mention of any residency is recoverable",
    );

    // Idempotent: the subject is no longer a candidate.
    let again = erasure_phase1_resume_pass(&db, 16).unwrap();
    assert_eq!(
        again,
        Default::default(),
        "nothing left to resume: {again:?}"
    );
}

#[test]
fn phase_2_completes_the_scope_phase_1_opened() {
    // The two passes are one chain, and until this cycle nothing fed the
    // second one: phase 2 collected rows orphaned by an operation that
    // never ran.
    let dir = tempfile::tempdir().unwrap();
    let (db, id) = seeded_store(&dir, keyring_erasing(&[], &[alice()]));

    assert_eq!(erasure_phase1_resume_pass(&db, 16).unwrap().orphaned, 1);
    let phase2 = erasure_phase2_pass(&db, NOW, DEADLINE, 16).unwrap();

    assert_eq!(phase2.scopes_visited, 1);
    assert_eq!(phase2.collected, 1);
    assert!(phase2.overdue.is_empty(), "inside its deadline");
    assert!(!row_exists(&db, id), "the id has stopped resolving");
    let rtxn = db.read_txn().unwrap();
    assert!(worker_checkpoints::get(&rtxn, WORKER_ID, &checkpoint_key())
        .unwrap()
        .expect("checkpoint row")
        .is_completed());
}

#[test]
fn the_resume_pass_leaves_a_subject_whose_destruction_no_record_names() {
    // A purged space, a keystore opened behind its destruction log and a
    // namespace with no key material all leave every subject's key
    // unopenable. Sweeping on that would strip the live store with no
    // record justifying one row of it, so the pass counts them and stops.
    let dir = tempfile::tempdir().unwrap();
    let (db, id) = seeded_store(&dir, keyring(&[]));

    let report = erasure_phase1_resume_pass(&db, 16).unwrap();

    assert_eq!(report.subjects_unrecorded, 1);
    assert_eq!(report.subjects_resumed, 0);
    assert_eq!(report.mentions_removed, 0);
    assert!(
        !is_orphaned(&db, id),
        "no row was marked as the consequence of a destruction that never happened",
    );
}

#[test]
fn the_resume_pass_leaves_a_subject_whose_key_is_still_live() {
    // No erasure has been requested. The pass finishes erasures; it never
    // starts one, because phase 1's refusals and its receipt both need a
    // requester to answer to.
    let dir = tempfile::tempdir().unwrap();
    let (db, id) = seeded_store(&dir, keyring(&[alice()]));

    let report = erasure_phase1_resume_pass(&db, 16).unwrap();

    assert_eq!(report.subjects_live, 1);
    assert_eq!(report.subjects_resumed, 0);
    assert!(!is_orphaned(&db, id));
    assert_eq!(
        entity_recoverable_name(
            &db.read_txn().unwrap(),
            &*db.entity_keys(scope()).unwrap(),
            id
        )
        .unwrap()
        .map(|n| n.canonical_name),
        Some("Priya Patel".to_string()),
        "and the entity is still named",
    );
}

#[test]
fn the_phase_two_pass_collects_an_orphaned_row_and_reports_the_count() {
    let dir = tempfile::tempdir().unwrap();
    // The store's key source is the post-erasure ring: alice's data key
    // is destroyed, so no mention of hers is recoverable.
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("meta.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
    .with_entity_keys(keyring(&[]));
    let id = orphan_one(&db);
    assert!(
        is_orphaned(&db, id),
        "the ORPHANED flag is what phase 2 scans for",
    );

    let report = erasure_phase2_pass(&db, NOW, DEADLINE, 16).unwrap();
    assert_eq!(report.scopes_visited, 1);
    assert_eq!(report.collected, 1, "the pass reports what it collected");
    assert_eq!(report.kept_cited, 0);
    assert!(report.overdue.is_empty(), "inside its deadline");
    assert!(
        !row_exists(&db, id),
        "the row is gone and its id has stopped resolving",
    );

    // The scope completed, so it is no longer outstanding and no further
    // deadline can be missed on it.
    let rtxn = db.read_txn().unwrap();
    let row = worker_checkpoints::get(&rtxn, WORKER_ID, &checkpoint_key())
        .unwrap()
        .expect("checkpoint row");
    assert!(row.is_completed());
}

#[test]
fn a_phase_two_pass_that_cannot_meet_its_deadline_reports_it_rather_than_retrying_silently() {
    // A store with no key source cannot answer what is still readable,
    // so phase 2 can never finish there. The deadline is what turns that
    // from an invisible forever-retry into a report: the pass names the
    // scope, how far past the deadline it is and why, and stamps the
    // miss on the scope's durable checkpoint row.
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("meta.redb");
    let id = {
        let db = brain_metadata::test_support::open_fixture_store(
            &path,
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        )
        .with_entity_keys(keyring(&[]));
        orphan_one(&db)
    };
    // Reopened with NO key source — the state a purged space is in.
    let db = brain_metadata::test_support::open_unkeyed_fixture_store(
        &path,
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );

    // First sight of the scope starts the clock; nothing is overdue yet.
    let first = erasure_phase2_pass(&db, NOW, DEADLINE, 16).unwrap();
    assert_eq!(first.scopes_visited, 1);
    assert_eq!(first.collected, 0);
    assert!(
        first.overdue.is_empty(),
        "a deadline not yet reached is not a miss",
    );

    // Past the deadline the receipt named.
    let late = erasure_phase2_pass(&db, NOW + DEADLINE + SEC, DEADLINE, 16).unwrap();
    assert_eq!(late.overdue.len(), 1, "the miss is reported, not retried");
    let miss = &late.overdue[0];
    assert_eq!(miss.scope, scope());
    assert_eq!(miss.overdue_by_nanos, SEC);
    assert_eq!(miss.outstanding, 1);
    assert_eq!(miss.misses, 1);
    assert!(
        miss.reason.contains("key source"),
        "the report names why the deadline could not be met: {}",
        miss.reason,
    );

    // Nothing was destroyed to make the deadline: the row is still there
    // and still orphaned.
    assert!(row_exists(&db, id));
    assert!(is_orphaned(&db, id));

    // And the miss is durable, with a monotonic count of deadlines missed.
    let rtxn = db.read_txn().unwrap();
    let row = worker_checkpoints::get(&rtxn, WORKER_ID, &checkpoint_key())
        .unwrap()
        .expect("checkpoint row");
    assert!(row.is_failed());
    assert_eq!(row.attempts, 1);
    assert!(row.last_error.is_some());
}

#[test]
fn phase_two_keeps_an_orphaned_row_that_something_readable_still_cites() {
    // Phase 2 collects the orphaned rows NOTHING readable cites. A cited
    // row is outside its scope, so keeping it is not a missed deadline —
    // the scope completes with the row still orphaned and unnamed.
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("meta.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
    .with_entity_keys(keyring(&[]));
    let keys = keyring(&[alice()]);
    let id = EntityId::new();
    let statement_id = StatementId::new();

    let wtxn = db.statement_write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 7, NOW, "Priya Patel"),
    )
    .unwrap();
    let predicate = brain_metadata::predicate_intern(
        &wtxn,
        brain_metadata::DeclScope::base("test"),
        "works_at",
        Some(StatementKind::Fact),
        0u8,
        1,
        "",
        false,
        NOW,
    )
    .unwrap();
    statement_create(
        &wtxn,
        scope(),
        SessionId::NONE,
        &fact(&wtxn, statement_id, id, predicate, 9),
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();

    let erased = keyring_erasing(&[], &[alice()]);
    let wtxn = db.write_txn().unwrap();
    brain_metadata::entity_erase_subject_phase1(&wtxn, erased.as_ref(), scope(), alice()).unwrap();
    wtxn.commit().unwrap();

    let report = erasure_phase2_pass(&db, NOW, DEADLINE, 16).unwrap();
    assert_eq!(report.collected, 0);
    assert_eq!(report.kept_cited, 1, "kept, and reported as kept");
    assert!(
        report.overdue.is_empty(),
        "a cited row is not work phase 2 failed to do",
    );
    assert!(row_exists(&db, id));

    let rtxn = db.read_txn().unwrap();
    let s = statement_get(&rtxn, statement_id).unwrap().unwrap();
    assert_eq!(s.currency, Currency::Current);
    assert!(!s.tombstoned);
}

#[test]
fn the_worker_runs_both_passes_on_one_window_and_one_deadline() {
    // Not a second scheduling mechanism: the grace window is slot
    // reclamation's, and both passes ride one WorkerConfig.
    let w = EntityCollectWorker::new()
        .with_forget_grace(ForgetGrace::new(Duration::from_secs(60)).unwrap())
        .with_phase2_deadline_seconds(120);
    assert_eq!(w.grace_period().as_secs(), 60);
    assert_eq!(w.phase2_deadline().as_secs(), 120);
    assert!(w.config().enabled);
    assert_eq!(
        brain_workers::WorkerKind::EntityCollect.name(),
        "entity_collect"
    );
}

// ---------------------------------------------------------------------------
// The worker over the stores a shard actually hands it.
//
// The passes above are driven directly against one store. These two drive
// the scheduled worker over `sweep_targets()`, which is the only path a
// deployment takes, and they differ in one thing: whether the namespace
// store the sweep reaches has a key source. Both outcomes are the design's
// — collection on a keyed store, a reported miss on a keyless one — and
// neither was reachable in a test until the resolver could be given one.
// ---------------------------------------------------------------------------

struct NoopDispatcher;
impl Dispatcher for NoopDispatcher {
    fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0_f32; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0_f32; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0u8; 16]
    }
}

/// A shard whose namespace stores are keyed with the fixture pair, and the
/// `NamespaceId::SYSTEM` store the sweep will reach.
///
/// The keys go on the chain from construction and one resolver serves the
/// writer and the executor both; `brain_workers::test_support` holds why.
/// The keyless half of this file builds its own shard deliberately and must
/// not come through here.
fn keyed_shard(root: &std::path::Path) -> (ExecutorContext, Arc<MetadataDb>) {
    let fx = brain_workers::test_support::shard_fixture(
        root,
        Arc::new(NoopDispatcher) as Arc<dyn Dispatcher>,
    );
    (fx.executor, fx.tenant)
}

fn worker_ctx(executor: ExecutorContext) -> WorkerContext {
    WorkerContext {
        ops: Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)),
        shutdown: Arc::new(AtomicBool::new(false)),
    }
}

fn glommio_run<F, Fut, T>(f: F) -> T
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = T> + 'static,
    T: Send + 'static,
{
    glommio::LocalExecutorBuilder::default()
        .name("entity-collect-test")
        .spawn(move || async move { f().await })
        .expect("spawn glommio test executor")
        .join()
        .expect("test executor join")
}

#[test]
fn the_worker_expires_a_closed_window_and_collects_on_a_store_with_a_key_source() {
    // The lifecycle's real behaviour through the scheduled worker: the
    // archived mentions of a forgotten memory past its window are deleted
    // and the entity nothing else names is collected. A keyless store
    // skips this pass entirely, so without a key source the pass could
    // only ever be observed doing nothing.
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let (executor, ns) = keyed_shard(dir.path());
        assert!(
            ns.entity_key_source().is_some(),
            "the resolver must key the store it opens, or no mention is readable",
        );

        let id = EntityId::new();
        {
            let wtxn = ns.write_txn().unwrap();
            entity_put(
                &wtxn,
                &*ns.entity_keys(scope()).unwrap(),
                scope(),
                id,
                person(),
                &mention(FIXTURE_SUBJECT, 7, NOW, "Priya Patel"),
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        {
            let wtxn = ns.write_txn().unwrap();
            entity_forget_memory(
                &wtxn,
                &*ns.entity_keys(scope()).unwrap(),
                scope(),
                MemoryId::from_raw(7),
            )
            .unwrap();
            wtxn.commit().unwrap();
        }
        seed_forgotten_memory(&ns, 7, NOW);
        assert!(row_exists(&ns, id));

        // Grace zero: the window on memory 7 has closed.
        let worker =
            EntityCollectWorker::new().with_forget_grace(ForgetGrace::new(Duration::ZERO).unwrap());
        let ctx = worker_ctx(executor);
        let units = worker
            .run_cycle(&ctx)
            .await
            .expect("the cycle must not fail");
        let last = worker.last_passes();

        assert_eq!(
            last.grace.memories_expired, 1,
            "the closed window was expired",
        );
        assert_eq!(
            last.grace.deleted_mentions, 1,
            "its archived mention was range-deleted",
        );
        assert_eq!(
            last.grace.collected, 1,
            "the entity nothing recoverable names any more was collected",
        );
        assert_eq!(
            last.grace.kept_named_archived, 0,
            "no mention of it was left archived",
        );
        assert_eq!(last.grace.kept_cited, 0, "nothing readable cited it");
        assert!(units >= 2, "the cycle reports the decisions it made");
        assert!(
            !row_exists(&ns, id),
            "the id has stopped resolving, which is what collection means",
        );
        assert_eq!(
            last.phase2.scopes_visited, 0,
            "no row was orphaned, so phase 2 has no scope to visit",
        );
        assert!(last.phase2.overdue.is_empty());
    });
}

#[test]
fn the_worker_cycle_drives_the_phase_1_pass_and_it_waits_for_a_destruction() {
    // The defect this pass exists to close is that nothing drove phase 1
    // at all, so the property to protect is that the CYCLE calls it —
    // asserted on a counter that only this pass moves, through
    // `run_cycle` over `sweep_targets()`, which is the only path a
    // deployment takes.
    //
    // And the second half, which matters as much: the subject's key is
    // live, so the pass counts it and sweeps nothing. A pass that acted
    // on "the key does not open" would strip a purged namespace's live
    // store with no destruction record justifying one row of it.
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let (executor, ns) = keyed_shard(dir.path());
        let id = EntityId::new();
        {
            let wtxn = ns.write_txn().unwrap();
            entity_put(
                &wtxn,
                &*ns.entity_keys(scope()).unwrap(),
                scope(),
                id,
                person(),
                &mention(FIXTURE_SUBJECT, 7, NOW, "Priya Patel"),
            )
            .unwrap();
            wtxn.commit().unwrap();
        }

        let worker = EntityCollectWorker::new();
        let ctx = worker_ctx(executor);
        worker
            .run_cycle(&ctx)
            .await
            .expect("the cycle must not fail");
        let last = worker.last_passes();

        assert_eq!(
            last.phase1.subjects_live, 1,
            "the cycle ran the phase-1 pass and it saw the subject",
        );
        assert_eq!(
            last.phase1.subjects_resumed, 0,
            "no erasure has been requested, so nothing was swept",
        );
        assert_eq!(last.phase1.subjects_unrecorded, 0);
        assert_eq!(last.phase1.mentions_removed, 0);
        assert!(last.phase1.failed.is_empty());
        assert!(row_exists(&ns, id), "and the row is untouched",);
        assert_eq!(
            entity_recoverable_name(
                &ns.read_txn().unwrap(),
                &*ns.entity_keys(scope()).unwrap(),
                id
            )
            .unwrap()
            .map(|n| n.canonical_name),
            Some("Priya Patel".to_string()),
        );
    });
}

#[test]
fn the_worker_fails_the_cycle_and_names_the_scope_when_a_keyless_store_misses_the_deadline() {
    // A store with no key source cannot say what is still readable, so
    // phase 2 destroys nothing there — and reports the scope as overdue
    // rather than retrying in silence. Asserted on the report the worker
    // publishes and on the error the cycle returns, not merely on nothing
    // crashing.
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_path_buf();
        let paths = brain_storage::NamespaceCatalog::reconcile(&root, &[])
            .expect("namespace catalog")
            .resolve(NamespaceId::SYSTEM)
            .expect("namespace address");
        brain_storage::ensure_namespace_dirs_at(&paths).expect("namespace dirs");
        let ns_path = paths.metadata_db();
        // Seeded and erased through explicit key sources, then closed: the
        // store the sweep reopens has none of its own.
        let id = {
            let db = brain_metadata::test_support::open_fixture_store(
                &ns_path,
                brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
            );
            orphan_one(&db)
        };

        let shard = Arc::new(brain_metadata::test_support::open_fixture_store(
            root.join("metadata.redb"),
            brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
        ));
        let (hnsw, hnsw_writer) = SharedHnsw::new(IndexParams::default()).expect("SharedHnsw");
        let writer: Arc<dyn WriterHandle> =
            Arc::new(RealWriterHandle::for_tests(shard.clone(), hnsw_writer));
        let executor = ExecutorContext::new(
            Arc::new(NoopDispatcher) as Arc<dyn Dispatcher>,
            hnsw,
            brain_planner::executor::context::NamespaceStores::new(shard, dir.path().to_path_buf()),
            writer,
        );
        assert!(
            !executor.stores.has_key_sources(),
            "this half of the test is about the store that has none",
        );
        // The handle the sweep will use. Held here so the row can be read
        // back through it — redb refuses a second open of one file.
        let ns = executor.stores.get(NamespaceId::SYSTEM).unwrap();
        assert!(ns.entity_key_source().is_none(), "the store is keyless");
        let ctx = worker_ctx(executor);

        // Deadline zero: the first cycle is the scope's first sighting, so
        // the window opens now and nothing is late yet.
        let worker = EntityCollectWorker::new()
            .with_forget_grace(ForgetGrace::new(Duration::ZERO).unwrap())
            .with_phase2_deadline_seconds(0);
        worker
            .run_cycle(&ctx)
            .await
            .expect("first sighting starts the clock");
        assert_eq!(worker.last_passes().phase2.scopes_visited, 1);
        assert!(worker.last_passes().phase2.overdue.is_empty());

        // The next cycle is past the deadline the receipt named.
        let err = worker
            .run_cycle(&ctx)
            .await
            .expect_err("a missed deadline fails the cycle");
        assert!(
            format!("{err}").contains("past deadline"),
            "the cycle's error names the miss: {err}",
        );
        let last = worker.last_passes();
        assert_eq!(last.phase2.overdue.len(), 1, "one scope, reported once");
        let miss = &last.phase2.overdue[0];
        assert_eq!(miss.scope, scope());
        assert_eq!(miss.outstanding, 1);
        assert!(
            miss.reason.contains("key source"),
            "the report names why the deadline could not be met: {}",
            miss.reason,
        );
        assert_eq!(
            last.phase2.collected, 0,
            "nothing is destroyed to make a deadline",
        );
        assert!(
            row_exists(&ns, id),
            "the row stands, so a later pass with a key source can still collect it",
        );
        assert!(is_orphaned(&ns, id), "and it is still orphaned");
    });
}

// ---------------------------------------------------------------------------
// Helpers that read the mechanism.
// ---------------------------------------------------------------------------

fn is_orphaned(db: &MetadataDb, id: EntityId) -> bool {
    let rtxn = db.read_txn().unwrap();
    entity_identity_get(&rtxn, id)
        .unwrap()
        .is_some_and(|row| row.flags & entity_flags::ORPHANED != 0)
}

fn checkpoint_key() -> CheckpointSubject {
    CheckpointSubject::Scope {
        namespace_id: NamespaceId::SYSTEM.raw(),
        space_id_bytes: SPACE,
    }
}
