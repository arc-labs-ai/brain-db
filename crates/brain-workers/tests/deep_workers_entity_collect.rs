//! Entity collection — bounded passes that must not starve, churn or
//! misreport.
//!
//! Guarantees this file proves, read back from the mention rows, the entity
//! rows and the `worker_checkpoints` row each pass writes:
//!
//! - **Grace expiry is not starved by its own limit.** A forgotten memory past
//!   its grace window expires even when in-grace memories earlier in mention
//!   index order fill the pass's `limit` (row 8).
//! - **A completed phase-2 scope stays completed.** A scope whose orphaned rows
//!   are all cited is not re-started and re-completed on every pass (row 14).
//! - **The phase-2 deadline boundary is exact.** `observed_at + deadline` is
//!   not a miss, one nanosecond later is; every miss opens the next window, and
//!   `attempts` counts misses across passes (row 15).
//! - **Phase-2 `limit` counts scopes.** A second scope is visited by the next
//!   pass with its deadline anchored at its own first sighting; one scope's 25
//!   orphans are collected by one pass; and an outstanding scope does not keep
//!   a later scope from ever being visited (row 16).

use std::sync::Arc;

use brain_core::{
    EntityId, EntityType, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId, MemoryId,
    MemoryKind, NamespaceId, Polarity, PredicateId, SessionId, SpaceId, Statement, StatementId,
    StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier, WriterChannel,
};
use brain_metadata::tables::entity::flags as entity_flags;
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::tables::worker_checkpoints::{self, CheckpointSubject, WorkerCheckpointRow};
use brain_metadata::{
    entity_forget_memory, entity_identity_get, entity_put, statement_create, InMemoryEntityKeys,
    MentionWrite, MetadataDb, RowScope, SubjectId,
};
use brain_workers::workers::entity_collect::{
    erasure_phase2_pass, forget_grace_expire_pass, WORKER_ID,
};
use smallvec::SmallVec;

const NOW: u64 = 1_700_000_000_000_000_000;
const SEC: u64 = 1_000_000_000;
const GRACE: u64 = 7 * 24 * 3600 * SEC;
const DEADLINE: u64 = 24 * 3600 * SEC;
const TAG_KEY: [u8; 32] = [0x5A; 32];
const SPACE: [u8; 16] = [0xAB; 16];
/// Orders after [`SPACE`] in every `(namespace, space)` keyed index.
const LATER_SPACE: [u8; 16] = [0xCD; 16];

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

fn scope() -> RowScope {
    scope_of(SPACE)
}

fn scope_of(space: [u8; 16]) -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), space)
}

fn alice() -> SubjectId {
    SubjectId::from_bytes([1; 16])
}

fn person() -> EntityTypeId {
    EntityType::PERSON_ID
}

fn keyring(subjects: &[SubjectId]) -> Arc<InMemoryEntityKeys> {
    let mut keys = InMemoryEntityKeys::new(TAG_KEY);
    for s in subjects {
        keys.admit_subject(*s, [s.to_bytes()[0]; 32]);
    }
    Arc::new(keys)
}

/// A key source with a recorded destruction for each of `erased`.
fn keyring_erasing(erased: &[SubjectId]) -> Arc<InMemoryEntityKeys> {
    let mut keys = InMemoryEntityKeys::new(TAG_KEY);
    for s in erased {
        keys.destroy_subject(*s);
    }
    Arc::new(keys)
}

fn open(path: &std::path::Path) -> MetadataDb {
    brain_metadata::test_support::open_fixture_store(
        path,
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
}

/// The store at `path` with no key source attached, the position of a store
/// whose keys were destroyed.
fn open_keyless(path: &std::path::Path) -> MetadataDb {
    brain_metadata::test_support::open_unkeyed_fixture_store(
        path,
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
}

/// A fresh store keyed with `subjects`.
fn store(subjects: &[SubjectId]) -> (tempfile::TempDir, MetadataDb, Arc<InMemoryEntityKeys>) {
    let dir = tempfile::tempdir().unwrap();
    let keys = keyring(subjects);
    let db = open(&dir.path().join("meta.redb")).with_entity_keys(keys.clone());
    (dir, db, keys)
}

fn mention(memory: u128, at: u64, spelling: &str) -> MentionWrite {
    MentionWrite::named(
        alice(),
        SessionId::NONE,
        MemoryId::from_raw(memory),
        at,
        spelling,
    )
}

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
        TrustTier::Observed,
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

fn seed_forgotten_memory(db: &MetadataDb, memory: u128, tombstoned_at: u64) {
    let wtxn = db.write_txn().unwrap();
    seed_memory(&wtxn, memory, Some(tombstoned_at));
    wtxn.commit().unwrap();
}

/// One entity named only by `memory`, in [`scope`].
fn named_by(db: &MetadataDb, keys: &Arc<InMemoryEntityKeys>, memory: u128, name: &str) -> EntityId {
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(memory, NOW, name),
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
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

fn is_orphaned(db: &MetadataDb, id: EntityId) -> bool {
    let rtxn = db.read_txn().unwrap();
    entity_identity_get(&rtxn, id)
        .unwrap()
        .is_some_and(|row| row.flags & entity_flags::ORPHANED != 0)
}

fn checkpoint(db: &MetadataDb, space: [u8; 16]) -> Option<WorkerCheckpointRow> {
    let rtxn = db.read_txn().unwrap();
    worker_checkpoints::get(
        &rtxn,
        WORKER_ID,
        &CheckpointSubject::Scope {
            namespace_id: NamespaceId::SYSTEM.raw(),
            space_id_bytes: space,
        },
    )
    .unwrap()
}

/// Seed `names.len()` entities named by Alice in `space`, then run erasure
/// phase 1 for her there so every one is `ORPHANED`.
fn orphan_in(
    db: &MetadataDb,
    space: [u8; 16],
    first_memory: u128,
    names: &[&str],
) -> Vec<EntityId> {
    let keys = keyring(&[alice()]);
    let wtxn = db.write_txn().unwrap();
    let ids: Vec<EntityId> = names
        .iter()
        .enumerate()
        .map(|(i, name)| {
            let id = EntityId::new();
            entity_put(
                &wtxn,
                keys.as_ref(),
                scope_of(space),
                id,
                person(),
                &mention(first_memory + i as u128, NOW, name),
            )
            .unwrap();
            id
        })
        .collect();
    wtxn.commit().unwrap();
    let erased = keyring_erasing(&[alice()]);
    let wtxn = db.write_txn().unwrap();
    let report = brain_metadata::entity_erase_subject_phase1(
        &wtxn,
        erased.as_ref(),
        scope_of(space),
        alice(),
    )
    .unwrap();
    wtxn.commit().unwrap();
    assert_eq!(
        report.orphaned.len(),
        ids.len(),
        "phase 1 orphaned every row"
    );
    ids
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

/// A store whose key source erased Alice, holding one orphaned entity that a
/// statement evidenced by an intact memory still cites.
fn cited_orphan() -> (tempfile::TempDir, MetadataDb, EntityId) {
    let dir = tempfile::tempdir().unwrap();
    let db = open(&dir.path().join("meta.redb")).with_entity_keys(keyring(&[]));
    let keys = keyring(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.statement_write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(7, NOW, "Priya Patel"),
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
        &fact(&wtxn, StatementId::new(), id, predicate, 9),
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();
    let erased = keyring_erasing(&[alice()]);
    let wtxn = db.write_txn().unwrap();
    brain_metadata::entity_erase_subject_phase1(&wtxn, erased.as_ref(), scope(), alice()).unwrap();
    wtxn.commit().unwrap();
    (dir, db, id)
}

// ---------------------------------------------------------------------------
// FORGET grace expiry under its limit.
// ---------------------------------------------------------------------------

mod grace_limit {
    use super::*;

    #[test]
    fn a_past_grace_memory_expires_when_in_grace_memories_fill_the_limit() {
        let (_dir, db, keys) = store(&[alice()]);
        let recent = named_by(&db, &keys, 7, "Priya Patel");
        let expired = named_by(&db, &keys, 8, "Omar Haddad");
        forget(&db, &keys, 7);
        forget(&db, &keys, 8);
        let now = NOW + GRACE + 10 * SEC;
        seed_forgotten_memory(&db, 7, now - 3600 * SEC); // still in grace
        seed_forgotten_memory(&db, 8, now - GRACE - SEC); // past grace

        let mut expired_total = 0;
        for _ in 0..4 {
            expired_total += forget_grace_expire_pass(&db, now, GRACE, 1)
                .unwrap()
                .memories_expired;
        }
        assert_eq!(expired_total, 1, "memory 8's window has closed");
        assert!(
            !row_exists(&db, expired),
            "nothing names memory 8's entity once its archived mention expires",
        );
        assert!(row_exists(&db, recent), "memory 7 is still restorable");
    }

    #[test]
    fn a_reclaimed_memory_expires_when_in_grace_memories_fill_the_limit() {
        // Slot reclamation removes the memory row at the same expiry, so a
        // forgotten memory with no row is past its window by definition.
        let (_dir, db, keys) = store(&[alice()]);
        let in_grace: Vec<EntityId> = (0..3u128)
            .map(|i| named_by(&db, &keys, 10 + i, &format!("Person {i}")))
            .collect();
        let reclaimed = named_by(&db, &keys, 20, "Omar Haddad");
        for memory in [10, 11, 12, 20] {
            forget(&db, &keys, memory);
        }
        let now = NOW + GRACE;
        for memory in [10, 11, 12] {
            seed_forgotten_memory(&db, memory, now - SEC);
        }

        let mut deferred = 0;
        let mut expired = 0;
        for _ in 0..4 {
            let report = forget_grace_expire_pass(&db, now, GRACE, 3).unwrap();
            deferred += report.deferred_in_grace;
            expired += report.memories_expired;
        }
        assert!(deferred > 0, "the in-grace memories are seen and deferred");
        assert_eq!(expired, 1, "the reclaimed memory expires");
        assert!(!row_exists(&db, reclaimed));
        assert!(in_grace.iter().all(|id| row_exists(&db, *id)));
    }

    #[test]
    fn with_room_in_the_limit_only_the_past_grace_memory_expires() {
        // The control for the two tests above: the same store, a limit that
        // holds both candidates.
        let (_dir, db, keys) = store(&[alice()]);
        let recent = named_by(&db, &keys, 7, "Priya Patel");
        let expired = named_by(&db, &keys, 8, "Omar Haddad");
        forget(&db, &keys, 7);
        forget(&db, &keys, 8);
        let now = NOW + GRACE + 10 * SEC;
        seed_forgotten_memory(&db, 7, now - 3600 * SEC);
        seed_forgotten_memory(&db, 8, now - GRACE - SEC);

        let report = forget_grace_expire_pass(&db, now, GRACE, 2).unwrap();
        assert_eq!(report.deferred_in_grace, 1);
        assert_eq!(report.memories_expired, 1);
        assert_eq!(report.deleted_mentions, 1);
        assert_eq!(report.collected, 1);
        assert!(!row_exists(&db, expired));
        assert!(row_exists(&db, recent));

        let again = forget_grace_expire_pass(&db, now, GRACE, 2).unwrap();
        assert_eq!(again.memories_expired, 0, "idempotent");
        assert_eq!(again.deferred_in_grace, 1);
    }
}

// ---------------------------------------------------------------------------
// Phase 2 on a scope that is already complete.
// ---------------------------------------------------------------------------

mod phase2_completed_scope {
    use super::*;

    #[test]
    fn a_second_pass_over_a_completed_cited_scope_leaves_its_checkpoint_unchanged() {
        let (_dir, db, id) = cited_orphan();

        let first = erasure_phase2_pass(&db, NOW, DEADLINE, 16).unwrap();
        assert_eq!(first.kept_cited, 1);
        let completed = checkpoint(&db, SPACE).expect("checkpoint row");
        assert!(completed.is_completed());
        assert_eq!(completed.started_at_unix_nanos, NOW);
        assert_eq!(completed.completed_at_unix_nanos, NOW);

        let second = erasure_phase2_pass(&db, NOW + 10 * SEC, DEADLINE, 16).unwrap();
        assert!(second.overdue.is_empty());
        assert_eq!(second.collected, 0);
        assert_eq!(
            checkpoint(&db, SPACE),
            Some(completed),
            "a scope with nothing collectable is done; the pass must not rewrite it",
        );
        assert!(row_exists(&db, id) && is_orphaned(&db, id));
    }

    #[test]
    fn a_completed_cited_scope_is_never_reported_overdue() {
        let (_dir, db, id) = cited_orphan();
        erasure_phase2_pass(&db, NOW, DEADLINE, 16).unwrap();
        let late = erasure_phase2_pass(&db, NOW + 3 * DEADLINE, DEADLINE, 16).unwrap();
        assert!(late.overdue.is_empty(), "a cited row is not missed work");
        assert_eq!(late.kept_cited, 1);
        let row = checkpoint(&db, SPACE).expect("checkpoint row");
        assert!(row.is_completed());
        assert_eq!(row.attempts, 0, "no deadline was ever missed");
        assert!(row_exists(&db, id));
    }
}

// ---------------------------------------------------------------------------
// The phase-2 deadline boundary.
// ---------------------------------------------------------------------------

mod phase2_deadline {
    use super::*;

    /// A store with one orphaned row in [`SPACE`] and no key source, so
    /// phase 2 can never finish it.
    fn keyless_orphan() -> (tempfile::TempDir, MetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("meta.redb");
        {
            let db = open(&path).with_entity_keys(keyring(&[]));
            orphan_in(&db, SPACE, 7, &["Priya Patel"]);
        }
        let db = open_keyless(&path);
        assert!(db.entity_key_source().is_none());
        (dir, db)
    }

    #[test]
    fn the_deadline_instant_is_not_a_miss_and_one_nanosecond_later_is() {
        let (_dir, db) = keyless_orphan();

        assert!(erasure_phase2_pass(&db, NOW, DEADLINE, 16)
            .unwrap()
            .overdue
            .is_empty());
        let at_deadline = erasure_phase2_pass(&db, NOW + DEADLINE, DEADLINE, 16).unwrap();
        assert!(at_deadline.overdue.is_empty(), "exactly at the deadline");
        let row = checkpoint(&db, SPACE).expect("checkpoint row");
        assert!(!row.is_failed(), "no Failed checkpoint at the deadline");
        assert_eq!(row.attempts, 0);
        assert_eq!(
            row.started_at_unix_nanos, NOW,
            "the clock was not re-stamped"
        );

        let past = erasure_phase2_pass(&db, NOW + DEADLINE + 1, DEADLINE, 16).unwrap();
        assert_eq!(past.overdue.len(), 1);
        assert_eq!(past.overdue[0].overdue_by_nanos, 1);
        assert_eq!(past.overdue[0].misses, 1);
        let row = checkpoint(&db, SPACE).expect("checkpoint row");
        assert!(row.is_failed());
        assert_eq!(row.attempts, 1);
    }

    #[test]
    fn each_miss_opens_the_next_window_and_attempts_count_every_miss() {
        let (_dir, db) = keyless_orphan();
        erasure_phase2_pass(&db, NOW, DEADLINE, 16).unwrap();
        let first_miss = NOW + DEADLINE + 1;
        assert_eq!(
            erasure_phase2_pass(&db, first_miss, DEADLINE, 16)
                .unwrap()
                .overdue
                .len(),
            1
        );
        assert_eq!(
            checkpoint(&db, SPACE).unwrap().started_at_unix_nanos,
            first_miss,
            "the miss re-anchors the window"
        );

        // Inside the window the miss opened: not a second miss.
        let inside = erasure_phase2_pass(&db, first_miss + DEADLINE, DEADLINE, 16).unwrap();
        assert!(inside.overdue.is_empty());
        assert_eq!(checkpoint(&db, SPACE).unwrap().attempts, 1);

        let second = erasure_phase2_pass(&db, first_miss + DEADLINE + 1, DEADLINE, 16).unwrap();
        assert_eq!(second.overdue.len(), 1);
        assert_eq!(second.overdue[0].overdue_by_nanos, 1);
        assert_eq!(
            second.overdue[0].misses, 2,
            "misses accumulate across passes"
        );
        let row = checkpoint(&db, SPACE).unwrap();
        assert!(row.is_failed());
        assert_eq!(row.attempts, 2);
        assert!(row.last_error.is_some());
    }
}

// ---------------------------------------------------------------------------
// Phase-2 limit counts scopes.
// ---------------------------------------------------------------------------

mod phase2_limit {
    use super::*;

    #[test]
    fn with_limit_one_the_next_pass_visits_the_second_scope_with_its_own_deadline() {
        let dir = tempfile::tempdir().unwrap();
        let db = open(&dir.path().join("meta.redb")).with_entity_keys(keyring(&[]));
        let first = orphan_in(&db, SPACE, 7, &["Priya Patel"]);
        let second = orphan_in(&db, LATER_SPACE, 8, &["Omar Haddad"]);

        let pass = erasure_phase2_pass(&db, NOW, DEADLINE, 1).unwrap();
        assert_eq!(pass.scopes_visited, 1);
        assert_eq!(pass.collected, 1);
        assert!(!row_exists(&db, first[0]));
        assert!(
            row_exists(&db, second[0]),
            "the second scope was not visited"
        );
        assert!(checkpoint(&db, LATER_SPACE).is_none(), "nor observed");

        let later = NOW + 5 * SEC;
        let pass = erasure_phase2_pass(&db, later, DEADLINE, 1).unwrap();
        assert_eq!(pass.scopes_visited, 1);
        assert_eq!(pass.collected, 1);
        assert!(!row_exists(&db, second[0]));
        let row = checkpoint(&db, LATER_SPACE).expect("checkpoint row");
        assert!(row.is_completed());
        assert_eq!(
            row.started_at_unix_nanos, later,
            "anchored at its own first sighting, not the first scope's"
        );
        assert_eq!(checkpoint(&db, SPACE).unwrap().started_at_unix_nanos, NOW);
    }

    #[test]
    fn one_scope_with_25_orphans_is_collected_by_one_pass() {
        let dir = tempfile::tempdir().unwrap();
        let db = open(&dir.path().join("meta.redb")).with_entity_keys(keyring(&[]));
        let names: Vec<String> = (0..25).map(|i| format!("Person {i}")).collect();
        let names: Vec<&str> = names.iter().map(String::as_str).collect();
        let ids = orphan_in(&db, SPACE, 100, &names);

        let pass = erasure_phase2_pass(&db, NOW, DEADLINE, 1).unwrap();
        assert_eq!(pass.scopes_visited, 1);
        assert_eq!(pass.collected, 25, "the limit counts scopes, not rows");
        assert!(ids.iter().all(|id| !row_exists(&db, *id)));
        assert!(checkpoint(&db, SPACE).unwrap().is_completed());

        let again = erasure_phase2_pass(&db, NOW + SEC, DEADLINE, 1).unwrap();
        assert_eq!(again.scopes_visited, 0, "nothing orphaned is left");
    }

    #[test]
    fn an_outstanding_scope_does_not_keep_a_later_scope_from_being_visited() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("meta.redb");
        {
            let db = open(&path).with_entity_keys(keyring(&[]));
            orphan_in(&db, SPACE, 7, &["Priya Patel"]);
            orphan_in(&db, LATER_SPACE, 8, &["Omar Haddad"]);
        }
        // Keyless: neither scope can ever finish.
        let db = open_keyless(&path);

        let mut later_reported = false;
        for now in [
            NOW,
            NOW + SEC,
            NOW + DEADLINE + 2 * SEC,
            NOW + DEADLINE + 3 * SEC,
        ] {
            let pass = erasure_phase2_pass(&db, now, DEADLINE, 1).unwrap();
            later_reported |= pass
                .overdue
                .iter()
                .any(|miss| miss.scope == scope_of(LATER_SPACE));
        }
        assert!(
            checkpoint(&db, LATER_SPACE).is_some(),
            "the later scope was never observed, so its deadline has no anchor",
        );
        assert!(
            later_reported,
            "the later scope's missed deadline is reported"
        );
    }
}
