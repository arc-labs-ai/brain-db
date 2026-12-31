//! Erasure phase 1, through the real keystore.
//!
//! Each test names the property it protects and asserts the **mechanism**
//! that delivers it, never a count that would also move for another
//! reason:
//!
//! - after phase 1 a subject's mentions do not open, and the failure is
//!   that the key is gone;
//! - the destruction is **recorded and replicated before** the key dies,
//!   and a keystore behind that record refuses to open rather than
//!   serving keys the log says are destroyed;
//! - phase 1 destroys **every row-key wrapping** the subject holds, not
//!   only the data key, and leaves another subject's wrapping of a
//!   shared row alone;
//! - phase 1 names the **citations** on a row that survives it, not only
//!   the row: a surviving relation's subject column, its dead sealed
//!   payload, and the forget-undo record carrying the writer that cited
//!   an erased memory;
//! - an erased subject is **not re-created** by a later write;
//! - a subject whose key is unopenable with **no destruction record** is
//!   refused, because a purge looks exactly like that.

use brain_metadata::test_support::FixtureGraphWrite;
use std::sync::Arc;

use brain_core::{
    Cardinality, EntityId, EntityType, EntityTypeId, ExtractorId, MemoryId, MemoryKind,
    NamespaceId, Relation, RelationId, RelationTypeId, SessionId, SpaceId, Statement, StatementId,
    StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier,
};
use brain_crypto::{
    generate_kek, KeyRing, Keystore, KeystoreError, LogSigner, LogVerifier, MemoryReplica,
};
use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::relation::types::relation_type_intern;
use brain_metadata::schema::predicate::predicate_intern;
use brain_metadata::statement::{statement_create, statement_get};
use brain_metadata::tables::entity_mention::{MentionAad, MentionSeal, ENTITY_MENTIONS_TABLE};
use brain_metadata::tables::fingerprint::{
    content_hash, dedup_mac, ensure_dedup_mac, fingerprint_key, FingerprintEntry,
    FINGERPRINTS_TABLE,
};
use brain_metadata::tables::forget_undo::{
    forget_undo_key, forget_undo_memory_bounds, record_kind, ForgetUndoRecord,
    FORGET_UNDO_LOG_TABLE,
};
use brain_metadata::tables::memory::{
    memory_scope_index_put, MemoryMetadata, MemorySubject, MEMORIES_TABLE,
};
use brain_metadata::tables::relation::{RelationMetadata, RELATION_METADATA_TABLE};
use brain_metadata::{
    entity_identity_get, entity_lookup_by_name_tag, entity_mentions, entity_resolve_or_create,
    relation_create, relation_properties, subject_erase_phase1, subject_erase_phase1_live_store,
    DeclScope, InMemorySpaceKeys, MentionKeyError, MentionWrite, MetadataDb, Phase1Error,
    RelationAttribution, RowScope, SubjectDataKeys, SubjectId, SubjectKeyState,
};
use redb::ReadableTable;

const SPACE: &str = "prod";
const NOW: u64 = 1_700_000_000_000_000_000;
const SEC: u64 = 1_000_000_000;
const AT_MS: u64 = 1_700_000_000_000;
const FIXTURE_REVISION: u64 = 1;
const PROPERTIES: &[u8] = b"since=2024-03-01;weight=0.80";

type Keys = KeystoreEntityKeys<Arc<MemoryReplica>>;

fn scope() -> RowScope {
    RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
}

fn person() -> EntityTypeId {
    EntityType::PERSON_ID
}

fn alice() -> SubjectId {
    SubjectId::from_bytes([1; 16])
}

fn bob() -> SubjectId {
    SubjectId::from_bytes([2; 16])
}

/// A deployment: one destruction log under separate custody, one
/// keystore per space, and the signer whose signature a tenant verifies.
struct Deployment {
    dir: tempfile::TempDir,
    signer: LogSigner,
    replica: Arc<MemoryReplica>,
    /// Fixed, because a reopened keystore unwraps nothing under a
    /// different key-encryption key.
    kek: [u8; 32],
}

impl Deployment {
    fn new() -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
            signer: LogSigner::generate().unwrap(),
            replica: Arc::new(MemoryReplica::new()),
            kek: *generate_kek().unwrap(),
        }
    }

    fn ring(&self) -> KeyRing {
        KeyRing::new(1, &self.kek).unwrap()
    }

    /// Re-open `space`'s key source over the state file as it stands,
    /// minting nothing. What a restart does.
    fn reopen(&self, space: &str) -> Arc<Keys> {
        let ks = self.open_keystore(space).unwrap();
        Arc::new(KeystoreEntityKeys::for_space(
            ks,
            self.ring(),
            labelled(space),
        ))
    }

    fn state_path(&self, space: &str) -> std::path::PathBuf {
        self.dir.path().join(format!("keystore-{space}"))
    }

    fn open_keystore(&self, space: &str) -> Result<Keystore<Arc<MemoryReplica>>, KeystoreError> {
        Keystore::open(
            &self.state_path(space),
            Arc::clone(&self.replica),
            LogVerifier::from_bytes(self.signer.verifier().as_bytes()).unwrap(),
        )
    }

    /// A key source for `space` with its space key minted and a data key
    /// wrapped for each of `subjects`.
    fn keyed(&self, space: &str, subjects: &[SubjectId]) -> Arc<Keys> {
        let keys = self.reopen(space);
        keys.mint_space_key().unwrap();
        for s in subjects {
            keys.mint_subject(*s).unwrap();
        }
        keys
    }
}

/// A store whose entity graph and relation rows read `keys`.
fn store(keys: &Arc<Keys>) -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("meta.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
        .with_entity_keys(keys.clone())
        .with_space_keys(Arc::new(InMemorySpaceKeys::new()))
        // §2's `aids.cache`, beside the row store. Phase 1 drops an erased
        // subject's aid vectors: they are plaintext, no key destruction
        // reaches them, and the drop is the only cover they have.
        .with_aids(Arc::new(
            brain_metadata::AidsCache::open(
                dir.path().join(brain_metadata::AIDS_CACHE_FILE),
            )
            .unwrap(),
        ));
    (dir, db)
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

/// Create or resolve one entity by name, with one mention.
fn name_it(
    db: &MetadataDb,
    keys: &Arc<Keys>,
    subject: SubjectId,
    memory: u128,
    at: u64,
    spelling: &str,
) -> EntityId {
    let wtxn = FixtureGraphWrite::begin(db, scope(), NOW);
    let id = entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope(),
        EntityId::new(),
        person(),
        &mention(subject, memory, at, spelling),
    )
    .unwrap();
    wtxn.publish();
    id
}

// ---------------------------------------------------------------------------
// The guarantee: the payload stops opening.
// ---------------------------------------------------------------------------

#[test]
fn after_phase_1_a_subjects_mention_does_not_open_because_its_key_is_gone() {
    // The ciphertext is taken out of the store first and held, so the
    // assertion is about the KEY and not about the row having been
    // deleted. A test that only checked the row was gone would pass
    // against a soft delete, which is the failure §9a exists to refuse.
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    let only_alice = name_it(&db, &keys, alice(), 1, NOW, "Priya Patel");
    let shared = name_it(&db, &keys, bob(), 2, NOW + SEC, "Acme Corp");
    name_it(&db, &keys, alice(), 3, NOW + 2 * SEC, "Acme Corp");

    let held: Vec<(MentionAad, MentionSeal, Option<SubjectId>)> = {
        let rtxn = db.read_txn().unwrap();
        entity_mentions(&rtxn, only_alice)
            .unwrap()
            .into_iter()
            .chain(entity_mentions(&rtxn, shared).unwrap())
            .map(|m| {
                (
                    MentionAad::of_row(scope(), &m),
                    m.sealed().clone(),
                    m.subject(),
                )
            })
            .collect()
    };
    for (aad, sealed, subject) in &held {
        assert!(
            keys.open_mention(*subject, aad, sealed).is_ok(),
            "every mention opens before the erasure"
        );
    }

    let report = subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS)
        .expect("phase 1");

    for (aad, sealed, subject) in &held {
        let opened = keys.open_mention(*subject, aad, sealed);
        if *subject == Some(alice()) {
            assert_eq!(
                opened.err(),
                Some(MentionKeyError::NoSubjectKey),
                "the ciphertext is in hand and does not open: the key is gone",
            );
        } else {
            assert!(opened.is_ok(), "another subject's mention still opens");
        }
    }

    // And the live store says so too: the row Alice alone named is
    // orphaned and nameless, the shared one keeps Bob's name.
    assert_eq!(report.live_store.entity.orphaned, vec![only_alice]);
    assert_eq!(report.live_store.entity.renamed, vec![shared]);
    let rtxn = db.read_txn().unwrap();
    assert!(entity_identity_get(&rtxn, only_alice)
        .unwrap()
        .unwrap()
        .is_orphaned());
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Priya Patel").unwrap(),
        None,
        "nothing resolves by the erased name",
    );
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Acme Corp").unwrap(),
        Some(shared),
    );
}

/// Phase 1 DROPS an erased subject's retrieval aids, and dropping them is the
/// only cover they have.
///
/// An aid vector is 1024 plaintext `f32` lanes, keyed on a memory id with no
/// subject in it, so no key destruction reaches it — and §14's physics is that
/// a stored embedding reconstructs an approximation of its source text, so an
/// aid that outlived the erasure would leave readable content behind a
/// destroyed key. Sealing it at rest would not fix that: the aid pool it is
/// loaded into is RAM-only and holds the plaintext anyway, and §14 rules out a
/// decrypted-vector cache for exactly this reason — it survives a key
/// destruction. A cache in its own file can be dropped, and this is the drop.
///
/// The bound is stated as well as the drop: the aid key carries no subject, so
/// the pass covers memories filed under the subject and memories whose every
/// mention was this subject's.
#[test]
fn phase_1_drops_an_erased_subjects_retrieval_aids() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    // Memory 1 is Alice's alone; memory 2 is named by Bob.
    name_it(&db, &keys, alice(), 1, NOW, "Priya Patel");
    name_it(&db, &keys, bob(), 2, NOW + SEC, "Acme Corp");

    let aids = db.aids().expect("the fixture opens an aid cache");
    {
        let wtxn = aids.write_txn().unwrap();
        for memory in [1u128, 2] {
            brain_metadata::hype_vector_put(
                &wtxn,
                MemoryId::from_raw(memory),
                FIXTURE_REVISION,
                0,
                &[0.5; brain_core::VECTOR_DIM],
            )
            .unwrap();
            brain_metadata::hype_generation_put(
                &wtxn,
                MemoryId::from_raw(memory),
                brain_metadata::HypeGeneration::current([memory as u8; 32]),
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
    }
    assert_eq!(
        aids.len().unwrap(),
        4,
        "two memories, a vector and a gate each"
    );

    let report = subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS)
        .expect("phase 1");

    assert_eq!(
        report.live_store.aids_dropped, 2,
        "the vector and the gate of the memory this subject alone named",
    );
    let rtxn = aids.read_txn().unwrap();
    let rows = brain_metadata::hype_iter_all_vectors(&rtxn).unwrap();
    assert!(
        !rows.iter().any(|(id, ..)| *id == MemoryId::from_raw(1)),
        "the erased subject's aid vector is gone",
    );
    assert_eq!(
        brain_metadata::hype_generation_get(&rtxn, MemoryId::from_raw(1)).unwrap(),
        None,
        "and its generation gate with it, or the cache would never refill",
    );
    assert!(
        brain_metadata::hype_has_vectors(&rtxn, MemoryId::from_raw(2), FIXTURE_REVISION).unwrap(),
        "another subject's memory keeps its aids: the drop is scoped, and a \
         whole-file clear would have taken this one too",
    );
}

#[test]
fn phase_1_drops_aids_for_subject_named_memories_with_or_without_mentions_once() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    // Alice's memory 1 and Bob's memory 3 have no mentions. Alice's memory 2
    // is reached through both its subject column and its mention.
    {
        let wtxn = db.write_txn().unwrap();
        for (memory, subject) in [(1u128, alice()), (2, alice()), (3, bob())] {
            let id = MemoryId::from_raw(memory);
            let row = MemoryMetadata::new_active(
                id,
                NamespaceId::SYSTEM,
                SpaceId::from(scope().space_id_bytes),
                SessionId::NONE,
                id.slot(),
                id.version(),
                Some(MemorySubject::new(subject).unwrap()),
                TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                16,
                NOW,
            );
            {
                let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
                t.insert(&id.to_be_bytes(), &row).unwrap();
            }
            memory_scope_index_put(
                &wtxn,
                scope().namespace_id,
                scope().space_id_bytes,
                id.to_be_bytes(),
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
    }
    name_it(&db, &keys, alice(), 2, NOW, "Priya Patel");

    let aids = db.aids().expect("the fixture opens an aid cache");
    {
        let wtxn = aids.write_txn().unwrap();
        for memory in [1u128, 2, 3] {
            let id = MemoryId::from_raw(memory);
            brain_metadata::hype_vector_put(
                &wtxn,
                id,
                FIXTURE_REVISION,
                0,
                &[0.5; brain_core::VECTOR_DIM],
            )
            .unwrap();
            brain_metadata::hype_generation_put(
                &wtxn,
                id,
                brain_metadata::HypeGeneration::current([memory as u8; 32]),
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
    }
    assert_eq!(aids.len().unwrap(), 6);

    let report = subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS)
        .expect("phase 1");

    assert_eq!(report.live_store.memories_unnamed, 2);
    assert_eq!(
        report.live_store.aids_dropped, 4,
        "a vector and a gate per erased memory, counted once for either reach",
    );
    assert_eq!(aids.len().unwrap(), 2, "only Bob's two aid rows survive");
    {
        let rtxn = aids.read_txn().unwrap();
        let rows = brain_metadata::hype_iter_all_vectors(&rtxn).unwrap();
        for memory in [1u128, 2] {
            let id = MemoryId::from_raw(memory);
            assert!(!rows.iter().any(|(memory_id, ..)| *memory_id == id));
            assert_eq!(
                brain_metadata::hype_generation_get(&rtxn, id).unwrap(),
                None
            );
        }
        let id = MemoryId::from_raw(3);
        assert!(brain_metadata::hype_has_vectors(&rtxn, id, FIXTURE_REVISION).unwrap());
        assert_eq!(
            brain_metadata::hype_generation_get(&rtxn, id).unwrap(),
            Some(brain_metadata::HypeGeneration::current([3; 32])),
            "another subject keeps its generation gate as well as its vector",
        );
    }
    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
    for memory in [1u128, 2, 3] {
        let row = t
            .get(&MemoryId::from_raw(memory).to_be_bytes())
            .unwrap()
            .expect("erasure keeps the memory row")
            .value();
        assert!(row.is_active(), "erasure leaves the memory active");
        assert_eq!(row.subject(), if memory == 3 { Some(bob()) } else { None });
    }
}

// ---------------------------------------------------------------------------
// The record precedes the absence.
// ---------------------------------------------------------------------------

#[test]
fn the_destruction_is_recorded_and_replicated_before_the_key_is_destroyed() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    name_it(&db, &keys, alice(), 1, NOW, "Priya Patel");
    let before = d.replica.len();

    let report = subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS)
        .expect("phase 1");

    // One record per key, in the replica under separate custody, before
    // the key was gone. The record is the proof; the report only quotes
    // its identifiers.
    let destroyed = report.destruction;
    assert_eq!(
        d.replica.len() - before,
        destroyed.key_ids().len(),
        "every destroyed key has its own replicated record",
    );
    assert!(destroyed.data_key.key_was_live, "a live key was destroyed");
    assert_eq!(
        destroyed.data_key.tombstone.record_hash,
        destroyed.data_key.evidence.logged().unwrap().hash(),
        "the keystore's tombstone cites the replicated record",
    );
    assert_eq!(
        destroyed
            .data_key
            .evidence
            .logged()
            .unwrap()
            .record
            .recorded_at_unix_ms,
        AT_MS,
        "the record carries the instant the receipt quotes",
    );
    assert_eq!(keys.subject_key_state(alice()), SubjectKeyState::Erased);
    assert!(keys.undestroyed_subject_keys(alice()).is_empty());
}

#[test]
fn a_keystore_behind_the_destruction_record_refuses_to_open() {
    // A backup taken before an erasure carries the wrapped key the
    // record destroyed. Opening it would resurrect the key and serve
    // every pre-erasure snapshot again, so the open is refused and names
    // how far behind it is — the rollback bound the receipt rests on.
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    name_it(&db, &keys, alice(), 1, NOW, "Priya Patel");
    let backup = std::fs::read(d.state_path(SPACE)).unwrap();

    subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS).expect("phase 1");
    drop(keys);

    std::fs::write(d.state_path(SPACE), &backup).unwrap();
    match d.open_keystore(SPACE) {
        Err(KeystoreError::BehindDestructionLog { missing, .. }) => {
            assert!(missing >= 1, "the refusal names the destructions it lacks");
        }
        other => panic!("a keystore behind its log must refuse to open: {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// The enumeration beneath the data key.
// ---------------------------------------------------------------------------

#[test]
fn phase_1_destroys_every_row_key_wrapping_the_subject_holds() {
    // A shared row's key is wrapped once per listed subject. Destroying
    // the subject's data key is not enough: each wrapping is its own
    // destroyable slot, and one left behind is a wrapping an erasure
    // should have taken.
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    let row_key = [0x7Cu8; 32];
    keys.wrap_row_key(alice(), "memory:1", &row_key).unwrap();
    keys.wrap_row_key(bob(), "memory:1", &row_key).unwrap();
    keys.wrap_row_key(alice(), "memory:2", &row_key).unwrap();
    assert_eq!(keys.undestroyed_subject_keys(alice()).len(), 3);

    let report = subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS)
        .expect("phase 1");

    assert_eq!(
        report.destruction.row_keys.len(),
        2,
        "both of Alice's wrappings were destroyed, each with its own record",
    );
    assert_eq!(report.destruction.keys_destroyed(), 3);
    assert!(keys.undestroyed_subject_keys(alice()).is_empty());
    assert!(!keys.holds_row_key(alice(), "memory:1"));
    assert!(
        matches!(
            keys.row_key(alice(), "memory:1"),
            Err(KeystoreError::KeyDestroyed { .. })
        ),
        "an erased wrapping answers with the record that destroyed it",
    );
    assert!(
        keys.holds_row_key(bob(), "memory:1"),
        "destroying one subject's wrapping leaves the row for the others",
    );
}

#[test]
fn a_run_interrupted_after_the_data_key_still_finds_every_wrapping() {
    // The parent pointer sits on the child, so the enumeration survives
    // its parent. If it did not, a crash between the two steps would
    // leave a wrapping nothing could ever find.
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let row_key = [0x7Cu8; 32];
    keys.wrap_row_key(alice(), "memory:1", &row_key).unwrap();
    let data_key = keys.subject_key_id(alice());
    let wrapping = keys.row_key_id(alice(), "memory:1");
    drop(keys);

    // The key half, interrupted immediately after the data key: the
    // destruction is recorded and applied, and the process dies before
    // the wrappings beneath it.
    {
        let mut ks = d.open_keystore(SPACE).unwrap();
        ks.destroy_data_key(&d.signer, data_key, AT_MS).unwrap();
    }
    let keys = d.reopen(SPACE);

    assert_eq!(
        keys.undestroyed_subject_keys(alice()),
        vec![wrapping],
        "the wrapping is still enumerable with its parent destroyed",
    );
    let resumed = keys.destroy_subject(&d.signer, alice(), AT_MS).unwrap();
    assert_eq!(resumed.row_keys.len(), 1);
    assert!(
        !resumed.data_key.key_was_live,
        "the resumed run re-reports the destruction rather than appending a second",
    );
    assert!(keys.undestroyed_subject_keys(alice()).is_empty());
}

// ---------------------------------------------------------------------------
// The citations, not only the row.
// ---------------------------------------------------------------------------

/// Intern one relation type in the base scope.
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
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

fn relation(t: RelationTypeId, from: EntityId, to: EntityId, memory: u128) -> Relation {
    let mut r = Relation::new_root(
        RelationId::new(),
        t,
        from,
        to,
        0.9,
        vec![MemoryId::from_raw(memory)],
        ExtractorId::from(0),
        NOW,
        false,
    );
    r.properties_blob = PROPERTIES.to_vec();
    r
}

fn stored_relation(db: &MetadataDb, id: RelationId) -> Option<RelationMetadata> {
    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    let row = t.get(&id.to_bytes()).unwrap().map(|g| g.value());
    row
}

fn undo_records(db: &MetadataDb, memory: u128) -> usize {
    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(FORGET_UNDO_LOG_TABLE).unwrap();
    let m = MemoryId::from_raw(memory).to_be_bytes();
    let (lo, hi) = forget_undo_memory_bounds(scope(), m);
    t.range(lo..=hi).unwrap().count()
}

#[test]
fn phase_1_names_the_citations_on_a_row_that_survives_it() {
    // Two subjects asserting one edge share one row, so the row outlives
    // the subject its plaintext column names. It must not keep that
    // subject's id in the clear, nor a sealed blob under a destroyed key
    // that can only ever answer "unreadable" — and the citation records
    // about its erased memory carry the writer that made them, which no
    // key destruction reaches.
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    let from = name_it(&db, &keys, alice(), 1, NOW, "Priya Patel");
    let to = name_it(&db, &keys, alice(), 1, NOW, "Acme Corp");
    let ty = intern_type(&db, "works_at");

    let r = relation(ty, from, to, 1);
    let wtxn = db.write_txn().unwrap();
    let relation_id = relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Subject {
            subject: alice(),
            keys: keys.as_ref(),
        },
        SessionId::from(31),
        &r,
        NOW,
    )
    .unwrap();
    // Bob asserts the same edge: the write path folds it onto Alice's
    // row and adds his attribution, so the row now has two contributors
    // and one subject column.
    let folded = relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Subject {
            subject: bob(),
            keys: keys.as_ref(),
        },
        SessionId::from(32),
        &relation(ty, from, to, 2),
        NOW + SEC,
    )
    .unwrap();
    // One citation record about Alice's memory, carrying the writer that
    // cited it.
    {
        let mut t = wtxn.open_table(FORGET_UNDO_LOG_TABLE).unwrap();
        t.insert(
            &forget_undo_key(
                scope(),
                MemoryId::from_raw(1).to_be_bytes(),
                relation_id.to_bytes(),
            ),
            &ForgetUndoRecord {
                record_kind: record_kind::RELATION,
                dropped_memory_id_bytes: MemoryId::from_raw(1).to_be_bytes(),
                dropped_source_group_id: 0xABCD_EF01,
                dropped_confidence_milli: 900,
                dropped_timestamp_unix_nanos: NOW,
                dropped_extractor_id: 0,
                prior_confidence: 0.9,
                prior_is_current: 1,
                prior_tombstone_reason: 0,
                prior_overflow_id_bytes: None,
                outcome: brain_metadata::tables::forget_undo::outcome::EVIDENCE_DROPPED,
                grace_expiry_unix_nanos: NOW + SEC,
            },
        )
        .unwrap();
    }
    wtxn.commit().unwrap();
    assert_eq!(folded, relation_id, "the second write folded, not inserted");
    assert_eq!(undo_records(&db, 1), 1);

    let report = subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS)
        .expect("phase 1");

    let row = stored_relation(&db, relation_id).expect("Bob still asserts the edge");
    assert_eq!(
        row.asserted_by(),
        None,
        "the surviving row names no erased subject in the clear",
    );
    assert!(
        !row.has_properties(),
        "and holds no payload under the key that was destroyed",
    );
    assert_eq!(
        relation_properties(keys.as_ref(), scope(), relation_id, &row).unwrap(),
        None,
        "a row with no subject has no properties to open",
    );
    assert_eq!(report.live_store.rows_unattributed, 1);
    assert_eq!(report.live_store.properties_dropped, 1);
    assert_eq!(
        report.live_store.entity.relations_removed, 0,
        "Bob keeps it"
    );
    assert_eq!(
        undo_records(&db, 1),
        0,
        "the citation record went with the memory it cites",
    );
    assert_eq!(report.live_store.citations_dropped, 1);
    assert_eq!(
        row.entity_endpoints(),
        Some((from, to)),
        "a graph edge is still an edge",
    );
}

/// A claim asserted by `by`, about `subject`, naming `value` as its object.
fn claim(
    subject: EntityId,
    predicate: brain_core::PredicateId,
    value: &str,
    by: Option<SubjectId>,
) -> Statement {
    let mut s = Statement::new_root(
        StatementId::new(),
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text(value.into())),
        brain_core::Polarity::Affirmed,
        brain_core::TrustTier::Asserted,
        brain_core::WriterChannel::first_party(1),
        0.9,
        brain_core::EvidenceRef::Inline(Box::default()),
        ExtractorId::from(0),
        NOW,
        1,
    );
    s.asserted_by = by;
    s
}

#[test]
fn phase_1_unnames_the_statements_an_erased_subject_asserted() {
    // A claim carries the id of the end user whose memory asserted it, in the
    // clear, and nothing under that user's key. Erasure cannot make the claim
    // unreadable, so what it owes is that no surviving row still names the
    // erased person.
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    let subject = name_it(&db, &keys, alice(), 1, NOW, "Priya Patel");
    let predicate = {
        let wtxn = db.write_txn().unwrap();
        let id = predicate_intern(
            &wtxn,
            DeclScope::base("test"),
            "likes",
            Some(StatementKind::Fact),
            2,
            1,
            "",
            false,
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        id
    };
    let write = |value: &str, by: Option<SubjectId>| -> StatementId {
        let s = claim(subject, predicate, value, by);
        let wtxn = db.statement_write_txn().unwrap();
        let id = statement_create(&wtxn, scope(), SessionId::NONE, &s, NOW).unwrap();
        wtxn.commit().unwrap();
        id
    };
    let alices = write("tea", Some(alice()));
    let alices_too = write("coffee", Some(alice()));
    let bobs = write("juice", Some(bob()));
    let nobodys = write("water", None);
    let asserted_by = |id: StatementId| {
        let rtxn = db.read_txn().unwrap();
        statement_get(&rtxn, id)
            .unwrap()
            .expect("row stored")
            .asserted_by
    };
    assert_eq!(asserted_by(alices), Some(alice()), "the write named her");

    let report = subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS)
        .expect("phase 1");

    assert_eq!(asserted_by(alices), None, "no row names the erased subject");
    assert_eq!(asserted_by(alices_too), None);
    assert_eq!(report.live_store.statements_unnamed, 2);
    assert_eq!(
        asserted_by(bobs),
        Some(bob()),
        "another subject's claim is untouched"
    );
    assert_eq!(asserted_by(nobodys), None);
    {
        let rtxn = db.read_txn().unwrap();
        assert!(
            statement_get(&rtxn, alices).unwrap().is_some(),
            "the claim itself stays: only its attribution goes"
        );
    }

    // A resumed run finds nothing left to name.
    let again = subject_erase_phase1_live_store(
        &db.statement_write_txn().unwrap(),
        None,
        keys.as_ref(),
        scope(),
        alice(),
    )
    .expect("the live-store half is idempotent");
    assert_eq!(again.statements_unnamed, 0);
}

#[test]
fn the_dedup_index_stops_answering_for_an_erased_memory() {
    // §4c r1: an index that outlives an erasure turns the id a dedup hit
    // returns into a membership oracle for erased content — write the
    // text again, get the erased memory's id back. Phase 1 enumerates this
    // subject's own key prefix and deletes its entries, so a later
    // identical write is admitted on its own merits; and it destroys the
    // MAC key those digests were computed under, which is what closes a
    // pre-erasure COPY of the index too — nothing can compute a probe.
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    name_it(&db, &keys, alice(), 1, NOW, "Priya Patel");
    let hash = content_hash("Priya Patel works at Acme Corp");
    let space = brain_core::SpaceId::from(scope().space_id_bytes);

    let key = {
        let wtxn = db.write_txn().unwrap();
        let mac = ensure_dedup_mac(
            &wtxn,
            db.subject_keys(scope()).as_deref().map(|keys| keys as _),
            scope().namespace_id,
            space,
            Some(alice()),
        )
        .expect("alice's partition mints a dedup key at its first indexed write");
        let key = fingerprint_key(space, Some(alice()), &mac.digest(&hash));
        let mut t = wtxn.open_table(FINGERPRINTS_TABLE).unwrap();
        t.insert(&key, &FingerprintEntry::new(MemoryId::from_raw(1), NOW))
            .unwrap();
        drop(t);
        wtxn.commit().unwrap();
        key
    };

    let report = subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS)
        .expect("phase 1");

    assert_eq!(report.live_store.dedup_entries_dropped, 1);
    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(FINGERPRINTS_TABLE).unwrap();
    assert!(
        t.get(&key).unwrap().is_none(),
        "the index no longer answers for the erased memory",
    );
    // `dedup_mac` READS; it never mints. An absent row is therefore `Ok(None)`
    // and not an error -- "nothing is filed in this partition" is the truth
    // once phase 1 has removed the row, and it is what closes the oracle: a
    // prober holding a pre-erasure copy of the index cannot compute a probe
    // without the key, and no key is recoverable. Asserting an error here
    // would pin an API shape the design deliberately does not have.
    assert!(
        dedup_mac(
            &rtxn,
            db.subject_keys(scope()).as_deref().map(|keys| keys as _),
            scope().namespace_id,
            space,
            Some(alice()),
        )
        .expect("a read of an absent partition is not a failure")
        .is_none(),
        "and the key its digests were computed under is gone, so no probe for \
         the erased content is computable from any copy of the index",
    );
}

// ---------------------------------------------------------------------------
// After the erasure.
// ---------------------------------------------------------------------------

#[test]
fn an_erased_subject_is_not_re_created_by_a_later_write() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    name_it(&db, &keys, alice(), 1, NOW, "Priya Patel");
    subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS).expect("phase 1");

    assert!(
        matches!(
            keys.mint_subject(alice()),
            Err(KeystoreError::KeyDestroyed { .. })
        ),
        "the keystore refuses to wrap into a tombstoned slot",
    );

    let wtxn = db.write_txn().unwrap();
    let err = entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope(),
        EntityId::new(),
        person(),
        &mention(alice(), 9, NOW + SEC, "Priya Patel"),
    )
    .unwrap_err();
    assert!(
        err.to_string().contains("no data key"),
        "a later write for an erased subject is refused, not sealed under a new key: {err}",
    );
    drop(wtxn);

    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(ENTITY_MENTIONS_TABLE).unwrap();
    assert_eq!(t.iter().unwrap().count(), 0, "and no mention row appeared");
}

#[test]
fn the_live_store_half_is_idempotent_so_a_resumed_run_is_safe() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    name_it(&db, &keys, alice(), 1, NOW, "Priya Patel");

    // The key half alone: this is the state a crash inside phase 1
    // leaves, and the state the scheduled sweep has to finish.
    keys.destroy_subject(&d.signer, alice(), AT_MS).unwrap();

    let wtxn = db.statement_write_txn().unwrap();
    let first =
        subject_erase_phase1_live_store(&wtxn, db.aids(), keys.as_ref(), scope(), alice()).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(first.entity.mentions_removed, 1);
    assert_eq!(first.entity.orphaned.len(), 1);

    let wtxn = db.statement_write_txn().unwrap();
    let again =
        subject_erase_phase1_live_store(&wtxn, db.aids(), keys.as_ref(), scope(), alice()).unwrap();
    wtxn.commit().unwrap();
    assert!(
        again.is_empty(),
        "a second run finds its own work done: {again:?}",
    );
}

#[test]
fn phase_1_refuses_a_subject_whose_destruction_no_record_names() {
    // A space purge destroys the space key, which leaves every subject's
    // data key unopenable and records no per-subject destruction. Read as
    // an erasure, that would strip the live store of every subject in the
    // namespace with no record justifying one row of it.
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = name_it(&db, &keys, alice(), 1, NOW, "Priya Patel");

    keys.purge_space(&d.signer, AT_MS).unwrap();
    assert!(!keys.holds_subject(alice()), "no key in the space unwraps");
    assert_eq!(
        keys.subject_key_state(alice()),
        SubjectKeyState::Unknown,
        "unopenable is not erased",
    );

    let wtxn = db.statement_write_txn().unwrap();
    let err = subject_erase_phase1_live_store(&wtxn, db.aids(), keys.as_ref(), scope(), alice())
        .unwrap_err();
    assert!(
        matches!(err, Phase1Error::NoDestructionRecord),
        "a purge is not a run of subject erasures: {err}",
    );
    drop(wtxn);

    let rtxn = db.read_txn().unwrap();
    assert!(
        !entity_identity_get(&rtxn, id)
            .unwrap()
            .unwrap()
            .is_orphaned(),
        "and nothing was marked as the consequence of a destruction that never happened",
    );
}

#[test]
fn phase_1_refuses_while_the_subjects_key_is_still_live() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    name_it(&db, &keys, alice(), 1, NOW, "Priya Patel");

    let wtxn = db.statement_write_txn().unwrap();
    let err = subject_erase_phase1_live_store(&wtxn, db.aids(), keys.as_ref(), scope(), alice())
        .unwrap_err();
    assert!(
        matches!(err, Phase1Error::KeyStillLive),
        "a row must not be marked orphaned before the destruction that orphaned it: {err}",
    );
}

/// The space a test names by `label`, distinct for every label.
fn labelled(label: &str) -> brain_metadata::RowScope {
    let mut id = [0u8; 16];
    for (slot, byte) in id.iter_mut().zip(label.bytes()) {
        *slot = byte;
    }
    brain_metadata::RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), id)
}
