//! Legal holds, erasure phase 1, and the receipt that states the boundary.
//!
//! - an erasure for a subject under a legal hold is refused, and nothing is partially applied: no destruction is recorded, no key dies, and no row changes;
//! - a space-wide hold refuses every subject in the space;
//! - the refusal names the hold, its scope, and who set it, so a human sees both obligations;
//! - a released hold no longer refuses;
//! - the resume path consults no hold, so a hold placed mid-erasure is too late once destruction is recorded;
//! - phase 1 unnames a subject's memory rows and leaves another subject's alone;
//! - an unnamed row's payload refuses rather than reading as absent;
//! - a payload write to an unnamed row refuses rather than storing the space-key form;
//! - the guard is one-directional, so reassignment may still re-key a row that names a subject;
//! - the unname is idempotent, so a resumed run is safe;
//! - a receipt drafted from a real phase 1 carries its counts and the limit, with the limit asserted as explicitly as the guarantee.

use std::collections::BTreeMap;
use std::fs;
use std::sync::Arc;

use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier, VECTOR_DIM};
use brain_crypto::{
    generate_kek, KeyRing, Keystore, KeystoreError, LogSigner, LogVerifier, MemoryReplica,
};
use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::erasure_receipt::{
    ErasureCounts, ReceiptDraft, ReceiptKind, ReceiptLog, ReceiptSigner, ReceiptSubject,
    ERASURE_RECEIPTS_FILE, NOT_REACHED,
};
use brain_metadata::frames::reclaim::{
    reclaim_memory_frames_tracked, FrameRefusalReason, SweepContinuation, TrackedProgress,
    TrackedReclaim,
};
use brain_metadata::legal_hold::{legal_hold_release, legal_hold_set, HoldScope};
use brain_metadata::tables::entity_mention::SubjectDataKeys;
use brain_metadata::tables::entity_mention::SubjectId;
use brain_metadata::tables::memory::{
    memory_scope_index_put, MemoryMetadata, MemorySubject, MEMORIES_TABLE,
};
use brain_metadata::tables::memory_payload::{self, keying_of_row_in_write, TextReader};
use brain_metadata::tables::text::TEXTS_TABLE;
use brain_metadata::tables::vector_pointer::{read_watch, PlacementReader, ReclaimWatchState};
use brain_metadata::{
    entity_resolve_or_create, memory_vector_pointer_get, memory_vector_pointer_put,
    subject_erase_phase1, subject_erase_phase1_live_store, FrameCrypto, InMemorySpaceKeys,
    MemoryPayload, MemoryPayloadError, MentionWrite, MetadataDb, Phase1Error, RowScope,
    SealedUnder, SubjectKeyState, VectorPointer,
};
use brain_storage::frames::pipeline::{FrameBinding, FrameSealer};
use brain_storage::frames::segment::{read_tip, write_tip, VectorSegment};
use brain_storage::frames::writer::FrameKey;
use brain_storage::frames::{encode_body, Tip};
use brain_storage::layout::SpacePaths;
use brain_storage::NamespaceUuid;
use redb::ReadableTable;

const NS: &str = "acme";
const SPACE: &str = "prod";
const AT_MS: u64 = 1_700_000_000_000;
const NOW: u64 = 1_700_000_000_000_000_000;
const SECRET_TEXT: &str = "alice banked at northgate credit union until march";

type Keys = KeystoreEntityKeys<Arc<MemoryReplica>>;

/// Artifacts sealed beside [`SECRET_TEXT`]: an empty keyword list and an
/// empty graph.
fn secret_bundle() -> brain_metadata::ArtifactBundle {
    brain_metadata::ArtifactBundle::of_outputs(
        brain_protocol::envelope::response::EncodeStageArtifact {
            graph: Some(Default::default()),
            ..Default::default()
        },
    )
}

fn alice() -> SubjectId {
    SubjectId::from_bytes([1; 16])
}
fn bob() -> SubjectId {
    SubjectId::from_bytes([2; 16])
}
fn space() -> SpaceId {
    SpaceId::from([0xAB; 16])
}
fn scope() -> RowScope {
    RowScope::new(NamespaceId::SYSTEM, space())
}

struct Deployment {
    dir: tempfile::TempDir,
    signer: LogSigner,
    replica: Arc<MemoryReplica>,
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
    fn open_keystore(&self, space: &str) -> Result<Keystore<Arc<MemoryReplica>>, KeystoreError> {
        Keystore::open(
            &self.dir.path().join(format!("keystore-{space}")),
            Arc::clone(&self.replica),
            LogVerifier::from_bytes(self.signer.verifier().as_bytes()).unwrap(),
        )
    }
    fn keyed(&self, space: &str, subjects: &[SubjectId]) -> Arc<Keys> {
        let keys = Arc::new(KeystoreEntityKeys::for_space(
            self.open_keystore(space).unwrap(),
            self.ring(),
            labelled(space),
        ));
        keys.mint_space_key().unwrap();
        keys.mint_space_payload_key().unwrap();
        for subject in subjects {
            keys.mint_subject(*subject).unwrap();
        }
        keys
    }
}

fn store(keys: &Arc<Keys>) -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = brain_metadata::test_support::open_fixture_store(
        dir.path().join("meta.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    )
    .with_entity_keys(keys.clone())
    .with_space_keys(Arc::new(InMemorySpaceKeys::new()));
    (dir, db)
}

fn row(id: MemoryId, subject: Option<SubjectId>, at_space: SpaceId) -> MemoryMetadata {
    MemoryMetadata::new_active(
        id,
        NamespaceId::SYSTEM,
        at_space,
        SessionId::from(7),
        id.slot(),
        id.version(),
        subject.map(|s| MemorySubject::new(s).expect("not the knowledge base")),
        TrustTier::Observed,
        MemoryKind::Episodic,
        [0u8; 16],
        0.5,
        SECRET_TEXT.len() as u32,
        1_000,
    )
}

/// One memory, written the way the write path writes it: the row first —
/// it is the only thing that names the subject the payloads seal under —
/// then the membership index entry, then both payloads sealed against the
/// row. The index entry is not decoration: phase 1's unname sweep ranges it.
fn write_memory(db: &MetadataDb, id: MemoryId, subject: Option<SubjectId>) {
    let keys = db.subject_keys(scope());
    let keys = keys
        .as_deref()
        .map(|keys| keys as &dyn brain_metadata::SubjectDataKeys);
    let wtxn = db.write_txn().unwrap();
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
        t.insert(&id.to_be_bytes(), row(id, subject, space()))
            .unwrap();
    }
    memory_scope_index_put(
        &wtxn,
        NamespaceId::SYSTEM.raw(),
        space().into(),
        id.to_be_bytes(),
    )
    .unwrap();
    let keying = keying_of_row_in_write(&wtxn, id).unwrap();
    memory_payload::put_text_keyed(&wtxn, keys, &keying, id, SECRET_TEXT.as_bytes()).unwrap();
    memory_payload::put_artifacts_keyed(&wtxn, keys, &keying, id, secret_bundle()).unwrap();
    wtxn.commit().unwrap();
}

fn read_text(db: &MetadataDb, id: MemoryId) -> Result<Option<String>, MemoryPayloadError> {
    let rtxn = db.read_txn().unwrap();
    TextReader::open(
        &rtxn,
        db.subject_keys(scope()).as_deref().map(|keys| keys as _),
        scope(),
    )
    .unwrap()
    .get_string(id)
}

fn stored_text(db: &MetadataDb, id: MemoryId) -> MemoryPayload {
    let rtxn = db.read_txn().unwrap();
    rtxn.open_table(TEXTS_TABLE)
        .unwrap()
        .get(&id.to_be_bytes())
        .unwrap()
        .expect("a payload row")
        .value()
}

/// The memory row as stored, with no key in the picture.
fn stored_row(db: &MetadataDb, id: MemoryId) -> MemoryMetadata {
    let rtxn = db.read_txn().unwrap();
    rtxn.open_table(MEMORIES_TABLE)
        .unwrap()
        .get(&id.to_be_bytes())
        .unwrap()
        .expect("a memory row")
        .value()
}

/// Place a hold and commit it.
fn hold(db: &MetadataDb, covers: HoldScope, set_by: &str, reason: &str) -> bool {
    let wtxn = db.write_txn().unwrap();
    let placed = legal_hold_set(
        &wtxn,
        NamespaceUuid::from_bytes([0x5A; 16]),
        scope(),
        covers,
        set_by,
        reason,
        AT_MS,
    )
    .unwrap();
    wtxn.commit().unwrap();
    placed
}

/// Release a hold and commit it.
fn release(db: &MetadataDb, covers: HoldScope) -> bool {
    let wtxn = db.write_txn().unwrap();
    let released = legal_hold_release(&wtxn, scope(), covers).unwrap();
    wtxn.commit().unwrap();
    released
}

/// One mention, so the entity half of phase 1 has something to do.
fn name_it(
    db: &MetadataDb,
    keys: &Arc<Keys>,
    subject: SubjectId,
    memory: u128,
    spelling: &str,
) -> brain_core::EntityId {
    let wtxn = db.write_txn().unwrap();
    let id = entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope(),
        brain_core::EntityId::new(),
        brain_core::EntityType::PERSON_ID,
        &MentionWrite::named(
            subject,
            SessionId::NONE,
            MemoryId::from_raw(memory),
            NOW,
            spelling,
        ),
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

/// A signer whose signature is a digest of the preimage. Enough to prove the
/// receipt binds what it says it binds; it proves nothing about Ed25519.
struct DigestSigner([u8; 32]);
impl ReceiptSigner for DigestSigner {
    fn verifier(&self) -> [u8; 32] {
        self.0
    }
    fn sign_receipt(&self, preimage: &[u8]) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[..32].copy_from_slice(blake3::hash(preimage).as_bytes());
        out
    }
}

#[test]
fn an_erasure_for_a_subject_under_legal_hold_is_refused_and_nothing_is_applied() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    let alice_memory = MemoryId::from_raw(1);
    name_it(&db, &keys, alice(), 1, "Alice");
    write_memory(&db, alice_memory, Some(alice()));
    let before = d.replica.len();
    hold(&db, HoldScope::Subject(alice()), "ops", "case");
    let result = subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS);
    assert!(
        matches!(result, Err(Phase1Error::LegalHold(_))),
        "a held subject's erasure is refused before any erasure work"
    );
    assert_eq!(
        keys.subject_key_state(alice()),
        SubjectKeyState::Live,
        "a legal hold leaves the subject data key live"
    );
    assert_eq!(
        d.replica.len(),
        before,
        "a refused hold gate appends no destruction record"
    );
    assert_eq!(
        read_text(&db, alice_memory).unwrap().as_deref(),
        Some(SECRET_TEXT),
        "a refused erasure leaves the memory payload readable"
    );
    assert_eq!(
        stored_row(&db, alice_memory).subject_bytes,
        Some(alice().to_bytes()),
        "a refused erasure leaves the subject column unchanged"
    );
}

#[test]
fn a_space_wide_hold_refuses_an_erasure_for_every_subject_in_the_space() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    hold(&db, HoldScope::Space, "ops", "case");
    assert!(
        matches!(
            subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS),
            Err(Phase1Error::LegalHold(_))
        ),
        "a space-wide hold refuses Alice's erasure"
    );
    assert!(
        matches!(
            subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), bob(), AT_MS),
            Err(Phase1Error::LegalHold(_))
        ),
        "a space-wide hold refuses Bob's erasure"
    );
    assert_eq!(
        keys.subject_key_state(alice()),
        SubjectKeyState::Live,
        "a space hold leaves Alice's key live"
    );
    assert_eq!(
        keys.subject_key_state(bob()),
        SubjectKeyState::Live,
        "a space hold leaves Bob's key live"
    );
}

#[test]
fn the_hold_refusal_names_the_hold_its_scope_and_who_set_it() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    hold(
        &db,
        HoldScope::Subject(alice()),
        "ops@example",
        "litigation hold 2026-114",
    );
    let err = subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("ops@example"),
        "the hold refusal names who set the obligation"
    );
    assert!(
        err.contains("litigation hold 2026-114"),
        "the hold refusal names the reason obligation"
    );
    assert!(
        err.contains(&"ab".repeat(16)),
        "the hold refusal names the held space in lowercase hex"
    );
}

#[test]
fn a_released_hold_no_longer_refuses_the_erasure() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    hold(&db, HoldScope::Subject(alice()), "ops", "case");
    assert!(
        matches!(
            subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS),
            Err(Phase1Error::LegalHold(_))
        ),
        "the active hold refuses the erasure"
    );
    assert!(
        release(&db, HoldScope::Subject(alice())),
        "releasing an active hold reports that it existed"
    );
    assert!(
        subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS).is_ok(),
        "a released hold no longer refuses the erasure"
    );
    assert_eq!(
        keys.subject_key_state(alice()),
        SubjectKeyState::Erased,
        "the released hold permits destruction of the subject key"
    );
}

#[test]
fn the_resume_path_consults_no_hold_because_a_hold_after_the_record_is_too_late() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    name_it(&db, &keys, alice(), 1, "Alice");
    write_memory(&db, MemoryId::from_raw(1), Some(alice()));
    subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS).unwrap();
    hold(&db, HoldScope::Subject(alice()), "ops", "late");
    let wtxn = db.statement_write_txn().unwrap();
    // The key is already destroyed and the destruction is already replicated, so there is nothing left for the hold to preserve; refusing here would strand the membership residue and the un-orphaned entity rows in a store §9a says to sweep, which serves neither obligation.
    assert!(
        subject_erase_phase1_live_store(&wtxn, db.aids(), keys.as_ref(), scope(), alice()).is_ok(),
        "the resume path finishes recorded destruction without consulting a later hold"
    );
}

#[test]
fn phase_1_unnames_a_subjects_memory_rows_and_leaves_another_subjects_alone() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    name_it(&db, &keys, alice(), 1, "Alice");
    name_it(&db, &keys, alice(), 2, "Alice");
    name_it(&db, &keys, bob(), 3, "Bob");
    write_memory(&db, MemoryId::from_raw(1), Some(alice()));
    write_memory(&db, MemoryId::from_raw(2), Some(alice()));
    write_memory(&db, MemoryId::from_raw(3), Some(bob()));
    let report =
        subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS).unwrap();
    assert_eq!(
        stored_row(&db, MemoryId::from_raw(1)).subject_bytes,
        None,
        "phase 1 removes Alice's first memory subject name"
    );
    assert_eq!(
        stored_row(&db, MemoryId::from_raw(1)).content_hash,
        None,
        "phase 1 removes Alice's first content-hash back-reference"
    );
    assert_eq!(
        stored_row(&db, MemoryId::from_raw(2)).subject_bytes,
        None,
        "phase 1 removes Alice's second memory subject name"
    );
    assert_eq!(
        stored_row(&db, MemoryId::from_raw(2)).content_hash,
        None,
        "phase 1 removes Alice's second content-hash back-reference"
    );
    assert_eq!(
        stored_row(&db, MemoryId::from_raw(3)).subject_bytes,
        Some(bob().to_bytes()),
        "phase 1 leaves Bob's memory subject name alone"
    );
    assert_eq!(
        report.live_store.memories_unnamed, 2,
        "the membership-index sweep reports the two memories it unnamed"
    );
}

#[test]
fn subject_unname_invalidates_an_in_flight_frame_reclaim_sweep() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice(), bob()]);
    let (dir, db) = store(&keys);
    let paths = SpacePaths::at(dir.path(), space());
    let survivor = MemoryId::from_raw(1);
    let affected = MemoryId::from_raw(2);
    let mut tip = read_tip(&paths).unwrap();
    let mut segment = VectorSegment::open(&paths, space(), tip.sequence).unwrap();
    let crypto = FrameCrypto::new(scope(), keys.as_ref());
    for (id, subject) in [(survivor, bob()), (affected, alice())] {
        write_memory(&db, id, Some(subject));
        let body = encode_body(&[(id.raw(), [1.0; VECTOR_DIM])]).unwrap();
        let (nonce, sealed) = crypto
            .seal(
                FrameKey {
                    space: space(),
                    subject: Some(subject),
                },
                FrameBinding {
                    segment: tip.sequence,
                    frame_index: tip.frames,
                    class: "memory_embedding",
                },
                &body,
            )
            .unwrap();
        let offset = segment.append_sealed(&nonce, &sealed).unwrap();
        let pointer = VectorPointer::new(tip.sequence, offset, 0, SealedUnder::Subject).unwrap();
        let wtxn = db.write_txn().unwrap();
        memory_vector_pointer_put(&wtxn, id, pointer).unwrap();
        wtxn.commit().unwrap();
        tip = Tip {
            frames: tip.frames + 1,
            rows: tip.rows + 1,
            ..tip
        };
    }
    drop(segment);
    write_tip(&paths, tip).unwrap();

    let TrackedReclaim::Ran {
        report,
        snapshot: Some(snapshot),
        ..
    } = reclaim_memory_frames_tracked(&db, scope(), &paths, keys.as_ref(), 1, None).unwrap()
    else {
        panic!("the first batch must arm a watch");
    };
    assert_eq!(report.frames_examined, 1);
    assert!(report.refused_frame.is_none());
    assert!(!report.space_complete);
    let cursor = report.next_batch.expect("the second frame awaits coverage");
    let watch = || {
        read_watch(&db.read_txn().unwrap(), scope())
            .unwrap()
            .unwrap()
    };
    let original_watch = watch();
    assert_eq!(original_watch.state(), ReclaimWatchState::Unchanged);
    let original_row = stored_row(&db, affected);
    assert_eq!(original_row.subject_bytes, Some(alice().to_bytes()));
    let pointer_of = |id| memory_vector_pointer_get(&db.read_txn().unwrap(), id).unwrap();
    let affected_pointer = pointer_of(affected).unwrap();
    let survivor_pointer = pointer_of(survivor).unwrap();
    assert!(survivor_pointer.segment > affected_pointer.segment);
    let active_tip = read_tip(&paths).unwrap();
    let assert_placement_and_tip = || {
        let rtxn = db.read_txn().unwrap();
        let placements = PlacementReader::open(&rtxn, scope()).unwrap();
        for (id, pointer) in [(survivor, survivor_pointer), (affected, affected_pointer)] {
            assert_eq!(memory_vector_pointer_get(&rtxn, id).unwrap(), Some(pointer));
            let (indexed, overflow) = placements
                .frame_rows(
                    pointer.segment,
                    pointer.frame_offset,
                    pointer.frame_offset + 1,
                )
                .unwrap();
            assert!(overflow.is_none());
            assert_eq!(indexed.len(), 1);
            assert_eq!(indexed[0].0.memory_id(), id);
            assert_eq!(indexed[0].1, pointer);
        }
        assert_eq!(read_tip(&paths).unwrap(), active_tip);
    };
    assert_placement_and_tip();

    keys.destroy_subject(&d.signer, alice(), AT_MS).unwrap();
    let wtxn = db.statement_write_txn().unwrap();
    let aborted =
        subject_erase_phase1_live_store(&wtxn, db.aids(), keys.as_ref(), scope(), alice()).unwrap();
    assert_eq!(aborted.memories_unnamed, 1);
    wtxn.abort().unwrap();
    assert_eq!(stored_row(&db, affected), original_row);
    assert_eq!(watch(), original_watch);
    assert_placement_and_tip();

    let wtxn = db.statement_write_txn().unwrap();
    let committed =
        subject_erase_phase1_live_store(&wtxn, db.aids(), keys.as_ref(), scope(), alice()).unwrap();
    assert_eq!(committed.memories_unnamed, 1);
    wtxn.commit().unwrap();
    assert_eq!(stored_row(&db, affected).subject_bytes, None);
    assert_eq!(watch().state(), ReclaimWatchState::Invalidated);
    assert_placement_and_tip();

    let vector_files = || {
        fs::read_dir(paths.vectors())
            .unwrap()
            .map(|entry| {
                let entry = entry.unwrap();
                (entry.file_name(), fs::read(entry.path()).unwrap())
            })
            .collect::<BTreeMap<_, _>>()
    };
    let before_resume = vector_files();
    let TrackedReclaim::Ran {
        report,
        snapshot: None,
        continuation: SweepContinuation::Restarted,
    } = reclaim_memory_frames_tracked(
        &db,
        scope(),
        &paths,
        keys.as_ref(),
        8,
        Some(TrackedProgress::InFlight {
            snapshot: &snapshot,
            cursor: &cursor,
        }),
    )
    .unwrap()
    else {
        panic!("the invalidated sweep must restart and refuse certification");
    };
    assert!(report.restart_required);
    assert!(!report.space_complete);
    assert_eq!(report.frames_examined, 0);
    assert_eq!(report.frames_rewritten, 0);
    let refusal = report.refused_frame.expect("the unnamed frame must refuse");
    assert!(matches!(
        refusal.reason(),
        FrameRefusalReason::PointerSealingIdentity
    ));
    assert_eq!(refusal.segment, affected_pointer.segment);
    assert_eq!(refusal.frame_offset, affected_pointer.frame_offset);
    assert_eq!(vector_files(), before_resume);
    assert_placement_and_tip();
}

#[test]
fn an_unnamed_rows_payload_refuses_rather_than_reading_as_absent() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    write_memory(&db, MemoryId::from_raw(1), Some(alice()));
    subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS).unwrap();
    assert!(
        matches!(
            stored_text(&db, MemoryId::from_raw(1)),
            MemoryPayload::Subject(_)
        ),
        "phase 1 keeps the subject ciphertext so the unnamed-row refusal remains possible"
    );
    assert_eq!(
        read_text(&db, MemoryId::from_raw(1)),
        Err(MemoryPayloadError::SubjectUnnamed),
        "an unnamed row refuses rather than returning Ok(None), because §9a requires a refusal"
    );
}

#[test]
fn a_payload_write_to_an_unnamed_row_refuses_rather_than_storing_the_space_key_form() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(1);
    write_memory(&db, id, Some(alice()));
    subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS).unwrap();
    let before = stored_text(&db, id);
    let wtxn = db.write_txn().unwrap();
    let result = memory_payload::put_text_self_scoped(
        &wtxn,
        db.subject_keys(scope()).as_deref().map(|keys| keys as _),
        id,
        b"rewritten",
    );
    assert_eq!(
        result,
        Err(MemoryPayloadError::SubjectUnnamed),
        "a write to an unnamed subject-sealed row refuses the unsafe re-key"
    );
    drop(wtxn);
    assert_eq!(
        stored_text(&db, id),
        before,
        "rolling back the refused write leaves the dead ciphertext unchanged"
    );
    assert!(
        matches!(before, MemoryPayload::Subject(_)),
        "the erased row still holds subject-keyed ciphertext"
    );
    assert!(
        !matches!(before, MemoryPayload::Space(_)),
        "the refused write did not replace it with an unreachable space-keyed ciphertext"
    );
}

#[test]
fn the_guard_is_one_directional_so_a_reassignment_may_still_re_key_its_row() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[bob()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(1);
    write_memory(&db, id, None);
    let wtxn = db.write_txn().unwrap();
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
        let mut metadata = t.get(&id.to_be_bytes()).unwrap().unwrap().value();
        metadata.subject_bytes = Some(bob().to_bytes());
        t.insert(&id.to_be_bytes(), metadata).unwrap();
    }
    // §3c's reassignment puts the payload under the destination subject's key in the same transaction as the column write; a symmetric guard would refuse this legal transition.
    assert!(
        memory_payload::put_text_self_scoped(
            &wtxn,
            db.subject_keys(scope()).as_deref().map(|keys| keys as _),
            id,
            b"reassigned"
        )
        .is_ok(),
        "reassignment from a space-sealed row to a named subject is allowed"
    );
    wtxn.commit().unwrap();
    assert!(
        matches!(stored_text(&db, id), MemoryPayload::Subject(_)),
        "the reassignment stores the payload under the destination subject key"
    );
}

#[test]
fn the_unname_is_idempotent_so_a_resumed_run_is_safe() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(1);
    name_it(&db, &keys, alice(), 1, "Alice");
    write_memory(&db, id, Some(alice()));
    let first =
        subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS).unwrap();
    let after = stored_row(&db, id);
    assert_eq!(
        first.live_store.memories_unnamed, 1,
        "the first pass reports the one memory it unnamed"
    );
    let wtxn = db.statement_write_txn().unwrap();
    let second =
        subject_erase_phase1_live_store(&wtxn, db.aids(), keys.as_ref(), scope(), alice()).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(
        second.memories_unnamed, 0,
        "the resumed pass reports no new unname because the membership row is already unnamed"
    );
    assert_eq!(
        stored_row(&db, id),
        after,
        "an idempotent resumed pass leaves the entire memory metadata byte-equivalent"
    );
}

#[test]
fn a_receipt_drafted_from_a_real_phase_1_carries_its_counts_and_the_limit() {
    let d = Deployment::new();
    let keys = d.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    name_it(&db, &keys, alice(), 1, "Alice");
    write_memory(&db, MemoryId::from_raw(1), Some(alice()));
    let report =
        subject_erase_phase1(&db, keys.as_ref(), &d.signer, scope(), alice(), AT_MS).unwrap();
    let receipt_dir = tempfile::tempdir().unwrap();
    let log = ReceiptLog::open(receipt_dir.path().join(ERASURE_RECEIPTS_FILE)).unwrap();
    let signer = DigestSigner([9; 32]);
    let draft = ReceiptDraft {
        kind: ReceiptKind::Phase1,
        namespace: NS.into(),
        subjects: vec![ReceiptSubject::new(space().into(), alice().to_bytes())],
        destroyed_key_ids: report
            .destruction
            .key_ids()
            .into_iter()
            .map(|id| *id.as_bytes())
            .collect(),
        destruction_seqs: vec![],
        counts: ErasureCounts {
            keys_destroyed: report.destruction.keys_destroyed() as u64,
            memory_rows_unnamed: report.live_store.memories_unnamed as u64,
            mentions_removed: report.live_store.entity.mentions_removed as u64,
            ..ErasureCounts::default()
        },
        issued_at_unix_ms: AT_MS,
        phase2_deadline_unix_ms: AT_MS + 86_400_000,
        endpoints: vec![],
        endpoints_stated: false,
    };
    let receipt = log.append(draft, &signer).unwrap().receipt;
    assert_eq!(
        receipt.counts.memory_rows_unnamed, 1,
        "the receipt carries the real phase 1 memory-unname mechanism count"
    );
    assert!(
        receipt.counts.keys_destroyed != 0,
        "the receipt carries non-zero destruction keys from the real phase 1"
    );
    assert_eq!(
        receipt.not_reached_count,
        NOT_REACHED.len() as u32,
        "the receipt carries the complete not-reached register count"
    );
    let rendered = receipt.render();
    assert!(
        rendered.contains("the WAL record's plaintext pinned context"),
        "the receipt names a plaintext class phase 1 did not reach"
    );
    assert!(
        !rendered.contains("the LLM cache"),
        "a cached response is sealed under the subject's key, so it is no longer a class the \
         receipt discloses as unreached"
    );
    assert!(
        rendered.contains("a legal hold record naming a namespace, a space and a subject"),
        "the receipt names the legal-hold class phase 1 did not reach"
    );
    assert!(
        rendered.contains("not stated"),
        "the receipt distinguishes endpoints not stated from no endpoint copy"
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
