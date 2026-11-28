//! The two WAL record kinds that carry a memory's content and were still
//! plaintext: `CONSOLIDATE`'s summary text and embedding, and
//! `MIGRATE_EMBEDDING`'s new vector.
//!
//! The log is the one artifact above the subject key, so a plaintext payload
//! there outlives the destruction of the key every other copy is protected by.
//! `ENCODE` was sealed at the producer in an earlier slice; these two carried
//! the same content in the same log under no key at all. This file asserts the
//! **mechanism**, not the absence of a string: that the plaintext never enters
//! the encoded record, that replay copies the ciphertext rather than re-sealing
//! it, and that the key a payload opens under is the one the record names.
//!
//! ## What is pinned as an intended absence, and why
//!
//! A third class travels in the same log and is **not** sealed here: the body
//! of every phase-body record — entity spellings, canonical names, statement
//! bodies. Two reasons, and they are different reasons:
//!
//! - **Statement bodies.** §9a's own test is that sealing one copy of a class
//!   while another copy sits in the clear in the same file in the same snapshot
//!   is cosmetic — it is the argument that made memory text and its analyzed
//!   term list land together or not at all. A statement's object value is
//!   plaintext in `rows.redb`, inside **I2**'s snapshot set, and §9a's own list
//!   records it as not sealed. So sealing the WAL copy alone would buy nothing
//!   the row copy gives away, and the row store is the half that has to move
//!   first.
//! - **Entity spellings.** The row copy here *is* sealed, so the WAL copy is a
//!   real hole and closing it is not cosmetic. But it inverts the pattern the
//!   other two follow: replay does not copy a spelling, it **consumes** one —
//!   it opens the WAL blob to re-seal the mention under the mention row's own
//!   binding. That needs a key on the replay path for a class the copy pattern
//!   needs none for, and it changes what a boot reconstructs for an erased
//!   subject, from "a row without its bundle" to "an entity create without its
//!   mention". That is a design decision about reconstruction, not a mechanical
//!   seal, and it is scoped out of this slice rather than half-landed.
//!
//! The pinning tests at the bottom assert today's shape so that the next
//! reader of either class has to come back through these reasons.

use std::path::PathBuf;
use std::sync::Arc;

use brain_core::{MemoryId, NamespaceId, SpaceId, TrustTier};
use brain_metadata::recovery::memory::{seal_consolidate_payloads, seal_migrate_vector};
use brain_metadata::registry::keys::InMemorySpaceKeys;
use brain_metadata::tables::entity_mention::{
    fixture_entity_keys, SubjectDataKeys, FIXTURE_SUBJECT,
};
use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
use brain_metadata::tables::memory_vector::MEMORY_VECTORS_TABLE;
use brain_metadata::tables::text::TEXTS_TABLE;
use brain_metadata::{
    MemoryPayload, MemoryPayloadError, MetadataDb, RowScope, TextReader, VectorReader,
};
use brain_storage::recovery::MetadataSink;
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::payload::{
    ConsolidatePayload, EncodePayload, MigrateEmbeddingPayload, PhaseBodyRecord, WalPayload,
};

const NAMESPACE: u32 = 77;
const SPACE: [u8; 16] = [0x7E; 16];
const TS: u64 = 1_700_000_000_000_000_000;
const SUMMARY: &str = "Across March the deploy command moved twice and settled on just ship.";
const ENCODED_TEXT: &str = "Priya moved the deploy command in March.";

fn scope() -> RowScope {
    RowScope::from_bytes(NAMESPACE, SPACE)
}

fn memory_id(slot: u64) -> MemoryId {
    MemoryId::pack(NAMESPACE, slot, 1)
}

/// Distinct per element, so a reader cannot pass by reading zeros.
fn summary_vector() -> Vec<f32> {
    (0..brain_core::VECTOR_DIM)
        .map(|i| (i % 23) as f32 / 23.0)
        .collect()
}

/// A second, different vector, so a migration that silently left the old one
/// in place fails rather than passing.
fn migrated_vector() -> Vec<f32> {
    (0..brain_core::VECTOR_DIM)
        .map(|i| (i % 11) as f32 / -11.0)
        .collect()
}

fn db_path(dir: &tempfile::TempDir) -> PathBuf {
    dir.path().join("metadata.redb")
}

/// A store whose key source holds [`FIXTURE_SUBJECT`]'s data key and the
/// space-level payload key.
fn store(dir: &tempfile::TempDir) -> MetadataDb {
    MetadataDb::open(db_path(dir))
        .expect("open")
        .with_entity_keys(Arc::new(fixture_entity_keys()))
        .with_space_keys(Arc::new(InMemorySpaceKeys::new()))
}

/// The same store, with [`FIXTURE_SUBJECT`]'s key **destroyed** — erasure
/// phase 1 as this layer observes it. The space-level payload key stands, so a
/// refusal here is the subject's key being gone and not the space's.
fn store_after_erasure(dir: &tempfile::TempDir) -> MetadataDb {
    let mut keys = fixture_entity_keys();
    keys.destroy_subject(FIXTURE_SUBJECT);
    MetadataDb::open(db_path(dir))
        .expect("open")
        .with_entity_keys(Arc::new(keys))
        .with_space_keys(Arc::new(InMemorySpaceKeys::new()))
}

fn row(db: &MetadataDb, id: MemoryId) -> Option<MemoryMetadata> {
    let rtxn = db.read_txn().expect("read txn");
    let t = rtxn.open_table(MEMORIES_TABLE).expect("memories");
    t.get(&id.to_be_bytes()).expect("get").map(|g| g.value())
}

fn stored_text(db: &MetadataDb, id: MemoryId) -> Option<MemoryPayload> {
    let rtxn = db.read_txn().expect("read txn");
    let t = rtxn.open_table(TEXTS_TABLE).expect("texts");
    t.get(&id.to_be_bytes()).expect("get").map(|g| g.value())
}

fn stored_vector(db: &MetadataDb, id: MemoryId) -> Option<MemoryPayload> {
    let rtxn = db.read_txn().expect("read txn");
    let t = rtxn.open_table(MEMORY_VECTORS_TABLE).expect("vectors");
    t.get(&id.to_be_bytes()).expect("get").map(|g| g.value())
}

fn open_text(db: &MetadataDb, id: MemoryId) -> Result<Option<Vec<u8>>, MemoryPayloadError> {
    let rtxn = db.read_txn().expect("read txn");
    let Some(row) = row(db, id) else {
        return Ok(None);
    };
    TextReader::open(&rtxn, db.subject_keys(), scope())?
        .get_of_row(&row)
        .map(|found| found.map(|b| b.to_vec()))
}

fn open_vector(db: &MetadataDb, id: MemoryId) -> Result<Option<Vec<f32>>, MemoryPayloadError> {
    let rtxn = db.read_txn().expect("read txn");
    let Some(row) = row(db, id) else {
        return Ok(None);
    };
    VectorReader::open(&rtxn, db.subject_keys(), scope())?
        .get_of_row(&row)
        .map(|found| {
            found.map(|bytes| {
                bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|c| f32::from_le_bytes(*c))
                    .collect()
            })
        })
}

/// Every record in this file goes through the codec, because the codec is
/// where a field that does not travel is lost. A test that handed the sink a
/// payload it built in memory would pass over a record the log cannot carry.
fn through_the_wal(payload: WalPayload) -> WalPayload {
    let kind = payload.kind();
    let bytes = payload.encode_to_bytes();
    let decoded = WalPayload::decode(kind, &bytes).expect("the record decodes");
    assert_eq!(decoded, payload, "the codec round-trips every field");
    decoded
}

/// One sealed CONSOLIDATE record for `id`, carrying [`SUMMARY`] and
/// [`summary_vector`] under the **space-level payload key** — a summary names
/// no contributing end user, so there is no subject key to seal under.
fn consolidate_record(id: MemoryId) -> WalPayload {
    let keys = fixture_entity_keys();
    let sealed = seal_consolidate_payloads(
        Some(&keys as &dyn SubjectDataKeys),
        scope(),
        id,
        SUMMARY,
        &summary_vector(),
    )
    .expect("the fixture key source holds the space-level payload key");
    WalPayload::Consolidate(ConsolidatePayload {
        new_memory_id: id,
        namespace_id: NamespaceId::from(NAMESPACE),
        space_id: SpaceId::from(SPACE),
        source_memory_ids: vec![memory_id(1), memory_id(2)],
        sealed_text: sealed.sealed_text,
        text_len: sealed.text_len,
        sealed_vector: sealed.sealed_vector,
        vector_dims: sealed.vector_dims,
        embedding_model_fp: [0xCC; 16],
        tier: TrustTier::Observed as u8,
    })
}

/// One sealed ENCODE record, so a MIGRATE_EMBEDDING has a row to re-embed.
fn encode_record(id: MemoryId, subject: Option<[u8; 16]>) -> WalPayload {
    let keys = fixture_entity_keys();
    let named = subject.map(|b| {
        MemorySubject::new(brain_metadata::tables::entity_mention::SubjectId::from_bytes(b))
            .expect("not the knowledge base")
    });
    let sealed = brain_metadata::recovery::memory::seal_encode_payloads(
        Some(&keys as &dyn SubjectDataKeys),
        scope(),
        id,
        named,
        ENCODED_TEXT,
        &summary_vector(),
    )
    .expect("the fixture key source holds this subject and the space key");
    WalPayload::Encode(EncodePayload {
        memory_id: id,
        request_id: brain_core::RequestId::from([0x21; 16]),
        space_id: SpaceId::from(SPACE),
        namespace_id: NamespaceId::from(NAMESPACE),
        session_id: brain_core::SessionId(9),
        kind: brain_core::MemoryKind::Episodic,
        salience_initial: 0.5,
        embedding_model_fp: [0xAA; 16],
        sealed_text: sealed.sealed_text,
        text_len: sealed.text_len,
        sealed_vector: sealed.sealed_vector,
        vector_dims: sealed.vector_dims,
        edges: Vec::new(),
        request_hash: [0x21; 32],
        response_payload: Vec::new(),
        deduplicate: false,
        content_hash: None,
        occurred_at_unix_nanos: None,
        created_at_unix_nanos: TS,
        subject,
        tier: TrustTier::Observed as u8,
    })
}

/// One sealed MIGRATE_EMBEDDING record for `id`, under the key `subject`
/// names.
fn migrate_record(id: MemoryId, subject: Option<[u8; 16]>) -> WalPayload {
    let keys = fixture_entity_keys();
    let named = subject.map(|b| {
        MemorySubject::new(brain_metadata::tables::entity_mention::SubjectId::from_bytes(b))
            .expect("not the knowledge base")
    });
    let sealed = seal_migrate_vector(
        Some(&keys as &dyn SubjectDataKeys),
        scope(),
        id,
        named,
        &migrated_vector(),
    )
    .expect("the fixture key source holds this subject and the space key");
    WalPayload::MigrateEmbedding(MigrateEmbeddingPayload {
        memory_id: id,
        namespace_id: NamespaceId::from(NAMESPACE),
        space_id: SpaceId::from(SPACE),
        subject,
        old_fingerprint: [0xAA; 16],
        new_fingerprint: [0xBB; 16],
        sealed_vector: sealed.sealed_vector,
        vector_dims: sealed.vector_dims,
    })
}

// ---------------------------------------------------------------------------
// CONSOLIDATE.
// ---------------------------------------------------------------------------

/// The summary's text and its embedding travel the log as ciphertext and come
/// back only under the space-level payload key.
///
/// Three halves of one mechanism, and all three are asserted: the plaintext is
/// not in the encoded record; the row store holds the `Space` variant, which is
/// the key the summary is actually under; and a reader holding that key gets
/// the exact bytes back, so the seal is a seal and not a discard.
#[test]
fn a_consolidated_memorys_text_and_vector_round_trip_the_wal_as_ciphertext_and_open_under_the_space_key(
) {
    let id = memory_id(100);
    let record = consolidate_record(id);

    let bytes = record.encode_to_bytes();
    assert!(
        !bytes
            .windows(SUMMARY.len())
            .any(|w| w == SUMMARY.as_bytes()),
        "a CONSOLIDATE record must carry no plaintext summary",
    );
    let plaintext_vector: Vec<u8> = summary_vector()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert!(
        !bytes
            .windows(plaintext_vector.len())
            .any(|w| w == plaintext_vector.as_slice()),
        "a CONSOLIDATE record must carry no plaintext embedding",
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let db = store(&dir);
    db.apply(1, TS, &through_the_wal(record))
        .expect("replaying a sealed CONSOLIDATE needs no key and must not fail");

    let row = row(&db, id).expect("replay rebuilds the summary's row");
    assert_eq!(
        row.namespace_id, NAMESPACE,
        "the summary is rebuilt under the record's own tenant, never SYSTEM",
    );
    assert_eq!(
        row.space_id_bytes, SPACE,
        "the space is in the binding, so the row has to carry the record's",
    );
    assert_eq!(
        row.subject(),
        None,
        "a summary names no contributing end user (§3c)",
    );
    assert_eq!(
        row.text_size,
        SUMMARY.len() as u32,
        "the plaintext length rides the record because replay cannot measure a ciphertext",
    );

    assert!(
        matches!(stored_text(&db, id), Some(MemoryPayload::Space(_))),
        "a summary's text is under the space-level payload key, not a subject's",
    );
    assert!(
        matches!(stored_vector(&db, id), Some(MemoryPayload::Space(_))),
        "and so is its embedding — one key for both, or the pair is pointless",
    );

    assert_eq!(
        open_text(&db, id)
            .expect("the space key is live")
            .as_deref(),
        Some(SUMMARY.as_bytes()),
        "the ciphertext replay copied in opens to the exact bytes the producer sealed",
    );
    assert_eq!(
        open_vector(&db, id).expect("the space key is live"),
        Some(summary_vector()),
        "and so does the embedding, element for element",
    );
}

/// The space purge is the only cover this class has, and a purge enumerates
/// through the space-membership index. A summary missing from it would be a row
/// whose one stated cover did not reach it.
#[test]
fn a_replayed_summary_is_recorded_as_held_by_its_space() {
    let id = memory_id(101);
    let dir = tempfile::tempdir().expect("tempdir");
    let db = store(&dir);
    db.apply(1, TS, &through_the_wal(consolidate_record(id)))
        .expect("apply");

    let rtxn = db.read_txn().expect("read txn");
    let t = rtxn
        .open_table(brain_metadata::tables::memory::MEMORIES_BY_SCOPE_TABLE)
        .expect("scope index");
    assert!(
        t.get(&(NAMESPACE, SPACE, id.to_be_bytes()))
            .expect("membership get")
            .is_some(),
        "the space must be recorded as holding the summary, or a purge does not reach it",
    );
}

// ---------------------------------------------------------------------------
// MIGRATE_EMBEDDING.
// ---------------------------------------------------------------------------

/// A re-embedded vector travels the log as ciphertext under the key the target
/// row named, and replay copies it into the embedding's durable home.
///
/// The old and new vectors are different, so a replay that stamped the
/// fingerprint and left the stored embedding alone fails here rather than
/// passing with a row that claims one model and holds another's vector.
#[test]
fn a_migrated_vector_round_trips_the_wal_as_ciphertext_and_opens_under_the_subjects_key() {
    let id = memory_id(200);
    let subject = FIXTURE_SUBJECT.to_bytes();

    let migrate = migrate_record(id, Some(subject));
    let bytes = migrate.encode_to_bytes();
    let plaintext_vector: Vec<u8> = migrated_vector()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert!(
        !bytes
            .windows(plaintext_vector.len())
            .any(|w| w == plaintext_vector.as_slice()),
        "a MIGRATE_EMBEDDING record must carry no plaintext embedding",
    );

    let dir = tempfile::tempdir().expect("tempdir");
    let db = store(&dir);
    db.apply(1, TS, &through_the_wal(encode_record(id, Some(subject))))
        .expect("the row the migration re-embeds");
    assert_eq!(
        open_vector(&db, id).expect("live key"),
        Some(summary_vector()),
        "the row starts out holding the vector the ENCODE sealed",
    );

    db.apply(2, TS + 1, &through_the_wal(migrate))
        .expect("apply");

    assert_eq!(
        row(&db, id).expect("row").embedding_model_fp,
        [0xBB; 16],
        "the new model fingerprint is stamped",
    );
    assert!(
        matches!(stored_vector(&db, id), Some(MemoryPayload::Subject(_))),
        "the migrated vector is under the row's subject key, so an erasure reaches it",
    );
    assert_eq!(
        open_vector(&db, id).expect("live key"),
        Some(migrated_vector()),
        "and it is the NEW vector — a skipped copy leaves the row claiming a model whose \
         vector it does not hold",
    );
}

/// A migration naming a memory another tenant owns reaches nothing, and the
/// boot completes. The write path answered that request as absent; replay
/// reproducing the refusal is a skip, not a failure.
#[test]
fn a_migration_naming_another_tenants_row_changes_nothing_and_recovery_completes() {
    let id = memory_id(201);
    let subject = FIXTURE_SUBJECT.to_bytes();
    let dir = tempfile::tempdir().expect("tempdir");
    let db = store(&dir);
    db.apply(1, TS, &through_the_wal(encode_record(id, Some(subject))))
        .expect("the owner's row");

    let WalPayload::MigrateEmbedding(mut p) = migrate_record(id, Some(subject)) else {
        panic!("migrate_record builds a MigrateEmbedding");
    };
    p.namespace_id = NamespaceId::from(NAMESPACE + 1);
    db.apply(2, TS + 1, &WalPayload::MigrateEmbedding(p))
        .expect("a cross-tenant migration is skipped, never a boot failure");

    assert_eq!(
        row(&db, id).expect("row").embedding_model_fp,
        [0xAA; 16],
        "the row stays exactly as its owner left it",
    );
    assert_eq!(
        open_vector(&db, id).expect("live key"),
        Some(summary_vector()),
        "and so does its embedding",
    );
}

// ---------------------------------------------------------------------------
// The erased subject. The regression that must not come back.
// ---------------------------------------------------------------------------

/// A record sealed under a subject whose key is gone still rebuilds its row,
/// and the payload refuses at the first READ rather than at the replay.
///
/// A previous slice nearly shipped the other version, where one erased subject
/// made a shard unbootable. The copy needs no key, so there is nothing for an
/// erasure to break on the replay path; the refusal belongs at the read, where
/// it is the guarantee holding.
#[test]
fn a_record_whose_subjects_key_is_destroyed_rebuilds_its_row_and_refuses_its_payload() {
    let id = memory_id(300);
    let subject = FIXTURE_SUBJECT.to_bytes();
    let encode = through_the_wal(encode_record(id, Some(subject)));
    let migrate = through_the_wal(migrate_record(id, Some(subject)));

    let dir = tempfile::tempdir().expect("tempdir");
    // The store's key source never held this subject's key: that is the state
    // erasure phase 1 leaves, and it must not change what replay can do.
    let erased = store_after_erasure(&dir);
    erased.apply(1, TS, &encode).expect("recovery completes");
    erased
        .apply(2, TS + 1, &migrate)
        .expect("recovery completes with the subject's key destroyed");

    let row = row(&erased, id).expect("the row is rebuilt, key or no key");
    assert_eq!(
        row.subject().map(|s| s.to_bytes()),
        Some(subject),
        "the row still states WHOSE content this was — the payload is unrecoverable and the \
         membership is not, and those are two different claims",
    );
    assert!(
        matches!(stored_vector(&erased, id), Some(MemoryPayload::Subject(_))),
        "the ciphertext is present under a destroyed key, which is what makes the refusal a \
         citation rather than an absence",
    );
    assert_eq!(
        open_text(&erased, id),
        Err(MemoryPayloadError::NoSubjectKey),
        "the read answers 'the key that opens this is gone', never 'there is no text here'",
    );
    assert_eq!(
        open_vector(&erased, id),
        Err(MemoryPayloadError::NoSubjectKey),
        "and the same for the embedding",
    );
}

/// Phase 1 also overwrites the row's plaintext subject column, so a record
/// sealed under a subject can arrive at a row that now names none. That pair is
/// the erasure's own residue, not corruption: the copy proceeds and the read
/// answers `SubjectUnnamed`.
///
/// This is the half that would abort a boot if the variant check read the
/// stored row instead of the record.
#[test]
fn a_migration_into_a_row_phase_one_unnamed_is_copied_and_refused_at_the_read() {
    let id = memory_id(301);
    let subject = FIXTURE_SUBJECT.to_bytes();
    let dir = tempfile::tempdir().expect("tempdir");
    let db = store(&dir);
    // The row names nobody — the state phase 1's column overwrite leaves.
    db.apply(1, TS, &through_the_wal(encode_record(id, None)))
        .expect("apply");
    // The record names the subject it was sealed under, because that is what
    // decided the key. The two disagree, and the disagreement is legitimate.
    db.apply(
        2,
        TS + 1,
        &through_the_wal(migrate_record(id, Some(subject))),
    )
    .expect("a subject-sealed payload on an unnamed row is residue, not corruption");

    assert!(
        matches!(stored_vector(&db, id), Some(MemoryPayload::Subject(_))),
        "the ciphertext is copied in rather than dropped",
    );
    assert_eq!(
        open_vector(&db, id),
        Err(MemoryPayloadError::SubjectUnnamed),
        "and the read names the residue, which is the guarantee holding",
    );
}

// ---------------------------------------------------------------------------
// Pinned absences. Each names the reason it is absent.
// ---------------------------------------------------------------------------

/// **Scoped out: statement bodies.** A statement's object value is plaintext in
/// `rows.redb`, inside **I2**'s snapshot set, and §9a's own list records it as
/// not sealed. Sealing the WAL copy alone would be the cosmetic move §9a
/// refused when it required memory text and its analyzed term list to land
/// together: the row copy gives away what the log copy would hide, in the same
/// file and the same snapshot. The row store moves first or neither moves.
///
/// The mechanism this pins is that the phase-body envelope seals nothing: the
/// body reaches the log as the producer's own bytes, verbatim.
#[test]
fn a_phase_body_reaches_the_wal_verbatim_because_no_seal_sits_between() {
    const BODY: &[u8] = b"a statement object value, in the clear, as the row store holds it";
    let record = PhaseBodyRecord::new(
        WalRecordKind::StatementCreate,
        SpaceId::from(SPACE),
        BODY.to_vec(),
    );
    assert_eq!(
        record.body, BODY,
        "the envelope transports a phase body unchanged; sealing it is a change to the \
         producers and to the row store, not to this layer",
    );
}

/// **Scoped out: entity spellings.** Unlike a statement body, the row copy of a
/// spelling IS sealed, so the WAL copy is a real hole and closing it is not
/// cosmetic. It is scoped out for a different reason: replay does not copy a
/// spelling, it consumes one — it must OPEN the blob to re-seal the mention
/// under the mention row's own binding. That needs a key on the replay path
/// where the copy pattern needs none, and for an erased subject it changes what
/// a boot reconstructs from "a row without its bundle" to "an entity create
/// without its mention". A design decision, not a mechanical seal.
///
/// What this pins is the shape: the spelling is a plaintext `String` on the WAL
/// body, and the day that changes, the reason above has to be answered.
#[test]
fn a_mention_body_still_carries_its_spelling_as_plaintext() {
    const SPELLING: &str = "Priya";
    let body = brain_metadata::recovery::phase_bodies::MentionBody {
        spelling: SPELLING.to_string(),
        ..Default::default()
    };
    assert_eq!(
        body.spelling, SPELLING,
        "an entity spelling rides the phase body in the clear; sealing it needs a replay-side \
         key and a decision about what a boot reconstructs for an erased subject",
    );
}
