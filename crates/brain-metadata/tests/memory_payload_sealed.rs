//! Memory text and the per-memory write-artifact bundle, through the real
//! keystore.
//!
//! §9a names memory text among the classes a destroyed subject data key must
//! reach, and the artifact bundle holds the **analyzed term list** for that
//! same text and the display names of every node an extraction produced. Sealing one without
//! the other would be cosmetic, so the two land together and are asserted
//! together here.
//!
//! Each test names the property it protects and asserts the **mechanism**,
//! never a row count that would also move for another reason:
//!
//! - after a subject's key is destroyed, **that subject's memory text is
//!   unreadable**, and the failure is that the key is gone;
//! - **and so are its analyzed terms and its node display names**, which is
//!   the assertion that proves the pairing was worth doing;
//! - a row whose key is **intact still reads**, so the seal did not simply
//!   break reading;
//! - a **wrong key and a tampered row are one value**, because telling them
//!   apart answers questions about data the caller is not entitled to
//!   (**I5**);
//! - the associated data binds the **scope-qualified row id**, so a payload
//!   moved to another memory, subject or space does not decrypt;
//! - a memory's text does not open as the same memory's **artifact bundle**,
//!   because the payload class is in the binding;
//! - a subject-sealed row and a space-sealed row are **two keys, not two
//!   formats of one**: the memory row's subject column decides which is legal
//!   and the other is a refusal, so there is no fallback from one seal to the
//!   other and none at all to plaintext.
//!
//! The last three tests are about the class §3c leaves without a subject —
//! its delegated write, a consolidated memory, a credential bound to no user.
//! That class is sealed too, under the **space-level payload key**, and the
//! three tests state the guarantee, the cover and the limit separately
//! because they are three different claims: its text is **ciphertext**, a
//! **space purge** makes it unreadable, and **no subject erasure reaches
//! it**.

use redb::ReadableTable;
use std::sync::Arc;

use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, StatementId, TrustTier};
use brain_crypto::{
    generate_kek, KeyRing, Keystore, KeystoreError, LogSigner, LogVerifier, MemoryReplica,
};
use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
use brain_metadata::tables::memory_artifacts::{
    ArtifactQuestion, ArtifactQuestionAnswer, ArtifactQuestionSource, ArtifactSection,
    ArtifactSectionData, SourceSpan, ARTIFACT_SECTIONS_TABLE,
};
use brain_metadata::tables::memory_payload::{
    self, keying_of_row_in_write, MemoryPayloadClass, TextReader,
};
use brain_metadata::tables::text::TEXTS_TABLE;
use brain_metadata::test_support::graph_with_nodes_and_edges;
use brain_metadata::{
    ArtifactBundle, ArtifactReader, InMemorySpaceKeys, MemoryPayload, MemoryPayloadError,
    MetadataDb, QuestionsSection, RowScope, SubjectId,
};
use brain_protocol::envelope::response::{
    EncodeGraphNode, EncodeStageArtifact, EncodeStageGraph, EncodeStageKeywordField,
    EncodeStageRecord,
};

const SPACE: &str = "prod";
const AT_MS: u64 = 1_700_000_000_000;

/// The text an erasure must make unreadable.
const SECRET_TEXT: &str = "alice banked at northgate credit union until march";

type Keys = KeystoreEntityKeys<Arc<MemoryReplica>>;

/// The artifacts an erasure must make unreadable with the text: the analyzed
/// terms of [`SECRET_TEXT`] and an entity node whose display name IS the
/// entity name §9a counts as sealed.
fn secret_artifact() -> EncodeStageArtifact {
    EncodeStageArtifact {
        keyword_fields: vec![EncodeStageKeywordField {
            field: "text".into(),
            terms: ["alice", "bank", "northgate", "credit", "union"]
                .map(String::from)
                .to_vec(),
        }],
        graph: Some(EncodeStageGraph {
            nodes: vec![EncodeGraphNode {
                id: [0; 16],
                name: Some("Northgate Credit Union".into()),
                kind: "entity".into(),
                type_qname: "acme:Organization".into(),
            }],
            edges: Vec::new(),
        }),
        ..EncodeStageArtifact::default()
    }
}

/// The sections the write path seals for [`secret_artifact`].
fn secret_sections() -> [ArtifactSectionData; 2] {
    let artifact = secret_artifact();
    [
        ArtifactSectionData::Keywords(artifact.keyword_fields),
        ArtifactSectionData::Graph(artifact.graph),
    ]
}

/// The bundle a reader assembles from [`secret_sections`].
fn secret_bundle() -> ArtifactBundle {
    ArtifactBundle::of_outputs(secret_artifact())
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

/// A deployment: one destruction log under separate custody, one keystore per
/// space, and the signer whose signature a tenant verifies.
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

    /// A key source for `space` with its space key minted, its space-level
    /// payload key minted, and a data key wrapped for each of `subjects`.
    ///
    /// The payload key is minted up front because that is the state
    /// production is in from a space's first unattributed write onward:
    /// `KeystoreEntityKeys` deliberately mints nothing — a probe that minted
    /// would make `holds_*` meaningless — and `brain-server`'s
    /// `MintOnFirstWrite` is the layer that mints at that first seal. A
    /// fixture that left this slot empty would be STRICTER than production,
    /// and every delegated write would refuse here while succeeding in a real
    /// deployment.
    fn keyed(&self, space: &str, subjects: &[SubjectId]) -> Arc<Keys> {
        let keys = Arc::new(KeystoreEntityKeys::for_space(
            self.open_keystore(space).unwrap(),
            self.ring(),
            labelled(space),
        ));
        keys.mint_space_key().unwrap();
        keys.mint_space_payload_key().unwrap();
        for s in subjects {
            keys.mint_subject(*s).unwrap();
        }
        keys
    }
}

fn store(keys: &Arc<Keys>) -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("meta.redb"))
        .unwrap()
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

/// Write one memory the way the write path does: the row first, because it is
/// the only thing that names the subject the payloads seal under, then both
/// payloads sealed against it.
fn write_memory(db: &MetadataDb, id: MemoryId, subject: Option<SubjectId>) {
    write_memory_in(db, id, subject, space());
}

fn write_memory_in(db: &MetadataDb, id: MemoryId, subject: Option<SubjectId>, at_space: SpaceId) {
    let keys = db.subject_keys(scope());
    let keys = keys
        .as_deref()
        .map(|keys| keys as &dyn brain_metadata::SubjectDataKeys);
    let wtxn = db.write_txn().unwrap();
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
        t.insert(&id.to_be_bytes(), row(id, subject, at_space))
            .unwrap();
    }
    let keying = keying_of_row_in_write(&wtxn, id).unwrap();
    memory_payload::put_text_keyed(&wtxn, keys, &keying, id, SECRET_TEXT.as_bytes()).unwrap();
    memory_payload::put_artifact_sections(&wtxn, keys, &keying, secret_sections()).unwrap();
    wtxn.commit().unwrap();
}

fn read_text(db: &MetadataDb, id: MemoryId) -> Result<Option<String>, MemoryPayloadError> {
    let rtxn = db.read_txn().unwrap();
    TextReader::open(
        &rtxn,
        db.subject_keys(scope()).as_deref().map(|keys| keys as _),
        scope(),
    )?
    .get_string(id)
}

fn read_bundle(
    db: &MetadataDb,
    id: MemoryId,
) -> Result<Option<ArtifactBundle>, MemoryPayloadError> {
    let rtxn = db.read_txn().unwrap();
    ArtifactReader::open(
        &rtxn,
        db.subject_keys(scope()).as_deref().map(|keys| keys as _),
        scope(),
    )?
    .bundle(id)
}

/// The stored value, straight off the table, with no key in the picture.
fn stored_text(db: &MetadataDb, id: MemoryId) -> MemoryPayload {
    let rtxn = db.read_txn().unwrap();
    rtxn.open_table(TEXTS_TABLE)
        .unwrap()
        .get(&id.to_be_bytes())
        .unwrap()
        .expect("a payload row")
        .value()
}

// ---------------------------------------------------------------------------
// The guarantee.
// ---------------------------------------------------------------------------

/// §9a's central guarantee for the class that matters most: destroying a
/// subject's data key makes that subject's **memory text** unreadable.
///
/// Asserted as a refusal from the read, not as a row that disappeared — the
/// row is still there, and that is the point: what is gone is the key.
#[test]
fn after_a_subjects_key_is_destroyed_that_subjects_memory_text_is_unreadable() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(1);

    write_memory(&db, id, Some(alice()));
    assert_eq!(
        read_text(&db, id).unwrap().as_deref(),
        Some(SECRET_TEXT),
        "a live key reads its own subject's text"
    );

    keys.destroy_subject(&dep.signer, alice(), AT_MS).unwrap();

    assert_eq!(
        read_text(&db, id),
        Err(MemoryPayloadError::NoSubjectKey),
        "a destroyed subject data key makes that subject's memory text unreadable"
    );
    // The ciphertext is still in the file. The guarantee is about the key,
    // which is what reaches a snapshot and a backup without rewriting them.
    assert!(
        matches!(stored_text(&db, id), MemoryPayload::Subject(_)),
        "the row survives as ciphertext; it is the key that is gone"
    );
}

/// The assertion that proves the pairing was worth doing.
///
/// The artifact bundle holds the analyzed term list for the very text above —
/// the tokens the lexical index matches on — and node display names that for
/// an entity node ARE the entity name. Sealing the text while these sat beside it in the clear, in
/// the same file and the same snapshot, would have left the text's seal
/// cosmetic.
#[test]
fn and_its_analyzed_terms_and_node_names_are_unreadable_too() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(2);

    write_memory(&db, id, Some(alice()));
    let before = read_bundle(&db, id).unwrap().expect("a live key reads it");
    assert_eq!(
        before,
        secret_bundle(),
        "the fixture bundle really carries the analyzed terms and the node name"
    );

    keys.destroy_subject(&dep.signer, alice(), AT_MS).unwrap();

    assert_eq!(
        read_bundle(&db, id),
        Err(MemoryPayloadError::NoSubjectKey),
        "the analyzed terms and the node display names die with the key"
    );
}

/// The seal did not simply break reading: another subject's memory, whose key
/// is intact, still reads after the first subject's key is destroyed.
#[test]
fn a_memory_whose_key_is_intact_still_reads_after_another_subjects_erasure() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    let hers = MemoryId::from_raw(3);
    let his = MemoryId::from_raw(4);

    write_memory(&db, hers, Some(alice()));
    write_memory(&db, his, Some(bob()));

    keys.destroy_subject(&dep.signer, alice(), AT_MS).unwrap();

    assert_eq!(read_text(&db, hers), Err(MemoryPayloadError::NoSubjectKey));
    assert_eq!(
        read_text(&db, his).unwrap().as_deref(),
        Some(SECRET_TEXT),
        "one subject's erasure reaches exactly that subject's memories"
    );
    assert_eq!(
        read_bundle(&db, his).unwrap(),
        Some(secret_bundle()),
        "and leaves the other subject's bundle readable"
    );
}

// ---------------------------------------------------------------------------
// Coarseness, and what the binding covers.
// ---------------------------------------------------------------------------

/// **I5**: one code for every authorisation-or-existence failure. A wrong key
/// and a tampered row are the same value, asserted as equality rather than as
/// two separate assertions, because the distinguishability §13a asks for is
/// the format stamp at open, not a per-row branch.
#[test]
fn a_wrong_key_and_a_tampered_row_are_indistinguishable() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(5);
    write_memory(&db, id, Some(alice()));

    let MemoryPayload::Subject(sealed) = stored_text(&db, id) else {
        panic!("a subject-named row stores a seal");
    };

    // A wrong key: open alice's payload under bob's row id, which is what a
    // relocation to bob's memory would do.
    let wrong_key = {
        let other = MemoryId::from_raw(6);
        write_memory(&db, other, Some(bob()));
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(TEXTS_TABLE)
            .unwrap()
            .insert(&other.to_be_bytes(), MemoryPayload::Subject(sealed.clone()))
            .unwrap();
        wtxn.commit().unwrap();
        read_text(&db, other).expect_err("alice's ciphertext must not open as bob's")
    };

    // A tampered row: alice's own ciphertext with one byte flipped.
    let tampered = {
        let mut bad = sealed.clone();
        bad.ciphertext[0] ^= 0xFF;
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(TEXTS_TABLE)
            .unwrap()
            .insert(&id.to_be_bytes(), MemoryPayload::Subject(bad))
            .unwrap();
        wtxn.commit().unwrap();
        read_text(&db, id).expect_err("a tampered ciphertext must not open")
    };

    assert_eq!(
        wrong_key, tampered,
        "a wrong key and a tampered row are ONE value: distinguishing them is the existence \
         oracle I5 exists to close"
    );
}

/// The associated data binds the **scope-qualified row id**, so a payload
/// moved to another space does not decrypt even under the same subject's key.
#[test]
fn a_payload_moved_to_another_scope_does_not_open() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let here = MemoryId::from_raw(7);
    let elsewhere = MemoryId::from_raw(8);

    write_memory(&db, here, Some(alice()));
    // Same subject, same key, a different space.
    write_memory_in(&db, elsewhere, Some(alice()), SpaceId::from([0xCD; 16]));

    let MemoryPayload::Subject(from_here) = stored_text(&db, here) else {
        panic!("a subject-named row stores a seal");
    };

    let wtxn = db.write_txn().unwrap();
    wtxn.open_table(TEXTS_TABLE)
        .unwrap()
        .insert(&elsewhere.to_be_bytes(), MemoryPayload::Subject(from_here))
        .unwrap();
    wtxn.commit().unwrap();

    // Read the relocated row in ITS own scope, under the same live key.
    let rtxn = db.read_txn().unwrap();
    let other_scope = RowScope::new(NamespaceId::SYSTEM, SpaceId::from([0xCD; 16]));
    let got = TextReader::open(
        &rtxn,
        db.subject_keys(scope()).as_deref().map(|keys| keys as _),
        other_scope,
    )
    .unwrap()
    .get_string(elsewhere);
    assert_eq!(
        got,
        Err(MemoryPayloadError::Unreadable),
        "the scope-qualified row id is the associated data, so a payload cannot be relocated \
         to another space and still decrypt"
    );
}

/// The payload **class** is in the binding, so a memory's text does not open
/// as the same memory's artifact bundle — one row id, one key, two payloads
/// that are not interchangeable.
#[test]
fn a_memorys_text_does_not_open_as_its_artifact_bundle() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(9);
    write_memory(&db, id, Some(alice()));

    let text_payload = stored_text(&db, id);
    let rtxn = db.read_txn().unwrap();
    let keying = memory_payload::keying(&rtxn, scope(), id).unwrap();
    assert_eq!(
        memory_payload::open(
            db.subject_keys(scope()).as_deref().map(|keys| keys as _),
            &keying,
            MemoryPayloadClass::Artifacts,
            &text_payload,
        )
        .err(),
        Some(MemoryPayloadError::Unreadable),
        "a text payload read as the artifact class must not open"
    );
}

// ---------------------------------------------------------------------------
// Two classes, not two formats: no fallback from a seal to plaintext.
// ---------------------------------------------------------------------------

/// Which key a row's payload is under is decided by the row's **subject
/// column**, never by the stored bytes — in **both** directions.
///
/// This is what stops the space-keyed class from becoming a second way to
/// read a subject-named row: a space-sealed payload planted on one is a
/// refusal, not a fallback. And the converse holds, so a subject-sealed
/// payload planted on a row that names nobody is refused too — otherwise an
/// erasable row could be re-filed as an unerasable one by rewriting a column.
/// The two directions refuse under different names: only one of them is a
/// state the engine itself produces, and erasure phase 1 produces it.
#[test]
fn the_rows_subject_column_decides_the_key_in_both_directions() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);

    // A genuine space-sealed payload, taken from a row that legally holds one.
    let unattributed = MemoryId::from_raw(90);
    write_memory(&db, unattributed, None);
    let MemoryPayload::Space(space_sealed) = stored_text(&db, unattributed) else {
        panic!("a row naming no subject stores a space-keyed seal");
    };

    // ...planted on a row that names a subject.
    let named = MemoryId::from_raw(10);
    write_memory(&db, named, Some(alice()));
    let MemoryPayload::Subject(subject_sealed) = stored_text(&db, named) else {
        panic!("a subject-named row stores a subject-keyed seal");
    };

    let wtxn = db.write_txn().unwrap();
    wtxn.open_table(TEXTS_TABLE)
        .unwrap()
        .insert(&named.to_be_bytes(), MemoryPayload::Space(space_sealed))
        .unwrap();
    wtxn.commit().unwrap();
    assert_eq!(
        read_text(&db, named),
        Err(MemoryPayloadError::VariantMismatch),
        "a row that names a subject must hold a subject-keyed seal; a space-keyed payload on \
         it is refused, never read"
    );

    // ...and the other way round.
    let wtxn = db.write_txn().unwrap();
    wtxn.open_table(TEXTS_TABLE)
        .unwrap()
        .insert(
            &unattributed.to_be_bytes(),
            MemoryPayload::Subject(subject_sealed),
        )
        .unwrap();
    wtxn.commit().unwrap();
    assert_eq!(
        read_text(&db, unattributed),
        Err(MemoryPayloadError::SubjectUnnamed),
        "a row that names no subject must hold a space-keyed seal; a subject-keyed payload on \
         it is erasure phase 1's own residue — the column overwritten, the ciphertext left \
         under a destroyed key — and is refused as that rather than as a variant an operator \
         would go hunting for tampering over"
    );
}

/// Multi-byte UTF-8 survives the round trip, in both payload classes.
///
/// This replaces `text::tests::utf8_bytes_round_trip_byte_for_byte`, which
/// asserted the same property of a table whose value was raw bytes. That
/// contract is gone — the value is a sealed payload now — but the property it
/// protected is not: a seal that mangled a multi-byte sequence would corrupt
/// every non-ASCII memory, and an AEAD open gives back bytes, so nothing else
/// in the path would notice.
#[test]
fn multibyte_utf8_survives_both_payload_classes_byte_for_byte() {
    const MULTIBYTE: &str = "héllo 🌍 — multibyte ☃ sequences";

    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);

    let bundle = ArtifactBundle::of_outputs(EncodeStageArtifact {
        keyword_fields: vec![EncodeStageKeywordField {
            field: "text".into(),
            terms: vec![MULTIBYTE.into()],
        }],
        ..EncodeStageArtifact::default()
    });
    for (id, subject, expected_class) in [
        (MemoryId::from_raw(12), Some(alice()), "sealed"),
        (MemoryId::from_raw(13), None, "unattributed"),
    ] {
        let subject_keys = db.subject_keys(scope());
        let subject_keys = subject_keys
            .as_deref()
            .map(|keys| keys as &dyn brain_metadata::SubjectDataKeys);
        let wtxn = db.write_txn().unwrap();
        {
            let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
            t.insert(&id.to_be_bytes(), row(id, subject, space()))
                .unwrap();
        }
        let keying = keying_of_row_in_write(&wtxn, id).unwrap();
        memory_payload::put_text_keyed(&wtxn, subject_keys, &keying, id, MULTIBYTE.as_bytes())
            .unwrap();
        memory_payload::put_artifacts_keyed(&wtxn, subject_keys, &keying, id, bundle.clone())
            .unwrap();
        wtxn.commit().unwrap();

        assert_eq!(
            read_text(&db, id).unwrap().as_deref(),
            Some(MULTIBYTE),
            "{expected_class} memory text must come back byte-for-byte"
        );
        assert_eq!(
            read_bundle(&db, id).unwrap().as_ref(),
            Some(&bundle),
            "{expected_class} artifact bundle must come back equal"
        );
    }
}

/// The guarantee for the class §3c leaves without a subject — which is the
/// **hosted** path, so this is the paid surface's memory text.
///
/// §3c refuses every candidate attribution for a delegated write — the
/// delegating credential, the knowledge-base subject, an all-zero id — on the
/// grounds that each would put content beyond the reach of *every* erasure.
/// What it decides instead is a **space-level payload key**, a sibling of the
/// subject data key in §9a's tree. So the text is ciphertext, asserted as the
/// stored variant rather than as a successful read: a read succeeds under a
/// plaintext row too.
#[test]
fn a_memory_naming_no_subject_stores_its_text_as_ciphertext() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(11);

    write_memory(&db, id, None);

    let MemoryPayload::Space(sealed) = stored_text(&db, id) else {
        panic!("a memory naming no subject stores a space-keyed seal");
    };
    assert_ne!(
        sealed.ciphertext.as_slice(),
        SECRET_TEXT.as_bytes(),
        "the stored bytes must not be the plaintext"
    );
    assert!(
        !sealed
            .ciphertext
            .windows(SECRET_TEXT.len().min(sealed.ciphertext.len()))
            .any(|w| w == SECRET_TEXT.as_bytes()),
        "no run of the stored bytes is the plaintext"
    );
    assert_eq!(
        read_text(&db, id).unwrap().as_deref(),
        Some(SECRET_TEXT),
        "and it still opens under the space's own payload key"
    );
}

/// The **cover**, asserted directly: a space purge destroys the space key the
/// payload key is wrapped under, so an unattributed memory's text becomes
/// unreadable with the space. That is the same cover §6b's name tags have, and
/// it is the whole of what the space-level key buys.
#[test]
fn a_space_purge_makes_an_unattributed_memorys_text_unreadable() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(14);

    write_memory(&db, id, None);
    assert_eq!(read_text(&db, id).unwrap().as_deref(), Some(SECRET_TEXT));

    keys.purge_space(&dep.signer, AT_MS).unwrap();

    assert_eq!(
        read_text(&db, id),
        Err(MemoryPayloadError::NoSpaceKey),
        "a space purge destroys the space key the payload key hangs off, so the payload dies \
         with the space"
    );
    // The ciphertext is still in the file, exactly as it is after a subject
    // erasure: it is the key that is gone, which is what reaches a snapshot
    // and a backup without rewriting them.
    assert!(
        matches!(stored_text(&db, id), MemoryPayload::Space(_)),
        "the row survives as ciphertext; it is the key that is gone"
    );
}

/// The **limit**, asserted as explicitly as the guarantee.
///
/// The space-level payload key supplies cover and **no erasure**. No subject
/// erasure reaches it — not the subject whose conversation produced the
/// delegated write, not every subject in the space at once. So this class
/// stays in **I4**'s not-reached column; what the seal changed is its stated
/// cover, not its column.
#[test]
fn no_subject_erasure_reaches_an_unattributed_memorys_text() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(15);

    write_memory(&db, id, None);

    // Every subject in the space, erased.
    keys.destroy_subject(&dep.signer, alice(), AT_MS).unwrap();
    keys.destroy_subject(&dep.signer, bob(), AT_MS).unwrap();

    assert_eq!(
        read_text(&db, id).unwrap().as_deref(),
        Some(SECRET_TEXT),
        "no subject erasure reaches a space-keyed payload — only a space purge does, and that \
         is why this class stays in I4's NOT-REACHED column"
    );
    assert!(
        db.subject_keys(scope()).unwrap().holds_space_payload_key(),
        "and the key itself survives every subject destruction"
    );
}

// ---------------------------------------------------------------------------
// The stored section format.
// ---------------------------------------------------------------------------

/// Every artifact section reads back equal to what was written, in both seal
/// classes, including every 16-byte id it carries: graph node ids, edge
/// endpoints, the record's memory id (wider than 64 bits) and a question
/// answer's statement id. A stored id keeps the one shape the wire allows — a
/// 16-byte byte string — so a section holding a node is never unreadable.
#[test]
fn every_artifact_section_and_each_id_in_it_reads_back_equal_to_what_was_written() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);

    let graph = graph_with_nodes_and_edges();
    let statement = StatementId::from_bytes([0xC3; 16]);
    let span = SourceSpan::new(6, 12).unwrap();

    for (id, subject) in [
        (MemoryId::from_be_bytes([0xD4; 16]), Some(alice())),
        (MemoryId::from_be_bytes([0xE5; 16]), None),
    ] {
        let record = EncodeStageRecord {
            memory_id: u128::from_be_bytes(id.to_be_bytes()),
            kind: 1,
            salience: 0.5,
            ingested_at: 1_700_000_000_000_000_000,
            created_at: None,
            vector_dim: 384,
            text_len: SECRET_TEXT.len() as u32,
            lsn: 42,
        };
        let keywords = vec![EncodeStageKeywordField {
            field: "text".into(),
            terms: vec!["northgate".into()],
        }];
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&id.to_be_bytes(), row(id, subject, space()))
            .unwrap();
        let keying = keying_of_row_in_write(&wtxn, id).unwrap();
        memory_payload::put_artifact_sections(
            &wtxn,
            db.subject_keys(scope()).as_deref().map(|keys| keys as _),
            &keying,
            [
                ArtifactSectionData::Record(Some(record.clone())),
                ArtifactSectionData::Keywords(keywords.clone()),
                ArtifactSectionData::Graph(Some(graph.clone())),
                ArtifactSectionData::Questions(vec![ArtifactQuestion {
                    ordinal: 0,
                    text: "Where did alice bank?".into(),
                    source: ArtifactQuestionSource::Turn,
                    answer: Some(ArtifactQuestionAnswer::new(span, statement)),
                }]),
            ],
        )
        .unwrap();
        wtxn.commit().unwrap();

        let rtxn = db.read_txn().unwrap();
        let keys = db.subject_keys(scope());
        let reader =
            ArtifactReader::open(&rtxn, keys.as_deref().map(|keys| keys as _), scope()).unwrap();
        assert_eq!(
            reader.graph(id).unwrap(),
            Some(graph.clone()),
            "the graph section, node ids and edge endpoints included, reads back as written"
        );
        let outputs = reader
            .outputs(id)
            .unwrap()
            .expect("the sections are present");
        assert_eq!(outputs.record, Some(record));
        assert_eq!(outputs.keyword_fields, keywords);
        assert_eq!(outputs.graph, Some(graph.clone()));
        let page = reader
            .section(id, ArtifactSection::Questions, usize::MAX)
            .unwrap()
            .expect("the questions section is present");
        let ArtifactSectionData::Questions(questions) = page.data else {
            panic!("the questions section reads as questions");
        };
        let answer = questions[0].answer.expect("the answer survives");
        assert_eq!(answer.statement_id(), statement);
        assert_eq!(answer.span(), span);
    }
}

/// An artifact bundle written whole — record, keyword fields, a graph with
/// nodes and edges, and questions at a revision — reads back whole and equal,
/// in both seal classes.
#[test]
fn an_artifact_bundle_holding_a_graph_with_nodes_reads_back_equal() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let statement = StatementId::from_bytes([0xC3; 16]);
    let span = SourceSpan::new(6, 12).unwrap();

    for (id, subject) in [
        (MemoryId::from_be_bytes([0xD6; 16]), Some(alice())),
        (MemoryId::from_be_bytes([0xE7; 16]), None),
    ] {
        let bundle = ArtifactBundle::of_outputs(EncodeStageArtifact {
            record: Some(EncodeStageRecord {
                memory_id: u128::from_be_bytes(id.to_be_bytes()),
                kind: 1,
                salience: 0.5,
                ingested_at: 1_700_000_000_000_000_000,
                created_at: None,
                vector_dim: 384,
                text_len: SECRET_TEXT.len() as u32,
                lsn: 42,
            }),
            keyword_fields: vec![EncodeStageKeywordField {
                field: "text".into(),
                terms: vec!["northgate".into()],
            }],
            graph: Some(graph_with_nodes_and_edges()),
            ..EncodeStageArtifact::default()
        })
        .with_questions(QuestionsSection::Present {
            revision: Some(7),
            questions: vec![ArtifactQuestion {
                ordinal: 0,
                text: "Where did alice bank?".into(),
                source: ArtifactQuestionSource::Turn,
                answer: Some(ArtifactQuestionAnswer::new(span, statement)),
            }],
        });
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(&id.to_be_bytes(), row(id, subject, space()))
            .unwrap();
        let keying = keying_of_row_in_write(&wtxn, id).unwrap();
        memory_payload::put_artifacts_keyed(
            &wtxn,
            db.subject_keys(scope()).as_deref().map(|keys| keys as _),
            &keying,
            id,
            bundle.clone(),
        )
        .unwrap();
        wtxn.commit().unwrap();

        let read = read_bundle(&db, id)
            .unwrap()
            .expect("the bundle's sections are present");
        assert_eq!(read, bundle);
        assert_eq!(
            read.graph(),
            Some(&graph_with_nodes_and_edges()),
            "node ids and edge endpoints come back as written"
        );
        assert!(matches!(
            read.questions(),
            QuestionsSection::Present {
                revision: Some(7),
                ..
            }
        ));
    }
}

/// A stored section whose bytes are cut short is refused with the section it
/// belongs to and a typed `Unreadable` — never a panic, never an empty graph.
#[test]
fn a_truncated_stored_graph_section_is_refused_as_unreadable() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(16);
    write_memory(&db, id, Some(alice()));

    let wtxn = db.write_txn().unwrap();
    {
        let mut table = wtxn.open_table(ARTIFACT_SECTIONS_TABLE).unwrap();
        let MemoryPayload::Subject(mut sealed) = table
            .get(ArtifactSection::Graph.key(id))
            .unwrap()
            .expect("the graph section is stored")
            .value()
        else {
            panic!("a subject-named row stores a subject-keyed seal");
        };
        sealed.ciphertext.truncate(sealed.ciphertext.len() / 2);
        table
            .insert(
                ArtifactSection::Graph.key(id),
                MemoryPayload::Subject(sealed),
            )
            .unwrap();
    }
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    let keys = db.subject_keys(scope());
    let reader =
        ArtifactReader::open(&rtxn, keys.as_deref().map(|keys| keys as _), scope()).unwrap();
    let error = reader.graph(id).unwrap_err();
    assert_eq!(error.section, ArtifactSection::Graph);
    assert_eq!(error.source, MemoryPayloadError::Unreadable);
    assert_eq!(
        reader.outputs(id).err(),
        Some(MemoryPayloadError::Unreadable),
        "a reader assembling every section refuses rather than dropping the graph"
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
