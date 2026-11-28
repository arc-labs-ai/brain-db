//! The by-id embedding, through the real keystore.
//!
//! `memory_vectors` is the full-precision embedding's **only durable home**:
//! the single-space brute-force lane resolves a vector per candidate from it,
//! consolidation clusters from it, and the post-restart index rebuild reads
//! from it. §14 gives the physics that makes it a payload class — *a stored
//! embedding reconstructs an approximation of its source text* — so an
//! unsealed embedding of erased text is the erasure leaking through a side
//! door, and §9a names "vector bytes" among the classes a destroyed subject
//! key must reach.
//!
//! Each test names the property it protects and asserts the **mechanism**:
//!
//! - after a subject's key is destroyed, **that memory's vector is
//!   unreadable**, and the row is still there — what is gone is the key;
//! - a vector whose key is **intact still reads** after another subject's
//!   erasure, so the seal did not simply break reading;
//! - a **wrong key and a tampered vector are one value**, asserted as
//!   equality, because telling them apart answers questions about data the
//!   caller is not entitled to (**I5**);
//! - the associated data binds the **scope-qualified row id**, so a vector
//!   moved to another space does not decrypt even under the same key;
//! - a subjectless memory's vector is **ciphertext**, a **space purge** makes
//!   it unreadable, and **no subject erasure reaches it** — three separate
//!   claims, three separate tests;
//! - every float survives the seal **byte for byte**, which is the property
//!   `memory_vector::tests::le_f32_bytes_round_trip` protected before the
//!   table's value stopped being a raw byte run;
//! - on the **replay** path, a record's sealed vector is **copied in, not
//!   re-sealed**, so an erased subject's embedding is present as ciphertext
//!   and the read refuses rather than reporting nothing stored.

use std::sync::Arc;

use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
use brain_crypto::{
    generate_kek, KeyRing, Keystore, KeystoreError, LogSigner, LogVerifier, MemoryReplica,
};
use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
use brain_metadata::tables::memory_payload::{self, keying_of_row_in_write};
use brain_metadata::tables::memory_vector::MEMORY_VECTORS_TABLE;
use brain_metadata::{
    InMemorySpaceKeys, MemoryPayload, MemoryPayloadError, MetadataDb, RowScope, SubjectId,
    VectorReader,
};

const NS: &str = "acme";
const SPACE: &str = "prod";
const AT_MS: u64 = 1_700_000_000_000;
/// Short, so a test reads at a glance; the sealing is width-agnostic and the
/// byte-for-byte test below uses a wider, less regular run.
const DIM: usize = 8;

type Keys = KeystoreEntityKeys<Arc<MemoryReplica>>;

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

/// A vector whose every lane differs, so a truncation or a lane swap shows up
/// rather than passing on a run of equal floats.
fn vector(seed: f32) -> Vec<f32> {
    (0..DIM).map(|i| seed + (i as f32) * 0.125 - 0.5).collect()
}

fn le_bytes(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for f in v {
        out.extend_from_slice(&f.to_le_bytes());
    }
    out
}

fn from_le_bytes(b: &[u8]) -> Vec<f32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect()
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
    /// `KeystoreEntityKeys` deliberately mints nothing, and
    /// `brain-server`'s `MintOnFirstWrite` is the layer that mints at the
    /// first seal. A fixture that left this slot empty would be STRICTER
    /// than production.
    fn keyed(&self, space: &str, subjects: &[SubjectId]) -> Arc<Keys> {
        let keys = Arc::new(KeystoreEntityKeys::new(
            self.open_keystore(space).unwrap(),
            self.ring(),
            NS,
            space,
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
        16,
        1_000,
    )
}

/// Write one memory the way the write path does: the row first, because it is
/// the only thing that names the key its payloads seal under, then the vector
/// sealed against it.
fn write_vector(db: &MetadataDb, id: MemoryId, subject: Option<SubjectId>, v: &[f32]) {
    write_vector_in(db, id, subject, space(), v);
}

fn write_vector_in(
    db: &MetadataDb,
    id: MemoryId,
    subject: Option<SubjectId>,
    at_space: SpaceId,
    v: &[f32],
) {
    let keys = db.subject_keys();
    let wtxn = db.write_txn().unwrap();
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
        t.insert(&id.to_be_bytes(), row(id, subject, at_space))
            .unwrap();
    }
    let keying = keying_of_row_in_write(&wtxn, id).unwrap();
    memory_payload::put_vector_keyed(&wtxn, keys, &keying, id, &le_bytes(v)).unwrap();
    wtxn.commit().unwrap();
}

fn read_vector(db: &MetadataDb, id: MemoryId) -> Result<Option<Vec<f32>>, MemoryPayloadError> {
    read_vector_in(db, id, scope())
}

fn read_vector_in(
    db: &MetadataDb,
    id: MemoryId,
    at: RowScope,
) -> Result<Option<Vec<f32>>, MemoryPayloadError> {
    let rtxn = db.read_txn().unwrap();
    Ok(VectorReader::open(&rtxn, db.subject_keys(), at)?
        .get(id)?
        .map(|b| from_le_bytes(&b)))
}

/// The stored value, straight off the table, with no key in the picture.
fn stored(db: &MetadataDb, id: MemoryId) -> MemoryPayload {
    let rtxn = db.read_txn().unwrap();
    rtxn.open_table(MEMORY_VECTORS_TABLE)
        .unwrap()
        .get(&id.to_be_bytes())
        .unwrap()
        .expect("a vector row")
        .value()
}

// ---------------------------------------------------------------------------
// The guarantee.
// ---------------------------------------------------------------------------

/// §14's Ghost Vectors row, closed: after a subject's data key is destroyed,
/// that memory's **vector** is unreadable.
///
/// Asserted as a refusal from the read, and separately as the row still being
/// present — the guarantee is about the key, which is what reaches a snapshot,
/// a merged segment and an offsite backup without rewriting them.
#[test]
fn after_a_subjects_key_is_destroyed_that_memorys_vector_is_unreadable() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(1);
    let v = vector(0.25);

    write_vector(&db, id, Some(alice()), &v);
    assert_eq!(
        read_vector(&db, id).unwrap().as_deref(),
        Some(v.as_slice()),
        "a live key reads its own subject's embedding"
    );

    keys.destroy_subject(&dep.signer, alice(), AT_MS).unwrap();

    assert_eq!(
        read_vector(&db, id),
        Err(MemoryPayloadError::NoSubjectKey),
        "a destroyed subject data key makes that subject's embedding unreadable"
    );
    assert!(
        matches!(stored(&db, id), MemoryPayload::Subject(_)),
        "the row survives as ciphertext; it is the key that is gone"
    );
}

/// The erasure is per subject, not per space: a vector whose key is intact
/// still reads after another subject's erasure.
///
/// Without this the test above would pass on a seal that had simply broken
/// reading for everyone.
#[test]
fn a_vector_whose_key_is_intact_still_reads_after_another_subjects_erasure() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    let (erased, kept) = (MemoryId::from_raw(2), MemoryId::from_raw(3));
    let (ev, kv) = (vector(0.25), vector(-0.75));

    write_vector(&db, erased, Some(alice()), &ev);
    write_vector(&db, kept, Some(bob()), &kv);

    keys.destroy_subject(&dep.signer, alice(), AT_MS).unwrap();

    assert_eq!(
        read_vector(&db, erased),
        Err(MemoryPayloadError::NoSubjectKey)
    );
    assert_eq!(
        read_vector(&db, kept).unwrap().as_deref(),
        Some(kv.as_slice()),
        "bob's embedding is untouched by alice's erasure"
    );
}

/// Every float survives the seal, bit for bit.
///
/// This replaces `memory_vector::tests::le_f32_bytes_round_trip`, which
/// asserted the same property of a table whose value was a raw little-endian
/// run. That contract is gone — the value is a sealed payload now — but the
/// property it protected is not: a seal that dropped a trailing lane or
/// mangled a byte order would silently degrade every cosine in the
/// brute-force lane, and an AEAD open gives back bytes, so nothing else on
/// the path would notice.
#[test]
fn every_float_survives_the_seal_byte_for_byte() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);

    // Values chosen to break a naive encode: a negative, a subnormal, a
    // zero, and a value whose bytes include 0x00.
    let awkward: Vec<f32> = vec![
        0.5,
        -1.25,
        f32::MIN_POSITIVE,
        0.0,
        3.0,
        -0.0,
        1e-20,
        65_504.0,
    ];

    for (n, (id, subject)) in [
        (MemoryId::from_raw(20), Some(alice())),
        (MemoryId::from_raw(21), None),
    ]
    .into_iter()
    .enumerate()
    {
        write_vector(&db, id, subject, &awkward);
        let got = read_vector(&db, id).unwrap().expect("the vector reads");
        assert_eq!(
            got.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            awkward.iter().map(|f| f.to_bits()).collect::<Vec<_>>(),
            "case {n}: every float must come back with identical bits, signed zero included"
        );
    }
}

// ---------------------------------------------------------------------------
// Coarseness, and the binding.
// ---------------------------------------------------------------------------

/// **I5**: one code for every authorisation-or-existence failure. A wrong key
/// and a tampered vector are the same value, asserted as equality rather than
/// as two separate assertions, because the distinguishability §13a asks for is
/// the format stamp at open and never a per-row branch.
#[test]
fn a_wrong_key_and_a_tampered_vector_are_indistinguishable() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(5);
    write_vector(&db, id, Some(alice()), &vector(0.25));

    let MemoryPayload::Subject(sealed) = stored(&db, id) else {
        panic!("a subject-named row stores a subject-keyed seal");
    };

    // A wrong key: alice's ciphertext on bob's row, which is what a
    // relocation to bob's memory would do.
    let wrong_key = {
        let other = MemoryId::from_raw(6);
        write_vector(&db, other, Some(bob()), &vector(-0.5));
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(MEMORY_VECTORS_TABLE)
            .unwrap()
            .insert(&other.to_be_bytes(), MemoryPayload::Subject(sealed.clone()))
            .unwrap();
        wtxn.commit().unwrap();
        read_vector(&db, other).expect_err("alice's ciphertext must not open as bob's")
    };

    // A tampered row: alice's own ciphertext with one byte flipped.
    let tampered = {
        let mut bad = sealed.clone();
        bad.ciphertext[0] ^= 0xFF;
        let wtxn = db.write_txn().unwrap();
        wtxn.open_table(MEMORY_VECTORS_TABLE)
            .unwrap()
            .insert(&id.to_be_bytes(), MemoryPayload::Subject(bad))
            .unwrap();
        wtxn.commit().unwrap();
        read_vector(&db, id).expect_err("a tampered ciphertext must not open")
    };

    assert_eq!(
        wrong_key, tampered,
        "a wrong key and a tampered vector are ONE value: distinguishing them is the existence \
         oracle I5 exists to close"
    );
}

/// The associated data binds the **scope-qualified row id**, so a vector
/// moved to another space does not decrypt even under the same subject's key.
///
/// This is also what makes §3c's reassignment rule enforceable: moving only
/// the column leaves a payload that fails to open loudly rather than one that
/// reads under a key its `subjects` column no longer names.
#[test]
fn a_vector_moved_to_another_scope_does_not_open() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let here = MemoryId::from_raw(7);
    let elsewhere = MemoryId::from_raw(8);
    let other_space = SpaceId::from([0xCD; 16]);

    write_vector(&db, here, Some(alice()), &vector(0.25));
    // Same subject, same key, a different space.
    write_vector_in(&db, elsewhere, Some(alice()), other_space, &vector(-0.5));

    let MemoryPayload::Subject(from_here) = stored(&db, here) else {
        panic!("a subject-named row stores a subject-keyed seal");
    };

    let wtxn = db.write_txn().unwrap();
    wtxn.open_table(MEMORY_VECTORS_TABLE)
        .unwrap()
        .insert(&elsewhere.to_be_bytes(), MemoryPayload::Subject(from_here))
        .unwrap();
    wtxn.commit().unwrap();

    assert_eq!(
        read_vector_in(
            &db,
            elsewhere,
            RowScope::new(NamespaceId::SYSTEM, other_space)
        ),
        Err(MemoryPayloadError::Unreadable),
        "the scope-qualified row id is the associated data, so a vector cannot be relocated to \
         another space and still decrypt"
    );
}

/// The payload **class** is in the binding, so one memory's vector does not
/// open as that same memory's text — one row id, one key, three payloads.
#[test]
fn a_memorys_vector_does_not_open_as_its_text() {
    use brain_metadata::tables::text::TEXTS_TABLE;
    use brain_metadata::TextReader;

    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(9);
    write_vector(&db, id, Some(alice()), &vector(0.25));

    // The very same ciphertext, on the very same memory's text row.
    let v = stored(&db, id);
    let wtxn = db.write_txn().unwrap();
    wtxn.open_table(TEXTS_TABLE)
        .unwrap()
        .insert(&id.to_be_bytes(), v)
        .unwrap();
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        TextReader::open(&rtxn, db.subject_keys(), scope())
            .unwrap()
            .get(id),
        Err(MemoryPayloadError::Unreadable),
        "the payload class is in the binding, so a vector cannot be read as a text"
    );
}

// ---------------------------------------------------------------------------
// The class that names no subject: the guarantee, the cover, the limit.
// ---------------------------------------------------------------------------

/// A subjectless memory's vector is **ciphertext**, under the space-level
/// payload key §3c decides for that form.
///
/// Asserted as the stored variant and against the plaintext bytes, not as a
/// successful read: a read succeeds over a plaintext row too.
#[test]
fn a_subjectless_memorys_vector_is_ciphertext() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(11);
    let v = vector(0.25);

    write_vector(&db, id, None, &v);

    let MemoryPayload::Space(sealed) = stored(&db, id) else {
        panic!("a memory naming no subject stores a space-keyed seal");
    };
    let plain = le_bytes(&v);
    assert!(
        !sealed
            .ciphertext
            .windows(plain.len().min(sealed.ciphertext.len()))
            .any(|w| w == plain.as_slice()),
        "no run of the stored bytes is the little-endian plaintext"
    );
    assert_eq!(
        read_vector(&db, id).unwrap().as_deref(),
        Some(v.as_slice()),
        "and it opens under the space's own payload key"
    );
}

/// The **cover**: a space purge destroys the space key the payload key is
/// wrapped under, so a subjectless memory's vector dies with the space.
#[test]
fn a_space_purge_makes_a_subjectless_memorys_vector_unreadable() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(12);
    let v = vector(0.25);

    write_vector(&db, id, None, &v);
    assert_eq!(read_vector(&db, id).unwrap().as_deref(), Some(v.as_slice()));

    keys.purge_space(&dep.signer, AT_MS).unwrap();

    assert_eq!(
        read_vector(&db, id),
        Err(MemoryPayloadError::NoSpaceKey),
        "a space purge destroys the space key the payload key hangs off, so the embedding dies \
         with the space"
    );
    assert!(
        matches!(stored(&db, id), MemoryPayload::Space(_)),
        "the row survives as ciphertext; it is the key that is gone"
    );
}

/// The **limit**, asserted as explicitly as the guarantee: no subject erasure
/// reaches a subjectless memory's vector.
///
/// This is why **I4** keeps the subjectless payload class in its NOT-REACHED
/// column. The space-level key changed that entry's stated cover; it did not
/// move it between columns.
#[test]
fn no_subject_erasure_reaches_a_subjectless_memorys_vector() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice(), bob()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(13);
    let v = vector(0.25);

    write_vector(&db, id, None, &v);

    // Every subject in the space, erased.
    keys.destroy_subject(&dep.signer, alice(), AT_MS).unwrap();
    keys.destroy_subject(&dep.signer, bob(), AT_MS).unwrap();

    assert_eq!(
        read_vector(&db, id).unwrap().as_deref(),
        Some(v.as_slice()),
        "no subject erasure reaches a space-keyed embedding — only a space purge does"
    );
}

/// A subject erasure does not reach the space-level payload key itself.
///
/// The companion to the test above, read off the key tree rather than off a
/// row: `ERASE` names a `SubjectId` and derives its slot from that id's bytes,
/// and the space payload key's slot is not a slot any subject id can name.
#[test]
fn a_subject_erasure_leaves_the_space_payload_key_live() {
    use brain_metadata::SubjectDataKeys;

    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    assert!(keys.holds_space_payload_key());

    keys.destroy_subject(&dep.signer, alice(), AT_MS).unwrap();

    assert!(
        !keys.holds_subject(alice()),
        "the subject's own key is destroyed"
    );
    assert!(
        keys.holds_space_payload_key(),
        "and the space-level payload key is not: a subject erasure cannot name its slot"
    );
    assert_ne!(
        keys.space_payload_key_id(),
        keys.subject_key_id(alice()),
        "the two slots are distinct ids, which is what makes the line above provable"
    );
}

// ---------------------------------------------------------------------------
// No fallback.
// ---------------------------------------------------------------------------

/// Which key a vector row is under is decided by the memory row's **subject
/// column**, never by the stored bytes — in both directions.
#[test]
fn the_rows_subject_column_decides_the_vectors_key_in_both_directions() {
    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);

    let named = MemoryId::from_raw(30);
    let unattributed = MemoryId::from_raw(31);
    write_vector(&db, named, Some(alice()), &vector(0.25));
    write_vector(&db, unattributed, None, &vector(-0.5));

    let MemoryPayload::Subject(subject_sealed) = stored(&db, named) else {
        panic!("a subject-named row stores a subject-keyed seal");
    };
    let MemoryPayload::Space(space_sealed) = stored(&db, unattributed) else {
        panic!("a row naming no subject stores a space-keyed seal");
    };

    let wtxn = db.write_txn().unwrap();
    {
        let mut t = wtxn.open_table(MEMORY_VECTORS_TABLE).unwrap();
        t.insert(&named.to_be_bytes(), MemoryPayload::Space(space_sealed))
            .unwrap();
        t.insert(
            &unattributed.to_be_bytes(),
            MemoryPayload::Subject(subject_sealed),
        )
        .unwrap();
    }
    wtxn.commit().unwrap();

    assert_eq!(
        read_vector(&db, named),
        Err(MemoryPayloadError::VariantMismatch),
        "a row that names a subject must hold a subject-keyed seal"
    );
    assert_eq!(
        read_vector(&db, unattributed),
        Err(MemoryPayloadError::SubjectUnnamed),
        "a row that names no subject must hold a space-keyed seal; a subject-keyed vector on \
         it is erasure phase 1's residue and refuses as that"
    );
}

/// A store with no key material writes no vector at all — it is not
/// downgraded to plaintext.
///
/// §9a refuses an erasure it cannot honour; the write side of that rule is
/// the same. A `None` key source is the state a store is in before anyone
/// attaches a keystore, and it is a state to be in rather than one to
/// discover later.
#[test]
fn a_store_with_no_key_material_refuses_the_vector_rather_than_storing_it_plain() {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("meta.redb")).unwrap();
    let id = MemoryId::from_raw(40);

    let wtxn = db.write_txn().unwrap();
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
        t.insert(&id.to_be_bytes(), row(id, None, space())).unwrap();
    }
    let keying = keying_of_row_in_write(&wtxn, id).unwrap();
    let err = memory_payload::put_vector_keyed(
        &wtxn,
        db.subject_keys(),
        &keying,
        id,
        &le_bytes(&vector(0.25)),
    )
    .expect_err("a vector that cannot be sealed must be refused");
    assert_eq!(err, MemoryPayloadError::NoSpaceKey);
    drop(wtxn);

    let rtxn = db.read_txn().unwrap();
    assert!(
        rtxn.open_table(MEMORY_VECTORS_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_none(),
        "and nothing was written in the clear"
    );
}

// ---------------------------------------------------------------------------
// Replay.
// ---------------------------------------------------------------------------

/// The embedding a WAL record carries, at the width this build stores.
///
/// `VECTOR_DIM`-wide and not [`DIM`]-wide, which is not a style choice:
/// replay refuses a record whose declared dimension is not this build's, so a
/// short run here would exercise a corruption refusal instead of the copy.
fn wide_vector() -> Vec<f32> {
    (0..brain_core::VECTOR_DIM)
        .map(|i| (i % 29) as f32 * 0.031_25 - 0.5)
        .collect()
}

/// §2 and §9a, on the replay path: replay **COPIES** a record's sealed vector
/// into the row store rather than re-sealing it, so an erased subject's
/// embedding lands as ciphertext nothing can open.
///
/// **This replaces the property this test used to hold** — that replay sealed
/// the vector, and therefore left it out once the key was gone. The two
/// answers are not equivalent and only one is provable: a payload under a
/// destroyed key must say *the key that opens this is gone*, where an absence
/// says *there was never anything here*. §9a asks a later unwrap for the
/// first, and §14's physics is unaffected — the ciphertext reconstructs
/// nothing.
///
/// Four claims, asserted separately because they are four:
///
/// - the memory ROW is rebuilt, which §3c requires for every `ENCODE`;
/// - the vector row is PRESENT, and under the SUBJECT half of the key tree —
///   a replay that fell back to the space-level payload key would have turned
///   an erasure into cover, which no subject request can ever reach;
/// - a READ of it refuses with `NoSubjectKey`, not `Ok(None)`;
/// - the write-artifact BUNDLE is absent. That is where the old property now
///   lives: the bundle is the one payload class replay PRODUCES rather than
///   copies, so it is the one class a destroyed key still leaves out — with a
///   warning, and without making the shard unbootable.
#[test]
fn a_replayed_encode_whose_subject_was_erased_copies_its_sealed_vector_under_the_destroyed_key() {
    use brain_core::RequestId;
    use brain_storage::recovery::MetadataSink;
    use brain_storage::wal::payload::{EncodePayload, WalPayload};

    let dep = Deployment::new();
    let keys = dep.keyed(SPACE, &[alice()]);
    let (_dir, db) = store(&keys);
    let id = MemoryId::from_raw(50);

    // Sealed by the PRODUCER, while alice's key was still live. That ordering
    // is the whole scenario: the seal happened, the record was appended, and
    // only then did the destruction land.
    let sealed = brain_metadata::recovery::memory::seal_encode_payloads(
        Some(keys.as_ref() as &dyn brain_metadata::SubjectDataKeys),
        scope(),
        id,
        Some(MemorySubject::new(alice()).expect("not the knowledge base")),
        "alice banked at northgate",
        &wide_vector(),
    )
    .expect("alice's data key is live when the record is written");

    let record = EncodePayload {
        memory_id: id,
        request_id: RequestId::from([0x51; 16]),
        space_id: space(),
        namespace_id: NamespaceId::SYSTEM,
        session_id: SessionId::from(7),
        kind: MemoryKind::Episodic,
        salience_initial: 0.5,
        embedding_model_fp: [0u8; 16],
        sealed_text: sealed.sealed_text,
        text_len: sealed.text_len,
        sealed_vector: sealed.sealed_vector,
        vector_dims: sealed.vector_dims,
        edges: Vec::new(),
        request_hash: [0u8; 32],
        response_payload: Vec::new(),
        deduplicate: false,
        content_hash: None,
        occurred_at_unix_nanos: None,
        created_at_unix_nanos: 1_000,
        subject: Some(alice().to_bytes()),
        tier: TrustTier::Observed as u8,
    };

    // Erased BEFORE the replay, which is the ordering §2 is about: the
    // destruction landed, and the WAL still carries the record.
    keys.destroy_subject(&dep.signer, alice(), AT_MS).unwrap();

    db.apply(1, 1_000, &WalPayload::Encode(record))
        .expect("an erased subject's record must not make a shard unbootable");

    let rtxn = db.read_txn().unwrap();
    assert!(
        rtxn.open_table(MEMORIES_TABLE)
            .unwrap()
            .get(&id.to_be_bytes())
            .unwrap()
            .is_some(),
        "the memory row is rebuilt: §3c requires one for every ENCODE"
    );
    assert!(
        matches!(stored(&db, id), MemoryPayload::Subject(_)),
        "the record's ciphertext is copied in under the SUBJECT half of the \
         key tree: falling back to the space-level payload key would turn an \
         erasure into cover no subject request can ever reach"
    );
    assert_eq!(
        read_vector(&db, id),
        Err(MemoryPayloadError::NoSubjectKey),
        "and the read says the key that opens it is gone, rather than that \
         nothing is stored — only the first answer is provable"
    );
    assert!(
        !brain_metadata::ArtifactReader::open(&rtxn, None, scope())
            .expect("artifact reader")
            .present(id)
            .expect("presence is a predicate, not an open"),
        "the write-artifact bundle is the one class replay PRODUCES rather \
         than copies, so it is the one class a destroyed key leaves out"
    );
}
