//! A memory row names the subject whose content it is and the tier it was
//! written at, and both survive the WAL.
//!
//! §3c: "`MemoryMetadata` gains the column **I2** already names and the WAL
//! record carries it per **I3**." **I2** lists `subject` among the plaintext
//! scope metadata `rows.redb` holds — "subject, space, session, timestamps" —
//! so the column is the register's own expectation, not a new one.
//!
//! Which subject a write names: a first-party write names itself; a delegated
//! write names the end user its `act_as` selector names, and a selector naming
//! none leaves the row with no subject at all. The knowledge-base subject is
//! not a default — it means *no contributing end user*, and no erasure reaches
//! it, so a row filed under it is content no erasure can destroy. An all-zero
//! subject is refused rather than accepted as "unset".
//!
//! §12a: "derived rows ──► tier = MIN( tier of every piece of its evidence )
//! so a poisoned input cannot launder itself upward through extraction,
//! consolidation or abstraction." The `MIN` is tested over a MIXED evidence
//! set, because a uniform set cannot distinguish the rule from any other fold.
//!
//! **I3**: the WAL record "carries whatever those rules read, so that replay
//! re-decides from the record and never from live state." Both columns are
//! read by post-append rules — the extractor seals a mention under the
//! subject and bounds the claim by the tier — so a record that omits either
//! is refused rather than defaulted.

use brain_core::{MemoryId, MemoryKind, NamespaceId, SessionId, SpaceId, TrustTier};
use brain_metadata::tables::entity_mention::SubjectId;
use brain_metadata::tables::memory::{
    derived_tier_over_evidence, DerivedTierError, MemoryMetadata, MemorySubject, SubjectRefused,
    MEMORIES_TABLE,
};
use brain_metadata::MetadataDb;
use brain_storage::wal::payload::{EncodePayload, WalPayload, WalPayloadError};
use redb::ReadableTable;

const T0: u64 = 1_700_000_000_000_000_000;

fn alice() -> SubjectId {
    SubjectId::from_bytes([0xA1; 16])
}

fn bob() -> SubjectId {
    SubjectId::from_bytes([0xB2; 16])
}

fn open_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("md.redb")).unwrap();
    (dir, db)
}

/// A store a replay can write through: the registry touch an `Encode` replay
/// performs mints a space key, so the key sources have to be attached.
fn open_keyed_db() -> (tempfile::TempDir, MetadataDb) {
    let dir = tempfile::tempdir().unwrap();
    let db = MetadataDb::open(dir.path().join("md.redb"))
        .unwrap()
        .with_entity_keys(std::sync::Arc::new(
            brain_metadata::tables::entity_mention::fixture_entity_keys(),
        ))
        .with_space_keys(std::sync::Arc::new(
            brain_metadata::registry::keys::InMemorySpaceKeys::new(),
        ));
    (dir, db)
}

fn mid(slot: u64) -> MemoryId {
    MemoryId::pack(0, slot, 1)
}

fn row(id: MemoryId, subject: Option<SubjectId>, tier: TrustTier) -> MemoryMetadata {
    MemoryMetadata::new_active(
        id,
        NamespaceId::SYSTEM,
        SpaceId::from([0xC3; 16]),
        SessionId(7),
        id.slot(),
        id.version(),
        subject.map(|s| MemorySubject::new(s).expect("not the knowledge base")),
        tier,
        MemoryKind::Episodic,
        [0u8; 16],
        0.5,
        16,
        T0,
    )
}

fn put(db: &MetadataDb, r: &MemoryMetadata) {
    let wtxn = db.write_txn().unwrap();
    {
        let mut t = wtxn.open_table(MEMORIES_TABLE).unwrap();
        t.insert(&r.memory_id().to_be_bytes(), r).unwrap();
    }
    wtxn.commit().unwrap();
}

// ---------------------------------------------------------------------------
// The all-zero subject.
// ---------------------------------------------------------------------------

/// §3c: "An all-zero subject is refused rather than accepted as 'unset'."
///
/// The id names the knowledge base — no contributing end user, reached by no
/// erasure — so a memory filed under it would be content no erasure can
/// destroy. The refusal is at construction, so there is no path by which a
/// row reaches storage carrying it.
#[test]
fn an_all_zero_subject_is_refused_rather_than_accepted_as_the_knowledge_base() {
    let refused = MemorySubject::new(SubjectId::KNOWLEDGE_BASE);
    assert_eq!(
        refused.err(),
        Some(SubjectRefused::KnowledgeBase),
        "the knowledge-base subject must be refused for a memory row, not read as 'unset'"
    );
    // And it is refused BECAUSE of what it means, which the message says.
    let msg = SubjectRefused::KnowledgeBase.to_string();
    assert!(
        msg.contains("no erasure reaches"),
        "the refusal must say why the knowledge-base subject is not a default: {msg}"
    );
}

/// A row whose stored bytes are all-zero reads as naming no subject, never as
/// naming the knowledge base.
///
/// `MemorySubject` refuses that id at every construction site, so the bytes
/// cannot have come from a write. Reporting them as a subject would hand an
/// erasure a key to destroy that nothing is sealed under.
#[test]
fn an_all_zero_stored_subject_reads_as_no_subject_not_as_a_subject() {
    let mut r = row(mid(1), Some(alice()), TrustTier::Asserted);
    r.subject_bytes = Some([0u8; 16]);
    assert_eq!(r.subject(), None);
}

// ---------------------------------------------------------------------------
// One erasure reaches one subject's rows.
// ---------------------------------------------------------------------------

/// §3c: "A first-party write names itself." Two first-party writers produce
/// two memories under two different subjects, so the set of rows one
/// subject's erasure reaches excludes the other's.
///
/// This is the property the missing column cost: with no subject on the row,
/// every writer's memories read as one identity's, and an erasure either
/// reached all of them or none.
#[test]
fn two_first_party_writers_memories_carry_two_different_subjects() {
    let (_d, db) = open_db();
    let a = row(mid(1), Some(alice()), TrustTier::Asserted);
    let b = row(mid(2), Some(bob()), TrustTier::Asserted);
    put(&db, &a);
    put(&db, &b);

    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
    let got_a = t.get(&mid(1).to_be_bytes()).unwrap().unwrap().value();
    let got_b = t.get(&mid(2).to_be_bytes()).unwrap().unwrap().value();

    assert_eq!(got_a.subject(), Some(alice()));
    assert_eq!(got_b.subject(), Some(bob()));
    assert_ne!(
        got_a.subject(),
        got_b.subject(),
        "two writers' memories under one subject puts both beyond the reach of either erasure"
    );

    // The mechanism an erasure uses: select this subject's rows and no other's.
    let alices: Vec<MemoryId> = t
        .iter()
        .unwrap()
        .map(|e| e.unwrap().1.value())
        .filter(|m| m.subject() == Some(alice()))
        .map(|m| m.memory_id())
        .collect();
    assert_eq!(alices, vec![mid(1)]);
}

/// §12a: "A hosted deployment writes through `ACT_AS` … so delegated `ENCODE`
/// is `OBSERVED` by construction."
///
/// A write that named no end user is stored and carries no subject. The row
/// is the record of that: `None`, not a stand-in.
#[test]
fn a_memory_naming_no_subject_stores_none_rather_than_a_stand_in() {
    let (_d, db) = open_db();
    let r = row(mid(3), None, TrustTier::Observed);
    put(&db, &r);
    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
    let got = t.get(&mid(3).to_be_bytes()).unwrap().unwrap().value();
    assert_eq!(got.subject(), None);
    assert_eq!(got.tier().unwrap(), TrustTier::Observed);
}

// ---------------------------------------------------------------------------
// The tier round-trips, and an unnameable byte is not defaulted.
// ---------------------------------------------------------------------------

/// Every tier survives the row encoding. A tier that read back as a different
/// one would decide resolutions from a value nobody wrote.
#[test]
fn every_tier_round_trips_through_the_memory_row() {
    let (_d, db) = open_db();
    for (i, tier) in [
        TrustTier::Reported,
        TrustTier::Observed,
        TrustTier::Asserted,
        TrustTier::Curated,
    ]
    .into_iter()
    .enumerate()
    {
        let id = mid(100 + i as u64);
        put(&db, &row(id, Some(alice()), tier));
        let rtxn = db.read_txn().unwrap();
        let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
        let got = t.get(&id.to_be_bytes()).unwrap().unwrap().value();
        assert_eq!(
            got.tier().unwrap(),
            tier,
            "tier {tier:?} did not round-trip"
        );
    }
}

/// §12a's note on a stored tier: a byte the build cannot name is corruption,
/// and substituting one it can would decide every resolution and every
/// derived claim from a value nobody wrote.
#[test]
fn an_unnameable_tier_byte_is_reported_rather_than_defaulted() {
    let mut r = row(mid(4), Some(alice()), TrustTier::Reported);
    r.tier = 9;
    assert!(
        r.tier().is_err(),
        "a tier byte outside the four must be an error, never a default"
    );
}

// ---------------------------------------------------------------------------
// The MIN over evidence.
// ---------------------------------------------------------------------------

/// §12a: "derived rows ──► tier = MIN( tier of every piece of its evidence )".
///
/// Asserted over a MIXED set, not a uniform one: a fold that returned the
/// first member, the last member, or the maximum passes on a uniform set and
/// fails here. `Reported` is the minimum of the three and is what a claim
/// derived from them may carry — which is exactly the laundering §12a names,
/// closed.
#[test]
fn the_derived_tier_is_the_minimum_over_a_mixed_evidence_set() {
    let (_d, db) = open_db();
    put(&db, &row(mid(10), Some(alice()), TrustTier::Curated));
    put(&db, &row(mid(11), Some(alice()), TrustTier::Reported));
    put(&db, &row(mid(12), Some(alice()), TrustTier::Asserted));

    let wtxn = db.write_txn().unwrap();
    let got = derived_tier_over_evidence(&wtxn, &[mid(10), mid(11), mid(12)]).unwrap();
    assert_eq!(
        got,
        TrustTier::Reported,
        "the MIN over {{Curated, Reported, Asserted}} is Reported; anything higher is a raise"
    );

    // Order does not decide it either.
    let rev = derived_tier_over_evidence(&wtxn, &[mid(12), mid(10), mid(11)]).unwrap();
    assert_eq!(rev, TrustTier::Reported);

    // And a uniform set is the degenerate case, not the rule.
    let uniform = derived_tier_over_evidence(&wtxn, &[mid(10)]).unwrap();
    assert_eq!(uniform, TrustTier::Curated);
}

/// A member that cannot be read refuses the derivation rather than yielding a
/// minimum over the rest.
///
/// The minimum over a set with its lowest member dropped is higher than the
/// minimum over the set, so skipping an unreadable member performs the raise
/// §12a forbids — by omission instead of by declaration.
#[test]
fn a_missing_evidence_member_refuses_the_derivation_rather_than_raising_it() {
    let (_d, db) = open_db();
    put(&db, &row(mid(20), Some(alice()), TrustTier::Curated));
    // mid(21) is never written: the low member of the set is the absent one.
    let wtxn = db.write_txn().unwrap();
    let err = derived_tier_over_evidence(&wtxn, &[mid(20), mid(21)]).unwrap_err();
    assert_eq!(err, DerivedTierError::MissingEvidence(mid(21)));
    assert!(
        err.to_string().contains("raise"),
        "the refusal must name the raise it prevents: {err}"
    );
}

/// There is no minimum over nothing, so an empty evidence set is refused
/// rather than assigned a tier of its own.
#[test]
fn an_empty_evidence_set_has_no_derived_tier() {
    let (_d, db) = open_db();
    let wtxn = db.write_txn().unwrap();
    assert_eq!(
        derived_tier_over_evidence(&wtxn, &[]).unwrap_err(),
        DerivedTierError::NoEvidence
    );
}

/// An evidence member whose stored tier byte is unnameable refuses the
/// derivation, for the same reason an absent member does.
#[test]
fn an_unnameable_evidence_tier_refuses_the_derivation() {
    let (_d, db) = open_db();
    let mut r = row(mid(30), Some(alice()), TrustTier::Reported);
    r.tier = 200;
    put(&db, &r);
    let wtxn = db.write_txn().unwrap();
    let err = derived_tier_over_evidence(&wtxn, &[mid(30)]).unwrap_err();
    assert!(matches!(err, DerivedTierError::BadTier { .. }), "{err:?}");
}

// ---------------------------------------------------------------------------
// The WAL record (I3).
// ---------------------------------------------------------------------------

/// The space every record in this section names.
fn record_space() -> SpaceId {
    SpaceId::from([0xC3; 16])
}

/// The scope the record's payloads are sealed against. The associated data
/// binds the namespace, the space and the row id, so the seal has to be
/// rendered against the scope the record itself names.
fn record_scope() -> brain_metadata::RowScope {
    brain_metadata::RowScope::new(NamespaceId::SYSTEM, record_space())
}

const RECORD_TEXT: &str = "a memory";

/// One ENCODE record, with its text and embedding **sealed by the fixture** —
/// which is where the encode path seals them, before the append, because the
/// log sits above the subject key.
///
/// Which key is decided by `subject`, exactly as the row's subject column
/// decides it: the named subject's data key, or the space-level payload key
/// for a record naming none.
///
/// `MintingFixtureKeys` and not `fixture_entity_keys`: these records name
/// several different subjects, and production mints a subject's key at its
/// first seal — the first moment the subject is known to the key tree. A
/// source admitting one subject would refuse here where a real deployment
/// succeeds, which would make the fixture stricter than the thing it stands
/// in for.
///
/// The **all-zero subject has no key to name**: it is the knowledge base, and
/// `MemorySubject` refuses it at construction. A record carrying it is
/// corruption rather than a write, so its payloads are sealed under the space
/// key and the corruption lives in the field alone — which is what the two
/// refusal tests below are about.
fn encode_payload(subject: Option<[u8; 16]>, tier: TrustTier) -> EncodePayload {
    let keys = brain_metadata::tables::entity_mention::MintingFixtureKeys::new();
    let named = subject
        .map(SubjectId::from_bytes)
        .filter(|s| !s.is_knowledge_base())
        .map(|s| MemorySubject::new(s).expect("the knowledge base is filtered out above"));
    let sealed = brain_metadata::recovery::memory::seal_encode_payloads(
        Some(&keys as &dyn brain_metadata::SubjectDataKeys),
        record_scope(),
        mid(50),
        named,
        RECORD_TEXT,
        &vec![0.0f32; brain_core::VECTOR_DIM],
    )
    .expect("the fixture key source mints a subject's key at its first seal");
    EncodePayload {
        sealed_speaker: Vec::new(),
        memory_id: mid(50),
        request_id: brain_core::RequestId(uuid::Uuid::from_bytes([0x7A; 16])),
        space_id: record_space(),
        namespace_id: NamespaceId::SYSTEM,
        session_id: SessionId(7),
        kind: MemoryKind::Episodic,
        salience_initial: 0.5,
        embedding_model_fp: [0x11; 16],
        sealed_text: sealed.sealed_text,
        text_len: sealed.text_len,
        sealed_vector: sealed.sealed_vector,
        vector_dims: sealed.vector_dims,
        edges: Vec::new(),
        request_hash: [0x22; 32],
        response_payload: Vec::new(),
        deduplicate: false,
        // No dedup opt-in, so no preimage. **I3** pins the BLAKE3 of the text
        // in the record precisely because replay can no longer compute one:
        // the text in the record is sealed.
        content_hash: None,
        occurred_at_unix_nanos: None,
        created_at_unix_nanos: T0,
        subject,
        tier: tier as u8,
    }
}

/// **I3**: the record carries what the post-append rules read, so replay
/// re-decides from the record. The subject and the tier survive a round-trip
/// through the WAL encoding byte-for-byte.
#[test]
fn the_subject_and_the_tier_round_trip_through_the_wal_record() {
    for (subject, tier) in [
        (Some([0xA1; 16]), TrustTier::Reported),
        (Some([0xB2; 16]), TrustTier::Curated),
        (None, TrustTier::Observed),
    ] {
        let p = WalPayload::Encode(encode_payload(subject, tier));
        let bytes = p.encode_to_bytes();
        let back =
            WalPayload::decode(brain_storage::wal::kinds::WalRecordKind::Encode, &bytes).unwrap();
        match back {
            WalPayload::Encode(got) => {
                assert_eq!(got.subject, subject, "subject did not survive the record");
                assert_eq!(got.tier, tier as u8, "tier did not survive the record");
            }
            other => panic!("decoded to the wrong variant: {other:?}"),
        }
    }
}

/// A record that does not carry the subject and the tier is refused, not
/// defaulted.
///
/// **I3**: "A rule that reads anything absent from this list is a rule replay
/// cannot reproduce." A replay that supplied its own subject would file one
/// writer's mentions under another's key; one that supplied its own tier would
/// perform the raise §12a exists to stop. So a truncated record fails to
/// decode rather than decoding to a usable one.
#[test]
fn a_wal_record_missing_the_subject_and_tier_is_refused_rather_than_defaulted() {
    let full =
        WalPayload::Encode(encode_payload(Some([0xA1; 16]), TrustTier::Reported)).encode_to_bytes();
    // The pinned tail is three fields now, in this order: 1 option tag + 16
    // bytes of subject, 1 tier byte, 1 content-hash option tag — 19 bytes for
    // a record carrying no content hash. A record written without all three
    // is exactly this prefix.
    let truncated = &full[..full.len() - 19];
    let err = WalPayload::decode(brain_storage::wal::kinds::WalRecordKind::Encode, truncated)
        .expect_err("a record without the subject and the tier must not decode");
    assert!(
        matches!(err, WalPayloadError::Underrun { .. }),
        "expected a short-read refusal, got {err:?}"
    );

    // Two bytes short is still short: the tier is not optional either.
    let no_tier = &full[..full.len() - 2];
    assert!(WalPayload::decode(brain_storage::wal::kinds::WalRecordKind::Encode, no_tier).is_err());

    // And one byte short is short: the dedup preimage field is pinned on the
    // same terms. **I3** carries it because replay cannot compute a BLAKE3
    // from a sealed text, so a record that omits the field is one replay
    // cannot reproduce — not one whose dedup is merely off.
    let no_content_hash = &full[..full.len() - 1];
    assert!(WalPayload::decode(
        brain_storage::wal::kinds::WalRecordKind::Encode,
        no_content_hash
    )
    .is_err());
}

/// A record naming the all-zero subject is refused at decode.
///
/// No write produces one — `MemorySubject` refuses it — so such a record is
/// corruption, and replaying it would file a memory under the knowledge-base
/// subject, which no erasure reaches.
#[test]
fn a_wal_record_naming_the_knowledge_base_subject_is_refused() {
    let p = WalPayload::Encode(encode_payload(Some([0u8; 16]), TrustTier::Observed));
    let bytes = p.encode_to_bytes();
    let err = WalPayload::decode(brain_storage::wal::kinds::WalRecordKind::Encode, &bytes)
        .expect_err("the all-zero subject must not decode as a subject");
    assert!(
        matches!(err, WalPayloadError::KnowledgeBaseSubject),
        "{err:?}"
    );
}

/// A record carrying a tier byte the build cannot name is refused at decode,
/// for the same reason the row's accessor refuses one.
#[test]
fn a_wal_record_with_an_unnameable_tier_is_refused() {
    let mut p = encode_payload(Some([0xA1; 16]), TrustTier::Observed);
    p.tier = 7;
    let bytes = WalPayload::Encode(p).encode_to_bytes();
    let err = WalPayload::decode(brain_storage::wal::kinds::WalRecordKind::Encode, &bytes)
        .expect_err("an unnameable tier must not decode");
    assert!(matches!(err, WalPayloadError::BadTrustTier(7)), "{err:?}");
}

/// Replay re-decides the row's subject and tier from the record (**I3**),
/// never from live state.
///
/// A replay that supplied its own subject would file one writer's memories
/// under whatever identity is connected at boot; one that supplied its own
/// tier would re-tier every replayed memory to whatever that identity may
/// write. Both are read off the record, so a rebuilt row is the row the
/// original write produced.
#[test]
fn replay_rebuilds_the_row_with_the_subject_and_tier_the_record_carries() {
    use brain_storage::recovery::MetadataSink;

    let (_d, db) = open_keyed_db();
    let p = encode_payload(Some([0xB2; 16]), TrustTier::Reported);
    let id = p.memory_id;
    MetadataSink::apply(&db, 1, T0, &WalPayload::Encode(p)).expect("replay the record");

    let rtxn = db.read_txn().unwrap();
    let t = rtxn.open_table(MEMORIES_TABLE).unwrap();
    let got = t
        .get(&id.to_be_bytes())
        .unwrap()
        .expect("replay rebuilt the memory row")
        .value();
    assert_eq!(
        got.subject(),
        Some(bob()),
        "replay must file the memory under the subject the record names"
    );
    assert_eq!(
        got.tier().unwrap(),
        TrustTier::Reported,
        "replay must keep the tier the record pinned; re-deriving it is the raise §12a forbids"
    );
}

/// A record naming the knowledge-base subject is refused by the sink, not
/// replayed into a row no erasure reaches.
#[test]
fn replay_refuses_a_record_naming_the_knowledge_base_subject() {
    use brain_storage::recovery::MetadataSink;

    let (_d, db) = open_keyed_db();
    let mut p = encode_payload(None, TrustTier::Observed);
    p.subject = Some([0u8; 16]);
    // The codec refuses this record, so the only way to reach the sink with
    // one is to hand it the decoded value directly — which is what this
    // asserts the sink itself refuses, rather than relying on the codec.
    let err = MetadataSink::apply(&db, 1, T0, &WalPayload::Encode(p))
        .expect_err("the knowledge-base subject must not be replayed onto a memory row");
    assert!(
        err.to_string().contains("knowledge base"),
        "the refusal must name its cause: {err}"
    );
}
