//! Key custody and erasure by key destruction, proven against the state file
//! and the write-once replica rather than against return values alone.
//!
//! What this file proves:
//! - **Key tree:** a subject's data key is wrapped under its space key, is
//!   independent of every other subject's, and opens only under the
//!   namespace, the key ring and the slot it was wrapped for.
//! - **Sealing:** every payload size from empty to a mebibyte round-trips, and
//!   no tampered ciphertext, tag, nonce, key id or binding opens.
//! - **Crypto-shred:** a destroyed key never unwraps again, across reopen and
//!   across a restored backup; destroying twice appends one record; a
//!   destroyed slot is never re-wrapped; a purge kills every key beneath it.
//! - **Destruction log:** every destruction is one signed, contiguous record
//!   whose hash the keystore's tombstone carries.
//! - **Custody faults:** a missing, recreated-empty, truncated, gapped,
//!   rewritten or foreign-extended log, and a truncated, empty, staged or
//!   bit-flipped state file, each refuse with a typed error, write nothing,
//!   and never yield a different key.
//! - **Re-anchor:** a keystore whose replica was lost reopens only after an
//!   operator re-anchor, and keeps erasing on the new log.
//! - **Key ids:** ids are domain-separated and unambiguous at their
//!   boundaries, and scopes at those boundaries erase like any other.
//! - **No secret output:** no public type renders key material in `Debug` or
//!   `Display`, and no plaintext key reaches the state file or the replica.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::{Path, PathBuf};

use brain_crypto::{
    from_supplied_hex, generate_data_key, load_or_create, reanchor_destruction_log,
    replay_destructions, verify_chain, Binding, Confirmation, CryptoError, CustodyKind,
    DestructionEvidence, DestructionRecord, FileReplica, KekFileError, KeyId, KeyRing, Keystore,
    KeystoreError, LogError, LogSigner, LogVerifier, Replayed, ReplicaError, SignedRecord,
    SpaceKey, WriteOnceReplica, GENESIS, KEK_FILE_NAME, SIGNED_RECORD_LEN,
};
use tempfile::TempDir;
use zeroize::Zeroizing;

const NS: &str = "namespace";
const SPACE: &str = "space";

struct Fixture {
    _root: TempDir,
    state: PathBuf,
    replica: PathBuf,
    signer: LogSigner,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        Self {
            state: root.path().join("keys"),
            replica: root.path().join("log"),
            signer: LogSigner::from_seed(&[7; 32]).unwrap(),
            _root: root,
        }
    }

    /// Open (creating the replica directory if absent) and mint the space key.
    fn initialize(&self) -> Keystore<FileReplica> {
        let mut store = self.open_fresh_replica().unwrap();
        if !store.holds_space_key(NS, SPACE) {
            store.mint_space_key(&ring(), NS, SPACE).unwrap();
        }
        store
    }

    /// Open against a replica that must already exist.
    fn open(&self) -> Result<Keystore<FileReplica>, KeystoreError> {
        Keystore::open(
            &self.state,
            FileReplica::open_existing(&self.replica)?,
            self.signer.verifier(),
        )
    }

    /// Open against a replica directory that is created empty when absent,
    /// as an anonymous volume is on a container recreate.
    fn open_fresh_replica(&self) -> Result<Keystore<FileReplica>, KeystoreError> {
        Keystore::open(
            &self.state,
            FileReplica::new(&self.replica)?,
            self.signer.verifier(),
        )
    }

    fn bytes(&self) -> Vec<u8> {
        fs::read(&self.state).unwrap()
    }

    fn records(&self) -> Vec<SignedRecord> {
        FileReplica::open_existing(&self.replica)
            .unwrap()
            .read_from(1)
            .unwrap()
    }

    fn record_path(&self, seq: u64) -> PathBuf {
        FileReplica::open_existing(&self.replica)
            .unwrap()
            .record_path(seq)
    }

    fn remove_replica(&self) {
        fs::remove_dir_all(&self.replica).unwrap();
    }

    /// Replace a record file's bytes. Record files are owner-read-only, so
    /// the file is unlinked and written anew.
    fn rewrite_record(&self, seq: u64, bytes: &[u8]) {
        let path = self.record_path(seq);
        fs::remove_file(&path).unwrap();
        fs::write(&path, bytes).unwrap();
    }

    fn remove_record(&self, seq: u64) {
        fs::remove_file(self.record_path(seq)).unwrap();
    }

    /// Three subjects wrapped and destroyed in order, at seq 1, 2 and 3.
    fn three_destructions(&self) -> Vec<SignedRecord> {
        let mut store = self.initialize();
        for name in ["alice", "bob", "carol"] {
            wrap_subject(&mut store, name);
        }
        for (at, name) in ["alice", "bob", "carol"].into_iter().enumerate() {
            store
                .destroy_data_key(&self.signer, subject(name), at as u64 + 1)
                .unwrap();
        }
        self.records()
    }
}

/// A replica whose appends are never confirmed: an erasure interrupted
/// between its durable pending record and the replica write.
struct RejectAppend(FileReplica);

impl WriteOnceReplica for RejectAppend {
    fn append(&self, _: &SignedRecord) -> Result<Confirmation, ReplicaError> {
        Err(ReplicaError::Unavailable {
            detail: "append interrupted".into(),
        })
    }

    fn head_seq(&self) -> Result<u64, ReplicaError> {
        self.0.head_seq()
    }

    fn read_from(&self, first_seq: u64) -> Result<Vec<SignedRecord>, ReplicaError> {
        self.0.read_from(first_seq)
    }
}

fn ring() -> KeyRing {
    KeyRing::new(1, &[8; 32]).unwrap()
}

fn subject(name: &str) -> KeyId {
    KeyId::subject_data_key(NS, SPACE, name)
}

/// Wrap a fresh random data key for `name` and return its material.
fn wrap_subject<R: WriteOnceReplica>(store: &mut Keystore<R>, name: &str) -> [u8; 32] {
    let key = generate_data_key().unwrap();
    store
        .wrap_data_key(&ring(), NS, SPACE, subject(name), key.as_ref())
        .unwrap();
    *key
}

fn unwrapped<R: WriteOnceReplica>(store: &Keystore<R>, key_id: KeyId) -> Vec<u8> {
    store.unwrap_data_key(&ring(), NS, key_id).unwrap().to_vec()
}

fn replica_tree(path: &Path) -> BTreeMap<OsString, Vec<u8>> {
    fs::read_dir(path)
        .unwrap()
        .map(|entry| {
            let entry = entry.unwrap();
            (entry.file_name(), fs::read(entry.path()).unwrap())
        })
        .collect()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// 32 distinct, non-repeating bytes, so a rendered window of them cannot
/// appear by accident.
fn secret(tag: u8) -> [u8; 32] {
    std::array::from_fn(|i| {
        tag.wrapping_mul(29)
            .wrapping_add((i as u8).wrapping_mul(37))
            ^ 0xA5
    })
}

fn contains_window(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// `rendered` carries no hex (either case) and no decimal `Debug` rendering
/// of any 8-byte window of `secret`.
fn assert_hides(rendered: &str, secret: &[u8], what: &str) {
    for window in secret.windows(8) {
        let lower = hex(window);
        let decimal = format!("{window:?}");
        let decimal = decimal.trim_start_matches('[').trim_end_matches(']');
        for needle in [lower.clone(), lower.to_uppercase(), decimal.to_owned()] {
            assert!(
                !rendered.contains(&needle),
                "{what} renders secret material ({needle}): {rendered}"
            );
        }
    }
}

mod key_tree {
    use super::*;

    #[test]
    fn a_wrapped_subject_key_unwraps_to_the_bytes_that_were_wrapped_across_reopen() {
        let f = Fixture::new();
        let mut store = f.initialize();
        let alice = wrap_subject(&mut store, "alice");
        assert_eq!(unwrapped(&store, subject("alice")), alice);
        assert!(store.holds_data_key(subject("alice")));
        assert_eq!(store.wrapped_count(), 1);
        drop(store);

        for _ in 0..2 {
            let store = f.open().unwrap();
            assert_eq!(unwrapped(&store, subject("alice")), alice);
            assert_eq!(store.wrapped_count(), 1);
            assert_eq!(store.applied_through(), 0);
            assert_eq!(store.space_key_generation(NS, SPACE), Some(1));
        }
        assert!(f.records().is_empty(), "wrapping appends no record");
    }

    #[test]
    fn each_subject_and_each_tenant_holds_an_independent_key() {
        let f = Fixture::new();
        let mut store = f.initialize();
        let alice = wrap_subject(&mut store, "alice");
        let bob = wrap_subject(&mut store, "bob");
        assert_ne!(alice, bob);

        // The same space and subject names under another namespace are another key.
        store.mint_space_key(&ring(), "tenant-b", SPACE).unwrap();
        let other_alice = KeyId::subject_data_key("tenant-b", SPACE, "alice");
        assert_ne!(other_alice, subject("alice"));
        let other_material = generate_data_key().unwrap();
        store
            .wrap_data_key(
                &ring(),
                "tenant-b",
                SPACE,
                other_alice,
                other_material.as_ref(),
            )
            .unwrap();

        store
            .destroy_data_key(&f.signer, subject("alice"), 1)
            .unwrap();
        drop(store);
        let store = f.open().unwrap();
        assert!(matches!(
            store.unwrap_data_key(&ring(), NS, subject("alice")),
            Err(KeystoreError::KeyDestroyed { key_id, seq: 1 }) if key_id == subject("alice")
        ));
        assert_eq!(unwrapped(&store, subject("bob")), bob);
        assert_eq!(
            store
                .unwrap_data_key(&ring(), "tenant-b", other_alice)
                .unwrap()
                .as_slice(),
            other_material.as_ref()
        );
        assert_eq!(store.destroyed_count(), 1);
    }

    #[test]
    fn a_key_wrapped_for_one_namespace_does_not_open_under_another() {
        let f = Fixture::new();
        let mut store = f.initialize();
        wrap_subject(&mut store, "alice");
        assert!(matches!(
            store.unwrap_data_key(&ring(), "other-namespace", subject("alice")),
            Err(KeystoreError::Crypto(CryptoError::OpenFailed))
        ));
        assert!(matches!(
            store.name_tag_mac_key(&ring(), "other-namespace", SPACE),
            Err(KeystoreError::UnknownSpaceKey { key_id })
                if key_id == KeyId::space_key("other-namespace", SPACE)
        ));
    }

    #[test]
    fn a_ring_with_the_wrong_kek_or_without_its_id_is_refused_and_a_rotated_ring_still_opens() {
        let f = Fixture::new();
        let mut store = f.initialize();
        let alice = wrap_subject(&mut store, "alice");

        let wrong = KeyRing::new(1, &[9; 32]).unwrap();
        assert!(matches!(
            store.unwrap_data_key(&wrong, NS, subject("alice")),
            Err(KeystoreError::Crypto(CryptoError::OpenFailed))
        ));
        let missing = KeyRing::new(2, &[8; 32]).unwrap();
        assert!(matches!(
            store.unwrap_data_key(&missing, NS, subject("alice")),
            Err(KeystoreError::Crypto(CryptoError::UnknownKekId(1)))
        ));

        let mut rotated = KeyRing::new(2, &[1; 32]).unwrap();
        rotated.add(1, &[8; 32]).unwrap();
        assert_eq!(rotated.active(), 2);
        assert_eq!(
            store
                .unwrap_data_key(&rotated, NS, subject("alice"))
                .unwrap()
                .to_vec(),
            alice
        );
    }

    #[test]
    fn a_data_key_is_exactly_32_bytes_and_a_refused_one_persists_nothing() {
        let f = Fixture::new();
        let mut store = f.initialize();
        let before = f.bytes();
        for len in [0usize, 1, 31, 33, 64] {
            assert!(
                matches!(
                    store.wrap_data_key(&ring(), NS, SPACE, subject("alice"), &vec![7u8; len]),
                    Err(KeystoreError::InvalidDataKey)
                ),
                "a {len}-byte data key must be refused"
            );
        }
        assert_eq!(store.wrapped_count(), 0);
        assert_eq!(f.bytes(), before);
        store
            .wrap_data_key(&ring(), NS, SPACE, subject("alice"), &[7; 32])
            .unwrap();
        assert_eq!(unwrapped(&store, subject("alice")), [7u8; 32]);
    }

    #[test]
    fn a_slot_is_minted_and_wrapped_once_and_an_unknown_one_is_named() {
        let f = Fixture::new();
        let mut store = f.initialize();
        assert!(matches!(
            store.mint_space_key(&ring(), NS, SPACE),
            Err(KeystoreError::SpaceKeyExists { key_id }) if key_id == KeyId::space_key(NS, SPACE)
        ));
        assert!(matches!(
            store.wrap_data_key(&ring(), NS, "never-minted", subject("alice"), &[1; 32]),
            Err(KeystoreError::UnknownSpaceKey { key_id })
                if key_id == KeyId::space_key(NS, "never-minted")
        ));
        assert!(matches!(
            store.unwrap_data_key(&ring(), NS, subject("nobody")),
            Err(KeystoreError::UnknownDataKey { key_id }) if key_id == subject("nobody")
        ));

        let alice = wrap_subject(&mut store, "alice");
        let before = f.bytes();
        assert!(matches!(
            store.wrap_data_key(&ring(), NS, SPACE, subject("alice"), &[2; 32]),
            Err(KeystoreError::AlreadyWrapped { key_id }) if key_id == subject("alice")
        ));
        assert_eq!(unwrapped(&store, subject("alice")), alice);
        assert_eq!(f.bytes(), before);
    }

    #[test]
    fn a_shared_row_key_survives_one_subjects_erasure_and_dies_with_the_last_wrapping() {
        let f = Fixture::new();
        let mut store = f.initialize();
        wrap_subject(&mut store, "alice");
        wrap_subject(&mut store, "bob");
        let row_key = [0x33; 32];
        let held_by_alice = KeyId::row_key_wrapping(NS, SPACE, "alice", "row-1");
        let held_by_bob = KeyId::row_key_wrapping(NS, SPACE, "bob", "row-1");
        store
            .wrap_row_key(&ring(), NS, subject("alice"), held_by_alice, &row_key)
            .unwrap();
        store
            .wrap_row_key(&ring(), NS, subject("bob"), held_by_bob, &row_key)
            .unwrap();
        assert_eq!(store.wrappings_beneath(subject("alice")), [held_by_alice]);
        assert_eq!(store.keys_rooted_in_space(NS, SPACE).len(), 4);

        let mut at = 0;
        let mut erase = |store: &mut Keystore<FileReplica>, name: &str| {
            for wrapping in store.wrappings_beneath(subject(name)) {
                at += 1;
                store.destroy_data_key(&f.signer, wrapping, at).unwrap();
            }
            at += 1;
            store
                .destroy_data_key(&f.signer, subject(name), at)
                .unwrap();
        };

        erase(&mut store, "alice");
        drop(store);
        let mut store = f.open().unwrap();
        assert!(store.wrappings_beneath(subject("alice")).is_empty());
        assert!(matches!(
            store.unwrap_data_key(&ring(), NS, held_by_alice),
            Err(KeystoreError::KeyDestroyed { key_id, seq: 1 }) if key_id == held_by_alice
        ));
        assert_eq!(unwrapped(&store, held_by_bob), row_key);

        erase(&mut store, "bob");
        drop(store);
        let store = f.open().unwrap();
        assert!(matches!(
            store.unwrap_data_key(&ring(), NS, held_by_bob),
            Err(KeystoreError::KeyDestroyed { key_id, seq: 3 }) if key_id == held_by_bob
        ));
        assert_eq!(store.wrapped_count(), 0);
        assert_eq!(store.destroyed_count(), 4);
        assert_eq!(f.records().len(), 4);
    }
}

mod sealing {
    use super::*;

    fn binding() -> Binding<'static> {
        Binding::row(NS, "space/row-1", "memory-text")
    }

    #[test]
    fn sealing_round_trips_an_empty_and_a_one_mebibyte_plaintext() {
        let ring = ring();
        let empty = ring.seal(b"", binding()).unwrap();
        assert_eq!(empty.ciphertext.len(), 16, "an empty seal is the tag alone");
        assert!(ring.open(&empty, binding()).unwrap().is_empty());

        let large: Vec<u8> = (0..1usize << 20).map(|i| (i % 251) as u8).collect();
        let sealed = ring.seal(&large, binding()).unwrap();
        assert_eq!(sealed.ciphertext.len(), large.len() + 16);
        assert_ne!(&sealed.ciphertext[..large.len()], large.as_slice());
        assert_eq!(ring.open(&sealed, binding()).unwrap().as_slice(), large);

        let again = ring.seal(&large, binding()).unwrap();
        assert_ne!(again.nonce, sealed.nonce, "every seal draws a fresh nonce");
    }

    #[test]
    fn no_tampered_ciphertext_tag_nonce_or_key_id_opens() {
        let mut ring = ring();
        let sealed = ring.seal(b"a provider key", binding()).unwrap();
        let last = sealed.ciphertext.len() - 1;
        for index in [0, last / 2, last - 16, last] {
            let mut tampered = sealed.clone();
            tampered.ciphertext[index] ^= 0x01;
            assert_eq!(
                ring.open(&tampered, binding()).err(),
                Some(CryptoError::OpenFailed),
                "a flipped ciphertext byte {index} must not open"
            );
        }
        for index in [0, sealed.nonce.len() - 1] {
            let mut tampered = sealed.clone();
            tampered.nonce[index] ^= 0x80;
            assert_eq!(
                ring.open(&tampered, binding()).err(),
                Some(CryptoError::OpenFailed)
            );
        }
        for keep in [last, 16, 15, 1, 0] {
            let mut truncated = sealed.clone();
            truncated.ciphertext.truncate(keep);
            assert_eq!(
                ring.open(&truncated, binding()).err(),
                Some(CryptoError::OpenFailed),
                "a ciphertext cut to {keep} bytes must not open"
            );
        }

        let mut renamed = sealed.clone();
        renamed.kek_id = 2;
        assert_eq!(
            ring.open(&renamed, binding()).err(),
            Some(CryptoError::UnknownKekId(2))
        );
        ring.add(2, &[9; 32]).unwrap();
        assert_eq!(
            ring.open(&renamed, binding()).err(),
            Some(CryptoError::OpenFailed)
        );
        assert_eq!(
            ring.open(&sealed, binding()).unwrap().to_vec(),
            b"a provider key"
        );
    }

    #[test]
    fn a_ciphertext_moved_to_another_binding_never_opens() {
        let ring = ring();
        let sealed = ring.seal(b"payload", Binding::row("a", "r", "p")).unwrap();
        for other in [
            Binding::row("b", "r", "p"),
            Binding::row("a", "r2", "p"),
            Binding::row("a", "r", "q"),
            Binding::row("ar", "", "p"),
            Binding::credential("a", "r", "p"),
        ] {
            assert_eq!(
                ring.open(&sealed, other).err(),
                Some(CryptoError::OpenFailed),
                "{other:?} must not open a row sealed for (a, r, p)"
            );
        }
        assert_eq!(
            ring.open(&sealed, Binding::row("a", "r", "p"))
                .unwrap()
                .to_vec(),
            b"payload"
        );
    }

    #[test]
    fn key_material_of_the_wrong_length_is_a_typed_refusal() {
        for len in [0usize, 1, 31, 33, 64] {
            let bytes = vec![3u8; len];
            assert!(matches!(
                KeyRing::new(1, &bytes),
                Err(CryptoError::InvalidKek)
            ));
            assert!(matches!(
                LogSigner::from_seed(&bytes),
                Err(LogError::InvalidSigningKey)
            ));
            assert!(matches!(
                LogVerifier::from_bytes(&bytes),
                Err(LogError::InvalidSigningKey)
            ));
            assert!(SpaceKey::from_unwrapped(Zeroizing::new(bytes)).is_err());
        }
        let split_char = format!("a{}a", "é".repeat(31));
        assert_eq!(split_char.len(), 64);
        for text in [
            String::new(),
            "00".repeat(31),
            "zz".repeat(32),
            "é".repeat(32),
            split_char,
        ] {
            assert!(
                matches!(
                    from_supplied_hex(&text),
                    Err(KekFileError::Generate(CryptoError::InvalidKek))
                ),
                "{text:?} is not a key"
            );
        }
        assert!(from_supplied_hex(&format!("  {}\n", "0f".repeat(32))).is_ok());
    }
}

mod crypto_shred {
    use super::*;

    #[test]
    fn a_destroyed_subject_key_never_unwraps_again_and_its_payload_stays_sealed() {
        let f = Fixture::new();
        let mut store = f.initialize();
        let alice = wrap_subject(&mut store, "alice");
        let payload_ring = KeyRing::new(1, &alice).unwrap();
        let payload_binding = Binding::row(NS, "space/memory-1", "memory-text");
        let payload = payload_ring
            .seal(b"alice's private note", payload_binding)
            .unwrap();
        drop(payload_ring);

        let destroyed = store
            .destroy_data_key(&f.signer, subject("alice"), 42)
            .unwrap();
        assert!(destroyed.key_was_live);
        assert_eq!(destroyed.tombstone.seq, 1);
        assert_eq!(destroyed.tombstone.recorded_at_unix_ms, 42);
        assert!(!store.holds_data_key(subject("alice")));
        assert_eq!(store.wrapped_count(), 0);
        drop(store);

        assert!(
            !contains_window(&f.bytes(), &alice),
            "the state file holds no plaintext data key"
        );
        for _ in 0..2 {
            let store = f.open().unwrap();
            assert!(matches!(
                store.unwrap_data_key(&ring(), NS, subject("alice")),
                Err(KeystoreError::KeyDestroyed { key_id, seq: 1 }) if key_id == subject("alice")
            ));
            assert_eq!(
                store.tombstone(subject("alice")),
                Some(&destroyed.tombstone)
            );
            assert_eq!(store.applied_through(), 1);
        }
        let stranger = KeyRing::new(1, generate_data_key().unwrap().as_ref()).unwrap();
        assert_eq!(
            stranger.open(&payload, payload_binding).err(),
            Some(CryptoError::OpenFailed)
        );
    }

    #[test]
    fn a_restored_backup_is_refused_until_replay_destroys_the_resurrected_key() {
        let f = Fixture::new();
        let mut store = f.initialize();
        wrap_subject(&mut store, "alice");
        let bob = wrap_subject(&mut store, "bob");
        let backup = f.bytes();
        let destroyed = store
            .destroy_data_key(&f.signer, subject("alice"), 1)
            .unwrap();
        drop(store);

        fs::write(&f.state, &backup).unwrap();
        assert!(matches!(
            f.open(),
            Err(KeystoreError::BehindDestructionLog {
                applied_through: 0,
                anchored_head: 1,
                missing: 1
            })
        ));
        assert_eq!(f.bytes(), backup, "a refused open writes nothing");

        let replica = FileReplica::open_existing(&f.replica).unwrap();
        let verifier = f.signer.verifier();
        assert_eq!(
            replay_destructions(&f.state, &replica, &verifier).unwrap(),
            Replayed {
                from_seq: 0,
                through_seq: 1,
                keys_destroyed: 1
            }
        );
        let replayed = f.bytes();
        assert_eq!(
            replay_destructions(&f.state, &replica, &verifier).unwrap(),
            Replayed {
                from_seq: 1,
                through_seq: 1,
                keys_destroyed: 0
            },
            "a replay run twice is a replay run once"
        );
        assert_eq!(f.bytes(), replayed);

        let store = f.open().unwrap();
        assert!(matches!(
            store.unwrap_data_key(&ring(), NS, subject("alice")),
            Err(KeystoreError::KeyDestroyed { seq: 1, .. })
        ));
        assert_eq!(
            store.tombstone(subject("alice")).unwrap().record_hash,
            destroyed.evidence.logged().unwrap().hash()
        );
        assert_eq!(unwrapped(&store, subject("bob")), bob);
    }

    #[test]
    fn destroying_twice_appends_one_record_and_returns_the_first_evidence() {
        let f = Fixture::new();
        let mut store = f.initialize();
        wrap_subject(&mut store, "alice");
        let first = store
            .destroy_data_key(&f.signer, subject("alice"), 1)
            .unwrap();
        assert!(first.key_was_live);
        let records = f.records();
        let tree = replica_tree(&f.replica);
        let state = f.bytes();

        let second = store
            .destroy_data_key(&f.signer, subject("alice"), 99)
            .unwrap();
        assert!(!second.key_was_live);
        assert_eq!(second.evidence, first.evidence);
        assert_eq!(second.tombstone, first.tombstone);
        assert_eq!(store.applied_through(), 1);
        assert_eq!(f.bytes(), state);
        assert_eq!(replica_tree(&f.replica), tree);
        drop(store);

        let mut store = f.open().unwrap();
        let third = store
            .destroy_data_key(&f.signer, subject("alice"), 100)
            .unwrap();
        assert_eq!(third.evidence, first.evidence);
        assert_eq!(third.tombstone.recorded_at_unix_ms, 1);
        assert_eq!(f.records(), records);
        assert_eq!(f.bytes(), state);
    }

    #[test]
    fn a_destroyed_subject_is_never_wrapped_again_nor_holds_a_row_key() {
        let f = Fixture::new();
        let mut store = f.initialize();
        wrap_subject(&mut store, "alice");
        store
            .destroy_data_key(&f.signer, subject("alice"), 1)
            .unwrap();
        drop(store);

        let mut store = f.open().unwrap();
        let state = f.bytes();
        for material in [[0u8; 32], *generate_data_key().unwrap()] {
            assert!(matches!(
                store.wrap_data_key(&ring(), NS, SPACE, subject("alice"), &material),
                Err(KeystoreError::KeyDestroyed { key_id, seq: 1 }) if key_id == subject("alice")
            ));
        }
        let row = KeyId::row_key_wrapping(NS, SPACE, "alice", "row-after-erasure");
        assert!(matches!(
            store.wrap_row_key(&ring(), NS, subject("alice"), row, &[4; 32]),
            Err(KeystoreError::KeyDestroyed { key_id, seq: 1 }) if key_id == subject("alice")
        ));
        assert_eq!(store.wrapped_count(), 0);
        assert_eq!(f.bytes(), state);

        // A re-created subject is a new epoch, and a new epoch is a new id.
        let reborn = KeyId::subject_data_key(NS, SPACE, "alice#epoch-2");
        store
            .wrap_data_key(&ring(), NS, SPACE, reborn, &[5; 32])
            .unwrap();
        assert_eq!(unwrapped(&store, reborn), [5u8; 32]);
    }

    #[test]
    fn erasing_a_key_that_was_never_wrapped_is_still_recorded_and_blocks_a_later_wrap() {
        let f = Fixture::new();
        let mut store = f.initialize();
        let ghost = subject("ghost");
        let destroyed = store.destroy_data_key(&f.signer, ghost, 7).unwrap();
        assert!(!destroyed.key_was_live);
        assert_eq!(destroyed.tombstone.seq, 1);
        let records = f.records();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].record.key_id, ghost);
        assert_eq!(destroyed.evidence, DestructionEvidence::Logged(records[0]));
        drop(store);

        let mut store = f.open().unwrap();
        assert!(matches!(
            store.wrap_data_key(&ring(), NS, SPACE, ghost, &[1; 32]),
            Err(KeystoreError::KeyDestroyed { seq: 1, .. })
        ));
    }

    #[test]
    fn a_purge_kills_every_key_beneath_the_space_and_spares_the_next_space() {
        let f = Fixture::new();
        let mut store = f.initialize();
        wrap_subject(&mut store, "alice");
        let row = KeyId::row_key_wrapping(NS, SPACE, "alice", "row-1");
        store
            .wrap_row_key(&ring(), NS, subject("alice"), row, &[3; 32])
            .unwrap();
        store.mint_space_key(&ring(), NS, "other").unwrap();
        let bob = KeyId::subject_data_key(NS, "other", "bob");
        store
            .wrap_data_key(&ring(), NS, "other", bob, &[6; 32])
            .unwrap();
        let space = KeyId::space_key(NS, SPACE);

        let purged = store.destroy_space_key(&f.signer, NS, SPACE, 10).unwrap();
        assert_eq!(purged.keys_orphaned, 2);
        assert!(purged.space_key.key_was_live);
        assert_eq!(purged.space_key.key_id, space);
        assert_eq!(purged.space_key.tombstone.seq, 1);
        drop(store);

        let mut store = f.open().unwrap();
        for dead in [subject("alice"), row] {
            assert!(
                matches!(
                    store.unwrap_data_key(&ring(), NS, dead),
                    Err(KeystoreError::KeyDestroyed { key_id, seq: 1 }) if key_id == space
                ),
                "{dead} must cite the record that destroyed its space"
            );
            assert!(!store.holds_data_key(dead));
        }
        assert!(matches!(
            store.name_tag_mac_key(&ring(), NS, SPACE),
            Err(KeystoreError::SpaceKeyDestroyed { key_id, seq: 1 }) if key_id == space
        ));
        assert!(matches!(
            store.mint_space_key(&ring(), NS, SPACE),
            Err(KeystoreError::SpaceKeyDestroyed { seq: 1, .. })
        ));
        assert!(!store.holds_space_key(NS, SPACE));
        assert_eq!(store.keys_rooted_in_space(NS, SPACE).len(), 2);
        assert_eq!(unwrapped(&store, bob), [6u8; 32]);
        assert!(store.holds_space_key(NS, "other"));
    }

    #[test]
    fn wrapping_into_a_purged_space_cites_the_record_that_purged_it() {
        let f = Fixture::new();
        let mut store = f.initialize();
        store.destroy_space_key(&f.signer, NS, SPACE, 1).unwrap();
        let result = store.wrap_data_key(&ring(), NS, SPACE, subject("carol"), &[1; 32]);
        assert!(
            matches!(
                result,
                Err(KeystoreError::SpaceKeyDestroyed { key_id, seq: 1 })
                    if key_id == KeyId::space_key(NS, SPACE)
            ),
            "{result:?}"
        );
    }

    #[test]
    fn an_unconfirmed_erasure_leaves_the_key_and_the_next_open_completes_it() {
        let f = Fixture::new();
        let mut store = f.initialize();
        let alice = wrap_subject(&mut store, "alice");
        drop(store);

        let replica = FileReplica::open_existing(&f.replica).unwrap();
        let mut store =
            Keystore::open(&f.state, RejectAppend(replica), f.signer.verifier()).unwrap();
        assert!(matches!(
            store.destroy_data_key(&f.signer, subject("alice"), 5),
            Err(KeystoreError::ErasureUnconfirmed {
                seq: 1,
                source: ReplicaError::Unavailable { .. }
            })
        ));
        assert_eq!(unwrapped(&store, subject("alice")), alice);
        assert!(store.tombstone(subject("alice")).is_none());
        assert_eq!(store.applied_through(), 0);
        drop(store);
        assert!(f.records().is_empty());

        let store = f.open().unwrap();
        let records = f.records();
        assert_eq!(records.len(), 1);
        assert_eq!(records[0].record.key_id, subject("alice"));
        assert_eq!(records[0].record.recorded_at_unix_ms, 5);
        assert_eq!(store.applied_through(), 1);
        assert_eq!(
            store.tombstone(subject("alice")).unwrap().record_hash,
            records[0].hash()
        );
        assert!(matches!(
            store.unwrap_data_key(&ring(), NS, subject("alice")),
            Err(KeystoreError::KeyDestroyed { seq: 1, .. })
        ));
        drop(store);
        let completed = f.bytes();
        assert_eq!(f.open().unwrap().applied_through(), 1);
        assert_eq!(f.bytes(), completed, "a completed recovery is not redone");
    }
}

mod destruction_log {
    use super::*;

    #[test]
    fn every_destruction_is_one_signed_contiguous_record_its_tombstone_carries() {
        let f = Fixture::new();
        let records = f.three_destructions();
        let verifier = f.signer.verifier();
        assert_eq!(records.len(), 3);
        assert_eq!(
            verify_chain(&records, 1, GENESIS, &verifier).unwrap(),
            records[2].hash()
        );
        let store = f.open().unwrap();
        for (index, name) in ["alice", "bob", "carol"].into_iter().enumerate() {
            let record = records[index];
            assert_eq!(record.record.seq, index as u64 + 1);
            assert_eq!(record.record.key_id, subject(name));
            assert_eq!(record.record.recorded_at_unix_ms, index as u64 + 1);
            let tombstone = store.tombstone(subject(name)).unwrap();
            assert_eq!(tombstone.seq, record.record.seq);
            assert_eq!(tombstone.record_hash, record.hash());
        }
        drop(store);

        let foreign = LogSigner::from_seed(&[1; 32]).unwrap();
        assert!(matches!(
            Keystore::open(
                &f.state,
                FileReplica::open_existing(&f.replica).unwrap(),
                foreign.verifier()
            ),
            Err(KeystoreError::Chain(LogError::BadSignature { seq: 1 }))
        ));
    }

    #[test]
    fn a_record_round_trips_its_encoding_at_the_extremes_and_refuses_a_malformed_frame() {
        let signer = LogSigner::from_seed(&[7; 32]).unwrap();
        for record in [
            DestructionRecord {
                seq: 1,
                prev: GENESIS,
                key_id: KeyId::from_bytes([0; 32]),
                recorded_at_unix_ms: 0,
            },
            DestructionRecord {
                seq: u64::MAX,
                prev: [0xff; 32],
                key_id: KeyId::from_bytes([0xee; 32]),
                recorded_at_unix_ms: u64::MAX,
            },
        ] {
            assert_eq!(DestructionRecord::from_bytes(&record.to_bytes()), record);
            let signed = signer.sign(&record);
            assert_eq!(
                SignedRecord::from_bytes(&signed.to_bytes(), 7).unwrap(),
                signed
            );
            signer.verifier().verify(&signed).unwrap();
        }
        for len in [
            0,
            1,
            SIGNED_RECORD_LEN - 1,
            SIGNED_RECORD_LEN + 1,
            2 * SIGNED_RECORD_LEN,
        ] {
            assert!(matches!(
                SignedRecord::from_bytes(&vec![1u8; len], 7),
                Err(LogError::Malformed { seq: 7, .. })
            ));
        }
        assert!(matches!(
            SignedRecord::from_bytes(&[0; SIGNED_RECORD_LEN], 7),
            Err(LogError::Malformed { seq: 7, .. })
        ));
    }
}

mod custody_faults {
    use super::*;

    #[test]
    fn a_missing_replica_directory_refuses_the_open_and_writes_nothing() {
        let f = Fixture::new();
        f.three_destructions();
        f.remove_replica();
        let state = f.bytes();
        assert!(matches!(
            f.open(),
            Err(KeystoreError::ReplicaUnavailable(ReplicaError::Missing { path })) if path == f.replica
        ));
        assert_eq!(f.bytes(), state);
        assert!(
            !f.replica.try_exists().unwrap(),
            "the open restores no replica"
        );
    }

    #[test]
    fn a_recreated_empty_replica_refuses_a_keystore_that_applied_a_destruction() {
        let f = Fixture::new();
        let mut store = f.initialize();
        wrap_subject(&mut store, "alice");
        store
            .destroy_data_key(&f.signer, subject("bob"), 1)
            .unwrap();
        drop(store);
        f.remove_replica();
        let state = f.bytes();

        assert!(matches!(
            f.open_fresh_replica(),
            Err(KeystoreError::Diverged { seq: 1, .. })
        ));
        assert_eq!(f.bytes(), state);
        assert!(
            replica_tree(&f.replica).is_empty(),
            "nothing is written to the new volume"
        );
    }

    #[test]
    fn a_recreated_empty_replica_admits_a_keystore_that_never_destroyed_a_key() {
        let f = Fixture::new();
        let mut store = f.initialize();
        let alice = wrap_subject(&mut store, "alice");
        drop(store);
        f.remove_replica();

        let mut store = f.open_fresh_replica().unwrap();
        assert_eq!(unwrapped(&store, subject("alice")), alice);
        let destroyed = store
            .destroy_data_key(&f.signer, subject("alice"), 1)
            .unwrap();
        assert_eq!(destroyed.tombstone.seq, 1);
        assert_eq!(f.records(), [destroyed.evidence.logged().unwrap()]);
    }

    #[test]
    fn a_log_that_lost_its_tail_record_diverges() {
        let f = Fixture::new();
        f.three_destructions();
        f.remove_record(3);
        let state = f.bytes();
        assert!(matches!(
            f.open(),
            Err(KeystoreError::Diverged { seq: 3, .. })
        ));
        assert_eq!(f.bytes(), state);
    }

    #[test]
    fn a_log_with_a_gap_does_not_verify() {
        let f = Fixture::new();
        f.three_destructions();
        f.remove_record(2);
        assert!(matches!(
            f.open(),
            Err(KeystoreError::Chain(LogError::SeqMismatch {
                expected: 2,
                found: 3
            }))
        ));
    }

    #[test]
    fn a_truncated_record_file_is_a_typed_replica_fault() {
        let f = Fixture::new();
        let records = f.three_destructions();
        let bytes = records[1].to_bytes();
        for keep in [0, 1, 100, SIGNED_RECORD_LEN - 1] {
            f.rewrite_record(2, &bytes[..keep]);
            assert!(
                matches!(
                    f.open(),
                    Err(KeystoreError::ReplicaUnavailable(ReplicaError::Malformed {
                        seq: 2,
                        ..
                    }))
                ),
                "a record cut to {keep} bytes"
            );
        }
        f.rewrite_record(2, &bytes);
        assert_eq!(f.open().unwrap().applied_through(), 3);
    }

    #[test]
    fn a_rewritten_record_or_a_foreign_append_does_not_verify_and_a_genuine_one_is_behind() {
        let f = Fixture::new();
        let records = f.three_destructions();
        let state = f.bytes();

        let mut rewritten = records[0].to_bytes();
        rewritten[40] ^= 0x01; // the key id
        f.rewrite_record(1, &rewritten);
        assert!(matches!(
            f.open(),
            Err(KeystoreError::Chain(LogError::BadSignature { seq: 1 }))
        ));
        f.rewrite_record(1, &records[0].to_bytes());

        let mut resigned = records[2].to_bytes();
        resigned[SIGNED_RECORD_LEN - 1] ^= 0x01;
        f.rewrite_record(3, &resigned);
        assert!(matches!(
            f.open(),
            Err(KeystoreError::Chain(LogError::BadSignature { seq: 3 }))
        ));
        f.rewrite_record(3, &records[2].to_bytes());

        let next = DestructionRecord {
            seq: 4,
            prev: records[2].hash(),
            key_id: subject("dave"),
            recorded_at_unix_ms: 4,
        };
        let foreign = LogSigner::from_seed(&[1; 32]).unwrap().sign(&next);
        fs::write(f.record_path(4), foreign.to_bytes()).unwrap();
        assert!(matches!(
            f.open(),
            Err(KeystoreError::Chain(LogError::BadSignature { seq: 4 }))
        ));
        f.remove_record(4);

        fs::write(f.record_path(4), f.signer.sign(&next).to_bytes()).unwrap();
        assert!(matches!(
            f.open(),
            Err(KeystoreError::BehindDestructionLog {
                applied_through: 3,
                anchored_head: 4,
                missing: 1
            })
        ));
        assert_eq!(f.bytes(), state, "no refused open writes the state file");
    }

    #[test]
    fn a_truncated_or_empty_state_file_is_malformed_not_a_panic() {
        let f = Fixture::new();
        let mut store = f.initialize();
        wrap_subject(&mut store, "alice");
        drop(store);
        let state = f.bytes();
        for keep in [0, 1, state.len() / 2, state.len() - 1] {
            fs::write(&f.state, &state[..keep]).unwrap();
            assert!(
                matches!(f.open(), Err(KeystoreError::StateMalformed { ref path, .. }) if *path == f.state),
                "a state file cut to {keep} of {} bytes",
                state.len()
            );
        }
        fs::write(&f.state, &state).unwrap();
        assert_eq!(f.open().unwrap().wrapped_count(), 1);
    }

    #[test]
    fn a_leftover_staging_file_refuses_the_open() {
        let f = Fixture::new();
        drop(f.initialize());
        let stage = f.state.with_extension("tmp");
        fs::write(&stage, b"interrupted commit").unwrap();
        assert!(matches!(f.open(), Err(KeystoreError::Persistence(_))));
        assert_eq!(fs::read(&stage).unwrap(), b"interrupted commit");
        fs::remove_file(&stage).unwrap();
        assert!(f.open().is_ok());
    }

    #[test]
    fn no_flipped_bit_in_the_state_file_yields_a_different_key_or_a_panic() {
        let f = Fixture::new();
        let mut store = f.initialize();
        let alice = wrap_subject(&mut store, "alice");
        wrap_subject(&mut store, "bob");
        store
            .destroy_data_key(&f.signer, subject("bob"), 1)
            .unwrap();
        drop(store);
        let original = f.bytes();
        let tree = replica_tree(&f.replica);

        for index in 0..original.len() {
            let mut flipped = original.clone();
            flipped[index] ^= 0x01;
            fs::write(&f.state, &flipped).unwrap();
            let outcome = catch_unwind(AssertUnwindSafe(|| {
                f.open().ok().map(|store| {
                    store
                        .unwrap_data_key(&ring(), NS, subject("alice"))
                        .map(|material| material.to_vec())
                })
            }));
            match outcome {
                Err(_) => panic!("flipping a bit of state byte {index} panicked"),
                Ok(Some(Ok(material))) => assert_eq!(
                    material, alice,
                    "flipping a bit of state byte {index} opened a different key"
                ),
                Ok(_) => {}
            }
        }

        fs::write(&f.state, &original).unwrap();
        assert_eq!(unwrapped(&f.open().unwrap(), subject("alice")), alice);
        assert_eq!(
            replica_tree(&f.replica),
            tree,
            "no tampered open wrote the log"
        );
    }
}

mod reanchor {
    use super::*;

    #[test]
    fn a_keystore_that_lost_its_replica_reopens_after_a_reanchor_and_keeps_erasing() {
        let f = Fixture::new();
        let mut store = f.initialize();
        wrap_subject(&mut store, "alice");
        let bob = wrap_subject(&mut store, "bob");
        let alice_destroyed = store
            .destroy_data_key(&f.signer, subject("alice"), 1)
            .unwrap();
        drop(store);
        f.remove_replica();
        assert!(matches!(
            f.open(),
            Err(KeystoreError::ReplicaUnavailable(
                ReplicaError::Missing { .. }
            ))
        ));

        let verifier = f.signer.verifier();
        let reanchored = reanchor_destruction_log(
            &f.state,
            CustodyKind::Namespace,
            &f.replica,
            &f.signer,
            &verifier,
            1,
            50,
        )
        .unwrap();
        assert_eq!(reanchored.attested_head, 1);
        assert_eq!(
            reanchored.attested_hash,
            alice_destroyed.evidence.logged().unwrap().hash()
        );
        assert_eq!(reanchored.pending_carried, 0);

        let mut store = f.open().unwrap();
        assert_eq!(store.applied_through(), 2);
        assert!(matches!(
            store.unwrap_data_key(&ring(), NS, subject("alice")),
            Err(KeystoreError::KeyDestroyed { seq: 1, .. })
        ));
        assert_eq!(unwrapped(&store, subject("bob")), bob);
        let bob_destroyed = store
            .destroy_data_key(&f.signer, subject("bob"), 60)
            .unwrap();
        assert_eq!(bob_destroyed.tombstone.seq, 3);
        assert_eq!(
            f.records(),
            [reanchored.record, bob_destroyed.evidence.logged().unwrap()]
        );
        drop(store);

        let mut store = f.open().unwrap();
        assert!(matches!(
            store.unwrap_data_key(&ring(), NS, subject("bob")),
            Err(KeystoreError::KeyDestroyed { seq: 3, .. })
        ));
        assert_eq!(
            store
                .destroy_data_key(&f.signer, subject("alice"), 70)
                .unwrap()
                .evidence,
            DestructionEvidence::BeforeReanchor { anchor_seq: 2 }
        );
        assert!(matches!(
            reanchor_destruction_log(
                &f.state,
                CustodyKind::Namespace,
                &f.replica,
                &f.signer,
                &verifier,
                3,
                80,
            ),
            Err(KeystoreError::ReplicaPresent { .. })
        ));
    }

    #[test]
    fn a_reanchor_of_a_keystore_that_does_not_exist_is_refused_and_publishes_nothing() {
        let f = Fixture::new();
        assert!(matches!(
            reanchor_destruction_log(
                &f.state,
                CustodyKind::Namespace,
                &f.replica,
                &f.signer,
                &f.signer.verifier(),
                0,
                1,
            ),
            Err(KeystoreError::State { ref path, .. }) if *path == f.state
        ));
        assert!(!f.replica.try_exists().unwrap());
        assert!(!f.state.try_exists().unwrap());
    }
}

mod key_ids {
    use super::*;

    #[test]
    fn key_ids_are_domain_separated_and_unambiguous_at_their_boundaries() {
        let ids = [
            KeyId::space_key("", ""),
            KeyId::space_payload_key("", ""),
            KeyId::subject_data_key("", "", ""),
            KeyId::row_key_wrapping("", "", "", ""),
            KeyId::reanchor_attestation(0, &GENESIS),
            KeyId::reanchor_attestation(u64::MAX, &GENESIS),
            KeyId::reanchor_attestation(0, &[0xff; 32]),
            KeyId::subject_data_key("ns", "ab", "c"),
            KeyId::subject_data_key("ns", "a", "bc"),
            KeyId::subject_data_key("nsa", "b", "c"),
            KeyId::subject_data_key("ns", "a", "Alice"),
            KeyId::subject_data_key("ns", "a", "alice"),
            KeyId::subject_data_key("ns", "a", "\u{e9}"),
            KeyId::subject_data_key("ns", "a", "e\u{301}"),
            KeyId::space_key("ns", "a"),
            KeyId::space_payload_key("ns", "a"),
        ];
        let distinct: std::collections::BTreeSet<_> = ids.iter().collect();
        assert_eq!(distinct.len(), ids.len(), "{ids:?}");
        assert_eq!(subject("alice"), subject("alice"), "an id is recomputable");
    }

    #[test]
    fn a_key_id_renders_as_lowercase_hex_and_round_trips_its_bytes() {
        for bytes in [[0u8; 32], [0xff; 32], secret(3)] {
            let id = KeyId::from_bytes(bytes);
            assert_eq!(*id.as_bytes(), bytes);
            let shown = id.to_string();
            assert_eq!(shown, hex(&bytes));
            assert_eq!(shown.len(), 64);
            assert_eq!(format!("{id:?}"), format!("KeyId({shown})"));
        }
    }

    #[test]
    fn subjects_named_at_the_boundaries_are_wrapped_and_erased_like_any_other() {
        let f = Fixture::new();
        let mut store = f.initialize();
        let long = "s".repeat(64 * 1024);
        let names = ["", "unicode \u{1f600} subject", long.as_str()];
        let materials: Vec<_> = names
            .iter()
            .map(|name| wrap_subject(&mut store, name))
            .collect();
        store
            .destroy_data_key(&f.signer, subject(names[0]), 1)
            .unwrap();
        drop(store);

        let store = f.open().unwrap();
        assert!(matches!(
            store.unwrap_data_key(&ring(), NS, subject("")),
            Err(KeystoreError::KeyDestroyed { seq: 1, .. })
        ));
        for (name, material) in names.iter().zip(&materials).skip(1) {
            assert_eq!(unwrapped(&store, subject(name)), material);
        }
        assert_eq!(store.wrapped_count(), 2);
    }
}

mod no_secret_output {
    use super::*;

    #[test]
    fn no_public_type_renders_key_material() {
        let kek = secret(1);
        let ring = KeyRing::new(1, &kek).unwrap();
        assert_hides(&format!("{ring:?}"), &kek, "KeyRing");

        let plaintext = secret(2);
        let sealed = ring
            .seal(&plaintext, Binding::row(NS, "row", "purpose"))
            .unwrap();
        for rendered in [format!("{sealed:?}"), format!("{sealed:#?}")] {
            assert_hides(&rendered, &plaintext, "SealedSecret");
            assert_hides(&rendered, &sealed.ciphertext, "SealedSecret");
        }

        let seed = secret(3);
        let signer = LogSigner::from_seed(&seed).unwrap();
        assert_hides(&format!("{signer:?}"), &seed, "LogSigner");

        let space_material = secret(4);
        let space_key = SpaceKey::from_unwrapped(Zeroizing::new(space_material.to_vec())).unwrap();
        assert_hides(&format!("{space_key:?}"), &space_material, "SpaceKey");
        let tag_key = space_key.name_tag_mac_key();
        assert_hides(&format!("{tag_key:?}"), tag_key.as_bytes(), "NameTagMacKey");
    }

    #[test]
    fn a_keystore_its_errors_and_its_files_carry_no_plaintext_key() {
        let f = Fixture::new();
        let mut store = f.initialize();
        let data_key = secret(5);
        store
            .wrap_data_key(&ring(), NS, SPACE, subject("alice"), &data_key)
            .unwrap();
        let tag_key = store.name_tag_mac_key(&ring(), NS, SPACE).unwrap();
        for rendered in [format!("{store:?}"), format!("{tag_key:?}")] {
            assert_hides(&rendered, &data_key, "Keystore");
            assert_hides(&rendered, tag_key.as_bytes(), "Keystore");
        }

        let errors = [
            store
                .wrap_data_key(&ring(), NS, SPACE, subject("bob"), &data_key[..31])
                .unwrap_err(),
            store
                .unwrap_data_key(&KeyRing::new(1, &secret(6)).unwrap(), NS, subject("alice"))
                .unwrap_err(),
            store
                .wrap_data_key(&ring(), NS, SPACE, subject("alice"), &data_key)
                .unwrap_err(),
        ];
        for error in &errors {
            for rendered in [error.to_string(), format!("{error:?}")] {
                assert_hides(&rendered, &data_key, "KeystoreError");
                assert_hides(&rendered, &secret(6), "KeystoreError");
            }
        }
        store
            .destroy_data_key(&f.signer, subject("alice"), 1)
            .unwrap();
        drop(store);

        assert!(!contains_window(&f.bytes(), &data_key[..16]));
        for bytes in replica_tree(&f.replica).values() {
            assert!(!contains_window(bytes, &data_key[..16]));
        }
    }

    #[test]
    fn a_malformed_kek_never_echoes_its_key_text() {
        let kek = secret(7);
        let text = hex(&kek);
        let dir = tempfile::tempdir().unwrap();
        fs::write(
            dir.path().join(KEK_FILE_NAME),
            format!("1 {}\n", &text[..63]),
        )
        .unwrap();
        let error = load_or_create(dir.path()).unwrap_err();
        assert!(matches!(error, KekFileError::Malformed { line: 1, .. }));
        for rendered in [error.to_string(), format!("{error:?}")] {
            assert_hides(&rendered, &kek[..31], "KekFileError");
        }

        let error = from_supplied_hex(&format!("{}zz", &text[..62])).unwrap_err();
        for rendered in [error.to_string(), format!("{error:?}")] {
            assert_hides(&rendered, &kek[..31], "KekFileError");
        }
    }
}
