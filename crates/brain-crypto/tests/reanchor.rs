use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use brain_crypto::{
    reanchor_destruction_log, replay_destructions, verify_chain, ChainHash, Confirmation,
    DestructionRecord, FileReplica, GenerationKeyNames, GenerationKeystore, KeyId, KeyRing,
    Keystore, KeystoreError, LogSigner, Reanchored, ReplicaError, SignedRecord, WriteOnceReplica,
    GENESIS,
};
use tempfile::TempDir;

struct Fixture {
    _root: TempDir,
    state: PathBuf,
    replica: PathBuf,
    staging: PathBuf,
    signer: LogSigner,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        Self {
            state: root.path().join("keys"),
            replica: root.path().join("log"),
            staging: root.path().join("log.reanchor-staging"),
            signer: LogSigner::from_seed(&[7; 32]).unwrap(),
            _root: root,
        }
    }

    fn initialize(&self) -> Keystore<FileReplica> {
        let mut store = Keystore::open(
            &self.state,
            FileReplica::new(&self.replica).unwrap(),
            self.signer.verifier(),
        )
        .unwrap();
        if !store.holds_space_key("namespace", "space") {
            store.mint_space_key(&ring(), "namespace", "space").unwrap();
        }
        store
    }

    fn open(&self) -> Result<Keystore<FileReplica>, KeystoreError> {
        Keystore::open(
            &self.state,
            FileReplica::open_existing(&self.replica)?,
            self.signer.verifier(),
        )
    }

    fn reanchor(&self, head: u64) -> Result<Reanchored, KeystoreError> {
        reanchor_destruction_log(
            &self.state,
            &self.replica,
            &self.signer,
            &self.signer.verifier(),
            head,
            100,
        )
    }

    fn attestation(&self, head: u64, prev: ChainHash) -> SignedRecord {
        self.signer.sign(&DestructionRecord {
            seq: head + 1,
            prev,
            key_id: KeyId::reanchor_attestation(head, &prev),
            recorded_at_unix_ms: 100,
        })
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

    fn remove_replica(&self) {
        fs::remove_dir_all(&self.replica).unwrap();
    }

    fn interrupted_stage(&self, seq: u64) {
        let staging = FileReplica::new(&self.staging).unwrap();
        fs::write(staging.record_path(seq), b"partial").unwrap();
    }

    fn pending_after_one_destruction(&self) -> (SignedRecord, KeyId) {
        let mut store = self.initialize();
        let prior = store
            .destroy_data_key(&self.signer, subject("prior"), 1)
            .unwrap()
            .evidence
            .logged()
            .unwrap();
        drop(store);
        let replica = FileReplica::open_existing(&self.replica).unwrap();
        let mut store =
            Keystore::open(&self.state, RejectAppend(replica), self.signer.verifier()).unwrap();
        let key = subject("pending");
        store
            .wrap_data_key(&ring(), "namespace", "space", key, &[9; 32])
            .unwrap();
        let result = store.destroy_data_key(&self.signer, key, 2);
        assert!(matches!(
            result,
            Err(KeystoreError::ErasureUnconfirmed { seq: 2, .. })
        ));
        assert_eq!(store.applied_through(), 1);
        assert!(store.tombstone(key).is_none());
        assert!(store.holds_data_key(key));
        (prior, key)
    }
}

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
    KeyId::subject_data_key("namespace", "space", name)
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

fn assert_absent(path: &Path) {
    assert!(!path.try_exists().unwrap(), "{path:?} exists");
}

#[test]
fn genesis_reanchor_writes_a_signed_attestation() {
    let fixture = Fixture::new();
    drop(fixture.initialize());
    fixture.remove_replica();

    let result = fixture.reanchor(0).unwrap();
    assert_eq!(result.attested_head, 0);
    assert_eq!(result.attested_hash, GENESIS);
    assert_eq!(result.pending_carried, 0);
    assert_eq!(fixture.records(), [fixture.attestation(0, GENESIS)]);
    assert_eq!(result.record, fixture.records()[0]);
    fixture.signer.verifier().verify(&result.record).unwrap();
    let store = fixture.open().unwrap();
    assert_eq!(store.applied_through(), 1);
    assert_eq!(store.destroyed_count(), 0);
}

#[test]
fn generation_keystore_opens_after_reanchor() {
    let fixture = Fixture::new();
    let replica = FileReplica::new(&fixture.replica).unwrap();
    let verifier = fixture.signer.verifier();
    let mut store = GenerationKeystore::create(&fixture.state, replica, verifier).unwrap();
    let names = GenerationKeyNames::new(
        "00000000-0000-0000-0000-000000000001",
        "space/00000000-0000-0000-0000-000000000002/00000000-0000-0000-0000-000000000003",
    )
    .unwrap();
    store.mint_root(&ring(), &names).unwrap();
    drop(store);
    fixture.remove_replica();

    let before = fixture.bytes();
    fixture.reanchor(0).unwrap();
    assert_eq!(fixture.bytes(), before);
    let replica = FileReplica::open_existing(&fixture.replica).unwrap();
    assert!(GenerationKeystore::open_existing(&fixture.state, replica, verifier).is_ok());
    assert_ne!(fixture.bytes(), before);
}

#[test]
fn reanchor_after_destructions_preserves_earlier_receipts() {
    let fixture = Fixture::new();
    let mut store = fixture.initialize();
    let receipts: Vec<_> = ["alice", "bob"]
        .into_iter()
        .map(|name| {
            store
                .destroy_data_key(&fixture.signer, subject(name), 5)
                .unwrap()
        })
        .collect();
    drop(store);
    fixture.remove_replica();

    let prev = receipts[1].evidence.logged().unwrap().hash();
    let result = fixture.reanchor(2).unwrap();
    assert_eq!(result.record, fixture.attestation(2, prev));
    assert_eq!(fixture.records(), [result.record]);
    let verifier = fixture.signer.verifier();
    verifier.verify(&result.record).unwrap();
    let store = fixture.open().unwrap();
    assert_eq!(store.applied_through(), 3);
    for receipt in receipts {
        verifier
            .verify(&receipt.evidence.logged().unwrap())
            .unwrap();
        let tombstone = store.tombstone(receipt.key_id).unwrap();
        assert_eq!(
            tombstone.record_hash,
            receipt.evidence.logged().unwrap().hash()
        );
    }
}

#[test]
fn reanchor_carries_pending_destruction_and_next_open_applies_it() {
    let fixture = Fixture::new();
    let (prior, key) = fixture.pending_after_one_destruction();
    let before = fixture.bytes();
    fixture.remove_replica();

    let result = fixture.reanchor(1).unwrap();
    assert_eq!(result.pending_carried, 1);
    assert_eq!(fixture.bytes(), before);
    let records = fixture.records();
    assert_eq!(records.len(), 2);
    assert_eq!(records[0], fixture.attestation(1, prior.hash()));
    assert_eq!(records[1].record.seq, 3);
    assert_eq!(records[1].record.key_id, key);
    assert_eq!(records[1].record.recorded_at_unix_ms, 2);
    verify_chain(&records, 2, prior.hash(), &fixture.signer.verifier()).unwrap();

    for _ in 0..2 {
        let store = fixture.open().unwrap();
        assert_eq!(store.applied_through(), 3);
        assert_eq!(store.destroyed_count(), 2);
        assert!(!store.holds_data_key(key));
        let tombstone = store.tombstone(key).unwrap();
        assert_eq!(tombstone.seq, 3);
        assert_eq!(tombstone.record_hash, records[1].hash());
        assert!(store.tombstone(result.record.record.key_id).is_none());
    }
    assert_eq!(fixture.records(), records);
}

#[test]
fn attestation_mismatch_changes_nothing() {
    let fixture = Fixture::new();
    drop(fixture.initialize());
    fixture.remove_replica();
    fixture.interrupted_stage(1);
    let before = fixture.bytes();
    let staging = replica_tree(&fixture.staging);

    assert!(matches!(
        fixture.reanchor(1),
        Err(KeystoreError::AttestationMismatch {
            attested: 1,
            applied_through: 0
        })
    ));
    assert_eq!(fixture.bytes(), before);
    assert_eq!(replica_tree(&fixture.staging), staging);
    assert_absent(&fixture.replica);
}

#[test]
fn reanchor_refuses_a_present_replica() {
    let fixture = Fixture::new();
    let mut store = fixture.initialize();
    store
        .destroy_data_key(&fixture.signer, subject("prior"), 1)
        .unwrap();
    drop(store);
    let before = fixture.bytes();
    let tree = replica_tree(&fixture.replica);
    fixture.interrupted_stage(2);
    let staging = replica_tree(&fixture.staging);

    assert!(matches!(
        fixture.reanchor(1),
        Err(KeystoreError::ReplicaPresent { path }) if path == fixture.replica
    ));
    assert_eq!(fixture.bytes(), before);
    assert_eq!(replica_tree(&fixture.replica), tree);
    assert_eq!(replica_tree(&fixture.staging), staging);
}

#[test]
fn attestation_for_another_head_diverges() {
    let fixture = Fixture::new();
    let mut store = fixture.initialize();
    let prior = store
        .destroy_data_key(&fixture.signer, subject("prior"), 1)
        .unwrap();
    drop(store);
    fixture.remove_replica();
    let other_head = [42; 32];
    assert_ne!(prior.evidence.logged().unwrap().hash(), other_head);
    FileReplica::publish_log(&fixture.replica, &[fixture.attestation(1, other_head)]).unwrap();
    let before = fixture.bytes();
    let tree = replica_tree(&fixture.replica);

    assert!(matches!(
        fixture.open(),
        Err(KeystoreError::Diverged { seq: 2, .. })
    ));
    assert_eq!(fixture.bytes(), before);
    assert_eq!(replica_tree(&fixture.replica), tree);
}

#[test]
fn older_keystore_than_attestation_diverges() {
    let fixture = Fixture::new();
    let mut store = fixture.initialize();
    let genesis = fixture.bytes();
    let prior = store
        .destroy_data_key(&fixture.signer, subject("prior"), 1)
        .unwrap()
        .evidence
        .logged()
        .unwrap();
    drop(store);
    fixture.remove_replica();
    let published = fixture.reanchor(1).unwrap();
    fs::write(&fixture.state, &genesis).unwrap();
    let tree = replica_tree(&fixture.replica);

    assert!(matches!(
        fixture.open(),
        Err(KeystoreError::Diverged { seq: 2, .. })
    ));
    assert_eq!(fixture.bytes(), genesis);
    let replica = FileReplica::open_existing(&fixture.replica).unwrap();
    assert!(matches!(
        replay_destructions(&fixture.state, &replica, &fixture.signer.verifier()),
        Err(KeystoreError::Diverged { seq: 2, .. })
    ));
    assert_eq!(fixture.bytes(), genesis);
    assert_eq!(replica_tree(&fixture.replica), tree);

    fixture.remove_replica();
    let restored = fixture.initialize();
    assert_eq!(restored.applied_through(), 0);
    assert_eq!(
        published.record.record.key_id,
        KeyId::reanchor_attestation(1, &prior.hash())
    );
    assert!(restored.tombstone(published.record.record.key_id).is_none());
}

#[test]
fn uncarried_pending_after_attestation_diverges() {
    let fixture = Fixture::new();
    let (prior, _) = fixture.pending_after_one_destruction();
    fixture.remove_replica();
    FileReplica::publish_log(&fixture.replica, &[fixture.attestation(1, prior.hash())]).unwrap();
    let before = fixture.bytes();
    let tree = replica_tree(&fixture.replica);

    assert!(matches!(
        fixture.open(),
        Err(KeystoreError::Diverged { seq: 2, .. })
    ));
    assert_eq!(fixture.bytes(), before);
    assert_eq!(replica_tree(&fixture.replica), tree);
}

#[test]
fn interrupted_publish_leaves_no_replica_and_retry_completes() {
    let fixture = Fixture::new();
    drop(fixture.initialize());
    fixture.remove_replica();
    let before = fixture.bytes();
    fs::write(&fixture.staging, b"staging path obstructed").unwrap();
    assert!(matches!(
        fixture.reanchor(0),
        Err(KeystoreError::ReplicaUnavailable(_))
    ));
    assert_absent(&fixture.replica);
    assert_eq!(fixture.bytes(), before);
    assert_eq!(
        fs::read(&fixture.staging).unwrap(),
        b"staging path obstructed"
    );

    fs::remove_file(&fixture.staging).unwrap();
    fixture.interrupted_stage(1);
    assert!(matches!(
        fixture.open(),
        Err(KeystoreError::ReplicaUnavailable(ReplicaError::Missing { path }))
            if path == fixture.replica
    ));
    assert_absent(&fixture.replica);
    assert_eq!(fixture.bytes(), before);

    fixture.reanchor(0).unwrap();
    assert_absent(&fixture.staging);
    assert_eq!(fixture.records(), [fixture.attestation(0, GENESIS)]);
    assert_eq!(fixture.open().unwrap().applied_through(), 1);
}

#[test]
fn interrupted_reanchor_with_pending_retries_with_the_same_head() {
    let fixture = Fixture::new();
    let (prior, key) = fixture.pending_after_one_destruction();
    let before = fixture.bytes();
    fixture.remove_replica();
    fixture.interrupted_stage(2);
    assert_absent(&fixture.replica);
    assert_eq!(fixture.bytes(), before);

    let result = fixture.reanchor(1).unwrap();
    assert_eq!(result.record, fixture.attestation(1, prior.hash()));
    assert_eq!(result.pending_carried, 1);
    assert_eq!(fixture.bytes(), before);
    assert_absent(&fixture.staging);
    let store = fixture.open().unwrap();
    assert_eq!(store.applied_through(), 3);
    assert_eq!(store.tombstone(key).unwrap().seq, 3);
    assert!(matches!(
        fixture.reanchor(1),
        Err(KeystoreError::ReplicaPresent { .. })
    ));
}

#[test]
fn crash_after_publish_is_completed_by_next_open() {
    let fixture = Fixture::new();
    let mut store = fixture.initialize();
    let prior = store
        .destroy_data_key(&fixture.signer, subject("prior"), 1)
        .unwrap()
        .evidence
        .logged()
        .unwrap();
    drop(store);
    let before = fixture.bytes();
    fixture.remove_replica();

    fixture.reanchor(1).unwrap();
    assert_eq!(fixture.bytes(), before);
    let tree = replica_tree(&fixture.replica);
    let store = fixture.open().unwrap();
    assert_eq!(store.applied_through(), 2);
    drop(store);
    let recovered = fixture.bytes();
    assert_ne!(recovered, before);
    assert_eq!(fixture.open().unwrap().applied_through(), 2);
    assert_eq!(fixture.bytes(), recovered);
    assert_eq!(replica_tree(&fixture.replica), tree);
    assert_eq!(fixture.records(), [fixture.attestation(1, prior.hash())]);
}

#[test]
fn read_from_is_proportional_to_records_present() {
    for head in [0, 1_000_000, 1u64 << 40] {
        let fixture = Fixture::new();
        let record = fixture.attestation(head, GENESIS);
        let replica = FileReplica::publish_log(&fixture.replica, &[record]).unwrap();
        assert_eq!(replica_tree(&fixture.replica).len(), 1);
        let expected_record = std::slice::from_ref(&record);
        for (first_seq, expected) in [
            (1, expected_record),
            (head + 1, expected_record),
            (head + 2, &[]),
        ] {
            let replica = replica.clone();
            let (sender, receiver) = mpsc::channel();
            let worker = thread::spawn(move || sender.send(replica.read_from(first_seq)));
            let records = receiver
                .recv_timeout(Duration::from_secs(10))
                .unwrap_or_else(|error| panic!(
                    "read_from scanned positions instead of the records present (head {head}, first_seq {first_seq}): {error}"
                ))
                .unwrap();
            worker.join().unwrap().unwrap();
            assert_eq!(records, expected);
        }
    }
}
