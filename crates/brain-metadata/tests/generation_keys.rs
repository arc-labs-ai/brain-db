//! Root scope/snapshot fixtures only; no serving, leases or child-key attachment.

use brain_core::SpaceId;
use brain_crypto::{
    generate_kek, Confirmation, GenerationBindingId, GenerationKeystore, KeyRing, Keystore,
    KeystoreError, LogSigner, MemoryReplica, ReplicaError, SignedRecord, WriteOnceReplica,
};
use brain_metadata::tables::llm_credential::{CredentialPurpose, ProviderKind};
use brain_metadata::{
    GenerationCredentialRoute, GenerationKeyError, GenerationKeyScope, GenerationKeySnapshot,
    GenerationKeyState, GenerationRootKeys,
};
use brain_storage::{NamespaceUuid, SpaceIdentity};
use std::fs;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};
use uuid::Uuid;

fn identity(namespace: u8, space: u8, generation: u8) -> SpaceIdentity {
    SpaceIdentity::new(
        NamespaceUuid::from_bytes([namespace; 16]),
        SpaceId(Uuid::from_bytes([space; 16])),
        Uuid::from_bytes([generation; 16]),
    )
    .unwrap()
}

struct Fixture {
    dir: tempfile::TempDir,
    ring: KeyRing,
    signer: LogSigner,
    replica: Arc<MemoryReplica>,
}

impl Fixture {
    fn new() -> Self {
        Self {
            dir: tempfile::tempdir().unwrap(),
            ring: KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap(),
            signer: LogSigner::generate().unwrap(),
            replica: Arc::new(MemoryReplica::new()),
        }
    }
    fn path(&self) -> std::path::PathBuf {
        self.dir.path().join("custody")
    }
    fn create(&self) -> GenerationKeystore<Arc<MemoryReplica>> {
        GenerationKeystore::create(
            &self.path(),
            Arc::clone(&self.replica),
            self.signer.verifier(),
        )
        .unwrap()
    }
    fn reopen(&self) -> GenerationKeystore<Arc<MemoryReplica>> {
        GenerationKeystore::open_existing(
            &self.path(),
            Arc::clone(&self.replica),
            self.signer.verifier(),
        )
        .unwrap()
    }
}

fn mint<R: WriteOnceReplica>(
    custody: &mut GenerationKeystore<R>,
    ring: &KeyRing,
    identity: SpaceIdentity,
) -> GenerationKeySnapshot {
    GenerationRootKeys::new(identity, custody, ring)
        .unwrap()
        .mint_root()
        .unwrap()
}
fn live(state: GenerationKeyState) -> GenerationKeySnapshot {
    match state {
        GenerationKeyState::Live(snapshot) => snapshot,
        _ => panic!("expected exact live snapshot"),
    }
}

#[test]
fn one_checked_physical_owner_has_one_exact_canonical_name() {
    let id = identity(1, 2, 3);
    let scope = GenerationKeyScope::new(id).unwrap();
    assert_eq!(scope.identity(), id);
    assert_eq!(scope.names().namespace(), id.namespace().to_string());
    assert_eq!(
        scope.names().space(),
        format!("space/{}/{}", id.space().0, id.generation())
    );
    for other in [identity(4, 2, 3), identity(1, 4, 3), identity(1, 2, 4)] {
        assert_ne!(
            scope.names(),
            GenerationKeyScope::new(other).unwrap().names()
        );
    }
}

#[test]
fn space_credential_key_opens_only_the_installed_route_from_existing_exact_custody() {
    let fixture = Fixture::new();
    let identity = identity(1, 2, 3);
    let mut custody = fixture.create();
    let root = mint(&mut custody, &fixture.ring, identity);
    let cold = fs::read(fixture.path()).unwrap();
    let mut owner = GenerationRootKeys::new(identity, &mut custody, &fixture.ring).unwrap();
    assert!(owner.open_space_credential_key(root.binding()).is_err());
    assert_eq!(fs::read(fixture.path()).unwrap(), cold);

    let route = |purpose, kind, provider, endpoint, model| {
        GenerationCredentialRoute::new(purpose, kind, provider, endpoint, model)
    };
    let chat = CredentialPurpose::Chat;
    let kind = ProviderKind::OpenAi;
    let provider = "fixture";
    let endpoint = "https://fixture.invalid/api";
    let model = "fixture-model";
    let exact = route(chat, kind, provider, endpoint, model);
    let key = owner.admit_space_credential_key(root.binding()).unwrap();
    assert_eq!(key.identity(), identity);
    let sealed = key.seal(exact, b"synthetic-provider-key").unwrap();
    drop(key);
    drop(custody);

    let mut custody = fixture.reopen();
    let before = fs::read(fixture.path()).unwrap();
    let owner = GenerationRootKeys::new(identity, &mut custody, &fixture.ring).unwrap();
    let reopened = owner.open_space_credential_key(root.binding()).unwrap();
    assert_eq!(
        &*reopened.open(exact, &sealed).unwrap(),
        b"synthetic-provider-key",
    );
    for changed in [
        route(
            CredentialPurpose::Embedding,
            kind,
            provider,
            endpoint,
            model,
        ),
        route(chat, ProviderKind::Anthropic, provider, endpoint, model),
        route(chat, kind, "other-fixture", endpoint, model),
        route(chat, kind, provider, "https://other.invalid/api", model),
        route(chat, kind, provider, endpoint, "other-model"),
    ] {
        assert!(matches!(
            reopened.open(changed, &sealed),
            Err(GenerationKeyError::Credential(
                brain_crypto::CryptoError::OpenFailed
            ))
        ));
    }
    let foreign = GenerationBindingId::from_bytes([17; 16]).unwrap();
    assert!(owner.open_space_credential_key(foreign).is_err());
    assert_eq!(fs::read(fixture.path()).unwrap(), before);
}

#[test]
fn minted_snapshot_reopens_same_identity_binding_and_original_file() {
    let f = Fixture::new();
    let id = identity(1, 2, 3);
    let mut custody = f.create();
    let original = mint(&mut custody, &f.ring, id);
    let bytes = fs::read(f.path()).unwrap();
    drop(custody);
    let mut custody = f.reopen();
    let facade = GenerationRootKeys::new(id, &mut custody, &f.ring).unwrap();
    let reopened = live(facade.probe_exact(original.binding()).unwrap());
    assert_eq!(reopened.identity(), id);
    assert_eq!(reopened.binding(), original.binding());
    assert_eq!(reopened.key_id(), original.key_id());
    assert_eq!(reopened.rotation(), 1);
    assert_eq!(fs::read(f.path()).unwrap(), bytes);
}

#[test]
fn wrong_binding_is_a_custody_error_without_mutation_or_fallback() {
    let f = Fixture::new();
    let id = identity(1, 2, 3);
    let mut custody = f.create();
    let proof = mint(&mut custody, &f.ring, id);
    let bytes = fs::read(f.path()).unwrap();
    let facade = GenerationRootKeys::new(id, &mut custody, &f.ring).unwrap();
    assert!(matches!(
        facade.probe_exact(GenerationBindingId::from_bytes([77; 16]).unwrap()),
        Err(GenerationKeyError::Custody(
            KeystoreError::GenerationBindingMismatch
        ))
    ));
    assert_eq!(
        live(facade.probe_exact(proof.binding()).unwrap()).identity(),
        id
    );
    assert_eq!(fs::read(f.path()).unwrap(), bytes);
}

#[test]
fn stale_incarnation_cannot_find_or_reuse_current_root() {
    let f = Fixture::new();
    let old = identity(1, 2, 3);
    let current = identity(1, 2, 4);
    let mut custody = f.create();
    let current_proof = mint(&mut custody, &f.ring, current);
    {
        let old_facade = GenerationRootKeys::new(old, &mut custody, &f.ring).unwrap();
        assert!(matches!(
            old_facade.lookup_existing().unwrap(),
            GenerationKeyState::Absent
        ));
        assert!(matches!(
            old_facade.probe_exact(current_proof.binding()).unwrap(),
            GenerationKeyState::Absent
        ));
    }
    let old_proof = mint(&mut custody, &f.ring, old);
    assert_ne!(old_proof.binding(), current_proof.binding());
    assert_ne!(old_proof.key_id(), current_proof.key_id());
    assert_eq!(
        live(
            GenerationRootKeys::new(current, &mut custody, &f.ring)
                .unwrap()
                .probe_exact(current_proof.binding())
                .unwrap()
        )
        .identity(),
        current
    );
}

#[test]
fn equal_space_ids_in_two_namespaces_never_share_root_or_binding() {
    let f = Fixture::new();
    let one = identity(1, 2, 3);
    let two = identity(4, 2, 3);
    let mut custody = f.create();
    let first = mint(&mut custody, &f.ring, one);
    assert!(matches!(
        GenerationRootKeys::new(two, &mut custody, &f.ring)
            .unwrap()
            .lookup_existing()
            .unwrap(),
        GenerationKeyState::Absent
    ));
    let second = mint(&mut custody, &f.ring, two);
    assert_ne!(first.key_id(), second.key_id());
    assert_ne!(first.binding(), second.binding());
    assert!(matches!(
        GenerationRootKeys::new(two, &mut custody, &f.ring)
            .unwrap()
            .probe_exact(first.binding()),
        Err(GenerationKeyError::Custody(
            KeystoreError::GenerationBindingMismatch
        ))
    ));
    assert_eq!(
        live(
            GenerationRootKeys::new(one, &mut custody, &f.ring)
                .unwrap()
                .probe_exact(first.binding())
                .unwrap()
        )
        .identity(),
        one
    );
}

#[test]
fn exact_tombstone_survives_reopen_and_sibling_stays_live() {
    let f = Fixture::new();
    let one = identity(1, 2, 3);
    let sibling = identity(1, 4, 3);
    let mut custody = f.create();
    let first = mint(&mut custody, &f.ring, one);
    let second = mint(&mut custody, &f.ring, sibling);
    custody
        .destroy_root(
            &f.signer,
            GenerationKeyScope::new(one).unwrap().names(),
            123,
        )
        .unwrap();
    drop(custody);
    let mut custody = f.reopen();
    let mut facade = GenerationRootKeys::new(one, &mut custody, &f.ring).unwrap();
    match facade.probe_exact(first.binding()).unwrap() {
        GenerationKeyState::Destroyed(proof) => {
            assert_eq!(proof.identity(), one);
            assert_eq!(proof.sequence(), 1);
            assert_eq!(proof.recorded_at_unix_ms(), 123);
            assert_ne!(proof.record_hash(), &[0; 32]);
        }
        _ => panic!("exact destruction proof required"),
    }
    assert!(matches!(
        facade.mint_root(),
        Err(GenerationKeyError::Custody(
            KeystoreError::SpaceKeyDestroyed { .. }
        ))
    ));
    assert_eq!(
        live(
            GenerationRootKeys::new(sibling, &mut custody, &f.ring)
                .unwrap()
                .probe_exact(second.binding())
                .unwrap()
        )
        .identity(),
        sibling
    );
}

#[test]
fn format_one_is_not_an_existing_generation_custody_file() {
    let f = Fixture::new();
    let mut old = Keystore::open(&f.path(), Arc::clone(&f.replica), f.signer.verifier()).unwrap();
    old.mint_space_key(&f.ring, "1", "old-scope").unwrap();
    drop(old);
    let bytes = fs::read(f.path()).unwrap();
    assert!(matches!(
        GenerationKeystore::open_existing(&f.path(), Arc::clone(&f.replica), f.signer.verifier()),
        Err(KeystoreError::StateMalformed { .. })
    ));
    assert!(
        Keystore::open(&f.path(), Arc::clone(&f.replica), f.signer.verifier())
            .unwrap()
            .holds_space_key("1", "old-scope")
    );
    assert_eq!(fs::read(f.path()).unwrap(), bytes);
}

struct SwitchReplica {
    inner: MemoryReplica,
    available: AtomicBool,
}
impl WriteOnceReplica for SwitchReplica {
    fn append(&self, record: &SignedRecord) -> Result<Confirmation, ReplicaError> {
        self.inner.append(record)
    }
    fn head_seq(&self) -> Result<u64, ReplicaError> {
        self.inner.head_seq()
    }
    fn read_from(&self, first: u64) -> Result<Vec<SignedRecord>, ReplicaError> {
        if !self.available.load(Ordering::SeqCst) {
            Err(ReplicaError::Unavailable {
                detail: "owned fixture unavailable".into(),
            })
        } else {
            self.inner.read_from(first)
        }
    }
}

#[test]
fn custody_fault_is_distinct_from_absent_or_destroyed() {
    let f = Fixture::new();
    let id = identity(1, 2, 3);
    let replica = Arc::new(SwitchReplica {
        inner: MemoryReplica::new(),
        available: AtomicBool::new(true),
    });
    let mut custody =
        GenerationKeystore::create(&f.path(), Arc::clone(&replica), f.signer.verifier()).unwrap();
    let proof = mint(&mut custody, &f.ring, id);
    replica.available.store(false, Ordering::SeqCst);
    let facade = GenerationRootKeys::new(id, &mut custody, &f.ring).unwrap();
    assert!(matches!(
        facade.probe_exact(proof.binding()),
        Err(GenerationKeyError::Custody(
            KeystoreError::ReplicaUnavailable(_)
        ))
    ));
    replica.available.store(true, Ordering::SeqCst);
    assert_eq!(
        live(facade.probe_exact(proof.binding()).unwrap()).identity(),
        id
    );
}

#[test]
fn unexplained_stage_and_wrong_ring_never_supply_a_positive_snapshot() {
    let f = Fixture::new();
    let id = identity(1, 2, 3);
    let mut custody = f.create();
    mint(&mut custody, &f.ring, id);
    let wrong = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
    assert!(matches!(
        GenerationRootKeys::new(id, &mut custody, &wrong)
            .unwrap()
            .lookup_existing(),
        Err(GenerationKeyError::Custody(KeystoreError::Crypto(_)))
    ));
    let stage = f.path().with_extension("tmp");
    fs::write(&stage, b"retained evidence").unwrap();
    assert!(matches!(
        GenerationRootKeys::new(id, &mut custody, &f.ring)
            .unwrap()
            .lookup_existing(),
        Err(GenerationKeyError::Custody(
            KeystoreError::GenerationUnreconciled
        ))
    ));
    assert_eq!(fs::read(stage).unwrap(), b"retained evidence");
}

struct LostConfirmation(Arc<MemoryReplica>);
impl WriteOnceReplica for LostConfirmation {
    fn append(&self, record: &SignedRecord) -> Result<Confirmation, ReplicaError> {
        self.0.append(record)?;
        Err(ReplicaError::Unavailable {
            detail: "owned confirmation lost".into(),
        })
    }
    fn head_seq(&self) -> Result<u64, ReplicaError> {
        self.0.head_seq()
    }
    fn read_from(&self, first: u64) -> Result<Vec<SignedRecord>, ReplicaError> {
        self.0.read_from(first)
    }
}

#[test]
fn unresolved_destruction_stays_a_custody_fault_until_exact_reopen() {
    let f = Fixture::new();
    let id = identity(1, 2, 3);
    let mut custody = GenerationKeystore::create(
        &f.path(),
        LostConfirmation(Arc::clone(&f.replica)),
        f.signer.verifier(),
    )
    .unwrap();
    let proof = mint(&mut custody, &f.ring, id);
    assert!(matches!(
        custody.destroy_root(&f.signer, GenerationKeyScope::new(id).unwrap().names(), 9),
        Err(KeystoreError::ErasureUnconfirmed { .. })
    ));
    assert!(matches!(
        GenerationRootKeys::new(id, &mut custody, &f.ring)
            .unwrap()
            .probe_exact(proof.binding()),
        Err(GenerationKeyError::Custody(
            KeystoreError::GenerationUnreconciled
        ))
    ));
    drop(custody);
    let mut custody = f.reopen();
    assert!(matches!(
        GenerationRootKeys::new(id, &mut custody, &f.ring)
            .unwrap()
            .probe_exact(proof.binding())
            .unwrap(),
        GenerationKeyState::Destroyed(_)
    ));
}
