#![cfg(target_os = "linux")]

use redb::ReadableTable;
use std::{
    fs,
    num::{NonZeroU64, NonZeroUsize},
    sync::Arc,
};

use brain_core::{NamespaceId, SpaceId};
use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
use brain_metadata::{
    registry, tables::space::SpaceMetadata, GenerationKeySnapshot, GenerationKeyState,
    GenerationRootKeys, PlacementState, RecordsEvidence, ReservePlacement, SpacePlacement,
    SpacePlacements, SpaceRegistrationError, StagedSpaceRegistration,
};
use brain_storage::{
    NamespaceCatalog, NewSpaceRecords, NewSpaceStage, ShardPaths, SpaceGenerationPaths,
    SpaceIdentity, SpaceStage,
};
use redb::{Database, ReadableDatabase, TableDefinition};
use tempfile::TempDir;
use uuid::Uuid;

const LOCAL: u32 = 7;
const RECEIPTS: TableDefinition<&[u8; 16], &[u8]> =
    TableDefinition::new("__space_create_receipts_v1");

struct Fixture {
    root: TempDir,
    catalog: Arc<NamespaceCatalog>,
    paths: SpaceGenerationPaths,
    control: Database,
    ring: KeyRing,
    signer: LogSigner,
    replica: Arc<MemoryReplica>,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let catalog = NamespaceCatalog::reconcile(
            root.path(),
            &[(LOCAL, "fixture".into()), (8, "other".into())],
        )
        .unwrap();
        let namespace = catalog.lookup(NamespaceId::from(LOCAL)).unwrap();
        let identity = SpaceIdentity::new(
            namespace.uuid(),
            SpaceId(Uuid::from_bytes([2; 16])),
            Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        let paths = SpaceGenerationPaths::new(root.path(), &namespace, identity).unwrap();
        fs::create_dir_all(paths.namespace_root()).unwrap();
        let control = Database::create(root.path().join("control.redb")).unwrap();
        SpacePlacements::new(&control, namespace.uuid(), NonZeroU64::new(1).unwrap())
            .unwrap()
            .initialize()
            .unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let signer = LogSigner::generate().unwrap();
        let replica = Arc::new(MemoryReplica::new());
        let mut custody = GenerationKeystore::create(
            &root.path().join("custody"),
            Arc::clone(&replica),
            signer.verifier(),
        )
        .unwrap();
        GenerationRootKeys::new(identity, &mut custody, &ring)
            .unwrap()
            .mint_root()
            .unwrap();
        drop(custody);
        Self {
            root,
            catalog,
            paths,
            control,
            ring,
            signer,
            replica,
        }
    }

    fn request(&self, label: &str, metadata: Option<Vec<u8>>) -> StagedSpaceRegistration {
        StagedSpaceRegistration::new(
            self.paths.identity().namespace(),
            self.paths.identity().space(),
            [4; 16],
            55,
            label.into(),
            metadata,
        )
        .unwrap()
    }

    fn reserve(&self, request: &StagedSpaceRegistration) -> SpacePlacement {
        let intent = request.reservation(self.paths.identity()).unwrap();
        match self.repo().reserve(intent).unwrap() {
            ReservePlacement::Reserved(reserved) => reserved,
            _ => panic!("fresh reservation required"),
        }
    }

    fn repo(&self) -> SpacePlacements<'_> {
        SpacePlacements::new(
            &self.control,
            self.paths.identity().namespace(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap()
    }

    fn attest(&self, reserved: SpacePlacement, records: &NewSpaceRecords) -> SpacePlacement {
        let file = records.file_identity();
        let evidence = RecordsEvidence::new(
            *self.snapshot().binding().as_bytes(),
            file.device(),
            file.inode(),
        )
        .unwrap();
        self.repo()
            .attest_initializing(reserved.intent(), evidence)
            .unwrap()
    }

    fn snapshot(&self) -> GenerationKeySnapshot {
        let mut custody = GenerationKeystore::open_existing(
            &self.root.path().join("custody"),
            Arc::clone(&self.replica),
            self.signer.verifier(),
        )
        .unwrap();
        match GenerationRootKeys::new(self.paths.identity(), &mut custody, &self.ring)
            .unwrap()
            .lookup_existing()
            .unwrap()
        {
            GenerationKeyState::Live(snapshot) => snapshot,
            _ => panic!("synthetic root must remain live"),
        }
    }

    fn stage(&self) -> (SpaceStage, NewSpaceRecords) {
        NewSpaceStage::create(&self.paths)
            .unwrap()
            .into_parts()
            .unwrap()
    }

    fn assert_uninitialized(&self, manifest: &[u8], reserved: SpacePlacement) {
        assert_eq!(fs::read(self.paths.staged_records()).unwrap(), b"");
        assert_eq!(
            fs::read(self.paths.staged_publication_record()).unwrap(),
            manifest
        );
        assert_eq!(
            self.repo().lookup(self.paths.identity().space()).unwrap(),
            Some(reserved)
        );
        assert!(!self.paths.root().exists());
    }
}

fn cache() -> NonZeroUsize {
    NonZeroUsize::new(1024 * 1024).unwrap()
}

#[test]
fn first_row_and_exact_receipt_persist_with_current_initializing_attestation() {
    let fixture = Fixture::new();
    let request = fixture.request("fixture:é\0exact", Some(vec![0, 1, 0, 255]));
    let digest = request.digest();
    let reserved = fixture.reserve(&request);
    let (stage, records) = fixture.stage();
    let reserved = fixture.attest(reserved, &records);
    let receipt = request
        .initialize(
            &fixture.paths,
            records,
            fixture.snapshot(),
            reserved,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            cache(),
            &fixture.repo(),
        )
        .unwrap();
    assert_eq!(receipt.identity(), fixture.paths.identity());
    assert_eq!(receipt.request_id(), [4; 16]);
    assert_eq!(receipt.request_digest(), digest);
    assert_eq!(receipt.created_at_unix_nanos(), 55);
    assert!(receipt.created());
    // A separate offline engine open proves the initializer closed its writer.
    let reader = Database::builder()
        .open_read_only(fixture.paths.staged_records())
        .unwrap();
    let txn = reader.begin_read().unwrap();
    let row = registry::space_get(&txn, LOCAL, *fixture.paths.identity().space().0.as_bytes())
        .unwrap()
        .unwrap();
    assert_eq!(
        row,
        SpaceMetadata::new(55, "fixture:é\0exact".into(), Some(vec![0, 1, 0, 255]))
    );
    assert!(
        registry::space_get(&txn, 8, *fixture.paths.identity().space().0.as_bytes())
            .unwrap()
            .is_none()
    );
    let table = txn.open_table(RECEIPTS).unwrap();
    let stored = table.get(&[4; 16]).unwrap().unwrap();
    receipt.require_exact(stored.value()).unwrap();
    assert_eq!(stored.value().len(), 106);
    drop(stored);
    drop(table);
    drop(txn);
    drop(reader);
    assert_eq!(
        fixture
            .repo()
            .lookup(fixture.paths.identity().space())
            .unwrap(),
        Some(reserved)
    );
    assert!(matches!(reserved.state(), PlacementState::Initializing(_)));
    let pin = stage.sync_and_pin().unwrap();
    assert_eq!(pin.identity(), receipt.identity());
    assert!(!fixture.paths.root().exists());

    let bytes = receipt.to_bytes();
    for length in [0, 48, 105] {
        assert!(matches!(
            receipt.require_exact(&bytes[..length]),
            Err(SpaceRegistrationError::ReceiptFormat)
        ));
    }
    let mut longer = bytes.to_vec();
    longer.push(0);
    assert!(matches!(
        receipt.require_exact(&longer),
        Err(SpaceRegistrationError::ReceiptFormat)
    ));
    let mut foreign = bytes;
    foreign[0] = 2;
    assert!(matches!(
        receipt.require_exact(&foreign),
        Err(SpaceRegistrationError::ReceiptFormat)
    ));
    for index in [1, 2, 18, 34, 50, 66, 98] {
        let mut changed = bytes;
        changed[index] ^= 1;
        assert!(matches!(
            receipt.require_exact(&changed),
            Err(SpaceRegistrationError::ReceiptMismatch)
        ));
    }
}

#[test]
fn changed_effective_input_request_id_or_chosen_time_cannot_initialize_reserved_file() {
    for change in 0..6 {
        let fixture = Fixture::new();
        let original = fixture.request("original", None);
        let reserved = fixture.reserve(&original);
        let (stage, records) = fixture.stage();
        let reserved = fixture.attest(reserved, &records);
        let manifest = fs::read(fixture.paths.staged_publication_record()).unwrap();
        let changed = StagedSpaceRegistration::new(
            fixture.paths.identity().namespace(),
            fixture.paths.identity().space(),
            if change == 4 { [8; 16] } else { [4; 16] },
            if change == 5 { 56 } else { 55 },
            if change == 0 {
                "changed".into()
            } else {
                "original".into()
            },
            match change {
                1 => Some(vec![]),
                2 => Some(vec![0]),
                3 => Some(vec![1]),
                _ => None,
            },
        )
        .unwrap();
        assert!(matches!(
            changed.initialize(
                &fixture.paths,
                records,
                fixture.snapshot(),
                reserved,
                NamespaceId::from(LOCAL),
                &fixture.catalog,
                cache(),
                &fixture.repo(),
            ),
            Err(SpaceRegistrationError::RequestMismatch)
        ));
        fixture.assert_uninitialized(&manifest, reserved);
        drop(stage);
    }
}

#[test]
fn wrong_generation_and_foreign_custody_refuse_without_initializing_either_file() {
    let fixture = Fixture::new();
    let request = fixture.request("original", None);
    let reserved = fixture.reserve(&request);
    let (stage, records) = fixture.stage();
    let reserved = fixture.attest(reserved, &records);
    let wrong_identity = SpaceIdentity::new(
        fixture.paths.identity().namespace(),
        fixture.paths.identity().space(),
        Uuid::from_bytes([9; 16]),
    )
    .unwrap();
    let namespace = fixture.catalog.lookup(NamespaceId::from(LOCAL)).unwrap();
    let wrong_paths =
        SpaceGenerationPaths::new(fixture.root.path(), &namespace, wrong_identity).unwrap();
    let manifest = fs::read(fixture.paths.staged_publication_record()).unwrap();
    assert!(matches!(
        request.initialize(
            &wrong_paths,
            records,
            fixture.snapshot(),
            reserved,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            cache(),
            &fixture.repo(),
        ),
        Err(SpaceRegistrationError::WrongGeneration)
    ));
    fixture.assert_uninitialized(&manifest, reserved);
    assert!(!wrong_paths.staged_root().exists());
    drop(stage);

    let fixture = Fixture::new();
    let foreign = Fixture::new();
    let request = fixture.request("original", None);
    let reserved = fixture.reserve(&request);
    let (stage, records) = fixture.stage();
    let reserved = fixture.attest(reserved, &records);
    let manifest = fs::read(fixture.paths.staged_publication_record()).unwrap();
    assert!(matches!(
        request.initialize(
            &fixture.paths,
            records,
            foreign.snapshot(),
            reserved,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            cache(),
            &fixture.repo(),
        ),
        Err(SpaceRegistrationError::WrongGeneration)
    ));
    fixture.assert_uninitialized(&manifest, reserved);
    assert!(!foreign.paths.staged_root().exists());
    drop(stage);

    // Equal durable identity at a foreign physical root must also be refused
    // by the consumed descriptor capability, after request/catalog checks pass.
    let fixture = Fixture::new();
    let foreign_root = tempfile::tempdir().unwrap();
    let namespace = brain_storage::NamespacePaths::at(
        foreign_root.path(),
        fixture.paths.identity().namespace(),
    );
    let foreign_paths =
        SpaceGenerationPaths::new(foreign_root.path(), &namespace, fixture.paths.identity())
            .unwrap();
    fs::create_dir_all(foreign_paths.namespace_root()).unwrap();
    let request = fixture.request("original", None);
    let reserved = fixture.reserve(&request);
    let (local_stage, local_records) = fixture.stage();
    let (foreign_stage, foreign_records) = NewSpaceStage::create(&foreign_paths)
        .unwrap()
        .into_parts()
        .unwrap();
    let manifest = fs::read(fixture.paths.staged_publication_record()).unwrap();
    let foreign_manifest = fs::read(foreign_paths.staged_publication_record()).unwrap();
    let reserved = fixture.attest(reserved, &foreign_records);
    assert!(matches!(
        request.initialize(
            &fixture.paths,
            foreign_records,
            fixture.snapshot(),
            reserved,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            cache(),
            &fixture.repo(),
        ),
        Err(SpaceRegistrationError::Records(
            brain_metadata::SpaceRecordsError::Generation(
                brain_storage::GenerationIoError::StageLocatorMismatch
            )
        ))
    ));
    fixture.assert_uninitialized(&manifest, reserved);
    assert_eq!(fs::read(foreign_paths.staged_records()).unwrap(), b"");
    assert_eq!(
        fs::read(foreign_paths.staged_publication_record()).unwrap(),
        foreign_manifest
    );
    assert!(!foreign_paths.root().exists());
    drop(local_records);
    drop(local_stage);
    drop(foreign_stage);
}

#[test]
fn wrong_or_absent_catalog_locator_and_same_uuid_on_another_root_refuse() {
    for local in [8, 99] {
        let fixture = Fixture::new();
        let request = fixture.request("original", None);
        let reserved = fixture.reserve(&request);
        let (stage, records) = fixture.stage();
        let reserved = fixture.attest(reserved, &records);
        let manifest = fs::read(fixture.paths.staged_publication_record()).unwrap();
        assert!(matches!(
            request.initialize(
                &fixture.paths,
                records,
                fixture.snapshot(),
                reserved,
                NamespaceId::from(local),
                &fixture.catalog,
                cache(),
                &fixture.repo(),
            ),
            Err(SpaceRegistrationError::LocatorMismatch)
        ));
        fixture.assert_uninitialized(&manifest, reserved);
        drop(stage);
    }
    let fixture = Fixture::new();
    let foreign = tempfile::tempdir().unwrap();
    fs::copy(
        ShardPaths::at(fixture.root.path()).namespace_catalog(),
        ShardPaths::at(foreign.path()).namespace_catalog(),
    )
    .unwrap();
    let catalog = NamespaceCatalog::reconcile(
        foreign.path(),
        &[(LOCAL, "fixture".into()), (8, "other".into())],
    )
    .unwrap();
    let request = fixture.request("original", None);
    let reserved = fixture.reserve(&request);
    let (stage, records) = fixture.stage();
    let reserved = fixture.attest(reserved, &records);
    let manifest = fs::read(fixture.paths.staged_publication_record()).unwrap();
    assert!(matches!(
        request.initialize(
            &fixture.paths,
            records,
            fixture.snapshot(),
            reserved,
            NamespaceId::from(LOCAL),
            &catalog,
            cache(),
            &fixture.repo(),
        ),
        Err(SpaceRegistrationError::LocatorMismatch)
    ));
    fixture.assert_uninitialized(&manifest, reserved);
    drop(stage);
}

#[test]
fn prepared_placement_cannot_be_reinterpreted_as_new_file_authority() {
    let fixture = Fixture::new();
    let request = fixture.request("original", None);
    let reserved = fixture.reserve(&request);
    let (stage, records) = fixture.stage();
    let reserved = fixture.attest(reserved, &records);
    let file = records.file_identity();
    let evidence = RecordsEvidence::new(
        *fixture.snapshot().binding().as_bytes(),
        file.device(),
        file.inode(),
    )
    .unwrap();
    let prepared = fixture.repo().prepare(reserved.intent(), evidence).unwrap();
    assert!(matches!(
        request.initialize(
            &fixture.paths,
            records,
            fixture.snapshot(),
            prepared,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            cache(),
            &fixture.repo(),
        ),
        Err(SpaceRegistrationError::NotInitializing)
    ));
    assert_eq!(fs::read(fixture.paths.staged_records()).unwrap(), b"");
    assert_eq!(
        fixture
            .repo()
            .lookup(fixture.paths.identity().space())
            .unwrap(),
        Some(prepared)
    );
    assert!(!fixture.paths.root().exists());
    drop(stage);
}

#[test]
fn canonical_digest_is_exact_domain_separated_and_uses_the_native_aggregate_byte_limit() {
    let fixture = Fixture::new();
    let none = fixture.request("ab", None).digest();
    let empty = fixture.request("ab", Some(vec![])).digest();
    let binary = fixture.request("ab", Some(vec![0, 255])).digest();
    assert_ne!(none, empty);
    assert_ne!(empty, binary);
    assert_ne!(
        fixture.request("ab", Some(b"c".to_vec())).digest(),
        fixture.request("a", Some(b"bc".to_vec())).digest()
    );
    assert_ne!(
        fixture.request("é", None).digest(),
        fixture.request("e\u{301}", None).digest()
    );
    let other_namespace = StagedSpaceRegistration::new(
        brain_storage::NamespaceUuid::from_bytes([8; 16]),
        fixture.paths.identity().space(),
        [4; 16],
        55,
        "ab".into(),
        None,
    )
    .unwrap();
    assert_ne!(none, other_namespace.digest());
    let other_space = StagedSpaceRegistration::new(
        fixture.paths.identity().namespace(),
        SpaceId(Uuid::from_bytes([8; 16])),
        [4; 16],
        55,
        "ab".into(),
        None,
    )
    .unwrap();
    assert_ne!(none, other_space.digest());
    assert!(matches!(
        other_space.reservation(fixture.paths.identity()),
        Err(SpaceRegistrationError::WrongGeneration)
    ));
    let mut expected = blake3::Hasher::new();
    expected.update(b"brain/space-registration/input/v1\0");
    expected.update(fixture.paths.identity().namespace().as_bytes());
    expected.update(fixture.paths.identity().space().0.as_bytes());
    expected.update(&2u64.to_le_bytes());
    expected.update(b"ab");
    expected.update(&[0]);
    assert_eq!(none, *expected.finalize().as_bytes());
    // No separate legacy 1MiB metadata/4KiB label cap is introduced.
    assert!(
        fixture
            .request(&"x".repeat(4097), Some(vec![0; 1024 * 1024 + 1]))
            .digest()
            != none
    );
    let bound = brain_protocol::MAX_PAYLOAD_BYTES;
    assert!(StagedSpaceRegistration::new(
        fixture.paths.identity().namespace(),
        fixture.paths.identity().space(),
        [4; 16],
        55,
        String::new(),
        Some(vec![0; bound])
    )
    .is_ok());
    assert!(matches!(
        StagedSpaceRegistration::new(
            fixture.paths.identity().namespace(),
            fixture.paths.identity().space(),
            [4; 16],
            55,
            "x".into(),
            Some(vec![0; bound])
        ),
        Err(SpaceRegistrationError::InputTooLarge)
    ));
    assert!(matches!(
        StagedSpaceRegistration::new(
            brain_storage::NamespaceUuid::from_bytes([0; 16]),
            fixture.paths.identity().space(),
            [4; 16],
            55,
            String::new(),
            None
        ),
        Err(SpaceRegistrationError::InvalidScope)
    ));
    assert!(matches!(
        StagedSpaceRegistration::new(
            fixture.paths.identity().namespace(),
            SpaceId::NIL,
            [4; 16],
            55,
            String::new(),
            None
        ),
        Err(SpaceRegistrationError::InvalidScope)
    ));
}

fn fixture_bytes(fixture: &Fixture) -> [Vec<u8>; 3] {
    [
        fs::read(fixture.paths.staged_records()).unwrap(),
        fs::read(fixture.paths.staged_publication_record()).unwrap(),
        fs::read(fixture.root.path().join("control.redb")).unwrap(),
    ]
}

fn complete_stage(
    fixture: &Fixture,
    metadata: Option<Vec<u8>>,
) -> (SpacePlacement, brain_metadata::SpaceCreateReceipt) {
    let request = fixture.request("original", metadata);
    let reserved = fixture.reserve(&request);
    let (stage, records) = fixture.stage();
    let reserved = fixture.attest(reserved, &records);
    let receipt = request
        .initialize(
            &fixture.paths,
            records,
            fixture.snapshot(),
            reserved,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            cache(),
            &fixture.repo(),
        )
        .unwrap();
    drop(stage.sync_and_pin().unwrap());
    (reserved, receipt)
}

#[test]
fn staged_verification_after_close_reconstructs_exact_receipt_and_keeps_read_only_pin() {
    use std::os::unix::fs::MetadataExt;
    for metadata in [None, Some(vec![]), Some(vec![0, 255, 0])] {
        let fixture = Fixture::new();
        let (reserved, receipt) = complete_stage(&fixture, metadata);
        let before = fixture_bytes(&fixture);
        let snapshot = fixture.snapshot();
        let binding = snapshot.binding();
        let proof = brain_metadata::verify_staged_registration(
            &fixture.paths,
            reserved,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            snapshot,
            cache(),
            &fixture.repo(),
        )
        .unwrap();
        assert_eq!(proof.intent(), reserved.intent());
        assert_eq!(proof.identity(), fixture.paths.identity());
        assert_eq!(proof.binding(), binding);
        assert_eq!(proof.receipt(), receipt);
        assert!(proof.matches_paths(&fixture.paths));
        let file = fs::metadata(fixture.paths.staged_records()).unwrap();
        assert_eq!(proof.file_identity().device(), file.dev());
        assert_eq!(proof.file_identity().inode(), file.ino());
        assert_eq!(fixture_bytes(&fixture), before);
        // Proof holds only independent descriptors: a new writable owner can
        // take the engine lock after the verifier's reader has closed.
        let reopened = Database::builder()
            .set_cache_size(cache().get())
            .open(fixture.paths.staged_records())
            .unwrap();
        drop(reopened);
        drop(proof);
        assert_eq!(
            fixture
                .repo()
                .lookup(fixture.paths.identity().space())
                .unwrap(),
            Some(reserved)
        );
        assert!(!fixture.paths.root().exists());
    }
}

#[test]
fn staged_verification_refuses_foreign_scope_locator_and_same_scope_custody_unchanged() {
    let fixture = Fixture::new();
    let (reserved, _) = complete_stage(&fixture, None);
    for local in [8, 99] {
        let before = fixture_bytes(&fixture);
        assert!(matches!(
            brain_metadata::verify_staged_registration(
                &fixture.paths,
                reserved,
                NamespaceId::from(local),
                &fixture.catalog,
                fixture.snapshot(),
                cache(),
                &fixture.repo(),
            ),
            Err(SpaceRegistrationError::LocatorMismatch)
        ));
        assert_eq!(fixture_bytes(&fixture), before);
    }
    let foreign_root = tempfile::tempdir().unwrap();
    fs::copy(
        ShardPaths::at(fixture.root.path()).namespace_catalog(),
        ShardPaths::at(foreign_root.path()).namespace_catalog(),
    )
    .unwrap();
    let foreign_catalog = NamespaceCatalog::reconcile(
        foreign_root.path(),
        &[(LOCAL, "fixture".into()), (8, "other".into())],
    )
    .unwrap();
    let before = fixture_bytes(&fixture);
    assert!(matches!(
        brain_metadata::verify_staged_registration(
            &fixture.paths,
            reserved,
            NamespaceId::from(LOCAL),
            &foreign_catalog,
            fixture.snapshot(),
            cache(),
            &fixture.repo(),
        ),
        Err(SpaceRegistrationError::LocatorMismatch)
    ));
    assert_eq!(fixture_bytes(&fixture), before);
    let foreign_scope = Fixture::new();
    assert!(matches!(
        brain_metadata::verify_staged_registration(
            &fixture.paths,
            reserved,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            foreign_scope.snapshot(),
            cache(),
            &fixture.repo(),
        ),
        Err(SpaceRegistrationError::WrongGeneration)
    ));
    assert_eq!(fixture_bytes(&fixture), before);
    let namespace = fixture.catalog.lookup(NamespaceId::from(LOCAL)).unwrap();
    let foreign_identity = SpaceIdentity::new(
        fixture.paths.identity().namespace(),
        fixture.paths.identity().space(),
        Uuid::from_bytes([99; 16]),
    )
    .unwrap();
    let foreign_paths =
        SpaceGenerationPaths::new(fixture.root.path(), &namespace, foreign_identity).unwrap();
    assert!(matches!(
        brain_metadata::verify_staged_registration(
            &foreign_paths,
            reserved,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            fixture.snapshot(),
            cache(),
            &fixture.repo(),
        ),
        Err(SpaceRegistrationError::WrongGeneration)
    ));
    assert_eq!(fixture_bytes(&fixture), before);
    let mut custody = GenerationKeystore::create(
        &fixture.root.path().join("other-custody"),
        Arc::new(MemoryReplica::new()),
        fixture.signer.verifier(),
    )
    .unwrap();
    let wrong_binding =
        GenerationRootKeys::new(fixture.paths.identity(), &mut custody, &fixture.ring)
            .unwrap()
            .mint_root()
            .unwrap();
    assert!(matches!(
        brain_metadata::verify_staged_registration(
            &fixture.paths,
            reserved,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            wrong_binding,
            cache(),
            &fixture.repo(),
        ),
        Err(SpaceRegistrationError::AttestationEvidenceMismatch)
    ));
    assert_eq!(fixture_bytes(&fixture), before);
    assert_eq!(
        fixture
            .repo()
            .lookup(fixture.paths.identity().space())
            .unwrap(),
        Some(reserved)
    );
    let file = brain_storage::PinnedSpaceGeneration::open_staged(&fixture.paths)
        .unwrap()
        .file_identity();
    let evidence = RecordsEvidence::new(
        *fixture.snapshot().binding().as_bytes(),
        file.device(),
        file.inode(),
    )
    .unwrap();
    let prepared = fixture.repo().prepare(reserved.intent(), evidence).unwrap();
    let before = fixture_bytes(&fixture);
    assert!(matches!(
        brain_metadata::verify_staged_registration(
            &fixture.paths,
            prepared,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            fixture.snapshot(),
            cache(),
            &fixture.repo(),
        ),
        Err(SpaceRegistrationError::NotInitializing)
    ));
    assert_eq!(fixture_bytes(&fixture), before);
}

#[test]
fn staged_verification_rejects_empty_and_schema_only_incomplete_files_without_adoption() {
    for initialized in [false, true] {
        let fixture = Fixture::new();
        let request = fixture.request("original", None);
        let reserved = fixture.reserve(&request);
        let (stage, records) = fixture.stage();
        let reserved = fixture.attest(reserved, &records);
        if initialized {
            drop(
                brain_metadata::MetadataDb::create_staged_space_records(
                    &fixture.paths,
                    records,
                    fixture.snapshot(),
                    cache(),
                )
                .unwrap(),
            );
        } else {
            drop(records);
        }
        let before = fixture_bytes(&fixture);
        let result = brain_metadata::verify_staged_registration(
            &fixture.paths,
            reserved,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            fixture.snapshot(),
            cache(),
            &fixture.repo(),
        );
        if initialized {
            assert!(matches!(result, Err(SpaceRegistrationError::MissingResult)));
        } else {
            assert!(matches!(
                result,
                Err(SpaceRegistrationError::Records(
                    brain_metadata::SpaceRecordsError::Generation(
                        brain_storage::GenerationIoError::EmptyRecords
                    )
                ))
            ));
        }
        assert_eq!(fixture_bytes(&fixture), before);
        assert_eq!(
            fixture
                .repo()
                .lookup(fixture.paths.identity().space())
                .unwrap(),
            Some(reserved)
        );
        assert!(!fixture.paths.root().exists());
        drop(stage);
    }
}

fn erase_current_placement(fixture: &Fixture) {
    let mut key = [0u8; 32];
    key[..16].copy_from_slice(fixture.paths.identity().namespace().as_bytes());
    key[16..].copy_from_slice(fixture.paths.identity().space().0.as_bytes());
    let placements: TableDefinition<&[u8; 32], &[u8]> = TableDefinition::new("space_placements_v1");
    let pending: TableDefinition<&[u8; 32], &[u8; 16]> = TableDefinition::new("space_pending_v1");
    let txn = fixture.control.begin_write().unwrap();
    txn.open_table(placements).unwrap().remove(&key).unwrap();
    txn.open_table(pending).unwrap().remove(&key).unwrap();
    txn.commit().unwrap();
}

#[test]
fn bare_or_missing_current_attestation_refuses_before_writable_initialization() {
    for erase_attestation in [false, true] {
        let fixture = Fixture::new();
        let request = fixture.request("original", None);
        let reserved = fixture.reserve(&request);
        let (stage, records) = fixture.stage();
        let supplied = if erase_attestation {
            let initializing = fixture.attest(reserved, &records);
            erase_current_placement(&fixture);
            initializing
        } else {
            reserved
        };
        let before = fixture_bytes(&fixture);
        let result = request.initialize(
            &fixture.paths,
            records,
            fixture.snapshot(),
            supplied,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            cache(),
            &fixture.repo(),
        );
        if erase_attestation {
            assert!(matches!(
                result,
                Err(SpaceRegistrationError::AttestationNotCurrent)
            ));
        } else {
            assert!(matches!(
                result,
                Err(SpaceRegistrationError::NotInitializing)
            ));
        }
        assert_eq!(fixture_bytes(&fixture), before);
        assert_eq!(fs::read(fixture.paths.staged_records()).unwrap(), b"");
        assert!(!fixture.paths.root().exists());
        drop(stage);
    }
}

#[test]
fn initializing_attestation_must_match_new_descriptor_and_exact_custody() {
    for wrong_inode in [false, true] {
        let fixture = Fixture::new();
        let request = fixture.request("original", None);
        let reserved = fixture.reserve(&request);
        let (stage, records) = fixture.stage();
        let snapshot = fixture.snapshot();
        let file = records.file_identity();
        let mut binding = *snapshot.binding().as_bytes();
        if !wrong_inode {
            binding[0] ^= 1;
            if binding == [0; 16] {
                binding[1] = 1;
            }
        }
        let evidence = RecordsEvidence::new(
            binding,
            file.device(),
            if wrong_inode {
                file.inode() + 1
            } else {
                file.inode()
            },
        )
        .unwrap();
        let initializing = fixture
            .repo()
            .attest_initializing(reserved.intent(), evidence)
            .unwrap();
        let before = fixture_bytes(&fixture);
        assert!(matches!(
            request.initialize(
                &fixture.paths,
                records,
                snapshot,
                initializing,
                NamespaceId::from(LOCAL),
                &fixture.catalog,
                cache(),
                &fixture.repo()
            ),
            Err(SpaceRegistrationError::AttestationEvidenceMismatch)
        ));
        assert_eq!(fixture_bytes(&fixture), before);
        assert_eq!(fs::read(fixture.paths.staged_records()).unwrap(), b"");
        assert_eq!(
            fixture
                .repo()
                .lookup(fixture.paths.identity().space())
                .unwrap(),
            Some(initializing)
        );
        drop(stage);
    }
}

#[test]
fn a_closed_stage_with_stale_attestation_cannot_produce_a_verified_proof() {
    let fixture = Fixture::new();
    let (initializing, _) = complete_stage(&fixture, None);
    erase_current_placement(&fixture);
    let before = fixture_bytes(&fixture);
    assert!(matches!(
        brain_metadata::verify_staged_registration(
            &fixture.paths,
            initializing,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            fixture.snapshot(),
            cache(),
            &fixture.repo()
        ),
        Err(SpaceRegistrationError::AttestationNotCurrent)
    ));
    assert_eq!(fixture_bytes(&fixture), before);
    assert!(!fixture.paths.root().exists());
}
