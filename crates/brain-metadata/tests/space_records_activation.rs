#![cfg(target_os = "linux")]

use std::fs;
use std::num::{NonZeroU64, NonZeroUsize};
use std::process::Command;
use std::sync::Arc;

use brain_core::SpaceId;
use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
use brain_metadata::tables::checkpoint::CHECKPOINTS_TABLE;
use brain_metadata::{
    CreatePlacement, GenerationKeySnapshot, GenerationKeyState, GenerationRootKeys, MetadataDb,
    PublishedSpaceRecords, RecordsEvidence, ReservePlacement, SpacePlacement, SpacePlacements,
    SpaceRecordsError,
};
use brain_storage::{
    publish_space_generation, GenerationFileIdentity, GenerationIoError, NamespacePaths,
    NamespaceUuid, NewSpaceStage, SpaceGenerationPaths, SpaceIdentity, SpacePublicationRecord,
    SpaceStage,
};
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition};
use tempfile::TempDir;
use uuid::Uuid;

const OWNER: TableDefinition<&str, &[u8]> = TableDefinition::new("__space_records_owner");
const PAYLOAD: TableDefinition<u64, u64> = TableDefinition::new("fixture_payload");

struct Fixture {
    directory: TempDir,
    paths: SpaceGenerationPaths,
    control: Database,
    reserved: SpacePlacement,
    ring: KeyRing,
    signer: LogSigner,
    replica: Arc<MemoryReplica>,
}

impl Fixture {
    fn new(space: u8) -> Self {
        let directory = tempfile::tempdir().unwrap();
        let namespace = NamespaceUuid::from_bytes([1; 16]);
        let paths = paths(&directory, space, 3);
        fs::create_dir_all(paths.namespace_root()).unwrap();
        let control = Database::create(directory.path().join("control.redb")).unwrap();
        let repo = SpacePlacements::new(&control, namespace, NonZeroU64::new(1).unwrap()).unwrap();
        repo.initialize().unwrap();
        let intent = CreatePlacement::new(paths.identity(), [4; 16], [5; 32], 6);
        let ReservePlacement::Reserved(reserved) = repo.reserve(intent).unwrap() else {
            panic!("fresh fixture did not obtain a reservation")
        };
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let signer = LogSigner::generate().unwrap();
        let replica = Arc::new(MemoryReplica::new());
        let mut custody = GenerationKeystore::create(
            &directory.path().join("custody"),
            Arc::clone(&replica),
            signer.verifier(),
        )
        .unwrap();
        GenerationRootKeys::new(paths.identity(), &mut custody, &ring)
            .unwrap()
            .mint_root()
            .unwrap();
        drop(custody);
        Self {
            directory,
            paths,
            control,
            reserved,
            ring,
            signer,
            replica,
        }
    }

    fn key_snapshot(&self) -> GenerationKeySnapshot {
        let mut custody = GenerationKeystore::open_existing(
            &self.directory.path().join("custody"),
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
            _ => panic!("fixture needs its exact authenticated root"),
        }
    }

    fn pin(&self, active: SpacePlacement) -> Result<PublishedSpaceRecords, SpaceRecordsError> {
        PublishedSpaceRecords::pin(&self.paths, active, self.key_snapshot())
    }

    fn create(&self) -> (SpaceStage, MetadataDb) {
        self.create_with_binding(None)
    }

    fn create_with_binding(&self, binding: Option<[u8; 16]>) -> (SpaceStage, MetadataDb) {
        let stage = NewSpaceStage::create(&self.paths).unwrap();
        let (stage, new_records) = stage.into_parts().unwrap();
        let file = new_records.file_identity();
        let evidence = RecordsEvidence::new(
            binding.unwrap_or(*self.key_snapshot().binding().as_bytes()),
            file,
        )
        .unwrap();
        SpacePlacements::new(
            &self.control,
            self.paths.identity().namespace(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap()
        .attest_initializing(self.reserved.intent(), evidence)
        .unwrap();
        let records = MetadataDb::create_staged_space_records(
            &self.paths,
            new_records,
            self.key_snapshot(),
            cache(),
        )
        .unwrap();
        (stage, records)
    }

    fn publish(&self, stage: SpaceStage) -> SpacePlacement {
        self.publish_with_binding(stage, *self.key_snapshot().binding().as_bytes())
    }

    fn publish_with_binding(&self, stage: SpaceStage, binding: [u8; 16]) -> SpacePlacement {
        let staged = stage.sync_and_pin().unwrap();
        let file = staged.file_identity();
        let evidence = RecordsEvidence::new(binding, file).unwrap();
        let repo = SpacePlacements::new(
            &self.control,
            staged.identity().namespace(),
            NonZeroU64::new(1).unwrap(),
        )
        .unwrap();
        let prepared = repo.prepare(self.reserved.intent(), evidence).unwrap();
        drop(staged);
        drop(publish_space_generation(&self.paths, file).unwrap());
        repo.activate(prepared).unwrap()
    }

    fn initialized_and_published(&self) -> SpacePlacement {
        let (stage, records) = self.create();
        drop(records);
        self.publish(stage)
    }
}

fn paths(directory: &TempDir, space: u8, generation: u8) -> SpaceGenerationPaths {
    let namespace = NamespaceUuid::from_bytes([1; 16]);
    let identity = SpaceIdentity::new(
        namespace,
        SpaceId(Uuid::from_bytes([space; 16])),
        Uuid::from_bytes([generation; 16]),
    )
    .unwrap();
    let namespace_paths = NamespacePaths::at(directory.path(), namespace);
    SpaceGenerationPaths::new(directory.path(), &namespace_paths, identity).unwrap()
}

fn cache() -> NonZeroUsize {
    NonZeroUsize::new(1024 * 1024).unwrap()
}

fn insert_payload(db: &Database, payload: u64) {
    let txn = db.begin_write().unwrap();
    txn.open_table(PAYLOAD).unwrap().insert(1, payload).unwrap();
    txn.commit().unwrap();
}

#[test]
fn initializes_an_exact_stage_and_reopens_the_same_records_after_publication() {
    let fixture = Fixture::new(2);
    let (stage, staged) = fixture.create();
    assert_eq!(staged.path(), fixture.paths.staged_records());
    assert!(!fixture.paths.root().exists());
    {
        let txn = staged.read_txn().unwrap();
        let owner_t = txn.open_table(OWNER).unwrap();
        let owner = owner_t.get("generation").unwrap().unwrap();
        let mut expected = [0u8; 64];
        expected[..16].fill(1);
        expected[16..32].fill(2);
        expected[32..48].fill(3);
        expected[48..].copy_from_slice(fixture.key_snapshot().binding().as_bytes());
        assert_eq!(owner.value(), expected.as_slice());
    }
    insert_payload(staged.db(), 41);
    drop(staged);

    let active = fixture.publish(stage);
    assert!(!fixture.paths.staged_root().exists());
    let opened = fixture.pin(active).unwrap().open_clean(cache()).unwrap();
    assert_eq!(opened.path(), fixture.paths.records());
    {
        let txn = opened.read_txn().unwrap();
        assert_eq!(
            txn.open_table(PAYLOAD)
                .unwrap()
                .get(1)
                .unwrap()
                .unwrap()
                .value(),
            41
        );
    }
    insert_payload(opened.db(), 42);
    drop(opened);
    let reopened = fixture.pin(active).unwrap().open_clean(cache()).unwrap();
    assert_eq!(
        reopened
            .read_txn()
            .unwrap()
            .open_table(PAYLOAD)
            .unwrap()
            .get(1)
            .unwrap()
            .unwrap()
            .value(),
        42
    );
}

#[test]
fn refuses_staged_and_published_tokens_for_a_different_generation() {
    let fixture = Fixture::new(2);
    let wrong_paths = paths(&fixture.directory, 2, 4);
    let (stage, records) = NewSpaceStage::create(&fixture.paths)
        .unwrap()
        .into_parts()
        .unwrap();
    assert!(matches!(
        MetadataDb::create_staged_space_records(
            &wrong_paths,
            records,
            fixture.key_snapshot(),
            cache()
        ),
        Err(SpaceRecordsError::WrongGeneration)
    ));
    assert_eq!(
        fs::metadata(fixture.paths.staged_records()).unwrap().len(),
        0
    );
    assert!(!wrong_paths.staged_root().exists());
    drop(stage);

    let other = Fixture::new(2);
    let active = other.initialized_and_published();
    let wrong_paths = paths(&other.directory, 2, 4);
    let before = fs::read(other.paths.records()).unwrap();
    assert!(matches!(
        PublishedSpaceRecords::pin(&wrong_paths, active, other.key_snapshot()),
        Err(SpaceRecordsError::WrongGeneration)
    ));
    assert!(!wrong_paths.root().exists());
    assert_eq!(fs::read(other.paths.records()).unwrap(), before);
}

#[test]
fn rejects_inactive_placement_and_a_stage_that_is_no_longer_empty() {
    let fixture = Fixture::new(2);
    assert!(matches!(
        fixture.pin(fixture.reserved),
        Err(SpaceRecordsError::InactivePlacement)
    ));
    assert!(!fixture.paths.root().exists());
    let (_stage, records) = NewSpaceStage::create(&fixture.paths)
        .unwrap()
        .into_parts()
        .unwrap();
    let path = fixture.paths.staged_records();
    fs::write(&path, b"unexpected staged contents").unwrap();
    assert!(matches!(
        MetadataDb::create_staged_space_records(
            &fixture.paths,
            records,
            fixture.key_snapshot(),
            cache()
        ),
        Err(SpaceRecordsError::InvalidNewFile)
    ));
    assert_eq!(fs::read(path).unwrap(), b"unexpected staged contents");
}

#[test]
fn published_missing_or_empty_records_are_never_initialized() {
    let fixture = Fixture::new(2);
    let active = fixture.initialized_and_published();
    let path = fixture.paths.records();
    let manifest = fs::read(fixture.paths.publication_record()).unwrap();
    fs::remove_file(&path).unwrap();
    assert!(matches!(
        fixture.pin(active),
        Err(SpaceRecordsError::Generation(GenerationIoError::Missing))
    ));
    assert!(!path.exists());
    fs::File::create(&path).unwrap();
    assert!(matches!(
        fixture.pin(active),
        Err(SpaceRecordsError::Generation(
            GenerationIoError::EmptyRecords
        ))
    ));
    assert_eq!(fs::metadata(path).unwrap().len(), 0);
    assert_eq!(
        fs::read(fixture.paths.publication_record()).unwrap(),
        manifest
    );
}

#[test]
fn same_generation_foreign_root_refuses_before_engine_creation_and_preserves_both_files() {
    let local = Fixture::new(2);
    let foreign = Fixture::new(2);
    assert_eq!(local.paths.identity(), foreign.paths.identity());
    let (local_stage, local_records) = NewSpaceStage::create(&local.paths)
        .unwrap()
        .into_parts()
        .unwrap();
    let (foreign_stage, foreign_records) = NewSpaceStage::create(&foreign.paths)
        .unwrap()
        .into_parts()
        .unwrap();
    let local_manifest = fs::read(local.paths.staged_publication_record()).unwrap();
    let foreign_manifest = fs::read(foreign.paths.staged_publication_record()).unwrap();
    assert!(matches!(
        MetadataDb::create_staged_space_records(
            &local.paths,
            foreign_records,
            local.key_snapshot(),
            cache()
        ),
        Err(SpaceRecordsError::Generation(
            GenerationIoError::StageLocatorMismatch
        ))
    ));
    for (paths, manifest) in [
        (&local.paths, local_manifest),
        (&foreign.paths, foreign_manifest),
    ] {
        assert_eq!(fs::read(paths.staged_records()).unwrap(), b"");
        assert_eq!(
            fs::read(paths.staged_publication_record()).unwrap(),
            manifest
        );
        assert!(!paths.root().exists());
    }
    // The selected local capability remains independently usable after refusal.
    let records = MetadataDb::create_staged_space_records(
        &local.paths,
        local_records,
        local.key_snapshot(),
        cache(),
    )
    .unwrap();
    drop(records);
    drop(local_stage.sync_and_pin().unwrap());
    assert_eq!(fs::read(foreign.paths.staged_records()).unwrap(), b"");
    drop(foreign_stage);
}

#[test]
fn staged_creation_refuses_a_foreign_key_snapshot_before_engine_initialization() {
    let fixture = Fixture::new(2);
    let foreign = Fixture::new(8);
    let (_stage, records) = NewSpaceStage::create(&fixture.paths)
        .unwrap()
        .into_parts()
        .unwrap();
    let manifest = fs::read(fixture.paths.staged_publication_record()).unwrap();
    let custody = fs::read(fixture.directory.path().join("custody")).unwrap();
    assert!(matches!(
        MetadataDb::create_staged_space_records(
            &fixture.paths,
            records,
            foreign.key_snapshot(),
            cache()
        ),
        Err(SpaceRecordsError::WrongGeneration)
    ));
    assert_eq!(
        fs::metadata(fixture.paths.staged_records()).unwrap().len(),
        0
    );
    assert_eq!(
        fs::read(fixture.paths.staged_publication_record()).unwrap(),
        manifest
    );
    assert_eq!(
        fs::read(fixture.directory.path().join("custody")).unwrap(),
        custody
    );
    assert!(!fixture.paths.root().exists());
}

#[test]
fn published_pin_refuses_foreign_scope_and_same_scope_foreign_binding() {
    let fixture = Fixture::new(2);
    let active = fixture.initialized_and_published();
    let before = fs::read(fixture.paths.records()).unwrap();
    let foreign_scope = Fixture::new(8);
    assert!(matches!(
        PublishedSpaceRecords::pin(&fixture.paths, active, foreign_scope.key_snapshot()),
        Err(SpaceRecordsError::WrongGeneration)
    ));
    let foreign_custody = Fixture::new(2);
    assert_eq!(foreign_custody.paths.identity(), fixture.paths.identity());
    assert_ne!(
        foreign_custody.key_snapshot().binding(),
        fixture.key_snapshot().binding()
    );
    assert!(matches!(
        PublishedSpaceRecords::pin(&fixture.paths, active, foreign_custody.key_snapshot()),
        Err(SpaceRecordsError::KeyBindingMismatch)
    ));
    assert_eq!(fs::read(fixture.paths.records()).unwrap(), before);
    // Matching evidence still admits the original inode and owner record.
    drop(fixture.pin(active).unwrap().open_clean(cache()).unwrap());
}

#[test]
fn placement_binding_must_equal_both_authenticated_key_and_initialized_owner_record() {
    let fixture = Fixture::new(2);
    let mut wrong = *fixture.key_snapshot().binding().as_bytes();
    wrong[0] ^= 1;
    if wrong == [0; 16] {
        wrong[1] = 1;
    }
    let (stage, records) = fixture.create_with_binding(Some(wrong));
    drop(records);
    let active = fixture.publish_with_binding(stage, wrong);
    let before = fs::read(fixture.paths.records()).unwrap();
    assert!(matches!(
        fixture.pin(active),
        Err(SpaceRecordsError::KeyBindingMismatch)
    ));
    assert_eq!(fs::read(fixture.paths.records()).unwrap(), before);
}

#[test]
fn existing_open_stays_on_the_pinned_inode_when_the_name_is_replaced() {
    let fixture = Fixture::new(2);
    let (stage, staged) = fixture.create();
    insert_payload(staged.db(), 41);
    drop(staged);
    let active = fixture.publish(stage);
    let pinned = fixture.pin(active).unwrap();
    let path = fixture.paths.records();
    let moved = fixture.directory.path().join("original.redb");
    fs::rename(&path, &moved).unwrap();

    let sibling = Fixture::new(8);
    let (stage, sibling_db) = sibling.create();
    insert_payload(sibling_db.db(), 89);
    drop(sibling_db);
    sibling.publish(stage);
    let sibling_path = sibling.paths.records();
    fs::copy(&sibling_path, &path).unwrap();
    let replacement = fs::read(&path).unwrap();
    assert!(matches!(
        fixture.pin(active).unwrap().open_clean(cache()),
        Err(SpaceRecordsError::OwnerRecordMismatch)
    ));

    let opened = pinned.open_clean(cache()).unwrap();
    assert_eq!(
        opened
            .read_txn()
            .unwrap()
            .open_table(PAYLOAD)
            .unwrap()
            .get(1)
            .unwrap()
            .unwrap()
            .value(),
        41
    );
    insert_payload(opened.db(), 42);
    drop(opened);
    assert_eq!(fs::read(&path).unwrap(), replacement);
    assert_eq!(fs::read(sibling_path).unwrap(), replacement);
    let original = Database::open(moved).unwrap();
    assert_eq!(
        original
            .begin_read()
            .unwrap()
            .open_table(PAYLOAD)
            .unwrap()
            .get(1)
            .unwrap()
            .unwrap()
            .value(),
        42
    );
}

#[derive(Clone, Copy, Debug)]
enum AdmissionFault {
    MissingOwner,
    WrongOwner,
    WrongBinding,
    ShortOwner,
    LongOwner,
    MissingCheckpointTable,
}

#[test]
fn published_records_refusals_preserve_the_original_bytes() {
    for fault in [
        AdmissionFault::MissingOwner,
        AdmissionFault::WrongOwner,
        AdmissionFault::WrongBinding,
        AdmissionFault::ShortOwner,
        AdmissionFault::LongOwner,
        AdmissionFault::MissingCheckpointTable,
    ] {
        let fixture = Fixture::new(2);
        let active = fixture.initialized_and_published();
        let path = fixture.paths.records();
        {
            let raw = Database::open(&path).unwrap();
            let txn = raw.begin_write().unwrap();
            match fault {
                AdmissionFault::MissingOwner => {
                    txn.open_table(OWNER).unwrap().remove("generation").unwrap();
                }
                AdmissionFault::WrongOwner => {
                    let mut bytes = txn
                        .open_table(OWNER)
                        .unwrap()
                        .get("generation")
                        .unwrap()
                        .unwrap()
                        .value()
                        .to_vec();
                    bytes[0] ^= 1;
                    txn.open_table(OWNER)
                        .unwrap()
                        .insert("generation", bytes.as_slice())
                        .unwrap();
                }
                AdmissionFault::WrongBinding => {
                    let mut bytes = txn
                        .open_table(OWNER)
                        .unwrap()
                        .get("generation")
                        .unwrap()
                        .unwrap()
                        .value()
                        .to_vec();
                    bytes[48] ^= 1;
                    txn.open_table(OWNER)
                        .unwrap()
                        .insert("generation", bytes.as_slice())
                        .unwrap();
                }
                AdmissionFault::ShortOwner => {
                    txn.open_table(OWNER)
                        .unwrap()
                        .insert("generation", [8; 48].as_slice())
                        .unwrap();
                }
                AdmissionFault::LongOwner => {
                    let mut bytes = txn
                        .open_table(OWNER)
                        .unwrap()
                        .get("generation")
                        .unwrap()
                        .unwrap()
                        .value()
                        .to_vec();
                    bytes.push(0);
                    txn.open_table(OWNER)
                        .unwrap()
                        .insert("generation", bytes.as_slice())
                        .unwrap();
                }
                AdmissionFault::MissingCheckpointTable => {
                    assert!(txn.delete_table(CHECKPOINTS_TABLE).unwrap());
                }
            }
            txn.commit().unwrap();
        }
        let before = fs::read(&path).unwrap();
        let error = fixture
            .pin(active)
            .unwrap()
            .open_clean(cache())
            .unwrap_err();
        match fault {
            AdmissionFault::MissingOwner => {
                assert!(matches!(error, SpaceRecordsError::MissingOwnerRecord))
            }
            AdmissionFault::WrongOwner | AdmissionFault::WrongBinding => {
                assert!(matches!(error, SpaceRecordsError::OwnerRecordMismatch))
            }
            AdmissionFault::ShortOwner | AdmissionFault::LongOwner => {
                assert!(matches!(error, SpaceRecordsError::OwnerRecordFormat(_)));
            }
            AdmissionFault::MissingCheckpointTable => assert!(matches!(
                error,
                SpaceRecordsError::Metadata(brain_metadata::MetadataDbError::Table(
                    redb::TableError::TableDoesNotExist(_)
                ))
            )),
        }
        assert_eq!(
            fs::read(&path).unwrap(),
            before,
            "refused {fault:?} changed records bytes"
        );
    }
}

#[test]
fn dirty_published_records_require_separate_repair_and_stay_unchanged() {
    const DIRTY_FIXTURE: &str = "BRAIN_TEST_P3_DIRTY_RECORDS_PATH";
    const CHILD_EXIT: i32 = 42;
    if let Some(path) = std::env::var_os(DIRTY_FIXTURE) {
        let db = Database::open(path).unwrap();
        insert_payload(&db, 11);
        // Exit with the writable engine still held. Its clean-close work must not run.
        std::process::exit(CHILD_EXIT);
    }
    let fixture = Fixture::new(2);
    let active = fixture.initialized_and_published();
    let path = fixture.paths.records();
    let child = Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "dirty_published_records_require_separate_repair_and_stay_unchanged",
        ])
        .env(DIRTY_FIXTURE, &path)
        .status()
        .unwrap();
    assert_eq!(child.code(), Some(CHILD_EXIT));
    let before = fs::read(&path).unwrap();
    assert!(matches!(
        fixture.pin(active).unwrap().open_clean(cache()),
        Err(SpaceRecordsError::RepairRequired)
    ));
    assert_eq!(fs::read(path).unwrap(), before);
}

#[test]
fn a_records_file_that_is_not_the_one_the_manifest_names_is_refused_at_open() {
    const RECORDS_FILE: TableDefinition<(), [u8; 16]> =
        TableDefinition::new("__space_records_file");
    let fixture = Fixture::new(2);
    let active = fixture.initialized_and_published();
    let manifest = fs::read(fixture.paths.publication_record()).unwrap();
    let named = SpacePublicationRecord::from_bytes(&manifest, fixture.paths.identity())
        .unwrap()
        .records();
    {
        let db = Database::open(fixture.paths.records()).unwrap();
        let txn = db.begin_read().unwrap();
        let table = txn.open_table(RECORDS_FILE).unwrap();
        assert_eq!(table.get(()).unwrap().unwrap().value(), named.as_bytes());
    }
    {
        let db = Database::open(fixture.paths.records()).unwrap();
        let txn = db.begin_write().unwrap();
        txn.open_table(RECORDS_FILE)
            .unwrap()
            .insert((), GenerationFileIdentity::mint().as_bytes())
            .unwrap();
        txn.commit().unwrap();
    }
    assert!(matches!(
        fixture.pin(active).unwrap().open_clean(cache()),
        Err(SpaceRecordsError::RecordsFileMismatch)
    ));

    let local = Fixture::new(2);
    let foreign = Fixture::new(2);
    let active = local.initialized_and_published();
    foreign.initialized_and_published();
    fs::remove_file(local.paths.records()).unwrap();
    fs::copy(foreign.paths.records(), local.paths.records()).unwrap();
    assert!(matches!(
        local.pin(active).unwrap().open_clean(cache()),
        Err(SpaceRecordsError::OwnerRecordMismatch | SpaceRecordsError::RecordsFileMismatch)
    ));
}
