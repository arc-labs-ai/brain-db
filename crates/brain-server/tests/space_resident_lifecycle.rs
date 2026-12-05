#![cfg(target_os = "linux")]

use std::fs;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;

use brain_core::{NamespaceId, SpaceId};
use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
use brain_metadata::{
    tables::space::{space_key, SpaceActivity, SpaceMetadata, SPACES_TABLE},
    ActiveSpaceProvision, GenerationKeySnapshot, GenerationKeyState, GenerationRootKeys,
    MetadataDb, PublishedSpaceRecords, RecordsEvidence, ReservePlacement, SpacePlacement,
    SpacePlacements, SpaceProvisionOutcome, SpacePublicationContinuation, SpaceRecordsError,
    SpaceRegistrationError, StagedGeneration, StagedSpaceRegistration,
};
use brain_planner::executor::{
    FailedSpaceOpenCleanup, ResidentSpaceAdmission, ResidentSpaceClose, ResidentSpaceDirectory,
    ResidentSpaceDirectoryError, ResidentSpaceRecords, ResidentSpaceRecordsError,
    SpaceStoreAdmission, SpaceStoreAdmissionClass, SpaceStoreBudget, SpaceStoreBudgetError,
    SpaceStoreCapacity, SpaceStoreCharge, SpaceStoreOpenAttempt, SpaceStoreResource,
    SpaceUsePermitError,
};
use brain_storage::{
    publish_space_generation, NamespaceCatalog, NewSpaceStage, SpaceGenerationPaths, SpaceIdentity,
};
use redb::{ReadableTable, TableDefinition};
use tempfile::TempDir;
use uuid::Uuid;

const LOCAL_NAMESPACE: u32 = 7;
const CACHE: usize = 1024 * 1024;

struct Fixture {
    root: TempDir,
    catalog: Arc<NamespaceCatalog>,
    control: MetadataDb,
    ring: KeyRing,
    signer: LogSigner,
    replica: Arc<MemoryReplica>,
}

struct Published {
    paths: SpaceGenerationPaths,
    active: SpacePlacement,
    expected: SpaceMetadata,
}

impl Fixture {
    fn new() -> Self {
        let root = tempfile::tempdir().unwrap();
        let catalog = NamespaceCatalog::reconcile(
            root.path(),
            &[(LOCAL_NAMESPACE, "fixture".into()), (8, "other".into())],
        )
        .unwrap();
        let namespace = catalog.lookup(NamespaceId::from(LOCAL_NAMESPACE)).unwrap();
        fs::create_dir_all(namespace.root()).unwrap();
        let control = MetadataDb::open(namespace.metadata_db()).unwrap();
        SpacePlacements::new(control.db(), namespace.uuid(), NonZeroU64::new(4).unwrap())
            .unwrap()
            .initialize()
            .unwrap();
        let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
        let signer = LogSigner::generate().unwrap();
        let replica = Arc::new(MemoryReplica::new());
        Self {
            root,
            catalog,
            control,
            ring,
            signer,
            replica,
        }
    }

    fn snapshot(&self, identity: SpaceIdentity, mint: bool) -> GenerationKeySnapshot {
        let custody_path = self.root.path().join("fixture-custody");
        let mut custody = if mint && !custody_path.exists() {
            GenerationKeystore::create(
                &custody_path,
                Arc::clone(&self.replica),
                self.signer.verifier(),
            )
        } else {
            GenerationKeystore::open_existing(
                &custody_path,
                Arc::clone(&self.replica),
                self.signer.verifier(),
            )
        }
        .unwrap();
        let mut keys = GenerationRootKeys::new(identity, &mut custody, &self.ring).unwrap();
        if mint {
            return keys.mint_root().unwrap();
        }
        match keys.lookup_existing().unwrap() {
            GenerationKeyState::Live(snapshot) => snapshot,
            _ => panic!("synthetic generation key must be live"),
        }
    }

    fn publish(&self, number: u8) -> Published {
        let namespace = self
            .catalog
            .lookup(NamespaceId::from(LOCAL_NAMESPACE))
            .unwrap();
        let identity = SpaceIdentity::new(
            namespace.uuid(),
            SpaceId(Uuid::from_bytes([number; 16])),
            Uuid::from_bytes([number + 1; 16]),
        )
        .unwrap();
        let paths = SpaceGenerationPaths::new(self.root.path(), &namespace, identity).unwrap();
        fs::create_dir_all(paths.namespace_root()).unwrap();
        let placements = SpacePlacements::new(
            self.control.db(),
            namespace.uuid(),
            NonZeroU64::new(4).unwrap(),
        )
        .unwrap();
        let request = request(identity, [77; 16], u64::from(number), number);
        let intent = request.reservation(identity).unwrap();
        let ReservePlacement::Reserved(reserved) = placements.reserve(intent).unwrap() else {
            panic!("new owned fixture requires a fresh reservation")
        };
        let stage = NewSpaceStage::create(&paths).unwrap();
        let (stage, records) = stage.into_parts().unwrap();
        let snapshot = self.snapshot(identity, true);
        let file = records.file_identity();
        let evidence =
            RecordsEvidence::new(*snapshot.binding().as_bytes(), file.device(), file.inode())
                .unwrap();
        let initializing = placements
            .attest_initializing(reserved.intent(), evidence)
            .unwrap();
        let receipt = request
            .initialize(
                StagedGeneration::new(&paths, records, snapshot, initializing).unwrap(),
                NamespaceId::from(LOCAL_NAMESPACE),
                &self.catalog,
                cache(),
                &placements,
            )
            .unwrap();
        assert_eq!(receipt.request_id(), [77; 16]);
        let staged = stage.sync_and_pin().unwrap();
        let file = staged.file_identity();
        let prepared = placements.prepare(reserved.intent(), evidence).unwrap();
        drop(staged);
        drop(publish_space_generation(&paths, file).unwrap());
        let active = placements.activate(prepared).unwrap();
        // Real serving changes after the original registration and publication.
        let pin =
            PublishedSpaceRecords::pin(&paths, active, self.snapshot(identity, false)).unwrap();
        let db = pin.open_clean(cache()).unwrap();
        let mut expected = SpaceMetadata::new(
            u64::from(number),
            format!("updated-{number}"),
            Some(vec![number + 1; 23]),
        );
        expected.last_active_unix_nanos = 1000 + u64::from(number);
        expected.memory_count = u64::from(number) * 10;
        expected.tombstone_count = u64::from(number);
        expected.session_count = u32::from(number);
        expected.activity = SpaceActivity::Inactive;
        let txn = db.write_txn().unwrap();
        {
            let mut table = txn.open_table(SPACES_TABLE).unwrap();
            table
                .insert(
                    &space_key(LOCAL_NAMESPACE, *identity.space().0.as_bytes()),
                    &expected,
                )
                .unwrap();
            // A deliberately populated foreign row makes an accidentally broad
            // lookup observable; the resident must always select its own row.
            let foreign = SpaceMetadata::new(999, "foreign-row".into(), None);
            table
                .insert(&space_key(8, *identity.space().0.as_bytes()), &foreign)
                .unwrap();
        }
        txn.commit().unwrap();
        drop(db);
        Published {
            paths,
            active,
            expected,
        }
    }

    fn pin(&self, published: &Published) -> PublishedSpaceRecords {
        PublishedSpaceRecords::pin(
            &published.paths,
            published.active,
            self.snapshot(published.paths.identity(), false),
        )
        .unwrap()
    }

    fn open(&self, published: &Published) -> ResidentSpaceRecords {
        ResidentSpaceRecords::open(
            self.pin(published),
            NamespaceId::from(LOCAL_NAMESPACE),
            &self.catalog,
            cache(),
            2,
        )
        .unwrap()
    }

    fn decision(&mut self, published: &Published, request_id: [u8; 16]) -> ActiveSpaceProvision {
        let number = published.paths.identity().space().0.as_bytes()[0];
        let mut custody = GenerationKeystore::open_existing(
            &self.root.path().join("fixture-custody"),
            Arc::clone(&self.replica),
            self.signer.verifier(),
        )
        .unwrap();
        let mut coordinator = SpacePublicationContinuation::new(
            &mut self.control,
            &self.catalog,
            NamespaceId::from(LOCAL_NAMESPACE),
            &mut custody,
            &self.ring,
            cache(),
            NonZeroU64::new(4).unwrap(),
        )
        .unwrap();
        let SpaceProvisionOutcome::Active(active) = coordinator
            .provision_first(request(
                published.paths.identity(),
                request_id,
                99999,
                number,
            ))
            .unwrap()
        else {
            panic!("owned generation is already Active")
        };
        active
    }

    fn fault_records(&self, published: &Published, fault: u8) {
        let db = self.pin(published).open_clean(cache()).unwrap();
        let txn = db.write_txn().unwrap();
        {
            let key = space_key(
                LOCAL_NAMESPACE,
                *published.paths.identity().space().0.as_bytes(),
            );
            let receipts: TableDefinition<&[u8; 16], &[u8]> =
                TableDefinition::new("__space_create_receipts_v1");
            match fault {
                0 => {
                    txn.open_table(receipts).unwrap().remove(&[77; 16]).unwrap();
                }
                1 => {
                    txn.open_table(receipts)
                        .unwrap()
                        .insert(&[77; 16], &[1u8][..])
                        .unwrap();
                }
                2 => {
                    txn.open_table(SPACES_TABLE).unwrap().remove(&key).unwrap();
                }
                3 => {
                    let mut row = published.expected.clone();
                    row.created_at_unix_nanos += 1;
                    txn.open_table(SPACES_TABLE)
                        .unwrap()
                        .insert(&key, &row)
                        .unwrap();
                }
                4 => {
                    let owners: TableDefinition<&str, &[u8]> =
                        TableDefinition::new("__space_records_owner");
                    let mut table = txn.open_table(owners).unwrap();
                    let mut bytes = table.get("generation").unwrap().unwrap().value().to_vec();
                    bytes[52..68].copy_from_slice(&[99; 16]);
                    table.insert("generation", bytes.as_slice()).unwrap();
                }
                5 => {
                    let mut table = txn.open_table(receipts).unwrap();
                    let mut bytes = table.get(&[77; 16]).unwrap().unwrap().value().to_vec();
                    bytes[66] ^= 1;
                    table.insert(&[77; 16], bytes.as_slice()).unwrap();
                }
                _ => unreachable!(),
            }
        }
        txn.commit().unwrap();
        drop(db);
    }

    fn fault_active(&self, published: &Published, fault: u8) {
        let placements: TableDefinition<&[u8; 32], &[u8]> =
            TableDefinition::new("space_placements_v1");
        let identity = published.paths.identity();
        let mut key = [0; 32];
        key[..16].copy_from_slice(identity.namespace().as_bytes());
        key[16..].copy_from_slice(identity.space().0.as_bytes());
        let txn = self.control.write_txn().unwrap();
        {
            let mut table = txn.open_table(placements).unwrap();
            let mut bytes = table.get(&key).unwrap().unwrap().value().to_vec();
            assert_eq!(&bytes[..2], &[2, 3]);
            match fault {
                0 => bytes[2..18].copy_from_slice(&[99; 16]),
                1 => bytes[78..94].copy_from_slice(&[99; 16]),
                2 => bytes[102..110].copy_from_slice(&u64::MAX.to_be_bytes()),
                _ => unreachable!(),
            }
            table.insert(&key, bytes.as_slice()).unwrap();
        }
        txn.commit().unwrap();
    }
}

fn request(
    identity: SpaceIdentity,
    id: [u8; 16],
    time: u64,
    number: u8,
) -> StagedSpaceRegistration {
    StagedSpaceRegistration::new(
        identity.namespace(),
        identity.space(),
        id,
        time,
        format!("fixture-{number}"),
        Some(vec![number; 17]),
    )
    .unwrap()
}

fn cache() -> NonZeroUsize {
    NonZeroUsize::new(CACHE).unwrap()
}

fn directory(entries: u64, opens: u64) -> ResidentSpaceDirectory {
    let budget = SpaceStoreBudget::new(
        SpaceStoreCapacity::new(entries, opens, entries * CACHE as u64, entries * 4),
        SpaceStoreCapacity::default(),
    )
    .unwrap();
    ResidentSpaceDirectory::new(budget)
        .ok()
        .expect("empty fixture budget")
}

fn directory_charge() -> SpaceStoreCharge {
    SpaceStoreCharge::new(CACHE as u64, 4).unwrap()
}

fn directory_start(
    directory: &mut ResidentSpaceDirectory,
    identity: SpaceIdentity,
) -> SpaceStoreOpenAttempt {
    let ResidentSpaceAdmission::Start(attempt) = directory
        .acquire(
            identity,
            SpaceStoreAdmissionClass::Ordinary,
            directory_charge(),
        )
        .unwrap()
    else {
        panic!("new owned fixture open")
    };
    assert_eq!(attempt.identity(), identity);
    attempt
}

#[test]
fn directory_coalesces_exact_cold_open_and_holds_real_close_charge() {
    let mut fixture = Fixture::new();
    let first = fixture.publish(2);
    let second = fixture.publish(4);
    let decision = fixture.decision(&first, [77; 16]);
    let mut directory = directory(2, 1);
    let first_attempt = directory_start(&mut directory, first.paths.identity());
    assert!(matches!(
        directory
            .acquire(
                first.paths.identity(),
                SpaceStoreAdmissionClass::Recovery,
                directory_charge()
            )
            .unwrap(),
        ResidentSpaceAdmission::JoinPending
    ));
    let other_incarnation = SpaceIdentity::new(
        first.paths.identity().namespace(),
        first.paths.identity().space(),
        Uuid::from_bytes([99; 16]),
    )
    .unwrap();
    for identity in [second.paths.identity(), other_incarnation] {
        assert!(matches!(
            directory.acquire(
                identity,
                SpaceStoreAdmissionClass::Ordinary,
                directory_charge()
            ),
            Err(ResidentSpaceDirectoryError::Budget(
                SpaceStoreBudgetError::Exhausted(SpaceStoreResource::ColdOpens)
            ))
        ));
    }
    assert_eq!(
        directory.reserved(),
        SpaceStoreCapacity::new(1, 1, CACHE as u64, 4)
    );
    assert!(directory
        .complete_open(&first_attempt, fixture.open(&first))
        .is_ok());
    let second_attempt = directory_start(&mut directory, second.paths.identity());
    assert!(directory
        .complete_open(&second_attempt, fixture.open(&second))
        .is_ok());
    let ResidentSpaceAdmission::Use(first_use) = directory
        .acquire(
            first.paths.identity(),
            SpaceStoreAdmissionClass::Ordinary,
            directory_charge(),
        )
        .unwrap()
    else {
        panic!("resident")
    };
    let ResidentSpaceAdmission::Use(second_use) = directory
        .acquire(
            second.paths.identity(),
            SpaceStoreAdmissionClass::Ordinary,
            directory_charge(),
        )
        .unwrap()
    else {
        panic!("sibling resident")
    };
    assert_eq!(
        first_use.read_active_creation(decision).unwrap(),
        (true, first.expected.clone())
    );
    assert_eq!(
        second_use.registry_read().unwrap(),
        Some(second.expected.clone())
    );
    directory.begin_close(first.paths.identity()).unwrap();
    assert!(matches!(
        directory.poll_close(first.paths.identity()).unwrap(),
        ResidentSpaceClose::Pending
    ));
    assert_eq!(
        directory.reserved(),
        SpaceStoreCapacity::new(2, 0, 2 * CACHE as u64, 8)
    );
    assert!(matches!(
        directory.acquire(
            first.paths.identity(),
            SpaceStoreAdmissionClass::Recovery,
            directory_charge()
        ),
        Err(ResidentSpaceDirectoryError::Budget(
            SpaceStoreBudgetError::Closing
        ))
    ));
    assert!(matches!(
        directory.acquire(
            other_incarnation,
            SpaceStoreAdmissionClass::Ordinary,
            directory_charge()
        ),
        Err(ResidentSpaceDirectoryError::Budget(
            SpaceStoreBudgetError::Exhausted(SpaceStoreResource::Entries)
        ))
    ));
    assert!(fixture.pin(&first).open_clean(cache()).is_err());
    assert_eq!(
        first_use.read_active_creation(decision).unwrap().1,
        first.expected
    );
    drop(first_use);
    let ResidentSpaceClose::Closed(closed) = directory.poll_close(first.paths.identity()).unwrap()
    else {
        panic!("operation released")
    };
    assert_eq!(closed.identity(), first.paths.identity());
    assert_eq!(closed.file_identity(), fixture.pin(&first).file_identity());
    assert_eq!(
        directory.reserved(),
        SpaceStoreCapacity::new(1, 0, CACHE as u64, 4)
    );
    let reopen = directory_start(&mut directory, first.paths.identity());
    assert!(directory
        .complete_open(&reopen, fixture.open(&first))
        .is_ok());
    directory.begin_close(first.paths.identity()).unwrap();
    assert!(matches!(
        directory.poll_close(first.paths.identity()).unwrap(),
        ResidentSpaceClose::Closed(_)
    ));
    assert_eq!(second_use.registry_read().unwrap(), Some(second.expected));
    directory.begin_close(second.paths.identity()).unwrap();
    assert!(matches!(
        directory.poll_close(second.paths.identity()).unwrap(),
        ResidentSpaceClose::Pending
    ));
    drop(second_use);
    assert!(matches!(
        directory.poll_close(second.paths.identity()).unwrap(),
        ResidentSpaceClose::Closed(_)
    ));
    assert_eq!(directory.reserved(), SpaceStoreCapacity::default());
}

#[test]
fn directory_foreign_and_stale_completion_return_the_still_open_owner() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let mut first = directory(1, 1);
    let mut second = directory(1, 1);
    let foreign = directory_start(&mut first, identity);
    let local = directory_start(&mut second, identity);
    let refusal = second
        .complete_open(&foreign, fixture.open(&published))
        .unwrap_err();
    let (error, resident) = refusal.into_parts();
    assert!(matches!(
        error,
        ResidentSpaceDirectoryError::Budget(SpaceStoreBudgetError::StaleAttempt)
    ));
    assert_eq!(
        second.reserved(),
        SpaceStoreCapacity::new(1, 1, CACHE as u64, 4)
    );
    assert!(fixture.pin(&published).open_clean(cache()).is_err());
    let operation = resident.try_acquire(identity).unwrap();
    assert_eq!(
        operation.registry_read().unwrap(),
        Some(published.expected.clone())
    );
    drop(operation);
    assert!(second.complete_open(&local, resident).is_ok());
    assert!(first
        .cleanup_failed_open(&foreign, || Ok::<(), ()>(()))
        .is_ok());
    second.begin_close(identity).unwrap();
    assert!(matches!(
        second.poll_close(identity).unwrap(),
        ResidentSpaceClose::Closed(_)
    ));
    let newer = directory_start(&mut second, identity);
    let refusal = second
        .complete_open(&local, fixture.open(&published))
        .unwrap_err();
    let (error, resident) = refusal.into_parts();
    assert!(matches!(
        error,
        ResidentSpaceDirectoryError::Budget(SpaceStoreBudgetError::StaleAttempt)
    ));
    assert_eq!(
        second.reserved(),
        SpaceStoreCapacity::new(1, 1, CACHE as u64, 4)
    );
    assert!(fixture.pin(&published).open_clean(cache()).is_err());
    assert!(second.complete_open(&newer, resident).is_ok());
    second.begin_close(identity).unwrap();
    assert!(matches!(
        second.poll_close(identity).unwrap(),
        ResidentSpaceClose::Closed(_)
    ));
    assert_eq!(first.reserved(), SpaceStoreCapacity::default());
    assert_eq!(second.reserved(), SpaceStoreCapacity::default());
}

#[test]
fn directory_wrong_generation_returns_sibling_to_its_own_open_attempt() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let second = fixture.publish(4);
    let mut directory = directory(2, 2);
    let first_attempt = directory_start(&mut directory, first.paths.identity());
    let second_attempt = directory_start(&mut directory, second.paths.identity());
    let refusal = directory
        .complete_open(&first_attempt, fixture.open(&second))
        .unwrap_err();
    let (error, sibling) = refusal.into_parts();
    assert!(matches!(
        error,
        ResidentSpaceDirectoryError::WrongGeneration
    ));
    assert_eq!(
        directory.reserved(),
        SpaceStoreCapacity::new(2, 2, 2 * CACHE as u64, 8)
    );
    let operation = sibling.try_acquire(second.paths.identity()).unwrap();
    assert_eq!(
        operation.registry_read().unwrap(),
        Some(second.expected.clone())
    );
    drop(operation);
    assert!(directory.complete_open(&second_attempt, sibling).is_ok());
    assert!(directory
        .complete_open(&first_attempt, fixture.open(&first))
        .is_ok());
    for (identity, expected) in [
        (first.paths.identity(), first.expected),
        (second.paths.identity(), second.expected),
    ] {
        let ResidentSpaceAdmission::Use(operation) = directory
            .acquire(
                identity,
                SpaceStoreAdmissionClass::Ordinary,
                directory_charge(),
            )
            .unwrap()
        else {
            panic!("resident")
        };
        assert_eq!(operation.registry_read().unwrap(), Some(expected));
        drop(operation);
        directory.begin_close(identity).unwrap();
        assert!(matches!(
            directory.poll_close(identity).unwrap(),
            ResidentSpaceClose::Closed(_)
        ));
    }
    assert_eq!(directory.reserved(), SpaceStoreCapacity::default());
}

#[test]
fn directory_failed_open_retains_charge_and_cleanup_until_actual_partial_owner_close() {
    use std::cell::Cell;
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let sibling = fixture.publish(4);
    let identity = published.paths.identity();
    let mut directory = directory(2, 1);
    let attempt = directory_start(&mut directory, identity);
    // An open job failed after constructing a partial resource owner. Cleanup
    // must finish releasing its real operation/engine before credit is returned.
    let partial = fixture.open(&published);
    let held = partial.try_acquire(identity).unwrap();
    let draining = partial.begin_close();
    let failed = directory
        .cleanup_failed_open(&attempt, || draining.try_close().map(|_| ()))
        .unwrap_err();
    let FailedSpaceOpenCleanup::Cleanup(draining) = failed else {
        panic!("accepted cleanup still pending")
    };
    assert_eq!(
        directory.reserved(),
        SpaceStoreCapacity::new(1, 1, CACHE as u64, 4)
    );
    assert!(matches!(
        directory.acquire(
            sibling.paths.identity(),
            SpaceStoreAdmissionClass::Ordinary,
            directory_charge()
        ),
        Err(ResidentSpaceDirectoryError::Budget(
            SpaceStoreBudgetError::Exhausted(SpaceStoreResource::ColdOpens)
        ))
    ));
    assert!(fixture.pin(&published).open_clean(cache()).is_err());
    assert_eq!(
        held.registry_read().unwrap(),
        Some(published.expected.clone())
    );
    drop(held);
    assert!(directory
        .cleanup_failed_open(&attempt, || draining.try_close().map(|_| ()))
        .is_ok());
    assert_eq!(directory.reserved(), SpaceStoreCapacity::default());
    let newer = directory_start(&mut directory, identity);
    let partial = fixture.open(&published);
    let called = Cell::new(false);
    let called_ref = &called;
    let cleanup = move || {
        called_ref.set(true);
        partial.begin_close().try_close().map(|_| ())
    };
    let refused = directory
        .cleanup_failed_open(&attempt, cleanup)
        .unwrap_err();
    let FailedSpaceOpenCleanup::Refused { error, cleanup } = refused else {
        panic!("stale cleanup")
    };
    assert_eq!(error, SpaceStoreBudgetError::StaleAttempt);
    assert!(!called.get());
    assert!(fixture.pin(&published).open_clean(cache()).is_err());
    assert_eq!(
        directory.reserved(),
        SpaceStoreCapacity::new(1, 1, CACHE as u64, 4)
    );
    assert!(directory.cleanup_failed_open(&newer, cleanup).is_ok());
    assert!(called.get());
    assert_eq!(directory.reserved(), SpaceStoreCapacity::default());
    assert!(fixture.pin(&published).open_clean(cache()).is_ok());
}

#[test]
fn directory_refuses_incoming_reserved_budget_without_losing_the_owner_token() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let mut budget = SpaceStoreBudget::new(
        SpaceStoreCapacity::new(1, 1, CACHE as u64, 4),
        SpaceStoreCapacity::default(),
    )
    .unwrap();
    let SpaceStoreAdmission::Start(attempt) = budget
        .admit(
            published.paths.identity(),
            SpaceStoreAdmissionClass::Ordinary,
            directory_charge(),
        )
        .unwrap()
    else {
        panic!("opening")
    };
    let mut returned = match ResidentSpaceDirectory::new(budget) {
        Err(budget) => budget,
        Ok(_) => panic!("unowned prior reservation cannot be adopted"),
    };
    assert_eq!(
        returned.reserved(),
        SpaceStoreCapacity::new(1, 1, CACHE as u64, 4)
    );
    assert_eq!(returned.validate_open_attempt(&attempt), Ok(()));
    returned.finish_failed_open_cleanup(&attempt).unwrap();
    assert_eq!(returned.reserved(), SpaceStoreCapacity::default());
}

#[test]
fn active_original_and_existing_decisions_return_current_owned_sibling_rows() {
    let mut fixture = Fixture::new();
    let first = fixture.publish(2);
    let second = fixture.publish(4);
    // Both generations committed the same request ID into separate files.
    let first_original = fixture.decision(&first, [77; 16]);
    let first_existing = fixture.decision(&first, [78; 16]);
    let second_original = fixture.decision(&second, [77; 16]);
    let second_existing = fixture.decision(&second, [78; 16]);
    let resident = fixture.open(&first);
    let sibling = fixture.open(&second);
    let operation = resident.try_acquire(first.paths.identity()).unwrap();
    let other = sibling.try_acquire(second.paths.identity()).unwrap();
    let original = operation.read_active_creation(first_original).unwrap();
    assert_eq!(original, (true, first.expected.clone()));
    assert_eq!(original.1.created_at_unix_nanos, 2);
    assert_eq!(original.1.last_active_unix_nanos, 1002);
    assert_eq!(original.1.memory_count, 20);
    assert_eq!(
        operation.read_active_creation(first_existing).unwrap(),
        (false, first.expected)
    );
    assert_eq!(
        other.read_active_creation(second_original).unwrap(),
        (true, second.expected.clone())
    );
    assert_eq!(
        other.read_active_creation(second_existing).unwrap(),
        (false, second.expected.clone())
    );
    assert!(matches!(
        operation.read_active_creation(second_original),
        Err(ResidentSpaceRecordsError::Registration(
            SpaceRegistrationError::Records(SpaceRecordsError::WrongGeneration)
        ))
    ));
    assert_eq!(
        other.read_active_creation(second_original).unwrap().1,
        second.expected
    );
    let pending = resident.begin_close();
    assert_eq!(pending.active(), 1);
    let pending = match pending.try_close() {
        Err(pending) => pending,
        Ok(_) => panic!("counted read owns file"),
    };
    assert!(operation.read_active_creation(first_original).unwrap().0);
    drop(operation);
    assert!(pending.try_close().is_ok());
    drop(other);
    assert!(sibling.begin_close().try_close().is_ok());
    assert_eq!(original.1.space_string, "updated-2"); // owned after real close
}

#[test]
fn active_generation_binding_and_inode_are_checked_before_missing_receipt() {
    for fault in 0..3 {
        let mut fixture = Fixture::new();
        let first = fixture.publish(2);
        let second = fixture.publish(4);
        fixture.fault_records(&first, 0);
        fixture.fault_active(&first, fault);
        let wrong = fixture.decision(&first, [77; 16]);
        let sibling_decision = fixture.decision(&second, [77; 16]);
        // Pin with the original valid evidence, then supply the foreign/stale control snapshot.
        let resident = fixture.open(&first);
        let sibling = fixture.open(&second);
        let operation = resident.try_acquire(first.paths.identity()).unwrap();
        let result = operation.read_active_creation(wrong);
        match fault {
            0 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(
                    SpaceRegistrationError::Records(SpaceRecordsError::WrongGeneration)
                ))
            )),
            1 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(
                    SpaceRegistrationError::Records(SpaceRecordsError::KeyBindingMismatch)
                ))
            )),
            2 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(
                    SpaceRegistrationError::Records(SpaceRecordsError::FileEvidenceMismatch)
                ))
            )),
            _ => unreachable!(),
        }
        let own = sibling.try_acquire(second.paths.identity()).unwrap();
        assert_eq!(
            own.read_active_creation(sibling_decision).unwrap(),
            (true, second.expected)
        );
        drop(operation);
        drop(own);
        assert!(resident.begin_close().try_close().is_ok());
        assert!(sibling.begin_close().try_close().is_ok());
    }
}

#[test]
fn active_missing_malformed_or_mismatched_result_never_returns_foreign_row() {
    for fault in [0, 1, 2, 3, 5] {
        let mut fixture = Fixture::new();
        let first = fixture.publish(2);
        let second = fixture.publish(4);
        fixture.fault_records(&first, fault);
        let decision = fixture.decision(&first, [77; 16]);
        let resident = fixture.open(&first);
        let operation = resident.try_acquire(first.paths.identity()).unwrap();
        let result = operation.read_active_creation(decision);
        match fault {
            0 | 2 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(
                    SpaceRegistrationError::MissingResult
                ))
            )),
            1 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(
                    SpaceRegistrationError::ReceiptFormat
                ))
            )),
            3 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(
                    SpaceRegistrationError::RowMismatch
                ))
            )),
            5 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(
                    SpaceRegistrationError::ReceiptMismatch
                ))
            )),
            _ => unreachable!(),
        }
        let sibling = fixture.open(&second);
        let own = sibling.try_acquire(second.paths.identity()).unwrap();
        let sibling_decision = fixture.decision(&second, [77; 16]);
        assert_eq!(
            own.read_active_creation(sibling_decision).unwrap().1,
            second.expected
        );
        drop(operation);
        drop(own);
        assert!(resident.begin_close().try_close().is_ok());
        assert!(sibling.begin_close().try_close().is_ok());
    }
}

#[test]
fn changed_persisted_owner_is_refused_before_resident_installation() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let pin = fixture.pin(&first);
    // Keep the original checked pin while mutating only the owned fixture stamp.
    fixture.fault_records(&first, 4);
    assert!(matches!(
        ResidentSpaceRecords::open(
            pin,
            NamespaceId::from(LOCAL_NAMESPACE),
            &fixture.catalog,
            cache(),
            2
        ),
        Err(ResidentSpaceRecordsError::Records(
            SpaceRecordsError::OwnerStampMismatch
        ))
    ));
}

#[test]
fn two_populated_siblings_read_only_their_exact_owned_registry_rows() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let second = fixture.publish(4);
    let resident = fixture.open(&first);
    let sibling = fixture.open(&second);
    let first_use = resident.try_acquire(first.paths.identity()).unwrap();
    let second_use = sibling.try_acquire(second.paths.identity()).unwrap();
    let owned = first_use.registry_read().unwrap().unwrap();
    assert_eq!(owned, first.expected);
    assert_eq!(
        second_use.registry_read().unwrap(),
        Some(second.expected.clone())
    );
    for foreign in [
        second.paths.identity(),
        SpaceIdentity::new(
            first.paths.identity().namespace(),
            first.paths.identity().space(),
            Uuid::from_bytes([99; 16]),
        )
        .unwrap(),
        SpaceIdentity::new(
            fixture.catalog.lookup(NamespaceId::from(8)).unwrap().uuid(),
            first.paths.identity().space(),
            first.paths.identity().generation(),
        )
        .unwrap(),
    ] {
        assert!(matches!(
            resident.try_acquire(foreign),
            Err(ResidentSpaceRecordsError::Admission(
                SpaceUsePermitError::WrongGeneration
            ))
        ));
    }
    assert_eq!(
        second_use.registry_read().unwrap(),
        Some(second.expected.clone())
    );
    drop(first_use);
    drop(second_use);
    assert!(resident.begin_close().try_close().is_ok());
    assert!(sibling.begin_close().try_close().is_ok());
    assert_eq!(owned.space_string, first.expected.space_string); // no engine guard survives
}

#[test]
fn held_use_keeps_file_and_budget_pending_then_close_allows_exact_reopen() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let mut budget = SpaceStoreBudget::new(
        SpaceStoreCapacity::new(1, 1, CACHE as u64, 4),
        SpaceStoreCapacity::default(),
    )
    .unwrap();
    let charge = SpaceStoreCharge::new(CACHE as u64, 4).unwrap();
    let SpaceStoreAdmission::Start(open) = budget
        .admit(identity, SpaceStoreAdmissionClass::Ordinary, charge)
        .unwrap()
    else {
        panic!("fresh reservation")
    };
    let resident = fixture.open(&published);
    budget.mark_resident(&open).unwrap();
    let pinned_use = resident.try_acquire(identity).unwrap();
    let close = budget.begin_close(identity).unwrap();
    let draining = resident.begin_close();
    assert_eq!(draining.identity(), identity);
    assert_eq!(draining.active(), 1);
    let pending = match draining.try_close() {
        Err(pending) => pending,
        Ok(_) => panic!("held operation must delay close"),
    };
    assert_eq!(budget.reserved().entries(), 1);
    assert_eq!(budget.reserved().cache_bytes(), CACHE as u64);
    assert!(matches!(
        budget.admit(identity, SpaceStoreAdmissionClass::Ordinary, charge),
        Err(SpaceStoreBudgetError::Closing)
    ));
    assert!(fixture.pin(&published).open_clean(cache()).is_err());
    assert_eq!(
        pinned_use.registry_read().unwrap(),
        Some(published.expected.clone())
    );
    drop(pinned_use);
    let closed = match pending.try_close() {
        Ok(closed) => closed,
        Err(_) => panic!("all operations released"),
    };
    assert_eq!(closed.identity(), identity);
    assert_eq!(
        closed.file_identity(),
        fixture.pin(&published).file_identity()
    );
    budget.finish_close(&close).unwrap();
    assert_eq!(budget.reserved(), SpaceStoreCapacity::default());
    let reopened = fixture.open(&published);
    let operation = reopened.try_acquire(identity).unwrap();
    assert_eq!(operation.registry_read().unwrap(), Some(published.expected));
    drop(operation);
    assert!(reopened.begin_close().try_close().is_ok());
}

#[test]
fn foreign_locator_and_key_owner_refuse_without_affecting_sibling() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let second = fixture.publish(4);
    let sibling = fixture.open(&second);
    for namespace in [8, 99] {
        assert!(matches!(
            ResidentSpaceRecords::open(
                fixture.pin(&first),
                NamespaceId::from(namespace),
                &fixture.catalog,
                cache(),
                2
            ),
            Err(ResidentSpaceRecordsError::NamespaceLocatorMismatch)
        ));
    }
    assert!(matches!(
        PublishedSpaceRecords::pin(
            &first.paths,
            first.active,
            fixture.snapshot(second.paths.identity(), false)
        ),
        Err(SpaceRecordsError::WrongGeneration)
    ));
    assert!(matches!(
        ResidentSpaceRecords::open(
            fixture.pin(&first),
            NamespaceId::from(LOCAL_NAMESPACE),
            &fixture.catalog,
            cache(),
            0
        ),
        Err(ResidentSpaceRecordsError::Admission(
            SpaceUsePermitError::InvalidCapacity
        ))
    ));
    // Same UUID mapping on another shard root is still a foreign locator.
    let foreign_root = tempfile::tempdir().unwrap();
    fs::copy(
        brain_storage::ShardPaths::at(fixture.root.path()).namespace_catalog(),
        brain_storage::ShardPaths::at(foreign_root.path()).namespace_catalog(),
    )
    .unwrap();
    let foreign_catalog = NamespaceCatalog::reconcile(
        foreign_root.path(),
        &[(LOCAL_NAMESPACE, "fixture".into()), (8, "other".into())],
    )
    .unwrap();
    assert!(matches!(
        ResidentSpaceRecords::open(
            fixture.pin(&first),
            NamespaceId::from(LOCAL_NAMESPACE),
            &foreign_catalog,
            cache(),
            2,
        ),
        Err(ResidentSpaceRecordsError::NamespaceLocatorMismatch)
    ));
    let operation = sibling.try_acquire(second.paths.identity()).unwrap();
    assert_eq!(operation.registry_read().unwrap(), Some(second.expected));
    drop(operation);
    assert!(sibling.begin_close().try_close().is_ok());
}

#[test]
fn dropping_close_observer_cannot_release_a_live_operation_file() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let resident = fixture.open(&published);
    let first = resident.try_acquire(published.paths.identity()).unwrap();
    let second = resident.try_acquire(published.paths.identity()).unwrap();
    assert!(matches!(
        resident.try_acquire(published.paths.identity()),
        Err(ResidentSpaceRecordsError::Admission(
            SpaceUsePermitError::AtCapacity
        ))
    ));
    drop(second);
    drop(resident.begin_close());
    assert!(fixture.pin(&published).open_clean(cache()).is_err());
    assert_eq!(
        first.registry_read().unwrap(),
        Some(published.expected.clone())
    );
    drop(first);
    let reopened = fixture.open(&published);
    assert!(reopened.begin_close().try_close().is_ok());
}
