#![cfg(target_os = "linux")]

use std::{
    collections::BTreeMap,
    fs,
    num::{NonZeroU64, NonZeroUsize},
    path::{Path, PathBuf},
    sync::Arc,
};

use brain_core::{NamespaceId, SpaceId};
use brain_crypto::{GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
use brain_metadata::{
    registry,
    tables::space::{space_key, SpaceMetadata, SPACES_TABLE},
    verify_staged_registration, CreatePlacement, GenerationKeySnapshot, GenerationKeyState,
    GenerationRootKeys, MetadataDb, PlacementState, RecordsEvidence, ReservePlacement,
    SpaceCreateReceipt, SpacePlacement, SpacePlacements, SpaceProvisionOutcome,
    SpacePublicationContinuation, SpacePublicationError, SpaceRecordsError, SpaceRegistrationError,
    StagedGeneration, StagedSpaceRegistration,
};
use brain_storage::{
    publish_space_generation, GenerationFileIdentity, GenerationIoError, NamespaceCatalog,
    NamespacePaths, NewSpaceStage, PinnedSpaceGeneration, SpaceGenerationPaths, SpaceIdentity,
};
use redb::{Database, ReadableDatabase, ReadableTable, TableDefinition, WriteTransaction};
use tempfile::TempDir;
use uuid::Uuid;

const LOCAL: u32 = 7;
const RECEIPTS: TableDefinition<&[u8; 16], &[u8]> = TableDefinition::new("__space_create_receipts");

fn cache() -> NonZeroUsize {
    NonZeroUsize::new(1024 * 1024).unwrap()
}
fn pending_limit() -> NonZeroU64 {
    NonZeroU64::new(4).unwrap()
}

struct Owners {
    control: MetadataDb,
    custody: GenerationKeystore<Arc<MemoryReplica>>,
}
struct Case {
    paths: SpaceGenerationPaths,
    placement: SpacePlacement,
    receipt: SpaceCreateReceipt,
    number: u8,
}
struct Fixture {
    root: TempDir,
    catalog: Arc<NamespaceCatalog>,
    namespace: NamespacePaths,
    ring: KeyRing,
    signer: LogSigner,
    replica: Arc<MemoryReplica>,
}

impl Fixture {
    fn new() -> (Self, Owners) {
        let root = tempfile::tempdir().unwrap();
        let catalog =
            NamespaceCatalog::reconcile(root.path(), &[(LOCAL, "fixture".into())]).unwrap();
        let namespace = catalog.lookup(NamespaceId::from(LOCAL)).unwrap();
        fs::create_dir_all(namespace.root()).unwrap();
        let control = MetadataDb::open(namespace.metadata_db()).unwrap();
        SpacePlacements::new(control.db(), namespace.uuid(), pending_limit())
            .unwrap()
            .initialize()
            .unwrap();
        // Publicly known synthetic fixture KEK, allowing the owned child to reopen custody.
        let ring = KeyRing::new(1, &[7u8; brain_crypto::KEK_LEN]).unwrap();
        let signer = LogSigner::generate().unwrap();
        let replica = Arc::new(MemoryReplica::new());
        let custody = GenerationKeystore::create(
            &namespace.root().join("fixture-generation-custody"),
            Arc::clone(&replica),
            signer.verifier(),
        )
        .unwrap();
        (
            Self {
                root,
                catalog,
                namespace,
                ring,
                signer,
                replica,
            },
            Owners { control, custody },
        )
    }

    fn reopen(&self) -> Owners {
        // Fixture setup uses the existing MetadataDb opener, whose create
        // semantics are NOT production existing-only admission. Here the exact
        // owned, nonempty control file is asserted present before reopening.
        assert!(fs::metadata(self.namespace.metadata_db()).unwrap().len() > 0);
        let control = MetadataDb::open(self.namespace.metadata_db()).unwrap();
        let custody = GenerationKeystore::open_existing(
            &self.namespace.root().join("fixture-generation-custody"),
            Arc::clone(&self.replica),
            self.signer.verifier(),
        )
        .unwrap();
        Owners { control, custody }
    }

    fn repo<'a>(&self, owners: &'a Owners) -> SpacePlacements<'a> {
        SpacePlacements::new(owners.control.db(), self.namespace.uuid(), pending_limit()).unwrap()
    }

    fn create(&self, owners: &mut Owners, number: u8) -> Case {
        let identity = SpaceIdentity::new(
            self.namespace.uuid(),
            SpaceId(Uuid::from_bytes([number; 16])),
            Uuid::from_bytes([number + 1; 16]),
        )
        .unwrap();
        let paths = SpaceGenerationPaths::new(self.root.path(), &self.namespace, identity).unwrap();
        let request = StagedSpaceRegistration::new(
            identity.namespace(),
            identity.space(),
            [number; 16],
            u64::from(number) * 100,
            format!("space-{number}"),
            Some(vec![number; 32]),
        )
        .unwrap();
        let intent = request.reservation(identity).unwrap();
        let ReservePlacement::Reserved(reserved) = self.repo(owners).reserve(intent).unwrap()
        else {
            panic!("fresh owned space")
        };
        let snapshot = GenerationRootKeys::new(identity, &mut owners.custody, &self.ring)
            .unwrap()
            .mint_root()
            .unwrap();
        let (stage, records) = NewSpaceStage::create(&paths).unwrap().into_parts().unwrap();
        let file = records.file_identity();
        let evidence = RecordsEvidence::new(*snapshot.binding().as_bytes(), file).unwrap();
        let reserved = self
            .repo(owners)
            .attest_initializing(reserved.intent(), evidence)
            .unwrap();
        let receipt = request
            .initialize(
                StagedGeneration::new(&paths, records, snapshot, reserved).unwrap(),
                NamespaceId::from(LOCAL),
                &self.catalog,
                cache(),
                &self.repo(owners),
            )
            .unwrap();
        drop(stage.sync_and_pin().unwrap());
        Case {
            paths,
            placement: reserved,
            receipt,
            number,
        }
    }

    fn snapshot(&self, owners: &mut Owners, case: &Case) -> GenerationKeySnapshot {
        match GenerationRootKeys::new(case.paths.identity(), &mut owners.custody, &self.ring)
            .unwrap()
            .lookup_existing()
            .unwrap()
        {
            GenerationKeyState::Live(snapshot) => snapshot,
            _ => panic!("synthetic fixture root must be live"),
        }
    }

    fn complete(
        &self,
        owners: &mut Owners,
        case: &Case,
    ) -> Result<SpaceCreateReceipt, SpacePublicationError> {
        SpacePublicationContinuation::new(
            &owners.control,
            &self.catalog,
            NamespaceId::from(LOCAL),
            &mut owners.custody,
            &self.ring,
            cache(),
            pending_limit(),
        )?
        .complete_pending(case.placement.intent())
    }

    fn prepare(&self, owners: &mut Owners, case: &Case) -> SpacePlacement {
        let snapshot = self.snapshot(owners, case);
        let proof = verify_staged_registration(
            &case.paths,
            case.placement,
            NamespaceId::from(LOCAL),
            &self.catalog,
            snapshot,
            cache(),
            &self.repo(owners),
        )
        .unwrap();
        let file = proof.file_identity();
        let evidence = RecordsEvidence::new(*proof.binding().as_bytes(), file).unwrap();
        self.repo(owners)
            .prepare(case.placement.intent(), evidence)
            .unwrap()
    }

    fn setup_pair() -> (Self, Owners, Case, Case) {
        let (fixture, mut owners) = Self::new();
        let sibling = fixture.create(&mut owners, 4);
        assert_eq!(
            fixture.complete(&mut owners, &sibling).unwrap(),
            sibling.receipt
        );
        let target = fixture.create(&mut owners, 2);
        (fixture, owners, target, sibling)
    }

    fn assert_pending(&self, owners: &Owners, case: &Case, expected: SpacePlacement) {
        assert_eq!(
            self.repo(owners)
                .lookup(case.paths.identity().space())
                .unwrap(),
            Some(expected)
        );
        assert!(!matches!(expected.state(), PlacementState::Active(_)));
        let (pending, _) = self
            .repo(owners)
            .pending_page(None, NonZeroUsize::new(4).unwrap())
            .unwrap()
            .into_parts();
        assert_eq!(pending, vec![expected]);
        let (all, _) = self
            .repo(owners)
            .placement_page(None, NonZeroUsize::new(4).unwrap())
            .unwrap()
            .into_parts();
        assert_eq!(
            all.iter()
                .filter(|row| matches!(row.state(), PlacementState::Active(_)))
                .count(),
            1
        );
    }

    fn assert_active(&self, owners: &Owners, case: &Case) -> SpacePlacement {
        let active = self
            .repo(owners)
            .lookup(case.paths.identity().space())
            .unwrap()
            .unwrap();
        let PlacementState::Active(evidence) = active.state() else {
            panic!("must be Active after final verified commit")
        };
        assert_eq!(active.intent(), case.placement.intent());
        let pin = PinnedSpaceGeneration::open_published(&case.paths, evidence.file()).unwrap();
        let reader = Database::builder()
            .set_cache_size(cache().get())
            .open_read_only(pin.records_path())
            .unwrap();
        let txn = reader.begin_read().unwrap();
        assert_eq!(
            registry::space_get(&txn, LOCAL, *case.paths.identity().space().0.as_bytes()).unwrap(),
            Some(SpaceMetadata::new(
                u64::from(case.number) * 100,
                format!("space-{}", case.number),
                Some(vec![case.number; 32])
            ))
        );
        case.receipt
            .require_exact(
                txn.open_table(RECEIPTS)
                    .unwrap()
                    .get(&case.receipt.request_id())
                    .unwrap()
                    .unwrap()
                    .value(),
            )
            .unwrap();
        active
    }
}

type Tree = BTreeMap<PathBuf, Option<Vec<u8>>>;
fn tree(root: &Path) -> Option<Tree> {
    if !root.exists() {
        return None;
    }
    fn visit(root: &Path, path: &Path, out: &mut Tree) {
        for entry in fs::read_dir(path).unwrap() {
            let entry = entry.unwrap();
            let path = entry.path();
            let kind = entry.file_type().unwrap();
            if kind.is_dir() {
                out.insert(path.strip_prefix(root).unwrap().to_path_buf(), None);
                visit(root, &path, out);
            } else {
                assert!(kind.is_file());
                out.insert(
                    path.strip_prefix(root).unwrap().to_path_buf(),
                    Some(fs::read(path).unwrap()),
                );
            }
        }
    }
    let mut out = Tree::new();
    visit(root, root, &mut out);
    Some(out)
}
fn artifacts(case: &Case) -> (Option<Tree>, Option<Tree>) {
    (tree(case.paths.staged_root()), tree(case.paths.root()))
}

// All direct mutation is in this private owned-fixture seam, never a runtime knob.
fn mutate_owned_records(case: &Case, final_location: bool, change: impl FnOnce(&WriteTransaction)) {
    let path = if final_location {
        case.paths.records()
    } else {
        case.paths.staged_records()
    };
    let db = Database::builder()
        .set_cache_size(cache().get())
        .open(path)
        .unwrap();
    let txn = db.begin_write().unwrap();
    change(&txn);
    txn.commit().unwrap();
    drop(db);
}

// Deliberate owned-control corruption for resumed Prepared admission tests.
fn overwrite_initializing_evidence(
    fixture: &Fixture,
    owners: &Owners,
    paths: &SpaceGenerationPaths,
    evidence: RecordsEvidence,
) {
    let mut key = [0u8; 32];
    key[..16].copy_from_slice(paths.identity().namespace().as_bytes());
    key[16..].copy_from_slice(paths.identity().space().0.as_bytes());
    let table_def: TableDefinition<&[u8; 32], &[u8]> = TableDefinition::new("space_placements");
    let txn = owners.control.write_txn().unwrap();
    {
        let mut table = txn.open_table(table_def).unwrap();
        let mut bytes = table.get(&key).unwrap().unwrap().value().to_vec();
        // Layout: state tag (1 = Initializing), 72-byte intent, then the
        // 16-byte key binding and the 16-byte file identity.
        assert_eq!(bytes[0], 1);
        bytes[73..89].copy_from_slice(&evidence.key_binding());
        bytes[89..105].copy_from_slice(&evidence.file().as_bytes());
        table.insert(&key, bytes.as_slice()).unwrap();
    }
    txn.commit().unwrap();
    assert_eq!(
        fixture
            .repo(owners)
            .lookup(paths.identity().space())
            .unwrap()
            .unwrap()
            .state(),
        PlacementState::Initializing(evidence)
    );
}

#[test]
fn resumes_initializing_after_receipt_with_reopened_control_and_custody_without_changing_sibling() {
    let (fixture, owners, target, sibling) = Fixture::setup_pair();
    fixture.assert_pending(&owners, &target, target.placement);
    let sibling_state = fixture.assert_active(&owners, &sibling);
    let sibling_before = tree(sibling.paths.root());
    drop(owners); // close the actual file-backed control and custody owners
    let mut reopened = fixture.reopen();
    fixture.assert_pending(&reopened, &target, target.placement);
    assert_eq!(
        fixture.complete(&mut reopened, &target).unwrap(),
        target.receipt
    );
    fixture.assert_active(&reopened, &target);
    assert!(!target.paths.staged_root().exists());
    assert_eq!(fixture.assert_active(&reopened, &sibling), sibling_state);
    assert_eq!(tree(sibling.paths.root()), sibling_before);
    let (pending, _) = fixture
        .repo(&reopened)
        .pending_page(None, NonZeroUsize::new(4).unwrap())
        .unwrap()
        .into_parts();
    assert!(pending.is_empty());
    assert!(matches!(
        fixture.complete(&mut reopened, &target),
        Err(SpacePublicationError::NotPending)
    ));
}

#[test]
fn resumes_prepared_after_rename_with_same_inode_before_the_only_active_commit() {
    let (fixture, mut owners, target, sibling) = Fixture::setup_pair();
    let prepared = fixture.prepare(&mut owners, &target);
    fixture.assert_pending(&owners, &target, prepared);
    let PlacementState::Prepared(evidence) = prepared.state() else {
        unreachable!()
    };
    let expected = evidence.file();
    drop(publish_space_generation(&target.paths, expected).unwrap());
    assert!(!target.paths.staged_root().exists());
    fixture.assert_pending(&owners, &target, prepared); // rename alone has no Active credit
    let sibling_state = fixture.assert_active(&owners, &sibling);
    let before = tree(target.paths.root());
    let sibling_before = tree(sibling.paths.root());
    drop(owners);
    let mut reopened = fixture.reopen();
    fixture.assert_pending(&reopened, &target, prepared);
    assert_eq!(
        fixture.complete(&mut reopened, &target).unwrap(),
        target.receipt
    );
    let active = fixture.assert_active(&reopened, &target);
    let PlacementState::Active(final_evidence) = active.state() else {
        unreachable!()
    };
    assert_eq!(final_evidence, evidence);
    assert_eq!(tree(target.paths.root()), before);
    assert_eq!(fixture.assert_active(&reopened, &sibling), sibling_state);
    assert_eq!(tree(sibling.paths.root()), sibling_before);
}

#[test]
fn invalid_committed_stage_never_advances_initializing_and_keeps_both_siblings_unchanged() {
    for fault in 0..3 {
        let (fixture, owners, target, sibling) = Fixture::setup_pair();
        mutate_owned_records(&target, false, |txn| match fault {
            0 => {
                txn.open_table(RECEIPTS)
                    .unwrap()
                    .remove(&[target.number; 16])
                    .unwrap();
            }
            1 => {
                txn.open_table(RECEIPTS)
                    .unwrap()
                    .insert(&[target.number; 16], b"malformed".as_slice())
                    .unwrap();
            }
            _ => {
                let mut table = txn.open_table(SPACES_TABLE).unwrap();
                let key = space_key(LOCAL, *target.paths.identity().space().0.as_bytes());
                let mut row = table.get(&key).unwrap().unwrap().value();
                row.space_string.push('x');
                table.insert(&key, &row).unwrap();
            }
        });
        let before = artifacts(&target);
        let sibling_before = tree(sibling.paths.root());
        drop(owners);
        let mut reopened = fixture.reopen();
        // Capture after fixture owner reopen: redb close/reopen allocator work is
        // external to continuation; byte invariance concerns the refused action.
        let control_before_reopen_action = fs::read(fixture.namespace.metadata_db()).unwrap();
        let result = fixture.complete(&mut reopened, &target);
        match fault {
            0 => assert!(matches!(
                result,
                Err(SpacePublicationError::Registration(
                    SpaceRegistrationError::MissingResult
                ))
            )),
            1 => assert!(matches!(
                result,
                Err(SpacePublicationError::Registration(
                    SpaceRegistrationError::ReceiptFormat
                ))
            )),
            _ => assert!(matches!(
                result,
                Err(SpacePublicationError::Registration(
                    SpaceRegistrationError::RowMismatch
                ))
            )),
        }
        assert_eq!(artifacts(&target), before);
        assert_eq!(tree(sibling.paths.root()), sibling_before);
        assert_eq!(
            fs::read(fixture.namespace.metadata_db()).unwrap(),
            control_before_reopen_action
        );
        fixture.assert_pending(&reopened, &target, target.placement);
        fixture.assert_active(&reopened, &sibling);
    }
}

#[test]
fn persisted_wrong_inode_or_binding_refuses_before_publication_and_preserves_prepared() {
    for wrong_binding in [false, true] {
        let (fixture, mut owners, target, sibling) = Fixture::setup_pair();
        let proof = verify_staged_registration(
            &target.paths,
            target.placement,
            NamespaceId::from(LOCAL),
            &fixture.catalog,
            fixture.snapshot(&mut owners, &target),
            cache(),
            &fixture.repo(&owners),
        )
        .unwrap();
        let file = proof.file_identity();
        let mut binding = *proof.binding().as_bytes();
        if wrong_binding {
            binding[0] ^= 1;
            if binding == [0; 16] {
                binding[1] = 1;
            }
        }
        let evidence = RecordsEvidence::new(
            binding,
            if wrong_binding {
                file
            } else {
                GenerationFileIdentity::mint()
            },
        )
        .unwrap();
        assert!(matches!(
            fixture
                .repo(&owners)
                .prepare(target.placement.intent(), evidence),
            Err(brain_metadata::PlacementError::EvidenceConflict)
        ));
        overwrite_initializing_evidence(&fixture, &owners, &target.paths, evidence);
        let prepared = fixture
            .repo(&owners)
            .prepare(target.placement.intent(), evidence)
            .unwrap();
        drop(proof);
        let before = artifacts(&target);
        let sibling_before = tree(sibling.paths.root());
        drop(owners);
        let mut reopened = fixture.reopen();
        let control_before = fs::read(fixture.namespace.metadata_db()).unwrap();
        let result = fixture.complete(&mut reopened, &target);
        if wrong_binding {
            assert!(matches!(result, Err(SpacePublicationError::Custody(_))));
        } else {
            assert!(matches!(
                result,
                Err(SpacePublicationError::FileEvidenceMismatch)
            ));
        }
        assert_eq!(artifacts(&target), before);
        assert_eq!(tree(sibling.paths.root()), sibling_before);
        assert_eq!(
            fs::read(fixture.namespace.metadata_db()).unwrap(),
            control_before
        );
        fixture.assert_pending(&reopened, &target, prepared);
        fixture.assert_active(&reopened, &sibling);
    }
}

#[test]
fn conflicting_missing_and_replaced_final_artifacts_remain_pending_without_overwrite() {
    for fault in 0..4 {
        let (fixture, mut owners, target, sibling) = Fixture::setup_pair();
        let prepared = fixture.prepare(&mut owners, &target);
        let PlacementState::Prepared(evidence) = prepared.state() else {
            unreachable!()
        };
        let expected = evidence.file();
        let retained = fixture.root.path().join("retained-original");
        match fault {
            0 => {
                // both locations present: refuse, even with matching manifest
                fs::create_dir_all(target.paths.vectors()).unwrap();
                fs::copy(
                    target.paths.staged_publication_record(),
                    target.paths.publication_record(),
                )
                .unwrap();
                fs::copy(target.paths.staged_records(), target.paths.records()).unwrap();
            }
            1 => {
                fs::rename(target.paths.staged_root(), &retained).unwrap();
            }
            2 => {
                drop(publish_space_generation(&target.paths, expected).unwrap());
                fs::rename(target.paths.records(), &retained).unwrap();
                fs::copy(sibling.paths.records(), target.paths.records()).unwrap();
            }
            _ => {
                drop(publish_space_generation(&target.paths, expected).unwrap());
                mutate_owned_records(&target, true, |txn| {
                    txn.open_table(RECEIPTS)
                        .unwrap()
                        .insert(&[target.number; 16], b"malformed".as_slice())
                        .unwrap();
                });
            }
        }
        let before = artifacts(&target);
        let sibling_before = tree(sibling.paths.root());
        let retained_before = if retained.is_file() {
            Some(fs::read(&retained).unwrap())
        } else {
            None
        };
        let retained_tree = if retained.is_dir() {
            tree(&retained)
        } else {
            None
        };
        drop(owners);
        let mut reopened = fixture.reopen();
        let control_before = fs::read(fixture.namespace.metadata_db()).unwrap();
        let result = fixture.complete(&mut reopened, &target);
        match fault {
            0 => assert!(matches!(
                result,
                Err(SpacePublicationError::Generation(
                    GenerationIoError::Conflict
                ))
            )),
            1 => assert!(matches!(
                result,
                Err(SpacePublicationError::Generation(
                    GenerationIoError::Missing
                ))
            )),
            // A records file the manifest does not name is refused when its
            // owner record is read, before any write.
            2 => assert!(
                matches!(
                    result,
                    Err(SpacePublicationError::Registration(
                        SpaceRegistrationError::Records(
                            SpaceRecordsError::OwnerRecordMismatch
                                | SpaceRecordsError::RecordsFileMismatch
                        )
                    ))
                ),
                "{result:?}"
            ),
            _ => assert!(matches!(
                result,
                Err(SpacePublicationError::Registration(
                    SpaceRegistrationError::ReceiptFormat
                ))
            )),
        }
        assert_eq!(artifacts(&target), before);
        assert_eq!(tree(sibling.paths.root()), sibling_before);
        if let Some(bytes) = retained_before {
            assert_eq!(fs::read(&retained).unwrap(), bytes);
        }
        if retained_tree.is_some() {
            assert_eq!(tree(&retained), retained_tree);
        }
        assert_eq!(
            fs::read(fixture.namespace.metadata_db()).unwrap(),
            control_before
        );
        fixture.assert_pending(&reopened, &target, prepared);
        fixture.assert_active(&reopened, &sibling);
    }
}

#[test]
fn stale_intent_and_foreign_control_owner_cannot_touch_the_pending_generation() {
    let (fixture, mut owners, target, sibling) = Fixture::setup_pair();
    let before = artifacts(&target);
    let sibling_before = tree(sibling.paths.root());
    let control_before = fs::read(fixture.namespace.metadata_db()).unwrap();
    let intent = target.placement.intent();
    for stale in [
        CreatePlacement::new(
            intent.identity(),
            [99; 16],
            intent.request_digest(),
            intent.created_at_unix_nanos(),
        ),
        CreatePlacement::new(
            SpaceIdentity::new(
                intent.identity().namespace(),
                intent.identity().space(),
                Uuid::from_bytes([99; 16]),
            )
            .unwrap(),
            intent.request_id(),
            intent.request_digest(),
            intent.created_at_unix_nanos(),
        ),
    ] {
        let mut continuation = SpacePublicationContinuation::new(
            &owners.control,
            &fixture.catalog,
            NamespaceId::from(LOCAL),
            &mut owners.custody,
            &fixture.ring,
            cache(),
            pending_limit(),
        )
        .unwrap();
        assert!(matches!(
            continuation.complete_pending(stale),
            Err(SpacePublicationError::StalePlacement)
        ));
    }
    let foreign = MetadataDb::open(fixture.root.path().join("foreign-control.redb")).unwrap();
    assert!(matches!(
        SpacePublicationContinuation::new(
            &foreign,
            &fixture.catalog,
            NamespaceId::from(LOCAL),
            &mut owners.custody,
            &fixture.ring,
            cache(),
            pending_limit()
        ),
        Err(SpacePublicationError::ControlLocatorMismatch)
    ));
    let mut foreign_custody = GenerationKeystore::create(
        &fixture.root.path().join("foreign-custody"),
        Arc::new(MemoryReplica::new()),
        fixture.signer.verifier(),
    )
    .unwrap();
    GenerationRootKeys::new(
        sibling.paths.identity(),
        &mut foreign_custody,
        &fixture.ring,
    )
    .unwrap()
    .mint_root()
    .unwrap();
    let mut continuation = SpacePublicationContinuation::new(
        &owners.control,
        &fixture.catalog,
        NamespaceId::from(LOCAL),
        &mut foreign_custody,
        &fixture.ring,
        cache(),
        pending_limit(),
    )
    .unwrap();
    assert!(matches!(
        continuation.complete_pending(target.placement.intent()),
        Err(SpacePublicationError::KeyAbsent)
    ));
    drop(continuation);
    assert_eq!(artifacts(&target), before);
    assert_eq!(tree(sibling.paths.root()), sibling_before);
    assert_eq!(
        fs::read(fixture.namespace.metadata_db()).unwrap(),
        control_before
    );
    fixture.assert_pending(&owners, &target, target.placement);
    fixture.assert_active(&owners, &sibling);
}

fn first_request(fixture: &Fixture, number: u8, id: [u8; 16], at: u64) -> StagedSpaceRegistration {
    StagedSpaceRegistration::new(
        fixture.namespace.uuid(),
        SpaceId(Uuid::from_bytes([number; 16])),
        id,
        at,
        format!("space-{number}"),
        Some(vec![number; 32]),
    )
    .unwrap()
}

#[test]
fn publication_reuses_shared_control_with_an_existing_observer() {
    let (fixture, owners) = Fixture::new();
    let Owners {
        control,
        mut custody,
    } = owners;
    let shared = Arc::new(control);
    let observer = Arc::clone(&shared);
    let request = first_request(&fixture, 3, [44; 16], 400);
    let space = SpaceId::from([3; 16]);
    let outcome = SpacePublicationContinuation::new(
        shared.as_ref(),
        &fixture.catalog,
        NamespaceId::from(LOCAL),
        &mut custody,
        &fixture.ring,
        cache(),
        pending_limit(),
    )
    .unwrap()
    .provision_first(request)
    .unwrap();
    let SpaceProvisionOutcome::Published(receipt) = outcome else {
        panic!("fresh publication should complete");
    };
    assert_eq!(receipt.identity().space(), space);
    let placement = SpacePlacements::new(observer.db(), fixture.namespace.uuid(), pending_limit())
        .unwrap()
        .lookup(space)
        .unwrap()
        .unwrap();
    assert_eq!(placement.intent().identity(), receipt.identity());
    assert!(matches!(placement.state(), PlacementState::Active(_)));
}

fn first(
    fixture: &Fixture,
    owners: &mut Owners,
    request: StagedSpaceRegistration,
) -> Result<SpaceProvisionOutcome, SpacePublicationError> {
    SpacePublicationContinuation::new(
        &owners.control,
        &fixture.catalog,
        NamespaceId::from(LOCAL),
        &mut owners.custody,
        &fixture.ring,
        cache(),
        pending_limit(),
    )?
    .provision_first(request)
}

fn published_case(
    fixture: &Fixture,
    owners: &Owners,
    number: u8,
    outcome: SpaceProvisionOutcome,
) -> Case {
    let SpaceProvisionOutcome::Published(receipt) = outcome else {
        panic!("new request must return its committed receipt")
    };
    let placement = fixture
        .repo(owners)
        .lookup(receipt.identity().space())
        .unwrap()
        .unwrap();
    assert!(matches!(placement.state(), PlacementState::Active(_)));
    assert_eq!(placement.intent().identity(), receipt.identity());
    let paths =
        SpaceGenerationPaths::new(fixture.root.path(), &fixture.namespace, receipt.identity())
            .unwrap();
    Case {
        paths,
        placement,
        receipt,
        number,
    }
}

fn custody_bytes(fixture: &Fixture) -> Vec<u8> {
    fs::read(fixture.namespace.root().join("fixture-generation-custody")).unwrap()
}

#[test]
fn first_command_completes_two_independent_siblings_with_the_same_request_id() {
    let (fixture, mut owners) = Fixture::new();
    let id = [77; 16];
    let a_outcome = first(&fixture, &mut owners, first_request(&fixture, 2, id, 200)).unwrap();
    let a = published_case(&fixture, &owners, 2, a_outcome);
    let a_before = tree(a.paths.root());
    let b_outcome = first(&fixture, &mut owners, first_request(&fixture, 4, id, 400)).unwrap();
    let b = published_case(&fixture, &owners, 4, b_outcome);
    assert_eq!(a.receipt.request_id(), id);
    assert_eq!(b.receipt.request_id(), id);
    assert_ne!(a.receipt.identity().space(), b.receipt.identity().space());
    assert_ne!(
        a.receipt.identity().generation(),
        b.receipt.identity().generation()
    );
    assert_eq!(tree(a.paths.root()), a_before);
    drop(owners);
    let reopened = fixture.reopen();
    fixture.assert_active(&reopened, &a);
    fixture.assert_active(&reopened, &b);
    assert!(!a.paths.staged_root().exists());
    assert!(!b.paths.staged_root().exists());
    let (pending, _) = fixture
        .repo(&reopened)
        .pending_page(None, NonZeroUsize::new(4).unwrap())
        .unwrap()
        .into_parts();
    assert!(pending.is_empty());
}

#[test]
fn same_input_pending_retry_uses_original_timestamp_generation_and_receipt() {
    for prepared_after_rename in [false, true] {
        let (fixture, mut owners, target, sibling) = Fixture::setup_pair();
        let original = target.placement;
        if prepared_after_rename {
            let prepared = fixture.prepare(&mut owners, &target);
            let PlacementState::Prepared(evidence) = prepared.state() else {
                unreachable!()
            };
            drop(publish_space_generation(&target.paths, evidence.file()).unwrap());
        }
        let sibling_before = tree(sibling.paths.root());
        drop(owners);
        let mut reopened = fixture.reopen();
        let custody_before = custody_bytes(&fixture);
        // Retry samples a different time; neither it nor its fresh generation
        // proposal can overwrite the original durable intent.
        let retry = first_request(&fixture, target.number, [target.number; 16], 9999);
        let SpaceProvisionOutcome::Published(receipt) =
            first(&fixture, &mut reopened, retry).unwrap()
        else {
            panic!("complete prior receipt")
        };
        assert_eq!(receipt, target.receipt);
        assert_eq!(
            receipt.created_at_unix_nanos(),
            original.intent().created_at_unix_nanos()
        );
        assert_ne!(receipt.created_at_unix_nanos(), 9999);
        assert_eq!(receipt.identity(), original.intent().identity());
        fixture.assert_active(&reopened, &target);
        fixture.assert_active(&reopened, &sibling);
        assert_eq!(tree(sibling.paths.root()), sibling_before);
        assert_eq!(custody_bytes(&fixture), custody_before); // no retry mint
        assert_eq!(
            fs::read_dir(target.paths.staged_root().parent().unwrap())
                .unwrap()
                .count(),
            0
        );
        assert_eq!(
            fs::read_dir(target.paths.root().parent().unwrap())
                .unwrap()
                .count(),
            1
        );
    }
}

#[test]
fn incomplete_prior_reservation_never_gains_new_stage_or_mint_authority_on_retry() {
    for boundary in 0..3 {
        let (fixture, mut owners) = Fixture::new();
        let sibling_outcome = first(
            &fixture,
            &mut owners,
            first_request(&fixture, 4, [77; 16], 400),
        )
        .unwrap();
        let sibling = published_case(&fixture, &owners, 4, sibling_outcome);
        let identity = SpaceIdentity::new(
            fixture.namespace.uuid(),
            SpaceId(Uuid::from_bytes([2; 16])),
            Uuid::from_bytes([3; 16]),
        )
        .unwrap();
        let paths =
            SpaceGenerationPaths::new(fixture.root.path(), &fixture.namespace, identity).unwrap();
        let request = first_request(&fixture, 2, [2; 16], 200);
        let ReservePlacement::Reserved(reserved) = fixture
            .repo(&owners)
            .reserve(request.reservation(identity).unwrap())
            .unwrap()
        else {
            unreachable!()
        };
        let mut pending = reserved;
        if boundary != 0 {
            let stage = NewSpaceStage::create(&paths).unwrap();
            let snapshot = GenerationRootKeys::new(identity, &mut owners.custody, &fixture.ring)
                .unwrap()
                .mint_root()
                .unwrap();
            let (stage, records) = stage.into_parts().unwrap();
            if boundary == 2 {
                let file = records.file_identity();
                let evidence = RecordsEvidence::new(*snapshot.binding().as_bytes(), file).unwrap();
                pending = fixture
                    .repo(&owners)
                    .attest_initializing(reserved.intent(), evidence)
                    .unwrap();
            }
            drop(records);
            drop(stage);
        }
        let before = (tree(paths.staged_root()), tree(paths.root()));
        let sibling_before = tree(sibling.paths.root());
        drop(owners);
        let mut reopened = fixture.reopen();
        let control_before = fs::read(fixture.namespace.metadata_db()).unwrap();
        let custody_before = custody_bytes(&fixture);
        let result = first(
            &fixture,
            &mut reopened,
            first_request(&fixture, 2, [2; 16], 9999),
        );
        if boundary == 2 {
            assert!(matches!(
                result,
                Err(SpacePublicationError::Generation(
                    GenerationIoError::EmptyRecords
                ))
            ));
        } else {
            assert!(matches!(
                result,
                Err(SpacePublicationError::InitializationNotAttested)
            ));
        }
        assert_eq!((tree(paths.staged_root()), tree(paths.root())), before);
        assert_eq!(custody_bytes(&fixture), custody_before);
        assert_eq!(
            fs::read(fixture.namespace.metadata_db()).unwrap(),
            control_before
        );
        assert_eq!(
            fixture.repo(&reopened).lookup(identity.space()).unwrap(),
            Some(pending)
        );
        assert_eq!(tree(sibling.paths.root()), sibling_before);
        fixture.assert_active(&reopened, &sibling);
    }
}

#[test]
fn occupied_pending_changed_input_and_foreign_namespace_leave_all_state_unchanged() {
    let (fixture, mut owners, target, sibling) = Fixture::setup_pair();
    let before = artifacts(&target);
    let sibling_before = tree(sibling.paths.root());
    let control_before = fs::read(fixture.namespace.metadata_db()).unwrap();
    let custody_before = custody_bytes(&fixture);
    let other = first(
        &fixture,
        &mut owners,
        first_request(&fixture, 2, [99; 16], 9999),
    )
    .unwrap();
    assert!(matches!(other,SpaceProvisionOutcome::Pending(existing) if existing==target.placement));
    let changed = StagedSpaceRegistration::new(
        fixture.namespace.uuid(),
        target.paths.identity().space(),
        [2; 16],
        9999,
        "space-2".into(),
        Some(vec![9; 32]),
    )
    .unwrap();
    assert!(matches!(
        first(&fixture, &mut owners, changed),
        Err(SpacePublicationError::Placement(
            brain_metadata::PlacementError::RequestConflict
        ))
    ));
    let foreign = StagedSpaceRegistration::new(
        brain_storage::NamespaceUuid::from_bytes([99; 16]),
        target.paths.identity().space(),
        [2; 16],
        9999,
        "space-2".into(),
        Some(vec![2; 32]),
    )
    .unwrap();
    assert!(matches!(
        first(&fixture, &mut owners, foreign),
        Err(SpacePublicationError::RequestNamespaceMismatch)
    ));
    assert_eq!(artifacts(&target), before);
    assert_eq!(tree(sibling.paths.root()), sibling_before);
    assert_eq!(custody_bytes(&fixture), custody_before);
    assert_eq!(
        fs::read(fixture.namespace.metadata_db()).unwrap(),
        control_before
    );
    fixture.assert_pending(&owners, &target, target.placement);
    fixture.assert_active(&owners, &sibling);
}

#[test]
fn active_dispositions_carry_immutable_original_control_data_without_receipt_or_mutation() {
    let (fixture, mut owners, target, sibling) = Fixture::setup_pair();
    fixture.complete(&mut owners, &target).unwrap();
    let active = fixture.assert_active(&owners, &target);
    let before = artifacts(&target);
    let sibling_before = tree(sibling.paths.root());
    let control_before = fs::read(fixture.namespace.metadata_db()).unwrap();
    let custody_before = custody_bytes(&fixture);
    let SpaceProvisionOutcome::Active(original) = first(
        &fixture,
        &mut owners,
        first_request(&fixture, 2, [2; 16], 9999),
    )
    .unwrap() else {
        panic!("Active original request")
    };
    assert_eq!(original.placement(), active);
    assert_eq!(
        original.request(),
        brain_metadata::ActiveSpaceRequest::ReplayedRequest
    );
    assert_eq!(original.placement().intent().created_at_unix_nanos(), 200);
    let new_request = StagedSpaceRegistration::new(
        fixture.namespace.uuid(),
        target.paths.identity().space(),
        [99; 16],
        9999,
        "different label".into(),
        None,
    )
    .unwrap();
    let SpaceProvisionOutcome::Active(existing) =
        first(&fixture, &mut owners, new_request).unwrap()
    else {
        panic!("Active existing space")
    };
    assert_eq!(existing.placement(), active);
    assert_eq!(
        existing.request(),
        brain_metadata::ActiveSpaceRequest::ExistingSpace
    );
    let changed = StagedSpaceRegistration::new(
        fixture.namespace.uuid(),
        target.paths.identity().space(),
        [2; 16],
        9999,
        "space-2".into(),
        None,
    )
    .unwrap();
    assert!(matches!(
        first(&fixture, &mut owners, changed),
        Err(SpacePublicationError::Placement(
            brain_metadata::PlacementError::RequestConflict
        ))
    ));
    assert_eq!(artifacts(&target), before);
    assert_eq!(tree(sibling.paths.root()), sibling_before);
    assert_eq!(custody_bytes(&fixture), custody_before);
    assert_eq!(
        fs::read(fixture.namespace.metadata_db()).unwrap(),
        control_before
    );
    fixture.assert_active(&owners, &target);
    fixture.assert_active(&owners, &sibling);
}

#[test]
fn winning_stage_creation_fault_precedes_mint_and_retains_the_new_reservation() {
    let (fixture, mut owners) = Fixture::new();
    let outcome = first(
        &fixture,
        &mut owners,
        first_request(&fixture, 4, [77; 16], 400),
    )
    .unwrap();
    let sibling = published_case(&fixture, &owners, 4, outcome);
    let sibling_before = tree(sibling.paths.root());
    let target_space = SpaceId(Uuid::from_bytes([2; 16]));
    let occupied = fixture
        .namespace
        .root()
        .join("spaces")
        .join(target_space.0.to_string());
    fs::write(&occupied, b"owned fixture blocks target space directory").unwrap();
    let custody_before = custody_bytes(&fixture);
    assert!(matches!(
        first(
            &fixture,
            &mut owners,
            first_request(&fixture, 2, [2; 16], 200)
        ),
        Err(SpacePublicationError::Generation(
            GenerationIoError::UnsafeMember
        ))
    ));
    let reserved = fixture.repo(&owners).lookup(target_space).unwrap().unwrap();
    assert!(matches!(reserved.state(), PlacementState::Reserved));
    let state = GenerationRootKeys::new(
        reserved.intent().identity(),
        &mut owners.custody,
        &fixture.ring,
    )
    .unwrap()
    .lookup_existing()
    .unwrap();
    assert!(matches!(state, GenerationKeyState::Absent));
    assert_eq!(custody_bytes(&fixture), custody_before);
    assert_eq!(
        fs::read(&occupied).unwrap(),
        b"owned fixture blocks target space directory"
    );
    assert_eq!(tree(sibling.paths.root()), sibling_before);
    fixture.assert_active(&owners, &sibling);
}

const RECOVERY_CHILD: &str = "BRAIN_TEST_ATTESTED_RECOVERY_CHILD";
const RECOVERY_CHILD_TEST: &str =
    "explicit_recovery_recovers_durable_receipt_from_exited_child_once";

fn run_recovery_child_if_requested() {
    let Some(encoded) = std::env::var_os(RECOVERY_CHILD) else {
        return;
    };
    let input: serde_json::Value = serde_json::from_str(encoded.to_str().unwrap()).unwrap();
    let root = PathBuf::from(input["root"].as_str().unwrap());
    let mode = input["mode"].as_str().unwrap();
    let verifier: Vec<u8> = input["verifier"]
        .as_array()
        .unwrap()
        .iter()
        .map(|value| value.as_u64().unwrap() as u8)
        .collect();
    let verifier = brain_crypto::LogVerifier::from_bytes(&verifier).unwrap();
    let catalog = NamespaceCatalog::reconcile(&root, &[(LOCAL, "fixture".into())]).unwrap();
    let namespace = catalog.lookup(NamespaceId::from(LOCAL)).unwrap();
    let control = MetadataDb::open(namespace.metadata_db()).unwrap();
    let repo = SpacePlacements::new(control.db(), namespace.uuid(), pending_limit()).unwrap();
    let reserved = repo
        .lookup(SpaceId(Uuid::from_bytes([2; 16])))
        .unwrap()
        .unwrap();
    assert!(matches!(reserved.state(), PlacementState::Reserved));
    let paths = SpaceGenerationPaths::new(&root, &namespace, reserved.intent().identity()).unwrap();
    let stage = NewSpaceStage::create(&paths).unwrap();
    let (stage, records) = stage.into_parts().unwrap();
    let ring = KeyRing::new(1, &[7u8; brain_crypto::KEK_LEN]).unwrap();
    let mut custody = GenerationKeystore::open_existing(
        &namespace.root().join("fixture-generation-custody"),
        Arc::new(MemoryReplica::new()),
        verifier,
    )
    .unwrap();
    let snapshot = GenerationRootKeys::new(paths.identity(), &mut custody, &ring)
        .unwrap()
        .mint_root()
        .unwrap();
    let file = records.file_identity();
    let evidence = RecordsEvidence::new(*snapshot.binding().as_bytes(), file).unwrap();
    let initializing = repo
        .attest_initializing(reserved.intent(), evidence)
        .unwrap();
    if mode == "no_receipt" {
        let records_db =
            MetadataDb::create_staged_space_records(&paths, records, snapshot, cache()).unwrap();
        drop(control);
        drop(custody);
        assert_eq!(records_db.path(), paths.staged_records());
        // Deliberately skip the data engine's clean Drop, but not control Drop.
        std::process::exit(43);
    }
    let request = StagedSpaceRegistration::new(
        paths.identity().namespace(),
        paths.identity().space(),
        [2; 16],
        200,
        "space-2".into(),
        Some(vec![2; 32]),
    )
    .unwrap();
    let receipt = request
        .initialize(
            StagedGeneration::new(&paths, records, snapshot, initializing).unwrap(),
            NamespaceId::from(LOCAL),
            &catalog,
            cache(),
            &repo,
        )
        .unwrap();
    assert_eq!(receipt.request_id(), [2; 16]);
    drop(control);
    drop(custody);
    // The actual admitted initializer committed/closed. Reopen only this owned
    // data inode and commit its same recipe (or controlled corruption), then
    // exit with this writer held to exercise redb's real dirty-file boundary.
    let db = Database::builder()
        .set_cache_size(cache().get())
        .open(paths.staged_records())
        .unwrap();
    let txn = db.begin_write().unwrap();
    {
        let mut table = txn.open_table(RECEIPTS).unwrap();
        if mode == "bad_receipt" {
            table.insert(&[2; 16], b"malformed".as_slice()).unwrap();
        } else {
            let bytes = table.get(&[2; 16]).unwrap().unwrap().value().to_vec();
            receipt.require_exact(&bytes).unwrap();
            table.insert(&[2; 16], bytes.as_slice()).unwrap();
        }
    }
    txn.commit().unwrap();
    assert_eq!(stage.identity(), paths.identity());
    std::process::exit(if mode == "bad_receipt" { 44 } else { 42 });
}

fn spawn_recovery_child(fixture: &Fixture, mode: &str) {
    let input = serde_json::json!({"root":fixture.root.path(),"mode":mode,"verifier":fixture.signer.verifier().as_bytes()});
    let child = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", RECOVERY_CHILD_TEST])
        .env(RECOVERY_CHILD, input.to_string())
        .status()
        .unwrap();
    assert_eq!(
        child.code(),
        Some(match mode {
            "no_receipt" => 43,
            "bad_receipt" => 44,
            _ => 42,
        })
    );
    // Prove the fixture did not leave control needing repair before its normal
    // MetadataDb test opener is used to reconstruct the supplied control owner.
    drop(
        Database::builder()
            .set_cache_size(cache().get())
            .open_read_only(fixture.namespace.metadata_db())
            .unwrap(),
    );
}

fn reserve_for_recovery(
    fixture: &Fixture,
    owners: &Owners,
) -> (SpaceGenerationPaths, SpacePlacement) {
    let identity = SpaceIdentity::new(
        fixture.namespace.uuid(),
        SpaceId(Uuid::from_bytes([2; 16])),
        Uuid::from_bytes([3; 16]),
    )
    .unwrap();
    let paths =
        SpaceGenerationPaths::new(fixture.root.path(), &fixture.namespace, identity).unwrap();
    let request = first_request(fixture, 2, [2; 16], 200);
    let ReservePlacement::Reserved(reserved) = fixture
        .repo(owners)
        .reserve(request.reservation(identity).unwrap())
        .unwrap()
    else {
        unreachable!()
    };
    (paths, reserved)
}

fn recover(
    fixture: &Fixture,
    owners: &mut Owners,
    intent: CreatePlacement,
) -> Result<SpaceCreateReceipt, SpacePublicationError> {
    SpacePublicationContinuation::new(
        &owners.control,
        &fixture.catalog,
        NamespaceId::from(LOCAL),
        &mut owners.custody,
        &fixture.ring,
        cache(),
        pending_limit(),
    )?
    .recover_attested_stage(intent)
}

fn assert_normal_refuses_dirty(
    fixture: &Fixture,
    owners: &mut Owners,
    paths: &SpaceGenerationPaths,
    intent: CreatePlacement,
) {
    let before = fs::read(paths.staged_records()).unwrap();
    let control_before = fs::read(fixture.namespace.metadata_db()).unwrap();
    let mut normal = SpacePublicationContinuation::new(
        &owners.control,
        &fixture.catalog,
        NamespaceId::from(LOCAL),
        &mut owners.custody,
        &fixture.ring,
        cache(),
        pending_limit(),
    )
    .unwrap();
    assert!(matches!(
        normal.complete_pending(intent),
        Err(SpacePublicationError::Registration(
            SpaceRegistrationError::Records(brain_metadata::SpaceRecordsError::RepairRequired)
        ))
    ));
    drop(normal);
    assert_eq!(fs::read(paths.staged_records()).unwrap(), before);
    assert_eq!(
        fs::read(fixture.namespace.metadata_db()).unwrap(),
        control_before
    );
}

fn setup_recovery(mode: &str) -> (Fixture, Owners, SpaceGenerationPaths, SpacePlacement, Case) {
    let (fixture, mut owners) = Fixture::new();
    let sibling_outcome = first(
        &fixture,
        &mut owners,
        first_request(&fixture, 4, [77; 16], 400),
    )
    .unwrap();
    let sibling = published_case(&fixture, &owners, 4, sibling_outcome);
    let (paths, reserved) = reserve_for_recovery(&fixture, &owners);
    drop(owners);
    spawn_recovery_child(&fixture, mode);
    let owners = fixture.reopen();
    let initializing = fixture
        .repo(&owners)
        .lookup(paths.identity().space())
        .unwrap()
        .unwrap();
    assert_eq!(initializing.intent(), reserved.intent());
    assert!(matches!(
        initializing.state(),
        PlacementState::Initializing(_)
    ));
    (fixture, owners, paths, initializing, sibling)
}

#[test]
fn explicit_recovery_recovers_durable_receipt_from_exited_child_once() {
    run_recovery_child_if_requested();
    let (fixture, mut owners, paths, initializing, sibling) = setup_recovery("receipt");
    let sibling_before = tree(sibling.paths.root());
    let PlacementState::Initializing(evidence) = initializing.state() else {
        unreachable!()
    };
    assert_normal_refuses_dirty(&fixture, &mut owners, &paths, initializing.intent());
    let receipt = recover(&fixture, &mut owners, initializing.intent()).unwrap();
    assert_eq!(receipt.identity(), initializing.intent().identity());
    assert_eq!(receipt.request_id(), initializing.intent().request_id());
    assert_eq!(
        receipt.request_digest(),
        initializing.intent().request_digest()
    );
    assert_eq!(receipt.created_at_unix_nanos(), 200);
    let case = Case {
        paths: paths.clone(),
        placement: initializing,
        receipt,
        number: 2,
    };
    let active = fixture.assert_active(&owners, &case);
    assert_eq!(active.state(), PlacementState::Active(evidence));
    assert_eq!(tree(sibling.paths.root()), sibling_before);
    fixture.assert_active(&owners, &sibling);
    let final_before = tree(paths.root());
    let custody_before = custody_bytes(&fixture);
    drop(owners);
    let mut reopened = fixture.reopen();
    let control_before = fs::read(fixture.namespace.metadata_db()).unwrap();
    assert!(matches!(
        recover(&fixture, &mut reopened, initializing.intent()),
        Err(SpacePublicationError::RecoveryRequiresInitializing)
    ));
    assert_eq!(tree(paths.root()), final_before);
    assert_eq!(custody_bytes(&fixture), custody_before);
    assert_eq!(
        fs::read(fixture.namespace.metadata_db()).unwrap(),
        control_before
    );
    fixture.assert_active(&reopened, &case);
    assert_eq!(tree(sibling.paths.root()), sibling_before);
}

#[test]
fn repaired_missing_or_faulted_own_receipt_never_publishes_and_cleanup_finishes() {
    for mode in ["no_receipt", "bad_receipt"] {
        let (fixture, mut owners, paths, initializing, sibling) = setup_recovery(mode);
        let sibling_before = tree(sibling.paths.root());
        let control_before = fs::read(fixture.namespace.metadata_db()).unwrap();
        assert_normal_refuses_dirty(&fixture, &mut owners, &paths, initializing.intent());
        let result = recover(&fixture, &mut owners, initializing.intent());
        if mode == "no_receipt" {
            assert!(matches!(
                result,
                Err(SpacePublicationError::Registration(
                    SpaceRegistrationError::MissingResult
                ))
            ));
        } else {
            assert!(matches!(
                result,
                Err(SpacePublicationError::Registration(
                    SpaceRegistrationError::ReceiptFormat
                ))
            ));
        }
        assert_eq!(
            fixture
                .repo(&owners)
                .lookup(paths.identity().space())
                .unwrap(),
            Some(initializing)
        );
        assert!(!paths.root().exists());
        assert_eq!(
            fs::read(fixture.namespace.metadata_db()).unwrap(),
            control_before
        );
        // Even on invalid own content, the repairing DB has closed and synced:
        // a read-only opener succeeds and subsequent classification is clean.
        drop(
            Database::builder()
                .set_cache_size(cache().get())
                .open_read_only(paths.staged_records())
                .unwrap(),
        );
        let repaired = fs::read(paths.staged_records()).unwrap();
        let result = recover(&fixture, &mut owners, initializing.intent());
        if mode == "no_receipt" {
            assert!(matches!(
                result,
                Err(SpacePublicationError::Registration(
                    SpaceRegistrationError::MissingResult
                ))
            ));
        } else {
            assert!(matches!(
                result,
                Err(SpacePublicationError::Registration(
                    SpaceRegistrationError::ReceiptFormat
                ))
            ));
        }
        assert_eq!(fs::read(paths.staged_records()).unwrap(), repaired);
        assert_eq!(
            fs::read(fixture.namespace.metadata_db()).unwrap(),
            control_before
        );
        assert_eq!(tree(sibling.paths.root()), sibling_before);
        fixture.assert_active(&owners, &sibling);
    }
}

#[test]
fn explicit_recovery_rejects_stale_missing_foreign_inode_and_binding_before_repair() {
    for fault in 0..5 {
        let (fixture, mut owners, paths, initializing, sibling) = setup_recovery("receipt");
        let PlacementState::Initializing(evidence) = initializing.state() else {
            unreachable!()
        };
        let retained = fixture.root.path().join("retained-dirty-stage");
        let mut expected = initializing.intent();
        match fault {
            0 => {
                expected = CreatePlacement::new(
                    expected.identity(),
                    [99; 16],
                    expected.request_digest(),
                    expected.created_at_unix_nanos(),
                );
            }
            1 => {
                let mut binding = evidence.key_binding();
                binding[0] ^= 1;
                if binding == [0; 16] {
                    binding[1] = 1;
                }
                let bad = RecordsEvidence::new(binding, evidence.file()).unwrap();
                overwrite_initializing_evidence(&fixture, &owners, &paths, bad);
            }
            2 => {
                fs::rename(paths.staged_root(), &retained).unwrap();
            }
            3 => {
                fs::rename(paths.staged_records(), &retained).unwrap();
                fs::copy(sibling.paths.records(), paths.staged_records()).unwrap();
            }
            _ => {
                let mut key = [0u8; 32];
                key[..16].copy_from_slice(paths.identity().namespace().as_bytes());
                key[16..].copy_from_slice(paths.identity().space().0.as_bytes());
                let placements: TableDefinition<&[u8; 32], &[u8]> =
                    TableDefinition::new("space_placements");
                let pending: TableDefinition<&[u8; 32], &[u8; 16]> =
                    TableDefinition::new("space_pending");
                let txn = owners.control.write_txn().unwrap();
                txn.open_table(placements).unwrap().remove(&key).unwrap();
                txn.open_table(pending).unwrap().remove(&key).unwrap();
                txn.commit().unwrap();
            }
        }
        let artifacts_before = (tree(paths.staged_root()), tree(paths.root()));
        let sibling_before = tree(sibling.paths.root());
        let retained_file = if retained.is_file() {
            Some(fs::read(&retained).unwrap())
        } else {
            None
        };
        let retained_tree = if retained.is_dir() {
            tree(&retained)
        } else {
            None
        };
        let control_before = fs::read(fixture.namespace.metadata_db()).unwrap();
        let result = recover(&fixture, &mut owners, expected);
        match fault {
            0 | 4 => assert!(matches!(result, Err(SpacePublicationError::StalePlacement))),
            1 => assert!(matches!(result, Err(SpacePublicationError::Custody(_)))),
            2 => assert!(matches!(
                result,
                Err(SpacePublicationError::Generation(
                    GenerationIoError::Missing
                ))
            )),
            // A sibling's records file in the staged slot is refused when its
            // owner record is read, before the file evidence is compared.
            _ => assert!(
                matches!(
                    result,
                    Err(SpacePublicationError::Registration(
                        SpaceRegistrationError::Records(SpaceRecordsError::OwnerRecordMismatch)
                    ))
                ),
                "{result:?}"
            ),
        }
        assert_eq!(
            (tree(paths.staged_root()), tree(paths.root())),
            artifacts_before
        );
        if let Some(bytes) = retained_file {
            assert_eq!(fs::read(&retained).unwrap(), bytes);
        }
        if retained_tree.is_some() {
            assert_eq!(tree(&retained), retained_tree);
        }
        assert_eq!(
            fs::read(fixture.namespace.metadata_db()).unwrap(),
            control_before
        );
        assert!(!paths.root().exists());
        assert_eq!(tree(sibling.paths.root()), sibling_before);
        fixture.assert_active(&owners, &sibling);
    }
}
