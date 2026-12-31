#![cfg(target_os = "linux")]

use std::cell::Cell;
use std::fs;
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, Weak};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

use brain_core::nodes::{CreatedAt, SourceContext, SourceContextParts};
use brain_core::time::TimePrecision;
use brain_core::{
    EdgeKind, EdgeKindRef, EdgeOrigin, EntityId, MemoryId, MemoryKind, NamespaceId, NodeRef,
    RequestId, SessionId, SpaceId, TrustTier, MAX_SLOT_INDEX,
};
use brain_crypto::{
    generate_kek, GenerationKeystore, KeyRing, Keystore, KeystoreError, LogSigner, MemoryReplica,
};
use brain_index::RankedItemId;
use brain_metadata::{
    select_active_space,
    tables::memory::{flags as memory_flags, MemoryMetadata, MemoryVersion, MEMORIES_TABLE},
    tables::slot_version::{retire_slot, SlotVersionError, SLOT_VERSIONS_TABLE},
    tables::space::{space_key, SpaceActivity, SpaceMetadata, SPACES_TABLE},
    ActiveSpaceProvision, ActiveSpaceSelectionError, GenerationKeyError, GenerationKeyScope,
    GenerationKeySnapshot, GenerationKeyState, GenerationRootKeys, InMemoryEntityKeys,
    MemoryPayloadError, MetadataDb, PublishedSpaceRecords, RecordStamp, RecordsEvidence,
    ReservePlacement, RowScope, SelectedActiveSpace, SpacePlacement, SpacePlacements,
    SpaceProvisionOutcome, SpacePublicationContinuation, SpaceRecordsError, SpaceRegistrationError,
    StagedGeneration, StagedSpaceRegistration, SubjectDataKeys, SubjectId, VersionRead,
    VersionWriter,
};
use brain_ops::clock::TxnClock;
use brain_ops::forget::handle_forget;
use brain_ops::test_support::{
    keyed_ops_context_for_tests, lexical_dirs_for_tests, run_in_glommio, tantivy_for_tests,
};
use brain_ops::txn::TxnAuthority;
use brain_ops::{OpError, TxnId, TxnStore};
use brain_planner::executor::{
    ExactRecallInputs, ExactRecallMetrics, ExactRecallOutput, ExecutionContext,
    ProcessLexicalAnalyzer, QueryDeadline, QueryExecutionError, QueryInterrupted,
    ResidentMemoryLifecycle, ResidentSpaceRecords, ResidentSpaceRecordsError, ResidentSpaceUse,
    SpaceAccessError, SpaceStoreAdmission, SpaceStoreAdmissionClass, SpaceStoreBudget,
    SpaceStoreBudgetError, SpaceStoreCapacity, SpaceStoreCharge,
};
use brain_planner::query::{
    AccessStrategy, AnnTopK, BoundQuery, ClaimCell, ClaimLookup, Estimate, ExactRecallPlan, Filter,
    Fuse, GraphExpand, Hydrate, LexicalTopK, Limit, LogicalPlan, OperatorBudget, PhysicalPlan,
    QueryBudget, QueryBudgetError, QueryScope, RowPredicateSummary, UnaryOperator,
};
use brain_planner::retrieval::router::Retriever;
use brain_protocol::envelope::request::{ForgetMode, ForgetRequest};
use brain_protocol::ops::memory::{
    RecallTraceLane, RecallTraceLaneBudget, RecallTraceStop, RecallTraceWork, TraceReadBackend,
};
use brain_storage::recovery::MetadataSinkError;
use brain_storage::wal::{
    payload::{
        EncodePayload, LinkPayload, SpaceEncodePayload, SpaceTransactionOperation,
        SpaceTransactionPayload,
    },
    Lsn,
};
use brain_storage::{
    publish_space_generation, GenerationIoError, NamespaceCatalog, NewSpaceStage,
    SpaceGenerationPaths, SpaceIdentity,
};
use redb::{ReadableTable, TableDefinition};
use tempfile::TempDir;
use uuid::Uuid;

use brain_metadata::entity::keys::KeystoreEntityKeys;
use brain_metadata::memory_frames::{append_memory_frame_at, read_generation_memory_frame};
use brain_metadata::tables::memory_payload::{put_text_keyed, MemoryKeying};

const LOCAL_NAMESPACE: u32 = 7;
const GRAPH_DEPTH: usize = 1;
const GRAPH_FANOUT: usize = 200;
const CACHE: usize = 1024 * 1024;
/// Page cache of a fixture's seeding transaction. redb holds dirty pages in
/// half its cache, so every page a seeding transaction writes stays in memory
/// until it commits.
const SEED_CACHE: usize = 256 * 1024 * 1024;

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
    fn custody(&self) -> GenerationKeystore<Arc<MemoryReplica>> {
        GenerationKeystore::open_existing(
            &self.root.path().join("fixture-custody"),
            Arc::clone(&self.replica),
            self.signer.verifier(),
        )
        .unwrap()
    }

    fn select(
        &self,
        custody: &mut GenerationKeystore<Arc<MemoryReplica>>,
        space: SpaceId,
    ) -> Result<SelectedActiveSpace, ActiveSpaceSelectionError> {
        select_active_space(
            &self.control,
            &self.catalog,
            NamespaceId::from(LOCAL_NAMESPACE),
            space,
            custody,
            &self.ring,
            NonZeroU64::new(4).unwrap(),
        )
    }

    /// The fixture's lexical retriever: its spaces are addressed through the
    /// fixture's own catalog, and no generation of them has a lexical index.
    fn lexical_retriever(&self) -> Arc<dyn brain_index::LexicalRetriever> {
        tantivy_for_tests(lexical_dirs_for_tests(
            Arc::clone(&self.catalog),
            std::iter::empty(),
        ))
    }

    fn selection_bytes(&self, sibling: &Published) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        (
            fs::read(self.control.path()).unwrap(),
            fs::read(sibling.paths.records()).unwrap(),
            fs::read(self.root.path().join("fixture-custody")).unwrap(),
        )
    }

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

    fn publish_fresh(&self, number: u8) -> Published {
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
        let evidence = RecordsEvidence::new(*snapshot.binding().as_bytes(), file).unwrap();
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
        let expected = SpaceMetadata::new(
            u64::from(number),
            format!("fixture-{number}"),
            Some(vec![number; 17]),
        );
        Published {
            paths,
            active,
            expected,
        }
    }

    fn publish(&self, number: u8) -> Published {
        let mut published = self.publish_fresh(number);
        let identity = published.paths.identity();
        // Real serving changes after the original registration and publication.
        let db = self.pin(&published).open_clean(cache()).unwrap();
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
        published.expected = expected;
        published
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
            &self.control,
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
                TableDefinition::new("__space_create_receipts");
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
                    bytes[48..64].copy_from_slice(&[99; 16]);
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
            TableDefinition::new("space_placements");
        let identity = published.paths.identity();
        let mut key = [0; 32];
        key[..16].copy_from_slice(identity.namespace().as_bytes());
        key[16..].copy_from_slice(identity.space().0.as_bytes());
        let txn = self.control.write_txn().unwrap();
        {
            let mut table = txn.open_table(placements).unwrap();
            let mut bytes = table.get(&key).unwrap().unwrap().value().to_vec();
            assert_eq!(bytes[0], 3);
            match fault {
                0 => bytes[1..17].copy_from_slice(&[99; 16]),
                1 => bytes[73..89].copy_from_slice(&[99; 16]),
                2 => bytes[97..105].copy_from_slice(&u64::MAX.to_be_bytes()),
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

fn seed_cache() -> NonZeroUsize {
    NonZeroUsize::new(SEED_CACHE).unwrap()
}

fn resident_memory_row(published: &Published, id: MemoryId, marker: u8) -> MemoryMetadata {
    MemoryMetadata::new_active(
        id,
        NamespaceId::from(LOCAL_NAMESPACE),
        published.paths.identity().space(),
        SessionId::NONE,
        id.slot(),
        id.version(),
        None,
        TrustTier::Observed,
        MemoryKind::Episodic,
        [marker; 16],
        0.5,
        u32::from(marker),
        1000 + u64::from(marker),
    )
}

fn next_fixture_record(db: &MetadataDb, scope: RowScope) -> RecordStamp {
    let txn = db.read_txn().unwrap();
    let read = VersionRead::open(&txn, scope, None).unwrap();
    read.record().map_or(RecordStamp::new(0, 0, 0), |current| {
        let (lsn, ordinal) = current.wal_order();
        RecordStamp::new(current.recorded_at(), lsn, ordinal + 1)
    })
}

fn populate_resident_memories(
    fixture: &Fixture,
    published: &Published,
    rows: &[(MemoryId, MemoryMetadata)],
) {
    let db = fixture.pin(published).open_clean(cache()).unwrap();
    let scope = RowScope::new(
        NamespaceId::from(LOCAL_NAMESPACE),
        published.paths.identity().space(),
    );
    let record = next_fixture_record(&db, scope);
    let txn = db.write_txn().unwrap();
    {
        let mut table = txn.open_table(MEMORIES_TABLE).unwrap();
        let mut versions = VersionWriter::open(&txn, scope).unwrap();
        for (id, row) in rows {
            table.insert(id.to_be_bytes(), row).unwrap();
            if *id == row.memory_id()
                && id.namespace() == scope.namespace()
                && scope.owns(row.namespace_id, row.space_id_bytes)
            {
                MemoryVersion::publish(&mut versions, record, row).unwrap();
            }
        }
    }
    txn.commit().unwrap();
    drop(db);
}

#[test]
fn query_context_refuses_foreign_generation() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    let foreign = SpaceIdentity::new(
        identity.namespace(),
        identity.space(),
        Uuid::from_bytes([51; 16]),
    )
    .unwrap();
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();

    assert!(matches!(
        ExecutionContext::new(
            QueryScope::from_authorized(foreign),
            operation,
            QueryDeadline::new(
                Instant::now() + Duration::from_secs(60),
                Arc::new(AtomicBool::new(false)),
            ),
            QueryBudget::new(OperatorBudget::default()),
        ),
        Err(QueryExecutionError::ScopeMismatch)
    ));
}

/// Commit one explicit `References` link from `source` to `target` as a
/// background writer would, at the generation's next LSN, and return that LSN.
fn commit_reference_link(
    published: &Published,
    operation: &ResidentSpaceUse,
    source: MemoryId,
    target: MemoryId,
) -> u64 {
    let identity = published.paths.identity();
    let link = SpaceTransactionOperation::link(
        LinkPayload {
            source: NodeRef::Memory(source),
            target: NodeRef::Memory(target),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::References),
            weight: 0.5,
            origin: EdgeOrigin::Explicit,
            space_id: identity.space(),
            namespace_id: NamespaceId::from(LOCAL_NAMESPACE),
        },
        RequestId::from([81; 16]),
        [82; 32],
        1,
    )
    .unwrap();
    commit_at_next_lsn(published, operation, link)
}

/// Commit a soft forget of `memory` as a background writer would, at the
/// generation's next LSN, and return that LSN.
fn commit_soft_forget(
    published: &Published,
    operation: &ResidentSpaceUse,
    memory: MemoryId,
) -> u64 {
    use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};

    let identity = published.paths.identity();
    let forget = SpaceTransactionOperation::forget(
        ForgetPayload {
            memory_id: memory,
            request_id: RequestId::from([0x84; 16]),
            space_id: identity.space(),
            namespace_id: NamespaceId::from(LOCAL_NAMESPACE),
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        },
        [0x85; 32],
        1,
    )
    .unwrap();
    commit_at_next_lsn(published, operation, forget)
}

fn commit_at_next_lsn(
    published: &Published,
    operation: &ResidentSpaceUse,
    write: SpaceTransactionOperation,
) -> u64 {
    let transaction = SpaceTransactionPayload::new_group(
        published.paths.identity(),
        brain_core::TxnId(Uuid::from_bytes([83; 16])),
        1,
        vec![write],
    )
    .unwrap();
    let write_lsn = operation
        .with_phase_snapshot(std::convert::identity, |snapshot| snapshot.frontier())
        .unwrap()
        .next_lsn()
        .max(1);
    operation
        .commit_transaction(
            published.active,
            Lsn(write_lsn),
            &transaction,
            Some(&recall_keys(None).unwrap()),
        )
        .unwrap();
    write_lsn
}

#[test]
fn query_context_phases_read_the_snapshot_the_first_phase_pinned() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    let source = MemoryId::pack(LOCAL_NAMESPACE, 41, 1);
    let target = MemoryId::pack(LOCAL_NAMESPACE, 42, 1);
    populate_resident_memories(
        &fixture,
        &published,
        &[
            (source, resident_memory_row(&published, source, 1)),
            (target, resident_memory_row(&published, target, 2)),
        ],
    );
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let context = ExecutionContext::new(
        QueryScope::from_authorized(identity),
        operation,
        QueryDeadline::new(
            Instant::now() + Duration::from_secs(60),
            Arc::new(AtomicBool::new(false)),
        ),
        QueryBudget::new(OperatorBudget::default()),
    )
    .unwrap();
    let before = context
        .with_snapshot(|snapshot| Ok(snapshot.frontier()?))
        .unwrap();
    assert_eq!(before.memory_rows(), 2);

    let kind = EdgeKind::References;
    assert!(!operation.memory_edge_exists(source, kind, target).unwrap());
    let write_lsn = commit_reference_link(&published, operation, source, target);
    assert_eq!(write_lsn, before.next_lsn().max(1));
    assert!(operation.memory_edge_exists(source, kind, target).unwrap());

    // A commit between phases is invisible to the query's later phases.
    let pinned = context
        .with_snapshot(|snapshot| Ok((snapshot.frontier()?, snapshot.stats()?.edges())))
        .unwrap();
    assert_eq!(pinned, (before, Some(0)));

    // The next query pins the committed state.
    let next = ExecutionContext::new(
        QueryScope::from_authorized(identity),
        operation,
        QueryDeadline::new(
            Instant::now() + Duration::from_secs(60),
            Arc::new(AtomicBool::new(false)),
        ),
        QueryBudget::new(OperatorBudget::default()),
    )
    .unwrap();
    let after = next
        .with_snapshot(|snapshot| Ok(snapshot.frontier()?))
        .unwrap();
    assert_eq!(after.next_lsn(), write_lsn + 1);
    assert_eq!(after.memory_rows(), before.memory_rows());
}

#[test]
fn resident_memory_allocation_checks_occupancy_in_the_exact_sibling() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let sibling = fixture.publish_fresh(4);
    let occupied = MemoryId::pack(LOCAL_NAMESPACE, MAX_SLOT_INDEX, 7);
    let row = resident_memory_row(&published, occupied, 13);
    populate_resident_memories(&fixture, &published, &[(occupied, row.clone())]);

    let resident = fixture.open(&published);
    let operation_write = resident.try_write(published.paths.identity()).unwrap();
    let operation = operation_write.resident();
    let sibling_resident = fixture.open(&sibling);
    let sibling_operation_write = sibling_resident
        .try_write(sibling.paths.identity())
        .unwrap();
    let sibling_operation = sibling_operation_write.resident();
    assert!(matches!(
        operation.memory_id_for_slot(MAX_SLOT_INDEX),
        Err(ResidentSpaceRecordsError::SlotVersion(SlotVersionError::SlotOccupied {
            namespace: LOCAL_NAMESPACE,
            slot: MAX_SLOT_INDEX,
            occupant,
        })) if occupant == occupied.to_be_bytes()
    ));
    let sibling_candidate = sibling_operation
        .memory_id_for_slot(MAX_SLOT_INDEX)
        .unwrap();
    assert_eq!(
        sibling_candidate,
        MemoryId::pack(LOCAL_NAMESPACE, MAX_SLOT_INDEX, 1)
    );
    assert_eq!(
        operation
            .memory_get(occupied)
            .unwrap()
            .unwrap()
            .embedding_model_fp,
        row.embedding_model_fp
    );
    assert!(sibling_operation
        .memory_get(sibling_candidate)
        .unwrap()
        .is_none());
    for owner in [&operation, &sibling_operation] {
        assert_eq!(owner.encode_receipt(RESIDENT_ENCODE_REQUEST).unwrap(), None);
    }
}

#[test]
fn resident_memory_allocation_checks_width_and_retired_and_invalid_versions() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let retired = 11;
    let invalid_version = 12;
    {
        let db = fixture.pin(&published).open_clean(cache()).unwrap();
        let txn = db.write_txn().unwrap();
        {
            let mut versions = txn.open_table(SLOT_VERSIONS_TABLE).unwrap();
            assert_eq!(retire_slot(&mut versions, retired, 6).unwrap(), 7);
            versions.insert(invalid_version, 0).unwrap();
        }
        txn.commit().unwrap();
    }

    let resident = fixture.open(&published);
    let operation_write = resident.try_write(published.paths.identity()).unwrap();
    let operation = operation_write.resident();
    let first = operation.memory_id_for_slot(0).unwrap();
    let next = operation.memory_id_for_slot(retired).unwrap();
    assert_eq!(first, MemoryId::pack(LOCAL_NAMESPACE, 0, 1));
    assert_eq!(next, MemoryId::pack(LOCAL_NAMESPACE, retired, 7));
    assert_eq!(next.reserved(), 0);
    assert_eq!(operation.memory_id_for_slot(retired).unwrap(), next);
    let oversized = MAX_SLOT_INDEX + 1;
    assert!(matches!(
        operation.memory_id_for_slot(oversized),
        Err(ResidentSpaceRecordsError::SlotOutOfRange { slot }) if slot == oversized
    ));
    assert!(matches!(
        operation.memory_id_for_slot(invalid_version),
        Err(ResidentSpaceRecordsError::ZeroSlotVersion { slot }) if slot == invalid_version
    ));
    assert!(operation.memory_get(first).unwrap().is_none());
    assert!(operation.memory_get(next).unwrap().is_none());
    assert_eq!(
        operation.encode_receipt(RESIDENT_ENCODE_REQUEST).unwrap(),
        None
    );
}

fn generation_payload_keys(
    fixture: &Fixture,
    published: &Published,
    name: &str,
    space_payload: bool,
    subject: Option<SubjectId>,
) -> KeystoreEntityKeys<Arc<MemoryReplica>> {
    let store = Keystore::open(
        &fixture.root.path().join(name),
        Arc::new(MemoryReplica::new()),
        fixture.signer.verifier(),
    )
    .unwrap();
    let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
    let keys = KeystoreEntityKeys::for_space(
        store,
        ring,
        RowScope::new(
            NamespaceId::from(LOCAL_NAMESPACE),
            published.paths.identity().space(),
        ),
    );
    keys.mint_space_key().unwrap();
    if space_payload {
        keys.mint_space_payload_key().unwrap();
    }
    if let Some(subject) = subject {
        keys.mint_subject(subject).unwrap();
    }
    keys
}

const RESIDENT_ENCODE_REQUEST: RequestId = RequestId(Uuid::from_bytes([41; 16]));
const RESIDENT_ENCODE_VECTOR: [f32; brain_core::VECTOR_DIM] = [0.25; brain_core::VECTOR_DIM];

fn dated_source_context(nanos: i128) -> SourceContext {
    SourceContext::new(
        SourceContextParts {
            created_at: Some(
                CreatedAt::new(
                    brain_core::time::TimePoint::Instant(nanos),
                    TimePrecision::Nanos,
                    None,
                )
                .unwrap(),
            ),
            creator: None,
            submitter: None,
            audience: Vec::new(),
            source: None,
            attachments: Vec::new(),
            lang: None,
            region: None,
            segments: Vec::new(),
        },
        "",
    )
    .unwrap()
}

fn resident_encode_payload(
    identity: SpaceIdentity,
    memory_id: MemoryId,
    keys: &dyn SubjectDataKeys,
    text: &str,
    request_hash: [u8; 32],
) -> SpaceEncodePayload {
    let space_id = identity.space();
    let namespace_id = memory_id.namespace();
    let scope = brain_metadata::RowScope::new(namespace_id, space_id);
    let sealed = brain_metadata::recovery::memory::seal_encode_payloads(
        Some(keys),
        scope,
        memory_id,
        None,
        text,
        &RESIDENT_ENCODE_VECTOR,
    )
    .unwrap();
    let sealed_source_context = brain_metadata::recovery::memory::seal_encode_source_context(
        Some(keys),
        scope,
        memory_id,
        None,
        Some(&dated_source_context(200)),
    )
    .unwrap();
    SpaceEncodePayload::new(
        identity,
        RESIDENT_ENCODE_REQUEST,
        EncodePayload {
            sealed_source_context,
            memory_id,
            request_id: RequestId::from([42; 16]),
            space_id,
            namespace_id,
            session_id: SessionId(2),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [6; 16],
            sealed_text: sealed.sealed_text,
            text_len: sealed.text_len,
            sealed_vector: sealed.sealed_vector,
            vector_dims: sealed.vector_dims,
            edges: Vec::new(),
            request_hash,
            response_payload: Vec::new(),
            content_hash: None,
            created_at_unix_nanos: 300,
            subject: None,
            tier: TrustTier::Observed as u8,
        },
    )
    .unwrap()
}

#[test]
fn resident_encode_commits_exact_row_and_reopens_original_receipt() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let sibling = fixture.publish_fresh(4);
    let identity = published.paths.identity();
    let sibling_identity = sibling.paths.identity();
    let memory = MemoryId::pack(LOCAL_NAMESPACE, 0, 1);
    let keys = generation_payload_keys(&fixture, &published, "source-payload", true, None);
    let sibling_keys = generation_payload_keys(&fixture, &sibling, "sibling-payload", true, None);
    let payload = resident_encode_payload(identity, memory, &keys, "original café", [20; 32]);
    let sibling_payload =
        resident_encode_payload(sibling_identity, memory, &sibling_keys, "sibling", [21; 32]);

    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    assert_eq!(
        operation.encode_receipt(RESIDENT_ENCODE_REQUEST).unwrap(),
        None
    );
    let receipt = operation
        .commit_encode(published.active, Lsn(11), &payload, &keys)
        .unwrap();
    assert_eq!(receipt.identity(), identity);
    assert_eq!(receipt.namespace(), memory.namespace());
    assert_eq!(receipt.memory_id(), memory);
    assert_eq!(receipt.request_id(), RESIDENT_ENCODE_REQUEST);
    assert_eq!(receipt.request_digest(), &[20; 32]);
    assert_eq!(receipt.ingested_at(), 300);
    assert_eq!(receipt.lsn(), Lsn(11));
    assert_eq!(
        operation.encode_receipt(RESIDENT_ENCODE_REQUEST).unwrap(),
        Some(receipt)
    );
    let (row, text, vector) = operation
        .memory_content_get(memory, &keys)
        .unwrap()
        .unwrap();
    assert_eq!(row.encoded_at_lsn, 11);
    assert_eq!(text.as_deref(), Some("original café"));
    assert_eq!(vector, Some(RESIDENT_ENCODE_VECTOR));

    let sibling_resident = fixture.open(&sibling);
    let sibling_operation_write = sibling_resident.try_write(sibling_identity).unwrap();
    let sibling_operation = sibling_operation_write.resident();
    assert_eq!(
        sibling_operation
            .encode_receipt(RESIDENT_ENCODE_REQUEST)
            .unwrap(),
        None
    );
    assert!(sibling_operation.memory_get(memory).unwrap().is_none());
    let sibling_receipt = sibling_operation
        .commit_encode(sibling.active, Lsn(12), &sibling_payload, &sibling_keys)
        .unwrap();
    assert_ne!(sibling_receipt, receipt);
    assert_eq!(
        operation.encode_receipt(RESIDENT_ENCODE_REQUEST).unwrap(),
        Some(receipt)
    );

    drop(operation_write);
    assert!(resident.begin_close().try_close().is_ok());
    let reopened = fixture.open(&published);
    let operation_write = reopened.try_write(identity).unwrap();
    let operation = operation_write.resident();
    assert_eq!(
        operation.encode_receipt(RESIDENT_ENCODE_REQUEST).unwrap(),
        Some(receipt)
    );
    assert_eq!(
        operation
            .commit_encode(published.active, Lsn(11), &payload, &keys)
            .unwrap(),
        receipt
    );
    let conflicting = resident_encode_payload(identity, memory, &keys, "other text", [22; 32]);
    assert!(matches!(
        operation.commit_encode(published.active, Lsn(11), &conflicting, &keys),
        Err(ResidentSpaceRecordsError::EncodeCommit(
            MetadataSinkError::Corruption(_)
        )),
    ));
    assert_eq!(
        operation.encode_receipt(RESIDENT_ENCODE_REQUEST).unwrap(),
        Some(receipt)
    );
    assert_eq!(operation.registry_read().unwrap().unwrap().memory_count, 1);
    assert_eq!(
        sibling_operation
            .encode_receipt(RESIDENT_ENCODE_REQUEST)
            .unwrap(),
        Some(sibling_receipt)
    );
    assert_eq!(
        sibling_operation
            .registry_read()
            .unwrap()
            .unwrap()
            .memory_count,
        1
    );
}

#[test]
fn resident_encode_refuses_foreign_generation_namespace_and_placement() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let sibling = fixture.publish_fresh(4);
    let identity = published.paths.identity();
    let older = SpaceIdentity::new(
        identity.namespace(),
        identity.space(),
        Uuid::from_bytes([51; 16]),
    )
    .unwrap();
    let keys = generation_payload_keys(&fixture, &published, "refusal-payload", true, None);
    let memory = MemoryId::pack(LOCAL_NAMESPACE, 0, 1);
    let foreign_memory = MemoryId::pack(LOCAL_NAMESPACE + 1, 0, 1);
    let older_payload = resident_encode_payload(older, memory, &keys, "other generation", [20; 32]);
    let wrong_namespace =
        resident_encode_payload(identity, foreign_memory, &keys, "other namespace", [21; 32]);
    let payload = resident_encode_payload(identity, memory, &keys, "exact generation", [22; 32]);

    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    for (active, rejected) in [
        (published.active, &older_payload),
        (published.active, &wrong_namespace),
        (sibling.active, &payload),
    ] {
        assert!(matches!(
            operation.commit_encode(active, Lsn(11), rejected, &keys),
            Err(ResidentSpaceRecordsError::EncodeCommit(
                MetadataSinkError::ScopeMismatch(_)
            )),
        ));
        assert_eq!(
            operation.encode_receipt(RESIDENT_ENCODE_REQUEST).unwrap(),
            None
        );
        assert!(operation.memory_get(memory).unwrap().is_none());
        assert!(operation.memory_get(foreign_memory).unwrap().is_none());
        assert_eq!(operation.registry_read().unwrap().unwrap().memory_count, 0);
    }
    assert_eq!(fs::read_dir(published.paths.vectors()).unwrap().count(), 0);
}

fn put_generation_content(
    fixture: &Fixture,
    published: &Published,
    keys: &dyn SubjectDataKeys,
    id: MemoryId,
    subject: Option<SubjectId>,
    text: Option<&str>,
    vector: Option<[f32; brain_core::VECTOR_DIM]>,
) {
    let (db, pin) = fixture.pin(published).open_clean_pinned(cache()).unwrap();
    let scope = brain_metadata::RowScope::new(
        NamespaceId::from(LOCAL_NAMESPACE),
        published.paths.identity().space(),
    );
    let mut row = resident_memory_row(published, id, 20);
    row.text_size = text.map_or(0, |value| u32::try_from(value.len()).unwrap());
    row.subject_bytes = subject.map(|value| value.to_bytes());
    let record = next_fixture_record(&db, scope);
    let txn = db.write_txn().unwrap();
    txn.open_table(MEMORIES_TABLE)
        .unwrap()
        .insert(id.to_be_bytes(), &row)
        .unwrap();
    if let Some(text) = text {
        let keying = MemoryKeying::of_row(scope, &row).unwrap();
        put_text_keyed(&txn, Some(keys), &keying, id, text.as_bytes()).unwrap();
    }
    file_fixture_postings(&txn, published, keys, id, text.unwrap_or(""));
    if let Some(vector) = vector {
        append_memory_frame_at(
            &txn,
            &pin.generation().frame_paths().unwrap(),
            scope,
            keys,
            id,
            &vector,
        )
        .unwrap();
    }
    MemoryVersion::publish(&mut VersionWriter::open(&txn, scope).unwrap(), record, &row).unwrap();
    txn.commit().unwrap();
    drop(db);
    drop(pin);
}

/// The weight a fixture recall ranks every row by: salience 0.5 read without
/// a read time (undecayed), no reported use and no withdrawn evidence, so
/// each fused score is scaled by `0.5 + 0.5·0.5`.
const FIXTURE_RECALL_WEIGHT: f64 = 0.75;

fn fixture_single_occurrence_bm25(
    documents: u64,
    document_frequency: u64,
    length: u32,
    average_length: f64,
) -> f32 {
    let idf = ((documents - document_frequency) as f64 + 0.5) / (document_frequency as f64 + 0.5);
    let norm = 0.25 + 0.75 * f64::from(length) / average_length;
    (idf.ln_1p() / (1.0 + 1.2 * norm)) as f32
}

fn assert_recall_contributions(
    item: &brain_planner::retrieval::fusion::FusedItem,
    expected: &[RecallContribution],
) {
    let actual = recall_contributions(item);
    assert_eq!(actual.len(), expected.len());
    for ((retriever, rank, score), &(expected_retriever, expected_rank, expected_score)) in
        actual.into_iter().zip(expected)
    {
        assert_eq!((retriever, rank), (expected_retriever, expected_rank));
        assert!(
            (score - expected_score).abs() <= expected_score.abs() * f32::EPSILON,
            "{retriever:?} rank {rank}: expected {expected_score}, got {score}"
        );
    }
}

type RecallVector = [f32; brain_core::VECTOR_DIM];
type RecallContribution = (Retriever, u32, f32);

#[derive(Clone, Copy)]
struct RecallFixtureQuery<'a> {
    cue: &'a str,
    vector: Option<([u8; 16], &'a RecallVector)>,
    limit: usize,
    threshold: f32,
    include_edges: bool,
    include_graph: bool,
    graph_fanout: usize,
    overlay: bool,
    predicate: RowPredicateSummary,
}

impl<'a> RecallFixtureQuery<'a> {
    fn lexical(cue: &'a str) -> Self {
        Self {
            cue,
            vector: None,
            limit: 4,
            threshold: 0.0,
            include_edges: false,
            include_graph: false,
            graph_fanout: GRAPH_FANOUT,
            overlay: false,
            predicate: RowPredicateSummary::Unfiltered,
        }
    }

    fn bound(self, identity: SpaceIdentity) -> BoundQuery {
        BoundQuery::new(
            QueryScope::from_authorized(identity),
            (!self.cue.is_empty()).then_some(self.cue),
            self.vector.map(|(_, vector)| vector.len()),
            self.predicate,
            self.limit,
            recall_fixture_deadline(),
        )
        .unwrap()
    }

    fn plan(self, identity: SpaceIdentity) -> ExactRecallPlan {
        let bound = self.bound(identity);
        let direct_lanes = || {
            let mut lanes = Vec::new();
            if !self.cue.is_empty() {
                lanes.push(LogicalPlan::LexicalTopK(
                    LexicalTopK::new(&bound, self.limit).unwrap(),
                ));
            }
            if let Some((_, vector)) = self.vector {
                lanes.push(LogicalPlan::AnnTopK(
                    AnnTopK::new(&bound, vector.len(), self.limit).unwrap(),
                ));
            }
            lanes
        };
        let mut lanes = direct_lanes();
        if self.include_graph {
            let seeds = LogicalPlan::Fuse(Fuse::new(direct_lanes()).unwrap());
            lanes.push(LogicalPlan::GraphExpand(
                GraphExpand::new(seeds, GRAPH_DEPTH, self.graph_fanout).unwrap(),
            ));
        }
        let ranked = match lanes.len() {
            0 => return ExactRecallPlan::Empty(bound.scope()),
            1 => lanes.pop().unwrap(),
            _ => LogicalPlan::Fuse(Fuse::new(lanes).unwrap()),
        };
        let filtered = LogicalPlan::Filter(Filter::new(ranked, self.predicate).unwrap());
        let rewritten = filtered.rewrite(NonZeroUsize::MIN);
        let ranked = if self.overlay {
            LogicalPlan::TxnOverlay(brain_planner::query::TxnOverlay::new(rewritten).unwrap())
        } else {
            rewritten
        };
        let limited = LogicalPlan::Limit(Limit::new(ranked, self.limit).unwrap());
        let hydrated = LogicalPlan::Hydrate(Hydrate::new(limited, self.include_edges).unwrap());
        PhysicalPlan::lower_exact_recall(&bound, &hydrated).unwrap()
    }

    fn inputs(self) -> ExactRecallInputs<'a> {
        ExactRecallInputs::new(self.cue, self.vector, self.threshold)
    }

    fn execute_with_inputs(
        self,
        operation: &ResidentSpaceUse,
        plan: &ExactRecallPlan,
        inputs: ExactRecallInputs<'_>,
    ) -> Result<ExactRecallOutput, QueryExecutionError> {
        operation.execute_exact_recall(
            plan,
            QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
            inputs,
            |_| true,
            recall_keys,
            true,
        )
    }

    fn execute(
        self,
        operation: &ResidentSpaceUse,
        plan: &ExactRecallPlan,
        accepts: impl Fn(&MemoryMetadata) -> bool,
        keys: impl FnMut(Option<SubjectId>) -> Result<InMemoryEntityKeys, GenerationKeyError>,
    ) -> Result<ExactRecallOutput, QueryExecutionError> {
        self.execute_with_deadline(operation, plan, recall_fixture_deadline(), accepts, keys)
    }

    fn execute_with_deadline(
        self,
        operation: &ResidentSpaceUse,
        plan: &ExactRecallPlan,
        deadline: Instant,
        accepts: impl Fn(&MemoryMetadata) -> bool,
        keys: impl FnMut(Option<SubjectId>) -> Result<InMemoryEntityKeys, GenerationKeyError>,
    ) -> Result<ExactRecallOutput, QueryExecutionError> {
        operation.execute_exact_recall(
            plan,
            QueryDeadline::new(deadline, Arc::default()),
            self.inputs(),
            accepts,
            keys,
            true,
        )
    }
}

fn recall_fixture_deadline() -> Instant {
    Instant::now() + Duration::from_secs(60)
}

fn recall_id(slot: u64) -> MemoryId {
    MemoryId::pack(LOCAL_NAMESPACE, slot, 1)
}

fn recall_unit_vector() -> RecallVector {
    let mut vector = [0.0; brain_core::VECTOR_DIM];
    vector[0] = 1.0;
    vector
}

fn recall_keys(_: Option<SubjectId>) -> Result<InMemoryEntityKeys, GenerationKeyError> {
    Ok(InMemoryEntityKeys::new([8; 32]))
}

fn recall_contributions(
    rank: &brain_planner::retrieval::fusion::FusedItem,
) -> Vec<RecallContribution> {
    rank.contributing
        .iter()
        .map(|entry| (entry.retriever, entry.rank, entry.raw_score))
        .collect()
}

fn seed_recall_edges(
    fixture: &Fixture,
    published: &Published,
    from: MemoryId,
    peers: impl IntoIterator<Item = NodeRef>,
) {
    use brain_metadata::tables::edge::{
        client_edge_data, link, zero_disambiguator, EDGES_REVERSE_TABLE, EDGES_TABLE,
    };

    let db = fixture.pin(published).open_clean(cache()).unwrap();
    let txn = db.write_txn().unwrap();
    {
        let mut edges = txn.open_table(EDGES_TABLE).unwrap();
        let mut reverse = txn.open_table(EDGES_REVERSE_TABLE).unwrap();
        for peer in peers {
            link(
                &mut edges,
                &mut reverse,
                NodeRef::Memory(from),
                EdgeKindRef::Builtin(EdgeKind::References),
                peer,
                zero_disambiguator(),
                &client_edge_data(0.5, 0, 1020),
            )
            .unwrap();
        }
    }
    txn.commit().unwrap();
}

const CLAIM_SUBJECT: [u8; 16] = [0x31; 16];
const CLAIM_PREDICATE: &str = "fixture:likes";

/// Writes one claim per evidence list into the generation, as the claim write path would.
fn seed_claims(
    fixture: &Fixture,
    published: &Published,
    subject: [u8; 16],
    predicate: &str,
    evidence: &[Vec<MemoryId>],
) {
    seed_authored_claims(fixture, published, subject, predicate, evidence);
}

fn seed_authored_claims(
    fixture: &Fixture,
    published: &Published,
    subject: [u8; 16],
    predicate: &str,
    evidence: &[Vec<MemoryId>],
) -> Vec<brain_metadata::SpaceClaimReceipt> {
    use brain_core::{ExtractorId, StatementId, StatementKind, StatementObject, StatementValue};
    use brain_metadata::entity::types::entity_type_lookup;
    use brain_metadata::space_schema::{
        commit_space_schema, PredicateCardinality, PredicateDecl, QualifiedName, SpaceSchemaDecls,
        SpaceSchemaMode, SpaceSchemaOrigin, SpaceSchemaRequest,
    };
    use brain_metadata::tables::{
        namespace::{NamespaceDefinition, NAMESPACES_TABLE, NAMESPACE_BY_NAME_TABLE},
        next_lsn::NEXT_LSN_TABLE,
        scope::TypeScope,
    };
    use brain_metadata::{apply_space_claim_in_txn, SpaceClaim, SpaceClaimError};

    let (namespace, name) = predicate.split_once(':').unwrap();
    let db = fixture.pin(published).open_clean(cache()).unwrap();
    let identity = published.paths.identity();
    let scope = brain_metadata::RowScope::new(NamespaceId::from(LOCAL_NAMESPACE), identity.space());
    let kind = QualifiedName::new("fixture:participant").unwrap();
    let declarations = SpaceSchemaDecls::new(
        vec![kind.clone()],
        vec![PredicateDecl::new(
            QualifiedName::new(predicate).unwrap(),
            PredicateCardinality::Multi,
            false,
            Some(StatementKind::Fact),
        )
        .unwrap()],
        Vec::new(),
    )
    .unwrap();
    let request = SpaceSchemaRequest::new(
        SpaceSchemaOrigin {
            identity,
            namespace: scope.namespace(),
            request_id: RequestId::new(),
            request_digest: [9; 32],
            at_unix_nanos: 10,
        },
        SpaceSchemaMode::Merge(declarations),
        1,
    )
    .unwrap();
    let schema_txn = db.statement_write_txn().unwrap();
    let tenant = NamespaceDefinition::new(scope.namespace(), namespace.to_owned(), 10);
    schema_txn
        .open_table(NAMESPACES_TABLE)
        .unwrap()
        .insert(scope.namespace_id, &tenant)
        .unwrap();
    schema_txn
        .open_table(NAMESPACE_BY_NAME_TABLE)
        .unwrap()
        .insert(namespace, scope.namespace_id)
        .unwrap();
    let schema_lsn = schema_txn
        .open_table(NEXT_LSN_TABLE)
        .unwrap()
        .get(())
        .unwrap()
        .map_or(1, |row| row.value());
    commit_space_schema(schema_txn, &request, Lsn(schema_lsn)).unwrap();

    let keys = recall_keys(None).unwrap();
    let through = Lsn(schema_lsn + evidence.len() as u64);
    let txn = db
        .statement_write_txn_with_generation_terms(
            scope,
            through,
            ProcessLexicalAnalyzer::shared(),
            &keys,
        )
        .unwrap();
    let type_scope = TypeScope::space(scope.namespace_id, scope.space_id_bytes);
    let entity_type = entity_type_lookup(&txn, type_scope, kind.local_name())
        .unwrap()
        .expect("the active space declares the claim subject type")
        .id();
    let entity = brain_core::Entity::new_active(
        EntityId::from_bytes(subject),
        entity_type,
        "priya".to_owned(),
        brain_metadata::normalize_name("priya"),
        1,
    );
    let claim_at = 11;
    let mut receipts = Vec::new();
    for (offset, cited) in evidence.iter().enumerate() {
        let claim = SpaceClaim::new(
            published.paths.identity(),
            NamespaceId::from(LOCAL_NAMESPACE),
            RequestId::new(),
            [9; 32],
            StatementId::new(),
            EntityId::from_bytes(subject),
            namespace.to_owned(),
            name.to_owned(),
            StatementKind::Fact,
            StatementObject::Value(StatementValue::Text(format!("value-{offset}"))),
            0.8,
            cited.clone(),
            10,
            None,
            ExtractorId::default(),
            SessionId(4),
            claim_at,
            1,
            brain_storage::wal::payload::ClaimWriter::new(1, 0, 0, None, None).unwrap(),
        )
        .unwrap();
        let lsn = Lsn(schema_lsn + offset as u64 + 1);
        let outcome = txn
            .with_graph_versions(scope, SpaceClaimError::from, |txn| {
                if offset == 0 {
                    brain_metadata::entity::ops::entity_put_named(
                        txn,
                        &keys,
                        scope,
                        &entity,
                        None,
                        SessionId::NONE,
                        cited[0],
                        0,
                    )
                    .unwrap();
                }
                apply_space_claim_in_txn(txn, &claim, lsn, &keys)
            })
            .unwrap();
        txn.stage_statement_publication(scope, lsn, 0, claim_at, Some(&keys))
            .unwrap();
        receipts.push(outcome.into_receipt());
    }
    txn.open_table(NEXT_LSN_TABLE)
        .unwrap()
        .insert((), through.raw() + 1)
        .unwrap();
    txn.commit().unwrap();
    receipts
}

fn seed_claim_memories(fixture: &Fixture, published: &Published, slots: &[u64]) {
    seed_recall_document_rows(
        fixture,
        published,
        slots.iter().map(|&slot| (slot, "priya likes apples")),
        |_| None,
    );
}

fn forget_claim_memory(fixture: &Fixture, published: &Published, slot: u64) {
    let id = recall_id(slot);
    let mut row = resident_memory_row(published, id, 20);
    row.text_size = 0;
    row.set_flag(memory_flags::ACTIVE, false);
    row.tombstoned_at_unix_nanos = Some(2000);
    populate_resident_memories(fixture, published, &[(id, row)]);
}

/// Claim lane beside a lexical ranked lane, or alone when `ranked` is false.
fn claim_plan(
    identity: SpaceIdentity,
    subject: [u8; 16],
    predicate: &str,
    ranked: bool,
) -> ExactRecallPlan {
    let query = RecallFixtureQuery::lexical("orchard");
    let bound = query.bound(identity);
    let lookup = ClaimLookup::new(&bound, ClaimCell::new(subject, predicate).unwrap()).unwrap();
    let lane = LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, query.limit).unwrap());
    let lane = if ranked {
        lane
    } else {
        LogicalPlan::Filter(Filter::new(lane, RowPredicateSummary::Contradictory).unwrap())
    };
    let limited = LogicalPlan::Limit(Limit::new(lane, query.limit).unwrap());
    let hydrated = LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap());
    let logical = if ranked {
        hydrated
    } else {
        hydrated.rewrite(NonZeroUsize::new(2).unwrap())
    };
    PhysicalPlan::lower_exact_recall_with_claims(&bound, &logical, Some(&lookup)).unwrap()
}

fn read_claims(
    operation: &ResidentSpaceUse,
    plan: &ExactRecallPlan,
    deadline: QueryDeadline,
) -> Result<ExactRecallOutput, QueryExecutionError> {
    let query = RecallFixtureQuery::lexical("orchard");
    operation.execute_exact_recall(plan, deadline, query.inputs(), |_| true, recall_keys, true)
}

fn claim_texts(output: &ExactRecallOutput) -> Vec<String> {
    use brain_core::{StatementObject, StatementValue};
    let mut texts: Vec<_> = output
        .claim()
        .expect("claim lane answered")
        .claims()
        .iter()
        .map(|claim| match &claim.statement.object {
            StatementObject::Value(StatementValue::Text(text)) => text.clone(),
            other => panic!("unexpected claim object {other:?}"),
        })
        .collect();
    texts.sort();
    texts
}

#[test]
fn exact_recall_claims_isolated_by_generation() {
    let fixture = Fixture::new();
    let keys = recall_keys(None).unwrap();
    let [first, second, third] = [2, 4, 6].map(|number| fixture.publish_fresh(number));
    seed_claim_memories(&fixture, &first, &[1]);
    seed_claims(
        &fixture,
        &first,
        CLAIM_SUBJECT,
        CLAIM_PREDICATE,
        &[vec![recall_id(1)]],
    );
    // Another space holds the same predicate and a different subject; the declared cell stays empty there.
    seed_claim_memories(&fixture, &third, &[1]);
    seed_claims(
        &fixture,
        &third,
        [0x32; 16],
        CLAIM_PREDICATE,
        &[vec![recall_id(1)]],
    );
    put_generation_content(
        &fixture,
        &first,
        &keys,
        recall_id(9),
        None,
        Some("orchard"),
        None,
    );

    let mut answers = Vec::new();
    for published in [&first, &second, &third] {
        let identity = published.paths.identity();
        let resident = fixture.open(published);
        let operation_write = resident.try_write(identity).unwrap();
        let operation = operation_write.resident();
        let plan = claim_plan(identity, CLAIM_SUBJECT, CLAIM_PREDICATE, true);
        let output = read_claims(
            operation,
            &plan,
            QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
        )
        .unwrap();
        answers.push(claim_texts(&output));
        let claim = output.claim().unwrap();
        assert_eq!(claim.qname(), CLAIM_PREDICATE);
        let (hits, metrics) = output.into_parts();
        assert!(hits
            .into_iter()
            .all(|hit| hit.into_parts().0.memory_id() != recall_id(1)));
        let metrics = metrics.unwrap();
        let lane = metrics
            .claim()
            .map(|lane| (lane.rows_visited(), lane.limit().rows()));
        let held = answers.last().unwrap().len() as u64;
        assert_eq!(lane, Some((held, 512)));
        let claim_lookup = metrics
            .observations()
            .find(|(name, _, _)| *name == "claim-lookup")
            .and_then(|(_, _, measured)| measured)
            .map(|measured| (measured.counts().rows(), measured.counts().candidates()));
        assert_eq!(claim_lookup, Some((held, held)), "claim-lookup is measured");
    }
    assert_eq!(answers[0], ["value-0"]);
    assert!(answers[1].is_empty(), "sibling generation sees no claim");
    assert!(answers[2].is_empty(), "other space sees no claim");
}

#[test]
fn exact_recall_claims_drop_forgotten_evidence() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    seed_claim_memories(&fixture, &published, &[1, 2, 3]);
    seed_claims(
        &fixture,
        &published,
        CLAIM_SUBJECT,
        CLAIM_PREDICATE,
        &[vec![recall_id(1)], vec![recall_id(2), recall_id(3)]],
    );
    let plan = claim_plan(identity, CLAIM_SUBJECT, CLAIM_PREDICATE, false);
    let read = |fixture: &Fixture| {
        let resident = fixture.open(&published);
        let operation_write = resident.try_write(identity).unwrap();
        let operation = operation_write.resident();
        let output = read_claims(
            operation,
            &plan,
            QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
        )
        .unwrap();
        let claim = output.claim().unwrap();
        let cites: Vec<_> = claim
            .claims()
            .iter()
            .flat_map(|claim| claim.cites.clone())
            .collect();
        (claim_texts(&output), cites, claim.dropped_forgotten())
    };
    let (texts, cites, dropped) = read(&fixture);
    assert_eq!(texts, ["value-0", "value-1"]);
    assert_eq!((cites.len(), dropped), (3, 0));

    // One of two evidence memories forgotten: the claim stays and cites only the active one.
    forget_claim_memory(&fixture, &published, 2);
    let (texts, cites, dropped) = read(&fixture);
    assert_eq!(texts, ["value-0", "value-1"]);
    assert_eq!(cites.len(), 2);
    assert!(!cites.contains(&recall_id(2)));
    assert_eq!(dropped, 0);

    // All evidence forgotten: the claim drops; with no claim left the cell reads explicitly empty.
    forget_claim_memory(&fixture, &published, 3);
    let (texts, _, dropped) = read(&fixture);
    assert_eq!(texts, ["value-0"]);
    assert_eq!(dropped, 1);
    forget_claim_memory(&fixture, &published, 1);
    let (texts, cites, dropped) = read(&fixture);
    assert!(texts.is_empty() && cites.is_empty());
    assert_eq!(dropped, 2);
}

#[test]
fn exact_recall_claims_cell_over_cap() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    seed_claim_memories(&fixture, &published, &[1]);
    let evidence = vec![vec![recall_id(1)]; 513];
    seed_claims(
        &fixture,
        &published,
        CLAIM_SUBJECT,
        CLAIM_PREDICATE,
        &evidence,
    );
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let plan = claim_plan(identity, CLAIM_SUBJECT, CLAIM_PREDICATE, false);
    let result = read_claims(
        operation,
        &plan,
        QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
    );
    assert!(matches!(
        result,
        Err(QueryExecutionError::Records(
            ResidentSpaceRecordsError::SearchBudget {
                resource: "claim row",
                limit: 512
            }
        ))
    ));
}

#[test]
fn exact_recall_claims_interrupts_without_partial() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    let keys = recall_keys(None).unwrap();
    seed_claim_memories(&fixture, &published, &[1]);
    seed_claims(
        &fixture,
        &published,
        CLAIM_SUBJECT,
        CLAIM_PREDICATE,
        &[vec![recall_id(1)]],
    );
    put_generation_content(
        &fixture,
        &published,
        &keys,
        recall_id(9),
        None,
        Some("orchard"),
        None,
    );
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let interrupted = |result: Result<ExactRecallOutput, QueryExecutionError>,
                       cause: QueryInterrupted| {
        match result {
            Err(QueryExecutionError::Interrupted(found)) => {
                assert_eq!(found.to_string(), cause.to_string())
            }
            Err(error) => panic!("expected interruption, found {error}"),
            Ok(_) => panic!("interrupted read produced output"),
        }
    };

    // A disconnect already signalled yields no claim output, alone or beside ranked hits.
    for ranked in [false, true] {
        let cancelled = Arc::new(AtomicBool::new(true));
        let plan = claim_plan(identity, CLAIM_SUBJECT, CLAIM_PREDICATE, ranked);
        let result = read_claims(
            operation,
            &plan,
            QueryDeadline::new(recall_fixture_deadline(), cancelled),
        );
        interrupted(result, QueryInterrupted::Cancelled);
    }

    // A disconnect raised while the ranked lane runs discards the claim answer too.
    let cancelled = Arc::new(AtomicBool::new(false));
    let plan = claim_plan(identity, CLAIM_SUBJECT, CLAIM_PREDICATE, true);
    let query = RecallFixtureQuery::lexical("orchard");
    let result = operation.execute_exact_recall(
        &plan,
        QueryDeadline::new(recall_fixture_deadline(), Arc::clone(&cancelled)),
        query.inputs(),
        |_| {
            cancelled.store(true, Ordering::Relaxed);
            true
        },
        recall_keys,
        true,
    );
    interrupted(result, QueryInterrupted::Cancelled);

    // An expired deadline interrupts before any claim is read.
    let plan = claim_plan(identity, CLAIM_SUBJECT, CLAIM_PREDICATE, false);
    let result = read_claims(
        operation,
        &plan,
        QueryDeadline::new(Instant::now(), Arc::default()),
    );
    assert!(matches!(
        result,
        Err(QueryExecutionError::Interrupted(
            QueryInterrupted::Deadline(_)
        ))
    ));
}

#[test]
fn exact_recall_claim_phase_ignores_a_forget_committed_after_the_ranked_phase() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    let keys = recall_keys(None).unwrap();
    seed_claim_memories(&fixture, &published, &[1]);
    seed_claims(
        &fixture,
        &published,
        CLAIM_SUBJECT,
        CLAIM_PREDICATE,
        &[vec![recall_id(1)]],
    );
    put_generation_content(
        &fixture,
        &published,
        &keys,
        recall_id(9),
        None,
        Some("orchard"),
        None,
    );
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let expected = claim_texts(
        &read_claims(
            operation,
            &claim_plan(identity, CLAIM_SUBJECT, CLAIM_PREDICATE, true),
            QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
        )
        .unwrap(),
    );
    assert!(!expected.is_empty());

    // A background writer forgets the claim's only evidence while the ranked
    // lane reads; the claim lane that follows still answers from the query's
    // one snapshot.
    let committed = Cell::new(None);
    let plan = claim_plan(identity, CLAIM_SUBJECT, CLAIM_PREDICATE, true);
    let query = RecallFixtureQuery::lexical("orchard");
    let output = operation
        .execute_exact_recall(
            &plan,
            QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
            query.inputs(),
            |_| {
                if committed.get().is_none() {
                    committed.set(Some(commit_soft_forget(
                        &published,
                        operation,
                        recall_id(1),
                    )));
                }
                true
            },
            recall_keys,
            true,
        )
        .unwrap();
    let write_lsn = committed.get().expect("the ranked lane admitted a row");
    assert_eq!(claim_texts(&output), expected);
    let (hits, _) = output.into_parts();
    assert_eq!(hits.len(), 1);
    // The next query reads the committed forget: the cell is empty.
    let next = read_claims(
        operation,
        &claim_plan(identity, CLAIM_SUBJECT, CLAIM_PREDICATE, true),
        QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
    )
    .unwrap();
    assert!(claim_texts(&next).is_empty());
    let after = operation
        .with_phase_snapshot(std::convert::identity, |snapshot| snapshot.frontier())
        .unwrap();
    assert_eq!(after.next_lsn(), write_lsn + 1);
}

#[test]
fn exact_recall_returns_expected_hits_from_pinned_generation() {
    use Retriever::{Lexical, Semantic};

    let fixture = Fixture::new();
    let vector = recall_unit_vector();
    let mut weak = vector;
    weak[1] = 1.0;
    let opposite = vector.map(|value| -value);
    let [first, common, semantic_only, filtered, dead, wrong_model, low] =
        [1, 2, 3, 4, 5, 6, 7].map(recall_id);
    let subject = SubjectId::from_bytes([9; 16]);
    for (number, common_text, common_vector) in [
        (2, "orchard primary", vector),
        (4, "orchard sibling", opposite),
    ] {
        let published = fixture.publish(number);
        let identity = published.paths.identity();
        let mut keys = InMemoryEntityKeys::new([number; 32]);
        keys.admit_subject(subject, [9; 32]);
        for (id, text, embedding) in [
            (first, Some("orchard first"), None),
            (common, Some(common_text), Some(common_vector)),
            (semantic_only, Some("ocean"), Some(vector)),
            (low, Some("meadow"), Some(weak)),
        ] {
            put_generation_content(&fixture, &published, &keys, id, None, text, embedding);
        }
        put_generation_content(
            &fixture,
            &published,
            &keys,
            filtered,
            Some(subject),
            None,
            Some(vector),
        );
        put_generation_content(&fixture, &published, &keys, dead, None, None, Some(vector));
        put_generation_content(
            &fixture,
            &published,
            &keys,
            wrong_model,
            None,
            None,
            Some(vector),
        );
        let mut dead_row = resident_memory_row(&published, dead, 20);
        dead_row.text_size = 0;
        dead_row.set_flag(memory_flags::ACTIVE, false);
        dead_row.tombstoned_at_unix_nanos = Some(2000);
        let mut other_model_row = resident_memory_row(&published, wrong_model, 21);
        other_model_row.text_size = 0;
        other_model_row.subject_bytes = Some(subject.to_bytes());
        populate_resident_memories(
            &fixture,
            &published,
            &[(dead, dead_row), (wrong_model, other_model_row)],
        );
        seed_recall_edges(
            &fixture,
            &published,
            common,
            [NodeRef::Memory(semantic_only)],
        );

        let resident = fixture.open(&published);
        let operation_write = resident.try_write(identity).unwrap();
        let operation = operation_write.resident();
        let accepts = |row: &MemoryMetadata| row.memory_id() != filtered;
        let keys = |owner| {
            assert_eq!(owner, None, "excluded rows must not acquire keys");
            Ok(InMemoryEntityKeys::new([number; 32]))
        };
        let lexical = RecallFixtureQuery::lexical("orchard");
        let semantic = RecallFixtureQuery {
            vector: Some(([20; 16], &vector)),
            threshold: 0.9,
            predicate: RowPredicateSummary::Filtered,
            ..RecallFixtureQuery::lexical("")
        };
        let mixed = RecallFixtureQuery {
            cue: "orchard",
            limit: 1,
            include_edges: true,
            ..semantic
        };
        let lexical_score = fixture_single_occurrence_bm25(7, 2, 2, 6.0 / 7.0);
        let lexical_hits = vec![
            (first, "orchard first", vec![(Lexical, 1, lexical_score)]),
            (common, common_text, vec![(Lexical, 2, lexical_score)]),
        ];
        let (semantic_hits, mixed_hits) = if number == 2 {
            (
                vec![
                    (common, common_text, vec![(Semantic, 1, 1.0)]),
                    (semantic_only, "ocean", vec![(Semantic, 2, 1.0)]),
                ],
                vec![(
                    common,
                    common_text,
                    vec![(Semantic, 1, 1.0), (Lexical, 2, lexical_score)],
                )],
            )
        } else {
            // The two rank-one candidates tie on weighted score. Coverage
            // selects the lower memory ID for the only response slot.
            (
                vec![(semantic_only, "ocean", vec![(Semantic, 1, 1.0)])],
                vec![(first, "orchard first", vec![(Lexical, 1, lexical_score)])],
            )
        };
        for (query, expected) in [
            (lexical, lexical_hits),
            (semantic, semantic_hits),
            (mixed, mixed_hits),
            (RecallFixtureQuery::lexical("!!!"), vec![]),
            (RecallFixtureQuery::lexical(""), vec![]),
        ] {
            let plan = query.plan(identity);
            let keys = |owner| {
                assert!(
                    !matches!(query.cue, "" | "!!!") || query.vector.is_some(),
                    "empty recall must not acquire keys",
                );
                keys(owner)
            };
            let (hits, metrics) = query
                .execute(operation, &plan, accepts, keys)
                .unwrap()
                .into_parts();
            assert_eq!(hits.len(), expected.len());
            for (hit, (id, expected_text, expected_contributions)) in hits.into_iter().zip(expected)
            {
                let (row, text, rank, edges) = hit.into_parts();
                assert_eq!(row.memory_id(), id);
                assert_eq!(row.space_id(), identity.space());
                assert_eq!(text, expected_text);
                assert_eq!(rank.id, RankedItemId::Memory(id));
                assert_eq!(rank.rerank_score, None);
                let expected_score: f64 = expected_contributions
                    .iter()
                    .map(|&(_, rank, _)| 1.0 / (30.0 + f64::from(rank)))
                    .sum();
                assert_eq!(rank.fused_score, expected_score * FIXTURE_RECALL_WEIGHT);
                assert_recall_contributions(&rank, &expected_contributions);
                match edges {
                    Some(page) if id == common => {
                        assert!(query.include_edges);
                        assert_eq!(page.total, 1);
                        assert_eq!(
                            page.rows,
                            vec![(
                                EdgeKind::References,
                                semantic_only,
                                brain_metadata::tables::edge::client_edge_data(0.5, 0, 1020)
                            )]
                        );
                    }
                    Some(page) => {
                        assert!(query.include_edges);
                        assert_eq!(page.total, 0);
                        assert!(page.rows.is_empty());
                    }
                    None => assert!(!query.include_edges),
                }
            }
            if query.include_edges {
                let request = brain_protocol::ops::memory::RecallRequest {
                    cue_text: query.cue.into(),
                    subject_name: String::new(),
                    max_results: query.limit as u32,
                    confidence_threshold: 0.0,
                    session_filter: None,
                    age_bound_unix_nanos: None,
                    as_of_record_time_unix_nanos: None,
                    kinds: Vec::new(),
                    speaker: None,
                    entity: None,
                    state: brain_protocol::ops::memory::MemoryListStateWire::Current,
                    salience_floor: 0.0,
                    include_edges: true,
                    include_graph: false,
                    include_text: true,
                    txn_id: None,
                    trace: false,
                    act_as: None,
                    scope: Default::default(),
                    want: None,
                    resolved_cell: None,
                    claims_cursor: Vec::new(),
                    event_operator: None,
                    time_window: None,
                };
                let explain = brain_ops::handlers::recall::inspect_resident_recall(
                    request,
                    &resident.try_read(identity).unwrap(),
                    None,
                    &QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
                    &Default::default(),
                )
                .unwrap()
                .plan_text;
                for expected in [
                    "Hydrate include_edges=true",
                    "Limit limit=1",
                    "Access strategy=GenerationPostings",
                    "If embedding is available",
                    "Access strategy=Vector path=exact rows=",
                ] {
                    assert!(explain.contains(expected), "{explain}");
                }
                assert!(explain.contains(&format!("generation={}", identity.generation())));
                assert_eq!(
                    plan.pipeline().unwrap().budget(),
                    OperatorBudget::new(1, 1, 8_388_608, 4096)
                );
                let metrics = metrics.unwrap();
                let lane = metrics.semantic().unwrap();
                assert_eq!(lane.rows_visited(), 7);
                assert_eq!(lane.dead_rows(), 1);
                assert_eq!(lane.frame_opens(), 3);
                assert_eq!(lane.predicate_rejections(), 1);
                assert_eq!(
                    lane.confidence_rejections(),
                    if number == 2 { 1 } else { 2 }
                );
                assert_eq!(metrics.dropped_by_limit().len(), 2);
            }
        }
    }
    assert_symbolic_speaker_recall(&fixture, &fixture.publish(6));
}

fn assert_symbolic_speaker_recall(fixture: &Fixture, published: &Published) {
    let identity = published.paths.identity();
    let author = "!!!";
    let text = "orchard";
    let authored = recall_id(1);
    seed_recall_documents(fixture, published, 1..=2, text);

    {
        let db = fixture.pin(published).open_clean(cache()).unwrap();
        let txn = db.write_txn().unwrap();
        let keys = recall_keys(None).unwrap();
        let scope = brain_metadata::RowScope::new(authored.namespace(), identity.space());
        let context = SourceContext::new(
            SourceContextParts {
                created_at: None,
                creator: Some(
                    brain_core::nodes::source_context::SourceIdentity::new(author.into()).unwrap(),
                ),
                submitter: None,
                audience: Vec::new(),
                source: None,
                attachments: Vec::new(),
                lang: None,
                region: None,
                segments: Vec::new(),
            },
            "",
        )
        .unwrap();
        let sealed = brain_metadata::recovery::memory::seal_encode_source_context(
            Some(&keys),
            scope,
            authored,
            None,
            Some(&context),
        )
        .unwrap();
        {
            let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
            let id = authored.to_be_bytes();
            let row = memories
                .get(id)
                .unwrap()
                .unwrap()
                .value()
                .with_sealed_source_context(sealed);
            memories.insert(id, &row).unwrap();
            MemoryVersion::publish(
                &mut VersionWriter::open(&txn, scope).unwrap(),
                next_fixture_record(&db, scope),
                &row,
            )
            .unwrap();
        }
        let indexing = brain_metadata::LexicalIndexing::new(&ProcessLexicalAnalyzer, &keys);
        for _ in 0..2 {
            indexing
                .file(
                    &txn,
                    LOCAL_NAMESPACE,
                    identity.space(),
                    authored,
                    text,
                    Some(&context),
                )
                .unwrap();
        }
        txn.commit().unwrap();
    }

    let query = RecallFixtureQuery::lexical(author);
    let assert_match = |result: ExactRecallOutput, id| {
        let mut hits = result.into_parts().0;
        assert_eq!(hits.len(), 1);
        let mut hit = hits.pop().unwrap();
        assert_eq!(hit.take_speaker().as_deref(), Some(author));
        let (row, hit_text, rank, _) = hit.into_parts();
        assert_eq!(row.memory_id(), id);
        assert_eq!(hit_text, text);
        assert_recall_contributions(&rank, &[(Retriever::Lexical, 1, 1.0)]);
    };
    {
        let resident = fixture.open(published);
        let write = resident.try_write(identity).unwrap();
        let result = query
            .execute(
                write.resident(),
                &query.plan(identity),
                |_| true,
                recall_keys,
            )
            .unwrap();
        assert_match(result, authored);
        drop(write);
        assert!(resident.begin_close().try_close().is_ok());
    }
    {
        let db = fixture.pin(published).open_clean(cache()).unwrap();
        let txn = db.write_txn().unwrap();
        assert_eq!(
            brain_metadata::remove_lexical_postings(&txn, authored).unwrap(),
            2
        );
        assert_eq!(
            brain_metadata::remove_lexical_postings(&txn, authored).unwrap(),
            0
        );
        txn.commit().unwrap();
    }

    let resident = fixture.open(published);
    let write = resident.try_write(identity).unwrap();
    let no_keys = |_| -> Result<InMemoryEntityKeys, GenerationKeyError> {
        panic!("speaker recall without durable speaker postings must not acquire keys")
    };
    let empty = query
        .execute(write.resident(), &query.plan(identity), |_| true, no_keys)
        .unwrap();
    assert!(empty.into_parts().0.is_empty());

    let query = RecallFixtureQuery {
        overlay: true,
        ..query
    };
    let plan = query.plan(identity);
    let pending = recall_id(3);
    for (speaker, forgotten, matches) in [
        (author, false, true),
        ("other", false, false),
        (author, true, false),
    ] {
        let mut row = resident_memory_row(published, pending, 20);
        row.text_size = text.len().try_into().unwrap();
        let mut inputs = query.inputs();
        inputs
            .overlay_encode(
                row,
                text.into(),
                recall_unit_vector(),
                Vec::new(),
                Some(
                    SourceContext::new(
                        SourceContextParts {
                            created_at: None,
                            creator: Some(
                                brain_core::nodes::source_context::SourceIdentity::new(
                                    speaker.into(),
                                )
                                .unwrap(),
                            ),
                            submitter: None,
                            audience: Vec::new(),
                            source: None,
                            attachments: Vec::new(),
                            lang: None,
                            region: None,
                            segments: Vec::new(),
                        },
                        "",
                    )
                    .unwrap(),
                ),
            )
            .unwrap();
        if forgotten {
            inputs.overlay_tombstone(pending).unwrap();
        }
        let result = write
            .resident()
            .execute_exact_recall(
                &plan,
                QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
                inputs,
                |_| true,
                no_keys,
                true,
            )
            .unwrap();
        if matches {
            assert_match(result, pending);
        } else {
            assert!(result.into_parts().0.is_empty());
        }
    }
}

fn seed_recall_documents(
    fixture: &Fixture,
    published: &Published,
    slots: std::ops::RangeInclusive<u64>,
    text: &str,
) {
    seed_recall_documents_with_subjects(fixture, published, slots, text, |_| None);
}

fn seed_recall_documents_with_subjects(
    fixture: &Fixture,
    published: &Published,
    slots: std::ops::RangeInclusive<u64>,
    text: &str,
    subject_for: impl Fn(u64) -> Option<SubjectId>,
) {
    seed_recall_document_rows(
        fixture,
        published,
        slots.map(|slot| (slot, text)),
        subject_for,
    );
}

fn seed_recall_document_rows<'a>(
    fixture: &Fixture,
    published: &Published,
    documents: impl IntoIterator<Item = (u64, &'a str)>,
    subject_for: impl Fn(u64) -> Option<SubjectId>,
) {
    let db = fixture.pin(published).open_clean(seed_cache()).unwrap();
    let txn = db.write_txn().unwrap();
    let scope = brain_metadata::RowScope::new(
        NamespaceId::from(LOCAL_NAMESPACE),
        published.paths.identity().space(),
    );
    {
        let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let mut versions = VersionWriter::open(&txn, scope).unwrap();
        let mut record = None;
        for (slot, text) in documents {
            let id = recall_id(slot);
            let mut row = resident_memory_row(published, id, 20);
            row.text_size = text.len().try_into().unwrap();
            let subject = subject_for(slot);
            row.subject_bytes = subject.map(|value| value.to_bytes());
            memories.insert(id.to_be_bytes(), &row).unwrap();
            let stamp = *record.get_or_insert_with(|| next_fixture_record(&db, scope));
            MemoryVersion::publish(&mut versions, stamp, &row).unwrap();
            if !text.is_empty() {
                let keys = postings_fixture_keys(subject).unwrap();
                let keying = MemoryKeying::of_row(scope, &row).unwrap();
                put_text_keyed(&txn, Some(&keys), &keying, id, text.as_bytes()).unwrap();
            }
            let keys = postings_fixture_keys(subject).unwrap();
            file_fixture_postings(&txn, published, &keys, id, text);
        }
    }
    txn.commit().unwrap();
}

/// Files `text` under `id` as a committed write would: the generation's term
/// key is sealed under the space ring supplied by `keys`. RECALL requires
/// that ring to open the term key.
fn file_fixture_postings(
    txn: &redb::WriteTransaction,
    published: &Published,
    keys: &dyn SubjectDataKeys,
    id: MemoryId,
    text: &str,
) {
    brain_metadata::LexicalIndexing::new(&ProcessLexicalAnalyzer, keys)
        .file(
            txn,
            LOCAL_NAMESPACE,
            published.paths.identity().space(),
            id,
            text,
            None,
        )
        .unwrap();
}

fn postings_fixture_keys(
    subject: Option<SubjectId>,
) -> Result<InMemoryEntityKeys, GenerationKeyError> {
    let mut keys = recall_keys(subject)?;
    if let Some(subject) = subject {
        keys.admit_subject(subject, [9; 32]);
    }
    Ok(keys)
}

fn postings_fixture_subject(slot: u64) -> Option<SubjectId> {
    Some(SubjectId::from_bytes(recall_id(slot).to_be_bytes()))
}

fn assert_recall_refusal(
    operation: &ResidentSpaceUse,
    identity: SpaceIdentity,
    query: RecallFixtureQuery<'_>,
    keys: impl FnMut(Option<SubjectId>) -> Result<InMemoryEntityKeys, GenerationKeyError>,
    check: impl FnOnce(ResidentSpaceRecordsError),
) {
    assert_records_refusal(
        query.execute(operation, &query.plan(identity), |_| true, keys),
        check,
    );
}

fn assert_records_refusal(
    result: Result<ExactRecallOutput, QueryExecutionError>,
    check: impl FnOnce(ResidentSpaceRecordsError),
) {
    match result {
        Err(QueryExecutionError::Records(error)) => check(error),
        Err(error) => panic!("expected records refusal, got {error:?}"),
        Ok(_) => panic!("physical search returned results"),
    }
}

struct RecallObservationEmbedder;

/// A cue whose embedding times out, so recall answers from the lexical lane
/// alone. Its one word is held by every memory of the fixture, as is the plain
/// "orchard" cue's: a word no memory holds would make it a cue nothing answers.
const FALLBACK_CUE: &str = "Orchard";

impl brain_embed::Dispatcher for RecallObservationEmbedder {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            if text == FALLBACK_CUE {
                return Err(brain_embed::EmbedError::ProviderTimeout {
                    provider: "fixture",
                });
            }
            Ok(recall_unit_vector())
        })
    }

    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async { Ok(vec![recall_unit_vector(); texts.len()]) })
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn occupies_calling_thread(&self) -> bool {
        false
    }

    fn fingerprint(&self) -> [u8; 16] {
        [20; 16]
    }
}

mod byo_recall {
    use super::*;
    use base64::Engine;
    use brain_llm::embedding::transport::EmbedHttpFuture;
    use brain_llm::embedding::{
        EmbedHttpRequest, EmbedHttpResponse, EmbedTransport, VectorSpaceReference,
        IDENTITY_PROBE_INPUTS,
    };
    use brain_metadata::llm_credential::{LlmCredentialAccess, ShardNamespaceDirectory};
    use brain_metadata::tables::llm_credential::ProviderKind;
    use brain_ops::embed_credential::{
        EmbedKeyProbe, EmbedProbeResult, EmbedProvider, EmbedProviderRegistry, ProbeFuture,
    };
    use brain_ops::handlers::embed_credential::handle_embed_credential_put;
    use brain_ops::handlers::recall::ResidentRecall;
    use brain_ops::{OpsContext, RequestCaller};
    use brain_protocol::ops::embed_credential::EmbedCredentialProbeOutcome;
    use brain_protocol::ops::embed_credential::EmbedCredentialPutRequest;
    use brain_protocol::RecallRequest;
    use brain_server::shard::tenant_embedder::{EmbedTransportPool, StoreTenantEmbedderResolver};

    const NAMESPACE: &str = "fixture";
    const PROVIDER: &str = "fixture-embeddings";
    const FIRST_KEY: &str = "fixture-first-key";
    const ROTATED_KEY: &str = "fixture-rotated-key";

    #[derive(Debug)]
    struct Provider(String);

    impl EmbedProviderRegistry for Provider {
        fn provider(&self, name: &str) -> Option<EmbedProvider> {
            (name == PROVIDER).then(|| EmbedProvider {
                name: name.into(),
                base_url: "https://embeddings.example/v1".into(),
                model: "text-embedding-3-small".into(),
                dimensions: brain_embed::VECTOR_DIM,
            })
        }

        fn provider_names(&self) -> Vec<String> {
            vec![PROVIDER.into()]
        }

        fn bound_vector_space(&self) -> String {
            self.0.clone()
        }
    }

    impl EmbedKeyProbe for Provider {
        fn probe<'a>(&'a self, _: &'a EmbedProvider, _: &'a str) -> ProbeFuture<'a> {
            Box::pin(async {
                EmbedProbeResult {
                    outcome: EmbedCredentialProbeOutcome::Ok,
                    vector_space: Some(self.bound_vector_space()),
                }
            })
        }
    }

    #[derive(Debug, Default)]
    struct CountingProvider(AtomicUsize);

    impl CountingProvider {
        fn calls(&self) -> usize {
            self.0.load(Ordering::Relaxed)
        }

        fn record_call(&self) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    impl brain_embed::Dispatcher for CountingProvider {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            self.record_call();
            Box::pin(async { Ok(recall_unit_vector()) })
        }

        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            self.record_call();
            Box::pin(async { Ok(vec![recall_unit_vector(); texts.len()]) })
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [20; 16]
        }
    }

    #[derive(Debug, Default)]
    struct TenantTransport {
        first: CountingProvider,
        rotated: CountingProvider,
    }

    impl EmbedTransport for TenantTransport {
        fn post<'a>(&'a self, request: EmbedHttpRequest) -> EmbedHttpFuture<'a> {
            let provider = match request.api_key.as_str() {
                FIRST_KEY => &self.first,
                ROTATED_KEY => &self.rotated,
                _ => panic!("unexpected fixture credential"),
            };
            provider.record_call();
            Box::pin(async {
                let bytes: Vec<u8> = recall_unit_vector()
                    .into_iter()
                    .flat_map(f32::to_le_bytes)
                    .collect();
                let embedding = base64::engine::general_purpose::STANDARD.encode(bytes);
                Ok(EmbedHttpResponse::new(
                    200,
                    0,
                    serde_json::to_vec(&serde_json::json!({
                        "data": [{"index": 0, "embedding": embedding}],
                    }))
                    .unwrap(),
                ))
            })
        }
    }

    #[derive(Debug)]
    struct TenantPool(Arc<TenantTransport>);

    impl EmbedTransportPool for TenantPool {
        fn transport_for(
            &self,
            _: &str,
            _: ProviderKind,
            _: &str,
        ) -> Option<Arc<dyn EmbedTransport>> {
            Some(self.0.clone())
        }
    }

    struct ByoRecall {
        ctx: OpsContext,
        caller: RequestCaller,
        resident: ResidentSpaceRecords,
        identity: SpaceIdentity,
        tenant: Arc<TenantTransport>,
        operator: Arc<CountingProvider>,
        _ops_root: TempDir,
        _space: Fixture,
    }

    impl ByoRecall {
        fn new() -> Self {
            let space = Fixture::new();
            let published = space.publish(2);
            let identity = published.paths.identity();
            put_generation_content(
                &space,
                &published,
                &recall_keys(None).unwrap(),
                recall_id(1),
                None,
                Some("orchard apple"),
                Some(recall_unit_vector()),
            );
            let resident = space.open(&published);
            let ops_root = TempDir::new().unwrap();
            let operator = Arc::new(CountingProvider::default());
            let tenant = Arc::new(TenantTransport::default());
            let ops = keyed_ops_context_for_tests(operator.clone(), ops_root.path());
            ops.ctx.executor.stores.admit_namespace(NAMESPACE).unwrap();
            let credentials = Arc::new(LlmCredentialAccess::new(
                Arc::new(brain_crypto::load_or_create(ops_root.path()).unwrap()),
                Arc::new(ShardNamespaceDirectory::new(
                    ops.shard.clone(),
                    ops.ctx.executor.stores.catalog().clone(),
                )),
            ));
            let rows: Vec<Vec<f32>> = (0..IDENTITY_PROBE_INPUTS.len())
                .map(|index| {
                    let mut row = vec![0.0; brain_embed::VECTOR_DIM];
                    row[index] = 1.0;
                    row
                })
                .collect();
            let bound = VectorSpaceReference::measure(&rows).unwrap().identity();
            let provider = Arc::new(Provider(bound.to_string()));
            let resolver = StoreTenantEmbedderResolver::new(
                credentials.clone(),
                Arc::new(TenantPool(tenant.clone())),
                bound,
                [20; 16],
                NonZeroUsize::MIN,
                brain_llm::EgressPolicy::Hosted,
            );
            let cue_cache =
                brain_embed::CueCache::new(16 * brain_embed::ENTRY_BYTES as u64, NonZeroUsize::MIN)
                    .unwrap();
            let ctx = ops
                .ctx
                .with_lexical_retriever(space.lexical_retriever())
                .with_llm_credentials(Some(credentials))
                .with_embed_provider_registry(Some(provider.clone()))
                .with_embed_key_probe(Some(provider))
                .with_tenant_embedder_resolver(Some(Arc::new(resolver)))
                .with_cue_cache(Arc::new(cue_cache));
            let caller = RequestCaller::from_scope(
                identity.space(),
                [0; 16],
                [1; 16],
                NAMESPACE.into(),
                u32::MAX,
            )
            .with_confidential_transport();
            Self {
                ctx,
                caller,
                resident,
                identity,
                tenant,
                operator,
                _ops_root: ops_root,
                _space: space,
            }
        }

        async fn register(&self, key: &str, replaced: bool) {
            let response = handle_embed_credential_put(
                EmbedCredentialPutRequest {
                    provider: PROVIDER.into(),
                    api_key: key.into(),
                    act_as: None,
                },
                &self.caller,
                &self.ctx,
            )
            .await
            .unwrap();
            assert_eq!(response.replaced, replaced);
        }

        async fn recall(&self) {
            let request = RecallRequest {
                cue_text: "orchard".into(),
                subject_name: String::new(),
                max_results: 2,
                confidence_threshold: 0.0,
                session_filter: None,
                age_bound_unix_nanos: None,
                as_of_record_time_unix_nanos: None,
                kinds: Vec::new(),
                speaker: None,
                entity: None,
                state: brain_protocol::ops::memory::MemoryListStateWire::Current,
                salience_floor: 0.0,
                include_edges: false,
                include_graph: false,
                include_text: true,
                txn_id: None,
                trace: false,
                act_as: None,
                scope: Default::default(),
                want: None,
                resolved_cell: None,
                claims_cursor: Vec::new(),
                event_operator: None,
                time_window: None,
            };
            let prepared = ResidentRecall::prepare(request, &self.caller, &self.ctx)
                .await
                .unwrap();
            let operation = self.resident.try_read(self.identity).unwrap();
            let response = prepared
                .execute(
                    &operation,
                    QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
                    None,
                    recall_keys,
                )
                .unwrap();
            assert_eq!(response.memories.len(), 1);
            assert_eq!(response.memories[0].memory_id, recall_id(1).raw());
            assert!(response.memories[0].similarity_score > 0.99);
        }

        fn assert_calls(&self, first: usize, rotated: usize) {
            assert_eq!(self.tenant.first.calls(), first, "original tenant provider");
            assert_eq!(
                self.tenant.rotated.calls(),
                rotated,
                "rotated tenant provider"
            );
            assert_eq!(self.operator.calls(), 0, "operator provider");
        }
    }

    #[test]
    fn byo_query_embedding_is_cached() {
        run_in_glommio(|| async {
            let fixture = ByoRecall::new();
            fixture.register(FIRST_KEY, false).await;
            fixture.assert_calls(0, 0);
            fixture.recall().await;
            fixture.assert_calls(1, 0);
            fixture.recall().await;
            fixture.assert_calls(1, 0);
        });
    }

    #[test]
    fn byo_rotation_misses_embed_cache() {
        run_in_glommio(|| async {
            let fixture = ByoRecall::new();
            fixture.register(FIRST_KEY, false).await;
            fixture.recall().await;
            fixture.assert_calls(1, 0);
            fixture.register(ROTATED_KEY, true).await;
            fixture.assert_calls(1, 0);
            fixture.recall().await;
            fixture.assert_calls(1, 1);
            fixture.recall().await;
            fixture.assert_calls(1, 1);
        });
    }
}

#[test]
fn exact_recall_analysis_preserves_results() {
    use brain_ops::handlers::recall::ResidentRecall;
    use brain_protocol::ops::memory::RecallRequest;
    use brain_protocol::{Opcode, ResponseBody};

    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let keys = recall_keys(None).unwrap();
    let rows = [
        (1, "orchard apple"),
        (2, "orchard pear"),
        (3, "orchard plum"),
    ];
    for (slot, text) in rows {
        put_generation_content(
            &fixture,
            &published,
            &keys,
            recall_id(slot),
            None,
            Some(text),
            Some(recall_unit_vector()),
        );
    }
    let written = rows.len() as u64;
    // Recall plans against the generation's published counts: every written row
    // carries a vector, so the vector scan is estimated at `written` rows. The space's
    // term summary is not built here, so the lexical lane is estimated at the row
    // bound for every cue.
    let lexical_estimate = |_: &str| format!("estimated({written})");
    let semantic_estimate = format!("estimated({written})");
    // Limit and hydrate estimate at most a page of the space's rows.
    let page = 2;
    let page_estimate = format!("estimated({})", written.min(page));
    let resident = fixture.open(&published);
    let operation = resident.try_read(identity).unwrap();
    let root = TempDir::new().unwrap();
    let ctx = keyed_ops_context_for_tests(Arc::new(RecallObservationEmbedder), root.path())
        .ctx
        .with_lexical_retriever(fixture.lexical_retriever());
    let caller = brain_ops::RequestCaller::from_scope(
        identity.space(),
        [0; 16],
        [1; 16],
        "recall-observations".into(),
        u32::MAX,
    );

    // RECALL reads salience at its snapshot's time, never the wall clock. The
    // rows were created at the epoch with salience 0.5 and the snapshot's
    // newest record is no later, so they score undecayed: a request floor at
    // their initial salience admits them, and any floor above it drops them.
    const UNDECAYED_SALIENCE: f32 = 0.5;
    let lowest_floor = brain_metadata::space_usage::SALIENCE_FLOOR;
    for (cue, floor, expected_memories) in [
        ("orchard", lowest_floor, 2),
        ("orchard", UNDECAYED_SALIENCE, 2),
        ("orchard", 0.75, 0),
        ("orchard", 1.0, 0),
        ("!!!", lowest_floor, 2),
        (FALLBACK_CUE, lowest_floor, 2),
        ("", lowest_floor, 0),
    ] {
        let execute = |trace| {
            let request = RecallRequest {
                cue_text: cue.into(),
                subject_name: String::new(),
                max_results: page as u32,
                confidence_threshold: 0.0,
                session_filter: Some(vec![u64::from(SessionId::NONE)]),
                age_bound_unix_nanos: None,
                as_of_record_time_unix_nanos: None,
                kinds: Vec::new(),
                speaker: None,
                entity: None,
                state: brain_protocol::ops::memory::MemoryListStateWire::Current,
                salience_floor: floor,
                include_edges: false,
                include_graph: false,
                include_text: true,
                txn_id: None,
                trace,
                act_as: None,
                scope: Default::default(),
                want: None,
                resolved_cell: None,
                claims_cursor: Vec::new(),
                event_operator: None,
                time_window: None,
            };
            let prepared =
                futures_lite::future::block_on(ResidentRecall::prepare(request, &caller, &ctx))
                    .unwrap();
            let response = prepared
                .execute(
                    &operation,
                    QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
                    None,
                    recall_keys,
                )
                .unwrap();
            let encoded = ResponseBody::Recall(response).encode();
            let ResponseBody::Recall(decoded) =
                ResponseBody::decode(Opcode::RecallResp, &encoded).unwrap()
            else {
                panic!("expected RECALL response");
            };
            decoded
        };

        let single_lane = cue == FALLBACK_CUE;
        let plain = execute(false);
        let mut traced = execute(true);
        assert!(plain.trace.is_none());
        let trace = traced.trace.take().unwrap();
        assert_eq!(plain, traced);
        assert_eq!(traced.memories.len(), expected_memories);
        for (index, hit) in traced.memories.iter().enumerate() {
            assert_eq!(hit.memory_id, recall_id(index as u64 + 1).raw());
            assert_eq!(hit.text, ["orchard apple", "orchard pear"][index]);
            if single_lane {
                assert_eq!(hit.similarity_score, 0.0);
            } else {
                assert!(hit.similarity_score > 0.99);
            }
            assert!(hit.fused_score > 0.0);
        }

        let (_, operators) = trace.retrievers[0].status_detail.split_once(" | ").unwrap();
        let mut tokens = operators.split_ascii_whitespace();
        assert_eq!(tokens.next(), Some("operators"));
        let observations: std::collections::HashMap<_, _> =
            tokens.map(|token| token.split_once(':').unwrap()).collect();
        if cue.is_empty() {
            assert!(observations.is_empty());
            continue;
        }
        let assert_measurement = |name: &str, expected: &str, rows, candidates, bytes| {
            let (estimate, values) = observations[name].split_once(':').unwrap();
            assert_eq!(estimate, expected, "{name}");
            let values: Vec<u64> = values
                .split(',')
                .map(|value| value.parse().unwrap())
                .collect();
            assert_eq!(values.len(), 5);
            assert_eq!(
                (values[0], values[1], values[3], values[4]),
                (rows, candidates, bytes, 0),
                "{name}"
            );
        };
        // The salience floor is not a row filter: ranking weighs each fused hit
        // and drops those whose salience at the snapshot time is below it.
        let accepted = written;
        let weighed = if floor > UNDECAYED_SALIENCE {
            0
        } else {
            accepted
        };
        let lexical = if cue == "!!!" { 0 } else { accepted };
        let lexical_estimate = lexical_estimate(cue);
        if cue == "!!!" {
            assert_measurement("lexical-access", &lexical_estimate, 0, 0, 0);
            assert_measurement("lexical-filter", "unknown", 0, 0, 0);
        } else {
            assert_measurement("lexical-access", &lexical_estimate, written, lexical, 0);
            assert_measurement("lexical-filter", "unknown", accepted, written, 0);
        }
        if single_lane {
            assert!(!observations.contains_key("semantic-access"));
            assert!(!observations.contains_key("semantic-filter"));
            assert!(!observations.contains_key("fuse"));
            assert_measurement("single-lane-rrf", "unknown", weighed, lexical, 0);
        } else {
            assert_measurement("semantic-access", &semantic_estimate, written, accepted, 0);
            assert_measurement("semantic-filter", "unknown", accepted, written, 0);
            assert_measurement("fuse", "unknown", weighed, accepted + lexical, 0);
        }
        assert_measurement(
            "limit",
            &page_estimate,
            expected_memories as u64,
            weighed,
            0,
        );
        assert_measurement(
            "hydrate",
            &page_estimate,
            expected_memories as u64,
            expected_memories as u64,
            traced
                .memories
                .iter()
                .map(|hit| {
                    let exchange_bytes = hit
                        .exchange
                        .iter()
                        .map(|turn| turn.text.len())
                        .sum::<usize>();
                    (hit.text.len() + exchange_bytes) as u64
                })
                .sum(),
        );
    }
}

#[test]
fn exact_recall_hydrates_reference_edges_without_ranking_their_peers() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let keys = recall_keys(None).unwrap();
    let top = recall_id(1);
    let direct_second = recall_id(2);
    let direct_third = recall_id(3);
    let below_seeds = recall_id(4);
    let outgoing = recall_id(5);
    let incoming = recall_id(6);
    let forbidden = recall_id(7);
    for (id, text) in [
        (top, "orchard top"),
        (direct_second, "orchard second"),
        (direct_third, "orchard third"),
        (below_seeds, "orchard fourth"),
        (outgoing, "unmatched outgoing"),
        (incoming, "unmatched incoming"),
        (forbidden, "unmatched destination"),
    ] {
        put_generation_content(&fixture, &published, &keys, id, None, Some(text), None);
    }
    seed_recall_edges(&fixture, &published, top, [NodeRef::Memory(outgoing)]);
    seed_recall_edges(&fixture, &published, incoming, [NodeRef::Memory(top)]);
    seed_recall_edges(
        &fixture,
        &published,
        below_seeds,
        [NodeRef::Memory(forbidden)],
    );
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let query = RecallFixtureQuery {
        include_edges: true,
        include_graph: true,
        limit: 8,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let (hits, metrics) = query
        .execute(operation, &query.plan(identity), |_| true, recall_keys)
        .unwrap()
        .into_parts();
    let (ids, pages): (Vec<_>, Vec<_>) = hits
        .into_iter()
        .map(|hit| {
            let (_, _, rank, edges) = hit.into_parts();
            (rank.id, edges.unwrap())
        })
        .unzip();
    assert_eq!(
        ids,
        [top, direct_second, direct_third, below_seeds].map(RankedItemId::Memory)
    );
    let mut pages = pages.into_iter();
    assert_eq!(pages.next().unwrap().rows[0].1, outgoing);
    assert!(pages.nth(1).unwrap().rows.is_empty());
    assert_eq!(pages.next().unwrap().rows[0].1, forbidden);
    let metrics = metrics.unwrap();
    assert!(metrics.graph_only().is_empty());
    assert!(metrics.fusion_details().iter().all(|hit| {
        hit.contributing
            .iter()
            .all(|entry| entry.retriever == Retriever::Lexical)
    }));
}

#[test]
fn exact_recall_without_include_graph_is_unchanged() {
    let fixture = Fixture::new();
    let mut outcomes = Vec::new();
    for (number, with_edges) in [(2, false), (4, true)] {
        let published = fixture.publish(number);
        let identity = published.paths.identity();
        let keys = recall_keys(None).unwrap();
        let ids = [recall_id(1), recall_id(2), recall_id(3)];
        for (index, id) in ids.iter().enumerate() {
            put_generation_content(
                &fixture,
                &published,
                &keys,
                *id,
                None,
                Some(&format!("orchard {index}")),
                None,
            );
        }
        if with_edges {
            seed_recall_edges(&fixture, &published, ids[0], [NodeRef::Memory(ids[1])]);
        }
        let resident = fixture.open(&published);
        let operation_write = resident.try_write(identity).unwrap();
        let operation = operation_write.resident();
        let query = RecallFixtureQuery::lexical("orchard");
        let (hits, metrics) = query
            .execute(operation, &query.plan(identity), |_| true, recall_keys)
            .unwrap()
            .into_parts();
        let metrics = metrics.unwrap();
        outcomes.push((
            hits.into_iter()
                .map(|hit| hit.into_parts().2)
                .collect::<Vec<_>>(),
            metrics
                .lanes()
                .map(|(retriever, _)| retriever)
                .collect::<Vec<_>>(),
            metrics.graph_only().to_vec(),
            metrics.fusion().unwrap().counts(),
        ));
    }
    let (left, right) = (&outcomes[0], &outcomes[1]);
    assert_eq!(
        left.0
            .iter()
            .map(|item| (item.id, item.fused_score, recall_contributions(item)))
            .collect::<Vec<_>>(),
        right
            .0
            .iter()
            .map(|item| (item.id, item.fused_score, recall_contributions(item)))
            .collect::<Vec<_>>()
    );
    assert_eq!(left.1, right.1);
    assert!(left.2.is_empty() && right.2.is_empty());
    assert_eq!(left.3, right.3);
}

#[test]
fn exact_recall_graph_fanout_does_not_limit_returned_reference_edges() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let anchor = seed_recall_reference_peers(&fixture, &published, 3);
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let query = RecallFixtureQuery {
        include_edges: true,
        include_graph: true,
        graph_fanout: 1,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let output = query
        .execute(operation, &query.plan(identity), |_| true, recall_keys)
        .unwrap();
    let (rows, total) = hit_edges(output, anchor);
    assert_eq!(total, 3);
    assert_eq!(
        rows.iter().map(|(_, peer, _)| *peer).collect::<Vec<_>>(),
        (2..=4).map(recall_id).collect::<Vec<_>>()
    );
}

#[test]
fn exact_recall_graph_interrupts_without_partial_results() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    seed_recall_event(&fixture, &published, 1);
    let peer = recall_id(2);
    let vector = recall_unit_vector();
    let inventory_keys = recall_keys(None).unwrap();
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let query = event_graph_query(&vector);
    let cancelled = Arc::new(AtomicBool::new(false));
    let result = operation.execute_exact_recall(
        &query.plan(identity),
        QueryDeadline::new(recall_fixture_deadline(), Arc::clone(&cancelled)),
        event_graph_inputs(query, &inventory_keys),
        |row| {
            if row.memory_id() == peer {
                cancelled.store(true, Ordering::Relaxed);
            }
            true
        },
        recall_keys,
        true,
    );
    assert!(matches!(
        result,
        Err(QueryExecutionError::Interrupted(
            QueryInterrupted::Cancelled
        ))
    ));
}

#[test]
fn overlay_recall_matches_post_commit_ranking() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let keys = recall_keys(None).unwrap();
    let committed = [
        (1, "orchard orchard orchard"),
        (2, "orchard grove"),
        (3, "orchard"),
    ];
    let vector = recall_unit_vector();
    for (slot, text) in committed {
        put_generation_content(
            &fixture,
            &published,
            &keys,
            recall_id(slot),
            None,
            Some(text),
            Some(vector),
        );
    }
    let model = resident_memory_row(&published, recall_id(1), 20).embedding_model_fp;
    let mut query = RecallFixtureQuery::lexical("orchard grove");
    query.vector = Some((model, &vector));
    query.limit = 8;
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();

    let pending = [(30, "orchard grove buffered"), (31, "orchard")];
    let mut inputs = query.inputs();
    for (slot, text) in pending {
        let id = recall_id(slot);
        let mut row = resident_memory_row(&published, id, 20);
        row.text_size = text.len() as u32;
        inputs
            .overlay_encode(row, text.to_owned(), vector, Vec::new(), None)
            .unwrap();
    }
    inputs.overlay_tombstone(recall_id(3)).unwrap();
    let mut overlay_query = query;
    overlay_query.overlay = true;
    let (overlay_hits, _) = overlay_query
        .execute_with_inputs(operation, &overlay_query.plan(identity), inputs)
        .unwrap()
        .into_parts();
    let overlay_ids: Vec<_> = overlay_hits
        .into_iter()
        .map(|hit| {
            let (row, text, rank, _) = hit.into_parts();
            if let Some((_, expected)) = pending
                .iter()
                .find(|(slot, _)| *slot == row.memory_id().slot())
            {
                assert_eq!(text, *expected);
            }
            rank.id
        })
        .collect();
    assert!(!overlay_ids.contains(&RankedItemId::Memory(recall_id(3))));

    drop(operation_write);
    drop(resident);
    for (slot, text) in pending {
        put_generation_content(
            &fixture,
            &published,
            &keys,
            recall_id(slot),
            None,
            Some(text),
            Some(vector),
        );
    }
    let db = fixture.pin(&published).open_clean(cache()).unwrap();
    let txn = db.write_txn().unwrap();
    {
        let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let mut dead = memories
            .get(recall_id(3).to_be_bytes())
            .unwrap()
            .unwrap()
            .value();
        dead.set_flag(memory_flags::ACTIVE, false);
        dead.tombstoned_at_unix_nanos = Some(2000);
        memories.insert(recall_id(3).to_be_bytes(), &dead).unwrap();
        let scope = RowScope::new(dead.namespace(), dead.space_id());
        MemoryVersion::publish(
            &mut VersionWriter::open(&txn, scope).unwrap(),
            next_fixture_record(&db, scope),
            &dead,
        )
        .unwrap();
    }
    // A committed forget takes the memory's postings out of the corpus, as the
    // overlay's tombstone does for the pending read.
    brain_metadata::tables::lexical_postings::remove_memory(&txn, recall_id(3)).unwrap();
    txn.commit().unwrap();
    drop(db);
    let committed_query = query;
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let committed_ids: Vec<_> = committed_query
        .execute(
            operation,
            &committed_query.plan(identity),
            |_| true,
            recall_keys,
        )
        .unwrap()
        .into_parts()
        .0
        .into_iter()
        .map(|hit| hit.into_parts().2.id)
        .collect();
    assert_eq!(overlay_ids, committed_ids);
    assert!(!committed_ids.contains(&RankedItemId::Memory(recall_id(3))));
}

#[test]
fn overlay_bm25_stats_leave_committed_stats_unchanged() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    seed_recall_document_rows(
        &fixture,
        &published,
        [(1, "orchard orchard"), (2, "orchard grove"), (3, "")],
        |_| None,
    );
    let query = RecallFixtureQuery::lexical("orchard grove");
    let overlay_query = RecallFixtureQuery {
        overlay: true,
        ..query
    };
    let mut inputs = overlay_query.inputs();
    let pending = [(4, "orchard orchard orchard grove"), (5, "meadow"), (6, "")];
    for (slot, text) in pending.into_iter().chain([(7, "orchard grove")]) {
        let mut row = resident_memory_row(&published, recall_id(slot), 20);
        row.text_size = text.len().try_into().unwrap();
        inputs
            .overlay_encode(row, text.into(), recall_unit_vector(), Vec::new(), None)
            .unwrap();
    }
    for slot in [1, 3, 7] {
        inputs.overlay_tombstone(recall_id(slot)).unwrap();
    }
    let scores = |result: ExactRecallOutput| {
        result
            .into_parts()
            .0
            .into_iter()
            .map(|hit| {
                let (_, _, rank, _) = hit.into_parts();
                (rank.id, recall_contributions(&rank))
            })
            .collect::<Vec<_>>()
    };
    let committed = || {
        let resident = fixture.open(&published);
        let write = resident.try_write(identity).unwrap();
        scores(
            query
                .execute(
                    write.resident(),
                    &query.plan(identity),
                    |_| true,
                    recall_keys,
                )
                .unwrap(),
        )
    };
    let before = committed();
    let overlay = {
        let resident = fixture.open(&published);
        let write = resident.try_write(identity).unwrap();
        scores(
            overlay_query
                .execute_with_inputs(write.resident(), &overlay_query.plan(identity), inputs)
                .unwrap(),
        )
    };
    assert_eq!(committed(), before);

    seed_recall_document_rows(&fixture, &published, pending, |_| None);
    let db = fixture.pin(&published).open_clean(cache()).unwrap();
    let txn = db.write_txn().unwrap();
    for slot in [1, 3] {
        brain_metadata::remove_lexical_postings(&txn, recall_id(slot)).unwrap();
    }
    txn.commit().unwrap();
    drop(db);
    let after = committed();
    assert_eq!(overlay, after);
    assert_eq!(after.len(), 2);
    let score_for_survivor = |hits: &[(RankedItemId, Vec<RecallContribution>)]| {
        hits.iter()
            .find(|(id, _)| *id == RankedItemId::Memory(recall_id(2)))
            .unwrap()
            .1[0]
            .2
    };
    assert_ne!(score_for_survivor(&before), score_for_survivor(&after));
}

#[test]
fn overlay_recall_interrupts_without_partial_results() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    seed_recall_documents(&fixture, &published, 1..=3, "orchard");
    let vector = recall_unit_vector();
    let mut query = RecallFixtureQuery::lexical("orchard");
    query.vector = Some(([3; 16], &vector));
    query.overlay = true;
    let plan = query.plan(identity);
    let pending_ids = [recall_id(100), recall_id(101)];
    let mut inputs = query.inputs();
    for id in pending_ids {
        let mut row = resident_memory_row(&published, id, 20);
        row.text_size = 7;
        row.embedding_model_fp = [3; 16];
        inputs
            .overlay_encode(row, "orchard".into(), vector, Vec::new(), None)
            .unwrap();
    }
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let cancelled = Arc::new(AtomicBool::new(false));
    let seen = Arc::new(AtomicUsize::new(0));
    let cancel = Arc::clone(&cancelled);
    let seen_rows = Arc::clone(&seen);
    let result = operation.execute_exact_recall(
        &plan,
        QueryDeadline::new(recall_fixture_deadline(), cancelled),
        inputs,
        move |row| {
            if pending_ids.contains(&row.memory_id()) {
                seen_rows.fetch_add(1, Ordering::AcqRel);
                cancel.store(true, Ordering::Release);
            }
            true
        },
        recall_keys,
        true,
    );
    assert!(matches!(
        result,
        Err(QueryExecutionError::Interrupted(
            QueryInterrupted::Cancelled
        ))
    ));
    let visited = seen.load(Ordering::Acquire);
    assert!(visited >= 1 && visited < pending_ids.len());
}

#[test]
fn overlay_recall_sees_buffered_encode_link_unlink_forget() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let tombstoned = recall_id(1);
    seed_recall_documents(&fixture, &published, 1..=1, "orchard committed");
    let vector = recall_unit_vector();
    let mut query = RecallFixtureQuery::lexical("orchard");
    query.overlay = true;
    let id = recall_id(2);
    let text = "orchard pending";
    let mut row = resident_memory_row(&published, id, 20);
    row.text_size = text.len() as u32;
    let mut inputs = query.inputs();
    inputs
        .overlay_encode(row, text.to_owned(), vector, Vec::new(), None)
        .unwrap();
    inputs.overlay_tombstone(tombstoned).unwrap();
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let hits = query
        .execute_with_inputs(operation, &query.plan(identity), inputs)
        .unwrap()
        .into_parts()
        .0;
    let ids: Vec<_> = hits.into_iter().map(|hit| hit.into_parts().2.id).collect();
    assert!(ids.contains(&RankedItemId::Memory(id)));
    assert!(!ids.contains(&RankedItemId::Memory(tombstoned)));
}

#[test]
fn overlay_recall_hydrates_pending_and_inline_links() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let seed = recall_id(1);
    let reached = recall_id(2);
    put_generation_content(
        &fixture,
        &published,
        &recall_keys(None).unwrap(),
        seed,
        None,
        Some("orchard direct"),
        None,
    );
    let query = RecallFixtureQuery {
        include_edges: true,
        include_graph: true,
        overlay: true,
        limit: 8,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let mut inputs = query.inputs();
    let mut pending_row = resident_memory_row(&published, reached, 20);
    pending_row.text_size = "unmatched graph peer".len() as u32;
    inputs
        .overlay_encode(
            pending_row,
            "unmatched graph peer".into(),
            recall_unit_vector(),
            Vec::new(),
            None,
        )
        .unwrap();
    inputs
        .overlay_link(seed, EdgeKind::References, reached, 0.7)
        .unwrap();
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let (hits, metrics) = query
        .execute_with_inputs(operation, &query.plan(identity), inputs)
        .unwrap()
        .into_parts();
    assert_eq!(hits.len(), 1);
    let (row, _, _, edges) = hits.into_iter().next().unwrap().into_parts();
    assert_eq!(row.memory_id(), seed);
    let edges = edges.expect("edges requested");
    assert_eq!(edges.total, 1);
    let [(kind, peer, edge)] = edges.rows.as_slice() else {
        panic!("one pending edge");
    };
    assert_eq!(
        (*kind, *peer, edge.weight),
        (EdgeKind::References, reached, 0.7)
    );
    let metrics = metrics.expect("analyzed recall");
    let (_, _, observation) = metrics
        .observations()
        .find(|(name, _, _)| *name == "txn-overlay")
        .expect("transaction overlay operator");
    let counts = observation.expect("measured overlay work").counts();
    assert_eq!((counts.rows(), counts.candidates()), (2, 1));

    let mut unlinked = query.inputs();
    unlinked
        .overlay_link(seed, EdgeKind::References, reached, 0.7)
        .unwrap();
    unlinked
        .overlay_unlink(seed, EdgeKind::References, reached)
        .unwrap();
    let output = query
        .execute_with_inputs(operation, &query.plan(identity), unlinked)
        .unwrap();
    assert_eq!(hit_edges(output, seed), (Vec::new(), 0));

    let pending = recall_id(3);
    let mut row = resident_memory_row(&published, pending, 20);
    row.text_size = "orchard inline peer".len() as u32;
    let mut inline = query.inputs();
    inline
        .overlay_encode(
            row,
            "orchard inline peer".into(),
            recall_unit_vector(),
            vec![(EdgeKind::References, seed, 0.7)],
            None,
        )
        .unwrap();
    let output = query
        .execute_with_inputs(operation, &query.plan(identity), inline)
        .unwrap();
    assert_eq!(
        hit_edges(output, pending),
        (vec![(EdgeKind::References, seed, 0.7)], 1)
    );
}

#[test]
fn overlay_recall_hydration_drops_unlinked_and_tombstoned_peers() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let seed = recall_id(1);
    let unlinked = recall_id(2);
    let tombstoned = recall_id(3);
    let keys = recall_keys(None).unwrap();
    for (id, text) in [
        (seed, "orchard direct"),
        (unlinked, "unmatched unlink"),
        (tombstoned, "unmatched tombstone"),
    ] {
        put_generation_content(&fixture, &published, &keys, id, None, Some(text), None);
    }
    seed_recall_edges(
        &fixture,
        &published,
        seed,
        [NodeRef::Memory(unlinked), NodeRef::Memory(tombstoned)],
    );
    let live = recall_id(4);
    put_generation_content(
        &fixture,
        &published,
        &keys,
        live,
        None,
        Some("unmatched live"),
        None,
    );
    let query = RecallFixtureQuery {
        include_edges: true,
        include_graph: true,
        overlay: true,
        limit: 8,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let mut inputs = query.inputs();
    inputs
        .overlay_unlink(seed, EdgeKind::References, unlinked)
        .unwrap();
    inputs
        .overlay_link(seed, EdgeKind::References, tombstoned, 0.5)
        .unwrap();
    inputs.overlay_tombstone(tombstoned).unwrap();
    inputs
        .overlay_link(seed, EdgeKind::References, live, 0.5)
        .unwrap();
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let hits = query
        .execute_with_inputs(operation, &query.plan(identity), inputs)
        .unwrap()
        .into_parts()
        .0;
    let mut ids = Vec::new();
    let mut seed_edges = None;
    for hit in hits {
        let parts = hit.into_parts();
        ids.push(parts.2.id);
        if parts.2.id == RankedItemId::Memory(seed) {
            seed_edges = parts.3;
        }
    }
    assert_eq!(ids, vec![RankedItemId::Memory(seed)]);
    let edges = seed_edges.unwrap();
    let returned: Vec<_> = edges.rows.iter().map(|(_, peer, _)| *peer).collect();
    assert_eq!(edges.total, returned.len() as u64);
    assert!(returned.contains(&live));
    assert!(!returned.contains(&unlinked) && !returned.contains(&tombstoned));
    let mut foreign_inputs = query.inputs();
    foreign_inputs
        .overlay_link(seed, EdgeKind::References, recall_id(99), 0.5)
        .unwrap();
    assert!(matches!(
        query.execute_with_inputs(operation, &query.plan(identity), foreign_inputs),
        Err(QueryExecutionError::Records(
            ResidentSpaceRecordsError::MemoryOwnerMismatch
        ))
    ));
}

#[test]
fn overlay_recall_refuses_combined_edge_page_over_budget() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let seed = recall_id(1);
    put_generation_content(
        &fixture,
        &published,
        &recall_keys(None).unwrap(),
        seed,
        None,
        Some("orchard direct"),
        None,
    );
    let graph_keys = recall_keys(None).unwrap();
    for slot in 2..=4 {
        put_generation_content(
            &fixture,
            &published,
            &graph_keys,
            recall_id(slot),
            None,
            Some("unmatched peer"),
            None,
        );
    }
    seed_recall_edges(
        &fixture,
        &published,
        seed,
        (2..=4).map(|slot| NodeRef::Memory(recall_id(slot))),
    );
    let edge_query = RecallFixtureQuery {
        include_edges: true,
        overlay: true,
        limit: 8,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let mut edge_inputs = edge_query.inputs().with_returned_edges(5);
    for slot in 300..=302 {
        let id = recall_id(slot);
        let mut row = resident_memory_row(&published, id, 20);
        row.text_size = 4;
        edge_inputs
            .overlay_encode(row, "peer".into(), recall_unit_vector(), Vec::new(), None)
            .unwrap();
        edge_inputs
            .overlay_link(seed, EdgeKind::References, id, 0.5)
            .unwrap();
    }
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let result = edge_query.execute_with_inputs(operation, &edge_query.plan(identity), edge_inputs);
    assert_records_refusal(result, |error| {
        assert!(matches!(
            error,
            ResidentSpaceRecordsError::SearchBudget {
                resource: "response edge",
                limit: 5
            }
        ));
    });
}

#[test]
fn overlay_recall_refuses_committed_id() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let committed = recall_id(1);
    put_generation_content(
        &fixture,
        &published,
        &recall_keys(None).unwrap(),
        committed,
        None,
        Some("orchard direct"),
        None,
    );
    let query = RecallFixtureQuery {
        overlay: true,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let mut inputs = query.inputs();
    let mut row = resident_memory_row(&published, committed, 20);
    row.text_size = "orchard again".len() as u32;
    inputs
        .overlay_encode(
            row,
            "orchard again".into(),
            recall_unit_vector(),
            Vec::new(),
            None,
        )
        .unwrap();
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let result = query.execute_with_inputs(operation, &query.plan(identity), inputs);
    assert!(matches!(
        result,
        Err(QueryExecutionError::InvalidRecallPlan)
    ));
}

#[test]
fn overlay_recall_pending_link_duplicate_counts_once() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let seed = recall_id(1);
    let keys = recall_keys(None).unwrap();
    put_generation_content(
        &fixture,
        &published,
        &keys,
        seed,
        None,
        Some("orchard direct"),
        None,
    );
    let last = 3;
    for slot in 2..=last {
        put_generation_content(
            &fixture,
            &published,
            &keys,
            recall_id(slot),
            None,
            Some("unmatched peer"),
            None,
        );
    }
    seed_recall_edges(
        &fixture,
        &published,
        seed,
        (2..=last).map(|slot| NodeRef::Memory(recall_id(slot))),
    );
    let query = RecallFixtureQuery {
        include_edges: true,
        overlay: true,
        limit: 8,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let mut inputs = query.inputs();
    inputs
        .overlay_link(seed, EdgeKind::References, recall_id(2), 0.5)
        .unwrap();
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let output = query
        .execute_with_inputs(operation, &query.plan(identity), inputs)
        .unwrap();
    let (rows, total) = hit_edges(output, seed);
    assert_eq!(total, 2);
    assert_eq!(
        rows.iter().map(|(_, peer, _)| *peer).collect::<Vec<_>>(),
        [recall_id(2), recall_id(3)]
    );
}

#[test]
fn overlay_recall_refuses_pending_edge_page_over_budget() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let seed = recall_id(1);
    put_generation_content(
        &fixture,
        &published,
        &recall_keys(None).unwrap(),
        seed,
        None,
        Some("orchard direct"),
        None,
    );
    let query = RecallFixtureQuery {
        include_edges: true,
        overlay: true,
        limit: 8,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let mut inputs = query.inputs().with_returned_edges(2);
    for slot in 2..=4 {
        let id = recall_id(slot);
        let mut row = resident_memory_row(&published, id, 20);
        row.text_size = 4;
        inputs
            .overlay_encode(row, "peer".into(), recall_unit_vector(), Vec::new(), None)
            .unwrap();
        inputs
            .overlay_link(seed, EdgeKind::References, id, 0.5)
            .unwrap();
    }
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    assert_records_refusal(
        query.execute_with_inputs(operation, &query.plan(identity), inputs),
        |error| assert_recall_budget(error, "response edge", 2),
    );
}

#[test]
fn exact_recall_hydrated_edges_refuse_a_missing_peer() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let anchor = recall_id(1);
    let peer = recall_id(2);
    let keys = recall_keys(None).unwrap();
    put_generation_content(
        &fixture,
        &published,
        &keys,
        anchor,
        None,
        Some("orchard seed"),
        None,
    );
    seed_recall_edges(&fixture, &published, anchor, [NodeRef::Memory(peer)]);
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let query = RecallFixtureQuery {
        include_graph: true,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let (hits, _) = query
        .execute(operation, &query.plan(identity), |_| true, recall_keys)
        .unwrap()
        .into_parts();
    assert_eq!(hits.len(), 1);
    let hydration = RecallFixtureQuery {
        include_edges: true,
        ..query
    };
    assert_recall_refusal(operation, identity, hydration, recall_keys, |error| {
        assert!(matches!(
            error,
            ResidentSpaceRecordsError::MemoryOwnerMismatch
        ))
    });
    drop(operation_write);

    let fixture = Fixture::new();
    let published = fixture.publish(4);
    let identity = published.paths.identity();
    let anchor = recall_id(1);
    let inactive = recall_id(2);
    put_generation_content(
        &fixture,
        &published,
        &keys,
        anchor,
        None,
        Some("orchard seed"),
        None,
    );
    put_generation_content(
        &fixture,
        &published,
        &keys,
        inactive,
        None,
        Some("other"),
        None,
    );
    let mut row = resident_memory_row(&published, inactive, 20);
    row.set_flag(memory_flags::ACTIVE, false);
    populate_resident_memories(&fixture, &published, &[(inactive, row)]);
    seed_recall_edges(&fixture, &published, anchor, [NodeRef::Memory(inactive)]);
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let (hits, _) = query
        .execute(operation, &query.plan(identity), |_| true, recall_keys)
        .unwrap()
        .into_parts();
    assert!(hits
        .into_iter()
        .all(|hit| hit.into_parts().2.id != RankedItemId::Memory(inactive)));
}

#[test]
fn exact_recall_trace_reports_selected_items_and_bounded_diagnostics() {
    for unrelated_rows in [0, 128] {
        assert_exact_recall_trace_detail(unrelated_rows);
    }
}

fn assert_exact_recall_trace_detail(unrelated_rows: u64) {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let keys = recall_keys(None).unwrap();
    let vector = recall_unit_vector();
    let mut weak = [0.0; brain_core::VECTOR_DIM];
    weak[1] = 1.0;
    let rejected = recall_id(81);
    seed_recall_documents(&fixture, &published, 3..=80, "orchard");
    for (slot, text, embedding) in [
        (1, "orchard", vector),
        (2, "orchard", vector),
        (81, "orchard", vector),
        (82, "ocean", weak),
    ] {
        put_generation_content(
            &fixture,
            &published,
            &keys,
            recall_id(slot),
            None,
            Some(text),
            Some(embedding),
        );
    }

    seed_recall_documents(&fixture, &published, 83..=82 + unrelated_rows, "meadow");

    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let query = RecallFixtureQuery {
        vector: Some(([20; 16], &vector)),
        limit: 4,
        threshold: 0.9,
        predicate: RowPredicateSummary::Filtered,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let plan = query.plan(identity);
    let lexical_score = fixture_single_occurrence_bm25(82 + unrelated_rows, 81, 1, 1.0);
    let expected: Vec<_> = (1..=80)
        .map(|slot| RankedItemId::Memory(recall_id(slot)))
        .collect();
    for capture_trace in [true, false] {
        let (hits, metrics) = operation
            .execute_exact_recall(
                &plan,
                QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
                query.inputs(),
                |row| row.memory_id() != rejected,
                recall_keys,
                capture_trace,
            )
            .unwrap()
            .into_parts();
        assert_eq!(
            hits.into_iter()
                .map(|hit| hit.into_parts().2.id)
                .collect::<Vec<_>>(),
            expected[..query.limit],
        );
        assert_eq!(metrics.is_some(), capture_trace);
        if let Some(metrics) = metrics {
            let lexical = metrics.lexical().unwrap();
            assert_eq!(lexical.predicate_rejections(), 1);
            assert_eq!(lexical.posting_entries(), 81);
            assert_eq!(lexical.candidates().len(), 64);
            assert!(
                lexical
                    .candidates()
                    .iter()
                    .all(|candidate| candidate.snippet.as_deref() == Some("orchard")),
                "every lexical candidate, returned or not, carries its text"
            );
            let semantic = metrics.semantic().unwrap();
            assert_eq!(semantic.predicate_rejections(), 1);
            assert_eq!(semantic.confidence_rejections(), 1);
            assert!(semantic
                .candidates()
                .iter()
                .all(|candidate| candidate.snippet.as_deref() == Some("orchard")));
            assert_eq!(metrics.fusion().unwrap().counts().candidates(), 80);
            assert_eq!(metrics.limit().unwrap().counts().candidates(), 4);
            assert_eq!(
                metrics.dropped_by_limit(),
                &expected[query.limit..query.limit + 64]
            );
            let trace = metrics.diagnostics().multihop.as_ref().unwrap();
            let ranks = trace.ranks.as_ref().unwrap();
            let fused: Vec<_> = ranks
                .rows
                .iter()
                .filter_map(|row| Some((row.fused_rank?, row.memory_id)))
                .collect();
            assert_eq!(
                fused,
                (1..=12)
                    .map(|rank| (rank, recall_id(u64::from(rank)).raw()))
                    .collect::<Vec<_>>()
            );
            assert!(ranks.truncated);
            assert_eq!(metrics.fusion_details().len(), query.limit);
            for (index, (item, id)) in metrics
                .fusion_details()
                .iter()
                .zip(&expected[..query.limit])
                .enumerate()
            {
                assert_eq!(item.id, *id);
                let rank = index as u32 + 1;
                let mut contributions = vec![(Retriever::Lexical, rank, lexical_score)];
                if rank <= 2 {
                    contributions.insert(0, (Retriever::Semantic, rank, 1.0));
                }
                assert_recall_contributions(item, &contributions);
            }
        }
    }
}

#[test]
fn exact_recall_refuses_missing_key_and_foreign_edge_peer() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let sibling = fixture.publish(4);
    let identity = published.paths.identity();
    let anchor = recall_id(1);
    let peer = recall_id(2);
    let vector = recall_unit_vector();
    put_generation_content(
        &fixture,
        &published,
        &recall_keys(None).unwrap(),
        anchor,
        None,
        Some("orchard"),
        Some(vector),
    );
    seed_recall_documents(&fixture, &sibling, 2..=2, "sibling peer");
    seed_recall_edges(&fixture, &published, anchor, [NodeRef::Memory(peer)]);
    let bystander = fixture.open(&sibling);
    let sibling_use_write = bystander.try_write(sibling.paths.identity()).unwrap();
    let sibling_use = sibling_use_write.resident();
    assert_eq!(
        sibling_use.memory_get(peer).unwrap().unwrap().space_id(),
        sibling.paths.identity().space()
    );

    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let query = RecallFixtureQuery {
        include_edges: true,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let semantic = RecallFixtureQuery {
        vector: Some(([20; 16], &vector)),
        ..RecallFixtureQuery::lexical("")
    };
    let missing_keys = |_| {
        let mut keys = recall_keys(None)?;
        keys.destroy_space();
        Ok(keys)
    };
    assert_recall_refusal(operation, identity, semantic, missing_keys, |error| {
        assert!(
            matches!(
                error,
                ResidentSpaceRecordsError::Payload(MemoryPayloadError::NoSpaceKey)
            ),
            "{error:?}"
        );
    });
    let owner_mismatch = |error| {
        assert!(
            matches!(error, ResidentSpaceRecordsError::MemoryOwnerMismatch),
            "{error:?}"
        );
    };
    assert_recall_refusal(operation, identity, query, recall_keys, owner_mismatch);
    drop(operation_write);
    assert!(resident.begin_close().try_close().is_ok());

    let foreign_row = sibling_use.memory_get(peer).unwrap().unwrap();
    populate_resident_memories(&fixture, &published, &[(peer, foreign_row)]);
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    assert_recall_refusal(operation, identity, semantic, recall_keys, owner_mismatch);
}

#[test]
fn exact_recall_scans_every_row_at_any_space_size_and_refuses_response_edge_overflows() {
    let fixture = Fixture::new();
    let vector = recall_unit_vector();
    let semantic = RecallFixtureQuery {
        vector: Some(([20; 16], &vector)),
        ..RecallFixtureQuery::lexical("")
    };
    for rows in [4096, 4097] {
        let published = fixture.publish(if rows == 4096 { 2 } else { 4 });
        let identity = published.paths.identity();
        let rows_to_seed: Vec<_> = (1..=rows)
            .map(recall_id)
            .map(|id| (id, resident_memory_row(&published, id, 21)))
            .collect();
        populate_resident_memories(&fixture, &published, &rows_to_seed);
        let resident = fixture.open(&published);
        let operation_write = resident.try_write(identity).unwrap();
        let operation = operation_write.resident();
        let no_keys = |_| panic!("model exclusion must precede key lookup");
        let (hits, metrics) = semantic
            .execute(operation, &semantic.plan(identity), |_| true, no_keys)
            .unwrap()
            .into_parts();
        assert!(hits.is_empty());
        assert_eq!(metrics.unwrap().semantic().unwrap().rows_visited(), rows);
    }

    let anchor = recall_id(1);
    let published = fixture.publish(8);
    let identity = published.paths.identity();
    seed_recall_documents(&fixture, &published, 1..=1, "orchard");
    // Edge quota must refuse before checking the missing peers.
    seed_recall_edges(
        &fixture,
        &published,
        anchor,
        (2..=4098).map(|slot| NodeRef::Memory(recall_id(slot))),
    );
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let edges = RecallFixtureQuery {
        include_edges: true,
        ..RecallFixtureQuery::lexical("orchard")
    };
    assert_recall_refusal(operation, identity, edges, recall_keys, |error| {
        assert_recall_budget(error, "response edge", 4096);
    });
}

/// The lexical lane's candidate row in a recall trace.
fn lexical_candidate_row(metrics: &ExactRecallMetrics) -> RecallTraceLaneBudget {
    metrics
        .diagnostics()
        .multihop
        .as_ref()
        .and_then(|trace| trace.lanes.as_ref())
        .expect("lane trace")
        .rows
        .iter()
        .find(|row| {
            row.lane == RecallTraceLane::MemoryLexical
                && row.backend == Some(TraceReadBackend::NativePostings)
                && row.work == RecallTraceWork::Candidates
        })
        .cloned()
        .expect("lexical candidate row")
}

#[test]
fn a_cue_matching_more_memories_than_the_lexical_budget_returns_its_best_matches_flagged_truncated()
{
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    // The best match is read last: it repeats the cue term.
    let best = 65_538;
    seed_recall_document_rows(
        &fixture,
        &published,
        (1..best)
            .map(|slot| (slot, "orchard"))
            .chain([(best, "orchard orchard")]),
        |_| None,
    );
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let query = RecallFixtureQuery::lexical("orchard");
    let (hits, metrics) = query
        .execute(operation, &query.plan(identity), |_| true, recall_keys)
        .expect("a recall is never refused for its lexical candidate budget")
        .into_parts();

    let top = hits.into_iter().next().expect("best match").into_parts().2;
    assert_eq!(top.id, RankedItemId::Memory(recall_id(best)));
    let row = lexical_candidate_row(&metrics.expect("recall metrics"));
    assert!(row.ceiling < best, "the fixture exceeds the lane's budget");
    assert_eq!(row.consumed, row.ceiling, "the lane keeps a full budget");
    assert_eq!(row.first_stop, Some(RecallTraceStop::CandidateLimit));
}

/// The lexical lane hands fusion its best matches up to a depth set by what selection reads,
/// not by how many memories match: a cue matching ten times as many memories hands on the same
/// number of candidates, its best match first.
#[test]
fn the_lexical_lane_hands_fusion_the_same_bounded_candidates_as_its_matches_grow_tenfold() {
    let handed = |matches: u64| {
        let fixture = Fixture::new();
        let published = fixture.publish(2);
        let identity = published.paths.identity();
        seed_recall_document_rows(
            &fixture,
            &published,
            (1..matches)
                .map(|slot| (slot, "orchard"))
                .chain([(matches, "orchard orchard")]),
            |_| None,
        );
        let resident = fixture.open(&published);
        let operation_write = resident.try_write(identity).unwrap();
        let operation = operation_write.resident();
        let query = RecallFixtureQuery::lexical("orchard");
        let (hits, metrics) = query
            .execute(operation, &query.plan(identity), |_| true, recall_keys)
            .expect("lexical recall")
            .into_parts();
        let top = hits.into_iter().next().expect("best match").into_parts().2;
        assert_eq!(top.id, RankedItemId::Memory(recall_id(matches)));
        let row = lexical_candidate_row(&metrics.expect("recall metrics"));
        assert_eq!(row.first_stop, Some(RecallTraceStop::CandidateLimit));
        row.consumed
    };
    let few = 1_500;
    let handed_few = handed(few);
    let handed_many = handed(10 * few);
    assert!(handed_few < few, "the lane hands on fewer than it matched");
    assert_eq!(handed_few, handed_many);
}

#[test]
fn exact_recall_edge_index_work_is_bounded() {
    const EDGE_ENTRY_LIMIT: u64 = 16_384;

    let fixture = Fixture::new();
    let anchor = recall_id(1);
    let query = RecallFixtureQuery {
        include_edges: true,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let entity_peers =
        |count| (1u128..=count).map(|id| NodeRef::Entity(EntityId::from_bytes(id.to_be_bytes())));

    for (generation, count) in [(2, 16_385), (4, 32_768)] {
        let published = fixture.publish(generation);
        let identity = published.paths.identity();
        seed_recall_documents(&fixture, &published, 1..=1, "orchard");
        // The missing memory peer must only be read after the page is admitted.
        let missing_peer = NodeRef::Memory(recall_id(2));
        seed_recall_edges(
            &fixture,
            &published,
            anchor,
            [missing_peer].into_iter().chain(entity_peers(count - 1)),
        );
        let resident = fixture.open(&published);
        let operation_write = resident.try_write(identity).unwrap();
        let operation = operation_write.resident();
        assert_recall_refusal(operation, identity, query, recall_keys, |error| {
            assert_recall_budget(error, "edge index entry", EDGE_ENTRY_LIMIT);
        });
    }

    let published = fixture.publish(6);
    let identity = published.paths.identity();
    seed_recall_documents(&fixture, &published, 1..=2, "orchard");
    seed_recall_edges(&fixture, &published, anchor, entity_peers(8192));
    seed_recall_edges(&fixture, &published, recall_id(2), entity_peers(8193));
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let one_hit = RecallFixtureQuery { limit: 1, ..query };
    let (hits, _) = one_hit
        .execute(operation, &one_hit.plan(identity), |_| true, recall_keys)
        .unwrap()
        .into_parts();
    assert_eq!(hits.len(), 1);
    assert_recall_refusal(operation, identity, query, recall_keys, |error| {
        assert_recall_budget(error, "edge index entry", EDGE_ENTRY_LIMIT);
    });
}

fn assert_recall_budget(error: ResidentSpaceRecordsError, resource: &str, limit: u64) {
    assert!(
        matches!(error, ResidentSpaceRecordsError::SearchBudget {
        resource: actual, limit: actual_limit,
    } if actual == resource && actual_limit == limit),
        "{error:?}"
    );
}

fn postings_fixture_terms(count: usize) -> String {
    let text = (0..count)
        .map(|term| format!("orchard{term}"))
        .collect::<Vec<_>>()
        .join(" ");
    let tokens = brain_index::tantivy_shard::tokenizer::lexical_terms(&text);
    assert_eq!(
        tokens
            .iter()
            .collect::<std::collections::HashSet<_>>()
            .len(),
        count
    );
    text
}

fn postings_work_deadline() -> Instant {
    Instant::now() + Duration::from_secs(3600)
}

fn assert_postings_read(
    operation: &ResidentSpaceUse,
    query: RecallFixtureQuery<'_>,
    rows: u64,
    hits_expected: u64,
    deadline: Instant,
) {
    let plan = query.plan(operation.identity());
    let (hits, metrics) = query
        .execute_with_deadline(operation, &plan, deadline, |_| true, postings_fixture_keys)
        .unwrap()
        .into_parts();
    let ids: Vec<_> = hits
        .into_iter()
        .map(|hit| hit.into_parts().0.memory_id())
        .collect();
    assert_eq!(ids, (1..=hits_expected).map(recall_id).collect::<Vec<_>>());
    let metrics = metrics.unwrap();
    let lexical = metrics.lexical().unwrap();
    assert_eq!(lexical.rows_visited(), rows);
}

type PostingsDump = (Vec<PostingRow>, Vec<ForwardRow>);
type PostingRow = ([u8; 32], ([u8; 16], u32));
type ForwardRow = ([u8; 16], ([u8; 32], u32));

/// Every (digest, memory) pair of the postings table and every (memory,
/// digest) pair of the forward table, read from a closed generation.
fn postings_dump(fixture: &Fixture, published: &Published) -> PostingsDump {
    use brain_metadata::tables::lexical_postings::{LEXICAL_FORWARD_TABLE, LEXICAL_POSTINGS_TABLE};
    use redb::ReadableMultimapTable;

    let db = fixture.pin(published).open_clean(cache()).unwrap();
    let txn = db.read_txn().unwrap();
    let mut postings = Vec::new();
    for entry in txn
        .open_multimap_table(LEXICAL_POSTINGS_TABLE)
        .unwrap()
        .iter()
        .unwrap()
    {
        let (digest, ids) = entry.unwrap();
        for id in ids {
            postings.push((digest.value(), id.unwrap().value()));
        }
    }
    let mut forward = Vec::new();
    for entry in txn
        .open_multimap_table(LEXICAL_FORWARD_TABLE)
        .unwrap()
        .iter()
        .unwrap()
    {
        let (id, digests) = entry.unwrap();
        for digest in digests {
            forward.push((id.value(), digest.unwrap().value()));
        }
    }
    (postings, forward)
}

fn recall_ids_and_rows(
    operation: &ResidentSpaceUse,
    query: RecallFixtureQuery<'_>,
) -> (Vec<MemoryId>, u64) {
    let (hits, metrics) = query
        .execute(
            operation,
            &query.plan(operation.identity()),
            |_| true,
            recall_keys,
        )
        .unwrap()
        .into_parts();
    let ids = hits
        .into_iter()
        .map(|hit| hit.into_parts().0.memory_id())
        .collect();
    (ids, metrics.unwrap().lexical().unwrap().rows_visited())
}

#[test]
fn exact_recall_postings_write_then_recall_visits_no_source_rows() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let query = RecallFixtureQuery::lexical("orchard");
    seed_recall_documents(&fixture, &published, 1..=64, "orchard");
    seed_recall_documents(&fixture, &published, 65..=200, "ocean");

    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let (ids, rows) = recall_ids_and_rows(operation, query);
    assert_eq!(ids, (1..=4).map(recall_id).collect::<Vec<_>>());
    assert_eq!(rows, 0);
    drop(operation_write);
    assert!(resident.begin_close().try_close().is_ok());

    let keys = recall_keys(None).unwrap();
    put_generation_content(
        &fixture,
        &published,
        &keys,
        recall_id(201),
        None,
        Some("ocean orchard"),
        None,
    );
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let query = RecallFixtureQuery {
        limit: 100,
        ..query
    };
    let (ids, rows) = recall_ids_and_rows(operation, query);
    assert_eq!(ids.len(), 65);
    assert!(ids.contains(&recall_id(201)));
    assert_eq!(rows, 0);
}

#[test]
fn exact_recall_postings_forget_removes_entries() {
    use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};

    let fixture = Fixture::new();
    let query = RecallFixtureQuery::lexical("orchard");
    for (number, mode) in [(2, ForgetMode::Soft), (4, ForgetMode::Hard)] {
        let published = fixture.publish_fresh(number);
        let identity = published.paths.identity();
        seed_recall_documents(&fixture, &published, 1..=3, "orchard pear");
        let forgotten = recall_id(2);
        let resident = fixture.open(&published);
        let operation_write = resident.try_write(identity).unwrap();
        let operation = operation_write.resident();
        assert_eq!(
            recall_ids_and_rows(operation, query).0,
            (1..=3).map(recall_id).collect::<Vec<_>>()
        );
        let forget = SpaceTransactionOperation::forget(
            ForgetPayload {
                memory_id: forgotten,
                request_id: RequestId::from([0x71; 16]),
                space_id: identity.space(),
                namespace_id: NamespaceId::from(LOCAL_NAMESPACE),
                mode,
                reason: ForgetReason::ClientRequest,
            },
            [0x72; 32],
            1,
        )
        .unwrap();
        let transaction = SpaceTransactionPayload::new_group(
            identity,
            brain_core::TxnId(Uuid::from_bytes([0x73; 16])),
            1,
            vec![forget],
        )
        .unwrap();
        operation
            .commit_transaction(
                published.active,
                Lsn(100),
                &transaction,
                Some(&postings_fixture_keys(None).unwrap()),
            )
            .unwrap();
        let (ids, rows) = recall_ids_and_rows(operation, query);
        assert_eq!(ids, vec![recall_id(1), recall_id(3)]);
        assert_eq!(rows, 0);
        drop(operation_write);
        assert!(resident.begin_close().try_close().is_ok());

        let (postings, forward) = postings_dump(&fixture, &published);
        let forgotten_bytes = forgotten.to_be_bytes();
        assert!(postings.iter().all(|(_, (id, _))| *id != forgotten_bytes));
        assert!(forward.iter().all(|(id, _)| *id != forgotten_bytes));
        for survivor in [recall_id(1), recall_id(3)] {
            assert_eq!(
                forward
                    .iter()
                    .filter(|(id, _)| *id == survivor.to_be_bytes())
                    .count(),
                2
            );
        }
    }
}

#[test]
fn exact_recall_refuses_a_foreign_postings_key_identity() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let db = fixture.pin(&published).open_clean(cache()).unwrap();
    let txn = db.write_txn().unwrap();
    {
        let id = recall_id(1);
        let mut row = resident_memory_row(&published, id, 20);
        row.text_size = 7;
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(id.to_be_bytes(), &row)
            .unwrap();
        file_fixture_postings(&txn, &published, &recall_keys(None).unwrap(), id, "orchard");

        let mut identities = txn
            .open_table(brain_metadata::tables::lexical_postings::LEXICAL_KEY_ID_TABLE)
            .unwrap();
        let mut foreign = identities.get(0).unwrap().unwrap().value();
        foreign[0] ^= 1;
        identities.insert(0, foreign).unwrap();
    }
    txn.commit().unwrap();
    drop(db);

    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let query = RecallFixtureQuery::lexical("orchard");
    assert_recall_refusal(operation, identity, query, recall_keys, |error| {
        assert!(
            matches!(
                error,
                ResidentSpaceRecordsError::LexicalPostings(
                    brain_metadata::LexicalPostingsError::KeyIdentityMismatch
                )
            ),
            "{error:?}"
        );
    });
}

#[test]
fn exact_recall_postings_survive_reopen_unchanged() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let query = RecallFixtureQuery {
        limit: 100,
        ..RecallFixtureQuery::lexical("orchard")
    };
    seed_recall_documents(&fixture, &published, 1..=8, "orchard apple");
    seed_recall_documents(&fixture, &published, 9..=12, "ocean pearl");
    let before = postings_dump(&fixture, &published);
    assert!(!before.0.is_empty());

    let expected: Vec<_> = (1..=8).map(recall_id).collect();
    for _ in 0..2 {
        let resident = fixture.open(&published);
        let operation_write = resident.try_write(identity).unwrap();
        let operation = operation_write.resident();
        assert_eq!(recall_ids_and_rows(operation, query), (expected.clone(), 0));
        drop(operation_write);
        assert!(resident.begin_close().try_close().is_ok());
        assert_eq!(postings_dump(&fixture, &published), before);
    }

    let keys = recall_keys(None).unwrap();
    let added = recall_id(13);
    put_generation_content(
        &fixture,
        &published,
        &keys,
        added,
        None,
        Some("orchard pear"),
        None,
    );
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let mut expected = expected;
    expected.push(added);
    assert_eq!(recall_ids_and_rows(operation, query), (expected, 0));
}

#[test]
fn exact_recall_postings_lookup_is_bounded() {
    const STEPS: usize = 262_144;
    let fixture = Fixture::new();
    let text = postings_fixture_terms(300);
    let warm = RecallFixtureQuery::lexical("orchard0");
    let all = RecallFixtureQuery::lexical(&text);
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    // The smallest corpus whose cue postings exceed the lane's lookup steps,
    // then the same space grown to twice that corpus.
    let smallest = STEPS / brain_index::tantivy_shard::tokenizer::lexical_terms(&text).len() + 1;
    let mut seeded = 0;

    for size in [smallest, 2 * smallest] {
        seed_recall_documents(&fixture, &published, seeded + 1..=size as u64, &text);
        seeded = size as u64;
        let resident = fixture.open(&published);
        let operation_write = resident.try_write(identity).unwrap();
        let operation = operation_write.resident();
        assert_postings_read(operation, warm, 0, 4, postings_work_deadline());

        let predicates = Cell::new(0);
        let result = all.execute_with_deadline(
            operation,
            &all.plan(identity),
            postings_work_deadline(),
            |_| {
                predicates.set(predicates.get() + 1);
                false
            },
            recall_keys,
        );
        let (hits, metrics) = result
            .expect("a lane out of lookup steps ranks what it read")
            .into_parts();
        assert!(hits.is_empty());
        let visits = metrics
            .expect("recall metrics")
            .diagnostics()
            .multihop
            .as_ref()
            .and_then(|trace| trace.lanes.as_ref())
            .expect("lane trace")
            .rows
            .iter()
            .find(|row| {
                row.lane == RecallTraceLane::MemoryLexical
                    && row.work == RecallTraceWork::PostingVisits
            })
            .cloned()
            .expect("posting visit row");
        assert_eq!(visits.first_stop, Some(RecallTraceStop::WorkLimit));
        // The lane probes every cue term and every speaker alias of the cue,
        // one lookup step each, before it reads a posting; each posting read
        // is one more step, and the lane stops when the budget is spent.
        let terms = brain_index::tantivy_shard::tokenizer::lexical_terms(&text).len();
        let aliases = brain_index::tantivy_shard::SpeakerCue::new(&text)
            .aliases()
            .count();
        assert!(terms * size > STEPS);
        assert_eq!(predicates.get() + terms + aliases, STEPS);
        assert_postings_read(operation, warm, 0, 4, postings_work_deadline());
        drop(operation_write);
        assert!(resident.begin_close().try_close().is_ok());
    }
}

fn single_lane_rrf(mut plan: &PhysicalPlan) -> (u32, &PhysicalPlan) {
    while let PhysicalPlan::Unary(node) = plan {
        if let UnaryOperator::SingleLaneRrf { rrf_k } = node.operator() {
            return (rrf_k.get(), node.input());
        }
        plan = node.input();
    }
    panic!("expected SingleLaneRrf in the unary chain");
}

#[test]
fn exact_recall_pruned_lanes_follow_physical_ranking() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let vector = recall_unit_vector();
    let keys = recall_keys(None).unwrap();
    let lexical_id = recall_id(1);
    let semantic_id = recall_id(2);
    put_generation_content(
        &fixture,
        &published,
        &keys,
        lexical_id,
        None,
        Some("orchard"),
        None,
    );
    put_generation_content(
        &fixture,
        &published,
        &keys,
        semantic_id,
        None,
        Some("ocean"),
        Some(vector),
    );
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let query = RecallFixtureQuery {
        vector: Some(([20; 16], &vector)),
        ..RecallFixtureQuery::lexical("orchard")
    };
    let bound = query.bound(identity);

    for (pruned, survivor, expected_id, missing_signal) in [
        (
            Retriever::Semantic,
            Retriever::Lexical,
            lexical_id,
            RecallFixtureQuery { cue: "", ..query },
        ),
        (
            Retriever::Lexical,
            Retriever::Semantic,
            semantic_id,
            RecallFixtureQuery {
                vector: None,
                ..query
            },
        ),
    ] {
        let lanes = [
            (
                Retriever::Lexical,
                LogicalPlan::LexicalTopK(LexicalTopK::new(&bound, query.limit).unwrap()),
            ),
            (
                Retriever::Semantic,
                LogicalPlan::AnnTopK(AnnTopK::new(&bound, vector.len(), query.limit).unwrap()),
            ),
        ]
        .into_iter()
        .map(|(retriever, lane)| {
            if retriever == pruned {
                LogicalPlan::Filter(Filter::new(lane, RowPredicateSummary::Contradictory).unwrap())
            } else {
                lane
            }
        })
        .collect();
        let fused = LogicalPlan::Fuse(Fuse::new(lanes).unwrap());
        let limited = LogicalPlan::Limit(Limit::new(fused, query.limit).unwrap());
        let logical =
            LogicalPlan::Hydrate(Hydrate::new(limited, false).unwrap()).rewrite(NonZeroUsize::MIN);
        let plan = PhysicalPlan::lower_exact_recall(&bound, &logical).unwrap();
        assert_eq!(plan.scope().identity(), identity);
        let (rrf_k, mut lane) = single_lane_rrf(plan.pipeline().unwrap());
        assert_eq!(rrf_k, 30);
        while let PhysicalPlan::Unary(node) = lane {
            lane = node.input();
        }
        let PhysicalPlan::Access(access) = lane else {
            panic!("expected an access leaf below SingleLaneRrf");
        };
        assert_eq!(
            access.strategy() == AccessStrategy::GenerationPostings,
            survivor == Retriever::Lexical
        );
        assert_eq!(
            matches!(access.strategy(), AccessStrategy::Vector(_)),
            survivor == Retriever::Semantic
        );

        let (hits, metrics) = query
            .execute(operation, &plan, |_| true, recall_keys)
            .unwrap()
            .into_parts();
        let [hit]: [_; 1] = hits.try_into().ok().expect("one surviving hit");
        let (row, _, ranking, _) = hit.into_parts();
        assert_eq!(row.memory_id(), expected_id);
        assert_eq!(ranking.id, RankedItemId::Memory(expected_id));
        assert_eq!(ranking.fused_score, 1.0 / 31.0 * FIXTURE_RECALL_WEIGHT);
        let raw_score = if survivor == Retriever::Lexical {
            fixture_single_occurrence_bm25(2, 1, 1, 1.0)
        } else {
            1.0
        };
        assert_recall_contributions(&ranking, &[(survivor, 1, raw_score)]);
        let metrics = metrics.unwrap();
        assert_eq!(metrics.lexical().is_some(), survivor == Retriever::Lexical);
        assert_eq!(
            metrics.semantic().is_some(),
            survivor == Retriever::Semantic
        );
        assert!(matches!(
            missing_signal.execute(
                operation,
                &plan,
                |_| panic!("missing signal must precede row predicates"),
                |_| panic!("missing signal must precede key lookup"),
            ),
            Err(QueryExecutionError::InvalidRecallPlan)
        ));
    }
}

#[test]
fn exact_recall_rejects_undersized_unary_ranking_before_keys() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    seed_recall_documents(&fixture, &published, 1..=1, "orchard");
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();

    let query = RecallFixtureQuery::lexical("orchard");
    let plan = query.plan(identity);
    let Some(hydrated @ PhysicalPlan::Unary(hydrate)) = plan.pipeline() else {
        panic!("expected hydrate");
    };
    let limited @ PhysicalPlan::Unary(limit) = hydrate.input() else {
        panic!("expected limit");
    };
    let ranked @ PhysicalPlan::Unary(rank) = limit.input() else {
        panic!("expected single-lane ranking");
    };
    let input = rank.input();
    let PhysicalPlan::Access(access) = input else {
        panic!("expected lexical access");
    };
    let leaf = PhysicalPlan::leaf(
        &query.bound(identity),
        input.scope(),
        access.strategy(),
        input.budget(),
        input.estimate(),
    )
    .unwrap();
    let budget = ranked.budget();
    let undersized = PhysicalPlan::unary(
        leaf,
        rank.operator(),
        OperatorBudget::new(
            budget.rows(),
            input.budget().candidates() - 1,
            budget.bytes(),
            budget.fanout(),
        ),
        ranked.estimate(),
    )
    .unwrap();
    let limited = PhysicalPlan::unary(
        undersized,
        limit.operator(),
        limited.budget(),
        limited.estimate(),
    )
    .unwrap();
    let malformed = ExactRecallPlan::Pipeline(
        PhysicalPlan::unary(
            limited,
            hydrate.operator(),
            hydrated.budget(),
            hydrated.estimate(),
        )
        .unwrap(),
    );

    assert!(matches!(
        query.execute(
            operation,
            &malformed,
            |_| true,
            |_| panic!("invalid ranking must precede key lookup"),
        ),
        Err(QueryExecutionError::InvalidRecallPlan)
    ));

    let (hits, _) = query
        .execute(operation, &plan, |_| true, recall_keys)
        .unwrap()
        .into_parts();
    let [hit]: [_; 1] = hits.try_into().ok().expect("one lexical hit");
    let (row, _, _, _) = hit.into_parts();
    assert_eq!(row.memory_id(), recall_id(1));
}

#[test]
fn exact_recall_interrupts_without_partial_results() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    seed_recall_documents_with_subjects(
        &fixture,
        &published,
        1..=129,
        "orchard",
        postings_fixture_subject,
    );
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let query = RecallFixtureQuery::lexical("orchard");
    let plan = query.plan(identity);
    let cancelled = Arc::new(AtomicBool::new(false));
    let no_keys = |_| -> Result<InMemoryEntityKeys, _> {
        panic!("preflight refusal must precede key access");
    };
    let execute_preflight = |plan: &ExactRecallPlan, deadline| {
        operation.execute_exact_recall(plan, deadline, query.inputs(), |_| true, no_keys, true)
    };
    let future = || QueryDeadline::new(recall_fixture_deadline(), Arc::clone(&cancelled));
    assert!(matches!(
        execute_preflight(
            &plan,
            QueryDeadline::new(Instant::now(), Arc::clone(&cancelled))
        ),
        Err(QueryExecutionError::Interrupted(
            QueryInterrupted::Deadline(_)
        ))
    ));

    let foreign = SpaceIdentity::new(
        identity.namespace(),
        identity.space(),
        Uuid::from_bytes([51; 16]),
    )
    .unwrap();
    assert!(matches!(
        execute_preflight(&query.plan(foreign), future()),
        Err(QueryExecutionError::ScopeMismatch)
    ));

    assert!(matches!(
        operation.execute_exact_recall(
            &ExactRecallPlan::Empty(QueryScope::from_authorized(foreign)),
            future(),
            RecallFixtureQuery::lexical("").inputs(),
            |_| true,
            no_keys,
            true,
        ),
        Err(QueryExecutionError::ScopeMismatch)
    ));

    let bound = query.bound(identity);
    let leaf = || {
        PhysicalPlan::leaf(
            &bound,
            bound.scope(),
            AccessStrategy::GenerationPostings,
            OperatorBudget::new(u64::MAX, 65_536, 0, 0),
            Estimate::Unknown,
        )
        .unwrap()
    };
    assert!(matches!(
        execute_preflight(&ExactRecallPlan::Pipeline(leaf()), future()),
        Err(QueryExecutionError::InvalidRecallPlan)
    ));
    let through_hydrate = |ranked, text_bytes| {
        let limited = PhysicalPlan::unary(
            ranked,
            UnaryOperator::Limit(bound.limit()),
            OperatorBudget::new(0, 4, 0, 0),
            Estimate::Unknown,
        )
        .unwrap();
        ExactRecallPlan::Pipeline(
            PhysicalPlan::unary(
                limited,
                UnaryOperator::Hydrate {
                    include_edges: false,
                },
                OperatorBudget::new(4, 4, text_bytes, 0),
                Estimate::Unknown,
            )
            .unwrap(),
        )
    };
    assert!(matches!(
        execute_preflight(&through_hydrate(leaf(), 0), future()),
        Err(QueryExecutionError::InvalidRecallPlan)
    ));
    let ranked = || {
        PhysicalPlan::unary(
            leaf(),
            UnaryOperator::SingleLaneRrf {
                rrf_k: std::num::NonZeroU32::MIN,
            },
            OperatorBudget::new(0, 65_536, 0, 0),
            Estimate::Unknown,
        )
        .unwrap()
    };
    let oversized = through_hydrate(ranked(), 8 * 1024 * 1024 + 1);
    assert!(matches!(
        execute_preflight(&oversized, future()),
        Err(QueryExecutionError::Budget(
            QueryBudgetError::CeilingExceeded
        ))
    ));

    let calls = Cell::new(0);
    let result = thread::scope(|scope| {
        let (started, ready) = std::sync::mpsc::channel();
        let (stopped, acknowledged) = std::sync::mpsc::channel();
        let token = Arc::clone(&cancelled);
        scope.spawn(move || {
            if ready.recv().is_ok() {
                token.store(true, Ordering::Relaxed);
                stopped.send(()).unwrap();
            }
        });
        let calls = &calls;
        operation.execute_exact_recall(
            &plan,
            future(),
            query.inputs(),
            |_| true,
            move |owner| {
                calls.set(calls.get() + 1);
                if calls.get() == 2 {
                    started.send(()).unwrap();
                    acknowledged.recv().unwrap();
                }
                postings_fixture_keys(owner)
            },
            true,
        )
    });
    assert_eq!(calls.get(), 2);
    assert!(matches!(
        result,
        Err(QueryExecutionError::Interrupted(
            QueryInterrupted::Cancelled
        ))
    ));
    drop(operation_write);

    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    assert_postings_read(operation, query, 0, 4, recall_fixture_deadline());

    cancelled.store(false, Ordering::Relaxed);
    let predicates = Cell::new(0);
    let result = operation.execute_exact_recall(
        &plan,
        future(),
        query.inputs(),
        |_| {
            predicates.set(predicates.get() + 1);
            if predicates.get() == 7 {
                cancelled.store(true, Ordering::Relaxed);
            }
            true
        },
        |owner| {
            assert_eq!(owner, None, "warm scan cancellation must precede hydration");
            postings_fixture_keys(owner)
        },
        true,
    );
    assert_eq!(predicates.get(), 7);
    assert!(matches!(
        result,
        Err(QueryExecutionError::Interrupted(
            QueryInterrupted::Cancelled
        ))
    ));
    assert_postings_read(operation, query, 0, 4, recall_fixture_deadline());

    cancelled.store(false, Ordering::Relaxed);
    let deadline_at = Instant::now() + Duration::from_secs(2);
    let predicates = Cell::new(0);
    let result = operation.execute_exact_recall(
        &plan,
        QueryDeadline::new(deadline_at, Arc::clone(&cancelled)),
        query.inputs(),
        |_| {
            predicates.set(predicates.get() + 1);
            if predicates.get() == 1 {
                std::thread::sleep(deadline_at.saturating_duration_since(Instant::now()));
            }
            true
        },
        |owner| {
            assert_eq!(owner, None, "expired warm scan must stop before hydration");
            postings_fixture_keys(owner)
        },
        true,
    );
    assert_eq!(predicates.get(), 1);
    assert!(matches!(
        result,
        Err(QueryExecutionError::Interrupted(
            QueryInterrupted::Deadline(_)
        ))
    ));

    let custom_rank = through_hydrate(ranked(), 8 * 1024 * 1024);
    assert_eq!(single_lane_rrf(custom_rank.pipeline().unwrap()).0, 1);
    let (hits, _) = query
        .execute(operation, &custom_rank, |_| true, postings_fixture_keys)
        .unwrap()
        .into_parts();
    assert_eq!(hits.len(), 4);
    for (hit, rank) in hits.into_iter().zip(1..=4) {
        let (row, _, ranking, _) = hit.into_parts();
        assert_eq!(row.memory_id(), recall_id(rank));
        assert_eq!(
            ranking.fused_score,
            1.0 / (1.0 + rank as f64) * FIXTURE_RECALL_WEIGHT
        );
    }

    cancelled.store(false, Ordering::Relaxed);
    let calls = Cell::new(0);
    let result = operation.execute_exact_recall(
        &plan,
        future(),
        query.inputs(),
        |_| true,
        |owner| {
            calls.set(calls.get() + 1);
            cancelled.store(true, Ordering::Relaxed);
            postings_fixture_keys(owner)
        },
        true,
    );
    assert_eq!(calls.get(), 1);
    assert!(matches!(
        result,
        Err(QueryExecutionError::Interrupted(
            QueryInterrupted::Cancelled
        ))
    ));
    drop(operation_write);
    assert!(resident.begin_close().try_close().is_ok());
}

#[test]
fn exact_recall_postings_work_is_independent_of_unrelated_rows() {
    let fixture = Fixture::new();
    let query = RecallFixtureQuery::lexical("orchard");
    let mut counts = Vec::new();
    for (number, rows) in [(2, 16), (4, 4097)] {
        let published = fixture.publish(number);
        let identity = published.paths.identity();
        seed_recall_documents(&fixture, &published, 1..=2, "orchard");
        seed_recall_documents(&fixture, &published, 3..=rows, "ocean");
        let plan = query.plan(identity);
        let resident = fixture.open(&published);
        let operation_write = resident.try_write(identity).unwrap();
        let operation = operation_write.resident();
        let (_, metrics) = query
            .execute(operation, &plan, |_| true, recall_keys)
            .unwrap()
            .into_parts();
        assert_eq!(metrics.unwrap().lexical().unwrap().rows_visited(), 0);
        drop(operation_write);
        assert!(resident.begin_close().try_close().is_ok());

        let resident = fixture.open(&published);
        let operation_write = resident.try_write(identity).unwrap();
        let operation = operation_write.resident();
        let calls = Cell::new(0);
        let (hits, metrics) = query
            .execute(
                operation,
                &plan,
                |_| true,
                |owner| {
                    calls.set(calls.get() + 1);
                    recall_keys(owner)
                },
            )
            .unwrap()
            .into_parts();
        let ids: Vec<_> = hits
            .into_iter()
            .map(|hit| hit.into_parts().0.memory_id())
            .collect();
        assert_eq!(ids, vec![recall_id(1), recall_id(2)]);
        let metrics = metrics.unwrap();
        let lane = metrics.lexical().unwrap();
        counts.push((lane.posting_entries(), lane.rows_visited(), calls.get()));
    }
    // Weighing the cue opens the space's term key once, and the lexical lane
    // opens it again for its postings.
    assert_eq!(counts, vec![(2, 0, 3), (2, 0, 3)]);
}

/// The cue model's exclusion and the anchor text allowance precede payload access, at any
/// row count.
#[test]
fn generation_search_checks_model_and_text_budgets_before_payload_keys() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let rows: Vec<_> = (1..=4097)
        .map(recall_id)
        .map(|id| (id, resident_memory_row(&published, id, 20)))
        .collect();
    populate_resident_memories(&fixture, &published, &rows);
    let identity = published.paths.identity();
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let vector = recall_unit_vector();
    let query = RecallFixtureQuery {
        vector: Some(([0; 16], &vector)),
        limit: 1,
        ..RecallFixtureQuery::lexical("")
    };
    let (hits, metrics) = query
        .execute(
            operation_write.resident(),
            &query.plan(identity),
            |_| true,
            |_| panic!("rows of another model must not open payload keys"),
        )
        .unwrap()
        .into_parts();
    assert!(hits.is_empty());
    assert_eq!(metrics.unwrap().semantic().unwrap().rows_visited(), 4097);

    const TEXT_CAP: u32 = 8 * 1024 * 1024;
    let published = fixture.publish(4);
    let identity = published.paths.identity();
    let id = recall_id(1);
    let owner = SubjectId::from_bytes([9; 16]);
    let keys = postings_fixture_keys(Some(owner)).unwrap();
    put_generation_content(
        &fixture,
        &published,
        &keys,
        id,
        Some(owner),
        Some("orchard"),
        Some(vector),
    );
    let mut row = resident_memory_row(&published, id, 20);
    row.subject_bytes = Some(owner.to_bytes());
    row.text_size = TEXT_CAP + 1;
    populate_resident_memories(&fixture, &published, &[(id, row)]);
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let lexical = RecallFixtureQuery::lexical("orchard");
    let semantic = RecallFixtureQuery {
        vector: Some(([20; 16], &vector)),
        ..RecallFixtureQuery::lexical("")
    };
    for (query, key_owner) in [(lexical, None), (semantic, Some(owner))] {
        for capture_trace in [false, true] {
            let calls = Cell::new(0);
            let (hits, metrics) = operation_write
                .resident()
                .execute_exact_recall(
                    &query.plan(identity),
                    QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
                    query.inputs(),
                    |_| true,
                    |subject| {
                        assert_eq!(subject, key_owner, "only retrieval may open its key");
                        calls.set(calls.get() + 1);
                        postings_fixture_keys(subject)
                    },
                    capture_trace,
                )
                .unwrap()
                .into_parts();
            assert!(hits.is_empty());
            // A lexical cue is weighed under the space's term key before the
            // lane opens it.
            let opened = if key_owner.is_none() { 2 } else { 1 };
            assert_eq!(calls.get(), opened);
            assert_eq!(metrics.is_some(), capture_trace);
            if let Some(metrics) = metrics {
                let lane = metrics.lexical().or_else(|| metrics.semantic()).unwrap();
                assert_eq!(lane.candidates().len(), 1);
                assert_eq!(lane.candidates()[0].id, RankedItemId::Memory(id));
                assert!(lane.candidates()[0].snippet.is_none());
            }
        }
    }
}

#[test]
fn traced_recall_does_not_open_payload_after_coverage_exhausts_its_budget() {
    const MIB: usize = 1024 * 1024;

    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let mut large = String::from("orchard");
    large.extend(std::iter::repeat_n(' ', MIB - large.len()));
    seed_recall_document_rows(
        &fixture,
        &published,
        (1..=8)
            .map(|slot| (slot, large.as_str()))
            .chain([(9, "orchard")]),
        |_| None,
    );
    let unreadable = recall_id(9);
    let mut row = resident_memory_row(&published, unreadable, 20);
    row.text_size = 8;
    populate_resident_memories(&fixture, &published, &[(unreadable, row)]);

    let resident = fixture.open(&published);
    let operation = resident.try_write(identity).unwrap();
    let query = RecallFixtureQuery {
        limit: 1,
        ..RecallFixtureQuery::lexical("orchard")
    };
    for capture_trace in [false, true] {
        let (hits, metrics) = operation
            .resident()
            .execute_exact_recall(
                &query.plan(identity),
                QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
                query.inputs(),
                |_| true,
                postings_fixture_keys,
                capture_trace,
            )
            .unwrap()
            .into_parts();
        assert_eq!(hits.len(), 1);
        assert_eq!(
            hits.into_iter().next().unwrap().into_parts().0.memory_id(),
            recall_id(1)
        );
        if let Some(metrics) = metrics {
            let candidates = metrics.lexical().unwrap().candidates();
            assert_eq!(candidates.len(), 9);
            assert_eq!(candidates[8].id, RankedItemId::Memory(unreadable));
            assert!(candidates[8].snippet.is_none());
        }
    }
}

#[test]
fn counted_generation_content_returns_independent_text_and_vectors_with_owned_lifetime() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let sibling = fixture.publish(4);
    let space_id = MemoryId::pack(LOCAL_NAMESPACE, 1, 1);
    let subject_id = MemoryId::pack(LOCAL_NAMESPACE, 2, 1);
    let subject = SubjectId::from_bytes([9; 16]);
    let first_keys =
        generation_payload_keys(&fixture, &first, "first-payload-keys", true, Some(subject));
    let sibling_keys = generation_payload_keys(
        &fixture,
        &sibling,
        "sibling-payload-keys",
        true,
        Some(subject),
    );
    put_generation_content(
        &fixture,
        &first,
        &first_keys,
        space_id,
        None,
        Some("first text"),
        Some([0.25; brain_core::VECTOR_DIM]),
    );
    put_generation_content(
        &fixture,
        &first,
        &first_keys,
        subject_id,
        Some(subject),
        Some("first subject text"),
        Some([0.5; brain_core::VECTOR_DIM]),
    );
    put_generation_content(
        &fixture,
        &sibling,
        &sibling_keys,
        space_id,
        None,
        Some("sibling text"),
        Some([0.75; brain_core::VECTOR_DIM]),
    );
    put_generation_content(
        &fixture,
        &sibling,
        &sibling_keys,
        subject_id,
        Some(subject),
        Some("sibling subject text"),
        Some([1.0; brain_core::VECTOR_DIM]),
    );
    let resident = fixture.open(&first);
    let bystander = fixture.open(&sibling);
    let operation_write = resident.try_write(first.paths.identity()).unwrap();
    let operation = operation_write.resident();
    let sibling_use_write = bystander.try_write(sibling.paths.identity()).unwrap();
    let sibling_use = sibling_use_write.resident();
    let first_content = operation
        .memory_content_get(space_id, &first_keys)
        .unwrap()
        .unwrap();
    let sibling_content = sibling_use
        .memory_content_get(space_id, &sibling_keys)
        .unwrap()
        .unwrap();
    assert_eq!(first_content.0.memory_id(), sibling_content.0.memory_id());
    assert_ne!(first_content.0.space_id(), sibling_content.0.space_id());
    assert_eq!(first_content.1.as_deref(), Some("first text"));
    assert_eq!(sibling_content.1.as_deref(), Some("sibling text"));
    assert_eq!(first_content.2, Some([0.25; brain_core::VECTOR_DIM]));
    assert_eq!(sibling_content.2, Some([0.75; brain_core::VECTOR_DIM]));
    assert_eq!(
        operation
            .memory_content_get(subject_id, &first_keys)
            .unwrap()
            .unwrap()
            .1
            .as_deref(),
        Some("first subject text")
    );
    assert_eq!(
        sibling_use
            .memory_content_get(subject_id, &sibling_keys)
            .unwrap()
            .unwrap()
            .2,
        Some([1.0; brain_core::VECTOR_DIM])
    );
    assert!(matches!(
        operation.memory_content_get(space_id, &sibling_keys),
        Err(ResidentSpaceRecordsError::Payload(
            MemoryPayloadError::Unreadable
        ))
    ));
    assert_eq!(
        operation
            .memory_content_get(MemoryId::pack(8, 1, 1), &first_keys)
            .unwrap(),
        None
    );
    let draining = resident.begin_close();
    assert_eq!(draining.active(), 1);
    let draining = match draining.try_close() {
        Err(owner) => owner,
        Ok(_) => panic!("content use owns file"),
    };
    assert_eq!(
        operation
            .memory_content_get(space_id, &first_keys)
            .unwrap()
            .unwrap()
            .1
            .as_deref(),
        Some("first text")
    );
    drop(operation_write);
    assert!(draining.try_close().is_ok());
    drop(sibling_use_write);
    assert!(bystander.begin_close().try_close().is_ok());
    assert_eq!(first_content.1.as_deref(), Some("first text"));
    assert_eq!(sibling_content.2.unwrap()[0], 0.75);
}

#[test]
fn exact_transaction_reader() {
    let fixture = Fixture::new();
    let first = fixture.publish_fresh(2);
    let sibling = fixture.publish_fresh(4);
    let source = MemoryId::pack(LOCAL_NAMESPACE, 41, 1);
    let target = MemoryId::pack(LOCAL_NAMESPACE, 42, 1);
    let additional_targets: Vec<_> = (100..116)
        .map(|slot| MemoryId::pack(LOCAL_NAMESPACE, slot, 1))
        .collect();
    let subject = SubjectId::from_bytes([0x61; 16]);
    let first_keys = generation_payload_keys(
        &fixture,
        &first,
        "txn-reader-first-keys",
        true,
        Some(subject),
    );
    let sibling_keys = generation_payload_keys(
        &fixture,
        &sibling,
        "txn-reader-sibling-keys",
        true,
        Some(subject),
    );
    for published in [&first, &sibling] {
        let keys = if published.paths.identity() == first.paths.identity() {
            &first_keys
        } else {
            &sibling_keys
        };
        put_generation_content(&fixture, published, keys, source, None, None, None);
        put_generation_content(&fixture, published, keys, target, None, None, None);
        for id in &additional_targets {
            put_generation_content(&fixture, published, keys, *id, None, None, None);
        }
    }

    let (db, _pin) = fixture.pin(&sibling).open_clean_pinned(cache()).unwrap();
    let txn = db.write_txn().unwrap();
    let mut edges = txn
        .open_table(brain_metadata::tables::edge::EDGES_TABLE)
        .unwrap();
    let mut reverse = txn
        .open_table(brain_metadata::tables::edge::EDGES_REVERSE_TABLE)
        .unwrap();
    for peer in std::iter::once(target).chain(additional_targets.iter().copied()) {
        brain_metadata::tables::edge::link(
            &mut edges,
            &mut reverse,
            brain_core::NodeRef::Memory(source),
            brain_core::EdgeKindRef::Builtin(brain_core::EdgeKind::References),
            brain_core::NodeRef::Memory(peer),
            brain_metadata::tables::edge::zero_disambiguator(),
            &brain_metadata::tables::edge::EdgeData::new(
                1.0,
                brain_metadata::tables::edge::origin::EXPLICIT,
                brain_metadata::tables::edge::derived_by::CLIENT,
                99,
            ),
        )
        .unwrap();
    }
    drop(edges);
    drop(reverse);
    txn.commit().unwrap();
    drop(db);

    let first_resident = fixture.open(&first);
    let sibling_resident = fixture.open(&sibling);
    let first_use_write = first_resident.try_write(first.paths.identity()).unwrap();
    let first_use = first_use_write.resident();
    let sibling_use_write = sibling_resident
        .try_write(sibling.paths.identity())
        .unwrap();
    let sibling_use = sibling_use_write.resident();
    assert!(first_use.memory_get(source).unwrap().is_some());
    assert!(first_use.memory_get(target).unwrap().is_some());
    assert!(!first_use
        .memory_edge_exists(source, brain_core::EdgeKind::References, target)
        .unwrap());
    assert!(sibling_use
        .memory_edge_exists(source, brain_core::EdgeKind::References, target)
        .unwrap());
    let foreign_namespace = MemoryId::pack(LOCAL_NAMESPACE + 1, 41, 1);
    assert!(first_use.memory_get(foreign_namespace).unwrap().is_none());
    assert!(!first_use
        .memory_edge_exists(foreign_namespace, brain_core::EdgeKind::References, target,)
        .unwrap());
    assert!(first_use
        .memory_edges(source, 8)
        .unwrap()
        .unwrap()
        .0
        .rows
        .is_empty());
    let (bounded_outgoing, bounded_incoming) =
        sibling_use.memory_edges(source, 3).unwrap().unwrap();
    assert_eq!(bounded_outgoing.rows.len(), 3);
    assert_eq!(bounded_outgoing.total, 17);
    assert!(bounded_incoming.rows.is_empty());
    assert!(matches!(
        sibling_use.memory_edges(source, 0),
        Err(ResidentSpaceRecordsError::ZeroMemoryEdgeLimit)
    ));
}

#[test]
fn exact_transaction_reader_lifecycle_is_generation_scoped() {
    let fixture = Fixture::new();
    let first = fixture.publish_fresh(2);
    let sibling = fixture.publish_fresh(4);
    let active = MemoryId::pack(LOCAL_NAMESPACE, 51, 1);
    let soft = MemoryId::pack(LOCAL_NAMESPACE, 52, 1);
    let hard = MemoryId::pack(LOCAL_NAMESPACE, 53, 1);
    let subject = SubjectId::from_bytes([0x62; 16]);
    let keys = generation_payload_keys(&fixture, &first, "txn-lifecycle-keys", true, Some(subject));
    for id in [active, soft, hard] {
        put_generation_content(&fixture, &first, &keys, id, None, None, None);
    }
    let (db, _pin) = fixture.pin(&first).open_clean_pinned(cache()).unwrap();
    let txn = db.write_txn().unwrap();
    {
        let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let mut row = memories.get_mut(soft.to_be_bytes()).unwrap().unwrap();
        let mut value = row.value();
        value.flags &= !memory_flags::ACTIVE;
        row.insert(&value).unwrap();
        drop(row);
        let mut row = memories.get_mut(hard.to_be_bytes()).unwrap().unwrap();
        let mut value = row.value();
        value.flags |= memory_flags::HARD_FORGOTTEN;
        row.insert(&value).unwrap();
        drop(row);
        assert!(!memories
            .get(soft.to_be_bytes())
            .unwrap()
            .unwrap()
            .value()
            .is_active());
    }
    txn.commit().unwrap();
    drop(db);
    drop(_pin);

    let first_use_write = fixture
        .open(&first)
        .try_write(first.paths.identity())
        .unwrap();
    let first_use = first_use_write.resident();
    let sibling_use_write = fixture
        .open(&sibling)
        .try_write(sibling.paths.identity())
        .unwrap();
    let sibling_use = sibling_use_write.resident();
    assert_eq!(
        first_use.memory_lifecycle(active).unwrap(),
        ResidentMemoryLifecycle::Active
    );
    assert_eq!(
        first_use.memory_lifecycle(soft).unwrap(),
        ResidentMemoryLifecycle::SoftForgotten
    );
    assert_eq!(
        first_use.memory_lifecycle(hard).unwrap(),
        ResidentMemoryLifecycle::HardForgotten
    );
    assert_eq!(
        first_use
            .memory_lifecycle(MemoryId::pack(LOCAL_NAMESPACE, 54, 1))
            .unwrap(),
        ResidentMemoryLifecycle::Missing
    );
    assert_eq!(
        sibling_use.memory_lifecycle(active).unwrap(),
        ResidentMemoryLifecycle::Missing
    );
    assert_eq!(
        first_use
            .memory_lifecycle(MemoryId::pack(LOCAL_NAMESPACE + 1, 51, 1))
            .unwrap(),
        ResidentMemoryLifecycle::Missing
    );
}

struct ForgetScanClock {
    start: Instant,
    executor: ThreadId,
    seconds: AtomicUsize,
    worker_reads: AtomicUsize,
    expired_executor_reads: AtomicUsize,
    refresh: OnceLock<(Weak<TxnStore>, TxnId, TxnAuthority)>,
}

impl TxnClock for ForgetScanClock {
    fn monotonic_now(&self) -> Instant {
        if thread::current().id() == self.executor {
            if self.seconds.load(Ordering::SeqCst) == 2 {
                self.expired_executor_reads.fetch_add(1, Ordering::SeqCst);
            }
        } else {
            match self.worker_reads.fetch_add(1, Ordering::SeqCst) {
                1 => {
                    // Refresh the live lease at the first candidate while the
                    // preview retains the deadline it captured at time zero.
                    self.seconds.store(1, Ordering::SeqCst);
                    let (store, txn_id, authority) = self.refresh.get().unwrap();
                    store
                        .upgrade()
                        .unwrap()
                        .with_scoped_buffer(*txn_id, authority, |_| Ok(()))
                        .unwrap();
                }
                // The refresh samples the clock once between checkpoints.
                3 => self.seconds.store(2, Ordering::SeqCst),
                _ => {}
            }
        }
        self.start + Duration::from_secs(self.seconds.load(Ordering::SeqCst) as u64)
    }

    fn unix_nanos(&self) -> u64 {
        1
    }
}

struct ForgetScanEmbedder;

impl brain_embed::Dispatcher for ForgetScanEmbedder {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        unreachable!("FORGET does not embed")
    }

    fn embed_batch<'a>(&'a self, _: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        unreachable!("FORGET does not embed")
    }

    fn query_prefix(&self) -> &str {
        ""
    }

    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

#[test]
fn scoped_forget_scan_expiry() {
    run_in_glommio(|| async {
        for incoming in [false, true] {
            for degree in [128, 512] {
                check_scoped_forget_scan_expiry(incoming, degree).await;
            }
        }
    });
}

async fn check_scoped_forget_scan_expiry(incoming: bool, degree: u64) {
    use brain_core::{EdgeKind, EdgeKindRef, NodeRef};
    use brain_metadata::tables::edge::{
        derived_by, link, origin, zero_disambiguator, EdgeData, EDGES_REVERSE_TABLE, EDGES_TABLE,
    };

    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    let namespace = NamespaceId::from(LOCAL_NAMESPACE);
    let anchor = MemoryId::pack(LOCAL_NAMESPACE, 1, 1);
    let missing_peer_slot = 67;
    let (db, pin) = fixture.pin(&published).open_clean_pinned(cache()).unwrap();
    let write = db.write_txn().unwrap();
    {
        let mut memories = write.open_table(MEMORIES_TABLE).unwrap();
        memories
            .insert(
                anchor.to_be_bytes(),
                resident_memory_row(&published, anchor, 1),
            )
            .unwrap();
        let mut edges = write.open_table(EDGES_TABLE).unwrap();
        let mut reverse = write.open_table(EDGES_REVERSE_TABLE).unwrap();
        let data = EdgeData::new(1.0, origin::EXPLICIT, derived_by::CLIENT, 99);
        for slot in 2..=degree + 1 {
            let peer = MemoryId::pack(LOCAL_NAMESPACE, slot, 1);
            if slot != missing_peer_slot {
                let mut row = resident_memory_row(&published, peer, 1);
                row.flags &= !memory_flags::ACTIVE;
                memories.insert(peer.to_be_bytes(), row).unwrap();
            }
            let (source, target) = if incoming {
                (peer, anchor)
            } else {
                (anchor, peer)
            };
            link(
                &mut edges,
                &mut reverse,
                NodeRef::Memory(source),
                EdgeKindRef::Builtin(EdgeKind::References),
                NodeRef::Memory(target),
                zero_disambiguator(),
                &data,
            )
            .unwrap();
        }
    }
    write.commit().unwrap();
    drop(db);
    drop(pin);

    let resident = fixture.open(&published);
    let reader = resident.try_read(identity).unwrap();
    let clock = Arc::new(ForgetScanClock {
        start: Instant::now(),
        executor: thread::current().id(),
        seconds: AtomicUsize::new(0),
        worker_reads: AtomicUsize::new(0),
        expired_executor_reads: AtomicUsize::new(0),
        refresh: OnceLock::new(),
    });
    let store = Arc::new(TxnStore::with_clock(clock.clone()));
    let txn_id = [0x61; 16];
    let authority = TxnAuthority::new(
        identity,
        namespace,
        identity.space(),
        "forget-scan".into(),
        None,
        TrustTier::Observed,
        [0x62; 16],
    )
    .unwrap();
    store.begin_scoped(txn_id, 2, authority.clone()).unwrap();
    assert!(clock
        .refresh
        .set((Arc::downgrade(&store), txn_id, authority.clone()))
        .is_ok());

    let root = TempDir::new().unwrap();
    let mut ctx = keyed_ops_context_for_tests(Arc::new(ForgetScanEmbedder), root.path()).ctx;
    ctx.executor = ctx
        .executor
        .with_caller_namespace(namespace)
        .with_caller_space(identity.space());
    let ctx = ctx
        .with_txn_store(store.clone())
        .with_caller_connection_id(authority.connection_id())
        .with_transaction_authority(authority.clone())
        .with_transaction_space_reader(reader.clone())
        .unwrap();
    let request = ForgetRequest {
        memory_id: anchor.into(),
        mode: ForgetMode::Soft,
        txn_id: Some(txn_id),
        act_as: None,
    };

    let key = [0x63; 16];
    assert!(matches!(
        handle_forget(request.clone(), key, &ctx).await,
        Err(OpError::TxnExpired)
    ));
    // Worker entry, candidate 1, lease refresh, candidate 65. The executor
    // never reaches the recording boundary when the worker reports expiry.
    assert_eq!(clock.worker_reads.load(Ordering::SeqCst), 4);
    assert_eq!(clock.expired_executor_reads.load(Ordering::SeqCst), 0);
    store
        .with_scoped_buffer(txn_id, &authority, |buffer| {
            assert_eq!(buffer.ops_count(), 0);
            assert!(buffer.forgets.is_empty());
            assert!(buffer.tombstoned.is_empty());
            assert!(!buffer.request_id_cache.contains_key(&key));
            assert!(!buffer.request_hashes.contains_key(&key));
            Ok(())
        })
        .unwrap();
    assert_eq!(
        reader.memory_lifecycle(anchor).unwrap(),
        ResidentMemoryLifecycle::Active
    );

    // A scan with time remaining reaches candidate 66, whose missing peer
    // makes any traversal past the expiry checkpoint observable.
    let scanned = handle_forget(request, key, &ctx).await;
    assert!(
        matches!(
            &scanned,
            Err(OpError::RecallRecords(
                ResidentSpaceRecordsError::MemoryOwnerMismatch
            ))
        ),
        "{scanned:?}"
    );

    let draining = resident.begin_close();
    assert_eq!(draining.active(), 1);
    drop(ctx);
    drop(reader);
    assert_eq!(draining.active(), 0);
    assert!(draining.try_close().is_ok());
}

#[test]
fn generation_frame_read_refuses_missing_key_frame_text_and_substituted_directory() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let sibling = fixture.publish(4);
    let id = MemoryId::pack(LOCAL_NAMESPACE, 1, 1);
    let subject_id = MemoryId::pack(LOCAL_NAMESPACE, 2, 1);
    let empty = MemoryId::pack(LOCAL_NAMESPACE, 3, 1);
    let bad_text = MemoryId::pack(LOCAL_NAMESPACE, 4, 1);
    let subject = SubjectId::from_bytes([9; 16]);
    let keys = generation_payload_keys(&fixture, &first, "read-payload-keys", true, Some(subject));
    let no_keys = generation_payload_keys(&fixture, &first, "empty-payload-keys", false, None);
    let wrong_keys = generation_payload_keys(&fixture, &first, "wrong-payload-keys", true, None);
    put_generation_content(
        &fixture,
        &first,
        &keys,
        id,
        None,
        None,
        Some([0.25; brain_core::VECTOR_DIM]),
    );
    put_generation_content(
        &fixture,
        &first,
        &keys,
        subject_id,
        Some(subject),
        None,
        Some([0.5; brain_core::VECTOR_DIM]),
    );
    put_generation_content(&fixture, &first, &keys, empty, None, None, None);
    let mut bad = resident_memory_row(&first, bad_text, 10);
    bad.text_size = 10;
    populate_resident_memories(&fixture, &first, &[(bad_text, bad)]);
    let (segment, frame_offset) = {
        let db = fixture.pin(&first).open_clean(cache()).unwrap();
        let txn = db.read_txn().unwrap();
        let pointer = brain_metadata::memory_vector_pointer_get(&txn, id)
            .unwrap()
            .unwrap();
        (pointer.segment, pointer.frame_offset)
    };
    let resident = fixture.open(&first);
    let operation_write = resident.try_write(first.paths.identity()).unwrap();
    let operation = operation_write.resident();
    assert!(matches!(
        operation.memory_content_get(id, &no_keys),
        Err(ResidentSpaceRecordsError::Payload(
            MemoryPayloadError::NoSpaceKey
        ))
    ));
    assert!(matches!(
        operation.memory_content_get(subject_id, &wrong_keys),
        Err(ResidentSpaceRecordsError::Payload(
            MemoryPayloadError::NoSubjectKey
        ))
    ));
    assert!(matches!(
        operation.memory_content_get(id, &wrong_keys),
        Err(ResidentSpaceRecordsError::Payload(
            MemoryPayloadError::Unreadable
        ))
    ));
    let content = operation
        .memory_content_get(empty, &no_keys)
        .unwrap()
        .unwrap();
    assert!(content.1.is_none() && content.2.is_none());
    assert!(matches!(
        operation.memory_content_get(bad_text, &keys),
        Err(ResidentSpaceRecordsError::Payload(
            MemoryPayloadError::Unreadable
        ))
    ));
    // The standalone frame adapter also refuses a row paired with a sibling pin.
    let sibling_pin = fixture.pin(&sibling);
    let db = sibling_pin.open_clean(cache()).unwrap();
    let txn = db.read_txn().unwrap();
    let row = operation.memory_get(id).unwrap().unwrap();
    let sibling_pin = fixture.pin(&sibling);
    assert_eq!(
        read_generation_memory_frame(
            sibling_pin.generation(),
            &txn,
            NamespaceId::from(LOCAL_NAMESPACE),
            &row,
            &keys
        ),
        Err(MemoryPayloadError::NoRow)
    );
    drop(txn);
    drop(db);
    drop(sibling_pin);
    let segment_path = brain_storage::layout::SpacePaths {
        root: first.paths.root().to_path_buf(),
    }
    .vector_segment(segment);
    let retained = fixture.root.path().join("retained-segment");
    fs::rename(&segment_path, &retained).unwrap();
    assert!(matches!(
        operation.memory_content_get(id, &keys),
        Err(ResidentSpaceRecordsError::Payload(
            MemoryPayloadError::AbsentVectorSegment { .. }
        ))
    ));
    fs::rename(&retained, &segment_path).unwrap();
    let original = fs::read(&segment_path).unwrap();
    let mut bytes = original.clone();
    let sealed_start = usize::try_from(frame_offset).unwrap()
        + brain_storage::frames::FRAME_NONCE_BYTES
        + brain_storage::frames::FRAME_LEN_BYTES;
    bytes[sealed_start] ^= 1;
    fs::write(&segment_path, &bytes).unwrap();
    assert!(matches!(
        operation.memory_content_get(id, &keys),
        Err(ResidentSpaceRecordsError::Payload(
            MemoryPayloadError::Unreadable
        ))
    ));
    fs::write(&segment_path, original).unwrap();
    assert_eq!(
        operation.memory_content_get(id, &keys).unwrap().unwrap().2,
        Some([0.25; brain_core::VECTOR_DIM])
    );
    let retained_vectors = fixture.root.path().join("retained-vectors");
    fs::rename(first.paths.vectors(), &retained_vectors).unwrap();
    std::os::unix::fs::symlink(sibling.paths.vectors(), first.paths.vectors()).unwrap();
    assert!(operation.memory_content_get(id, &keys).is_err());
    drop(operation_write);
    assert!(resident.begin_close().try_close().is_ok());
}

#[test]
fn generation_frame_paths_remain_at_the_held_root_after_pathname_substitution() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let sibling = fixture.publish(4);
    let id = MemoryId::pack(LOCAL_NAMESPACE, 1, 1);
    let keys = generation_payload_keys(&fixture, &first, "held-path-keys", true, None);
    put_generation_content(
        &fixture,
        &first,
        &keys,
        id,
        None,
        Some("held first text"),
        Some([0.25; brain_core::VECTOR_DIM]),
    );
    let resident = fixture.open(&first);
    let operation_write = resident.try_write(first.paths.identity()).unwrap();
    let operation = operation_write.resident();
    let retained = fixture.root.path().join("retained-generation");
    fs::rename(first.paths.root(), &retained).unwrap();
    std::os::unix::fs::symlink(sibling.paths.root(), first.paths.root()).unwrap();
    let before = fs::read(sibling.paths.records()).unwrap();
    let content = operation.memory_content_get(id, &keys).unwrap().unwrap();
    assert_eq!(content.1.as_deref(), Some("held first text"));
    assert_eq!(content.2, Some([0.25; brain_core::VECTOR_DIM]));
    assert_eq!(fs::read(sibling.paths.records()).unwrap(), before);
    assert!(brain_storage::PinnedSpaceGeneration::open_published(
        &first.paths,
        brain_storage::GenerationFileIdentity::new([1; 16]).unwrap()
    )
    .is_err());
    drop(operation_write);
    assert!(resident.begin_close().try_close().is_ok());
}

#[test]
fn counted_memory_reads_keep_identical_sibling_ids_separate_and_hydrate_in_input_order() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let sibling = fixture.publish(4);
    let live = MemoryId::pack(LOCAL_NAMESPACE, 1, 1);
    let other = MemoryId::pack(LOCAL_NAMESPACE, 2, 1);
    let tombstone = MemoryId::pack(LOCAL_NAMESPACE, 3, 1);
    let missing = MemoryId::pack(LOCAL_NAMESPACE, 4, 1);
    let foreign = MemoryId::pack(8, 1, 1);
    let mut expected = Vec::new();
    for (published, marker) in [(&first, 20), (&sibling, 40)] {
        let first_row = resident_memory_row(published, live, marker);
        let second_row = resident_memory_row(published, other, marker + 1);
        let mut tombstone_row = resident_memory_row(published, tombstone, marker + 2);
        tombstone_row.set_flag(memory_flags::ACTIVE, false);
        tombstone_row.tombstoned_at_unix_nanos = Some(1999);
        // Reading this foreign key would encounter a mismatched stored ID.
        // Namespace exclusion must happen before looking up that ID.
        let foreign_row = resident_memory_row(published, live, marker + 3);
        populate_resident_memories(
            &fixture,
            published,
            &[
                (live, first_row.clone()),
                (other, second_row.clone()),
                (tombstone, tombstone_row),
                (foreign, foreign_row),
            ],
        );
        expected.push((first_row, second_row));
    }
    let resident = fixture.open(&first);
    let bystander = fixture.open(&sibling);
    let first_use_write = resident.try_write(first.paths.identity()).unwrap();
    let first_use = first_use_write.resident();
    let sibling_use_write = bystander.try_write(sibling.paths.identity()).unwrap();
    let sibling_use = sibling_use_write.resident();
    let before = (
        fs::read(first.paths.records()).unwrap(),
        fs::read(sibling.paths.records()).unwrap(),
    );
    let candidates = [other, missing, live, tombstone, foreign, live];
    let budget = NonZeroUsize::new(candidates.len()).unwrap();
    let first_rows = first_use.memory_hydrate(&candidates, budget).unwrap();
    let sibling_rows = sibling_use.memory_hydrate(&candidates, budget).unwrap();
    for (operation, rows, own) in [
        (&first_use, &first_rows, &expected[0]),
        (&sibling_use, &sibling_rows, &expected[1]),
    ] {
        assert_eq!(
            rows,
            &vec![
                Some(own.1.clone()),
                None,
                Some(own.0.clone()),
                None,
                None,
                Some(own.0.clone())
            ]
        );
        assert_eq!(operation.memory_get(live).unwrap(), Some(own.0.clone()));
        for absent in [missing, tombstone, foreign] {
            assert_eq!(operation.memory_get(absent).unwrap(), None);
        }
        assert_eq!(
            operation
                .memory_hydrate(&[], NonZeroUsize::new(1).unwrap())
                .unwrap(),
            Vec::new()
        );
    }
    assert_eq!(
        first_rows[2].as_ref().unwrap().memory_id(),
        sibling_rows[2].as_ref().unwrap().memory_id()
    );
    assert_ne!(
        first_rows[2].as_ref().unwrap().space_id(),
        sibling_rows[2].as_ref().unwrap().space_id()
    );
    assert_eq!(first_rows[2].as_ref().unwrap().text_size, 20);
    assert_eq!(sibling_rows[2].as_ref().unwrap().text_size, 40);
    assert_eq!(
        (
            fs::read(first.paths.records()).unwrap(),
            fs::read(sibling.paths.records()).unwrap()
        ),
        before
    );
    drop(first_use_write);
    drop(sibling_use_write);
    assert!(resident.begin_close().try_close().is_ok());
    assert!(bystander.begin_close().try_close().is_ok());
    assert_eq!(first_rows[0].as_ref().unwrap().text_size, 21); // fully owned after engine close
    assert_eq!(sibling_rows[0].as_ref().unwrap().text_size, 41);
}

#[test]
fn counted_memory_key_and_owner_faults_are_typed_and_budget_precedes_bad_rows() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let sibling = fixture.publish(4);
    let live = MemoryId::pack(LOCAL_NAMESPACE, 1, 1);
    let wrong_space = MemoryId::pack(LOCAL_NAMESPACE, 7, 1);
    let wrong_key = MemoryId::pack(LOCAL_NAMESPACE, 8, 1);
    let wrong_namespace = MemoryId::pack(LOCAL_NAMESPACE, 9, 1);
    let dead_wrong_owner = MemoryId::pack(LOCAL_NAMESPACE, 10, 1);
    let mut wrong_space_row = resident_memory_row(&first, wrong_space, 27);
    wrong_space_row.space_id_bytes = *sibling.paths.identity().space().0.as_bytes();
    let wrong_key_row = resident_memory_row(&first, MemoryId::pack(LOCAL_NAMESPACE, 88, 1), 28);
    let mut wrong_namespace_row = resident_memory_row(&first, wrong_namespace, 29);
    wrong_namespace_row.namespace_id = 8;
    let mut dead_row = resident_memory_row(&first, dead_wrong_owner, 30);
    dead_row.space_id_bytes = *sibling.paths.identity().space().0.as_bytes();
    dead_row.set_flag(memory_flags::ACTIVE, false);
    populate_resident_memories(
        &fixture,
        &first,
        &[
            (live, resident_memory_row(&first, live, 20)),
            (wrong_space, wrong_space_row),
            (wrong_key, wrong_key_row),
            (wrong_namespace, wrong_namespace_row),
            (dead_wrong_owner, dead_row),
        ],
    );
    let faults = [wrong_space, wrong_key, wrong_namespace, dead_wrong_owner];
    let sibling_rows: Vec<_> = faults
        .iter()
        .map(|id| (*id, resident_memory_row(&sibling, *id, 40)))
        .collect();
    populate_resident_memories(&fixture, &sibling, &sibling_rows);
    let resident = fixture.open(&first);
    let bystander = fixture.open(&sibling);
    let operation_write = resident.try_write(first.paths.identity()).unwrap();
    let operation = operation_write.resident();
    let sibling_use_write = bystander.try_write(sibling.paths.identity()).unwrap();
    let sibling_use = sibling_use_write.resident();
    let before = (
        fs::read(first.paths.records()).unwrap(),
        fs::read(sibling.paths.records()).unwrap(),
    );
    for id in faults {
        let single = operation.memory_get(id);
        let batch = operation.memory_hydrate(&[id], NonZeroUsize::new(1).unwrap());
        if id == wrong_key {
            assert!(matches!(
                single,
                Err(ResidentSpaceRecordsError::MemoryKeyMismatch)
            ));
            assert!(matches!(
                batch,
                Err(ResidentSpaceRecordsError::MemoryKeyMismatch)
            ));
        } else {
            assert!(matches!(
                single,
                Err(ResidentSpaceRecordsError::MemoryOwnerMismatch)
            ));
            assert!(matches!(
                batch,
                Err(ResidentSpaceRecordsError::MemoryOwnerMismatch)
            ));
        }
        assert!(
            matches!(operation.memory_hydrate(&[id, live], NonZeroUsize::new(1).unwrap()),
            Err(ResidentSpaceRecordsError::MemoryBatchLimit { requested: 2, budget }) if budget.get() == 1)
        );
        assert_eq!(
            sibling_use.memory_get(id).unwrap(),
            Some(resident_memory_row(&sibling, id, 40))
        );
    }
    assert!(matches!(
        operation.memory_hydrate(&[live, wrong_space], NonZeroUsize::new(2).unwrap()),
        Err(ResidentSpaceRecordsError::MemoryOwnerMismatch)
    ));
    assert_eq!(
        (
            fs::read(first.paths.records()).unwrap(),
            fs::read(sibling.paths.records()).unwrap()
        ),
        before
    );
    drop(operation_write);
    drop(sibling_use_write);
    assert!(resident.begin_close().try_close().is_ok());
    assert!(bystander.begin_close().try_close().is_ok());
}

#[test]
fn foreign_memory_ids_skip_missing_table_and_failed_reads_keep_the_counted_owner() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let sibling = fixture.publish(4);
    let local = MemoryId::pack(LOCAL_NAMESPACE, 1, 1);
    let foreign = [MemoryId::pack(8, 1, 1), MemoryId::pack(9, 1, 1)];
    populate_resident_memories(
        &fixture,
        &sibling,
        &[(local, resident_memory_row(&sibling, local, 40))],
    );
    let db = fixture.pin(&first).open_clean(cache()).unwrap();
    let txn = db.write_txn().unwrap();
    assert!(txn.delete_table(MEMORIES_TABLE).unwrap());
    txn.commit().unwrap();
    drop(db);
    let resident = fixture.open(&first);
    let bystander = fixture.open(&sibling);
    let operation_write = resident.try_write(first.paths.identity()).unwrap();
    let operation = operation_write.resident();
    let sibling_use_write = bystander.try_write(sibling.paths.identity()).unwrap();
    let sibling_use = sibling_use_write.resident();
    for id in foreign {
        assert_eq!(operation.memory_get(id).unwrap(), None);
    }
    assert_eq!(
        operation
            .memory_hydrate(&foreign, NonZeroUsize::new(2).unwrap())
            .unwrap(),
        vec![None, None]
    );
    assert!(matches!(
        operation.memory_get(local),
        Err(ResidentSpaceRecordsError::MemoryTable(
            redb::TableError::TableDoesNotExist(_)
        ))
    ));
    assert!(matches!(
        operation.memory_hydrate(&[local, foreign[0]], NonZeroUsize::new(1).unwrap()),
        Err(ResidentSpaceRecordsError::MemoryBatchLimit { requested: 2, .. })
    ));
    let draining = resident.begin_close();
    assert_eq!(draining.active(), 1);
    let draining = match draining.try_close() {
        Err(owner) => owner,
        Ok(_) => panic!("read permit still owns file"),
    };
    assert!(fixture.pin(&first).open_clean(cache()).is_err());
    assert_eq!(operation.memory_get(foreign[0]).unwrap(), None);
    assert_eq!(
        sibling_use.memory_get(local).unwrap(),
        Some(resident_memory_row(&sibling, local, 40))
    );
    drop(operation_write);
    assert!(draining.try_close().is_ok());
    drop(sibling_use_write);
    assert!(bystander.begin_close().try_close().is_ok());
}

#[test]
fn publication_disposition_requires_full_exact_current_active_receipt_intent() {
    let fixture = Fixture::new();
    let mut custody = GenerationKeystore::create(
        &fixture.root.path().join("fixture-custody"),
        Arc::clone(&fixture.replica),
        fixture.signer.verifier(),
    )
    .unwrap();
    let namespace = fixture
        .catalog
        .lookup(NamespaceId::from(LOCAL_NAMESPACE))
        .unwrap();
    let receipt = {
        let mut publication = SpacePublicationContinuation::new(
            &fixture.control,
            &fixture.catalog,
            NamespaceId::from(LOCAL_NAMESPACE),
            &mut custody,
            &fixture.ring,
            cache(),
            NonZeroU64::new(4).unwrap(),
        )
        .unwrap();
        let request = StagedSpaceRegistration::new(
            namespace.uuid(),
            SpaceId::from([2; 16]),
            [77; 16],
            200,
            "native-2".into(),
            None,
        )
        .unwrap();
        let SpaceProvisionOutcome::Published(receipt) =
            publication.provision_first(request).unwrap()
        else {
            panic!("first publication")
        };
        let active = publication.active_after_publication(receipt).unwrap();
        assert_eq!(
            active.request(),
            brain_metadata::ActiveSpaceRequest::OriginalRequest
        );
        assert_eq!(active.placement().intent().identity(), receipt.identity());
        receipt
    };
    let placements: TableDefinition<&[u8; 32], &[u8]> = TableDefinition::new("space_placements");
    let mut key = [0; 32];
    key[..16].copy_from_slice(namespace.uuid().as_bytes());
    key[16..].copy_from_slice(receipt.identity().space().0.as_bytes());
    // Keep the generation, request ID and digest, but change the control time.
    let txn = fixture.control.write_txn().unwrap();
    {
        let mut table = txn.open_table(placements).unwrap();
        let mut bytes = table.get(&key).unwrap().unwrap().value().to_vec();
        bytes[65..73].copy_from_slice(&201u64.to_be_bytes());
        table.insert(&key, bytes.as_slice()).unwrap();
    }
    txn.commit().unwrap();
    let before = fs::read(fixture.control.path()).unwrap();
    let publication = SpacePublicationContinuation::new(
        &fixture.control,
        &fixture.catalog,
        NamespaceId::from(LOCAL_NAMESPACE),
        &mut custody,
        &fixture.ring,
        cache(),
        NonZeroU64::new(4).unwrap(),
    )
    .unwrap();
    assert!(matches!(
        publication.active_after_publication(receipt),
        Err(brain_metadata::SpacePublicationError::StalePlacement)
    ));
    drop(publication);
    assert_eq!(fs::read(fixture.control.path()).unwrap(), before);
}

#[test]
fn active_selection_hands_exact_siblings_to_resident_open_before_consuming_pin() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let second = fixture.publish(4);
    let mut custody = fixture.custody();
    let before = fixture.selection_bytes(&second);
    let mut residents = Vec::new();
    for published in [&first, &second] {
        let selected = fixture
            .select(&mut custody, published.paths.identity().space())
            .unwrap();
        assert_eq!(selected.identity(), published.paths.identity());
        assert_eq!(selected.namespace(), NamespaceId::from(LOCAL_NAMESPACE));
        assert_eq!(selected.placement(), published.active);
        let namespace = selected.namespace();
        let pin = selected.pin().unwrap();
        let resident =
            ResidentSpaceRecords::open(pin, namespace, &fixture.catalog, cache()).unwrap();
        assert_eq!(resident.identity(), published.paths.identity());
        let operation_write = resident.try_write(published.paths.identity()).unwrap();
        assert_eq!(
            operation_write.resident().registry_read().unwrap(),
            Some(published.expected.clone())
        );
        drop(operation_write);
        residents.push(resident);
    }
    assert_eq!(fs::read(fixture.control.path()).unwrap(), before.0);
    assert_eq!(
        fs::read(fixture.root.path().join("fixture-custody")).unwrap(),
        before.2
    );
    for resident in residents {
        assert!(resident.begin_close().try_close().is_ok());
    }
}

#[test]
fn active_selection_missing_and_all_pending_states_remain_invisible_without_mutation() {
    let fixture = Fixture::new();
    let sibling = fixture.publish(2);
    let mut custody = fixture.custody();
    let namespace = fixture
        .catalog
        .lookup(NamespaceId::from(LOCAL_NAMESPACE))
        .unwrap();
    let identity = SpaceIdentity::new(
        namespace.uuid(),
        SpaceId(Uuid::from_bytes([6; 16])),
        Uuid::from_bytes([7; 16]),
    )
    .unwrap();
    let paths = SpaceGenerationPaths::new(fixture.root.path(), &namespace, identity).unwrap();
    let before = fixture.selection_bytes(&sibling);
    assert!(matches!(
        fixture.select(&mut custody, identity.space()),
        Err(ActiveSpaceSelectionError::MissingPlacement)
    ));
    assert_eq!(fixture.selection_bytes(&sibling), before);
    assert!(!paths.root().exists());
    assert!(!paths.staged_root().exists());
    let placements = SpacePlacements::new(
        fixture.control.db(),
        namespace.uuid(),
        NonZeroU64::new(4).unwrap(),
    )
    .unwrap();
    let intent = request(identity, [77; 16], 6, 6)
        .reservation(identity)
        .unwrap();
    let ReservePlacement::Reserved(reserved) = placements.reserve(intent).unwrap() else {
        panic!("new pending")
    };
    let before = fixture.selection_bytes(&sibling);
    assert!(matches!(
        fixture.select(&mut custody, identity.space()),
        Err(ActiveSpaceSelectionError::PendingPlacement)
    ));
    assert_eq!(fixture.selection_bytes(&sibling), before);
    assert!(!paths.staged_root().exists());
    // Advance the same owned incomplete intent to each pending phase. Neither
    // custody nor stage existence turns it into a selected Active generation.
    let stage = NewSpaceStage::create(&paths).unwrap();
    let (stage, records) = stage.into_parts().unwrap();
    let snapshot = GenerationRootKeys::new(identity, &mut custody, &fixture.ring)
        .unwrap()
        .mint_root()
        .unwrap();
    let file = records.file_identity();
    let evidence = RecordsEvidence::new(*snapshot.binding().as_bytes(), file).unwrap();
    placements
        .attest_initializing(reserved.intent(), evidence)
        .unwrap();
    for prepared in [false, true] {
        if prepared {
            placements.prepare(intent, evidence).unwrap();
        }
        let before = fixture.selection_bytes(&sibling);
        assert!(matches!(
            fixture.select(&mut custody, identity.space()),
            Err(ActiveSpaceSelectionError::PendingPlacement)
        ));
        assert_eq!(fixture.selection_bytes(&sibling), before);
        assert_eq!(fs::metadata(paths.staged_records()).unwrap().len(), 0);
        assert!(!paths.root().exists());
    }
    drop(records);
    drop(stage);
}

#[test]
fn active_selection_rejects_mismatched_control_before_reading_its_placement() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let sibling = fixture.publish(4);
    let mut custody = fixture.custody();
    let foreign = MetadataDb::open(fixture.root.path().join("foreign-control.redb")).unwrap();
    let before = fixture.selection_bytes(&sibling);
    let foreign_before = fs::read(foreign.path()).unwrap();
    for namespace in [8, 99] {
        assert!(matches!(
            select_active_space(
                &fixture.control,
                &fixture.catalog,
                NamespaceId::from(namespace),
                first.paths.identity().space(),
                &mut custody,
                &fixture.ring,
                NonZeroU64::new(4).unwrap()
            ),
            Err(ActiveSpaceSelectionError::ControlLocatorMismatch)
        ));
    }
    assert!(matches!(
        select_active_space(
            &foreign,
            &fixture.catalog,
            NamespaceId::from(LOCAL_NAMESPACE),
            first.paths.identity().space(),
            &mut custody,
            &fixture.ring,
            NonZeroU64::new(4).unwrap()
        ),
        Err(ActiveSpaceSelectionError::ControlLocatorMismatch)
    ));
    assert_eq!(fixture.selection_bytes(&sibling), before);
    assert_eq!(fs::read(foreign.path()).unwrap(), foreign_before);
    assert_eq!(
        fixture
            .select(&mut custody, sibling.paths.identity().space())
            .unwrap()
            .pin()
            .unwrap()
            .identity(),
        sibling.paths.identity()
    );
}

#[test]
fn active_selection_refuses_wrong_absent_or_destroyed_custody_without_sibling_fallback() {
    for fault in 0..3 {
        let fixture = Fixture::new();
        let first = fixture.publish(2);
        let sibling = fixture.publish(4);
        let mut custody = fixture.custody();
        if fault == 0 {
            fixture.fault_active(&first, 1);
        }
        if fault == 2 {
            let scope = GenerationKeyScope::new(first.paths.identity()).unwrap();
            custody
                .destroy_root(&fixture.signer, scope.names(), 123)
                .unwrap();
        }
        let before = fixture.selection_bytes(&sibling);
        let first_bytes = fs::read(first.paths.records()).unwrap();
        if fault == 1 {
            let absent_path = fixture.root.path().join("owned-absent-target-custody");
            let mut absent = GenerationKeystore::create(
                &absent_path,
                Arc::new(MemoryReplica::new()),
                fixture.signer.verifier(),
            )
            .unwrap();
            // Persist another exact scope, so this is an actual existing store
            // with no target root, rather than a synthetic lookup response.
            GenerationRootKeys::new(sibling.paths.identity(), &mut absent, &fixture.ring)
                .unwrap()
                .mint_root()
                .unwrap();
            let absent_before = fs::read(&absent_path).unwrap();
            assert!(matches!(
                fixture.select(&mut absent, first.paths.identity().space()),
                Err(ActiveSpaceSelectionError::KeyAbsent)
            ));
            assert_eq!(fs::read(&absent_path).unwrap(), absent_before);
        } else {
            let result = fixture.select(&mut custody, first.paths.identity().space());
            match fault {
                0 => assert!(matches!(
                    result,
                    Err(ActiveSpaceSelectionError::Key(GenerationKeyError::Custody(
                        KeystoreError::GenerationBindingMismatch
                    )))
                )),
                2 => assert!(matches!(
                    result,
                    Err(ActiveSpaceSelectionError::KeyDestroyed)
                )),
                _ => unreachable!(),
            }
        }
        assert_eq!(fixture.selection_bytes(&sibling), before);
        assert_eq!(fs::read(first.paths.records()).unwrap(), first_bytes);
        assert_eq!(
            fixture
                .select(&mut custody, sibling.paths.identity().space())
                .unwrap()
                .pin()
                .unwrap()
                .identity(),
            sibling.paths.identity()
        );
        assert_eq!(fixture.selection_bytes(&sibling), before);
    }
}

#[test]
fn active_selection_does_not_touch_records_until_pin_and_never_recreates_missing_or_replaced_file()
{
    for replaced in [false, true] {
        let fixture = Fixture::new();
        let first = fixture.publish(2);
        let sibling = fixture.publish(4);
        let mut custody = fixture.custody();
        let retained = fixture.root.path().join("retained-original-records");
        fs::rename(first.paths.records(), &retained).unwrap();
        let original_bytes = fs::read(&retained).unwrap();
        if replaced {
            fs::copy(sibling.paths.records(), first.paths.records()).unwrap();
        }
        let foreign_bytes = replaced.then(|| fs::read(first.paths.records()).unwrap());
        let before = fixture.selection_bytes(&sibling);
        // Selection succeeds with absent/foreign records: it cannot have
        // pinned or opened that file. File admission belongs to consuming pin.
        let selected = fixture
            .select(&mut custody, first.paths.identity().space())
            .unwrap();
        assert_eq!(fixture.selection_bytes(&sibling), before);
        let result = selected.pin();
        if replaced {
            // The manifest still names the original records file, so the pin
            // holds; opening the foreign records file is refused.
            assert!(matches!(
                result.unwrap().open_clean(cache()),
                Err(SpaceRecordsError::OwnerRecordMismatch)
            ));
            assert_eq!(
                Some(fs::read(first.paths.records()).unwrap()),
                foreign_bytes
            );
        } else {
            assert!(matches!(
                result,
                Err(ActiveSpaceSelectionError::Records(
                    SpaceRecordsError::Generation(GenerationIoError::Missing)
                ))
            ));
            assert!(!first.paths.records().exists());
        }
        assert_eq!(fs::read(&retained).unwrap(), original_bytes);
        assert_eq!(fixture.selection_bytes(&sibling), before);
        assert_eq!(
            fixture
                .select(&mut custody, sibling.paths.identity().space())
                .unwrap()
                .pin()
                .unwrap()
                .identity(),
            sibling.paths.identity()
        );
        assert_eq!(fixture.selection_bytes(&sibling), before);
    }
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
    let operation_write = resident.try_write(first.paths.identity()).unwrap();
    let operation = operation_write.resident();
    let other_write = sibling.try_write(second.paths.identity()).unwrap();
    let other = other_write.resident();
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
        Err(ResidentSpaceRecordsError::Registration(ref error))
            if matches!(
                **error,
                SpaceRegistrationError::Records(SpaceRecordsError::WrongGeneration)
            )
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
    drop(operation_write);
    assert!(pending.try_close().is_ok());
    drop(other_write);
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
        let operation_write = resident.try_write(first.paths.identity()).unwrap();
        let operation = operation_write.resident();
        let result = operation.read_active_creation(wrong);
        match fault {
            0 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(ref error))
                    if matches!(
                        **error,
                        SpaceRegistrationError::Records(SpaceRecordsError::WrongGeneration)
                    )
            )),
            1 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(ref error))
                    if matches!(
                        **error,
                        SpaceRegistrationError::Records(SpaceRecordsError::KeyBindingMismatch)
                    )
            )),
            2 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(ref error))
                    if matches!(
                        **error,
                        SpaceRegistrationError::Records(SpaceRecordsError::FileEvidenceMismatch)
                    )
            )),
            _ => unreachable!(),
        }
        let own_write = sibling.try_write(second.paths.identity()).unwrap();
        let own = own_write.resident();
        assert_eq!(
            own.read_active_creation(sibling_decision).unwrap(),
            (true, second.expected)
        );
        drop(operation_write);
        drop(own_write);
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
        let operation_write = resident.try_write(first.paths.identity()).unwrap();
        let operation = operation_write.resident();
        let result = operation.read_active_creation(decision);
        match fault {
            0 | 2 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(ref error))
                    if matches!(
                        **error,
                        SpaceRegistrationError::MissingResult
                    )
            )),
            1 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(ref error))
                    if matches!(
                        **error,
                        SpaceRegistrationError::ReceiptFormat
                    )
            )),
            3 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(ref error))
                    if matches!(
                        **error,
                        SpaceRegistrationError::RowMismatch
                    )
            )),
            5 => assert!(matches!(
                result,
                Err(ResidentSpaceRecordsError::Registration(ref error))
                    if matches!(
                        **error,
                        SpaceRegistrationError::ReceiptMismatch
                    )
            )),
            _ => unreachable!(),
        }
        let sibling = fixture.open(&second);
        let own_write = sibling.try_write(second.paths.identity()).unwrap();
        let own = own_write.resident();
        let sibling_decision = fixture.decision(&second, [77; 16]);
        assert_eq!(
            own.read_active_creation(sibling_decision).unwrap().1,
            second.expected
        );
        drop(operation_write);
        drop(own_write);
        assert!(resident.begin_close().try_close().is_ok());
        assert!(sibling.begin_close().try_close().is_ok());
    }
}

#[test]
fn changed_persisted_owner_is_refused_before_resident_installation() {
    let fixture = Fixture::new();
    let first = fixture.publish(2);
    let pin = fixture.pin(&first);
    fixture.fault_records(&first, 4);
    assert!(matches!(
        ResidentSpaceRecords::open(
            pin,
            NamespaceId::from(LOCAL_NAMESPACE),
            &fixture.catalog,
            cache(),
        ),
        Err(ResidentSpaceRecordsError::Records(
            SpaceRecordsError::OwnerRecordMismatch
        ))
    ));
}

#[test]
fn truncated_persisted_owner_is_refused_before_resident_installation() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let pin = fixture.pin(&published);
    let db = fixture.pin(&published).open_clean(cache()).unwrap();
    let txn = db.write_txn().unwrap();
    {
        let owner_table: TableDefinition<&str, &[u8]> =
            TableDefinition::new("__space_records_owner");
        let mut owners = txn.open_table(owner_table).unwrap();
        let mut bytes = owners.get("generation").unwrap().unwrap().value().to_vec();
        bytes.truncate(bytes.len() - 1);
        owners.insert("generation", bytes.as_slice()).unwrap();
    }
    txn.commit().unwrap();
    drop(db);

    assert!(matches!(
        ResidentSpaceRecords::open(
            pin,
            NamespaceId::from(LOCAL_NAMESPACE),
            &fixture.catalog,
            cache(),
        ),
        Err(ResidentSpaceRecordsError::Records(
            SpaceRecordsError::OwnerRecordFormat(_)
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
    let first_use_write = resident.try_write(first.paths.identity()).unwrap();
    let first_use = first_use_write.resident();
    let second_use_write = sibling.try_write(second.paths.identity()).unwrap();
    let second_use = second_use_write.resident();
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
            resident.try_read(foreign),
            Err(ResidentSpaceRecordsError::Access(
                SpaceAccessError::WrongGeneration
            ))
        ));
        assert!(matches!(
            resident.try_write(foreign),
            Err(ResidentSpaceRecordsError::Access(
                SpaceAccessError::WrongGeneration
            ))
        ));
    }
    assert_eq!(
        second_use.registry_read().unwrap(),
        Some(second.expected.clone())
    );
    drop(first_use_write);
    drop(second_use_write);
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
    let pinned_use_write = resident.try_write(identity).unwrap();
    let pinned_use = pinned_use_write.resident();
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
    drop(pinned_use_write);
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
    let operation_write = reopened.try_write(identity).unwrap();
    let operation = operation_write.resident();
    assert_eq!(operation.registry_read().unwrap(), Some(published.expected));
    drop(operation_write);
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
        ),
        Err(ResidentSpaceRecordsError::NamespaceLocatorMismatch)
    ));
    let operation_write = sibling.try_write(second.paths.identity()).unwrap();
    let operation = operation_write.resident();
    assert_eq!(operation.registry_read().unwrap(), Some(second.expected));
    drop(operation_write);
    assert!(sibling.begin_close().try_close().is_ok());
}

#[test]
fn dropping_close_observer_cannot_release_a_live_operation_file() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let resident = fixture.open(&published);
    let first_write = resident.try_write(published.paths.identity()).unwrap();
    let first = first_write.resident();
    let second = resident.try_read(published.paths.identity()).unwrap();
    assert!(matches!(
        resident.try_write(published.paths.identity()),
        Err(ResidentSpaceRecordsError::Access(
            SpaceAccessError::WriterHeld
        ))
    ));
    drop(second);
    drop(resident.begin_close());
    assert!(fixture.pin(&published).open_clean(cache()).is_err());
    assert_eq!(
        first.registry_read().unwrap(),
        Some(published.expected.clone())
    );
    drop(first_write);
    let reopened = fixture.open(&published);
    assert!(reopened.begin_close().try_close().is_ok());
}

/// Rebuilds a lowered graph recall plan with the graph leaf's edge-entry bound set to `rows`.
fn with_graph_rows(
    query: RecallFixtureQuery<'_>,
    identity: SpaceIdentity,
    rows: u64,
) -> ExactRecallPlan {
    let plan = query.plan(identity);
    let bound = query.bound(identity);
    let Some(hydrated @ PhysicalPlan::Unary(hydrate)) = plan.pipeline() else {
        panic!("expected hydrate");
    };
    let limited @ PhysicalPlan::Unary(limit) = hydrate.input() else {
        panic!("expected limit");
    };
    let ranked @ PhysicalPlan::Fuse(fuse) = limit.input() else {
        panic!("expected fused lanes");
    };
    let lanes = fuse
        .inputs()
        .iter()
        .map(|lane| {
            let PhysicalPlan::Access(access) = lane else {
                panic!("expected unfiltered access lanes");
            };
            let budget = lane.budget();
            let budget = if access.strategy() == AccessStrategy::Graph {
                OperatorBudget::new(rows, budget.candidates(), budget.bytes(), budget.fanout())
            } else {
                budget
            };
            PhysicalPlan::leaf(
                &bound,
                lane.scope(),
                access.strategy(),
                budget,
                lane.estimate(),
            )
            .unwrap()
        })
        .collect();
    let fused =
        PhysicalPlan::fuse(lanes, fuse.rrf_k(), ranked.budget(), ranked.estimate()).unwrap();
    let limited = PhysicalPlan::unary(
        fused,
        limit.operator(),
        limited.budget(),
        limited.estimate(),
    )
    .unwrap();
    ExactRecallPlan::Pipeline(
        PhysicalPlan::unary(
            limited,
            hydrate.operator(),
            hydrated.budget(),
            hydrated.estimate(),
        )
        .unwrap(),
    )
}

fn seed_recall_reference_peers(fixture: &Fixture, published: &Published, peers: u64) -> MemoryId {
    let anchor = recall_id(1);
    seed_recall_document_rows(
        fixture,
        published,
        std::iter::once((1, "orchard seed")).chain((2..=peers + 1).map(|slot| (slot, "other"))),
        |_| None,
    );
    seed_recall_edges(
        fixture,
        published,
        anchor,
        (2..=peers + 1).map(|slot| NodeRef::Memory(recall_id(slot))),
    );
    anchor
}

fn seed_recall_event(fixture: &Fixture, published: &Published, peers: u64) {
    use brain_core::nodes::statement::EvidenceSpan;
    use brain_core::nodes::{
        EventContribution, EventId, EventIdentity, EventParticipant, EventRecord, EventRole,
        EventSourceKey, EventTime, EventTimes, UnresolvedEventTimeReason,
    };
    use brain_core::{PredicateId, SourceGroup};
    use brain_metadata::{publish_event, RowScope};

    let keys = recall_keys(None).unwrap();
    let anchor = recall_id(1);
    let text = "orchard event witness";
    put_generation_content(
        fixture,
        published,
        &keys,
        anchor,
        None,
        Some(text),
        Some(recall_unit_vector()),
    );
    seed_recall_documents(fixture, published, 2..=peers + 1, text);
    let peer_rows: Vec<_> = (2..=peers + 1)
        .map(recall_id)
        .map(|id| {
            let mut row = resident_memory_row(published, id, 21);
            row.text_size = text.len() as u32;
            (id, row)
        })
        .collect();
    populate_resident_memories(fixture, published, &peer_rows);
    let evidence: Vec<_> = (1..=peers + 1).map(|slot| vec![recall_id(slot)]).collect();
    let receipts = seed_authored_claims(
        fixture,
        published,
        CLAIM_SUBJECT,
        CLAIM_PREDICATE,
        &evidence,
    );
    let identity = published.paths.identity();
    let scope = RowScope::new(NamespaceId::from(LOCAL_NAMESPACE), identity.space());
    let event_source =
        |memory| EventSourceKey::new(EvidenceSpan::whole(memory, text).unwrap(), 1, 0);
    let event_id = EventId::from_source(identity.generation(), event_source(anchor));
    let db = fixture.pin(published).open_clean(cache()).unwrap();
    let txn = db.write_txn().unwrap();
    let event = EventRecord::new(
        EventIdentity::Canonical(event_id),
        None,
        PredicateId::from(receipts[0].predicate_id()),
        EventTimes::new(
            EventTime::Unresolved {
                reason: UnresolvedEventTimeReason::Absent,
            },
            None,
            11,
        ),
        vec![EventParticipant::new(
            EntityId::from_bytes(CLAIM_SUBJECT),
            EventRole::Participant,
        )],
        evidence
            .iter()
            .zip(&receipts)
            .map(|(cited, receipt)| {
                EventContribution::new(
                    event_source(cited[0]),
                    SourceGroup::from_group_id(0),
                    receipt.stored_statement_id(),
                )
            })
            .collect(),
    )
    .unwrap();
    publish_event(&txn, scope, &event).unwrap();
    txn.commit().unwrap();
}

fn event_graph_query(vector: &RecallVector) -> RecallFixtureQuery<'_> {
    RecallFixtureQuery {
        vector: Some(([20; 16], vector)),
        include_graph: true,
        limit: 8,
        ..RecallFixtureQuery::lexical("")
    }
}

fn event_graph_inputs<'a>(
    query: RecallFixtureQuery<'a>,
    keys: &'a dyn brain_metadata::EntityKeys,
) -> ExactRecallInputs<'a> {
    // The semantic lane surfaces the event anchor. Its peers match the graph
    // cue through stored event witnesses and have no vector or lexical lane.
    ExactRecallInputs::new("orchard", query.vector, query.threshold).with_passage_search(
        Some(keys),
        &|_, _| true,
        &[],
        None,
        true,
    )
}

#[test]
fn exact_recall_event_walk_uses_the_lower_plan_and_caller_entry_bound() {
    use brain_protocol::ops::memory::{RecallTraceLane, RecallTraceOccurrenceCap, RecallTraceWork};

    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    seed_recall_event(&fixture, &published, 3);
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let vector = recall_unit_vector();
    let inventory_keys = recall_keys(None).unwrap();
    let query = event_graph_query(&vector);
    for (plan_limit, caller_limit, visited_limit, hits_expected) in
        [(64, 64, 64, 4), (2, 64, 2, 1), (64, 2, 2, 1)]
    {
        let plan = with_graph_rows(query, identity, plan_limit);
        for capture_trace in [false, true] {
            let (hits, metrics) = operation
                .execute_exact_recall(
                    &plan,
                    QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
                    event_graph_inputs(query, &inventory_keys)
                        .with_graph_edge_entries(caller_limit),
                    |_| true,
                    recall_keys,
                    capture_trace,
                )
                .expect("bounded event walk returns a page")
                .into_parts();
            assert_eq!(hits.len(), hits_expected);
            assert_eq!(metrics.is_some(), capture_trace);
            if let Some(metrics) = metrics {
                let walk = metrics.occurrence();
                assert_eq!(walk.admissions(), hits_expected - 1);
                assert_eq!(
                    walk.cap(),
                    (visited_limit == 2).then_some(RecallTraceOccurrenceCap::Visited)
                );
                assert!((1..=visited_limit).contains(&walk.visited()));
                let trace = metrics.diagnostics().multihop.as_ref().unwrap();
                let lane = trace
                    .lanes
                    .as_ref()
                    .unwrap()
                    .rows
                    .iter()
                    .find(|row| {
                        row.lane == RecallTraceLane::OccurrenceWalk
                            && row.work == RecallTraceWork::EdgeVisits
                    })
                    .unwrap();
                assert_eq!(lane.ceiling, visited_limit as u64);
                assert_eq!(lane.consumed, walk.visited() as u64);
            }
        }
    }
}

#[test]
fn exact_recall_event_walk_uses_plan_fanout() {
    use brain_protocol::ops::memory::RecallTraceOccurrenceCap;

    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    seed_recall_event(&fixture, &published, 2);
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let vector = recall_unit_vector();
    let inventory_keys = recall_keys(None).unwrap();
    for (graph_fanout, peers, cap) in [
        (1, 0, Some(RecallTraceOccurrenceCap::Peers)),
        (2, 1, Some(RecallTraceOccurrenceCap::Peers)),
        (3, 2, None),
    ] {
        let query = RecallFixtureQuery {
            graph_fanout,
            ..event_graph_query(&vector)
        };
        let (hits, metrics) = query
            .execute_with_inputs(
                operation,
                &query.plan(identity),
                event_graph_inputs(query, &inventory_keys),
            )
            .expect("bounded event walk returns a page")
            .into_parts();
        assert_eq!(hits.len(), 1 + peers);
        let metrics = metrics.unwrap();
        let walk = metrics.occurrence();
        assert_eq!(walk.admissions(), peers);
        assert_eq!(walk.cap(), cap);
    }
}

fn hit_edges(output: ExactRecallOutput, id: MemoryId) -> (Vec<(EdgeKind, MemoryId, f32)>, u64) {
    let hit = output
        .into_parts()
        .0
        .into_iter()
        .map(|hit| hit.into_parts())
        .find(|(row, ..)| row.memory_id() == id)
        .expect("memory is a hit");
    let edges = hit.3.expect("edges requested");
    (
        edges
            .rows
            .iter()
            .map(|(kind, peer, data)| (*kind, *peer, data.weight))
            .collect(),
        edges.total,
    )
}

#[test]
fn overlay_recall_lists_pending_symmetric_edge_from_target() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let anchor = recall_id(1);
    put_generation_content(
        &fixture,
        &published,
        &recall_keys(None).unwrap(),
        anchor,
        None,
        Some("orchard anchor"),
        None,
    );
    let query = RecallFixtureQuery {
        include_edges: true,
        overlay: true,
        limit: 8,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    for (kind, weight, listed) in [
        (EdgeKind::SimilarTo, 0.6, true),
        (EdgeKind::Contradicts, -0.4, true),
        (EdgeKind::Caused, 0.5, false),
    ] {
        let target = recall_id(2);
        let mut row = resident_memory_row(&published, target, 20);
        row.text_size = "orchard target".len() as u32;
        let mut inputs = query.inputs();
        inputs
            .overlay_encode(
                row,
                "orchard target".into(),
                recall_unit_vector(),
                Vec::new(),
                None,
            )
            .unwrap();
        inputs.overlay_link(anchor, kind, target, weight).unwrap();
        let hits = query
            .execute_with_inputs(operation, &query.plan(identity), inputs)
            .unwrap();
        let (edges, total) = hit_edges(hits, target);
        if listed {
            assert_eq!(edges, [(kind, anchor, weight)], "{kind:?}");
            assert_eq!(total, 1);
        } else {
            assert!(edges.is_empty(), "{kind:?}");
            assert_eq!(total, 0);
        }
    }
}

#[test]
fn overlay_recall_pending_link_replaces_committed_edge() {
    let fixture = Fixture::new();
    let published = fixture.publish(2);
    let identity = published.paths.identity();
    let anchor = seed_recall_reference_peers(&fixture, &published, 1);
    let peer = recall_id(2);
    let query = RecallFixtureQuery {
        include_edges: true,
        overlay: true,
        limit: 8,
        ..RecallFixtureQuery::lexical("orchard")
    };
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let edges_of_anchor = |inputs| {
        let hits = query
            .execute_with_inputs(operation, &query.plan(identity), inputs)
            .unwrap();
        hit_edges(hits, anchor)
    };
    let mut committed = query.inputs();
    committed.attach_txn_overlay();
    assert_eq!(
        edges_of_anchor(committed),
        (vec![(EdgeKind::References, peer, 0.5)], 1)
    );

    let mut replaced = query.inputs();
    replaced
        .overlay_link(anchor, EdgeKind::References, peer, 0.9)
        .unwrap();
    assert_eq!(
        edges_of_anchor(replaced),
        (vec![(EdgeKind::References, peer, 0.9)], 1)
    );

    let mut repeated = query.inputs();
    for weight in [0.3, 0.8] {
        repeated
            .overlay_link(anchor, EdgeKind::References, peer, weight)
            .unwrap();
    }
    assert_eq!(
        edges_of_anchor(repeated),
        (vec![(EdgeKind::References, peer, 0.8)], 1)
    );

    let mut relinked = query.inputs();
    relinked
        .overlay_unlink(anchor, EdgeKind::References, peer)
        .unwrap();
    relinked
        .overlay_link(anchor, EdgeKind::References, peer, 0.7)
        .unwrap();
    assert_eq!(
        edges_of_anchor(relinked),
        (vec![(EdgeKind::References, peer, 0.7)], 1)
    );

    let mut unlinked = query.inputs();
    unlinked
        .overlay_link(anchor, EdgeKind::References, peer, 0.7)
        .unwrap();
    unlinked
        .overlay_unlink(anchor, EdgeKind::References, peer)
        .unwrap();
    assert_eq!(edges_of_anchor(unlinked), (Vec::new(), 0));
}

#[test]
fn overlay_recall_claims_drop_evidence_the_transaction_forgot() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    seed_claim_memories(&fixture, &published, &[1, 2, 3]);
    seed_claims(
        &fixture,
        &published,
        CLAIM_SUBJECT,
        CLAIM_PREDICATE,
        &[vec![recall_id(1)], vec![recall_id(2), recall_id(3)]],
    );
    let plan = claim_plan(identity, CLAIM_SUBJECT, CLAIM_PREDICATE, false);
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    let read = |forgotten: &[u64]| {
        let mut inputs = RecallFixtureQuery::lexical("orchard").inputs();
        inputs.attach_txn_overlay();
        for slot in forgotten {
            inputs.overlay_tombstone(recall_id(*slot)).unwrap();
        }
        let output = operation
            .execute_exact_recall(
                &plan,
                QueryDeadline::new(recall_fixture_deadline(), Arc::default()),
                inputs,
                |_| true,
                recall_keys,
                true,
            )
            .unwrap();
        let claim = output.claim().unwrap();
        let mut cites: Vec<_> = claim
            .claims()
            .iter()
            .flat_map(|claim| claim.cites.clone())
            .collect();
        cites.sort();
        let dropped = claim.dropped_forgotten();
        let texts = claim_texts(&output);
        let dead_rows = output
            .into_parts()
            .1
            .and_then(|metrics| metrics.claim().map(|lane| lane.dead_rows()));
        (texts, cites, dropped, dead_rows)
    };

    let (texts, cites, dropped, dead_rows) = read(&[1]);
    assert_eq!(texts, ["value-1"]);
    assert_eq!(cites, [recall_id(2), recall_id(3)]);
    assert_eq!((dropped, dead_rows), (1, Some(1)));

    let (texts, cites, dropped, _) = read(&[2]);
    assert_eq!(texts, ["value-0", "value-1"]);
    assert_eq!(cites, [recall_id(1), recall_id(3)]);
    assert_eq!(dropped, 0);

    // A transaction that forgot nothing reads the committed cell.
    let (texts, cites, dropped, _) = read(&[]);
    assert_eq!(texts, ["value-0", "value-1"]);
    assert_eq!(cites.len(), 3);
    assert_eq!(dropped, 0);
}

const FRAME_RECALL_MODEL: u8 = 6;

/// Seed rows sealed under the space payload key, one frame per group, so a
/// group of several rows lands in a single multi-row frame.
fn put_recall_vector_frames(
    fixture: &Fixture,
    published: &Published,
    keys: &dyn SubjectDataKeys,
    groups: &[Vec<(MemoryId, RecallVector)>],
) {
    use brain_metadata::{memory_vector_pointer_put, SealedUnder, VectorPointer};
    use brain_storage::frames::pipeline::FrameAppender;
    use brain_storage::frames::writer::FrameKey;

    let (db, pin) = fixture.pin(published).open_clean_pinned(cache()).unwrap();
    let scope = brain_metadata::RowScope::new(
        NamespaceId::from(LOCAL_NAMESPACE),
        published.paths.identity().space(),
    );
    let crypto = brain_metadata::FrameCrypto::new(scope, keys);
    let key = FrameKey {
        space: scope.space(),
        subject: None,
    };
    let mut appender = FrameAppender::open(
        pin.generation().frame_paths().unwrap(),
        scope.space(),
        "memory_embedding",
    )
    .unwrap();
    let txn = db.write_txn().unwrap();
    let record = next_fixture_record(&db, scope);
    let mut placements = Vec::new();
    {
        let mut memories = txn.open_table(MEMORIES_TABLE).unwrap();
        let mut versions = VersionWriter::open(&txn, scope).unwrap();
        for group in groups {
            for (id, vector) in group {
                let mut row = resident_memory_row(published, *id, FRAME_RECALL_MODEL);
                row.text_size = 3;
                memories.insert(id.to_be_bytes(), &row).unwrap();
                MemoryVersion::publish(&mut versions, record, &row).unwrap();
                let keying = MemoryKeying::of_row(scope, &row).unwrap();
                put_text_keyed(&txn, Some(keys), &keying, *id, b"row").unwrap();
                placements.extend(appender.push(&crypto, key, id.raw(), *vector).unwrap());
            }
            placements.extend(appender.flush(&crypto).unwrap());
        }
    }
    for placement in placements {
        let pointer = VectorPointer::new(
            placement.segment,
            placement.frame_offset,
            placement.row_index,
            SealedUnder::Space,
        )
        .unwrap();
        memory_vector_pointer_put(&txn, MemoryId::from_raw(placement.row_id), pointer).unwrap();
    }
    txn.commit().unwrap();
    drop(db);
    drop(pin);
}

/// Descriptors this process holds on anything under `dir`.
fn descriptors_under(dir: &std::path::Path) -> usize {
    let dir = fs::canonicalize(dir).unwrap();
    fs::read_dir("/proc/self/fd")
        .unwrap()
        .filter_map(|entry| fs::read_link(entry.unwrap().path()).ok())
        .filter(|target| target.starts_with(&dir))
        .count()
}

#[test]
fn exact_recall_opens_each_segment_once_and_decodes_each_frame_once() {
    const SINGLE_ROWS: u64 = 40;
    const GROUPED_ROWS: u64 = 4;

    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    let keys = InMemoryEntityKeys::new([8; 32]);
    let query_vector = recall_unit_vector();
    let vector_for = |slot: u64| {
        let mut vector = query_vector;
        vector[1] = slot as f32 / 10.0;
        vector
    };
    let mut groups: Vec<_> = (1..=SINGLE_ROWS)
        .map(|slot| vec![(recall_id(slot), vector_for(slot))])
        .collect();
    groups.push(
        (SINGLE_ROWS + 1..=SINGLE_ROWS + GROUPED_ROWS)
            .map(|slot| (recall_id(slot), vector_for(slot)))
            .collect(),
    );
    put_recall_vector_frames(&fixture, &published, &keys, &groups);
    let frames = groups.len() as u64;
    let seeded = SINGLE_ROWS + GROUPED_ROWS;

    // The per-row read, which holds no segment handle, returns exactly what was written.
    {
        let (db, pin) = fixture.pin(&published).open_clean_pinned(cache()).unwrap();
        let txn = db.read_txn().unwrap();
        let table = txn.open_table(MEMORIES_TABLE).unwrap();
        for slot in 1..=seeded {
            let row = table
                .get(recall_id(slot).to_be_bytes())
                .unwrap()
                .unwrap()
                .value();
            let read = read_generation_memory_frame(
                pin.generation(),
                &txn,
                NamespaceId::from(LOCAL_NAMESPACE),
                &row,
                &keys,
            )
            .unwrap();
            assert_eq!(read, Some(vector_for(slot)));
        }
    }

    let cosine = |vector: &RecallVector| {
        let dot: f32 = vector.iter().zip(&query_vector).map(|(a, b)| a * b).sum();
        let norm: f32 = vector.iter().map(|value| value * value).sum::<f32>().sqrt();
        dot / norm
    };
    let expected_order = |extra: Option<(MemoryId, RecallVector)>| {
        let mut scored: Vec<_> = (1..=seeded)
            .map(|slot| (recall_id(slot), cosine(&vector_for(slot))))
            .chain(extra.map(|(id, vector)| (id, cosine(&vector))))
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        scored
    };

    let query = RecallFixtureQuery {
        vector: Some(([FRAME_RECALL_MODEL; 16], &query_vector)),
        limit: 50,
        ..RecallFixtureQuery::lexical("")
    };
    let plan = query.plan(identity);
    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    // Hits are the leading candidates the recall's shape admits, in score
    // order; the lane's candidates carry every scored row.
    let recall =
        |operation: &ResidentSpaceUse, expected: &[(MemoryId, f32)]| -> (u64, u64, u64, u64) {
            let (hits, metrics) = query
                .execute(operation, &plan, |_| true, recall_keys)
                .unwrap()
                .into_parts();
            let ids: Vec<_> = hits
                .into_iter()
                .map(|hit| hit.into_parts().0.memory_id())
                .collect();
            let expected_ids: Vec<_> = expected.iter().map(|(id, _)| *id).collect();
            assert!(!ids.is_empty());
            assert_eq!(ids, expected_ids[..ids.len()]);
            let metrics = metrics.unwrap();
            let lane = metrics.semantic().unwrap();
            assert_eq!(lane.candidates().len(), expected.len());
            for (candidate, (id, score)) in lane.candidates().iter().zip(expected) {
                assert_eq!(candidate.id, RankedItemId::Memory(*id));
                assert!((candidate.score - score).abs() < 1e-4);
            }
            (
                lane.segment_opens(),
                lane.frame_decodes(),
                lane.cache_hits(),
                lane.frame_opens(),
            )
        };

    let expected = expected_order(None);
    // Every frame decodes once; the three trailing rows of the grouped frame
    // are served from it.
    assert_eq!(
        recall(operation, &expected),
        (1, frames, GROUPED_ROWS - 1, seeded)
    );
    // The held descriptor serves the next RECALL without reopening.
    assert_eq!(
        recall(operation, &expected),
        (0, frames, GROUPED_ROWS - 1, seeded)
    );

    // A row appended to the live segment is visible to the next RECALL, which
    // extends its index over the held descriptor instead of reopening.
    let appended = MemoryId::pack(LOCAL_NAMESPACE, 0, 1);
    let payload = resident_encode_payload(identity, appended, &keys, "appended", [20; 32]);
    operation
        .commit_encode(published.active, Lsn(11), &payload, &keys)
        .unwrap();
    let expected = expected_order(Some((appended, RESIDENT_ENCODE_VECTOR)));
    assert_eq!(expected.len() as u64, seeded + 1);
    let (opens, decodes, hits, scored) = recall(operation, &expected);
    assert_eq!(opens, 0);
    assert_eq!(
        (decodes, hits, scored),
        (frames + 1, GROUPED_ROWS - 1, seeded + 1)
    );
}

#[test]
fn exact_recall_releases_segment_descriptors_when_the_resident_closes() {
    let fixture = Fixture::new();
    let published = fixture.publish_fresh(2);
    let identity = published.paths.identity();
    let keys = InMemoryEntityKeys::new([8; 32]);
    let vector = recall_unit_vector();
    let groups: Vec<_> = (1..=3)
        .map(|slot| vec![(recall_id(slot), vector)])
        .collect();
    put_recall_vector_frames(&fixture, &published, &keys, &groups);
    let query = RecallFixtureQuery {
        vector: Some(([FRAME_RECALL_MODEL; 16], &vector)),
        ..RecallFixtureQuery::lexical("")
    };
    let plan = query.plan(identity);
    let vectors = published.paths.vectors();
    assert_eq!(descriptors_under(&vectors), 0);

    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    query
        .execute(operation, &plan, |_| true, recall_keys)
        .unwrap();
    assert!(
        descriptors_under(&vectors) > 0,
        "the resident holds its segment"
    );
    drop(operation_write);
    assert!(resident.begin_close().try_close().is_ok());
    assert_eq!(descriptors_under(&vectors), 0);

    let resident = fixture.open(&published);
    let operation_write = resident.try_write(identity).unwrap();
    let operation = operation_write.resident();
    query
        .execute(operation, &plan, |_| true, recall_keys)
        .unwrap();
    assert!(descriptors_under(&vectors) > 0);
    drop(operation_write);
    drop(resident);
    assert_eq!(descriptors_under(&vectors), 0);
}

use brain_server::config;
mod support_derived;
mod support_harness;

/// A shard that dies on either side of an ENCODE's records commit recovers
/// per-space stats equal to a recount of the recovered rows, with the memory
/// applied once. Lost stats read `Unindexed` until the stats owner publishes
/// them, and are never published inexact.
#[cfg(feature = "wal-crash-test-hooks")]
mod stats_crash {
    use super::*;
    use crate::support_derived::{active_records, open_copy, Client, Space, POLL_INTERVAL};
    use crate::support_harness::{
        start_with_real_keystore_drain_disabled,
        start_with_real_keystore_with_dispatcher_paused_after_sync, stub_dispatcher, Server,
    };
    use brain_metadata::space_stats::{
        purge_space_stats, read_space_state, RedbSpaceStats, StatsAnswer, StatsDimension,
        StatsProvider,
    };
    use brain_metadata::{read_space_encode_receipt, RowScope};
    use brain_ops::{DispatchOutcome, RequestCaller};
    use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
    use brain_protocol::ops::space_state::{Known, SpaceStateResponse};
    use brain_protocol::{EncodeRequest, EncodeResponse, WaitMode};
    use brain_server::shard::ShardSpawnConfig;
    use brain_storage::wal::{WalReader, WalRecordKind};
    use std::path::{Path, PathBuf};
    use std::process::{Command, Stdio};

    const NAMESPACE: &str = "tenant_stats_crash";
    const SPACE: Space = Space::new(NAMESPACE, "stats");
    const SUBJECT: &str = "stats-subject";
    const REQUEST: [u8; 16] = [0x73; 16];
    const CHILD_DATA: &str = "BRAIN_STATS_CRASH_DATA";
    const CHILD_WINDOW: &str = "BRAIN_STATS_CRASH_WINDOW";
    const SYNC_MARKER: &str = "stats-crash-synced";
    const CRASH_EXIT: i32 = 73;
    const DEADLINE: Duration = Duration::from_secs(30);
    const KIND: StatsDimension = StatsDimension::Kind(MemoryKind::Episodic as u8);

    /// Where the shard dies relative to the ENCODE's records commit.
    #[derive(Clone, Copy, Debug)]
    enum Window {
        /// The WAL record is synced; the records store has not committed it.
        Synced,
        /// The write was acknowledged: its WAL record is durable and the
        /// records store committed it non-durably, so the crash image holds
        /// the commit only if a shard checkpoint made it durable first.
        Acknowledged,
    }

    impl Window {
        fn name(self) -> &'static str {
            match self {
                Self::Synced => "synced",
                Self::Acknowledged => "acknowledged",
            }
        }
    }

    /// The stats the restarted shard finds in the crash image.
    #[derive(Clone, Copy, Debug)]
    enum Image {
        /// Exactly as the crash left them.
        AsCrashed,
        /// Purged, so the stats owner must rebuild them.
        StatsLost,
    }

    /// The process that dies in a crash window, killed if the test ends first.
    struct Child(std::process::Child);

    impl Drop for Child {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }

    async fn encode(server: &Server) -> EncodeResponse {
        let caller = RequestCaller::from_scope(
            SpaceId::from(SPACE.id()),
            [0; 16],
            [1; 16],
            NAMESPACE.into(),
            brain_metadata::api_keys::bits::ENCODE,
        )
        .with_operation_key(REQUEST);
        let request = RequestBody::Encode(EncodeRequest {
            source_context: Some((&dated_source_context(1)).into()),
            text: "one durable memory across the stats crash".into(),
            session_id: 0,
            txn_id: None,
            act_as: None,
            wait: WaitMode::Ack,
            allow_duplicates: false,
        });
        match server.handles[0]
            .dispatch_op(request, caller, tracing::Span::current())
            .await
            .expect("dispatch scoped ENCODE")
        {
            DispatchOutcome::Single(ResponseBody::Encode(response)) => response,
            _ => panic!("expected the scoped ENCODE response"),
        }
    }

    /// Run only as the child of [`crash`]: exits with [`CRASH_EXIT`] inside
    /// the window `CHILD_WINDOW` names, without stopping the server.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn crash_child() {
        let Some(data) = std::env::var_os(CHILD_DATA) else {
            return;
        };
        let data = PathBuf::from(data);
        match std::env::var(CHILD_WINDOW).expect("crash window").as_str() {
            "synced" => {
                let marker = data.join(SYNC_MARKER);
                let server = start_with_real_keystore_with_dispatcher_paused_after_sync(
                    &data,
                    &marker,
                    stub_dispatcher(),
                    ShardSpawnConfig::with_fixture_extractor_drain_disabled,
                )
                .await;
                tokio::select! {
                    _ = encode(&server) => panic!("ENCODE answered at the WAL sync barrier"),
                    () = async {
                        while !marker.is_file() {
                            tokio::time::sleep(POLL_INTERVAL).await;
                        }
                    } => std::process::exit(CRASH_EXIT),
                }
            }
            "acknowledged" => {
                let server = start_with_real_keystore_drain_disabled(&data).await;
                let response = encode(&server).await;
                assert!(response.lsn > 0);
                std::process::exit(CRASH_EXIT);
            }
            window => panic!("unknown crash window {window}"),
        }
    }

    async fn crash(data: &Path, window: Window) {
        let mut child = Child(
            Command::new(std::env::current_exe().expect("test executable"))
                .args(["--exact", "stats_crash::crash_child", "--nocapture"])
                .env(CHILD_DATA, data)
                .env(CHILD_WINDOW, window.name())
                .stdin(Stdio::null())
                .spawn()
                .expect("spawn crash child"),
        );
        let status = tokio::time::timeout(DEADLINE, async {
            loop {
                if let Some(status) = child.0.try_wait().expect("poll crash child") {
                    break status;
                }
                tokio::time::sleep(POLL_INTERVAL).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{window:?}: child never reached its crash window"));
        assert_eq!(status.code(), Some(CRASH_EXIT), "{window:?}: {status}");
    }

    /// The one ENCODE record the shard's WAL holds for [`REQUEST`].
    fn encode_record(data: &Path, identity: SpaceIdentity) -> (Lsn, MemoryId) {
        let shard = data.join("0");
        let uuid = fs::read(shard.join("shard.uuid"))
            .expect("read shard identity")
            .try_into()
            .expect("shard identity width");
        let mut writes = WalReader::open(shard.join("wal"), uuid)
            .expect("open shard WAL")
            .map(|record| record.expect("decode WAL"))
            .filter(|record| record.kind == WalRecordKind::SpaceEncode)
            .map(|record| {
                let payload = SpaceEncodePayload::decode(&record.payload).expect("decode ENCODE");
                assert_eq!(payload.native_request_id(), RequestId::from(REQUEST));
                let body = payload
                    .body_for(identity, payload.local_namespace())
                    .expect("WAL belongs to the exact generation");
                (record.lsn, body.memory_id)
            });
        let write = writes.next().expect("the target ENCODE synced");
        assert!(writes.next().is_none(), "ENCODE appended more than once");
        write
    }

    /// The memories of the store that hold a vector.
    fn recount_vectors(read: &redb::ReadTransaction) -> u64 {
        use brain_metadata::tables::vector_pointer::MEMORY_VECTOR_POINTERS_TABLE;

        match read.open_table(MEMORY_VECTOR_POINTERS_TABLE) {
            Ok(table) => table.iter().expect("scan vector pointers").count() as u64,
            Err(redb::TableError::TableDoesNotExist(_)) => 0,
            Err(error) => panic!("open vector pointer table: {error}"),
        }
    }

    /// Every memory row of the space, each checked live and episodic.
    fn recount(read: &redb::ReadTransaction, scope: RowScope) -> Vec<MemoryId> {
        match read.open_table(MEMORIES_TABLE) {
            Ok(table) => table
                .iter()
                .expect("scan memory rows")
                .map(|entry| {
                    let (id, row) = entry.expect("read memory row");
                    let row = row.value();
                    assert_eq!(row.namespace_id, scope.namespace_id);
                    assert_eq!(row.space_id_bytes, scope.space_id_bytes);
                    assert!(row.is_active());
                    assert_eq!(row.kind, MemoryKind::Episodic as u8);
                    MemoryId::from_raw(u128::from_be_bytes(id.value()))
                })
                .collect(),
            Err(redb::TableError::TableDoesNotExist(_)) => Vec::new(),
            Err(error) => panic!("open memory table: {error}"),
        }
    }

    fn census(read: &redb::ReadTransaction, scope: RowScope) -> SpaceStateResponse {
        use brain_metadata::cascade::ForgetGrace;

        read_space_state(read, scope, 0, ForgetGrace::DEFAULT).expect("read SPACE_STATE snapshot")
    }

    /// The rows the stats index, once their generation is published.
    /// Exact stats must equal a recount: cardinality, members and live count.
    fn indexed_rows(read: &redb::ReadTransaction, scope: RowScope) -> Option<Vec<MemoryId>> {
        use brain_protocol::ops::space_state::Count;

        let stats = RedbSpaceStats::new(read, scope);
        let state = census(read, scope);
        let Known::Exact { value: census } = state.counts else {
            assert!(matches!(state.by_kind, Known::Unknown { .. }));
            assert!(matches!(state.stored_bytes, Known::Unknown { .. }));
            return None;
        };
        let cardinality = stats.cardinality(KIND).expect("read stats cardinality");
        let members = stats.members(KIND).expect("read stats members");
        match (cardinality, members) {
            (StatsAnswer::Exact(count), StatsAnswer::Exact(members)) => {
                let rows = recount(read, scope);
                assert_eq!(
                    census.memories,
                    Count::Exact {
                        value: rows.len() as u64
                    }
                );
                assert!(matches!(state.stored_bytes, Known::Exact { value }
                        if value.vectors == recount_vectors(read) * brain_storage::frames::VECTOR_BYTES as u64));
                assert_eq!(count, rows.len() as u64, "cardinality equals the recount");
                assert!(
                    members.iter().eq(rows.iter().map(|id| id.slot())),
                    "members equal the recounted slots"
                );
                assert_eq!(
                    stats.counts().expect("read space counts").live,
                    rows.len() as u64,
                    "live count equals the recount"
                );
                Some(rows)
            }
            answers => panic!("inconsistent stats availability: {answers:?}"),
        }
    }

    /// The space's row scope, `None` before its registry row commits.
    fn space_scope(read: &redb::ReadTransaction) -> Option<RowScope> {
        let spaces = match read.open_table(SPACES_TABLE) {
            Ok(table) => table,
            Err(redb::TableError::TableDoesNotExist(_)) => return None,
            Err(error) => panic!("open space registry: {error}"),
        };
        let mut scopes = spaces
            .iter()
            .expect("scan space registry")
            .map(|entry| entry.expect("read space row").0.value())
            .filter(|key| key[4..] == SPACE.id())
            .map(|key| {
                let namespace = u32::from_be_bytes(key[..4].try_into().expect("namespace width"));
                RowScope::from_bytes(namespace, SPACE.id())
            });
        let scope = scopes.next();
        assert!(scopes.next().is_none(), "one registry row for the space");
        scope
    }

    /// Waits until byte copies of `records` read exact stats, then asserts
    /// they index exactly `expected`. `Unindexed` stats are refused unless
    /// `rebuilding`.
    async fn wait_exact(
        records: &Path,
        expected: &[MemoryId],
        rebuilding: bool,
        what: &str,
    ) -> SpaceStateResponse {
        tokio::time::timeout(DEADLINE, async {
            loop {
                let scratch = TempDir::new().expect("isolated store snapshot");
                if let Some(db) = open_copy(records, scratch.path()) {
                    let read = db.read_txn().expect("read store snapshot");
                    if let Some(scope) = space_scope(&read) {
                        match indexed_rows(&read, scope) {
                            Some(rows) => {
                                assert_eq!(rows, expected, "{what}");
                                return census(&read, scope);
                            }
                            None => assert!(rebuilding, "{what}: stats became unindexed"),
                        }
                    }
                }
                tokio::time::sleep(POLL_INTERVAL).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{what}: stats never became exact"))
    }

    async fn recover(window: Window, image: Image) -> SpaceStateResponse {
        let what = format!("{window:?}/{image:?}");
        let data = TempDir::new().expect("isolated deployment");
        let server = start_with_real_keystore_drain_disabled(data.path()).await;
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        client.create_space(SPACE, SUBJECT).await;
        drop(client);
        let scratch = TempDir::new().expect("isolated control store");
        let (identity, records) = active_records(data.path(), SPACE, Some(scratch.path()));
        wait_exact(&records, &[], true, &format!("{what}: empty space")).await;
        server.stop().await;

        crash(data.path(), window).await;
        let (lsn, memory) = encode_record(data.path(), identity);
        {
            let db = MetadataDb::open(&records).expect("open crash image");
            let read = db.read_txn().expect("read crash image");
            let scope = space_scope(&read).expect("the crash image holds the space");
            assert_eq!(scope.namespace(), memory.namespace());
            let receipt =
                read_space_encode_receipt(&read, identity, memory.namespace(), REQUEST.into())
                    .expect("read crash receipt");
            let committed = match window {
                Window::Synced => {
                    assert!(receipt.is_none(), "no receipt before the records commit");
                    Vec::new()
                }
                Window::Acknowledged => match receipt {
                    Some(receipt) => {
                        assert_eq!(receipt.lsn(), lsn, "{what}: the checkpointed receipt");
                        vec![memory]
                    }
                    None => Vec::new(),
                },
            };
            assert_eq!(
                indexed_rows(&read, scope),
                Some(committed),
                "{what}: the crash image's stats commit with its rows"
            );
            drop(read);
            if let Image::StatsLost = image {
                let write = db.write_txn().expect("open stats purge");
                purge_space_stats(&write, scope).expect("purge space stats");
                write.commit().expect("commit stats purge");
                let read = db.read_txn().expect("read purged image");
                assert_eq!(indexed_rows(&read, scope), None);
            }
        }

        let server = start_with_real_keystore_drain_disabled(data.path()).await;
        let retry = tokio::time::timeout(DEADLINE, encode(&server))
            .await
            .expect("retry completes after restart");
        assert_eq!(retry.memory_id, memory.raw(), "{what}");
        assert_eq!(retry.lsn, lsn.raw(), "{what}");
        let mut client = Client::connect(&server, &[NAMESPACE]).await;
        client.wait_embedded(SPACE, SUBJECT).await;
        wait_served_exact(&mut client, &what).await;
        drop(client);
        server.stop().await;
        let recovered =
            wait_exact(&records, &[memory], false, &format!("{what}: applied once")).await;
        assert_eq!(encode_record(data.path(), identity), (lsn, memory));
        recovered
    }

    /// Waits until the running server answers SPACE_STATE with exact stats.
    async fn wait_served_exact(client: &mut Client, what: &str) {
        let request = || {
            RequestBody::SpaceState(brain_protocol::SpaceStateRequest {
                act_as: SPACE.act_as(SUBJECT),
            })
        };
        tokio::time::timeout(DEADLINE, async {
            loop {
                match client.call(request()).await {
                    (_, ResponseBody::SpaceState(state))
                        if matches!(state.counts, Known::Exact { .. }) =>
                    {
                        return;
                    }
                    (_, ResponseBody::SpaceState(_)) => {}
                    (opcode, other) => panic!("{what}: SPACE_STATE failed: {opcode} {other:?}"),
                }
                tokio::time::sleep(POLL_INTERVAL).await;
            }
        })
        .await
        .unwrap_or_else(|_| panic!("{what}: served stats never became exact"));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stats_recover_identically_after_crash() {
        let baseline = recover(Window::Acknowledged, Image::AsCrashed).await;
        for (window, image) in [
            (Window::Synced, Image::AsCrashed),
            (Window::Synced, Image::StatsLost),
            (Window::Acknowledged, Image::StatsLost),
        ] {
            let replayed = recover(window, image).await;
            assert_eq!(replayed.counts, baseline.counts, "{window:?}/{image:?}");
            assert_eq!(replayed.by_kind, baseline.by_kind, "{window:?}/{image:?}");
            assert_eq!(
                replayed.stored_bytes, baseline.stored_bytes,
                "{window:?}/{image:?}"
            );
        }
    }
}

mod native_encode_owner {
    use super::*;
    use crate::support_derived::{active_records, Space};
    use crate::support_harness::KeywordDispatcher;
    use base64::Engine;
    use brain_llm::embedding::{VectorSpaceReference, IDENTITY_PROBE_INPUTS};
    use brain_metadata::llm_credential::CredentialWrite;
    use brain_metadata::tables::llm_credential::{CredentialPurpose, ProviderKind};
    use brain_metadata::tables::scope::DeclScope;
    use brain_ops::{DispatchOutcome, RequestCaller};
    use brain_protocol::envelope::{request::RequestBody, response::ResponseBody};
    use brain_protocol::{
        EncodeRequest, EncodeResponse, MemoryInspectRequest, SpaceCreateRequest,
        SpaceDeleteRequest, TxnAbortRequest, TxnBeginRequest, TxnCommitRequest, WaitMode,
    };
    use brain_server::shard::{
        credential_resolver::ShardCredentials, keys, spawn_shard, DispatchError, ShardClassifier,
        ShardDeps, ShardHandle, ShardJoiner, ShardSpawnConfig,
    };
    use brain_storage::wal::{WalReader, WalRecordKind};
    use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
    use tracing::Instrument;

    const NAMESPACE: &str = "encode-owner";
    const SPACE: Space = Space::new(NAMESPACE, "memories");
    const MODEL: [u8; 16] = [3; 16];
    const ROTATED: [u8; 16] = [4; 16];
    const TXN: [u8; 16] = [7; 16];
    const KEY: &str = "owner-fixture-key";

    struct Owner {
        root: TempDir,
        shard: ShardHandle,
        joiner: ShardJoiner,
        caller: RequestCaller,
        operator: Arc<KeywordDispatcher>,
        credentials: Arc<ShardCredentials>,
    }

    impl Owner {
        async fn start() -> Self {
            let root = TempDir::new().unwrap();
            let operator = KeywordDispatcher::new(&[("memory", 0)], MODEL);
            let custody = Arc::new(
                keys::open(
                    &config::KeystoreConfig {
                        dir: Some(root.path().join("keystore")),
                        replica_dir: Some(root.path().join("destruction-log")),
                        signing_seed: None,
                    },
                    root.path(),
                    None,
                )
                .unwrap(),
            );
            let credentials = Arc::new(ShardCredentials::new(Arc::new(
                brain_crypto::load_or_create(root.path()).unwrap(),
            )));
            let probes: Vec<_> = (0..IDENTITY_PROBE_INPUTS.len())
                .map(|index| {
                    let mut vector = vec![0.0; brain_embed::VECTOR_DIM];
                    vector[index] = 1.0;
                    vector
                })
                .collect();
            let identity = VectorSpaceReference::measure(&probes).unwrap().identity();
            let deps = ShardDeps::new(
                operator.clone(),
                Arc::new(brain_embed::CueCache::disabled()),
                Some(identity),
                Some(credentials.clone()),
                Some(custody.clone()),
                ShardClassifier::default(),
            );
            let mut cfg = config::Config::for_tests();
            cfg.storage.data_dir = root.path().to_owned();
            cfg.rerank.enabled = false;
            cfg.egress.allow_local_base_url = true;
            let cfg = ShardSpawnConfig::from_config(&cfg, deps)
                .unwrap()
                .with_generation_custody(Some(custody))
                .with_fixture_extractor_drain_disabled();
            let (shard, joiner) = spawn_shard(0, cfg).unwrap();
            let owner = Self {
                root,
                shard,
                joiner,
                caller: RequestCaller::from_scope(
                    SpaceId::from(SPACE.id()),
                    [1; 16],
                    [2; 16],
                    NAMESPACE.into(),
                    brain_metadata::api_keys::bits::FULL,
                )
                .with_space_string(SPACE.name.into()),
                operator,
                credentials,
            };
            assert!(matches!(
                owner.call_as(RequestBody::SpaceCreate(SpaceCreateRequest {
                    metadata: None,
                    act_as: None,
                    extraction: brain_protocol::ExtractionMode::Enabled,
                }), owner.caller.clone().with_operation_key([99; 16])).await.unwrap(),
                ResponseBody::SpaceCreate(response) if response.created
            ));
            owner.register(
                CredentialPurpose::Chat,
                "http://127.0.0.1:1/v1",
                "fixture-chat",
            );
            owner
        }

        fn register(&self, purpose: CredentialPurpose, endpoint: &str, model: &str) {
            self.credentials.published()[0]
                .put(
                    DeclScope::base(NAMESPACE),
                    CredentialWrite {
                        purpose,
                        kind: ProviderKind::OpenAi,
                        provider: "openai",
                        base_url: endpoint,
                        model,
                        api_key: KEY,
                    },
                    1,
                )
                .unwrap();
        }

        async fn call(&self, body: RequestBody) -> Result<ResponseBody, OpError> {
            self.call_as(body, self.caller.clone()).await
        }

        async fn call_as(
            &self,
            body: RequestBody,
            caller: RequestCaller,
        ) -> Result<ResponseBody, OpError> {
            match self
                .shard
                .dispatch_op(body, caller, tracing::Span::none())
                .await
            {
                Ok(DispatchOutcome::Single(response)) => Ok(response),
                Err(DispatchError::Op(error)) => Err(error),
                other => panic!("expected a single native outcome, got {other:?}"),
            }
        }

        async fn encode(
            &self,
            (request, key): (EncodeRequest, [u8; 16]),
        ) -> Result<EncodeResponse, OpError> {
            match self
                .call_as(
                    RequestBody::Encode(request),
                    self.caller.clone().with_operation_key(key),
                )
                .await?
            {
                ResponseBody::Encode(response) => Ok(response),
                other => panic!("expected ENCODE, got {other:?}"),
            }
        }

        /// Wait until the operator embedder has embedded `text`: a memory's
        /// embedding follows its acknowledgement.
        async fn embedded(&self, text: &str) {
            tokio::time::timeout(Duration::from_secs(10), async {
                while !self.operator.embedded().iter().any(|done| done == text) {
                    tokio::time::sleep(Duration::from_millis(10)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("{text:?} was not embedded"));
        }

        async fn begin(&self) {
            assert!(matches!(
                self.call(RequestBody::TxnBegin(TxnBeginRequest {
                    txn_id: TXN,
                    timeout_seconds: 30,
                    act_as: None,
                })).await.unwrap(),
                ResponseBody::TxnBegin(response) if response.txn_id == TXN
            ));
        }

        async fn finish(self, expected_writes: (usize, usize)) -> Vec<(u128, [u8; 16])> {
            drop(self.shard);
            drop(self.credentials);
            let span = tracing::Span::current();
            tokio::task::spawn_blocking(move || span.in_scope(|| self.joiner.join()))
                .await
                .unwrap()
                .unwrap();
            let shard_root = self.root.path().join("0");
            let uuid = fs::read(shard_root.join("shard.uuid"))
                .unwrap()
                .try_into()
                .unwrap();
            let mut writes = (0, 0);
            for record in WalReader::open(shard_root.join("wal"), uuid).unwrap() {
                match record.unwrap().kind {
                    WalRecordKind::SpaceEncode => writes.0 += 1,
                    WalRecordKind::SpaceTransaction => writes.1 += 1,
                    _ => {}
                }
            }
            assert_eq!(writes, expected_writes, "exact-space memory WAL records");

            let (_, records) = active_records(self.root.path(), SPACE, None);
            let db = MetadataDb::open(records).unwrap();
            let read = db.read_txn().unwrap();
            match read.open_table(MEMORIES_TABLE) {
                Ok(table) => table
                    .iter()
                    .unwrap()
                    .map(|entry| {
                        let (id, row) = entry.unwrap();
                        (
                            u128::from_be_bytes(id.value()),
                            row.value().embedding_model_fp,
                        )
                    })
                    .collect(),
                Err(redb::TableError::TableDoesNotExist(_)) => Vec::new(),
                Err(error) => panic!("open exact-space memories: {error}"),
            }
        }
    }

    fn request(id: u8, text: &str, txn_id: Option<[u8; 16]>) -> (EncodeRequest, [u8; 16]) {
        (
            EncodeRequest {
                source_context: Some((&dated_source_context(1)).into()),
                text: text.into(),
                session_id: 0,
                txn_id,
                act_as: None,
                wait: WaitMode::Ack,
                allow_duplicates: false,
            },
            [id; 16],
        )
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn space_owner_lifecycle() {
        use brain_metadata::api_keys::bits;
        use brain_ops::ErrorCode;

        let owner = Owner::start().await;
        let scratch = TempDir::new().unwrap();
        let active = || active_records(owner.root.path(), SPACE, Some(scratch.path()));
        let (original, records) = active();
        let create = || {
            RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: None,
                act_as: None,
                extraction: brain_protocol::ExtractionMode::Enabled,
            })
        };
        let delete = || RequestBody::SpaceDelete(SpaceDeleteRequest { act_as: None });

        let replay = owner
            .call_as(create(), owner.caller.clone().with_operation_key([99; 16]))
            .await
            .unwrap();
        let ResponseBody::SpaceCreate(replay) = replay else {
            panic!("expected original create receipt");
        };
        assert!(replay.created);
        let existing = owner.call(create()).await.unwrap();
        let ResponseBody::SpaceCreate(existing) = existing else {
            panic!("expected existing space");
        };
        assert!(!existing.created);
        assert_eq!(replay.space, SPACE.name);
        assert_eq!(existing.created_at_unix_nanos, replay.created_at_unix_nanos);

        let memory = owner
            .encode(request(101, "generation one memory", None))
            .await
            .unwrap();
        let inspect = || {
            RequestBody::MemoryInspect(MemoryInspectRequest {
                limit: None,
                cursors: Default::default(),
                trace: false,
                memory_id: memory.memory_id,
                section_limit: None,
                as_of: None,
                include: Vec::new(),
                act_as: None,
            })
        };
        let mut reader = owner.caller.clone();
        reader.permissions = bits::RECALL;
        for refused in [create(), delete()] {
            let error = owner.call_as(refused, reader.clone()).await.unwrap_err();
            assert_eq!(error.error_code(), ErrorCode::Unauthorized);
            assert_eq!(
                active().0,
                original,
                "refusal changed the active generation"
            );
        }
        assert!(matches!(
            owner.call(inspect()).await.unwrap(),
            ResponseBody::MemoryInspect(response) if response.text == "generation one memory"
        ));
        assert!(matches!(
            owner.call(delete()).await.unwrap(),
            ResponseBody::SpaceDelete(response) if response.existed && response.memories_forgotten == 1
        ));
        let absent = owner.call(inspect()).await.unwrap_err();
        assert_eq!(absent.error_code(), ErrorCode::InvalidRequest);
        assert!(matches!(
            owner.call(delete()).await.unwrap(),
            ResponseBody::SpaceDelete(response) if !response.existed
        ));
        assert!(matches!(
            owner.call(create()).await.unwrap(),
            ResponseBody::SpaceCreate(response) if response.created && response.memory_count == 0
        ));
        let fresh = active().0;
        assert_eq!(fresh.space(), original.space());
        assert_ne!(fresh.generation(), original.generation());
        assert!(!records.exists());
        let erased_memory = owner.call(inspect()).await.unwrap_err();
        assert_eq!(erased_memory.error_code(), ErrorCode::MemoryNotFound);
        assert!(owner.finish((1, 0)).await.is_empty());
    }

    /// A loopback HTTP embedding endpoint is a development destination, so
    /// the process runs under the development egress policy.
    async fn tenant_endpoint() -> (String, Arc<AtomicUsize>) {
        brain_llm::egress::configure(brain_llm::EgressPolicy::Development);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/v1", listener.local_addr().unwrap());
        let calls = Arc::new(AtomicUsize::new(0));
        let count = calls.clone();
        let embedding = base64::engine::general_purpose::STANDARD.encode(
            recall_unit_vector()
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        let body = serde_json::json!({
            "data": [{"index": 0, "embedding": embedding}],
        });
        let body = body.to_string();
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len(),
        );
        tokio::spawn(
            async move {
                loop {
                    let (stream, _) = listener.accept().await.unwrap();
                    let mut stream = BufReader::new(stream);
                    let mut line = String::new();
                    stream.read_line(&mut line).await.unwrap();
                    assert_eq!(line, "POST /v1/embeddings HTTP/1.1\r\n");
                    let mut length = None;
                    let mut authorized = false;
                    loop {
                        line.clear();
                        assert!(stream.read_line(&mut line).await.unwrap() > 0);
                        if line == "\r\n" {
                            break;
                        }
                        let (header, value) = line.split_once(':').unwrap();
                        if header.eq_ignore_ascii_case("content-length") {
                            length = Some(value.trim().parse().unwrap());
                        }
                        if header.eq_ignore_ascii_case("authorization") {
                            authorized = value.trim() == format!("Bearer {KEY}");
                        }
                    }
                    assert!(authorized, "request used the namespace embedding key");
                    let mut request = vec![0; length.expect("embedding request body length")];
                    stream.read_exact(&mut request).await.unwrap();
                    count.fetch_add(1, Ordering::Relaxed);
                    stream.write_all(response.as_bytes()).await.unwrap();
                    stream.shutdown().await.unwrap();
                }
            }
            .in_current_span(),
        );
        (base, calls)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn native_encode_prepare_retains_selected_provider_for_standalone_and_buffered_writes() {
        let owner = Owner::start().await;
        let (endpoint, calls) = tenant_endpoint().await;
        owner.register(
            CredentialPurpose::Embedding,
            &endpoint,
            "text-embedding-3-small",
        );
        assert!(matches!(
            owner.encode(request(3, "", None)).await,
            Err(OpError::PlanError(_))
        ));
        let unopened = owner
            .encode(request(4, "unopened transaction", Some(TXN)))
            .await;
        assert!(
            matches!(unopened, Err(OpError::TxnNotFound)),
            "{unopened:?}"
        );
        assert_eq!(calls.load(Ordering::Relaxed), 0);

        let standalone = request(1, "standalone memory", None);
        let first = owner.encode(standalone.clone()).await.unwrap();
        assert_eq!(first.embedding_model_fp, MODEL);
        assert_eq!(
            owner.encode(standalone).await.unwrap().memory_id,
            first.memory_id
        );
        owner.begin().await;
        let buffered = request(2, "transaction memory", Some(TXN));
        let staged = owner.encode(buffered.clone()).await.unwrap();
        assert_eq!(staged.embedding_model_fp, MODEL);
        assert_eq!(staged.lsn, 0);
        assert_eq!(
            owner.encode(buffered).await.unwrap().memory_id,
            staged.memory_id
        );
        assert!(matches!(
            owner.call(RequestBody::TxnCommit(TxnCommitRequest { txn_id: TXN, act_as: None })).await.unwrap(),
            ResponseBody::TxnCommit(response) if response.operations_applied == 1
        ));
        assert_eq!(calls.load(Ordering::Relaxed), 2);
        assert!(owner.operator.embedded().is_empty());
        let mut expected = vec![(first.memory_id, MODEL), (staged.memory_id, MODEL)];
        expected.sort_unstable();
        assert_eq!(owner.finish((1, 1)).await, expected);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn native_encode_prepare_applies_absence_policy_and_refuses_resolution_faults() {
        let owner = Owner::start().await;
        let first = owner
            .encode(request(1, "operator memory", None))
            .await
            .unwrap();
        assert_eq!(first.embedding_model_fp, MODEL);
        owner.embedded("operator memory").await;
        owner.register(
            CredentialPurpose::Embedding,
            "invalid-embedding-endpoint",
            "text-embedding-3-small",
        );
        owner.begin().await;
        for txn in [None, Some(TXN)] {
            assert!(matches!(
                owner.encode(request(2, "refused memory", txn)).await,
                Err(OpError::NamespaceStorageUnavailable { .. })
            ));
        }
        assert!(matches!(
            owner.call(RequestBody::TxnAbort(TxnAbortRequest { txn_id: TXN, act_as: None })).await.unwrap(),
            ResponseBody::TxnAbort(response) if response.operations_discarded == 0
        ));
        assert_eq!(owner.operator.embedded(), ["operator memory"]);
        assert_eq!(owner.finish((1, 0)).await, [(first.memory_id, MODEL)]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn native_encode_prepare_refuses_selected_model_before_wal_or_memory_commit() {
        let owner = Owner::start().await;
        owner.operator.set_fingerprint(ROTATED);
        assert!(matches!(
            owner.encode(request(1, "mismatched memory", None)).await,
            Err(OpError::InvalidRequest(detail)) if detail.contains("active model")
        ));
        assert!(owner.operator.embedded().is_empty());
        assert!(owner.finish((0, 0)).await.is_empty());
    }

    /// A repeated ENCODE answers the earlier ack's memory, lsn and model. Its
    /// outstanding stages are those the memory has not yet settled and its
    /// lag is the space's queue at answer time, so in a space holding only
    /// this memory both can only have shrunk since the earlier answer.
    fn assert_repeat_ack(mut repeat: EncodeResponse, earlier: &EncodeResponse) {
        assert!(repeat.processing_lag <= earlier.processing_lag);
        repeat.processing_lag = earlier.processing_lag;
        assert!(
            repeat
                .pending_stages
                .iter()
                .all(|stage| earlier.pending_stages.contains(stage)),
            "a repeat lists only stages still outstanding: {:?} after {:?}",
            repeat.pending_stages,
            earlier.pending_stages
        );
        repeat.pending_stages.clone_from(&earlier.pending_stages);
        assert_eq!(&repeat, earlier);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn native_encode_prepare_dedup_reports_original_model_after_provider_change() {
        let owner = Owner::start().await;
        let original = request(1, "deduplicated memory", None);
        let first = owner.encode(original.clone()).await.unwrap();
        assert_eq!(first.embedding_model_fp, MODEL);
        assert!(first.lsn > 0);
        assert_repeat_ack(owner.encode(original.clone()).await.unwrap(), &first);
        owner.embedded("deduplicated memory").await;
        owner.operator.set_fingerprint(ROTATED);
        assert!(matches!(
            owner.encode(original.clone()).await,
            Err(OpError::Conflict(_))
        ));
        let duplicate = (original.0, [2; 16]);
        let replay = owner.encode(duplicate.clone()).await.unwrap();
        assert!(replay.was_deduplicated);
        assert_eq!(replay.memory_id, first.memory_id);
        assert_eq!(replay.lsn, 0);
        assert_eq!(replay.embedding_model_fp, first.embedding_model_fp);
        assert_repeat_ack(owner.encode(duplicate).await.unwrap(), &replay);
        assert_eq!(owner.operator.embedded(), ["deduplicated memory"]);
        assert_eq!(owner.finish((1, 0)).await, [(first.memory_id, MODEL)]);
    }
}
