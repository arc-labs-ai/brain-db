#![cfg(target_os = "linux")]

use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use brain_core::{
    Cardinality, EdgeKind, EdgeKindRef, EdgeOrigin, EntityId, EntityType, EntityTypeId,
    EvidenceEntry, EvidenceRef, ExtractorId, MemoryId, NamespaceId, NodeRef, Polarity, PredicateId,
    Relation, RelationId, RequestId, SessionId, SourceGroup, SpaceId, Statement, StatementId,
    StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier, TxnId, WriterChannel,
};
use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
use brain_metadata::entity::merge::{merge_entity, unmerge_entity, MergeActor};
use brain_metadata::tables::edge::{client_edge_data, zero_disambiguator, ScopedEdgeWriter};
use brain_metadata::{
    entity_mention_record, entity_put, entity_retype, predicate_intern, read_memory_counts,
    recount_memory_counts, relation_create, relation_supersede, relation_type_intern,
    statement_create, statement_get, DeclScope, GenerationKeyState, GenerationRootKeys,
    InMemoryEntityKeys, MemoryCounts, MentionWrite, MetadataDb, PublishedSpaceRecords,
    RelationAttribution, RowScope, SpacePlacement, SpacePlacements, SpaceProvisionOutcome,
    SpacePublicationContinuation, StagedSpaceRegistration, SubjectId,
};
use brain_storage::arena::file::ArenaFile;
use brain_storage::recovery::{
    recover, MetadataSink, MetadataSinkError, RecoverySinks, SinkRouteError,
};
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::payload::{
    LinkPayload, PhaseBodyRecord, SpaceTransactionOperation, SpaceTransactionPayload,
};
use brain_storage::wal::record::{Lsn, WalRecord};
use brain_storage::wal::wal::Wal;
use brain_storage::{NamespaceCatalog, SpaceGenerationPaths, SpaceIdentity};
use redb::{BackendError, Database, ReadableDatabase, StorageBackend};
use tracing::Instrument;
use uuid::Uuid;

const NAMESPACE: NamespaceId = NamespaceId(7);
const CACHE: NonZeroUsize = NonZeroUsize::new(1024 * 1024).unwrap();
const KIND: EdgeKindRef = EdgeKindRef::Builtin(EdgeKind::SimilarTo);
const MEMORY_COUNT: u64 = 12;
const SHARD: [u8; 16] = [1; 16];

fn create_space(root: &Path) -> (PublishedSpaceRecords, SpacePlacement) {
    let catalog = NamespaceCatalog::reconcile(root, &[(NAMESPACE.raw(), "counts".into())]).unwrap();
    let paths = catalog.lookup(NAMESPACE).unwrap();
    std::fs::create_dir_all(paths.root()).unwrap();
    let control = MetadataDb::open(paths.metadata_db()).unwrap();
    let limit = NonZeroU64::MIN;
    SpacePlacements::new(control.db(), paths.uuid(), limit)
        .unwrap()
        .initialize()
        .unwrap();
    let ring = KeyRing::new(1, generate_kek().unwrap().as_ref()).unwrap();
    let signer = LogSigner::generate().unwrap();
    let mut custody = GenerationKeystore::create(
        &root.join("custody"),
        Arc::new(MemoryReplica::new()),
        signer.verifier(),
    )
    .unwrap();

    let mut publication = SpacePublicationContinuation::new(
        &control,
        &catalog,
        NAMESPACE,
        &mut custody,
        &ring,
        CACHE,
        limit,
    )
    .unwrap();
    let registration = StagedSpaceRegistration::new(
        paths.uuid(),
        SpaceId::from([7; 16]),
        [4; 16],
        19,
        "counts".into(),
        None,
    )
    .unwrap();
    let SpaceProvisionOutcome::Published(receipt) =
        publication.provision_first(registration).unwrap()
    else {
        panic!("SPACE_CREATE must publish the fixture space");
    };
    let active = publication
        .active_after_publication(receipt)
        .unwrap()
        .placement();
    let identity = active.intent().identity();
    let generation = SpaceGenerationPaths::new(root, &paths, identity).unwrap();
    let GenerationKeyState::Live(snapshot) = GenerationRootKeys::new(identity, &mut custody, &ring)
        .unwrap()
        .lookup_existing()
        .unwrap()
    else {
        panic!("published space must have a live generation key");
    };
    (
        PublishedSpaceRecords::pin(&generation, active, snapshot).unwrap(),
        active,
    )
}

fn memory(slot: u64) -> MemoryId {
    MemoryId::pack(NAMESPACE.raw(), slot, 1)
}

fn claim(subject: EntityId, predicate: PredicateId, slot: u64, value: &str) -> Statement {
    let subject = SubjectRef::Entity(subject);
    let mut claim = Statement::new_root(
        StatementId::new(),
        StatementKind::Attribute,
        subject,
        predicate,
        StatementObject::Value(StatementValue::Text(value.into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::delegated(9, 9, subject),
        0.9,
        EvidenceRef::inline_from_slice(&[EvidenceEntry::from_parts(
            memory(slot),
            SourceGroup::from_group_id(1),
            1.0,
            0,
            ExtractorId::default(),
        )]),
        ExtractorId::default(),
        slot,
        1,
    );
    claim.valid_from_unix_nanos = Some(slot);
    claim
}

fn assert_counts(
    db: &MetadataDb,
    identity: SpaceIdentity,
    stage: &str,
    current_slot: u64,
    linked: bool,
) {
    let read = db.read_txn().unwrap();
    let scope = RowScope::new(NAMESPACE, identity.space());
    assert!(
        MemoryCounts::dirty_memories(&read, scope, 1)
            .unwrap()
            .is_empty(),
        "{stage}: dirty count"
    );
    for slot in 1..=MEMORY_COUNT {
        let id = memory(slot);
        let counts = read_memory_counts(&read, scope, identity, identity, id).unwrap();
        assert_eq!(
            counts,
            recount_memory_counts(&read, scope, id).unwrap(),
            "{stage}: recount for memory {slot}"
        );
        if slot <= 2 {
            let current = u64::from(slot == current_slot);
            let links = u64::from(linked);
            assert_eq!(
                counts.statements(),
                u64::from(slot <= current_slot),
                "{stage}: statements for memory {slot}"
            );
            assert_eq!(
                counts.entities(),
                slot,
                "{stage}: entities for memory {slot}"
            );
            assert_eq!(
                counts.relations(),
                current,
                "{stage}: relations for memory {slot}"
            );
            assert_eq!(
                counts.links_in(),
                links,
                "{stage}: incoming links for memory {slot}"
            );
            assert_eq!(
                counts.links_out(),
                links,
                "{stage}: outgoing links for memory {slot}"
            );
        }
    }
}

#[derive(Debug, Default)]
struct CountedBackend {
    storage: redb::backends::InMemoryBackend,
    reads: Arc<AtomicUsize>,
}

impl StorageBackend for CountedBackend {
    fn len(&self) -> Result<u64, BackendError> {
        self.storage.len()
    }
    fn read(&self, offset: u64, out: &mut [u8]) -> Result<(), BackendError> {
        self.reads.fetch_add(1, Ordering::Relaxed);
        self.storage.read(offset, out)
    }
    fn set_len(&self, len: u64) -> Result<(), BackendError> {
        self.storage.set_len(len)
    }
    fn sync_data(&self) -> Result<(), BackendError> {
        self.storage.sync_data()
    }
    fn write(&self, offset: u64, data: &[u8]) -> Result<(), BackendError> {
        self.storage.write(offset, data)
    }
}

fn point_read(db: MetadataDb, identity: SpaceIdentity) -> (MemoryCounts, usize) {
    let path = db.path().to_path_buf();
    drop(db);
    let backend = CountedBackend::default();
    let reads = Arc::clone(&backend.reads);
    let snapshot = std::fs::read(path).unwrap();
    backend.set_len(snapshot.len().try_into().unwrap()).unwrap();
    backend.write(0, &snapshot).unwrap();
    let copy = Database::builder()
        .set_cache_size(0)
        .create_with_backend(backend)
        .unwrap();
    let read = copy.begin_read().unwrap();
    let before = reads.load(Ordering::Relaxed);
    let counts = read_memory_counts(
        &read,
        RowScope::new(NAMESPACE, identity.space()),
        identity,
        identity,
        memory(1),
    )
    .unwrap();
    let work = reads.load(Ordering::Relaxed) - before;
    assert!(work > 0, "point read must reach the counted backend");
    (counts, work)
}

struct ExactReplay<'a> {
    db: &'a MetadataDb,
    pin: &'a PublishedSpaceRecords,
    active: SpacePlacement,
}

impl RecoverySinks for ExactReplay<'_> {
    fn durable_lsn(&self) -> u64 {
        0
    }

    fn apply_space_transaction(
        &self,
        lsn: Lsn,
        record: &SpaceTransactionPayload,
    ) -> Result<(), MetadataSinkError> {
        self.pin.commit_space_transaction_without_keys(
            self.db,
            NAMESPACE,
            self.active,
            lsn,
            record,
        )?;
        Ok(())
    }

    fn namespace_sink(&self, _: NamespaceId) -> Result<Arc<dyn MetadataSink>, SinkRouteError> {
        panic!("exact-space replay must route to the records owner");
    }

    fn shard_sink(&self) -> Arc<dyn MetadataSink> {
        panic!("exact-space replay must leave shard metadata alone");
    }

    fn phase_body_namespace(&self, _: &PhaseBodyRecord) -> Result<NamespaceId, SinkRouteError> {
        panic!("fixture WAL carries only a space transaction");
    }
}

fn journal_links(wal_dir: &Path, identity: SpaceIdentity) {
    let dir = wal_dir.to_path_buf();
    let span = tracing::Span::current();
    glommio::LocalExecutorBuilder::default()
        .spawn(move || {
            async move {
                let wal = Wal::create(&dir, SHARD).await.unwrap();
                let mut previous_lsn = Lsn(0);
                for tx in [12, 13] {
                    let timestamp_ns = 100 + u64::from(tx);
                    let member = SpaceTransactionOperation::link(
                        LinkPayload {
                            source: NodeRef::Memory(memory(1)),
                            target: NodeRef::Memory(memory(2)),
                            edge_kind: KIND,
                            weight: 0.5,
                            origin: EdgeOrigin::Explicit,
                            space_id: identity.space(),
                            namespace_id: NAMESPACE,
                        },
                        RequestId::from([tx; 16]),
                        [tx; 32],
                        timestamp_ns,
                    )
                    .unwrap();
                    let body = SpaceTransactionPayload::new_group(
                        identity,
                        TxnId(Uuid::from_bytes([tx; 16])),
                        timestamp_ns,
                        vec![member],
                    )
                    .unwrap();
                    let lsn = wal
                        .append(WalRecord {
                            lsn: Lsn(0),
                            kind: WalRecordKind::SpaceTransaction,
                            flags: 0,
                            timestamp_ns,
                            space_id_lo64: identity.space().0.as_u128() as u64,
                            payload: body.encode_to_bytes(),
                        })
                        .await
                        .unwrap();
                    assert!(lsn.0 > previous_lsn.0);
                    previous_lsn = lsn;
                }
                wal.shutdown().await.unwrap();
            }
            .instrument(span)
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn memories_row_counts_stay_constant_and_track_replay() {
    let root = tempfile::tempdir().unwrap();
    let (pin, active) = create_space(root.path());
    let (db, pin) = pin.open_for_replay(CACHE).unwrap();
    brain_metadata::test_support::declare_fixture_entity_types(db.db(), NAMESPACE.raw());
    let identity = pin.identity();
    let scope = RowScope::new(NAMESPACE, identity.space());
    let [source, target] = [memory(1), memory(2)].map(NodeRef::Memory);
    let edge = client_edge_data(0.5, EdgeOrigin::Explicit as u8, 99);

    let txn = db.statement_write_txn().unwrap();
    for slot in 1..=MEMORY_COUNT {
        brain_metadata::test_support::write_memory(&txn, scope, memory(slot)).unwrap();
    }
    let owner = SubjectId::from_bytes([1; 16]);
    let mut keys = InMemoryEntityKeys::new([2; 32]);
    keys.admit_subject(owner, [3; 32]);
    let [from, to] = [EntityId::new(), EntityId::new()];
    let mention =
        |slot, at, name| MentionWrite::named(owner, SessionId::DEFAULT, memory(slot), at, name);
    for (entity, slot, name) in [(from, 1, "Alice"), (to, 2, "Bob")] {
        entity_put(
            &txn,
            &keys,
            scope,
            entity,
            EntityType::PERSON_ID,
            &mention(slot, 1, name),
        )
        .unwrap();
    }
    entity_mention_record(&txn, &keys, from, &mention(1, 2, "Alice A.")).unwrap();
    entity_mention_record(&txn, &keys, from, &mention(2, 3, "Alice")).unwrap();

    let declarations = DeclScope::space("counts", scope.space_id_bytes);
    let predicate = predicate_intern(
        &txn,
        declarations,
        "status",
        Some(StatementKind::Attribute),
        2u8,
        1,
        "",
        false,
        1,
    )
    .unwrap();
    let relation_type = relation_type_intern(
        &txn,
        declarations,
        "knows",
        None,
        None,
        Cardinality::ManyToMany,
        false,
        1,
        "",
        1,
    )
    .unwrap();
    let relation = |slot| {
        Relation::new_root(
            RelationId::new(),
            relation_type,
            from,
            to,
            0.9,
            vec![memory(slot)],
            ExtractorId::default(),
            slot,
            false,
        )
    };
    let attribution = RelationAttribution::Unattributed;
    let first_claim = statement_create(
        &txn,
        scope,
        SessionId::DEFAULT,
        &claim(from, predicate, 1, "draft"),
        1,
    )
    .unwrap();
    let original = relation_create(
        &txn,
        scope,
        &attribution,
        SessionId::DEFAULT,
        &relation(1),
        1,
    )
    .unwrap();
    ScopedEdgeWriter::new(&txn, scope, identity)
        .unwrap()
        .link(source, KIND, target, zero_disambiguator(), &edge)
        .unwrap();
    txn.commit().unwrap();
    assert_counts(&db, identity, "initial", 1, true);
    let small = point_read(db, identity);

    let (db, pin) = pin.open_for_replay(CACHE).unwrap();
    let txn = db.statement_write_txn().unwrap();
    let writer = ScopedEdgeWriter::new(&txn, scope, identity).unwrap();
    for slot in 3..MEMORY_COUNT {
        writer
            .link(
                NodeRef::Memory(memory(slot)),
                KIND,
                NodeRef::Memory(memory(slot + 1)),
                zero_disambiguator(),
                &edge,
            )
            .unwrap();
    }
    txn.commit().unwrap();
    assert_counts(&db, identity, "ten links", 1, true);
    let large = point_read(db, identity);
    assert_eq!(small, large, "point lookup with one and ten logical links");

    let (db, pin) = pin.open_for_replay(CACHE).unwrap();
    let txn = db.statement_write_txn().unwrap();
    let second_claim = statement_create(
        &txn,
        scope,
        SessionId::DEFAULT,
        &claim(from, predicate, 2, "ready"),
        2,
    )
    .unwrap();
    let replacement = relation_supersede(
        &txn,
        scope,
        &attribution,
        SessionId::DEFAULT,
        original,
        &relation(2),
        2,
    )
    .unwrap();
    txn.commit().unwrap();
    let read = db.read_txn().unwrap();
    assert_eq!(
        statement_get(&read, first_claim)
            .unwrap()
            .unwrap()
            .superseded_by,
        Some(second_claim),
        "second claim supersedes the first"
    );
    drop(read);
    assert_counts(&db, identity, "superseded", 2, true);

    let txn = db.statement_write_txn().unwrap();
    assert!(ScopedEdgeWriter::new(&txn, scope, identity)
        .unwrap()
        .unlink(source, KIND, target, zero_disambiguator())
        .unwrap());
    txn.commit().unwrap();
    assert_counts(&db, identity, "unlinked", 2, false);

    let txn = db.statement_write_txn().unwrap();
    ScopedEdgeWriter::new(&txn, scope, identity)
        .unwrap()
        .link(source, KIND, target, zero_disambiguator(), &edge)
        .unwrap();
    relation_supersede(
        &txn,
        scope,
        &attribution,
        SessionId::DEFAULT,
        replacement,
        &relation(3),
        3,
    )
    .unwrap();
    txn.abort().unwrap();
    assert_counts(&db, identity, "aborted", 2, false);

    let wal_dir = root.path().join("wal");
    journal_links(&wal_dir, identity);
    drop(db);
    let (mut db, mut pin) = pin.open_for_replay(CACHE).unwrap();
    for stage in ["replayed", "replayed again"] {
        let mut arena = ArenaFile::open(root.path().join("arena.bin"), SHARD, 64).unwrap();
        let route = ExactReplay {
            db: &db,
            pin: &pin,
            active,
        };
        let (report, _) = recover(&mut arena, &wal_dir, SHARD, &route).unwrap();
        assert_eq!(report.records_replayed, 2, "{stage}");
        assert_counts(&db, identity, stage, 2, true);
        drop(db);
        (db, pin) = pin.open_for_replay(CACHE).unwrap();
    }
}

#[test]
fn people_count_tracks_person_entities() {
    let root = tempfile::tempdir().unwrap();
    let (pin, _) = create_space(root.path());
    let (db, pin) = pin.open_for_replay(CACHE).unwrap();
    brain_metadata::test_support::declare_fixture_entity_types(db.db(), NAMESPACE.raw());
    let identity = pin.identity();
    let scope = RowScope::new(NAMESPACE, identity.space());
    let owner = SubjectId::from_bytes([1; 16]);
    let mut keys = InMemoryEntityKeys::new([2; 32]);
    keys.admit_subject(owner, [3; 32]);
    let [person, alias, organization] = [EntityId::new(), EntityId::new(), EntityId::new()];
    let organization_type = EntityTypeId::from(2);
    let mention =
        |slot, time, name| MentionWrite::named(owner, SessionId::DEFAULT, memory(slot), time, name);

    let txn = db.statement_write_txn().unwrap();
    for slot in 1..=10 {
        brain_metadata::test_support::write_memory(&txn, scope, memory(slot)).unwrap();
    }
    for (entity, entity_type, slot, name) in [
        (person, EntityType::PERSON_ID, 1, "Alice"),
        (alias, EntityType::PERSON_ID, 3, "Alyss"),
        (organization, organization_type, 1, "Arc Labs"),
    ] {
        entity_put(
            &txn,
            &keys,
            scope,
            entity,
            entity_type,
            &mention(slot, 1, name),
        )
        .unwrap();
    }
    entity_mention_record(&txn, &keys, person, &mention(2, 2, "Alice")).unwrap();
    entity_mention_record(&txn, &keys, alias, &mention(2, 3, "Alyss")).unwrap();
    txn.commit().unwrap();

    let assert_counts = |slot, people, entities| {
        let txn = db.read_txn().unwrap();
        let id = memory(slot);
        let stored = read_memory_counts(&txn, scope, identity, identity, id).unwrap();
        assert_eq!((stored.people(), stored.entities()), (people, entities));
        assert_eq!(stored, recount_memory_counts(&txn, scope, id).unwrap());
    };
    assert_counts(1, 1, 2);
    assert_counts(2, 2, 2);

    let txn = db.statement_write_txn().unwrap();
    merge_entity(
        &txn,
        person,
        alias,
        1.0,
        "same person".into(),
        MergeActor::System,
        60,
        10,
    )
    .unwrap();
    txn.commit().unwrap();
    assert_counts(2, 1, 1);
    assert_counts(3, 1, 1);

    let txn = db.statement_write_txn().unwrap();
    entity_retype(&txn, &keys, person, organization_type).unwrap();
    txn.commit().unwrap();
    let read = db.read_txn().unwrap();
    let dirty = MemoryCounts::dirty_memories(&read, scope, 10).unwrap();
    assert_eq!(dirty, [memory(1), memory(2), memory(3)]);
    drop(read);

    let txn = db.statement_write_txn().unwrap();
    assert_eq!(
        MemoryCounts::drain_dirty(&txn, scope, identity, NonZeroUsize::new(10).unwrap()).unwrap(),
        3
    );
    txn.commit().unwrap();
    assert_counts(1, 0, 2);
    assert_counts(2, 0, 1);
    assert_counts(3, 0, 1);

    let txn = db.statement_write_txn().unwrap();
    unmerge_entity(&txn, alias, MergeActor::System, 11).unwrap();
    txn.commit().unwrap();
    assert_counts(2, 1, 2);
    assert_counts(3, 1, 1);
}
