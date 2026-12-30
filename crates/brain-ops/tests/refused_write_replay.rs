//! A write the apply layer refused must not become state at the next boot.
//!
//! `submit` appends and fsyncs the WAL record before the apply rules on it,
//! so the log carries refused mutations alongside accepted ones. Recovery
//! replays everything above the durable watermark, which puts a refused
//! record in front of the replay path on any restart before the next
//! checkpoint moves past it. This drives the whole chain — refusal, the
//! durable record, replay into a fresh store — and pins that the row the
//! live path refused stays absent, and that the boot survives the record.
//!
//! A tombstone is the sharpest case. One `RELATION_TOMBSTONE` naming an
//! unknown or cross-tenant relation id answers 404 and leaves a record that
//! every boot replays until a checkpoint moves the watermark past it — up to
//! an hour of total unavailability from one malformed request. The boot that
//! completes is the acceptance criterion.

use redb::ReadableTable;
use std::sync::Arc;

use brain_core::nodes::assertion::{Modality, Polarity};
use brain_core::{
    Cardinality, EdgeKind, EdgeKindRef, Entity, EntityId, EntityType, ExtractorId, MemoryId,
    MemoryKind, NamespaceId, NodeRef, RelationId, SessionId, SpaceId,
};
use brain_index::{IndexParams, SharedHnsw};
use brain_metadata::entity::merge::MergeActor;
use brain_metadata::entity::ops::normalize_name;
use brain_metadata::relation::types::relation_type_intern;
use brain_metadata::tables::entity::flags as entity_flags;
use brain_metadata::tables::relation::RELATION_METADATA_TABLE;
use brain_metadata::{DeclScope, MetadataDb, RowScope};
use brain_ops::test_support::run_in_glommio;
use brain_ops::writer::wal_sink::{RecordingWalSink, WalSink};
use brain_ops::{Phase, PhaseAck, RealWriterHandle, TombstoneTarget, Write, WriteId};
use brain_planner::WriterError;
use brain_storage::arena::ArenaFile;
use brain_storage::recovery::{
    recover, replay_held, MetadataSink, MetadataSinkError, RecoveryError, RecoverySinks,
    SinkRouteError,
};
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::payload::{
    ForgetMode, ForgetPayload, ForgetReason, SpaceTransactionOperation, SpaceTransactionPayload,
};
use brain_storage::wal::record::{Lsn, WalRecord};
use brain_storage::wal::wal::Wal;

const SHARD_UUID: [u8; 16] = [0x5A; 16];
const NOW: u64 = 1_700_000_000_000_000_000;
const SPACE: [u8; 16] = [0x11; 16];
const ARENA_CAPACITY_SLOTS: u64 = 64;

fn scope() -> RowScope {
    RowScope::from_bytes(NamespaceId::SYSTEM.raw(), SPACE)
}

fn register_entity(db: &MetadataDb, name: &str) -> EntityId {
    let id = EntityId::new();
    let entity = Entity::new_active(
        id,
        EntityType::PERSON_ID,
        name.into(),
        normalize_name(name),
        NOW,
    );
    let wtxn = db.write_txn().unwrap();
    brain_metadata::entity::ops::entity_put_named(
        &wtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        scope(),
        &entity,
        Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        SessionId::NONE,
        brain_core::MemoryId::from_raw(1),
        1,
    )
    .unwrap();
    wtxn.commit().unwrap();
    id
}

/// Append `records` to a fresh WAL under `dir`, then replay them into a
/// fresh metadata store, as a restart does. Returns the store and how many
/// records replay accounted for.
fn replay_into_fresh_store(
    dir: &std::path::Path,
    records: Vec<WalRecord>,
) -> (Arc<MetadataDb>, u64) {
    let replayed = Arc::new(keyed_replay_store(
        MetadataDb::open(dir.join("replayed.redb")).unwrap(),
    ));
    let replayed_count = replay_into_store(dir, records, &OneStore::of(&replayed));
    (replayed, replayed_count)
}

fn replay_into_store(dir: &std::path::Path, records: Vec<WalRecord>, sinks: &OneStore) -> u64 {
    let wal_dir = dir.join("wal");
    std::fs::create_dir_all(&wal_dir).unwrap();
    let wal_dir_for_write = wal_dir.clone();
    run_in_glommio(move || async move {
        let wal = Wal::create(&wal_dir_for_write, SHARD_UUID).await.unwrap();
        for record in records {
            wal.append(record).await.unwrap();
        }
        wal.shutdown().await.unwrap();
    });

    let mut arena =
        ArenaFile::open(dir.join("arena.bin"), SHARD_UUID, ARENA_CAPACITY_SLOTS).unwrap();
    let (report, _allocator) = recover(&mut arena, &wal_dir, SHARD_UUID, sinks)
        .expect("a refused record must not fail the boot");
    report.records_replayed
}

fn keyed_replay_store(db: MetadataDb) -> MetadataDb {
    brain_metadata::test_support::declare_fixture_entity_types(
        db.db(),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    );
    db.with_entity_keys(Arc::new(
        brain_metadata::tables::entity_mention::fixture_entity_keys(),
    ))
    .with_space_keys(Arc::new(
        brain_metadata::registry::keys::InMemorySpaceKeys::new(),
    ))
}

struct GroupedRecords {
    db: Arc<MetadataDb>,
    owner: brain_metadata::PublishedSpaceRecords,
    placement: brain_metadata::SpacePlacement,
}

impl GroupedRecords {
    fn open(root: &std::path::Path) -> Self {
        use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
        use brain_metadata::{
            GenerationKeyState, GenerationRootKeys, PublishedSpaceRecords, SpacePlacements,
            SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
        };
        use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};
        use std::num::{NonZeroU64, NonZeroUsize};

        let namespace = NamespaceId::from(OWNER_NAMESPACE);
        std::fs::create_dir_all(root).unwrap();
        let catalog =
            NamespaceCatalog::reconcile(root, &[(namespace.raw(), OWNER_NAMESPACE_NAME.into())])
                .unwrap();
        let paths = catalog.lookup(namespace).unwrap();
        std::fs::create_dir_all(paths.root()).unwrap();
        let control = MetadataDb::open(paths.metadata_db()).unwrap();
        let placement_limit = NonZeroU64::MIN;
        let cache = NonZeroUsize::new(1024 * 1024).unwrap();
        SpacePlacements::new(control.db(), paths.uuid(), placement_limit)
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
            namespace,
            &mut custody,
            &ring,
            cache,
            placement_limit,
        )
        .unwrap();
        let registration = StagedSpaceRegistration::new(
            paths.uuid(),
            SpaceId::from(SPACE),
            [4; 16],
            NOW,
            "replay".into(),
            None,
        )
        .unwrap();
        let SpaceProvisionOutcome::Published(receipt) =
            publication.provision_first(registration).unwrap()
        else {
            panic!("the fixture space must be published");
        };
        let placement = publication
            .active_after_publication(receipt)
            .unwrap()
            .placement();
        let identity = placement.intent().identity();
        let generation = SpaceGenerationPaths::new(root, &paths, identity).unwrap();
        let GenerationKeyState::Live(snapshot) =
            GenerationRootKeys::new(identity, &mut custody, &ring)
                .unwrap()
                .lookup_existing()
                .unwrap()
        else {
            panic!("the fixture space must have a live generation key");
        };
        let owner = PublishedSpaceRecords::pin(&generation, placement, snapshot).unwrap();
        let (db, owner) = owner.open_for_replay(cache).unwrap();
        Self {
            db: Arc::new(keyed_replay_store(db)),
            owner,
            placement,
        }
    }

    /// Commit one group as the records owner does: an ENCODE member is
    /// committed under the store's payload keys, any other group without them.
    fn apply(&self, lsn: Lsn, group: &SpaceTransactionPayload) -> Result<(), MetadataSinkError> {
        let namespace = NamespaceId::from(OWNER_NAMESPACE);
        match self
            .db
            .subject_keys(RowScope::from_bytes(OWNER_NAMESPACE, SPACE))
            .filter(|_| !group.operations().is_empty())
        {
            Some(keys) => self.owner.commit_space_transaction_with_keys(
                &self.db,
                namespace,
                self.placement,
                lsn,
                group,
                &*keys,
            )?,
            None => self.owner.commit_space_transaction_without_keys(
                &self.db,
                namespace,
                self.placement,
                lsn,
                group,
            )?,
        };
        Ok(())
    }

    /// Seed active memory rows owned by the fixture space.
    fn seed(&self, ids: &[MemoryId]) {
        let seed = self.db.write_txn().unwrap();
        for id in ids {
            brain_metadata::test_support::write_memory(
                &seed,
                RowScope::from_bytes(OWNER_NAMESPACE, SPACE),
                *id,
            )
            .unwrap();
        }
        seed.commit().unwrap();
    }

    /// The peers `anchor` has a visible built-in link with, in `direction`.
    fn visible_peers(
        &self,
        anchor: MemoryId,
        direction: brain_metadata::tables::edge::MemoryLinkDirection,
    ) -> Vec<MemoryId> {
        let rtxn = self.db.read_txn().unwrap();
        let (rows, _, _) = brain_metadata::tables::edge::page_inspect_links(
            &rtxn,
            RowScope::from_bytes(OWNER_NAMESPACE, SPACE),
            self.owner.identity(),
            anchor,
            direction,
            None,
            std::num::NonZeroUsize::new(16).unwrap(),
        )
        .unwrap()
        .into_parts();
        rows.into_iter().map(|(_, peer, _)| peer).collect()
    }

    fn sinks(&self) -> OneStore<'_> {
        OneStore {
            db: Arc::clone(&self.db),
            grouped: Some(self),
        }
    }
}

fn forget_group(
    identity: brain_storage::SpaceIdentity,
    memory: MemoryId,
    mode: ForgetMode,
) -> SpaceTransactionPayload {
    let request = WriteId::new();
    let at = NOW + 20;
    let member = SpaceTransactionOperation::forget(
        ForgetPayload {
            memory_id: memory,
            request_id: brain_core::RequestId(request.as_uuid()),
            space_id: identity.space(),
            namespace_id: memory.namespace(),
            mode,
            reason: ForgetReason::ClientRequest,
        },
        [1; 32],
        at,
    )
    .unwrap();
    SpaceTransactionPayload::new_group(
        identity,
        brain_core::TxnId(request.as_uuid()),
        at,
        vec![member],
    )
    .unwrap()
}

/// A grouped LINK member joining `from` to `to` in the fixture space.
fn link_member(
    identity: brain_storage::SpaceIdentity,
    from: MemoryId,
    to: MemoryId,
    at: u64,
) -> SpaceTransactionOperation {
    SpaceTransactionOperation::link(
        brain_storage::wal::payload::LinkPayload {
            source: NodeRef::Memory(from),
            target: NodeRef::Memory(to),
            edge_kind: EdgeKindRef::Builtin(EdgeKind::Caused),
            weight: 0.5,
            origin: brain_core::EdgeOrigin::Explicit,
            space_id: identity.space(),
            namespace_id: NamespaceId::from(OWNER_NAMESPACE),
        },
        brain_core::RequestId(WriteId::new().as_uuid()),
        [2; 32],
        at,
    )
    .unwrap()
}

/// A grouped ENCODE member creating `id`, sealed under `db`'s payload keys.
fn encode_member(
    db: &MetadataDb,
    identity: brain_storage::SpaceIdentity,
    id: MemoryId,
    at: u64,
) -> SpaceTransactionOperation {
    use brain_metadata::recovery::memory::seal_encode_payloads;
    use brain_storage::wal::payload::{EncodePayload, SpaceEncodePayload};

    let keys = db.subject_keys(RowScope::from_bytes(OWNER_NAMESPACE, SPACE));
    let sealed = seal_encode_payloads(
        keys.as_deref().map(|keys| keys as _),
        RowScope::from_bytes(OWNER_NAMESPACE, SPACE),
        id,
        None,
        "sibling memory",
        &[],
    )
    .unwrap();
    let request = brain_core::RequestId(WriteId::new().as_uuid());
    let body = EncodePayload {
        sealed_source_context: Vec::new(),
        memory_id: id,
        request_id: request,
        space_id: identity.space(),
        namespace_id: NamespaceId::from(OWNER_NAMESPACE),
        session_id: SessionId::NONE,
        kind: MemoryKind::Episodic,
        salience_initial: 0.5,
        embedding_model_fp: [0; 16],
        sealed_text: sealed.sealed_text,
        text_len: sealed.text_len,
        sealed_vector: sealed.sealed_vector,
        vector_dims: sealed.vector_dims,
        edges: Vec::new(),
        request_hash: [3; 32],
        response_payload: Vec::new(),
        content_hash: None,
        created_at_unix_nanos: at,
        subject: None,
        tier: 2,
    };
    SpaceTransactionOperation::encode(SpaceEncodePayload::new(identity, request, body).unwrap())
        .unwrap()
}

fn transaction_group(
    identity: brain_storage::SpaceIdentity,
    at: u64,
    members: Vec<SpaceTransactionOperation>,
) -> SpaceTransactionPayload {
    SpaceTransactionPayload::new_group(
        identity,
        brain_core::TxnId(WriteId::new().as_uuid()),
        at,
        members,
    )
    .unwrap()
}

/// Durable records for `groups`, in order, as the WAL holds them.
fn journal(groups: &[SpaceTransactionPayload]) -> Vec<WalRecord> {
    let sink = RecordingWalSink::new();
    futures_lite::future::block_on(async {
        for group in groups {
            sink.append(group.wal_record()).await.unwrap();
        }
    });
    sink.appended()
}

/// One store, reached by routing.
///
/// Holds a shared handle rather than opening its own: redb takes an exclusive
/// lock per file, so the router cannot open a store the test already has open.
struct OneStore<'a> {
    db: Arc<MetadataDb>,
    grouped: Option<&'a GroupedRecords>,
}

impl OneStore<'_> {
    fn of(store: &Arc<MetadataDb>) -> Self {
        Self {
            db: Arc::clone(store),
            grouped: None,
        }
    }
}

impl RecoverySinks for OneStore<'_> {
    fn durable_lsn(&self) -> u64 {
        MetadataSink::durable_lsn(self.db.as_ref())
    }

    fn namespace_sink(
        &self,
        _namespace: brain_core::NamespaceId,
    ) -> Result<Arc<dyn MetadataSink>, SinkRouteError> {
        Ok(Arc::clone(&self.db) as Arc<dyn MetadataSink>)
    }

    fn shard_sink(&self) -> Arc<dyn MetadataSink> {
        Arc::clone(&self.db) as Arc<dyn MetadataSink>
    }

    fn apply_space_transaction(
        &self,
        lsn: Lsn,
        record: &SpaceTransactionPayload,
    ) -> Result<(), MetadataSinkError> {
        self.grouped
            .expect("the replay fixture must provision an exact records owner")
            .apply(lsn, record)
    }

    fn phase_body_namespace(
        &self,
        _record: &brain_storage::wal::payload::PhaseBodyRecord,
    ) -> Result<brain_core::NamespaceId, SinkRouteError> {
        Ok(brain_core::NamespaceId::SYSTEM)
    }
}

/// The acceptance case for the whole refusal contract: one
/// `RELATION_TOMBSTONE` naming a relation id the store does not hold is
/// answered 404, its record is durable, and the next boot completes.
///
/// Until replay reproduced the refusal this record failed every boot for as
/// long as the hourly checkpoint cadence left it above the durable
/// watermark — total unavailability from one malformed request.
#[test]
fn a_relation_tombstone_refused_at_write_time_does_not_fail_the_next_boot() {
    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));

    // No relation was ever created at this id, which is what the apply
    // layer refuses the tombstone on.
    let ghost = RelationId::new();
    let write = Write::single(
        WriteId::new(),
        SpaceId::from(SPACE),
        Phase::Tombstone {
            target: TombstoneTarget::Relation(ghost),
            reason: 0,
            at_unix_nanos: NOW,
        },
    )
    .with_namespace(NamespaceId::SYSTEM);

    let (_shared, hnsw_writer) = SharedHnsw::new(IndexParams::default()).unwrap();
    let sink = Arc::new(RecordingWalSink::new());
    let writer = RealWriterHandle::new(
        brain_ops::test_support::keyed_stores_for_tests(db.clone(), dir.path()),
        hnsw_writer,
    )
    .with_wal_sink(sink.clone());
    let refusal = futures_lite::future::block_on(writer.submit(write))
        .expect_err("a tombstone naming an unknown relation is refused");
    let refusal = format!("{refusal}");
    assert!(
        refusal.contains("relation"),
        "the caller is told the relation is not there, got: {refusal}",
    );

    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .map(|r| r.kind)
            .collect::<Vec<WalRecordKind>>(),
        vec![WalRecordKind::RelationTombstone],
        "the record is durable before the apply rules on it",
    );

    let (replayed, replayed_count) = replay_into_fresh_store(dir.path(), appended);
    assert_eq!(replayed_count, 1);

    let rtxn = replayed.read_txn().unwrap();
    let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    assert!(
        sidecar.get(&ghost.to_bytes()).unwrap().is_none(),
        "replay must not invent the row the write path refused",
    );
}

/// The same shape for the entity family: a tombstone naming an entity the
/// store does not hold is answered 404 and its record does not fail the boot.
#[test]
fn an_entity_tombstone_refused_at_write_time_does_not_fail_the_next_boot() {
    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));

    let ghost = EntityId::new();
    let write = Write::single(
        WriteId::new(),
        SpaceId::from(SPACE),
        Phase::Tombstone {
            target: TombstoneTarget::Entity(ghost),
            reason: 0,
            at_unix_nanos: NOW,
        },
    )
    .with_namespace(NamespaceId::SYSTEM);

    let (_shared, hnsw_writer) = SharedHnsw::new(IndexParams::default()).unwrap();
    let sink = Arc::new(RecordingWalSink::new());
    let writer = RealWriterHandle::new(
        brain_ops::test_support::keyed_stores_for_tests(db.clone(), dir.path()),
        hnsw_writer,
    )
    .with_wal_sink(sink.clone());
    futures_lite::future::block_on(writer.submit(write))
        .expect_err("a tombstone naming an unknown entity is refused");

    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .map(|r| r.kind)
            .collect::<Vec<WalRecordKind>>(),
        vec![WalRecordKind::EntityTombstone],
        "the record is durable before the apply rules on it",
    );

    let (replayed, replayed_count) = replay_into_fresh_store(dir.path(), appended);
    assert_eq!(replayed_count, 1);

    let rtxn = replayed.read_txn().unwrap();
    assert!(
        brain_metadata::entity::ops::entity_get(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            ghost
        )
        .unwrap()
        .is_none(),
        "replay must not invent the row the write path refused",
    );
}

#[test]
fn a_relation_create_refused_at_write_time_leaves_no_row_after_replay() {
    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));

    // `to` is registered; `from` never is, which is what the apply layer
    // refuses the create on.
    let to = register_entity(&db, "charles");
    let from = EntityId::new();

    let ty = {
        let wtxn = db.write_txn().unwrap();
        let ty = relation_type_intern(
            &wtxn,
            DeclScope::base("refused"),
            "knows",
            None,
            None,
            Cardinality::ManyToMany,
            false,
            1,
            "",
            NOW,
        )
        .unwrap();
        wtxn.commit().unwrap();
        ty
    };

    let relation_id = RelationId::new();
    let write = Write::single(
        WriteId::new(),
        SpaceId::from(SPACE),
        Phase::UpsertRelation {
            id: relation_id,
            ty,
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session: SessionId::NONE,
            from,
            to,
            polarity: Polarity::Affirmed,
            modality: Modality::Actual,
            confidence: 0.9,
            evidence_memories: vec![],
            is_symmetric: false,
            extractor: ExtractorId::from(0),
            extracted_at_unix_nanos: NOW,
            properties_blob: Vec::new(),
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            relation_type_intern_hint: None,
        },
    )
    .with_namespace(NamespaceId::SYSTEM);

    let (_shared, hnsw_writer) = SharedHnsw::new(IndexParams::default()).unwrap();
    let sink = Arc::new(RecordingWalSink::new());
    let writer = RealWriterHandle::new(
        brain_ops::test_support::keyed_stores_for_tests(db.clone(), dir.path()),
        hnsw_writer,
    )
    .with_wal_sink(sink.clone());
    futures_lite::future::block_on(writer.submit(write))
        .expect_err("a relation create whose `from` entity is unregistered is refused");

    // The refusal left the live store empty and the WAL record durable.
    {
        let rtxn = db.read_txn().unwrap();
        let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
        assert!(
            sidecar.get(&relation_id.to_bytes()).unwrap().is_none(),
            "the refused create wrote no row"
        );
    }
    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .map(|r| r.kind)
            .collect::<Vec<WalRecordKind>>(),
        vec![WalRecordKind::RelationCreate],
        "the record is durable before the apply rules on it",
    );

    // Replay that record into a fresh store, as a restart does.
    let (replayed, replayed_count) = replay_into_fresh_store(dir.path(), appended);
    assert_eq!(replayed_count, 1);

    let rtxn = replayed.read_txn().unwrap();
    let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    assert!(
        sidecar.get(&relation_id.to_bytes()).unwrap().is_none(),
        "replay must not create the relation the write path refused",
    );
}

/// A LINK replayed after a grouped FORGET of one endpoint leaves no visible
/// edge to the forgotten memory; a later LINK to a live sibling still joins.
#[test]
fn direct_link_after_tombstone_stays_absent_after_replay() {
    use brain_metadata::tables::edge::MemoryLinkDirection::{Incoming, Outgoing};

    let dir = tempfile::tempdir().unwrap();
    let replay = GroupedRecords::open(dir.path());
    let source = MemoryId::pack(OWNER_NAMESPACE, 11, 0);
    let target = MemoryId::pack(OWNER_NAMESPACE, 12, 0);
    let sibling = MemoryId::pack(OWNER_NAMESPACE, 13, 0);
    replay.seed(&[source, target, sibling]);

    let identity = replay.owner.identity();
    let records = journal(&[
        forget_group(identity, target, ForgetMode::Soft),
        transaction_group(
            identity,
            NOW + 30,
            vec![link_member(identity, source, target, NOW + 30)],
        ),
        transaction_group(
            identity,
            NOW + 31,
            vec![link_member(identity, source, sibling, NOW + 31)],
        ),
    ]);
    assert!(records
        .iter()
        .all(|record| record.kind == WalRecordKind::SpaceTransaction));

    assert_eq!(replay_held(&replay.sinks(), &records).unwrap(), 3);
    assert!(!memory_is_active(&replay.db, target));
    assert!(memory_is_active(&replay.db, sibling));
    assert_eq!(
        replay.visible_peers(source, Outgoing),
        vec![sibling],
        "replay joins the live sibling and exposes no edge to the forgotten memory",
    );
    assert!(replay.visible_peers(target, Incoming).is_empty());
}

// ---------------------------------------------------------------------------
// The tenant wall on tombstone replay.
//
// A tombstone names a row by a global id, and the metadata mutators retire
// whatever row carries that id. Ownership is the apply layer's to enforce, so
// a tombstone naming another tenant's row is answered 404 and its record is
// durable all the same. Replay refuses it the same way: the record carries the
// `(namespace, space)` its write ran under, and only a row that scope owns is
// the record's to retire. Each case below submits the legitimate tombstone and
// the cross-tenant one in one run, so a wall that refuses everything fails as
// loudly as one that refuses nothing.
// ---------------------------------------------------------------------------

/// The owning tenant for the tenant-wall cases: one namespace, one space.
const OWNER_NAMESPACE: u32 = 1;
/// The name the shard registry interns the owning tenant under. Key material
/// is addressed by the tenant NAME, and a namespace with no registry row opens
/// keyless and refuses every write.
const OWNER_NAMESPACE_NAME: &str = "owner-tenant";
/// Another space inside the owner's namespace — a sibling app of one tenant.
const OTHER_SPACE: [u8; 16] = [0x22; 16];
/// Another namespace — a different tenant entirely.
const OTHER_NAMESPACE: u32 = 2;
/// The name the shard registry interns that other tenant under. Its own, so
/// the two are two namespaces and the wall between them is a wall.
const OTHER_NAMESPACE_NAME: &str = "intruder-tenant";

/// A writer over `db` as the shard store, with both tenants interned so each
/// namespace store opens keyed.
///
/// Both, not only the owner: an intruder whose namespace has no registry row
/// is refused for want of a key, and every case here asserts on a refusal that
/// names the row the intruder does not own.
fn fresh_writer(
    db: Arc<MetadataDb>,
    shard_root: &std::path::Path,
) -> (RealWriterHandle, Arc<RecordingWalSink>) {
    {
        let wtxn = db.write_txn().unwrap();
        for (id, name) in [
            (OWNER_NAMESPACE, OWNER_NAMESPACE_NAME),
            (OTHER_NAMESPACE, OTHER_NAMESPACE_NAME),
        ] {
            assert_eq!(
                brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, NOW).unwrap(),
                NamespaceId::from(id),
                "{name} must hold the id the writes in this file carry",
            );
        }
        wtxn.commit().unwrap();
    }
    let stores = brain_ops::test_support::keyed_stores_for_tests(db, shard_root);
    // Each namespace's writes land in its own store, which declares the
    // fixture entity types its creates name.
    for namespace in [OWNER_NAMESPACE, OTHER_NAMESPACE] {
        let store = stores.get(NamespaceId::from(namespace)).unwrap();
        brain_metadata::test_support::declare_fixture_entity_types(store.db(), namespace);
    }
    let (_shared, hnsw_writer) = SharedHnsw::new(IndexParams::default()).unwrap();
    let sink = Arc::new(RecordingWalSink::new());
    let writer = RealWriterHandle::new(stores, hnsw_writer).with_wal_sink(sink.clone());
    (writer, sink)
}

#[test]
fn space_schema_validator_rejects_an_oversized_predicate() {
    use brain_ops::handlers::schema_wire;
    use brain_protocol::schema::{parse_schema, validate_located_with, DeclaredContext};

    let name = "p".repeat(65);
    let document = format!(
        "namespace {OWNER_NAMESPACE_NAME}\ndefine predicate {name} {{ kind: Preference object: Value<text> }}\n"
    );
    let schema = parse_schema(&document).unwrap();
    let errors = validate_located_with(&document, &schema, &DeclaredContext::default())
        .expect_err("the space schema compiler must reject an oversized predicate");
    let errors = schema_wire::validation_errors(errors.iter());
    assert!(errors
        .iter()
        .any(|error| error.code == "NameTooLong" && error.message.contains("64")));
}

fn write_as(namespace: u32, space: [u8; 16], phase: Phase) -> Write {
    Write::single(WriteId::new(), SpaceId::from(space), phase)
        .with_namespace(NamespaceId::from(namespace))
}

fn upsert_entity_phase(id: EntityId, name: &str) -> Phase {
    Phase::UpsertEntity {
        id,
        ty: EntityType::PERSON_ID,
        subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
        session: SessionId::NONE,
        canonical: name.into(),
        attributes: brain_core::EntityAttributes::default(),
        created_at_unix_nanos: NOW,
    }
}

fn tombstone_phase(target: TombstoneTarget) -> Phase {
    Phase::Tombstone {
        target,
        reason: 0,
        at_unix_nanos: NOW + 5,
    }
}

fn merge_phase(source: EntityId, target: EntityId, actor: MergeActor) -> Phase {
    Phase::MergeEntities {
        source,
        target,
        retain_aliases: true,
        retain_attributes: true,
        at_unix_nanos: NOW + 100,
        confidence: 0.95,
        reason: "duplicate".into(),
        actor,
        grace_seconds: 7 * 24 * 60 * 60,
    }
}

/// An entity tombstone issued by another NAMESPACE — the outer wall. The
/// owner's own tombstone, submitted in the same run, still retires its row.
#[test]
fn an_entity_tombstone_from_another_namespace_leaves_the_row_active_after_replay() {
    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db.clone(), dir.path());

    let retired = EntityId::new();
    let defended = EntityId::new();
    for (id, name) in [
        (retired, "Retired By Owner"),
        (defended, "Owned By Tenant A"),
    ] {
        futures_lite::future::block_on(writer.submit(write_as(
            OWNER_NAMESPACE,
            SPACE,
            upsert_entity_phase(id, name),
        )))
        .expect("the owner's create is accepted");
    }

    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        tombstone_phase(TombstoneTarget::Entity(retired)),
    )))
    .expect("the owner may retire its own entity");

    let refusal = futures_lite::future::block_on(writer.submit(write_as(
        OTHER_NAMESPACE,
        SPACE,
        tombstone_phase(TombstoneTarget::Entity(defended)),
    )))
    .expect_err("a tombstone naming another namespace's entity is refused");
    assert!(
        format!("{refusal}").contains("entity"),
        "the caller is told the entity is not there, got: {refusal}",
    );

    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::EntityTombstone)
            .count(),
        2,
        "both tombstones are durable before the apply rules on them",
    );

    let (replayed, _) = replay_into_fresh_store(dir.path(), appended);
    let rtxn = replayed.read_txn().unwrap();
    let defended_row = brain_metadata::entity::ops::entity_get(
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        defended,
    )
    .unwrap()
    .expect("the other tenant's row replayed under its own owner");
    assert_eq!(
        defended_row.flags & entity_flags::TOMBSTONED,
        0,
        "replay must not retire a row the record's tenant does not own",
    );
    let retired_row = brain_metadata::entity::ops::entity_get(
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        retired,
    )
    .unwrap()
    .expect("a tombstoned entity keeps its row");
    assert_ne!(
        retired_row.flags & entity_flags::TOMBSTONED,
        0,
        "the owner's own tombstone still applies on replay",
    );
}

/// A statement tombstone issued by another SPACE in the owner's namespace —
/// the inner wall. The owner's own tombstone still retires its row.
#[test]
fn a_statement_tombstone_from_another_space_leaves_the_row_current_after_replay() {
    use brain_metadata::tables::statement::OpenStatementRows;

    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db.clone(), dir.path());

    let subject = EntityId::new();
    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        upsert_entity_phase(subject, "Statement Subject"),
    )))
    .expect("the owner's subject create is accepted");

    let mut ids = Vec::new();
    for predicate in ["likes", "prefers"] {
        let id = brain_core::StatementId::new();
        futures_lite::future::block_on(writer.submit(write_as(
            OWNER_NAMESPACE,
            SPACE,
            Phase::UpsertStatement {
                id,
                kind: brain_core::StatementKind::Fact,
                session: SessionId::NONE,
                subject: brain_core::SubjectRef::Entity(subject),
                predicate: brain_core::PredicateId::from(0),
                object: brain_core::StatementObject::Value(brain_core::StatementValue::Text(
                    "blue".into(),
                )),
                polarity: brain_core::Polarity::Affirmed,
                tier: brain_core::TrustTier::Asserted,
                writer: brain_core::WriterChannel::first_party(1),
                asserted_by: None,
                confidence: 0.9,
                evidence: brain_ops::EvidenceRefPhase::Inline(vec![]),
                valid_from_unix_nanos: None,
                valid_to_unix_nanos: None,
                extractor: ExtractorId::from(0),
                extracted_at_unix_nanos: NOW,
                schema_version: 1,
                predicate_intern_hint: Some(("app".into(), predicate.into())),
            },
        )))
        .expect("the owner's statement create is accepted");
        ids.push(id);
    }
    let (retired, defended) = (ids[0], ids[1]);

    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        tombstone_phase(TombstoneTarget::Statement(retired)),
    )))
    .expect("the owner may retire its own statement");

    let refusal = futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        OTHER_SPACE,
        tombstone_phase(TombstoneTarget::Statement(defended)),
    )))
    .expect_err("a tombstone naming another space's statement is refused");
    assert!(
        format!("{refusal}").contains("statement"),
        "the caller is told the statement is not there, got: {refusal}",
    );

    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::StatementTombstone)
            .count(),
        2,
        "both tombstones are durable before the apply rules on them",
    );

    let (replayed, _) = replay_into_fresh_store(dir.path(), appended);
    let rtxn = replayed.read_txn().unwrap();
    let table = rtxn.open_statement_rows().unwrap();
    let defended_row = table
        .get(&defended.to_bytes())
        .unwrap()
        .map(|g| g.value())
        .expect("the other space's row replayed under its own owner");
    assert!(
        !defended_row.is_tombstoned(),
        "replay must not retire a row the record's tenant does not own",
    );
    let retired_row = table
        .get(&retired.to_bytes())
        .unwrap()
        .map(|g| g.value())
        .expect("a tombstoned statement keeps its row");
    assert!(
        retired_row.is_tombstoned(),
        "the owner's own tombstone still applies on replay",
    );
}

/// A relation tombstone issued by another space in the owner's namespace. The
/// owner's own tombstone still retires its sidecar.
#[test]
fn a_relation_tombstone_from_another_space_leaves_the_sidecar_current_after_replay() {
    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db.clone(), dir.path());

    let endpoints: Vec<EntityId> = ["Alpha", "Beta", "Gamma"]
        .iter()
        .map(|name| {
            let id = EntityId::new();
            futures_lite::future::block_on(writer.submit(write_as(
                OWNER_NAMESPACE,
                SPACE,
                upsert_entity_phase(id, name),
            )))
            .expect("the owner's create is accepted");
            id
        })
        .collect();

    let mut relations = Vec::new();
    for to in [endpoints[1], endpoints[2]] {
        let id = RelationId::new();
        futures_lite::future::block_on(writer.submit(write_as(
            OWNER_NAMESPACE,
            SPACE,
            Phase::UpsertRelation {
                id,
                ty: brain_core::RelationTypeId::from(0),
                subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
                session: SessionId::NONE,
                from: endpoints[0],
                to,
                polarity: Polarity::Affirmed,
                modality: Modality::Actual,
                confidence: 0.9,
                evidence_memories: vec![],
                is_symmetric: false,
                extractor: ExtractorId::from(0),
                extracted_at_unix_nanos: NOW,
                properties_blob: Vec::new(),
                valid_from_unix_nanos: None,
                valid_to_unix_nanos: None,
                relation_type_intern_hint: Some(("app".into(), "knows".into())),
            },
        )))
        .expect("the owner's relation create is accepted");
        relations.push(id);
    }
    let (retired, defended) = (relations[0], relations[1]);

    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        tombstone_phase(TombstoneTarget::Relation(retired)),
    )))
    .expect("the owner may retire its own relation");

    let refusal = futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        OTHER_SPACE,
        tombstone_phase(TombstoneTarget::Relation(defended)),
    )))
    .expect_err("a tombstone naming another space's relation is refused");
    assert!(
        format!("{refusal}").contains("relation"),
        "the caller is told the relation is not there, got: {refusal}",
    );

    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::RelationTombstone)
            .count(),
        2,
        "both tombstones are durable before the apply rules on them",
    );

    let (replayed, _) = replay_into_fresh_store(dir.path(), appended);
    let rtxn = replayed.read_txn().unwrap();
    let sidecar = rtxn.open_table(RELATION_METADATA_TABLE).unwrap();
    let defended_row = sidecar
        .get(&defended.to_bytes())
        .unwrap()
        .map(|g| g.value())
        .expect("the other space's sidecar replayed under its own owner");
    assert_eq!(
        defended_row.tombstoned, 0,
        "replay must not retire a row the record's tenant does not own",
    );
    assert_eq!(defended_row.is_current, 1);
    let retired_row = sidecar
        .get(&retired.to_bytes())
        .unwrap()
        .map(|g| g.value())
        .expect("a tombstoned relation keeps its sidecar");
    assert_eq!(
        retired_row.tombstoned, 1,
        "the owner's own tombstone still applies on replay",
    );
}

/// The boot-stop contract for the statement family, the sibling of the entity
/// and relation cases above: a tombstone naming a statement the store does not
/// hold is answered 404 and its record does not fail the boot.
#[test]
fn a_statement_tombstone_refused_at_write_time_does_not_fail_the_next_boot() {
    use brain_metadata::tables::statement::OpenStatementRows;

    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db.clone(), dir.path());

    let ghost = brain_core::StatementId::new();
    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        tombstone_phase(TombstoneTarget::Statement(ghost)),
    )))
    .expect_err("a tombstone naming an unknown statement is refused");

    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .map(|r| r.kind)
            .collect::<Vec<WalRecordKind>>(),
        vec![WalRecordKind::StatementTombstone],
        "the record is durable before the apply rules on it",
    );

    let (replayed, replayed_count) = replay_into_fresh_store(dir.path(), appended);
    assert_eq!(replayed_count, 1);

    let rtxn = replayed.read_txn().unwrap();
    let table = rtxn.open_statement_rows().unwrap();
    assert!(
        table.get(&ghost.to_bytes()).unwrap().is_none(),
        "replay must not invent the row the write path refused",
    );
}

// ---------------------------------------------------------------------------
// The tenant wall on non-tombstone replay.
//
// An entity mutation names a row by a global id, and the metadata mutators
// rewrite whatever row carries that id. Ownership is the apply layer's to
// enforce, so an update, rename, merge or unmerge naming another tenant's row
// is answered 404 and its record is durable all the same. Replay refuses it
// the same way: the record carries the `(namespace, space)` its write ran
// under, and only a row that scope owns is the record's to change. Each case
// below submits the legitimate mutation and the cross-tenant one in one run,
// so a wall that refuses everything fails as loudly as one that refuses
// nothing.
// ---------------------------------------------------------------------------

/// Two entities owned by `OWNER_NAMESPACE` / `SPACE`: one the owner mutates,
/// one an intruder names.
fn two_owned_entities(writer: &RealWriterHandle, names: [&str; 2]) -> (EntityId, EntityId) {
    let ids = names.map(|name| {
        let id = EntityId::new();
        futures_lite::future::block_on(writer.submit(write_as(
            OWNER_NAMESPACE,
            SPACE,
            upsert_entity_phase(id, name),
        )))
        .expect("the owner's create is accepted");
        id
    });
    (ids[0], ids[1])
}

/// An entity update issued by another NAMESPACE. The owner's own update,
/// submitted in the same run, still rewrites its row.
#[test]
fn an_entity_update_from_another_namespace_leaves_the_row_unchanged_after_replay() {
    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db.clone(), dir.path());

    let (updated, defended) =
        two_owned_entities(&writer, ["Updated By Owner", "Owned By Tenant A"]);

    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        Phase::UpdateEntity {
            id: updated,
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session: SessionId::NONE,
            spelling: "Updated Again".into(),
            attributes_blob: Vec::new(),
            at_unix_nanos: NOW + 5,
        },
    )))
    .expect("the owner may update its own entity");

    let refusal = futures_lite::future::block_on(writer.submit(write_as(
        OTHER_NAMESPACE,
        SPACE,
        Phase::UpdateEntity {
            id: defended,
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session: SessionId::NONE,
            spelling: "Hijacked By Tenant B".into(),
            attributes_blob: Vec::new(),
            at_unix_nanos: NOW + 5,
        },
    )))
    .expect_err("an update naming another namespace's entity is refused");
    assert!(
        format!("{refusal}").contains("entity"),
        "the caller is told the entity is not there, got: {refusal}",
    );

    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::EntityUpdate)
            .count(),
        2,
        "both updates are durable before the apply rules on them",
    );

    let (replayed, _) = replay_into_fresh_store(dir.path(), appended);
    let rtxn = replayed.read_txn().unwrap();
    let defended_row = brain_metadata::entity::ops::entity_get(
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        defended,
    )
    .unwrap()
    .expect("the other tenant's row replayed under its own owner");
    assert_eq!(
        defended_row.canonical_name.as_deref(),
        Some("Owned By Tenant A"),
        "replay must not rewrite a row the record's tenant does not own",
    );
    assert!(
        !defended_row.aliases.iter().any(|a| a == "intruder-alias"),
        "and must not plant the refused aliases",
    );
    let updated_row = brain_metadata::entity::ops::entity_get(
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        updated,
    )
    .unwrap()
    .expect("the owner's row replayed");
    // CHANGED ASSERTION. This required the owner's update to have moved the
    // canonical name. An UPDATE does not move it — the later spelling is an
    // ALIAS, not an overwrite, and only a RENAME promotes a spelling to the
    // identity tag. So what replay owes the owner's update is the alias, and
    // asserting the canonical name would be asserting a rename.
    assert_eq!(
        updated_row.canonical_name.as_deref(),
        Some("Updated By Owner"),
        "an update adds a spelling; it does not overwrite the identity tag",
    );
    assert!(
        updated_row.aliases.iter().any(|a| a == "Updated Again"),
        "the owner's own update still applies on replay, as an alias: {:?}",
        updated_row.aliases,
    );
}

/// An entity rename issued by another SPACE in the owner's namespace — the
/// inner wall. The owner's own rename still moves its canonical name.
#[test]
fn an_entity_rename_from_another_space_leaves_the_name_alone_after_replay() {
    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db.clone(), dir.path());

    let (renamed, defended) =
        two_owned_entities(&writer, ["Renamed By Owner", "Owned By Tenant A"]);

    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        Phase::RenameEntity {
            id: renamed,
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session: SessionId::NONE,
            new_spelling: "Renamed Again".into(),
            at_unix_nanos: NOW + 5,
        },
    )))
    .expect("the owner may rename its own entity");

    let refusal = futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        OTHER_SPACE,
        Phase::RenameEntity {
            id: defended,
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            session: SessionId::NONE,
            new_spelling: "Renamed By Other Space".into(),
            at_unix_nanos: NOW + 5,
        },
    )))
    .expect_err("a rename naming another space's entity is refused");
    assert!(
        format!("{refusal}").contains("entity"),
        "the caller is told the entity is not there, got: {refusal}",
    );

    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::EntityRename)
            .count(),
        2,
        "both renames are durable before the apply rules on them",
    );

    let (replayed, _) = replay_into_fresh_store(dir.path(), appended);
    let rtxn = replayed.read_txn().unwrap();
    let defended_row = brain_metadata::entity::ops::entity_get(
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        defended,
    )
    .unwrap()
    .expect("the other space's row replayed under its own owner");
    assert_eq!(
        defended_row.canonical_name.as_deref(),
        Some("Owned By Tenant A"),
        "replay must not rename a row the record's tenant does not own",
    );
    assert!(
        !defended_row
            .aliases
            .iter()
            .any(|a| a == "Renamed By Other Space"),
        "and must not plant the refused name in the alias trail",
    );
    // CHANGED ASSERTION. This required the owner's rename to have moved the
    // RENDERED canonical name. It does not: a read renders an entity by its
    // EARLIEST surviving live mention and every later spelling is an alias,
    // so a rename moves the resolver's identity TAG — what resolves to the
    // entity — and leaves the rendered name where the first mention put it.
    // What replay owes the owner's rename is therefore the tag, which is
    // asserted by resolving the new spelling.
    let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
    let owner_row = brain_metadata::entity::ops::entity_get(&rtxn, &keys, renamed)
        .unwrap()
        .expect("the owner's row replayed");
    assert_eq!(
        owner_row.canonical_name.as_deref(),
        Some("Renamed By Owner"),
        "a read renders the earliest surviving mention, which a rename does not displace",
    );
    assert!(
        owner_row.aliases.iter().any(|a| a == "Renamed Again"),
        "the renamed spelling must still be recorded: {:?}",
        owner_row.aliases,
    );
    let resolved = brain_metadata::entity_resolve_scored(
        &rtxn,
        &keys,
        brain_metadata::RowScope::from_bytes(OWNER_NAMESPACE, SPACE),
        "Renamed Again",
        5,
    )
    .expect("resolve the renamed spelling");
    assert!(
        resolved.iter().any(|(id, _)| *id == renamed),
        "the owner's own rename still applies on replay: the new spelling must resolve \
         to the renamed entity, got {resolved:?}",
    );
}

/// An entity merge issued by another NAMESPACE, naming two of the owner's
/// entities. The owner's own merge still folds its pair.
#[test]
fn an_entity_merge_from_another_namespace_leaves_both_rows_independent_after_replay() {
    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db.clone(), dir.path());

    let (survivor, defended) = two_owned_entities(&writer, ["Survivor Row", "Defended Row"]);
    let (own_survivor, own_merged) =
        two_owned_entities(&writer, ["Owner Survivor", "Owner Merged"]);

    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        merge_phase(own_merged, own_survivor, MergeActor::Space(SPACE)),
    )))
    .expect("the owner may merge its own pair");

    let refusal = futures_lite::future::block_on(writer.submit(write_as(
        OTHER_NAMESPACE,
        SPACE,
        merge_phase(defended, survivor, MergeActor::Space(OTHER_SPACE)),
    )))
    .expect_err("a merge naming another namespace's entities is refused");
    assert!(
        format!("{refusal}").contains("entity"),
        "the caller is told the entity is not there, got: {refusal}",
    );

    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::EntityMerge)
            .count(),
        2,
        "both merges are durable before the apply rules on them",
    );

    let (replayed, _) = replay_into_fresh_store(dir.path(), appended);
    let rtxn = replayed.read_txn().unwrap();
    let defended_row = brain_metadata::entity::ops::entity_get(
        &rtxn,
        &brain_metadata::tables::entity_mention::fixture_entity_keys(),
        defended,
    )
    .unwrap()
    .expect("the other tenant's row replayed under its own owner");
    assert_eq!(
        defended_row.merged_into, None,
        "replay must not fold a row the record's tenant does not own",
    );
    assert_eq!(
        defended_row.flags & entity_flags::TOMBSTONED,
        0,
        "and must not retire it as the merge's source",
    );
    assert_eq!(
        brain_metadata::entity::ops::entity_get(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            own_merged
        )
        .unwrap()
        .expect("the owner's row replayed")
        .merged_into,
        Some(own_survivor),
        "the owner's own merge still applies on replay",
    );
}

/// An entity unmerge issued by another NAMESPACE, naming an entity the owner
/// legitimately merged. The owner's own unmerge still reverses its merge.
#[test]
fn an_entity_unmerge_from_another_namespace_leaves_the_merge_standing_after_replay() {
    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db.clone(), dir.path());

    let (survivor, defended) = two_owned_entities(&writer, ["Survivor Row", "Defended Row"]);
    let (own_survivor, own_merged) =
        two_owned_entities(&writer, ["Owner Survivor", "Owner Merged"]);

    for (source, target) in [(defended, survivor), (own_merged, own_survivor)] {
        futures_lite::future::block_on(writer.submit(write_as(
            OWNER_NAMESPACE,
            SPACE,
            merge_phase(source, target, MergeActor::Space(SPACE)),
        )))
        .expect("the owner's merges are legitimate");
    }

    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        Phase::UnmergeEntities {
            merged: own_merged,
            actor: MergeActor::Space(SPACE),
            at_unix_nanos: NOW + 200,
        },
    )))
    .expect("the owner may reverse its own merge");

    let refusal = futures_lite::future::block_on(writer.submit(write_as(
        OTHER_NAMESPACE,
        SPACE,
        Phase::UnmergeEntities {
            merged: defended,
            actor: MergeActor::Space(OTHER_SPACE),
            at_unix_nanos: NOW + 200,
        },
    )))
    .expect_err("an unmerge naming another namespace's entity is refused");
    assert!(
        format!("{refusal}").contains("entity"),
        "the caller is told the entity is not there, got: {refusal}",
    );

    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::EntityUnmerge)
            .count(),
        2,
        "both unmerges are durable before the apply rules on them",
    );

    let (replayed, _) = replay_into_fresh_store(dir.path(), appended);
    let rtxn = replayed.read_txn().unwrap();
    assert_eq!(
        brain_metadata::entity::ops::entity_get(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            defended
        )
        .unwrap()
        .expect("the other tenant's row replayed under its own owner")
        .merged_into,
        Some(survivor),
        "replay must not reverse a merge the record's tenant does not own",
    );
    assert_eq!(
        brain_metadata::entity::ops::entity_get(
            &rtxn,
            &brain_metadata::tables::entity_mention::fixture_entity_keys(),
            own_merged
        )
        .unwrap()
        .expect("the owner's row replayed")
        .merged_into,
        None,
        "the owner's own unmerge still applies on replay",
    );
}

/// Statement supersession carries the replacement row's own scope, and
/// `statement_supersede` refuses a caller that does not own the row it
/// replaces. Replay therefore walls a cross-tenant supersede without a
/// replay-time check of its own — and this pins that, because the wall is
/// the mutator's and nothing in the recovery path would notice its loss.
/// An unmerge records review's verdict that the unmerged entity is not its
/// survivor in the same apply, so replaying the journal into a fresh store
/// rebuilds the verdict with the unmerge.
#[test]
fn an_unmerge_verdict_is_rebuilt_by_replay() {
    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db.clone(), dir.path());
    let pairs = [
        ["Ines Okoro", "I. Okoro"],
        ["Kestrel Pump 4", "Pump 4"],
        ["Halden Ruiz LLP", "Halden Ruiz"],
    ]
    .map(|names| two_owned_entities(&writer, names));
    for &(survivor, merged) in &pairs {
        futures_lite::future::block_on(writer.submit(write_as(
            OWNER_NAMESPACE,
            SPACE,
            merge_phase(merged, survivor, MergeActor::Space(SPACE)),
        )))
        .expect("the owner's merge is accepted");
        futures_lite::future::block_on(writer.submit(write_as(
            OWNER_NAMESPACE,
            SPACE,
            Phase::UnmergeEntities {
                merged,
                actor: MergeActor::Space(SPACE),
                at_unix_nanos: NOW + 200,
            },
        )))
        .expect("the owner's unmerge is accepted");
    }

    let (replayed, _) = replay_into_fresh_store(dir.path(), sink.appended());
    let owner = RowScope::from_bytes(OWNER_NAMESPACE, SPACE);
    let wtxn = replayed.write_txn().unwrap();
    for &(survivor, merged) in &pairs {
        assert!(
            brain_metadata::entity::distinct::judged_distinct(&wtxn, owner, merged, survivor)
                .unwrap(),
            "the replayed unmerge keeps review's verdict",
        );
        assert!(
            brain_metadata::entity::distinct::judged_distinct(&wtxn, owner, survivor, merged)
                .unwrap(),
            "either way",
        );
    }
    wtxn.abort().unwrap();
}

#[test]
fn a_statement_supersede_from_another_namespace_leaves_the_row_current_after_replay() {
    use brain_metadata::tables::statement::OpenStatementRows;

    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db.clone(), dir.path());

    let subject = EntityId::new();
    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        upsert_entity_phase(subject, "Statement Subject"),
    )))
    .expect("the owner's subject create is accepted");

    let defended = brain_core::StatementId::new();
    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        Phase::UpsertStatement {
            id: defended,
            kind: brain_core::StatementKind::Fact,
            session: SessionId::NONE,
            subject: brain_core::SubjectRef::Entity(subject),
            predicate: brain_core::PredicateId::from(0),
            object: brain_core::StatementObject::Value(brain_core::StatementValue::Text(
                "blue".into(),
            )),
            polarity: brain_core::Polarity::Affirmed,
            tier: brain_core::TrustTier::Asserted,
            writer: brain_core::WriterChannel::first_party(1),
            asserted_by: None,
            confidence: 0.9,
            evidence: brain_ops::EvidenceRefPhase::Inline(vec![]),
            valid_from_unix_nanos: None,
            valid_to_unix_nanos: None,
            extractor: ExtractorId::from(0),
            extracted_at_unix_nanos: NOW,
            schema_version: 1,
            predicate_intern_hint: Some(("app".into(), "likes".into())),
        },
    )))
    .expect("the owner's statement create is accepted");

    // The replacement is cloned off the committed row so kind, subject and
    // predicate match — `statement_supersede` refuses a mismatch on any of
    // the three, which would refuse this record for the wrong reason.
    let mut replacement = {
        // The owner namespace's own store, which is where the create landed:
        // `db` is the shard store and holds the registry, not the rows.
        let owner_store = writer
            .store_for_tests(brain_core::NamespaceId::from(OWNER_NAMESPACE))
            .unwrap();
        let rtxn = owner_store.read_txn().unwrap();
        brain_metadata::statement::statement_get(&rtxn, defended)
            .unwrap()
            .expect("the owner's statement row")
    };
    let new_id = brain_core::StatementId::new();
    replacement.id = new_id;
    replacement.object =
        brain_core::StatementObject::Value(brain_core::StatementValue::Text("hijacked".into()));

    let refusal = futures_lite::future::block_on(writer.submit(write_as(
        OTHER_NAMESPACE,
        SPACE,
        Phase::Supersede {
            target: brain_ops::SupersedeTarget::Statement(defended),
            replacement: brain_ops::SupersedeReplacement::Statement(Box::new(replacement)),
            subject: Some(brain_metadata::tables::entity_mention::FIXTURE_SUBJECT),
            at_unix_nanos: NOW + 5,
        },
    )))
    .expect_err("a supersede naming another namespace's statement is refused");
    assert!(
        format!("{refusal}").contains("statement"),
        "the caller is told the statement is not there, got: {refusal}",
    );

    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::StatementSupersede)
            .count(),
        1,
        "the record is durable before the apply rules on it",
    );

    let (replayed, _) = replay_into_fresh_store(dir.path(), appended);
    let rtxn = replayed.read_txn().unwrap();
    let table = rtxn.open_statement_rows().unwrap();
    let defended_row = table
        .get(&defended.to_bytes())
        .unwrap()
        .map(|g| g.value())
        .expect("the other tenant's row replayed under its own owner");
    assert!(
        defended_row.is_current(),
        "replay must not retire a row the record's tenant does not own",
    );
    assert_eq!(
        defended_row.superseded_by_bytes, None,
        "and must not chain it to the intruder's replacement",
    );
    assert!(
        table.get(&new_id.to_bytes()).unwrap().is_none(),
        "the intruder's replacement must not be written into the owner's scope",
    );
}

// ---------------------------------------------------------------------------
// The tenant wall on memory and edge replay.
//
// A memory is named by an enumerable packed u128, and an edge by a pair of
// them. A grouped FORGET must match the records generation. A LINK
// can only join endpoints in its own scope.
// ---------------------------------------------------------------------------

fn upsert_memory_phase(id: brain_core::MemoryId) -> Phase {
    Phase::UpsertMemory {
        source_context: None,
        id,
        text: format!("memory-{}", id.slot()),
        vector: Some(Box::new([0.0f32; brain_core::VECTOR_DIM])),
        kind: brain_core::MemoryKind::Episodic,
        salience: brain_core::Salience::default(),
        session_id: SessionId::NONE,
        ingested_at: NOW,
        arena_slot: id.slot(),
        embedding_model_fp: [0u8; 16],
        content_hash: None,
        deduplicate: false,
        subject: None,
        tier: brain_core::TrustTier::Observed,
    }
}

fn memory_is_active(db: &MetadataDb, id: brain_core::MemoryId) -> bool {
    use brain_metadata::tables::memory::{flags, MEMORIES_TABLE};
    let rtxn = db.read_txn().unwrap();
    rtxn.open_table(MEMORIES_TABLE)
        .unwrap()
        .get(&id.to_be_bytes())
        .unwrap()
        .expect("the row is still in the store")
        .value()
        .flags
        & flags::ACTIVE
        != 0
}

/// A grouped forget presented to another space's records owner is refused.
/// Replay still commits the owner's own forget.
#[test]
fn a_memory_forget_from_another_space_leaves_the_owners_row_active_after_replay() {
    let dir = tempfile::tempdir().unwrap();
    let replay = GroupedRecords::open(dir.path());
    let scope = RowScope::from_bytes(OWNER_NAMESPACE, SPACE);
    let retired = MemoryId::pack(OWNER_NAMESPACE, 1, 0);
    let defended = MemoryId::pack(OWNER_NAMESPACE, 2, 0);
    let seed = replay.db.write_txn().unwrap();
    for id in [retired, defended] {
        brain_metadata::test_support::write_memory(&seed, scope, id).unwrap();
    }
    seed.commit().unwrap();

    let identity = replay.owner.identity();
    let sibling = brain_storage::SpaceIdentity::new(
        identity.namespace(),
        SpaceId::from(OTHER_SPACE),
        uuid::Uuid::new_v4(),
    )
    .unwrap();
    let foreign = forget_group(sibling, defended, ForgetMode::Hard);
    assert!(matches!(
        replay.apply(Lsn(2), &foreign),
        Err(MetadataSinkError::ScopeMismatch(_))
    ));
    assert!(memory_is_active(&replay.db, defended));

    let sink = RecordingWalSink::new();
    futures_lite::future::block_on(async {
        sink.append(forget_group(identity, retired, ForgetMode::Soft).wal_record())
            .await
            .unwrap();
        sink.append(foreign.wal_record()).await.unwrap();
    });
    let records = sink.appended();
    assert_eq!(records.len(), 2);
    assert!(records
        .iter()
        .all(|record| record.kind == WalRecordKind::SpaceTransaction));
    assert!(matches!(
        replay_held(&replay.sinks(), &records),
        Err(RecoveryError::SinkError {
            lsn: 2,
            source: MetadataSinkError::ScopeMismatch(_)
        })
    ));
    assert!(memory_is_active(&replay.db, defended));
    assert!(!memory_is_active(&replay.db, retired));
}

/// A link issued by another space over the owner's memories forges no edge,
/// live or on replay. The owner's own link still joins its pair.
#[test]
fn a_link_from_another_space_forges_no_edge_after_replay() {
    use brain_metadata::tables::edge::EDGES_TABLE;
    use redb::ReadableTable;

    let dir = tempfile::tempdir().unwrap();
    let db: Arc<MetadataDb> = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db.clone(), dir.path());

    let a = brain_core::MemoryId::pack(0, 3, 0);
    let b = brain_core::MemoryId::pack(0, 4, 0);
    for id in [a, b] {
        futures_lite::future::block_on(writer.submit(write_as(
            OWNER_NAMESPACE,
            SPACE,
            upsert_memory_phase(id),
        )))
        .expect("the owner's encode is accepted");
    }

    // The two links differ in kind, so an edge the intruder's record created
    // would be a second row rather than an upsert over the owner's.
    let link = |from, to, kind| Phase::Link {
        from: brain_core::NodeRef::Memory(from),
        to: brain_core::NodeRef::Memory(to),
        kind: brain_core::EdgeKindRef::Builtin(kind),
        weight: 1.0,
        origin: 0,
        derived_by: 0,
        disambiguator: [0u8; 16],
        created_at_unix_nanos: NOW + 3,
    };

    // LINK is lenient about an endpoint it cannot reach: the intruder's write
    // is acknowledged and creates nothing, so the state is the assertion.
    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        OTHER_SPACE,
        link(a, b, brain_core::EdgeKind::References),
    )))
    .expect("a link naming another space's memories is acknowledged and creates nothing");
    {
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            rtxn.open_table(EDGES_TABLE)
                .unwrap()
                .iter()
                .unwrap()
                .count(),
            0,
            "the refused link forged no live edge",
        );
    }

    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        link(a, b, brain_core::EdgeKind::Caused),
    )))
    .expect("the owner may join its own pair");

    let appended: Vec<WalRecord> = sink.appended();
    assert_eq!(
        appended
            .iter()
            .filter(|r| r.kind == WalRecordKind::Link)
            .count(),
        2,
        "both links are durable before the apply rules on them",
    );

    let (replayed, _) = replay_into_fresh_store(dir.path(), appended);
    let rtxn = replayed.read_txn().unwrap();
    assert_eq!(
        rtxn.open_table(EDGES_TABLE)
            .unwrap()
            .iter()
            .unwrap()
            .count(),
        1,
        "replay forges no edge for the record whose tenant owns neither endpoint",
    );
}

fn link_envelope(sibling: MemoryId, from: MemoryId, to: MemoryId, weight: f32) -> Write {
    Write::from_phases(
        WriteId::new(),
        SpaceId::from(SPACE),
        vec![
            upsert_memory_phase(sibling),
            Phase::Link {
                from: NodeRef::Memory(from),
                to: NodeRef::Memory(to),
                kind: EdgeKindRef::Builtin(EdgeKind::Caused),
                weight,
                origin: 0,
                derived_by: 0,
                disambiguator: [0; 16],
                created_at_unix_nanos: NOW,
            },
        ],
    )
    .with_namespace(NamespaceId::from(OWNER_NAMESPACE))
}

fn assert_link_envelope_rows(
    db: &MetadataDb,
    sibling: MemoryId,
    from: MemoryId,
    to: MemoryId,
    sibling_present: bool,
    edge_present: bool,
) {
    use brain_metadata::tables::edge::{EdgeKey, EDGES_REVERSE_TABLE, EDGES_TABLE};
    use brain_metadata::tables::memory::MEMORIES_TABLE;

    let rtxn = db.read_txn().unwrap();
    let memories = rtxn.open_table(MEMORIES_TABLE).unwrap();
    assert_eq!(
        memories.get(&sibling.to_be_bytes()).unwrap().is_some(),
        sibling_present
    );
    let key = EdgeKey {
        from: NodeRef::Memory(from),
        to: NodeRef::Memory(to),
        kind: EdgeKindRef::Builtin(EdgeKind::Caused),
        disambiguator: [0; 16],
    };
    let edges = rtxn.open_table(EDGES_TABLE).unwrap();
    assert_eq!(
        edges.get(key.encode().as_slice()).unwrap().is_some(),
        edge_present
    );
    let reverse_key = EdgeKey {
        from: key.to,
        to: key.from,
        ..key
    };
    let reverse = rtxn.open_table(EDGES_REVERSE_TABLE).unwrap();
    assert_eq!(
        reverse
            .get(reverse_key.encode().as_slice())
            .unwrap()
            .is_some(),
        edge_present
    );
}

/// One ENCODE + LINK group whose LINK names a forgotten endpoint commits its
/// sibling ENCODE and the sibling's edge, live and on replay, and exposes no
/// edge to the forgotten memory.
#[test]
fn link_envelope_with_forgotten_endpoint_keeps_its_sibling_on_apply_and_replay() {
    use brain_metadata::tables::edge::MemoryLinkDirection::{Incoming, Outgoing};

    let dir = tempfile::tempdir().unwrap();
    let live = GroupedRecords::open(&dir.path().join("live"));
    let replay = GroupedRecords::open(&dir.path().join("replay"));
    let source = MemoryId::pack(OWNER_NAMESPACE, 1, 0);
    let target = MemoryId::pack(OWNER_NAMESPACE, 2, 0);
    let sibling = MemoryId::pack(OWNER_NAMESPACE, 3, 1);
    let history = |records: &GroupedRecords| {
        let identity = records.owner.identity();
        records.seed(&[source, target]);
        vec![
            forget_group(identity, target, ForgetMode::Soft),
            transaction_group(
                identity,
                NOW + 30,
                vec![
                    encode_member(&records.db, identity, sibling, NOW + 30),
                    link_member(identity, source, target, NOW + 30),
                    link_member(identity, source, sibling, NOW + 30),
                ],
            ),
        ]
    };
    let assert_rows = |records: &GroupedRecords| {
        assert!(!memory_is_active(&records.db, target));
        assert!(memory_is_active(&records.db, sibling));
        assert_eq!(
            records.visible_peers(source, Outgoing),
            vec![sibling],
            "the group joins its sibling and exposes no edge to the forgotten memory",
        );
        assert!(records.visible_peers(target, Incoming).is_empty());
    };

    for (lsn, group) in (1..).zip(history(&live)) {
        live.apply(Lsn(lsn), &group).unwrap();
    }
    assert_rows(&live);

    let records = journal(&history(&replay));
    assert_eq!(replay_held(&replay.sinks(), &records).unwrap(), 2);
    assert_rows(&replay);
}

#[test]
fn link_envelope_with_invalid_weight_leaves_no_wal_records_or_rows() {
    let dir = tempfile::tempdir().unwrap();
    let db = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db, dir.path());
    let source = MemoryId::pack(0, 1, 0);
    let sibling = MemoryId::pack(0, 2, 0);
    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        upsert_memory_phase(source),
    )))
    .unwrap();
    let before = sink.appended();

    let refusal =
        futures_lite::future::block_on(writer.submit(link_envelope(sibling, source, sibling, 1.5)))
            .unwrap_err();
    assert!(matches!(
        refusal,
        WriterError::InvalidRequest(detail) if detail.starts_with("LINK weight ")
    ));
    let appended = sink.appended();
    assert_eq!(appended, before);
    let live = writer
        .store_for_tests(NamespaceId::from(OWNER_NAMESPACE))
        .unwrap();
    assert_link_envelope_rows(&live, sibling, source, sibling, false, false);

    let (replayed, _) = replay_into_fresh_store(dir.path(), appended);
    assert!(memory_is_active(&replayed, source));
    assert_link_envelope_rows(&replayed, sibling, source, sibling, false, false);
}

#[test]
fn valid_link_envelope_applies_every_phase_live_and_from_wal() {
    let dir = tempfile::tempdir().unwrap();
    let db = Arc::new(brain_metadata::test_support::open_fixture_store(
        dir.path().join("live.redb"),
        brain_metadata::test_support::FIXTURE_TYPE_NAMESPACE,
    ));
    let (writer, sink) = fresh_writer(db, dir.path());
    let source = MemoryId::pack(0, 1, 0);
    let sibling = MemoryId::pack(0, 2, 0);
    futures_lite::future::block_on(writer.submit(write_as(
        OWNER_NAMESPACE,
        SPACE,
        upsert_memory_phase(source),
    )))
    .unwrap();
    let before = sink.appended().len();

    let ack =
        futures_lite::future::block_on(writer.submit(link_envelope(sibling, source, sibling, 1.0)))
            .unwrap();
    assert!(matches!(
        ack.phase_acks.as_slice(),
        [PhaseAck::UpsertedMemory(id), PhaseAck::Linked] if *id == sibling
    ));
    let live = writer
        .store_for_tests(NamespaceId::from(OWNER_NAMESPACE))
        .unwrap();
    assert_link_envelope_rows(&live, sibling, source, sibling, true, true);

    let appended = sink.appended();
    assert_eq!(
        appended[before..]
            .iter()
            .map(|record| record.kind)
            .collect::<Vec<_>>(),
        [
            WalRecordKind::TxnBegin,
            WalRecordKind::Encode,
            WalRecordKind::Link,
            WalRecordKind::TxnCommit,
        ]
    );
    let (replayed, _) = replay_into_fresh_store(dir.path(), appended);
    assert_link_envelope_rows(&replayed, sibling, source, sibling, true, true);
}
