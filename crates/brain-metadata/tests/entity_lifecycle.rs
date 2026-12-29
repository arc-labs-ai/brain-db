//! The entity lifecycle, and the mention split it rests on.
//!
//! Every test here names the property it protects and asserts the
//! mechanism that delivers it, not a convenient consequence of it. The
//! properties are the ones the design turns on:
//!
//! - two subjects naming the same thing produce **one** entity, via the
//!   name tag;
//! - two spellings that normalise alike are one entity;
//! - an entity row carries no name and no subject;
//! - erasing the only contributor leaves the entity unnamed, then
//!   collected;
//! - erasing one of several contributors moves the displayed name to the
//!   earliest surviving mention;
//! - an entity whose mentions are all **archived** still has a name and
//!   is **not** collected — collection is on unrecoverability, never on
//!   residency;
//! - a surviving statement keeps a nameless row alive rather than
//!   dangling, and that statement does not become `Unsupported`.

use brain_metadata::RelationAttribution;
use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use brain_core::{
    Currency, EntityId, EntityType, EntityTypeId, EvidenceEntry, EvidenceRef, ExtractorId,
    MemoryId, NamespaceId, Polarity, PredicateId, RequestId, SessionId, SpaceId, Statement,
    StatementId, StatementKind, StatementObject, StatementValue, SubjectRef, TrustTier,
    WriterChannel,
};
use brain_metadata::entity::lifecycle::{
    entity_collect_orphaned, entity_erase_subject_phase1, entity_forget_grace_expire,
    entity_forget_memory, entity_forget_revert, try_collect, Collected,
};
use brain_metadata::entity::ops::{name_tag_of, MAX_ENTITY_MENTIONS};
use brain_metadata::recovery::phase_bodies::{
    encode_entity_create, encode_entity_rename, encode_entity_update, EntityCreateBody,
    EntityRenameBody, EntityUpdateBody, MentionBody,
};
use brain_metadata::tables::entity::EntityMetadata;
use brain_metadata::tables::entity_mention::{
    citations_for_mention_bounds, AttributeIntent, MentionCitationRow, MentionPayload,
    ENTITY_MENTION_CITATIONS_TABLE,
};
use brain_metadata::tables::memory::{memory_scope_index_put, MemoryMetadata, MEMORIES_TABLE};
use brain_metadata::{
    entity_get, entity_identity_get, entity_lookup_by_name_tag, entity_mention_record,
    entity_mentions, entity_put, entity_recoverable_name, entity_rename, entity_rendered_name,
    entity_resolve_or_create, statement_create, statement_get, EntityOpError, InMemoryEntityKeys,
    MentionWrite, MetadataDb, RowScope, SubjectId,
};
use brain_storage::arena::file::ArenaFile;
use brain_storage::recovery::{
    recover, MetadataSink, MetadataSinkError, RecoverySinks, SinkRouteError,
};
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::payload::{
    ForgetMode, ForgetPayload, ForgetReason, PhaseBodyRecord, RestorePayload,
    SpaceTransactionOperation, SpaceTransactionPayload, WalPayload,
};
use brain_storage::wal::record::{Lsn, WalRecord};
use brain_storage::wal::wal::Wal;
use redb::ReadableTable;
use smallvec::SmallVec;

const NOW: u64 = 1_700_000_000_000_000_000;
const SEC: u64 = 1_000_000_000;

fn scope() -> RowScope {
    RowScope::from_bytes(brain_core::NamespaceId::SYSTEM.raw(), [0xAB; 16])
}

/// Active memory rows in the test scope for every id not already stored:
/// the memories whose citations an entity's mention count admits.
fn seed_memories(db: &MetadataDb, memories: impl IntoIterator<Item = u128>) {
    let wtxn = db.write_txn().unwrap();
    {
        let mut table = wtxn.open_table(MEMORIES_TABLE).unwrap();
        for memory in memories {
            let id = MemoryId::from_raw(memory);
            if table.get(&id.to_be_bytes()).unwrap().is_some() {
                continue;
            }
            let row = MemoryMetadata::new_active(
                id,
                scope().namespace(),
                scope().space(),
                SessionId::NONE,
                0,
                0,
                None,
                TrustTier::Observed,
                brain_core::MemoryKind::Episodic,
                [0; 16],
                0.5,
                0,
                NOW,
            );
            table.insert(&id.to_be_bytes(), &row).unwrap();
        }
    }
    wtxn.commit().unwrap();
}

fn citation_rows(rtxn: &redb::ReadTransaction, entity_id: EntityId) -> Vec<MentionCitationRow> {
    let mut out = Vec::new();
    let citations = rtxn.open_table(ENTITY_MENTION_CITATIONS_TABLE).unwrap();
    for spelling in entity_mentions(rtxn, entity_id).unwrap() {
        let (lo, hi) = citations_for_mention_bounds(spelling.key());
        for entry in citations.range(lo..=hi).unwrap() {
            let (_, row) = entry.unwrap();
            out.push(row.value());
        }
    }
    out
}

/// A fresh store plus a key source holding `subjects`' data keys.
///
/// The tag key is a fixed test value, because a tag computed in one
/// transaction has to match one computed in the next. The production key
/// source is `KeystoreEntityKeys`, whose MAC key comes from the space
/// key; `entity_space_key.rs` is where the lifecycle's key guarantees
/// are asserted against it.
fn store(subjects: &[SubjectId]) -> (tempfile::TempDir, MetadataDb, Arc<InMemoryEntityKeys>) {
    let dir = tempfile::tempdir().unwrap();
    let mut keys = InMemoryEntityKeys::new(TAG_KEY);
    for s in subjects {
        keys.admit_subject(*s, test_dk(*s));
    }
    let keys = Arc::new(keys);
    let db = open_fixture_store(&dir.path().join("meta.redb"), keys.clone());
    (dir, db, keys)
}

fn open_fixture_store(path: &Path, keys: Arc<InMemoryEntityKeys>) -> MetadataDb {
    let db = MetadataDb::open(path).unwrap().with_entity_keys(keys);
    let txn = db.write_txn().unwrap();
    brain_metadata::test_support::fixture_entity_type(&txn, scope().namespace_id, "Person");
    txn.commit().unwrap();
    db
}

const TAG_KEY: [u8; 32] = [0x5A; 32];

/// A subject's test data key. Fixed per subject so a ring rebuilt after
/// a destruction still opens the mentions of the subjects it kept —
/// which is the whole point of an erasure reaching exactly one subject.
fn test_dk(subject: SubjectId) -> [u8; 32] {
    [subject.to_bytes()[0]; 32]
}

/// The same key source with one subject's data key destroyed — erasure
/// phase 1, as the entity layer observes it. Every other subject's key
/// is untouched, so their mentions still open.
///
/// The destruction is **recorded**, not merely absent. Phase 1 refuses a
/// key that is simply not there: a purged space and a keystore opened
/// behind its destruction log both look like that, and marking rows
/// erased on either would be a guarantee with no record behind it.
fn without_subject(keys: &Arc<InMemoryEntityKeys>, erased: SubjectId) -> Arc<InMemoryEntityKeys> {
    let mut next = InMemoryEntityKeys::new(TAG_KEY);
    for s in keys.subjects() {
        if s != erased {
            next.admit_subject(s, test_dk(s));
        }
    }
    next.destroy_subject(erased);
    Arc::new(next)
}

fn alice() -> SubjectId {
    SubjectId::from_bytes([1; 16])
}

fn bob() -> SubjectId {
    SubjectId::from_bytes([2; 16])
}

fn mention(subject: SubjectId, memory: u128, at: u64, spelling: &str) -> MentionWrite {
    MentionWrite::named(
        subject,
        SessionId::NONE,
        MemoryId::from_raw(memory),
        at,
        spelling,
    )
}

fn person() -> EntityTypeId {
    EntityType::PERSON_ID
}

#[test]
fn entity_get_returns_updated_attributes_and_the_original_name() {
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let create = MentionWrite {
        subject: Some(alice()),
        session: SessionId::NONE,
        memory_id: MemoryId::from_raw(0),
        recorded_at_unix_nanos: NOW,
        payload: MentionPayload::new("Priya Patel", AttributeIntent::Set(b"A".to_vec())),
    };
    let update = MentionWrite {
        recorded_at_unix_nanos: NOW + SEC,
        payload: MentionPayload::new("P. Patel", AttributeIntent::Set(b"B".to_vec())),
        ..create
    };
    let wtxn = db.write_txn().unwrap();
    entity_put(&wtxn, keys.as_ref(), scope(), id, person(), &create).unwrap();
    wtxn.commit().unwrap();

    let wtxn = db.write_txn().unwrap();
    entity_mention_record(&wtxn, keys.as_ref(), id, &update).unwrap();
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    let entity = entity_get(&rtxn, keys.as_ref(), id).unwrap().unwrap();
    assert_eq!(entity.canonical_name.as_deref(), Some("Priya Patel"));
    assert_eq!(entity.attributes.as_bytes(), b"B");
}

struct EntityReplayStore {
    db: Arc<MetadataDb>,
    owner: Option<(
        Arc<brain_metadata::PublishedSpaceRecords>,
        brain_metadata::SpacePlacement,
    )>,
}

impl EntityReplayStore {
    fn namespace(&self) -> NamespaceId {
        if self.owner.is_some() {
            history_scope().namespace()
        } else {
            NamespaceId::SYSTEM
        }
    }
}

impl MetadataSink for EntityReplayStore {
    fn durable_lsn(&self) -> u64 {
        MetadataSink::durable_lsn(self.db.as_ref())
    }

    fn apply(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        payload: &WalPayload,
    ) -> Result<(), MetadataSinkError> {
        self.db.apply(lsn, timestamp_ns, payload)
    }
}

impl RecoverySinks for EntityReplayStore {
    fn apply_space_transaction(
        &self,
        lsn: Lsn,
        group: &SpaceTransactionPayload,
    ) -> Result<(), MetadataSinkError> {
        let (pin, active) = self.owner.as_ref().ok_or_else(|| {
            MetadataSinkError::ScopeMismatch("fixture has no exact records owner".into())
        })?;
        pin.commit_space_transaction_without_keys(
            &self.db,
            history_scope().namespace(),
            *active,
            lsn,
            group,
        )?;
        Ok(())
    }

    fn durable_lsn(&self) -> u64 {
        MetadataSink::durable_lsn(self)
    }

    fn namespace_sink(
        &self,
        namespace: NamespaceId,
    ) -> Result<Arc<dyn MetadataSink>, SinkRouteError> {
        assert_eq!(namespace, self.namespace());
        Ok(self.shard_sink())
    }

    fn shard_sink(&self) -> Arc<dyn MetadataSink> {
        Arc::new(Self {
            db: self.db.clone(),
            owner: self.owner.clone(),
        })
    }

    fn phase_body_namespace(&self, _: &PhaseBodyRecord) -> Result<NamespaceId, SinkRouteError> {
        Ok(self.namespace())
    }
}

#[test]
fn empty_attribute_update_survives_rename_live_and_on_wal_replay() {
    let (dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let scope = scope();
    let at = |offset| NOW + offset * SEC;
    let mention_body = |offset, spelling: &str, attributes: &[u8]| MentionBody {
        subject: alice().to_bytes(),
        session_id: SessionId::NONE.raw(),
        memory_id: MemoryId::from_raw(0).to_be_bytes(),
        recorded_at_unix_nanos: at(offset),
        spelling: spelling.to_owned(),
        attributes_blob: attributes.to_vec(),
    };
    let create = mention_body(0, "Priya Patel", b"A");
    let update = mention_body(1, "P. Patel", b"");

    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope,
        id,
        person(),
        &create.to_mention(AttributeIntent::Set(b"A".to_vec())),
    )
    .unwrap();
    wtxn.commit().unwrap();

    let assert_attributes = |db: &MetadataDb, expected: &[u8]| {
        let rtxn = db.read_txn().unwrap();
        let entity = entity_get(&rtxn, keys.as_ref(), id).unwrap().unwrap();
        assert_eq!(entity.attributes.as_bytes(), expected);
    };
    assert_attributes(&db, b"A");

    let wtxn = db.write_txn().unwrap();
    entity_mention_record(
        &wtxn,
        keys.as_ref(),
        id,
        &update.to_mention(AttributeIntent::Set(Vec::new())),
    )
    .unwrap();
    wtxn.commit().unwrap();
    assert_attributes(&db, b"");

    let tag = name_tag_of(keys.as_ref(), person(), &create.spelling).unwrap();
    let mut phases = vec![
        (
            WalRecordKind::EntityCreate,
            encode_entity_create(&EntityCreateBody {
                row: EntityMetadata::new_identity(id, scope, person(), tag),
                mention: create,
            }),
        ),
        (
            WalRecordKind::EntityUpdate,
            encode_entity_update(&EntityUpdateBody {
                id: id.to_bytes(),
                namespace_id: scope.namespace_id,
                space_id: scope.space_id_bytes,
                mention: update,
            }),
        ),
    ];
    // Renaming to the first spelling must preserve the clear's precedence.
    // Renaming to the second spelling must carry the clear into its replacement row.
    for (offset, spelling) in [(2, "Priya Patel"), (3, "P. Patel")] {
        let rename = mention_body(offset, spelling, b"");
        let wtxn = db.write_txn().unwrap();
        entity_rename(
            &wtxn,
            keys.as_ref(),
            id,
            &rename.to_mention(AttributeIntent::Unchanged),
        )
        .unwrap();
        wtxn.commit().unwrap();
        assert_attributes(&db, b"");
        phases.push((
            WalRecordKind::EntityRename,
            encode_entity_rename(&EntityRenameBody {
                id: id.to_bytes(),
                namespace_id: scope.namespace_id,
                space_id: scope.space_id_bytes,
                mention: rename,
            }),
        ));
    }

    let recovered = replay_entity_update_phases(dir.path(), keys.clone(), phases);
    assert_attributes(&recovered, b"");
}

fn replay_entity_update_phases(
    dir: &std::path::Path,
    keys: Arc<InMemoryEntityKeys>,
    phases: Vec<(WalRecordKind, Vec<u8>)>,
) -> Arc<MetadataDb> {
    replay_entity_phases(
        dir,
        keys,
        phases
            .into_iter()
            .map(|(kind, body)| entity_phase(kind, body))
            .collect(),
    )
}

fn entity_phase(kind: WalRecordKind, body: Vec<u8>) -> WalPayload {
    WalPayload::PhaseBody(PhaseBodyRecord::new(
        kind,
        SpaceId::from(scope().space_id_bytes),
        body,
    ))
}

fn replay_entity_phases(
    dir: &std::path::Path,
    keys: Arc<InMemoryEntityKeys>,
    phases: Vec<WalPayload>,
) -> Arc<MetadataDb> {
    let store = EntityReplayStore {
        db: Arc::new(open_fixture_store(&dir.join("recovered.redb"), keys)),
        owner: None,
    };
    let records = phases
        .into_iter()
        .enumerate()
        .map(|(offset, payload)| {
            WalRecord::from_typed(Lsn(0), 0, NOW + offset as u64 * SEC, 0, &payload)
        })
        .collect();
    replay_entity_records(dir, store, records)
}

fn replay_entity_records(
    dir: &std::path::Path,
    recovered: EntityReplayStore,
    records: Vec<WalRecord>,
) -> Arc<MetadataDb> {
    const SHARD_UUID: [u8; 16] = [0xAB; 16];
    let expected = records.len() as u64;
    let wal_dir = dir.join("wal");
    let writer_dir = wal_dir.clone();
    glommio::LocalExecutorBuilder::default()
        .name("entity-lifecycle-test-wal")
        .spawn(move || async move {
            let wal = Wal::create(&writer_dir, SHARD_UUID).await.unwrap();
            for record in records {
                wal.append(record).await.unwrap();
            }
            wal.shutdown().await.unwrap();
        })
        .unwrap()
        .join()
        .unwrap();

    let mut arena = ArenaFile::open(dir.join("arena.bin"), SHARD_UUID, 64).unwrap();
    let (report, _) = recover(&mut arena, &wal_dir, SHARD_UUID, &recovered).unwrap();
    assert_eq!(report.records_replayed, expected);
    recovered.db
}

#[test]
fn repeated_subject_spelling_keeps_first_seen_order_and_latest_memory() {
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 1, NOW, "Priya Patel"),
    )
    .unwrap();
    for offset in 1..=300 {
        let update = mention(alice(), u128::from(offset + 1), NOW + offset, "PRIYA PATEL");
        entity_mention_record(&wtxn, keys.as_ref(), id, &update).unwrap();
    }
    let older = mention(alice(), 1, NOW, "Priya Patel");
    entity_mention_record(&wtxn, keys.as_ref(), id, &older).unwrap();
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    let rows = entity_mentions(&rtxn, id).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].first_seen_at(), NOW);
    let citations = citation_rows(&rtxn, id);
    assert_eq!(citations.len(), 301);
    assert!(citations
        .iter()
        .any(|citation| citation.memory_id() == MemoryId::from_raw(301)));
    assert_eq!(
        entity_rendered_name(&rtxn, keys.as_ref(), id)
            .unwrap()
            .unwrap()
            .canonical_name,
        "Priya Patel"
    );
    drop(rtxn);

    let wtxn = db.write_txn().unwrap();
    let old = entity_forget_memory(&wtxn, keys.as_ref(), scope(), MemoryId::from_raw(1)).unwrap();
    assert_eq!(old.archived_mentions, 1);
    let latest =
        entity_forget_memory(&wtxn, keys.as_ref(), scope(), MemoryId::from_raw(301)).unwrap();
    assert_eq!(latest.archived_mentions, 1);
    assert!(
        latest.unnamed.is_empty(),
        "older citations still name the entity"
    );
    wtxn.commit().unwrap();
}

#[test]
fn repeated_spelling_after_an_alias_keeps_canonical_name_live_and_on_wal_replay() {
    let (dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let scope = scope();
    let body = |memory, offset: u64, spelling: &str| MentionBody {
        subject: alice().to_bytes(),
        session_id: SessionId::NONE.raw(),
        memory_id: MemoryId::from_raw(memory).to_be_bytes(),
        recorded_at_unix_nanos: NOW + offset * SEC,
        spelling: spelling.to_owned(),
        attributes_blob: Vec::new(),
    };
    let create = body(1, 0, "Alice");
    let tag = name_tag_of(keys.as_ref(), person(), &create.spelling).unwrap();
    seed_memories(&db, 1..=3);
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope,
        id,
        person(),
        &create.to_mention(AttributeIntent::Set(Vec::new())),
    )
    .unwrap();
    wtxn.commit().unwrap();

    let mut phases = vec![(
        WalRecordKind::EntityCreate,
        encode_entity_create(&EntityCreateBody {
            row: EntityMetadata::new_identity(id, scope, person(), tag),
            mention: create,
        }),
    )];
    for update in [body(2, 1, "A."), body(3, 2, "ALICE")] {
        let wtxn = db.write_txn().unwrap();
        entity_mention_record(
            &wtxn,
            keys.as_ref(),
            id,
            &update.to_mention(AttributeIntent::Set(Vec::new())),
        )
        .unwrap();
        wtxn.commit().unwrap();
        phases.push((
            WalRecordKind::EntityUpdate,
            encode_entity_update(&EntityUpdateBody {
                id: id.to_bytes(),
                namespace_id: scope.namespace_id,
                space_id: scope.space_id_bytes,
                mention: update,
            }),
        ));
    }

    let assert_entity = |db: &MetadataDb| {
        let rtxn = db.read_txn().unwrap();
        let entity = entity_get(&rtxn, keys.as_ref(), id).unwrap().unwrap();
        assert_eq!(entity.canonical_name.as_deref(), Some("Alice"));
        assert_eq!(entity.aliases, ["A."]);
        assert_eq!(entity.created_at_unix_nanos, Some(NOW));
        assert_eq!(entity.updated_at_unix_nanos, Some(NOW + 2 * SEC));
        assert_eq!(entity.mention_count, 3, "one per citing memory");
        let rows = entity_mentions(&rtxn, id).unwrap();
        assert_eq!(rows.len(), 2);
        let citations = citation_rows(&rtxn, id);
        let memories: Vec<_> = citations.iter().map(|row| row.memory_id()).collect();
        assert_eq!(citations.len(), 3);
        assert!(memories.contains(&MemoryId::from_raw(1)));
        assert!(memories.contains(&MemoryId::from_raw(2)));
        assert!(memories.contains(&MemoryId::from_raw(3)));
    };
    assert_entity(&db);
    let recovered = replay_entity_update_phases(dir.path(), keys.clone(), phases);
    seed_memories(&recovered, 1..=3);
    assert_entity(&recovered);
}

#[test]
fn late_attribute_write_keeps_newer_mention_provenance() {
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let set = |memory, offset, attributes: &[u8]| MentionWrite {
        session: SessionId::from(memory as u64),
        payload: MentionPayload::new("aLiCe", AttributeIntent::Set(attributes.to_vec())),
        ..mention(alice(), memory, NOW + offset, "Alice")
    };
    let create = MentionWrite {
        payload: MentionPayload::new("Alice", AttributeIntent::Set(b"T1".to_vec())),
        ..mention(alice(), 1, NOW, "Alice")
    };
    let newest = MentionWrite {
        session: SessionId::from(3),
        ..mention(alice(), 3, NOW + 3, "ALICE")
    };
    let older = mention(alice(), 4, NOW + 2, "alice");
    let wtxn = db.write_txn().unwrap();
    entity_put(&wtxn, keys.as_ref(), scope(), id, person(), &create).unwrap();
    for write in [&newest, &set(2, 1, b"T2"), &older, &set(5, 0, b"stale")] {
        entity_mention_record(&wtxn, keys.as_ref(), id, write).unwrap();
    }
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    let entity = entity_get(&rtxn, keys.as_ref(), id).unwrap().unwrap();
    assert_eq!(entity.canonical_name.as_deref(), Some("Alice"));
    assert_eq!(entity.created_at_unix_nanos, Some(NOW));
    assert_eq!(entity.updated_at_unix_nanos, Some(NOW + 3));
    assert_eq!(entity.attributes.as_bytes(), b"T2");
    let rows = entity_mentions(&rtxn, id).unwrap();
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].first_seen_at(), NOW);
    let citations = citation_rows(&rtxn, id);
    assert!(citations.iter().any(|row| {
        row.memory_id() == MemoryId::from_raw(3) && row.session() == SessionId::from(3)
    }));
}

const RECORDS_CACHE: std::num::NonZeroUsize = std::num::NonZeroUsize::new(1024 * 1024).unwrap();

fn open_grouped_records(
    root: &std::path::Path,
    namespace: brain_core::NamespaceId,
    space: SpaceId,
    keys: Arc<InMemoryEntityKeys>,
) -> (
    MetadataDb,
    brain_metadata::PublishedSpaceRecords,
    brain_metadata::SpacePlacement,
) {
    use brain_crypto::{generate_kek, GenerationKeystore, KeyRing, LogSigner, MemoryReplica};
    use brain_metadata::{
        GenerationKeyState, GenerationRootKeys, PublishedSpaceRecords, SpacePlacements,
        SpaceProvisionOutcome, SpacePublicationContinuation, StagedSpaceRegistration,
    };
    use brain_storage::{NamespaceCatalog, SpaceGenerationPaths};
    use std::{num::NonZeroU64, sync::Arc};

    let catalog =
        NamespaceCatalog::reconcile(root, &[(namespace.raw(), "recovery".into())]).unwrap();
    let paths = catalog.lookup(namespace).unwrap();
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
        namespace,
        &mut custody,
        &ring,
        RECORDS_CACHE,
        limit,
    )
    .unwrap();
    let registration =
        StagedSpaceRegistration::new(paths.uuid(), space, [4; 16], 19, "recovery".into(), None)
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

    let pin = PublishedSpaceRecords::pin(&generation, active, snapshot).unwrap();
    let (db, pin) = pin.open_for_replay(RECORDS_CACHE).unwrap();
    let txn = db.write_txn().unwrap();
    brain_metadata::test_support::fixture_entity_type(&txn, scope().namespace_id, "Person");
    txn.commit().unwrap();
    (db.with_entity_keys(keys), pin, active)
}

fn history_scope() -> RowScope {
    RowScope::new(NamespaceId::from(1u32), scope().space())
}

fn history_memory(slot: u128) -> MemoryId {
    MemoryId::pack(
        history_scope().namespace_id,
        u64::try_from(slot).unwrap(),
        1,
    )
}

#[derive(Clone)]
enum MentionRecord {
    Entity(Box<WalPayload>),
    Forget(ForgetPayload, u64),
    Restore(RestorePayload, u64),
}

impl MentionRecord {
    fn group(
        &self,
        pin: &brain_metadata::PublishedSpaceRecords,
        position: u64,
    ) -> SpaceTransactionPayload {
        let (member, at) = match self {
            Self::Forget(payload, at) => (
                SpaceTransactionOperation::forget(*payload, [1; 32], *at).unwrap(),
                *at,
            ),
            Self::Restore(payload, at) => (
                SpaceTransactionOperation::restore(*payload, [2; 32], *at).unwrap(),
                *at,
            ),
            Self::Entity(_) => unreachable!("only lifecycle members have a grouped WAL record"),
        };
        SpaceTransactionPayload::new_group(
            pin.identity(),
            brain_core::TxnId(uuid::Uuid::from_u128(u128::from(position))),
            at,
            vec![member],
        )
        .unwrap()
    }

    fn into_record(self, pin: &brain_metadata::PublishedSpaceRecords, position: u64) -> WalRecord {
        if let Self::Entity(payload) = self {
            return WalRecord::from_typed(Lsn(0), 0, NOW + position * SEC, 0, &payload);
        }
        let group = self.group(pin, position);
        WalRecord {
            lsn: Lsn(0),
            kind: WalRecordKind::SpaceTransaction,
            flags: 0,
            timestamp_ns: group.committed_at_unix_nanos(),
            space_id_lo64: group.identity().space().0.as_u128() as u64,
            payload: group.encode_to_bytes(),
        }
    }
}

struct MentionHistory {
    dir: tempfile::TempDir,
    db: MetadataDb,
    keys: Arc<InMemoryEntityKeys>,
    id: EntityId,
    records: Vec<MentionRecord>,
    pin: brain_metadata::PublishedSpaceRecords,
    active: brain_metadata::SpacePlacement,
    memories: BTreeSet<MemoryId>,
}

impl MentionHistory {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let mut keys = InMemoryEntityKeys::new(TAG_KEY);
        keys.admit_subject(alice(), test_dk(alice()));
        let keys = Arc::new(keys);
        let (db, pin, active) = open_grouped_records(
            dir.path(),
            history_scope().namespace(),
            history_scope().space(),
            keys.clone(),
        );
        Self {
            dir,
            db,
            keys,
            id: EntityId::new(),
            records: Vec::new(),
            pin,
            active,
            memories: BTreeSet::new(),
        }
    }

    fn sight(&mut self, memory: u128, offset: u64, spelling: &str, attributes: &[u8]) {
        self.sightings(&[(memory, offset, spelling, attributes)]);
    }

    fn sightings(&mut self, sightings: &[(u128, u64, &str, &[u8])]) {
        let txn = self.db.write_txn().unwrap();
        for &(slot, ..) in sightings {
            let id = history_memory(slot);
            brain_metadata::test_support::write_memory(&txn, history_scope(), id).unwrap();
            self.memories.insert(id);
        }
        for &(memory, offset, spelling, attributes) in sightings {
            let mention = MentionBody {
                subject: alice().to_bytes(),
                session_id: SessionId::NONE.raw(),
                memory_id: history_memory(memory).to_be_bytes(),
                recorded_at_unix_nanos: NOW + offset,
                spelling: spelling.to_owned(),
                attributes_blob: attributes.to_vec(),
            };
            let record = if self.records.is_empty() {
                let tag = name_tag_of(self.keys.as_ref(), person(), spelling).unwrap();
                entity_put(
                    &txn,
                    self.keys.as_ref(),
                    history_scope(),
                    self.id,
                    person(),
                    &mention.to_mention(AttributeIntent::Unchanged),
                )
                .unwrap();
                entity_phase(
                    WalRecordKind::EntityCreate,
                    encode_entity_create(&EntityCreateBody {
                        row: EntityMetadata::new_identity(self.id, history_scope(), person(), tag),
                        mention,
                    }),
                )
            } else {
                entity_mention_record(
                    &txn,
                    self.keys.as_ref(),
                    self.id,
                    &mention.to_mention(AttributeIntent::Set(attributes.to_vec())),
                )
                .unwrap();
                entity_phase(
                    WalRecordKind::EntityUpdate,
                    encode_entity_update(&EntityUpdateBody {
                        id: self.id.to_bytes(),
                        namespace_id: history_scope().namespace_id,
                        space_id: history_scope().space_id_bytes,
                        mention,
                    }),
                )
            };
            self.records.push(MentionRecord::Entity(Box::new(record)));
        }
        txn.commit().unwrap();
    }

    fn archive_count(&self, memory: MemoryId) -> usize {
        let txn = self.db.read_txn().unwrap();
        citation_rows(&txn, self.id)
            .iter()
            .filter(|row| row.memory_id() == memory && row.is_archived())
            .count()
    }

    fn commit_lifecycle(&mut self, member: MentionRecord) {
        let position = self.records.len() as u64 + 1;
        let group = member.group(&self.pin, position);
        self.pin
            .commit_space_transaction_without_keys(
                &self.db,
                history_scope().namespace(),
                self.active,
                Lsn(position),
                &group,
            )
            .unwrap();
        self.records.push(member);
    }

    fn forget(&mut self, memory: u128, archived: usize) {
        let memory_id = history_memory(memory);
        let before = self.archive_count(memory_id);
        let at = NOW + (self.records.len() as u64 + 1) * SEC;
        let member = MentionRecord::Forget(
            ForgetPayload {
                memory_id,
                request_id: RequestId::new(),
                space_id: history_scope().space(),
                namespace_id: history_scope().namespace(),
                mode: ForgetMode::Soft,
                reason: ForgetReason::ClientRequest,
            },
            at,
        );
        self.commit_lifecycle(member);
        assert_eq!(self.archive_count(memory_id), before + archived);
    }

    fn restore(&mut self, memory: u128, restored: usize) {
        let memory_id = history_memory(memory);
        let before = self.archive_count(memory_id);
        let at = NOW + (self.records.len() as u64 + 1) * SEC;
        let member = MentionRecord::Restore(
            RestorePayload {
                memory_id,
                request_id: RequestId::new(),
                space_id: history_scope().space(),
                namespace_id: history_scope().namespace(),
            },
            at,
        );
        self.commit_lifecycle(member);
        assert_eq!(self.archive_count(memory_id) + restored, before);
    }

    fn assert_live_and_replayed(
        &self,
        expected: MentionView<'_>,
        rows: &[(u64, u128, u128, bool)],
    ) {
        self.assert_state(&self.db, &expected, rows);
        let replay_dir = tempfile::tempdir_in(self.dir.path()).unwrap();
        let (db, pin, active) = open_grouped_records(
            replay_dir.path(),
            history_scope().namespace(),
            history_scope().space(),
            self.keys.clone(),
        );
        let txn = db.write_txn().unwrap();
        for &id in &self.memories {
            brain_metadata::test_support::write_memory(&txn, history_scope(), id).unwrap();
        }
        txn.commit().unwrap();
        let records = self
            .records
            .iter()
            .cloned()
            .enumerate()
            .map(|(index, record)| record.into_record(&pin, index as u64 + 1))
            .collect();
        let store = EntityReplayStore {
            db: Arc::new(db),
            owner: Some((Arc::new(pin), active)),
        };
        let replayed = replay_entity_records(replay_dir.path(), store, records);
        self.assert_state(&replayed, &expected, rows);
    }

    fn assert_state(
        &self,
        db: &MetadataDb,
        expected: &MentionView<'_>,
        rows: &[(u64, u128, u128, bool)],
    ) {
        let txn = db.read_txn().unwrap();
        let entity = entity_get(&txn, self.keys.as_ref(), self.id)
            .unwrap()
            .unwrap();
        assert_eq!(entity.canonical_name.as_deref(), expected.canonical);
        assert_eq!(entity.aliases.as_slice(), expected.aliases);
        assert_eq!(
            entity.created_at_unix_nanos,
            expected.created.map(|at| NOW + at)
        );
        assert_eq!(
            entity.updated_at_unix_nanos,
            expected.updated.map(|at| NOW + at)
        );
        assert_eq!(entity.attributes.as_bytes(), expected.attributes);
        assert_eq!(
            entity.mention_count as usize,
            rows.iter()
                .filter(|row| !row.3)
                .map(|row| row.2)
                .collect::<BTreeSet<_>>()
                .len(),
            "one per memory with a live citation"
        );
        let spellings = entity_mentions(&txn, self.id).unwrap();
        let actual: Vec<_> = citation_rows(&txn, self.id)
            .into_iter()
            .map(|row| {
                let spelling = spellings
                    .iter()
                    .find(|spelling| spelling.key() == row.stable_key())
                    .expect("citation has its stable spelling row");
                (
                    spelling.first_seen_at() - NOW,
                    u128::from_be_bytes(spelling.sequence().to_key_bytes()),
                    u128::from(row.memory_id().slot()),
                    row.is_archived(),
                )
            })
            .collect();
        assert_eq!(actual.as_slice(), rows);
    }
}

#[derive(Default)]
struct MentionView<'a> {
    canonical: Option<&'a str>,
    aliases: &'a [&'a str],
    created: Option<u64>,
    updated: Option<u64>,
    attributes: &'a [u8],
}

#[test]
fn equal_first_seen_time_repeat_keeps_canonical_live_and_replayed() {
    let mut history = MentionHistory::new();
    history.sight(1, 0, "Alice", b"");
    history.sight(2, 0, "A.", b"");
    history.sight(3, 1, "ALICE", b"");
    history.assert_live_and_replayed(
        MentionView {
            canonical: Some("A."),
            aliases: &["Alice"],
            created: Some(0),
            updated: Some(1),
            attributes: b"",
        },
        &[(0, 0, 1, false), (0, 0, 3, false), (0, 1, 2, false)],
    );
}

#[test]
fn collision_citation_follows_newest_memory_live_and_replayed() {
    for forgotten in [1, 2] {
        let mut history = MentionHistory::new();
        history.sight(1, 0, "Alice", b"");
        history.sight(2, 0, "A.", b"");
        history.sight(2, 1, "ALICE", b"from-memory-2");
        if forgotten == 1 {
            history.forget(1, 1);
            history.assert_live_and_replayed(
                MentionView {
                    canonical: Some("A."),
                    aliases: &["Alice"],
                    created: Some(0),
                    updated: Some(1),
                    attributes: b"from-memory-2",
                },
                &[(0, 0, 1, true), (0, 0, 2, false), (0, 1, 2, false)],
            );
        } else {
            history.forget(2, 2);
            history.assert_live_and_replayed(
                MentionView {
                    canonical: Some("Alice"),
                    aliases: &[],
                    created: Some(0),
                    updated: Some(0),
                    attributes: b"",
                },
                &[(0, 0, 1, false), (0, 0, 2, true), (0, 1, 2, true)],
            );
        }
    }
}

#[test]
fn one_memory_two_spellings_same_instant_keeps_both_live_and_replayed() {
    let mut history = MentionHistory::new();
    history.sightings(&[(1, 0, "Alice", b""), (1, 0, "A.", b"")]);
    history.assert_live_and_replayed(
        MentionView {
            canonical: Some("A."),
            aliases: &["Alice"],
            created: Some(0),
            updated: Some(0),
            attributes: b"",
        },
        &[(0, 0, 1, false), (0, 1, 1, false)],
    );
    history.forget(1, 2);
    history.assert_live_and_replayed(MentionView::default(), &[(0, 0, 1, true), (0, 1, 1, true)]);
    history.sightings(&[(2, 1, "Al", b""), (2, 1, "ALICE", b"")]);
    history.assert_live_and_replayed(
        MentionView {
            canonical: Some("Alice"),
            aliases: &["Al"],
            created: Some(0),
            updated: Some(1),
            attributes: b"",
        },
        &[
            (0, 0, 1, true),
            (0, 0, 2, false),
            (0, 1, 1, true),
            (1, 2, 2, false),
        ],
    );
}

#[test]
fn archived_first_citation_resighted_by_live_memory_live_and_replayed() {
    let mut history = MentionHistory::new();
    history.sight(1, 2, "Alice", b"");
    history.forget(1, 1);
    history.sight(2, 1, "alice", b"");
    history.restore(1, 1);
    history.assert_live_and_replayed(
        MentionView {
            canonical: Some("Alice"),
            aliases: &[],
            created: Some(1),
            updated: Some(2),
            attributes: b"",
        },
        &[(2, 0, 1, false), (2, 0, 2, false)],
    );
    history.forget(2, 1);
    history.assert_live_and_replayed(
        MentionView {
            canonical: Some("Alice"),
            aliases: &[],
            created: Some(2),
            updated: Some(2),
            attributes: b"",
        },
        &[(2, 0, 1, false), (2, 0, 2, true)],
    );
}

#[test]
fn mention_cap_is_checked_against_each_write_transaction() {
    let (_dir, db, keys) = store(&[alice(), bob()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 1, NOW, "Priya Patel"),
    )
    .unwrap();
    for offset in 1..MAX_ENTITY_MENTIONS - 1 {
        let spelling = format!("alias {offset}");
        let update = mention(alice(), 1, NOW + offset as u64, &spelling);
        entity_mention_record(&wtxn, keys.as_ref(), id, &update).unwrap();
    }
    wtxn.commit().unwrap();

    let wtxn = db.write_txn().unwrap();
    let last = mention(bob(), 2, NOW + SEC, "Last alias");
    entity_mention_record(&wtxn, keys.as_ref(), id, &last).unwrap();
    wtxn.commit().unwrap();

    let wtxn = db.write_txn().unwrap();
    let overflow = mention(bob(), 3, NOW + 2 * SEC, "Overflow");
    assert!(matches!(
        entity_mention_record(&wtxn, keys.as_ref(), id, &overflow),
        Err(EntityOpError::MentionCap { entity, max })
            if entity == id && max == MAX_ENTITY_MENTIONS
    ));
    assert!(matches!(
        brain_metadata::entity_rename(&wtxn, keys.as_ref(), id, &overflow),
        Err(EntityOpError::MentionCap { entity, max })
            if entity == id && max == MAX_ENTITY_MENTIONS
    ));
    let replacement = mention(bob(), 4, NOW + 3 * SEC, "LAST ALIAS");
    entity_mention_record(&wtxn, keys.as_ref(), id, &replacement).unwrap();
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    let rows = entity_mentions(&rtxn, id).unwrap();
    assert_eq!(rows.len(), MAX_ENTITY_MENTIONS);
    let citations = citation_rows(&rtxn, id);
    assert!(citations
        .iter()
        .all(|row| row.memory_id() != MemoryId::from_raw(3)));
    assert!(citations
        .iter()
        .any(|row| row.memory_id() == MemoryId::from_raw(4)));
    let identity = entity_identity_get(&rtxn, id).unwrap().unwrap();
    assert_eq!(
        identity.name_tag,
        brain_metadata::name_tag_of(keys.as_ref(), person(), "Priya Patel").unwrap()
    );
}

#[test]
fn tombstoned_mutations_leave_mentions_and_resolver_indexes_untouched() {
    use brain_metadata::entity::ops::{
        entity_lookup_by_alias, entity_retype, entity_tombstone, EntityOpError,
    };
    use brain_metadata::entity::trigram::candidates_for_query;

    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    let original = mention(alice(), 1, NOW, "Priya Patel");
    entity_put(&wtxn, keys.as_ref(), scope(), id, person(), &original).unwrap();
    entity_tombstone(&wtxn, keys.as_ref(), id).unwrap();
    wtxn.commit().unwrap();

    let wtxn = db.write_txn().unwrap();
    let update = mention(alice(), 2, NOW + SEC, "Vorda Quartz");
    assert!(matches!(
        entity_mention_record(&wtxn, keys.as_ref(), id, &update),
        Err(EntityOpError::Tombstoned(retired)) if retired == id
    ));
    assert!(matches!(
        entity_retype(&wtxn, keys.as_ref(), id, person()),
        Err(EntityOpError::Tombstoned(retired)) if retired == id
    ));
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    assert_eq!(entity_mentions(&rtxn, id).unwrap().len(), 1);
    let aliases =
        entity_lookup_by_alias(&rtxn, keys.as_ref(), scope(), person(), "Vorda Quartz").unwrap();
    assert!(aliases.is_empty());
    assert!(
        candidates_for_query(&rtxn, scope(), person(), "vorda quartz")
            .unwrap()
            .is_empty()
    );
}

#[test]
fn renaming_a_merged_entity_leaves_its_identity_tag_unchanged() {
    use brain_metadata::entity::merge::{merge_entity, MergeActor};
    use brain_metadata::entity::ops::{entity_rename, EntityOpError};

    let (_dir, db, keys) = store(&[alice()]);
    let source = EntityId::new();
    let target = EntityId::new();
    let wtxn = db.statement_write_txn().unwrap();
    for (id, spelling) in [(source, "Priya Patel"), (target, "P. Patel")] {
        let original = mention(alice(), 1, NOW, spelling);
        entity_put(&wtxn, keys.as_ref(), scope(), id, person(), &original).unwrap();
    }
    merge_entity(
        &wtxn,
        target,
        source,
        0.95,
        "test merge".into(),
        MergeActor::Space(scope().space_id_bytes),
        brain_metadata::entity::merge::MergeAuthority::Reviewer,
        60,
        NOW + SEC,
    )
    .unwrap();
    wtxn.commit().unwrap();

    let wtxn = db.write_txn().unwrap();
    let rename = mention(alice(), 2, NOW + 2 * SEC, "Vorda Quartz");
    assert!(matches!(
        entity_rename(&wtxn, keys.as_ref(), source, &rename),
        Err(EntityOpError::Merged { id, into }) if id == source && into == target
    ));
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Vorda Quartz").unwrap(),
        None
    );
    assert_eq!(entity_mentions(&rtxn, source).unwrap().len(), 1);
    let row = entity_identity_get(&rtxn, source).unwrap().unwrap();
    assert_eq!(row.merged_into(), Some(target));
}

// ---------------------------------------------------------------------------
// §6b — the uniqueness constraint, over the tag.
// ---------------------------------------------------------------------------

#[test]
fn two_subjects_naming_the_same_entity_produce_one_entity_and_one_id() {
    // The mechanism is the name tag: both writes compute the same keyed
    // digest of (type, normalised name), so the second write finds the
    // first one's row through a single-valued index instead of minting a
    // duplicate. Asserted by resolving twice and comparing ids, AND by
    // checking the second write produced a second MENTION — one entity,
    // two contributors.
    let (_dir, db, keys) = store(&[alice(), bob()]);
    let first = EntityId::new();
    let second = EntityId::new();

    let wtxn = db.write_txn().unwrap();
    let a = entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope(),
        first,
        person(),
        &mention(alice(), 1, NOW, "Acme Corp"),
    )
    .unwrap();
    let b = entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope(),
        second,
        person(),
        &mention(bob(), 2, NOW + SEC, "Acme Corp"),
    )
    .unwrap();
    wtxn.commit().unwrap();

    assert_eq!(a, b, "one name, one entity");
    assert_eq!(a, first, "the first writer's id is the one that survives");

    let rtxn = db.read_txn().unwrap();
    assert!(
        entity_identity_get(&rtxn, second).unwrap().is_none(),
        "the second write minted no row"
    );
    let mentions = entity_mentions(&rtxn, a).unwrap();
    assert_eq!(mentions.len(), 2, "both subjects contributed a mention");
    let subjects: Vec<SubjectId> = mentions.iter().filter_map(|m| m.subject()).collect();
    assert!(subjects.contains(&alice()) && subjects.contains(&bob()));

    // The index that enforced it is keyed on the tag, and it points at
    // the one id.
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Acme Corp").unwrap(),
        Some(a)
    );
}

#[test]
fn a_direct_create_on_an_existing_tag_is_refused_rather_than_duplicated() {
    // `entity_resolve_or_create` folds; `entity_put` refuses. Both are
    // the same constraint — a canonical name is unique within (space,
    // entity type) — seen from the two sides a caller can take.
    let (_dir, db, keys) = store(&[alice(), bob()]);
    let first = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        first,
        person(),
        &mention(alice(), 1, NOW, "Acme Corp"),
    )
    .unwrap();
    let err = entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        EntityId::new(),
        person(),
        &mention(bob(), 2, NOW, "ACME   corp"),
    )
    .unwrap_err();
    assert!(
        matches!(
            err,
            brain_metadata::EntityOpError::DuplicateNameTag { existing, .. } if existing == first
        ),
        "the refusal names the entity that already holds the tag: {err}"
    );
}

#[test]
fn two_spellings_that_normalise_alike_are_one_entity() {
    // The constraint cannot distinguish them — the tag is computed over
    // the NORMALISED name — and no exact-match form of it is offered.
    // Both spellings are kept, on their own mentions.
    let (_dir, db, keys) = store(&[alice(), bob()]);
    seed_memories(&db, 1..=2);
    let first = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    let a = entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope(),
        first,
        person(),
        &mention(alice(), 1, NOW, "The Phoenix Project"),
    )
    .unwrap();
    let b = entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope(),
        EntityId::new(),
        person(),
        &mention(bob(), 2, NOW + SEC, "  tHE phoenix   project  "),
    )
    .unwrap();
    wtxn.commit().unwrap();
    assert_eq!(a, b);

    let rtxn = db.read_txn().unwrap();
    let rendered = entity_get(&rtxn, keys.as_ref(), a).unwrap().unwrap();
    assert_eq!(
        rendered.canonical_name.as_deref(),
        Some("The Phoenix Project"),
        "the earliest mention supplies the displayed name"
    );
    assert!(
        rendered.aliases.is_empty(),
        "the second spelling is not an ALIAS — it normalises to the same \
         name, which is the whole reason the two writes are one entity"
    );
    assert_eq!(
        entity_mentions(&rtxn, a).unwrap().len(),
        2,
        "but both spellings are still stored, each on its own mention"
    );
    assert_eq!(rendered.mention_count, 2);
}

#[test]
fn an_entity_row_contains_no_name_and_no_subject() {
    // Asserted over the row itself, not over a projection of it: the
    // identity row's fields are id, scope, type, tag, kb_ref, merge
    // redirect, embedding version and flags — and the serialized row
    // contains no spelling and no subject id.
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 1, NOW, "Priya Patel"),
    )
    .unwrap();
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    let row = entity_identity_get(&rtxn, id).unwrap().unwrap();
    let bytes = rkyv::to_bytes::<rkyv::rancor::Error>(&row).unwrap();
    assert!(
        !contains(&bytes, b"Priya"),
        "no spelling of the name is in the row"
    );
    assert!(
        !contains(&bytes, b"priya"),
        "not the normalised spelling either"
    );
    assert!(
        !contains(&bytes, &alice().to_bytes()),
        "no contributing subject is in the row"
    );
    // The name is readable, but only through the mention.
    assert_eq!(
        entity_rendered_name(&rtxn, keys.as_ref(), id)
            .unwrap()
            .unwrap()
            .canonical_name,
        "Priya Patel"
    );
}

fn contains(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

// ---------------------------------------------------------------------------
// §9 — erasure.
// ---------------------------------------------------------------------------

#[test]
fn erasing_the_only_contributor_leaves_the_entity_unnamed_then_collects_it() {
    // Two claims, in order. The key destruction alone already makes the
    // name unreadable — that is the guarantee, and it is observable
    // before any sweep touches a row. The sweep then marks the row
    // ORPHANED and destroys its tag, and phase 2 collects it because
    // nothing readable cites it.
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 1, NOW, "Priya Patel"),
    )
    .unwrap();
    wtxn.commit().unwrap();

    // Phase 1: the subject's data key is destroyed.
    let erased = without_subject(&keys, alice());
    {
        let rtxn = db.read_txn().unwrap();
        assert!(
            entity_rendered_name(&rtxn, erased.as_ref(), id)
                .unwrap()
                .is_none(),
            "the key destruction alone unnames the entity — no row was touched"
        );
        assert!(
            entity_identity_get(&rtxn, id).unwrap().is_some(),
            "and the row is still there, which is what makes it a key claim"
        );
        assert_eq!(
            entity_get(&rtxn, erased.as_ref(), id)
                .unwrap()
                .unwrap()
                .canonical_name,
            None,
            "a read returns the entity unnamed rather than failing"
        );
    }

    let wtxn = db.write_txn().unwrap();
    let report = entity_erase_subject_phase1(&wtxn, erased.as_ref(), scope(), alice()).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(report.orphaned, vec![id]);
    assert!(report.renamed.is_empty());
    assert_eq!(report.mentions_removed, 1);

    {
        let rtxn = db.read_txn().unwrap();
        let row = entity_identity_get(&rtxn, id).unwrap().unwrap();
        assert!(row.is_orphaned(), "the row says why it can never be named");
        assert!(
            !row.has_name_tag(),
            "and its tag is destroyed: a row that can never be named again has no use for one"
        );
        assert_eq!(
            entity_lookup_by_name_tag(&rtxn, erased.as_ref(), scope(), person(), "Priya Patel")
                .unwrap(),
            None,
            "the name no longer resolves to anything"
        );
    }

    // Phase 2: collected, because nothing readable cites it.
    let wtxn = db.write_txn().unwrap();
    let collected = entity_collect_orphaned(&wtxn, erased.as_ref(), scope()).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(collected.collected, vec![id]);
    assert!(collected.kept_unnamed.is_empty());

    let rtxn = db.read_txn().unwrap();
    assert!(
        entity_identity_get(&rtxn, id).unwrap().is_none(),
        "the id has stopped resolving"
    );
    assert!(entity_mentions(&rtxn, id).unwrap().is_empty());
}

#[test]
fn erasing_one_of_several_contributors_moves_the_name_to_the_earliest_survivor() {
    // The displayed name of an entity changes when the subject who first
    // named it is erased. That is the accepted cost of the name living
    // on a mention, and this is the test that holds it to it.
    let alice_first = SubjectId::from_bytes([1; 16]);
    let bob_second = SubjectId::from_bytes([2; 16]);
    let (_dir, db, keys) = store(&[alice_first, bob_second]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice_first, 1, NOW, "Acme Corporation"),
    )
    .unwrap();
    entity_resolve_or_create(
        &wtxn,
        keys.as_ref(),
        scope(),
        EntityId::new(),
        person(),
        &mention(bob_second, 2, NOW + SEC, "acme corporation"),
    )
    .unwrap();
    wtxn.commit().unwrap();

    {
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            entity_get(&rtxn, keys.as_ref(), id)
                .unwrap()
                .unwrap()
                .canonical_name
                .as_deref(),
            Some("Acme Corporation"),
            "before the erasure the first namer's spelling is the displayed one"
        );
    }

    let erased = without_subject(&keys, alice_first);
    let wtxn = db.write_txn().unwrap();
    let report = entity_erase_subject_phase1(&wtxn, erased.as_ref(), scope(), alice_first).unwrap();
    wtxn.commit().unwrap();

    assert_eq!(report.renamed, vec![id], "the entity survives, renamed");
    assert!(report.orphaned.is_empty());

    let rtxn = db.read_txn().unwrap();
    let row = entity_identity_get(&rtxn, id).unwrap().unwrap();
    assert!(!row.is_orphaned());
    assert_eq!(
        entity_get(&rtxn, erased.as_ref(), id)
            .unwrap()
            .unwrap()
            .canonical_name
            .as_deref(),
        Some("acme corporation"),
        "the earliest SURVIVING mention now supplies the name"
    );
    assert_eq!(
        entity_mentions(&rtxn, id).unwrap().len(),
        1,
        "and the erased subject's mention row is gone from the live store"
    );
}

// ---------------------------------------------------------------------------
// §9 — FORGET, and the two collection rules.
// ---------------------------------------------------------------------------

#[test]
fn an_entity_whose_mentions_are_all_archived_is_still_named_and_is_not_collected() {
    // Collection is on unrecoverability, never on residency. A FORGET
    // archives the mention; the ciphertext is still under a live key, so
    // the name is restorable and the row stays. A read, which sees live
    // mentions only, returns it unnamed in the meantime — the two are
    // different questions and this test asks both.
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 7, NOW, "Priya Patel"),
    )
    .unwrap();
    wtxn.commit().unwrap();

    let wtxn = db.write_txn().unwrap();
    let report =
        entity_forget_memory(&wtxn, keys.as_ref(), scope(), MemoryId::from_raw(7)).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(report.archived_mentions, 1);
    assert_eq!(report.unnamed, vec![id]);

    {
        let rtxn = db.read_txn().unwrap();
        assert!(
            entity_rendered_name(&rtxn, keys.as_ref(), id)
                .unwrap()
                .is_none(),
            "a read returns no name while every mention is archived"
        );
        assert_eq!(
            entity_recoverable_name(&rtxn, keys.as_ref(), id)
                .unwrap()
                .unwrap()
                .canonical_name,
            "Priya Patel",
            "but the name is still THERE, restorable, under a live key"
        );
        assert!(citation_rows(&rtxn, id)[0].is_archived());
    }

    // Collection must decline. This is the rule, asserted on the
    // predicate that implements it rather than on a side effect.
    let wtxn = db.write_txn().unwrap();
    assert_eq!(
        try_collect(&wtxn, keys.as_ref(), scope(), id).unwrap(),
        Collected::StillNamed,
        "an archived mention is a recoverable name, so the row is not collected"
    );
    wtxn.commit().unwrap();
    let rtxn = db.read_txn().unwrap();
    assert!(entity_identity_get(&rtxn, id).unwrap().is_some());
    drop(rtxn);

    // Reverting the forget inside the grace window restores the name.
    let wtxn = db.write_txn().unwrap();
    entity_forget_revert(&wtxn, scope(), MemoryId::from_raw(7)).unwrap();
    wtxn.commit().unwrap();
    let rtxn = db.read_txn().unwrap();
    assert_eq!(
        entity_rendered_name(&rtxn, keys.as_ref(), id)
            .unwrap()
            .unwrap()
            .canonical_name,
        "Priya Patel"
    );
}

#[test]
fn grace_expiry_range_deletes_the_archived_mentions_and_collects_the_row() {
    // The other half of the FORGET path: reversible means something
    // still exists to restore, so the archived rows are deleted at
    // expiry rather than at the forget — and only then is the row
    // collectable.
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 7, NOW, "Priya Patel"),
    )
    .unwrap();
    wtxn.commit().unwrap();

    let wtxn = db.write_txn().unwrap();
    entity_forget_memory(&wtxn, keys.as_ref(), scope(), MemoryId::from_raw(7)).unwrap();
    wtxn.commit().unwrap();

    let wtxn = db.write_txn().unwrap();
    let report =
        entity_forget_grace_expire(&wtxn, keys.as_ref(), scope(), MemoryId::from_raw(7)).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(report.deleted_mentions, 1);
    assert_eq!(report.collected, vec![id]);

    let rtxn = db.read_txn().unwrap();
    assert!(entity_identity_get(&rtxn, id).unwrap().is_none());
    assert_eq!(
        entity_lookup_by_name_tag(&rtxn, keys.as_ref(), scope(), person(), "Priya Patel").unwrap(),
        None,
        "the tag index row went with the row that held the tag"
    );
}

#[test]
fn grace_expiry_purges_an_archived_relation_and_its_attribution() {
    let (_dir, db, keys) = store(&[alice()]);
    let memory = MemoryId::from_raw(7);
    let wtxn = db.write_txn().unwrap();
    let from = EntityId::new();
    let to = EntityId::new();
    for (id, evidence, name) in [(from, 1, "Priya Patel"), (to, 2, "Ravi Shah")] {
        entity_put(
            &wtxn,
            keys.as_ref(),
            scope(),
            id,
            person(),
            &mention(alice(), evidence, NOW, name),
        )
        .unwrap();
    }
    let rel_type = brain_metadata::relation_type_intern(
        &wtxn,
        brain_metadata::DeclScope::base("test"),
        "knows",
        None,
        None,
        brain_core::Cardinality::ManyToMany,
        false,
        1,
        "",
        NOW,
    )
    .unwrap();
    let relation = edge(rel_type, from, to, memory);
    let id = brain_metadata::relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::NONE,
        &relation,
        NOW,
    )
    .unwrap();
    brain_metadata::relation_attribute_to_subject(&wtxn, scope(), id, alice()).unwrap();
    assert_eq!(
        brain_metadata::relations_asserted_by(&wtxn, scope(), alice()).unwrap(),
        vec![id]
    );
    wtxn.commit().unwrap();

    let wtxn = db.write_txn().unwrap();
    let report = entity_forget_memory(&wtxn, keys.as_ref(), scope(), memory).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(report.archived_relations, 1);

    let wtxn = db.write_txn().unwrap();
    let report = entity_forget_grace_expire(&wtxn, keys.as_ref(), scope(), memory).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(report.deleted_relations, 1);

    let rtxn = db.read_txn().unwrap();
    assert!(brain_metadata::relation_get(&rtxn, id).unwrap().is_none());
    assert!(
        brain_metadata::relations_asserted_by(&db.write_txn().unwrap(), scope(), alice())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn a_surviving_statement_keeps_a_nameless_row_alive_and_does_not_become_unsupported() {
    // A row is collected only when nothing readable cites it. A
    // statement whose subject is the entity keeps the row — unnamed —
    // rather than leaving a citation pointing at nothing. And the
    // statement itself stays CURRENT: its evidence is its own memory,
    // which is intact, so `Unsupported` would be the wrong state.
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let statement_id = StatementId::new();

    let wtxn = db.statement_write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 7, NOW, "Priya Patel"),
    )
    .unwrap();
    let predicate = brain_metadata::predicate_intern(
        &wtxn,
        brain_metadata::DeclScope::base("test"),
        "works_at",
        Some(StatementKind::Fact),
        0u8, // object: a typed value
        1,
        "",
        false,
        NOW,
    )
    .unwrap();
    statement_create(
        &wtxn,
        scope(),
        SessionId::NONE,
        &fact(&wtxn, statement_id, id, predicate, MemoryId::from_raw(7)),
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();

    // The only contributor is erased: the entity can never be named
    // again, so phase 1 orphans it — but the statement still cites it.
    let erased = without_subject(&keys, alice());
    let wtxn = db.write_txn().unwrap();
    let report = entity_erase_subject_phase1(&wtxn, erased.as_ref(), scope(), alice()).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(report.orphaned, vec![id]);

    let wtxn = db.write_txn().unwrap();
    assert_eq!(
        try_collect(&wtxn, erased.as_ref(), scope(), id).unwrap(),
        Collected::KeptUnnamed,
        "a readable citation keeps the row, unnamed, rather than dangling"
    );
    let collected = entity_collect_orphaned(&wtxn, erased.as_ref(), scope()).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(collected.kept_unnamed, vec![id]);
    assert!(collected.collected.is_empty());

    let rtxn = db.read_txn().unwrap();
    let rendered = entity_get(&rtxn, erased.as_ref(), id).unwrap().unwrap();
    assert_eq!(
        rendered.canonical_name, None,
        "the citation resolves, to an unnamed entity"
    );
    assert_eq!(
        rendered.created_at_unix_nanos, None,
        "an unnamed entity claims no creation time: the identity row records none"
    );

    // Beside it, an entity whose readable mention legitimately spells `""`.
    // It is named — with the empty string — and must not read as the
    // unnamed entity above, which is exactly what a `""` sentinel conflated.
    let (_empty_dir, empty_db, empty_keys) = store(&[alice()]);
    let empty_id = EntityId::new();
    let wtxn = empty_db.write_txn().unwrap();
    entity_put(
        &wtxn,
        empty_keys.as_ref(),
        scope(),
        empty_id,
        person(),
        &mention(alice(), 8, NOW, ""),
    )
    .unwrap();
    wtxn.commit().unwrap();
    let empty_rtxn = empty_db.read_txn().unwrap();
    let named_empty = entity_get(&empty_rtxn, empty_keys.as_ref(), empty_id)
        .unwrap()
        .unwrap();
    assert_eq!(
        named_empty.canonical_name.as_deref(),
        Some(""),
        "a mention spelling the empty string names the entity"
    );
    assert_ne!(
        named_empty.canonical_name, rendered.canonical_name,
        "an empty name and no name are different answers"
    );
    let s = statement_get(&rtxn, statement_id).unwrap().unwrap();
    assert_eq!(
        s.currency,
        Currency::Current,
        "the statement's evidence is its own memory; citing a nameless entity is not losing evidence"
    );
    assert!(!s.tombstoned);
}

/// **Readable** is the load-bearing word in "collected only when nothing
/// readable cites it". A retroactively voided claim is excluded from every
/// world-time read (§7a), so it is not something a read can hand back and the
/// citation it carries keeps nothing alive. Counting it would hold the
/// orphaned row — and with it §6b's name tag, a keyed digest no data-key
/// destruction reaches — indefinitely, while §9a read the cited row as
/// *completing* the scope and reported no miss (**I4**).
#[test]
fn an_entity_cited_only_by_a_voided_claim_is_collectable() {
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let statement_id = StatementId::new();

    let wtxn = db.statement_write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 7, NOW, "Priya Patel"),
    )
    .unwrap();
    let predicate = brain_metadata::predicate_intern(
        &wtxn,
        brain_metadata::DeclScope::base("test"),
        "works_at_voided",
        Some(StatementKind::Fact),
        0u8,
        1,
        "",
        false,
        NOW,
    )
    .unwrap();
    statement_create(
        &wtxn,
        scope(),
        SessionId::NONE,
        &fact(&wtxn, statement_id, id, predicate, MemoryId::from_raw(7)),
        NOW,
    )
    .unwrap();
    wtxn.commit().unwrap();

    let erased = without_subject(&keys, alice());
    let wtxn = db.write_txn().unwrap();
    entity_erase_subject_phase1(&wtxn, erased.as_ref(), scope(), alice()).unwrap();
    wtxn.commit().unwrap();

    // While the claim is readable the row is kept, unnamed.
    let wtxn = db.write_txn().unwrap();
    assert_eq!(
        try_collect(&wtxn, erased.as_ref(), scope(), id).unwrap(),
        Collected::KeptUnnamed,
        "a current claim is a readable citation"
    );
    wtxn.commit().unwrap();

    // Void the claim: it was never true, so no read reports it.
    let wtxn = db.statement_write_txn().unwrap();
    let outcome = brain_metadata::recovery::currency::void_statement(
        &wtxn,
        scope(),
        statement_id,
        None,
        &[],
        NOW + SEC,
    )
    .unwrap();
    wtxn.commit().unwrap();
    assert!(matches!(
        outcome,
        brain_metadata::recovery::currency::VoidOutcome::Voided { .. }
    ));
    {
        let rtxn = db.read_txn().unwrap();
        assert_eq!(
            statement_get(&rtxn, statement_id)
                .unwrap()
                .unwrap()
                .currency,
            Currency::Voided
        );
    }

    let wtxn = db.write_txn().unwrap();
    assert_eq!(
        try_collect(&wtxn, erased.as_ref(), scope(), id).unwrap(),
        Collected::Yes,
        "a voided claim is excluded from every read, so it cites nothing readable"
    );
    wtxn.commit().unwrap();

    let rtxn = db.read_txn().unwrap();
    assert!(
        entity_identity_get(&rtxn, id).unwrap().is_none(),
        "the row is gone and its id stops resolving"
    );
}

#[test]
fn a_collected_row_is_only_collected_once_nothing_cites_it() {
    // Same mechanism from the other side: remove the citation and the
    // row that was kept unnamed becomes collectable. Keeps the two
    // conditions — no recoverable name, no readable citation —
    // independently observable.
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 7, NOW, "Priya Patel"),
    )
    .unwrap();
    wtxn.commit().unwrap();

    let erased = without_subject(&keys, alice());
    let wtxn = db.write_txn().unwrap();
    entity_erase_subject_phase1(&wtxn, erased.as_ref(), scope(), alice()).unwrap();
    wtxn.commit().unwrap();

    let wtxn = db.write_txn().unwrap();
    assert_eq!(
        try_collect(&wtxn, erased.as_ref(), scope(), id).unwrap(),
        Collected::Yes
    );
    wtxn.commit().unwrap();
}

#[test]
fn the_erasure_sweep_refuses_to_run_while_the_subjects_key_is_live() {
    // A row must not be marked orphaned before the key destruction that
    // orphaned it. The sweep is bookkeeping that follows a guarantee; it
    // is not the guarantee, and it refuses to pretend otherwise.
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 1, NOW, "Priya Patel"),
    )
    .unwrap();
    wtxn.commit().unwrap();

    let wtxn = db.write_txn().unwrap();
    let err = entity_erase_subject_phase1(&wtxn, keys.as_ref(), scope(), alice()).unwrap_err();
    assert!(
        matches!(
            err,
            brain_metadata::EntityOpError::Key(
                brain_metadata::MentionKeyError::SubjectKeyStillLive
            )
        ),
        "{err}"
    );
}

#[test]
fn a_space_purge_destroys_the_key_first_so_no_tag_is_computable() {
    // The space key dies first, so no tag is computable and no mention
    // is readable. Everything the entity graph can do afterwards is
    // refuse.
    let (_dir, db, keys) = store(&[alice()]);
    let id = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        id,
        person(),
        &mention(alice(), 1, NOW, "Priya Patel"),
    )
    .unwrap();
    wtxn.commit().unwrap();

    let mut purged = InMemoryEntityKeys::new(TAG_KEY);
    purged.destroy_space();
    let rtxn = db.read_txn().unwrap();
    assert!(matches!(
        entity_lookup_by_name_tag(&rtxn, &purged, scope(), person(), "Priya Patel"),
        Err(brain_metadata::EntityOpError::Key(
            brain_metadata::MentionKeyError::NoSpaceKey
        ))
    ));
    assert!(
        entity_rendered_name(&rtxn, &purged, id).unwrap().is_none(),
        "and no mention is readable"
    );
}

#[test]
fn erasing_one_contributor_loses_exactly_the_edges_that_subject_asserted() {
    // A relation row needs no name tag — two entity ids and a declared
    // type are already comparable — but it does belong to the subject
    // whose memory asserted it. Two subjects asserting the SAME edge
    // share one row, because the write path's dedup is keyed on content
    // with no subject in it; so an erasure removes the attribution and
    // takes the row only when the last contributor goes. An edge one
    // subject alone asserted goes with that subject.
    let (_dir, db, keys) = store(&[alice(), bob()]);
    let from = EntityId::new();
    let to = EntityId::new();
    let wtxn = db.write_txn().unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        from,
        person(),
        &mention(alice(), 1, NOW, "Priya Patel"),
    )
    .unwrap();
    entity_put(
        &wtxn,
        keys.as_ref(),
        scope(),
        to,
        person(),
        &mention(bob(), 2, NOW, "Ravi Shah"),
    )
    .unwrap();
    let rel_type = brain_metadata::relation_type_intern(
        &wtxn,
        brain_metadata::DeclScope::base("test"),
        "knows",
        None,
        None,
        brain_core::Cardinality::ManyToMany,
        false,
        1,
        "",
        NOW,
    )
    .unwrap();
    // The shared edge: both subjects assert it, so it is one row with
    // two attributions.
    let shared = edge(rel_type, from, to, MemoryId::from_raw(1));
    let shared_id = brain_metadata::relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::NONE,
        &shared,
        NOW,
    )
    .unwrap();
    brain_metadata::relation_attribute_to_subject(&wtxn, scope(), shared_id, alice()).unwrap();
    brain_metadata::relation_attribute_to_subject(&wtxn, scope(), shared_id, bob()).unwrap();
    // An edge only Alice asserted.
    let alices_only = edge(rel_type, to, from, MemoryId::from_raw(3));
    let alices_only_id = brain_metadata::relation_create(
        &wtxn,
        scope(),
        &RelationAttribution::Unattributed,
        SessionId::NONE,
        &alices_only,
        NOW,
    )
    .unwrap();
    brain_metadata::relation_attribute_to_subject(&wtxn, scope(), alices_only_id, alice()).unwrap();
    wtxn.commit().unwrap();

    let erased = without_subject(&keys, alice());
    let wtxn = db.write_txn().unwrap();
    let report = entity_erase_subject_phase1(&wtxn, erased.as_ref(), scope(), alice()).unwrap();
    wtxn.commit().unwrap();
    assert_eq!(
        report.relations_removed, 1,
        "exactly the edge this subject alone asserted"
    );

    let rtxn = db.read_txn().unwrap();
    let reverse = rtxn
        .open_table(brain_metadata::tables::entity_mention::SUBJECTS_BY_RELATION_TABLE)
        .unwrap();
    for (relation, subject, survives) in [
        (shared_id, alice(), false),
        (shared_id, bob(), true),
        (alices_only_id, alice(), false),
    ] {
        assert_eq!(
            reverse
                .get((
                    scope().namespace_id,
                    scope().space_id_bytes,
                    relation.to_bytes(),
                    subject.to_bytes()
                ))
                .unwrap()
                .is_some(),
            survives,
        );
    }
    assert_eq!(
        brain_metadata::relations_asserted_by(&db.write_txn().unwrap(), scope(), bob()).unwrap(),
        vec![shared_id],
    );
    assert!(
        brain_metadata::relation_get(&rtxn, alices_only_id)
            .unwrap()
            .is_none(),
        "the edge only the erased subject asserted is gone"
    );
    assert!(
        brain_metadata::relation_get(&rtxn, shared_id)
            .unwrap()
            .is_some(),
        "the shared edge outlives one contributor's erasure"
    );
    assert_eq!(
        brain_metadata::relations_asserted_by(&db.write_txn().unwrap(), scope(), alice()).unwrap(),
        Vec::new(),
        "and nothing is attributed to the erased subject any more"
    );
}

// ---------------------------------------------------------------------------
// Fixtures.
// ---------------------------------------------------------------------------

fn edge(
    relation_type: brain_core::RelationTypeId,
    from: EntityId,
    to: EntityId,
    evidence: MemoryId,
) -> brain_core::Relation {
    let id = brain_core::RelationId::new();
    brain_core::Relation {
        id,
        relation_type,
        from_entity: from,
        to_entity: to,
        polarity: brain_core::nodes::assertion::Polarity::Affirmed,
        modality: brain_core::nodes::assertion::Modality::Actual,
        open_label: None,
        properties_blob: Vec::new(),
        confidence: 0.9,
        evidence: vec![evidence],
        extractor_id: ExtractorId::from(1),
        extracted_at_unix_nanos: NOW,
        asserted_by: None,
        valid_from_unix_nanos: None,
        valid_to_unix_nanos: None,
        superseded_by: None,
        supersedes: None,
        chain_root: id,
        tombstoned: false,
        tombstoned_at_unix_nanos: None,
        is_symmetric: false,
        version: 1,
    }
}

fn fact(
    wtxn: &redb::WriteTransaction,
    id: StatementId,
    subject: EntityId,
    predicate: PredicateId,
    evidence: MemoryId,
) -> Statement {
    let row = MemoryMetadata::new_active(
        evidence,
        scope().namespace(),
        scope().space(),
        SessionId::NONE,
        evidence.slot(),
        evidence.version(),
        None,
        TrustTier::Observed,
        brain_core::MemoryKind::Episodic,
        [0; 16],
        0.5,
        0,
        NOW,
    );
    {
        let mut memories = wtxn.open_table(MEMORIES_TABLE).unwrap();
        memories.insert(&evidence.to_be_bytes(), &row).unwrap();
    }
    memory_scope_index_put(
        wtxn,
        scope().namespace_id,
        scope().space_id_bytes,
        evidence.to_be_bytes(),
    )
    .unwrap();
    let mut entries: SmallVec<[EvidenceEntry; brain_core::INLINE_EVIDENCE_CAP]> = SmallVec::new();
    entries.push(EvidenceEntry::from_parts(
        evidence,
        brain_core::SourceGroup::from_group_id(1),
        0.9,
        NOW,
        ExtractorId::from(1),
    ));
    Statement::new_root(
        id,
        StatementKind::Fact,
        SubjectRef::Entity(subject),
        predicate,
        StatementObject::Value(StatementValue::Text("Acme".into())),
        Polarity::Affirmed,
        TrustTier::Observed,
        WriterChannel::first_party(1),
        0.9,
        EvidenceRef::Inline(Box::new(entries)),
        ExtractorId::from(1),
        NOW,
        1,
    )
}
