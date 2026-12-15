#![cfg(target_os = "linux")]

use std::{
    fs,
    num::{NonZeroU64, NonZeroUsize},
    path::Path,
    sync::Arc,
};

use brain_core::{
    MemoryId, MemoryKind, NamespaceId, RequestId, SessionId, SpaceId, TrustTier, VECTOR_DIM,
};
use brain_crypto::{GenerationKeystore, KeyRing, LogSigner, LogVerifier, MemoryReplica};
use brain_metadata::{
    extraction_queue_drain, read_pipeline, read_space_encode_receipt,
    recovery::memory::seal_encode_payloads,
    tables::entity_mention::{InMemoryEntityKeys, KEY_LEN},
    ExtractionQueueError, GenerationKeyState, GenerationRootKeys, MetadataDb, PipelineStageState,
    PublishedSpaceRecords, RecordsEvidence, ReservePlacement, RowScope, SpaceEncodeReceipt,
    SpacePlacement, SpacePlacements, SpacePublicationContinuation, Stage, StagedGeneration,
    StagedSpaceRegistration, WriteKey,
};
use brain_protocol::ExtractionMode;
use brain_storage::{
    wal::{EncodePayload, Lsn, SpaceEncodePayload, Wal, WalReader, WalRecordKind},
    NamespaceCatalog, NamespacePaths, NewSpaceStage, SpaceGenerationPaths, SpaceIdentity,
};
use redb::{ReadableDatabase, ReadableTable, TableDefinition};
use uuid::Uuid;

const LOCAL: NamespaceId = NamespaceId(7);
const SHARD: [u8; 16] = [0xA7; 16];
const DISABLED_COUNT: u32 = 10;
const TOTAL_COUNT: u32 = 12;

// Stored projection bytes from space_settlement.rs:30.
const PIPELINES: TableDefinition<(u64, u32), &[u8]> =
    TableDefinition::new("__settlement_pipelines");

fn cache() -> NonZeroUsize {
    NonZeroUsize::new(1024 * 1024).unwrap()
}

fn pending_limit() -> NonZeroU64 {
    NonZeroU64::new(4).unwrap()
}

struct Fixture {
    catalog: Arc<NamespaceCatalog>,
    namespace: NamespacePaths,
    control: MetadataDb,
    custody: GenerationKeystore<Arc<MemoryReplica>>,
    ring: KeyRing,
}

struct OwnedSpace {
    paths: SpaceGenerationPaths,
    fixture_key: u8,
}

impl OwnedSpace {
    fn payload_keys(&self) -> InMemoryEntityKeys {
        InMemoryEntityKeys::new([self.fixture_key; KEY_LEN])
    }
}

impl Fixture {
    fn new(root: &Path, verifier: LogVerifier) -> Self {
        let fixture = Self::load(root, |path| {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            GenerationKeystore::create(path, Arc::new(MemoryReplica::new()), verifier).unwrap()
        });
        fixture.placements().initialize().unwrap();
        fixture
    }

    fn reopen(root: &Path, verifier: LogVerifier) -> Self {
        Self::load(root, |path| {
            GenerationKeystore::open_existing(path, Arc::new(MemoryReplica::new()), verifier)
                .unwrap()
        })
    }

    fn load(
        root: &Path,
        open_custody: impl FnOnce(&Path) -> GenerationKeystore<Arc<MemoryReplica>>,
    ) -> Self {
        let catalog =
            NamespaceCatalog::reconcile(root, &[(LOCAL.raw(), "replay-fixture".into())]).unwrap();
        let namespace = catalog.lookup(LOCAL).unwrap();
        let custody = open_custody(&namespace.root().join("fixture-generation-custody"));
        let control = MetadataDb::open(namespace.metadata_db()).unwrap();
        let ring = KeyRing::new(1, &[7; brain_crypto::KEK_LEN]).unwrap();
        Self {
            catalog,
            namespace,
            control,
            custody,
            ring,
        }
    }

    fn placements(&self) -> SpacePlacements<'_> {
        SpacePlacements::new(self.control.db(), self.namespace.uuid(), pending_limit()).unwrap()
    }

    fn publish(&mut self, number: u8, extraction: ExtractionMode) -> OwnedSpace {
        let identity = SpaceIdentity::new(
            self.namespace.uuid(),
            SpaceId::from([number; 16]),
            Uuid::from_bytes([number + 1; 16]),
        )
        .unwrap();
        let paths = SpaceGenerationPaths::new(self.catalog.shard_root(), &self.namespace, identity)
            .unwrap();
        let request = StagedSpaceRegistration::new(
            identity.namespace(),
            identity.space(),
            [number; 16],
            u64::from(number),
            format!("space-{number}"),
            None,
        )
        .unwrap()
        .with_extraction(extraction)
        .unwrap();
        let intent = request.reservation(identity).unwrap();
        let ReservePlacement::Reserved(reserved) = self.placements().reserve(intent).unwrap()
        else {
            panic!("fresh space placement");
        };
        let snapshot = GenerationRootKeys::new(identity, &mut self.custody, &self.ring)
            .unwrap()
            .mint_root()
            .unwrap();
        let (stage, records) = NewSpaceStage::create(&paths).unwrap().into_parts().unwrap();
        let file = records.file_identity();
        let evidence =
            RecordsEvidence::new(*snapshot.binding().as_bytes(), file.device(), file.inode())
                .unwrap();
        let attested = self
            .placements()
            .attest_initializing(reserved.intent(), evidence)
            .unwrap();
        request
            .initialize(
                StagedGeneration::new(&paths, records, snapshot, attested).unwrap(),
                LOCAL,
                &self.catalog,
                cache(),
                &self.placements(),
            )
            .unwrap();
        drop(stage.sync_and_pin().unwrap());
        SpacePublicationContinuation::new(
            &self.control,
            &self.catalog,
            LOCAL,
            &mut self.custody,
            &self.ring,
            cache(),
            pending_limit(),
        )
        .unwrap()
        .complete_pending(intent)
        .unwrap();
        OwnedSpace {
            paths,
            fixture_key: number,
        }
    }

    fn pin(&mut self, owner: &OwnedSpace) -> (PublishedSpaceRecords, SpacePlacement) {
        let identity = owner.paths.identity();
        let placement = self.placements().lookup(identity.space()).unwrap().unwrap();
        let GenerationKeyState::Live(snapshot) =
            GenerationRootKeys::new(identity, &mut self.custody, &self.ring)
                .unwrap()
                .lookup_existing()
                .unwrap()
        else {
            panic!("owned generation key must still be live");
        };
        let pin = PublishedSpaceRecords::pin(&owner.paths, placement, snapshot).unwrap();
        (pin, placement)
    }

    fn open(&mut self, owner: &OwnedSpace) -> OpenedSpace {
        let (pin, placement) = self.pin(owner);
        let (db, pin) = pin.open_for_replay(cache()).unwrap();
        OpenedSpace {
            db,
            pin,
            placement,
            keys: owner.payload_keys(),
        }
    }
}

struct OpenedSpace {
    db: MetadataDb,
    pin: PublishedSpaceRecords,
    placement: SpacePlacement,
    keys: InMemoryEntityKeys,
}

impl OpenedSpace {
    fn commit(&self, lsn: Lsn, payload: &SpaceEncodePayload) -> SpaceEncodeReceipt {
        self.pin
            .commit_space_encode_indexed(
                &self.db,
                LOCAL,
                self.placement,
                lsn,
                payload,
                &self.keys,
                None,
            )
            .unwrap()
    }

    fn receipt(&self, payload: &SpaceEncodePayload) -> Option<SpaceEncodeReceipt> {
        let txn = self.db.db().begin_read().unwrap();
        read_space_encode_receipt(
            &txn,
            self.pin.identity(),
            LOCAL,
            payload.native_request_id(),
        )
        .unwrap()
    }

    fn assert_extraction_skipped(&self, lsn: Lsn) {
        let txn = self.db.db().begin_read().unwrap();
        let pipeline = read_pipeline(&txn, WriteKey::new(lsn.raw(), 0))
            .unwrap()
            .unwrap();
        for stage in [
            Stage::Extraction,
            Stage::EntityResolution,
            Stage::StatementIndexing,
            Stage::LexicalPublication,
            Stage::StatementVectors,
        ] {
            assert_eq!(
                pipeline.stage(stage).map(|entry| entry.state()),
                Some(PipelineStageState::Skipped),
                "{stage:?} for WAL LSN {}",
                lsn.raw(),
            );
        }
    }

    fn snapshot(&self) -> ReplaySnapshot {
        let txn = self.db.db().begin_read().unwrap();
        let pipelines = txn.open_table(PIPELINES).unwrap();
        let queue = match extraction_queue_drain(&txn, usize::MAX) {
            Ok(queue) => queue,
            Err(ExtractionQueueError::Table(redb::TableError::TableDoesNotExist(_))) => Vec::new(),
            Err(error) => panic!("read extraction queue: {error}"),
        };
        ReplaySnapshot {
            pipelines: pipelines
                .iter()
                .unwrap()
                .map(|row| {
                    let (key, bytes) = row.unwrap();
                    (key.value(), bytes.value().to_vec())
                })
                .collect(),
            queue,
        }
    }
}

#[derive(Debug, PartialEq, Eq)]
struct ReplaySnapshot {
    pipelines: Vec<((u64, u32), Vec<u8>)>,
    queue: Vec<(MemoryId, u64)>,
}

fn encode(owner: &OwnedSpace, slot: u32) -> SpaceEncodePayload {
    let identity = owner.paths.identity();
    let memory_id = MemoryId::pack(LOCAL.raw(), u64::from(slot), 1);
    let request_id = RequestId(Uuid::from_u128(u128::from(slot)));
    let text = format!("Replay fixture memory {slot}");
    let mut vector = [0.0; VECTOR_DIM];
    vector[0] = 1.0;
    let sealed = seal_encode_payloads(
        Some(&owner.payload_keys()),
        RowScope::new(LOCAL, identity.space()),
        memory_id,
        None,
        &text,
        &vector,
    )
    .unwrap();
    SpaceEncodePayload::new(
        identity,
        request_id,
        EncodePayload {
            memory_id,
            request_id,
            space_id: identity.space(),
            namespace_id: LOCAL,
            session_id: SessionId(3),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [0x63; 16],
            sealed_text: sealed.sealed_text,
            text_len: sealed.text_len,
            sealed_vector: sealed.sealed_vector,
            vector_dims: sealed.vector_dims,
            sealed_speaker: Vec::new(),
            edges: Vec::new(),
            request_hash: *blake3::hash(text.as_bytes()).as_bytes(),
            response_payload: Vec::new(),
            deduplicate: false,
            content_hash: None,
            occurred_at_unix_nanos: None,
            created_at_unix_nanos: 111 + u64::from(slot),
            subject: None,
            tier: TrustTier::Observed as u8,
        },
    )
    .unwrap()
}

fn reopen_wal(path: &Path) -> Vec<(Lsn, SpaceEncodePayload)> {
    WalReader::open(path, SHARD)
        .unwrap()
        .map(|record| {
            let record = record.unwrap();
            assert_eq!(record.kind, WalRecordKind::SpaceEncode);
            (
                record.lsn,
                SpaceEncodePayload::decode(&record.payload).unwrap(),
            )
        })
        .collect()
}

fn replay_store<'a>(
    payload: &SpaceEncodePayload,
    disabled: &'a OpenedSpace,
    enabled: &'a OpenedSpace,
) -> &'a OpenedSpace {
    if payload.identity() == disabled.pin.identity() {
        disabled
    } else {
        assert_eq!(payload.identity(), enabled.pin.identity());
        enabled
    }
}

#[test]
fn disabled_space_encode_replayed_from_wal_settles_skipped() {
    let root = tempfile::tempdir().unwrap();
    let verifier = LogSigner::generate().unwrap().verifier();
    let mut fixture = Fixture::new(root.path(), verifier);
    let disabled = fixture.publish(4, ExtractionMode::Disabled);
    let enabled = fixture.publish(7, ExtractionMode::Enabled);
    drop(fixture);

    let records: Vec<_> = (1..=TOTAL_COUNT)
        .map(|slot| {
            encode(
                if slot <= DISABLED_COUNT {
                    &disabled
                } else {
                    &enabled
                },
                slot,
            )
            .wal_record()
        })
        .collect();
    let wal_path = root.path().join("wal");
    let append_path = wal_path.clone();
    let appended_lsns = glommio::LocalExecutorBuilder::default()
        .name("extraction-replay-wal")
        .spawn(move || async move {
            let wal = Wal::create(append_path, SHARD).await.unwrap();
            let lsns = wal.append_many(records).await.unwrap();
            wal.shutdown().await.unwrap();
            lsns
        })
        .unwrap()
        .join()
        .unwrap();

    let recovered = reopen_wal(&wal_path);
    assert_eq!(recovered.len(), TOTAL_COUNT as usize);
    assert_eq!(
        recovered.iter().map(|(lsn, _)| *lsn).collect::<Vec<_>>(),
        appended_lsns,
    );

    let mut fixture = Fixture::reopen(root.path(), verifier);
    let disabled_db = fixture.open(&disabled);
    let enabled_db = fixture.open(&enabled);
    for (_, payload) in &recovered {
        assert_eq!(
            replay_store(payload, &disabled_db, &enabled_db).receipt(payload),
            None
        );
    }

    let mut receipts = Vec::with_capacity(recovered.len());
    let mut expected_enabled_queue = Vec::new();
    for (lsn, payload) in &recovered {
        let owner = replay_store(payload, &disabled_db, &enabled_db);
        let receipt = owner.commit(*lsn, payload);
        assert_eq!(owner.receipt(payload), Some(receipt));
        if payload.identity() == disabled.paths.identity() {
            owner.assert_extraction_skipped(*lsn);
        } else {
            expected_enabled_queue.push((receipt.memory_id(), receipt.operation_time_unix_nanos()));
        }
        receipts.push(receipt);
    }
    let disabled_after = disabled_db.snapshot();
    let enabled_after = enabled_db.snapshot();
    assert_eq!(disabled_after.pipelines.len(), DISABLED_COUNT as usize);
    assert_eq!(
        enabled_after.pipelines.len(),
        (TOTAL_COUNT - DISABLED_COUNT) as usize
    );
    assert!(disabled_after.queue.is_empty());
    expected_enabled_queue.sort_unstable_by_key(|(id, _)| id.to_be_bytes());
    assert_eq!(enabled_after.queue, expected_enabled_queue);

    drop((disabled_db, enabled_db, fixture));
    let mut fixture = Fixture::reopen(root.path(), verifier);
    let disabled_db = fixture.open(&disabled);
    let enabled_db = fixture.open(&enabled);
    for ((lsn, payload), receipt) in recovered.iter().zip(receipts) {
        let owner = replay_store(payload, &disabled_db, &enabled_db);
        assert_eq!(owner.commit(*lsn, payload), receipt);
        assert_eq!(owner.receipt(payload), Some(receipt));
    }
    assert_eq!(disabled_db.snapshot(), disabled_after);
    assert_eq!(enabled_db.snapshot(), enabled_after);
}
