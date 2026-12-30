use super::*;
use brain_metadata::read_space_encode_receipt;
use brain_storage::layout::SNAPSHOTS_DIR;

use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_ops::writer::channel_wal_sink;
use brain_ops::RedbCommittedWatermark;
use brain_protocol::{
    codec::opcode::Opcode,
    envelope::ServerRequestId,
    ops::{memory::MemoryGetRequest, receipt_lookup::ReceiptLookupBy},
    receipt::{Receipt, ReceiptOutcome},
};
use brain_storage::wal::record::{DecodeOutcome, WalRecordError, HEADER_LEN};
use brain_workers::{CheckpointSource, SnapshotSource};
use std::cell::RefCell;
use std::rc::Rc;

use crate::shard::adapters::ShardSnapshotSource;
use crate::shard::operation_receipts::{
    unix_seconds, Admission, Flight, OperationReceipts, ReceiptScope,
};
use crate::shard::space_operations::{ContentHitQuery, ContentHitQueryInput, SpaceOperations};
use crate::shard::WalReplyDisposition;

#[derive(Clone, Copy, Debug)]
enum CrashAt {
    WalSync,
    Apply,
    CheckpointBegin,
    ArenaFlush,
    Persist,
    CheckpointEnd,
    CheckpointWithUnappliedTail,
    ReplayCheckpointAfterBackup,
    ReplayCheckpointOnly,
    ReplayCheckpointWithReceiptTail,
    UnacknowledgedTail,
}

struct WritePosition {
    request: RequestId,
    memory: MemoryId,
    lsn: Lsn,
}

struct KeyedReceipt {
    scope: ReceiptScope,
    key: [u8; 16],
    receipt: Receipt,
}

impl KeyedReceipt {
    fn for_index(fixture: &Fixture, index: u8, seed: u64) -> Self {
        // Two receipt scopes interleave and seed parity selects the starting scope.
        let spaces = [DIRTY_TARGET, DIRTY_SIBLING];
        let space = [spaces[(seed as usize + usize::from(index)) % spaces.len()]; 16];
        let scope = ReceiptScope {
            namespace: *fixture.paths.uuid().as_bytes(),
            space,
        };
        let key = <[u8; 16]>::from(request(index));
        let id = ServerRequestId(u128::from_be_bytes(key));
        let mut receipt = Receipt::new(Opcode::EncodeReq.as_u16(), id, ReceiptOutcome::Ok);
        receipt.namespace = Some(scope.namespace);
        receipt.space = Some(scope.space);
        receipt.total_us = seed + u64::from(index);
        Self {
            scope,
            key,
            receipt,
        }
    }

    async fn admit(&self, ledger: &Rc<OperationReceipts>) -> Flight {
        let Admission::New(flight) = ledger
            .admit(self.scope, self.key, self.receipt.server_request_id)
            .await
            .unwrap()
        else {
            panic!("each fixture key is admitted once");
        };
        flight
    }

    fn assert_lookup(&self, store: &ReceiptStore, present: bool) {
        for by in [
            ReceiptLookupBy::IdempotencyKey(self.key),
            ReceiptLookupBy::ServerRequestId(self.receipt.server_request_id),
        ] {
            let found = store
                .lookup(self.scope.namespace, self.scope.space, by, unix_seconds())
                .unwrap();
            if present {
                assert_eq!(cbor(&found.expect("acked receipt")), cbor(&self.receipt));
            } else {
                assert!(found.is_none());
            }
        }
    }
}

fn cbor(receipt: &Receipt) -> Vec<u8> {
    let mut bytes = Vec::new();
    ciborium::into_writer(receipt, &mut bytes).unwrap();
    bytes
}

struct CrashImage {
    fixture: Fixture,
    writes: Vec<WritePosition>,
    receipts: Vec<(Lsn, KeyedReceipt)>,
    unfinished: KeyedReceipt,
    last_acked_lsn: Lsn,
    durable_lsn: u64,
    backup_durable_lsn: u64,
    since_checkpoint_bytes: u64,
}

fn copy_tree(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            std::fs::copy(entry.path(), target).unwrap();
        }
    }
}

fn copied_fixture(fixture: &Fixture) -> Fixture {
    let root = tempfile::tempdir().unwrap();
    copy_tree(fixture.root.path(), root.path());
    let layout = ShardPaths::at(root.path().join("0"));
    let namespace = fixture.namespace;
    let catalog =
        NamespaceCatalog::reconcile(layout.root(), &[(namespace.raw(), "replay".into())]).unwrap();
    let paths = catalog.lookup(namespace).unwrap();
    let custody = Arc::new(fixture_custody(root.path()));
    Fixture {
        root,
        layout,
        catalog,
        paths,
        namespace,
        custody,
    }
}

fn durable_row_count(fixture: &Fixture, identity: SpaceIdentity) -> u64 {
    let paths =
        brain_storage::SpaceGenerationPaths::new(fixture.layout.root(), &fixture.paths, identity)
            .unwrap();
    let inspection = tempfile::tempdir().unwrap();
    let records = inspection.path().join("records.redb");
    std::fs::copy(paths.records(), &records).unwrap();
    let reopened = redb::Database::open(records).unwrap();
    let read = redb::ReadableDatabase::begin_read(&reopened).unwrap();
    use redb::ReadableTableMetadata;
    match read.open_table(MEMORIES_TABLE) {
        Ok(table) => table.len().unwrap(),
        Err(redb::TableError::TableDoesNotExist(_)) => 0,
        Err(error) => panic!("inspect durable generation rows: {error}"),
    }
}

type ReceiptScopeKey = ([u8; 16], [u8; 16], [u8; 16]);
type RequestIdBytes = [u8; 16];
type ExpiryKey = (u64, RequestIdBytes);
type StoredReceipt = (u64, RequestIdBytes, Vec<u8>);

#[derive(Debug, PartialEq, Eq)]
struct ReceiptTables {
    receipts: Vec<(ReceiptScopeKey, StoredReceipt)>,
    ids: Vec<(RequestIdBytes, ReceiptScopeKey)>,
    expiries: Vec<(ExpiryKey, ReceiptScopeKey)>,
}

fn receipt_tables(fixture: &Fixture) -> ReceiptTables {
    use redb::{ReadableDatabase, TableDefinition};

    let inspection = tempfile::tempdir().unwrap();
    let path = inspection.path().join("receipts.redb");
    std::fs::copy(fixture.receipt_path(), &path).unwrap();
    let db = redb::Database::open(path).unwrap();
    let read = db.begin_read().unwrap();
    let receipts = read
        .open_table(TableDefinition::<
            ReceiptScopeKey,
            (u64, RequestIdBytes, &[u8]),
        >::new("receipts"))
        .unwrap()
        .iter()
        .unwrap()
        .map(|row| {
            let (key, value) = row.unwrap();
            let (expiry, id, bytes) = value.value();
            (key.value(), (expiry, id, bytes.to_vec()))
        })
        .collect();
    let ids = read
        .open_table(TableDefinition::<RequestIdBytes, ReceiptScopeKey>::new(
            "receipt_ids",
        ))
        .unwrap()
        .iter()
        .unwrap()
        .map(|row| {
            let (id, key) = row.unwrap();
            (id.value(), key.value())
        })
        .collect();
    let expiries = read
        .open_table(TableDefinition::<ExpiryKey, ReceiptScopeKey>::new(
            "receipt_expiries",
        ))
        .unwrap()
        .iter()
        .unwrap()
        .map(|row| {
            let (expiry, key) = row.unwrap();
            (expiry.value(), key.value())
        })
        .collect();
    ReceiptTables {
        receipts,
        ids,
        expiries,
    }
}

fn assert_restored_receipts(image: &CrashImage) -> ReceiptTables {
    let stores = stores_of(&image.fixture);
    let store = image.fixture.receipt_store(stores.shared());
    for (_, receipt) in &image.receipts {
        receipt.assert_lookup(&store, true);
    }
    image.unfinished.assert_lookup(&store, false);
    drop(store);

    let tables = receipt_tables(&image.fixture);
    assert_eq!(tables.receipts.len(), image.receipts.len());
    assert_eq!(tables.ids.len(), image.receipts.len());
    assert_eq!(tables.expiries.len(), image.receipts.len());
    tables
}

fn request(index: u8) -> RequestId {
    RequestId::from([index + 32; 16])
}

fn memory(fixture: &Fixture, index: u8) -> MemoryId {
    MemoryId::pack(
        fixture.namespace.raw(),
        fixture.memory().slot() + u64::from(index),
        1,
    )
}

// The fixture owns the WAL cell until all appends and the image copy finish.
#[allow(clippy::await_holding_refcell_ref)]
fn image(seed: u64, crash: CrashAt) -> CrashImage {
    let fixture = Fixture::new();
    let template = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            let stores = stores_of(&fixture);
            let metadata = stores.shared().clone();
            let checkpoint = metadata.checkpoint_durability();
            let watermark = RedbCommittedWatermark::new();
            let (pin, placement, keys) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
            let (db, pin) = pin
                .with_checkpoint_durability(checkpoint.clone())
                .open_clean_pinned(CACHE)
                .unwrap();
            let arena_path = fixture.layout.arena();
            let arena = Rc::new(RefCell::new(
                ArenaFile::open(&arena_path, SHARD, 128).unwrap(),
            ));
            let wal = Wal::create(fixture.layout.wal_dir(), SHARD).await.unwrap();
            let wal = Rc::new(RefCell::new(Some(wal)));
            let (hnsw, _) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
            let receipt_store = fixture.receipt_store(&metadata);
            let (sink, drain) = channel_wal_sink();
            let drain_task = {
                let wal = wal.clone();
                let watermark = watermark.clone();
                glommio::spawn_local(async move {
                    while let Ok(append) = drain.recv_async().await {
                        let disposition = WalReplyDisposition::for_records(&append.records);
                        let enqueued = wal
                            .borrow()
                            .as_ref()
                            .unwrap()
                            .enqueue_many(append.records)
                            .await;
                        let result = match enqueued {
                            Ok(enqueued) => enqueued.durable().await,
                            Err(error) => Err(error),
                        }
                        .map_err(Into::into);
                        disposition.complete(&watermark, append.reply, result);
                    }
                })
            };
            let ledger = Rc::new(OperationReceipts::new(
                receipt_store,
                sink,
                watermark.clone(),
            ));
            let snapshots = ShardSnapshotSource::new(
                SHARD,
                fixture.layout.root().join(SNAPSHOTS_DIR),
                fixture.layout.metadata_db(),
                arena.clone(),
                wal.clone(),
                metadata.clone(),
                stores,
                hnsw,
                watermark.clone(),
                crate::shard::rebuild::DerivedIndexes::empty(),
            )
            .await
            .unwrap();

            // Each seed chooses both the length of the checkpointed prefix and
            // the number and sizes of writes after it. Each append is a group.
            let prefix = 1 + (seed % 4) as u8;
            let count = prefix + 3 + ((seed >> 8) % 5) as u8;
            let mut writes = Vec::new();
            let mut receipts = Vec::new();
            let mut first_checkpoint = Lsn::ZERO.raw();
            let mut last_applied = Lsn::ZERO.raw();
            let mut replay_through = Lsn::ZERO.raw();
            // Leave two acknowledged writes above the replay checkpoint.
            let replay_prefix = count - 2;
            for index in 0..count {
                let request = request(index);
                let memory = memory(&fixture, index);
                let text = format!(
                    "{} {index}",
                    "orchard ".repeat(1 + (seed as usize + usize::from(index)) % 13)
                );
                let payload = fixture.encode_payload(
                    template.identity(),
                    &keys,
                    template.identity().space(),
                    memory,
                    request,
                    &text,
                    false,
                    [0.25; brain_core::VECTOR_DIM],
                );

                // Returning from append makes this write replayable, even
                // if the process dies before delivering its client response.
                let lsn = wal
                    .borrow()
                    .as_ref()
                    .unwrap()
                    .append(payload.wal_record())
                    .await
                    .unwrap();
                writes.push(WritePosition {
                    request,
                    memory,
                    lsn,
                });
                watermark.reserve(lsn.raw(), lsn.raw());
                let last = index + 1 == count;
                if last
                    && matches!(
                        crash,
                        CrashAt::WalSync | CrashAt::CheckpointWithUnappliedTail
                    )
                {
                    break;
                }
                pin.commit_encode_indexed(&db, fixture.namespace, placement, lsn, &payload, &keys)
                    .unwrap();
                if last && matches!(crash, CrashAt::Apply) {
                    break;
                }
                watermark.commit(lsn.raw(), lsn.raw());
                let receipt = KeyedReceipt::for_index(&fixture, index, seed);
                let flight = receipt.admit(&ledger).await;
                flight.complete(receipt.receipt.clone()).await;
                let receipt_lsn = lsn.next();
                assert_eq!(watermark.logged_through(), receipt_lsn.raw());
                receipts.push((receipt_lsn, receipt));
                last_applied = receipt_lsn.raw();

                if index + 1 == prefix && !matches!(crash, CrashAt::ReplayCheckpointOnly) {
                    ledger.flush().await;
                    if matches!(
                        crash,
                        CrashAt::ReplayCheckpointWithReceiptTail | CrashAt::UnacknowledgedTail
                    ) {
                        snapshots.checkpoint().await.unwrap();
                    } else {
                        snapshots.take_snapshot().await.unwrap();
                    }
                    first_checkpoint = MetadataSink::durable_lsn(metadata.as_ref());
                    assert_eq!(first_checkpoint, receipt_lsn.raw());
                }
                if index + 1 == replay_prefix
                    && matches!(crash, CrashAt::ReplayCheckpointAfterBackup)
                {
                    ledger.flush().await;
                    snapshots.checkpoint().await.unwrap();
                    replay_through = receipt_lsn.raw();
                }
            }
            let unfinished = KeyedReceipt::for_index(&fixture, count, seed);
            let flight = unfinished.admit(&ledger).await;
            ledger.flush().await;

            if matches!(
                crash,
                CrashAt::CheckpointBegin
                    | CrashAt::ArenaFlush
                    | CrashAt::Persist
                    | CrashAt::CheckpointEnd
            ) {
                let checkpoint_id = metadata.last_checkpoint_id().unwrap().unwrap() + 1;
                let started_at = brain_ops::clock::now_unix_nanos();
                let begin = WalPayload::CheckpointBegin(CheckpointBeginPayload {
                    checkpoint_id,
                    started_at_unix_nanos: started_at,
                });
                wal.borrow()
                    .as_ref()
                    .unwrap()
                    .append(WalRecord::from_typed(Lsn::ZERO, 0, started_at, 0, &begin))
                    .await
                    .unwrap();
                metadata.note_checkpoint_begin(checkpoint_id, started_at);
                let sampled = watermark.load();
                if !matches!(crash, CrashAt::CheckpointBegin) {
                    arena.borrow().msync_all().unwrap();
                }
                if matches!(crash, CrashAt::Persist | CrashAt::CheckpointEnd) {
                    checkpoint.persist().unwrap();
                }
                if matches!(crash, CrashAt::CheckpointEnd) {
                    let end = CheckpointEndPayload {
                        checkpoint_id,
                        durable_lsn: sampled,
                        arena_capacity: arena.borrow().capacity_slots(),
                    };
                    let ended_at = brain_ops::clock::now_unix_nanos();
                    let end_lsn = wal
                        .borrow()
                        .as_ref()
                        .unwrap()
                        .append(WalRecord::from_typed(
                            Lsn::ZERO,
                            0,
                            ended_at,
                            0,
                            &WalPayload::CheckpointEnd(end),
                        ))
                        .await
                        .unwrap();
                    metadata
                        .record_checkpoint_end(end_lsn.raw(), ended_at, &end)
                        .unwrap();
                }
            }

            if matches!(crash, CrashAt::CheckpointWithUnappliedTail) {
                snapshots.take_snapshot().await.unwrap();
            }
            if matches!(crash, CrashAt::ReplayCheckpointOnly) {
                assert_eq!(durable_row_count(&fixture, template.identity()), 0);
                assert_eq!(MetadataSink::durable_lsn(metadata.as_ref()), 0);
                snapshots.checkpoint().await.unwrap();
            }
            let durable_lsn = match crash {
                CrashAt::CheckpointEnd
                | CrashAt::ReplayCheckpointOnly
                | CrashAt::CheckpointWithUnappliedTail => last_applied,
                CrashAt::ReplayCheckpointAfterBackup => replay_through,
                _ => first_checkpoint,
            };
            assert_eq!(MetadataSink::durable_lsn(metadata.as_ref()), durable_lsn);
            let last_acked_lsn = Lsn(watermark.logged_through());
            if matches!(crash, CrashAt::UnacknowledgedTail) {
                let payload = fixture.encode_payload(
                    template.identity(),
                    &keys,
                    template.identity().space(),
                    memory(&fixture, count),
                    request(count),
                    DIRTY_TEXT,
                    false,
                    [0.25; brain_core::VECTOR_DIM],
                );
                let lsn = wal
                    .borrow()
                    .as_ref()
                    .unwrap()
                    .append(payload.wal_record())
                    .await
                    .unwrap();
                assert_eq!(lsn, last_acked_lsn.next());
            }
            // All bytes are copied while the databases and WAL are open. The
            // copy sees none of redb's final-close promotion of volatile roots.
            let copied = copied_fixture(&fixture);
            let expected_rows = match crash {
                CrashAt::Persist | CrashAt::CheckpointEnd | CrashAt::ReplayCheckpointOnly => count,
                CrashAt::ReplayCheckpointAfterBackup => replay_prefix,
                CrashAt::CheckpointWithUnappliedTail => count - 1,
                _ => prefix,
            };
            assert_eq!(
                durable_row_count(&copied, template.identity()),
                u64::from(expected_rows),
                "seed={seed} crash={crash:?}"
            );
            let since_checkpoint_bytes = snapshots.wal_progress().since_checkpoint_bytes;
            drop((flight, ledger));
            drain_task.await;
            let wal = wal.borrow_mut().take().unwrap();
            wal.shutdown().await.unwrap();
            drop(db);
            CrashImage {
                fixture: copied,
                writes,
                receipts,
                unfinished,
                last_acked_lsn,
                durable_lsn,
                backup_durable_lsn: first_checkpoint,
                since_checkpoint_bytes,
            }
        })
        .unwrap()
        .join()
        .unwrap()
}

fn boot(fixture: &Fixture) {
    let (handle, joiner) = spawn_shard(0, fixture.spawn_config(Arc::new(ReadEmbedder))).unwrap();
    drop(handle);
    joiner.join().unwrap();
}

fn replay_all(fixture: &Fixture) -> RecoveryReport {
    let stores = stores_of(fixture);
    let quarantine = Arc::new(crate::shard::quarantine::Quarantine::assess(
        stores.catalog(),
        Some(&fixture.custody),
    ));
    let mut arena = ArenaFile::open(fixture.layout.arena(), SHARD, 128).unwrap();
    let (report, _, _) = ReconciledSpaceWal::reconcile(
        &mut arena,
        fixture.layout.clone(),
        SHARD,
        &stores,
        &fixture.receipt_store(stores.shared()),
        Some(fixture.custody.clone()),
        &quarantine,
        REPAIR_CAPACITY,
    )
    .unwrap();
    report.unwrap()
}

fn state(image: &CrashImage) -> Vec<(SpaceEncodeReceipt, brain_metadata::VectorPointer)> {
    // A wholly checkpointed generation may still need redb allocator repair.
    // Inspect a separate copy so reading the result cannot modify the replay image.
    let inspection = copied_fixture(&image.fixture);
    let fixture = &inspection;
    let (pin, _, _) =
        select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
    drop(pin.open_for_replay(CACHE).unwrap());
    with_target(fixture, |identity, db, pin, keys| {
        let read = db.read_txn().unwrap();
        let table = read.open_table(MEMORIES_TABLE).unwrap();
        let ids: Vec<_> = table
            .iter()
            .unwrap()
            .map(|row| row.unwrap().0.value())
            .collect();
        assert_eq!(
            ids,
            image
                .writes
                .iter()
                .map(|write| write.memory.to_be_bytes())
                .collect::<Vec<_>>()
        );
        let receipts = image
            .writes
            .iter()
            .map(|write| {
                let receipt =
                    read_space_encode_receipt(&read, identity, fixture.namespace, write.request)
                        .unwrap()
                        .unwrap();
                assert_eq!(receipt.memory_id(), write.memory);
                assert_eq!(receipt.lsn(), write.lsn);
                let row = table
                    .get(write.memory.to_be_bytes())
                    .unwrap()
                    .unwrap()
                    .value();
                assert_eq!(
                    brain_metadata::memory_frames::read_generation_memory_frame(
                        pin.generation(),
                        &read,
                        fixture.namespace,
                        &row,
                        keys
                    )
                    .unwrap(),
                    Some([0.25; brain_core::VECTOR_DIM])
                );
                let pointer = brain_metadata::memory_vector_pointer_get(&read, write.memory)
                    .unwrap()
                    .unwrap();
                (receipt, pointer)
            })
            .collect();
        let never_logged = request(u8::try_from(image.writes.len()).unwrap());
        assert!(
            read_space_encode_receipt(&read, identity, fixture.namespace, never_logged)
                .unwrap()
                .is_none()
        );
        receipts
    })
}

#[test]
fn a_crash_after_acks_before_a_checkpoint_restores_every_acked_receipt() {
    // Exercise different checkpoint positions and both starting receipt scopes.
    for seed in 0..3 {
        let image = image(seed, CrashAt::ReplayCheckpointWithReceiptTail);
        let prefix = image
            .receipts
            .iter()
            .filter(|(lsn, _)| lsn.raw() <= image.durable_lsn);
        let mut expected: Vec<_> = prefix
            .map(|(_, receipt)| {
                (
                    (receipt.scope.namespace, receipt.scope.space, receipt.key),
                    cbor(&receipt.receipt),
                )
            })
            .collect();
        expected.sort_unstable_by_key(|(key, _)| *key);
        assert!(!expected.is_empty());
        assert!(expected.len() < image.receipts.len());

        let before = receipt_tables(&image.fixture);
        assert_eq!(before.ids.len(), expected.len());
        assert_eq!(before.expiries.len(), expected.len());
        assert_eq!(
            before
                .receipts
                .into_iter()
                .map(|(key, (_, _, bytes))| (key, bytes))
                .collect::<Vec<_>>(),
            expected
        );

        let report = replay_all(&image.fixture);
        assert_eq!(report.records_skipped, image.durable_lsn);
        assert_restored_receipts(&image);
    }
}

// The drain owns the WAL cell until the fixture shuts the WAL down.
#[allow(clippy::await_holding_refcell_ref)]
#[test]
fn a_receipt_whose_caller_stops_waiting_is_still_applied_and_lets_the_checkpoint_pass_it() {
    let fixture = Fixture::new();
    let (copied, receipt, receipt_lsn) = glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            let stores = stores_of(&fixture);
            let metadata = stores.shared().clone();
            let watermark = RedbCommittedWatermark::new();
            let arena = Rc::new(RefCell::new(
                ArenaFile::open(fixture.layout.arena(), SHARD, 128).unwrap(),
            ));
            let wal = Wal::create(fixture.layout.wal_dir(), SHARD).await.unwrap();
            let wal = Rc::new(RefCell::new(Some(wal)));
            let (hnsw, _) =
                brain_index::SharedHnsw::new(brain_index::IndexParams::default()).unwrap();
            let (sink, drain) = channel_wal_sink();
            let drain_task = {
                let wal = wal.clone();
                let watermark = watermark.clone();
                glommio::spawn_local(async move {
                    while let Ok(append) = drain.recv_async().await {
                        let disposition = WalReplyDisposition::for_records(&append.records);
                        let enqueued = wal
                            .borrow()
                            .as_ref()
                            .unwrap()
                            .enqueue_many(append.records)
                            .await;
                        let result = match enqueued {
                            Ok(enqueued) => enqueued.durable().await,
                            Err(error) => Err(error),
                        }
                        .map_err(Into::into);
                        disposition.complete(&watermark, append.reply, result);
                    }
                })
            };
            let ledger = Rc::new(OperationReceipts::new(
                fixture.receipt_store(&metadata),
                sink,
                watermark.clone(),
            ));
            let snapshots = ShardSnapshotSource::new(
                SHARD,
                fixture.layout.root().join(SNAPSHOTS_DIR),
                fixture.layout.metadata_db(),
                arena,
                wal.clone(),
                metadata.clone(),
                stores,
                hnsw,
                watermark.clone(),
                crate::shard::rebuild::DerivedIndexes::empty(),
            )
            .await
            .unwrap();

            let receipt = KeyedReceipt::for_index(&fixture, 0, 0);
            let flight = receipt.admit(&ledger).await;
            let mut completing = Box::pin(flight.complete(receipt.receipt.clone()));
            assert!(
                futures_lite::future::poll_once(&mut completing)
                    .await
                    .is_none(),
                "the receipt append waits for its WAL sync"
            );
            drop(completing);
            assert_eq!(ledger.entries(), 0, "the receipt is not yet stored");

            glommio::timer::timeout(Duration::from_secs(5), async {
                while watermark.logged_through() == Lsn::ZERO.raw()
                    || watermark.load() < watermark.logged_through()
                {
                    ledger.flush().await;
                    glommio::timer::sleep(Duration::from_millis(1)).await;
                }
                Ok(())
            })
            .await
            .expect("the abandoned receipt is applied and its LSN settled");
            let receipt_lsn = watermark.logged_through();
            snapshots.checkpoint().await.unwrap();
            assert_eq!(MetadataSink::durable_lsn(metadata.as_ref()), receipt_lsn);

            let copied = copied_fixture(&fixture);
            drop(ledger);
            drain_task.await;
            let wal = wal.borrow_mut().take().unwrap();
            wal.shutdown().await.unwrap();
            (copied, receipt, receipt_lsn)
        })
        .unwrap()
        .join()
        .unwrap();

    let report = replay_all(&copied);
    assert_eq!(report.records_skipped, receipt_lsn);
    let stores = stores_of(&copied);
    receipt.assert_lookup(&copied.receipt_store(stores.shared()), true);
}

#[test]
fn replaying_receipts_twice_equals_replaying_once() {
    // The shortest image leaves a nonempty receipt tail above the checkpoint.
    let image = image(0, CrashAt::ReplayCheckpointWithReceiptTail);
    let first = replay_all(&image.fixture);
    let contents = assert_restored_receipts(&image);
    let second = replay_all(&image.fixture);
    assert_eq!(second.records_replayed, first.records_replayed);
    assert_eq!(assert_restored_receipts(&image), contents);
}

#[test]
fn a_kill_at_each_checkpoint_step_recovers_from_the_last_complete_checkpoint() {
    for crash in [
        CrashAt::CheckpointBegin,
        CrashAt::ArenaFlush,
        CrashAt::Persist,
        CrashAt::CheckpointEnd,
    ] {
        // Cover three different checkpoint prefix lengths per crash point.
        for seed in 0..3 {
            let image = image(seed, crash);
            let first = replay_all(&image.fixture);
            assert_eq!(
                first.records_skipped, image.durable_lsn,
                "{crash:?} seed={seed}"
            );
            let writes = state(&image);
            assert_eq!(writes.len(), image.writes.len());
            assert_eq!(image.receipts.len(), image.writes.len());
            let receipts = assert_restored_receipts(&image);

            let second = replay_all(&image.fixture);
            assert_eq!(second.records_replayed, first.records_replayed);
            assert_eq!(second.records_skipped, first.records_skipped);
            assert_eq!(state(&image), writes);
            assert_eq!(assert_restored_receipts(&image), receipts);
        }
    }
}

#[test]
fn a_torn_wal_tail_is_rejected_by_its_checksum_and_never_replayed() {
    use std::io::{Read, Seek, SeekFrom, Write};

    for truncate in [true, false] {
        // The shortest image ends with a receipt, then an unacknowledged write.
        let image = image(0, CrashAt::UnacknowledgedTail);
        let wal_dir = image.fixture.layout.wal_dir();
        let mut reader = WalReader::open(&wal_dir, SHARD).unwrap();
        let last = reader.by_ref().map(Result::unwrap).last().unwrap();
        assert_eq!(last.lsn, image.last_acked_lsn.next());
        assert_eq!(last.kind, WalRecordKind::SpaceEncode);
        let end = reader.last_record_end_offset().unwrap();
        let segment = reader
            .segments()
            .iter()
            .find(|segment| Some(segment.segment_seq) == reader.last_record_segment_seq())
            .unwrap();
        let start = end - last.encoded_len();
        // Cut or flip a byte inside the payload while preserving the record header.
        let payload_offset = start + HEADER_LEN + last.payload.len() / 2;
        let mut file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .open(&segment.path)
            .unwrap();
        if truncate {
            file.set_len(payload_offset as u64).unwrap();
        } else {
            file.seek(SeekFrom::Start(payload_offset as u64)).unwrap();
            let mut byte = [0];
            file.read_exact(&mut byte).unwrap();
            file.seek(SeekFrom::Start(payload_offset as u64)).unwrap();
            // Flip one bit, leaving the stored checksum and length intact.
            file.write_all(&[byte[0] ^ 1]).unwrap();
        }
        file.sync_all().unwrap();
        drop(file);
        let bytes = std::fs::read(&segment.path).unwrap();
        let decode = WalRecord::decode_one(&bytes[start..]);
        if truncate {
            assert_eq!(decode.unwrap(), DecodeOutcome::Truncated);
        } else {
            assert!(matches!(decode, Err(WalRecordError::CrcMismatch { .. })));
        }

        let mut reader = WalReader::open(&wal_dir, SHARD).unwrap();
        let valid_tail = reader.by_ref().map(Result::unwrap).last().unwrap();
        assert_eq!(valid_tail.lsn, image.last_acked_lsn);

        let first = replay_all(&image.fixture);
        assert_eq!(first.next_lsn, image.last_acked_lsn.next().raw());
        let writes = state(&image);
        let receipts = assert_restored_receipts(&image);
        let second = replay_all(&image.fixture);
        assert_eq!(second.next_lsn, first.next_lsn);
        assert_eq!(second.records_replayed, first.records_replayed);
        assert_eq!(state(&image), writes);
        assert_eq!(assert_restored_receipts(&image), receipts);
    }
}

#[test]
fn replay_from_durable_lsn_restores_every_acked_write() {
    for (seed, crash) in [
        (7357, CrashAt::WalSync),
        (6234, CrashAt::Apply),
        (1203, CrashAt::ArenaFlush),
        (5416, CrashAt::Persist),
        (9401, CrashAt::CheckpointEnd),
    ] {
        let image = image(seed, crash);
        boot(&image.fixture);
        state(&image);
    }
}

#[test]
fn replaying_a_crash_image_twice_changes_nothing() {
    let image = image(9702, CrashAt::ArenaFlush);
    let first = replay_all(&image.fixture);
    let original = state(&image);
    let second = replay_all(&image.fixture);
    assert!(first.records_replayed > 1);
    assert_eq!(first.records_replayed, second.records_replayed);
    assert_eq!(state(&image), original);
}

#[test]
fn a_crash_replays_only_the_log_appended_since_the_last_checkpoint() {
    for crash in [CrashAt::WalSync, CrashAt::CheckpointWithUnappliedTail] {
        let image = image(9301, crash);
        let mut bytes = 0;
        let mut above = 0;
        for record in WalReader::open(image.fixture.layout.wal_dir(), SHARD).unwrap() {
            let record = record.unwrap();
            if record.lsn.raw() > image.durable_lsn {
                above += 1;
                bytes += record.encoded_len() as u64;
            }
        }
        let report = replay_all(&image.fixture);
        assert_eq!(report.records_skipped, image.durable_lsn);
        assert_eq!(report.records_replayed, above);
        assert!(bytes > 0);
        assert_eq!(bytes, image.since_checkpoint_bytes);
        state(&image);
    }
}

#[test]
fn a_crash_after_a_replay_checkpoint_recovers_from_it_not_from_the_last_backup() {
    // Seed zero uses the shortest prefix and tail provided by the fixture.
    let image = image(0, CrashAt::ReplayCheckpointAfterBackup);
    assert!(image.backup_durable_lsn > 0);
    assert!(image.durable_lsn > image.backup_durable_lsn);

    let report = replay_all(&image.fixture);
    assert_eq!(report.records_skipped, image.durable_lsn);
    let trailing_writes = image
        .writes
        .iter()
        .filter(|write| write.lsn.raw() > image.durable_lsn)
        .count() as u64;
    assert!(trailing_writes > 0);
    let trailing_receipts = image
        .receipts
        .iter()
        .filter(|(lsn, _)| lsn.raw() > image.durable_lsn)
        .count() as u64;
    // Recovery counts the two checkpoint markers as well as writes and their receipts.
    let checkpoint_markers = 2;
    assert_eq!(
        report.records_replayed,
        trailing_writes + trailing_receipts + checkpoint_markers
    );
    assert_eq!(state(&image).len(), image.writes.len());

    let root = image.fixture.layout.root().join(SNAPSHOTS_DIR);
    let bundles: Vec<_> = std::fs::read_dir(&root)
        .unwrap()
        .map(Result::unwrap)
        .filter(|entry| entry.file_type().unwrap().is_dir())
        .collect();
    assert_eq!(bundles.len(), 1);
    let manifest = crate::shard::snapshot_manifest::SnapshotManifest::read_from(
        &bundles[0]
            .path()
            .join(crate::shard::snapshot_manifest::MANIFEST_FILE),
    )
    .unwrap();
    assert_eq!(
        std::fs::read_to_string(root.join("snapshot-id-high-water"))
            .unwrap()
            .trim(),
        manifest.checkpoint_id.to_string(),
    );
}

#[test]
fn a_replay_checkpoint_makes_generations_durable_without_writing_a_bundle() {
    // Seed zero uses the shortest write sequence provided by the fixture.
    let image = image(0, CrashAt::ReplayCheckpointOnly);
    assert!(!image.fixture.layout.root().join(SNAPSHOTS_DIR).exists());
    let last_write = image.last_acked_lsn.raw();
    assert_eq!(image.durable_lsn, last_write);

    let records: Vec<_> = WalReader::open(image.fixture.layout.wal_dir(), SHARD)
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let (writes_and_receipts, checkpoint) =
        records.split_at(image.writes.len() + image.receipts.len());
    assert!(writes_and_receipts
        .iter()
        .filter(|record| record.kind == WalRecordKind::SpaceEncode)
        .zip(&image.writes)
        .all(|(record, write)| record.lsn == write.lsn));
    let [begin, end] = checkpoint else {
        panic!("expected exactly a checkpoint BEGIN and END");
    };
    let WalPayload::CheckpointBegin(begin) = begin.typed_payload().unwrap() else {
        panic!("missing checkpoint BEGIN");
    };
    let WalPayload::CheckpointEnd(end) = end.typed_payload().unwrap() else {
        panic!("missing checkpoint END");
    };
    assert_eq!(begin.checkpoint_id, end.checkpoint_id);
    assert_eq!(end.durable_lsn, last_write);
}

#[test]
fn a_content_hit_answer_survives_a_crash() {
    let fixture = Fixture::new();
    let source = fixture.payload_with_dedup(DIRTY_TARGET, DIRTY_TEXT, true);
    let identity = source.identity();
    let memory = fixture.memory();
    let caller = RequestCaller::from_scope(
        identity.space(),
        [7; 16],
        [8; 16],
        "replay".into(),
        brain_metadata::api_keys::bits::ENCODE,
    )
    .delegated(None);
    let query = ContentHitQuery::new(ContentHitQueryInput {
        identity,
        namespace: fixture.namespace,
        request_id: HIT_REQUEST,
        request_digest: HIT_DIGEST,
        content_hash: content_hash(DIRTY_TEXT),
        session_id: SessionId(2),
        subject: None,
        tier: caller.trust_tier(),
        has_active_schema: false,
    })
    .unwrap();
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            let stores = stores_of(&fixture);
            let metadata = stores.shared().clone();
            let checkpoint = metadata.checkpoint_durability();
            let (pin, placement, keys) =
                select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
            let (db, pin) = pin
                .with_checkpoint_durability(checkpoint.clone())
                .open_clean_pinned(CACHE)
                .unwrap();
            let wal = Wal::create(fixture.layout.wal_dir(), SHARD).await.unwrap();
            let source_lsn = wal.append(source.wal_record()).await.unwrap();
            pin.commit_encode_indexed(
                &db,
                fixture.namespace,
                placement,
                source_lsn,
                &source,
                &keys,
            )
            .unwrap();
            let begin = CheckpointBeginPayload {
                checkpoint_id: 1,
                started_at_unix_nanos: 20,
            };
            wal.append(WalRecord::from_typed(
                Lsn::ZERO,
                0,
                20,
                0,
                &WalPayload::CheckpointBegin(begin),
            ))
            .await
            .unwrap();
            metadata.note_checkpoint_begin(1, 20);
            let arena = ArenaFile::open(fixture.layout.arena(), SHARD, 128).unwrap();
            arena.msync_all().unwrap();
            checkpoint.persist().unwrap();
            drop(db);
            let end = CheckpointEndPayload {
                checkpoint_id: 1,
                durable_lsn: source_lsn.raw(),
                arena_capacity: arena.capacity_slots(),
            };
            let end_lsn = wal
                .append(WalRecord::from_typed(
                    Lsn::ZERO,
                    0,
                    21,
                    0,
                    &WalPayload::CheckpointEnd(end),
                ))
                .await
                .unwrap();
            metadata
                .record_checkpoint_end(end_lsn.raw(), 21, &end)
                .unwrap();

            let (sink, drain) = channel_wal_sink();
            let owner = Arc::new(
                SpaceOperations::new(
                    stores,
                    Some(fixture.custody.clone()),
                    sink,
                    RedbCommittedWatermark::new(),
                )
                .unwrap(),
            );
            let answer = tokio::select! {
                answer = owner.clone().content_hit(caller.clone(), query) => answer.unwrap().unwrap(),
                _ = drain.recv_async() => panic!("content hit tried to append a WAL record"),
            };
            assert_eq!(answer.memory_id(), memory);
            assert!(answer.was_deduplicated());
            assert_eq!(answer.lsn(), Lsn::ZERO);
            assert!(drain.is_empty());
            let copied = copied_fixture(&fixture);
            owner.close().await;
            wal.shutdown().await.unwrap();

            boot(&copied);
            with_target(&copied, |identity, db, _, _| {
                let read = db.read_txn().unwrap();
                let stored =
                    read_space_encode_receipt(&read, identity, copied.namespace, HIT_REQUEST)
                        .unwrap()
                        .expect("the request is bound before retry");
                assert_eq!(stored, answer);
            });
            let (sink, drain) = channel_wal_sink();
            let restarted = Arc::new(
                SpaceOperations::new(
                    stores_of(&copied),
                    Some(copied.custody.clone()),
                    sink,
                    RedbCommittedWatermark::new(),
                )
                .unwrap(),
            );
            let retry = tokio::select! {
                answer = restarted.clone().content_hit(caller, query) => answer.unwrap(),
                _ = drain.recv_async() => panic!("retry tried to append a WAL record"),
            };
            assert_eq!(retry, Some(answer));
            assert!(drain.is_empty());
            restarted.close().await;
        })
        .unwrap()
        .join()
        .unwrap();
}

#[test]
fn a_read_never_sees_a_write_before_its_log_record_is_durable() {
    let fixture = Fixture::new();
    let payload = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
    glommio::LocalExecutorBuilder::default()
        .spawn(move || async move {
            glommio::timer::timeout(Duration::from_secs(15), async move {
                let stores = stores_of(&fixture);
                let space = payload.identity().space();
                let caller = RequestCaller::from_scope(
                    space,
                    [7; 16],
                    [8; 16],
                    "replay".into(),
                    brain_metadata::api_keys::bits::ENCODE | brain_metadata::api_keys::bits::RECALL,
                ).delegated(None);
                let memory = fixture.memory();
                let request = payload.native_request_id();
                let write = Write::single(
                    WriteId::from_request(request, space),
                    space,
                    Phase::UpsertMemory {
                        source_context: None,
                        id: memory,
                        text: DIRTY_TEXT.into(),
                        vector: Some(Box::new([0.25; brain_core::VECTOR_DIM])),
                        kind: MemoryKind::Episodic,
                        salience: Salience::default(),
                        session_id: SessionId::NONE,
                        subject: None,
                        tier: caller.trust_tier(),
                        ingested_at: 100,
                        arena_slot: memory.slot(),
                        embedding_model_fp: MODEL,
                        content_hash: None,
                        deduplicate: false,
                    },
                )
                .with_namespace(fixture.namespace)
                .with_request_hash([6; 32]);
                let intent = SpaceEncodeIntent::new(
                    payload.identity(), stores.catalog(), request, write,
                ).unwrap();
                let (sink, drain) = channel_wal_sink();
                let watermark = RedbCommittedWatermark::new();
                let owner = Arc::new(SpaceOperations::new(
                    stores, Some(fixture.custody.clone()), sink, watermark.clone(),
                ).unwrap());

                let mut pending =
                    glommio::spawn_local(owner.clone().persist_encode(caller.clone(), intent));
                let append = tokio::select! {
                    message = drain.recv_async() => message.unwrap(),
                    answer = &mut pending => panic!("write answered before append: {answer:?}"),
                };
                let read = || owner.clone().memory_get(caller.clone(), MemoryGetRequest {
                    memory_id: memory.raw(),
                    act_as: None,
                });
                assert!(matches!(read().await, Err(OpError::NotFound { what: "memory", .. })));
                assert_eq!(watermark.load(), 0);

                let wal = Wal::create(fixture.layout.wal_dir(), SHARD).await.unwrap();
                let disposition = WalReplyDisposition::for_records(&append.records);
                let mut lsns = Vec::new();
                for record in append.records {
                    lsns.push(wal.append(record).await.unwrap());
                }
                disposition.complete(
                    &watermark,
                    append.reply,
                    Ok(lsns.into_iter().map(brain_storage::wal::DurableLsn::fixture).collect()),
                );
                assert_eq!(pending.await.unwrap().memory_id(), memory);
                assert!(matches!(read().await, Ok(ResponseBody::MemoryGet(row)) if row.memory.memory_id == memory.raw()));

                owner.close().await;
                wal.shutdown().await.unwrap();
                Ok(())
            }).await.unwrap();
        })
        .unwrap()
        .join()
        .unwrap();
}

/// Every memory in `live` has a pointer whose frame opens from the segments
/// `image` holds, as a restart on that image reads it.
fn assert_live_vectors_read_from_present_segments(image: &Fixture, live: &[MemoryId]) {
    let inspection = copied_fixture(image);
    let (pin, _, _) =
        select_fixture_generation(inspection.root.path(), inspection.namespace, DIRTY_TARGET);
    drop(pin.open_for_replay(CACHE).unwrap());
    with_target(&inspection, |_, db, pin, keys| {
        let read = db.read_txn().unwrap();
        let table = read.open_table(MEMORIES_TABLE).unwrap();
        for &memory in live {
            let row = table.get(memory.to_be_bytes()).unwrap().unwrap().value();
            let vector = brain_metadata::memory_frames::read_generation_memory_frame(
                pin.generation(),
                &read,
                inspection.namespace,
                &row,
                keys,
            )
            .unwrap_or_else(|error| {
                panic!("memory {memory:?} names a segment the image lacks: {error}")
            });
            assert_eq!(vector, Some([0.25; brain_core::VECTOR_DIM]));
        }
    });
}

#[test]
fn frame_reclaim_keeps_every_segment_the_durable_records_name_and_removes_orphans_once_persisted() {
    use brain_metadata::frames::reclaim_memory_frames;
    use brain_storage::frames::segment::read_tip;

    let fixture = Fixture::new();
    let template = fixture.payload(DIRTY_TARGET, DIRTY_TEXT);
    let identity = template.identity();
    let stores = stores_of(&fixture);
    let checkpoint = stores.shared().checkpoint_durability().clone();
    let (pin, placement, keys) =
        select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
    let (db, pin) = pin
        .with_checkpoint_durability(checkpoint.clone())
        .open_clean_pinned(CACHE)
        .unwrap();
    let memories: Vec<_> = (0..4).map(|index| memory(&fixture, index)).collect();
    for (index, &id) in (0_u8..).zip(&memories) {
        let payload = fixture.encode_payload(
            identity,
            &keys,
            identity.space(),
            id,
            request(index),
            &format!("orchard {index}"),
            false,
            [0.25; brain_core::VECTOR_DIM],
        );
        pin.commit_encode_indexed(
            &db,
            fixture.namespace,
            placement,
            Lsn(u64::from(index) + 1),
            &payload,
            &keys,
        )
        .unwrap();
    }
    // The first memory's frame loses its pointer: an orphan among live frames.
    let write = db.write_txn().unwrap();
    brain_metadata::memory_vector_pointer_remove(&write, memories[0]).unwrap();
    write.commit().unwrap();
    checkpoint.persist().unwrap();
    let live = &memories[1..];

    let frames = pin.generation().frame_paths().unwrap();
    let scope = RowScope::new(fixture.namespace, identity.space());
    let superseded = frames.vector_segment(read_tip(&frames).unwrap().sequence);
    let rewrite = reclaim_memory_frames(&db, scope, &frames, &keys).unwrap();
    assert!(rewrite.frames_rewritten > 0, "{rewrite:?}");

    // The moved pointers are not durable yet: a crash recovers pointers into
    // the superseded segment, so it stays.
    let pending = reclaim_memory_frames(&db, scope, &frames, &keys).unwrap();
    assert!(pending.segments_retired.is_empty(), "{pending:?}");
    assert!(superseded.is_file());
    assert_live_vectors_read_from_present_segments(&fixture, live);

    checkpoint.persist().unwrap();
    let retired = reclaim_memory_frames(&db, scope, &frames, &keys).unwrap();
    assert_eq!(retired.segments_retired.len(), 1, "{retired:?}");
    assert!(!superseded.exists());
    assert_live_vectors_read_from_present_segments(&fixture, live);
    drop((db, pin));
}

#[test]
fn generation_term_rebuild_survives_checkpoint_restore_and_repeated_replay() {
    use brain_metadata::tables::lexical_postings::{
        analyzer_fingerprint, generation_terms_cover, records_lexical_frontier,
        GenerationTermReader,
    };
    use redb::TableDefinition;

    let image = image(0, CrashAt::CheckpointWithUnappliedTail);
    let fixture = &image.fixture;
    boot(fixture);
    let analyzer = ProcessLexicalAnalyzer;
    let fingerprint = analyzer.fingerprint();
    let snapshot = fixture.root.path().join("term-records-checkpoint.redb");
    let through = with_target(fixture, |_, db, _, _| {
        let read = db.read_txn().unwrap();
        let through = records_lexical_frontier(&read, image.writes.len() as u64)
            .unwrap()
            .unwrap();
        let write = db.statement_write_txn().unwrap();
        write
            .delete_table(TableDefinition::<(), u64>::new(
                "lexical_generation_term_frontier",
            ))
            .unwrap();
        write.commit_durable().unwrap();
        assert!(!generation_terms_cover(&db.read_txn().unwrap(), fingerprint, through).unwrap());
        assert_eq!(analyzer_fingerprint(&read).unwrap(), Some(fingerprint));
        through
    });

    let assert_terms = || {
        with_target(fixture, |identity, db, _, keys| {
            let read = db.read_txn().unwrap();
            let scope = RowScope::new(fixture.namespace, identity.space());
            let texts = TextReader::open(&read, Some(keys), scope).unwrap();
            let memberships: Vec<_> = image
                .writes
                .iter()
                .flat_map(|write| {
                    let text = texts.get_string(write.memory).unwrap().unwrap();
                    let mut terms = Vec::new();
                    analyzer.terms(&text, &mut terms);
                    terms.into_iter().map(|term| (write.memory, term))
                })
                .collect();
            assert!(generation_terms_cover(&read, fingerprint, through).unwrap());
            let reader = GenerationTermReader::after_recount(
                &read,
                scope,
                keys,
                fingerprint,
                through,
                memberships
                    .iter()
                    .map(|(memory, term)| (*memory, term.as_str())),
            )
            .unwrap();
            assert_eq!(
                reader.document_frequency("orchard").unwrap(),
                image.writes.len() as u64
            );
        })
    };

    boot(fixture);
    assert_terms();
    let records_path = with_target(fixture, |identity, db, _, _| {
        db.checkpoint_durability()
            .capture_store(db.path(), &snapshot)
            .unwrap();
        brain_storage::SpaceGenerationPaths::new(fixture.layout.root(), &fixture.paths, identity)
            .unwrap()
            .records()
            .to_path_buf()
    });
    std::fs::copy(&snapshot, records_path).unwrap();
    let (pin, _, _) =
        select_fixture_generation(fixture.root.path(), fixture.namespace, DIRTY_TARGET);
    drop(pin.open_for_replay(CACHE).unwrap());
    assert_terms();
    for _ in 0..2 {
        replay_all(fixture);
        boot(fixture);
        assert_terms();
    }
}
