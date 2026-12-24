use super::*;
use brain_metadata::read_space_encode_receipt;
use brain_storage::layout::SNAPSHOTS_DIR;

use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_ops::writer::channel_wal_sink;
use brain_ops::RedbCommittedWatermark;
use brain_protocol::ops::memory::MemoryGetRequest;
use brain_workers::{CheckpointSource, SnapshotSource};
use std::cell::RefCell;
use std::rc::Rc;

use crate::shard::adapters::ShardSnapshotSource;
use crate::shard::space_operations::{ContentHitQuery, ContentHitQueryInput, SpaceOperations};
use crate::shard::WalReplyDisposition;

#[derive(Clone, Copy, Debug)]
enum CrashAt {
    WalSync,
    Apply,
    Watermark,
    Persist,
    CheckpointEnd,
    CheckpointWithUnappliedTail,
    ReplayCheckpointAfterBackup,
    ReplayCheckpointOnly,
}

struct WritePosition {
    request: RequestId,
    memory: MemoryId,
    lsn: Lsn,
}

struct CrashImage {
    fixture: Fixture,
    writes: Vec<WritePosition>,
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
            let mut first_checkpoint = 0;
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
                if index + 1 == prefix && !matches!(crash, CrashAt::ReplayCheckpointOnly) {
                    snapshots.take_snapshot().await.unwrap();
                    first_checkpoint = MetadataSink::durable_lsn(metadata.as_ref());
                    assert_eq!(first_checkpoint, lsn.raw());
                }
                if index + 1 == replay_prefix
                    && matches!(crash, CrashAt::ReplayCheckpointAfterBackup)
                {
                    snapshots.checkpoint().await.unwrap();
                }
            }

            if matches!(
                crash,
                CrashAt::Watermark | CrashAt::Persist | CrashAt::CheckpointEnd
            ) {
                let begin = WalPayload::CheckpointBegin(CheckpointBeginPayload {
                    checkpoint_id: 2,
                    started_at_unix_nanos: 20,
                });
                wal.borrow()
                    .as_ref()
                    .unwrap()
                    .append(WalRecord::from_typed(Lsn::ZERO, 0, 20, 0, &begin))
                    .await
                    .unwrap();
                metadata.note_checkpoint_begin(2, 20);
                arena.borrow().msync_all().unwrap();
                let sampled = watermark.load();
                if matches!(crash, CrashAt::Persist | CrashAt::CheckpointEnd) {
                    checkpoint.persist().unwrap();
                }
                if matches!(crash, CrashAt::CheckpointEnd) {
                    let end = CheckpointEndPayload {
                        checkpoint_id: 2,
                        durable_lsn: sampled,
                        arena_capacity: 128,
                    };
                    let end_lsn = wal
                        .borrow()
                        .as_ref()
                        .unwrap()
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
            let durable_lsn = MetadataSink::durable_lsn(metadata.as_ref());
            assert_eq!(
                durable_lsn,
                match crash {
                    CrashAt::CheckpointEnd | CrashAt::ReplayCheckpointOnly =>
                        writes.last().unwrap().lsn.raw(),
                    CrashAt::ReplayCheckpointAfterBackup =>
                        writes[usize::from(replay_prefix - 1)].lsn.raw(),
                    CrashAt::CheckpointWithUnappliedTail => writes[writes.len() - 2].lsn.raw(),
                    _ => first_checkpoint,
                }
            );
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
            let wal = wal.borrow_mut().take().unwrap();
            wal.shutdown().await.unwrap();
            drop(db);
            CrashImage {
                fixture: copied,
                writes,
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
        Some(fixture.custody.clone()),
        &quarantine,
        REPAIR_CAPACITY,
    )
    .unwrap();
    report.unwrap()
}

fn state(image: &CrashImage) -> Vec<(SpaceEncodeReceipt, brain_metadata::VectorPointer)> {
    let fixture = &image.fixture;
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
fn replay_from_durable_lsn_restores_every_acked_write() {
    for (seed, crash) in [
        (7357, CrashAt::WalSync),
        (6234, CrashAt::Apply),
        (1203, CrashAt::Watermark),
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
    let image = image(9702, CrashAt::Watermark);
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
    // Recovery counts the two checkpoint markers as well as the trailing writes.
    let checkpoint_markers = 2;
    assert_eq!(
        report.records_replayed,
        trailing_writes + checkpoint_markers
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
    let last_write = image.writes.last().unwrap().lsn.raw();
    assert_eq!(image.durable_lsn, last_write);

    let records: Vec<_> = WalReader::open(image.fixture.layout.wal_dir(), SHARD)
        .unwrap()
        .map(Result::unwrap)
        .collect();
    let (writes, checkpoint) = records.split_at(image.writes.len());
    assert!(writes
        .iter()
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
                disposition.complete(&watermark, append.reply, Ok(lsns));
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
