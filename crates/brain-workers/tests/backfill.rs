//! Backfill worker integration tests over exact-space records files.

use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use brain_core::{
    BackfillRange, BackfillRequest, ExtractorId, MemoryId, MemoryKind, NamespaceId, SessionId,
    SpaceId,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::tables::entity_mention::{MintingFixtureKeys, FIXTURE_SUBJECT};
use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
use brain_metadata::tables::worker_checkpoints::{self, CheckpointSubject, WorkerCheckpointRow};
use brain_metadata::{
    MetadataDb, RowScope, SpacePlacements, BACKFILL_DRY_RUN_WORKER_ID, BACKFILL_WORKER_ID,
};
use brain_ops::RealWriterHandle;
use brain_planner::SharedMetadataDb;
use brain_storage::layout::SpaceGenerationPaths;
use brain_storage::wal::payload::BackfillPayload;
use brain_workers::test_support::{executor_over, provision_placements, shard_parts};
use brain_workers::workers::backfill::{
    BackfillNext, BackfillOwner, BackfillStep, BackfillWorker, MAX_ATTEMPTS_PER_ITEM,
};
use brain_workers::{Worker, WorkerConfig, WorkerContext, WorkerError, WorkerKind};

const SPACES: [u8; 2] = [1, 2];
const MEMORIES_PER_SPACE: u64 = 6;

struct NopDispatcher;
impl Dispatcher for NopDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}

struct RecordsOwner {
    namespace: NamespaceId,
    records: [SharedMetadataDb; 2],
    writer: Arc<RealWriterHandle>,
}

impl BackfillOwner for RecordsOwner {
    fn backfill_next(
        &self,
        namespace: NamespaceId,
        space: SpaceId,
        step: BackfillStep,
    ) -> Pin<Box<dyn Future<Output = Result<BackfillNext, WorkerError>> + '_>> {
        assert_eq!(namespace, self.namespace);
        let index = SPACES.iter().position(|&id| space == space_id(id)).unwrap();
        let records = self.records[index].clone();
        Box::pin(async move {
            self.writer
                .run_frame_reclaim_job(move || {
                    let as_worker_error = |error: &dyn std::fmt::Display| {
                        WorkerError::Ops(format!("fixture backfill: {error}"))
                    };
                    let scope = RowScope::from_bytes(namespace.raw(), space.0.into_bytes());
                    let read = records.read_txn().map_err(|e| as_worker_error(&e))?;
                    let visit = MetadataDb::preview_backfill(
                        &read,
                        scope,
                        step.after,
                        step.last,
                        &step.extractor_ids,
                        step.mode,
                    )
                    .map_err(|e| as_worker_error(&e))?;
                    drop(read);
                    let Some(mut visit) = visit else {
                        return Ok(BackfillNext::Finished);
                    };
                    if visit.writes {
                        let payload = BackfillPayload::new(
                            namespace,
                            space,
                            visit.memory_id,
                            step.extractor_ids,
                            step.mode,
                        )
                        .map_err(|e| as_worker_error(&e))?;
                        let txn = records.write_txn().map_err(|e| as_worker_error(&e))?;
                        visit.pairs =
                            MetadataDb::apply_backfill(&txn, scope, &payload, now_unix_nanos())
                                .map_err(|e| as_worker_error(&e))?;
                        txn.commit().map_err(|e| as_worker_error(&e))?;
                    }
                    Ok(BackfillNext::Visit(visit))
                })
                .await
                .map_err(|error| WorkerError::Ops(format!("fixture backfill job: {error}")))?
        })
    }
}

struct Fixture {
    ctx: WorkerContext,
    owner: Rc<RecordsOwner>,
}

impl Fixture {
    fn provision(root: &Path) -> Self {
        Self::open(root, None)
    }

    fn reopen(root: &Path, namespace: NamespaceId) -> Self {
        Self::open(root, Some(namespace))
    }

    fn open(root: &Path, existing: Option<NamespaceId>) -> Self {
        let parts = shard_parts(root);
        let namespace =
            existing.unwrap_or_else(|| provision_placements!(root, &parts.stores, SPACES));
        let paths = parts.stores.catalog().lookup(namespace).unwrap();
        let control = parts.stores.get(namespace).unwrap();
        let placements =
            SpacePlacements::new(control.db(), paths.uuid(), std::num::NonZeroU64::MIN).unwrap();
        let records = SPACES.map(|id| {
            let placement = placements.lookup(space_id(id)).unwrap().unwrap();
            let generation =
                SpaceGenerationPaths::new(root, &paths, placement.intent().identity()).unwrap();
            let records = Arc::new(
                MetadataDb::open(generation.records())
                    .unwrap()
                    .with_entity_keys(Arc::new(MintingFixtureKeys::new())),
            );
            if existing.is_none() {
                seed_memories(&records, namespace, id);
            }
            records
        });
        let writer = Arc::new(RealWriterHandle::new(
            parts.stores.clone(),
            parts.hnsw_writer,
        ));
        let executor = executor_over(
            &parts.stores,
            parts.index,
            Arc::new(NopDispatcher),
            writer.clone(),
        );
        Self {
            ctx: WorkerContext {
                ops: Rc::new(
                    brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor),
                ),
                shutdown: Arc::new(AtomicBool::new(false)),
            },
            owner: Rc::new(RecordsOwner {
                namespace,
                records,
                writer,
            }),
        }
    }

    fn worker(&self, batch: usize) -> BackfillWorker {
        BackfillWorker::new(self.owner.writer.clone(), self.owner.clone()).with_config(
            WorkerConfig {
                batch_size: batch,
                ..WorkerConfig::defaults_for(WorkerKind::Backfill)
            },
        )
    }

    async fn cycle(&self, worker: &BackfillWorker) -> usize {
        worker.run_cycle(&self.ctx).await.unwrap()
    }

    async fn next_batch(&self, worker: &BackfillWorker) -> usize {
        for _ in 0..16 {
            let count = self.cycle(worker).await;
            if count != 0 || !worker.progress().running {
                return count;
            }
        }
        panic!("backfill did not advance");
    }

    async fn finish(&self, worker: &BackfillWorker) {
        for _ in 0..32 {
            self.cycle(worker).await;
            if !worker.progress().running {
                return;
            }
        }
        panic!("backfill did not finish");
    }

    fn count_completed(&self, worker_id: &'static str, extractors: &[ExtractorId]) -> u64 {
        self.owner
            .records
            .iter()
            .zip(SPACES)
            .map(|(records, space)| {
                ids(space)
                    .flat_map(|id| extractors.iter().map(move |ext| (id, ext)))
                    .filter(|(id, ext)| checkpoint_completed(records, worker_id, *id, ext.raw()))
                    .count() as u64
            })
            .sum()
    }
}

fn space_id(id: u8) -> SpaceId {
    SpaceId::from([id; 16])
}

fn ids(space: u8) -> impl Iterator<Item = MemoryId> {
    let offset = u64::from(space - 1) * MEMORIES_PER_SPACE;
    (offset + 1..=offset + MEMORIES_PER_SPACE).map(|slot| MemoryId::from_raw(slot.into()))
}

fn seed_memories(db: &MetadataDb, namespace: NamespaceId, space: u8) {
    let txn = db.write_txn().unwrap();
    {
        let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
        let subject = MemorySubject::new(FIXTURE_SUBJECT).unwrap();
        for id in ids(space) {
            let row = MemoryMetadata::new_active(
                id,
                namespace,
                space_id(space),
                SessionId(1),
                id.raw().try_into().unwrap(),
                1,
                Some(subject),
                brain_core::TrustTier::Observed,
                MemoryKind::Episodic,
                [0; 16],
                1.0,
                16,
                now_unix_nanos(),
            );
            rows.insert(id.to_be_bytes(), row).unwrap();
        }
        txn.open_table(worker_checkpoints::WORKER_CHECKPOINTS_TABLE)
            .unwrap();
    }
    txn.commit().unwrap();
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

fn item_key(id: MemoryId, ext: u32) -> CheckpointSubject {
    CheckpointSubject::MemoryExtractor {
        memory: id.to_be_bytes(),
        extractor_id: ext,
    }
}

fn checkpoint(
    db: &MetadataDb,
    worker_id: &'static str,
    id: MemoryId,
    ext: u32,
) -> Option<WorkerCheckpointRow> {
    worker_checkpoints::get(&db.read_txn().unwrap(), worker_id, &item_key(id, ext)).unwrap()
}

fn checkpoint_completed(db: &MetadataDb, worker_id: &'static str, id: MemoryId, ext: u32) -> bool {
    checkpoint(db, worker_id, id, ext).is_some_and(|row| row.is_completed())
}

fn id_range(start: MemoryId, end: MemoryId) -> BackfillRange {
    BackfillRange::ById { start, end }
}

fn assert_all_pairs_completed(
    db: &MetadataDb,
    ids: &[MemoryId],
    extractors: &[ExtractorId],
    label: &str,
) {
    for &id in ids {
        for ext in extractors {
            assert!(
                checkpoint_completed(db, BACKFILL_WORKER_ID, id, ext.raw()),
                "{id:?} / {ext:?} [{label}]"
            );
        }
    }
}

fn glommio_run<F, Fut, T>(f: F) -> T
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = T> + 'static,
    T: Send + 'static,
{
    glommio::LocalExecutorBuilder::default()
        .name("backfill-test")
        .spawn(move || async move { f().await })
        .expect("spawn glommio test executor")
        .join()
        .expect("test executor join")
}

/// Deterministic splitmix64 PRNG. Seeded so a chaos scenario replays
/// byte-for-byte — a green run stays green; a failure reproduces from the
/// printed seed. No external `rand` dependency, no wall-clock, no
/// thread-scheduling non-determinism.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in `[lo, hi]` (inclusive). `lo <= hi`.
    fn range(&mut self, lo: usize, hi: usize) -> usize {
        lo + (self.next_u64() as usize % (hi - lo + 1))
    }
}

// ===========================================================================
// Tests.
// ===========================================================================

#[test]
fn memories_reextract_backfill() {
    use brain_metadata::tables::extractor_audit::{
        pipeline_audit_entry, pipeline_status, record_extracted, ExtractorItemCounts,
        ExtractorPipelineAuditEntry,
    };
    use brain_metadata::{extraction_queue_drain, DerivationRequeueOutcome, WriteKey};

    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::provision(dir.path());
        let namespace = fixture.owner.namespace;
        let metadata = &fixture.owner.records[0];
        let ids: Vec<_> = ids(1).take(5).collect();
        let failed = ids[0];
        let extracted = ids[1];
        let forgotten = ids[2];
        let skipped = ids[3];
        let scope = RowScope::from_bytes(namespace.raw(), [1; 16]);
        let wrong_space = RowScope::from_bytes(namespace.raw(), [2; 16]);

        let txn = metadata.write_txn().unwrap();
        for (id, status) in [
            (failed, pipeline_status::FAILURE),
            (extracted, pipeline_status::SUCCESS),
            (skipped, pipeline_status::SKIPPED),
        ] {
            record_extracted(
                &txn,
                &ExtractorPipelineAuditEntry::new(
                    id,
                    1,
                    status,
                    String::new(),
                    0,
                    0,
                    0,
                    ExtractorItemCounts::zero(),
                    0,
                ),
            )
            .unwrap();
        }
        {
            use redb::ReadableTable;
            let mut rows = txn.open_table(MEMORIES_TABLE).unwrap();
            let mut row = rows.get(forgotten.to_be_bytes()).unwrap().unwrap().value();
            row.set_flag(brain_metadata::tables::memory::flags::ACTIVE, false);
            rows.insert(forgotten.to_be_bytes(), row).unwrap();
        }
        assert_eq!(
            MetadataDb::apply_backfill_candidate(&txn, wrong_space, failed, 2).unwrap(),
            DerivationRequeueOutcome::MemoryNotFound,
        );
        let DerivationRequeueOutcome::Selected(classified) =
            MetadataDb::apply_backfill_candidate(&txn, scope, forgotten, 2).unwrap()
        else {
            panic!("forgotten memory exists in its scope");
        };
        assert!(classified.memory().unwrap().is_forgotten());
        txn.commit().unwrap();

        let interrupted = metadata.write_txn().unwrap();
        let DerivationRequeueOutcome::Selected(staged) =
            MetadataDb::apply_backfill_candidate(&interrupted, scope, failed, 3).unwrap()
        else {
            panic!("failed memory exists in its scope");
        };
        assert!(staged.memory().unwrap().is_queued());
        interrupted.abort().unwrap();
        assert!(extraction_queue_drain(&metadata.read_txn().unwrap(), 20)
            .unwrap()
            .is_empty());
        assert!(!checkpoint_completed(
            metadata,
            BACKFILL_WORKER_ID,
            failed,
            1
        ));

        let request = BackfillRequest::new(
            id_range(ids[0], ids[4]),
            vec![ExtractorId(1), ExtractorId(2)],
        );
        let worker = fixture.worker(1);
        worker.submit(request.clone());
        assert_eq!(fixture.next_batch(&worker).await, 2);
        let first_queue = extraction_queue_drain(&metadata.read_txn().unwrap(), 20).unwrap();
        assert_eq!(first_queue.len(), 1);
        assert_eq!(first_queue[0].0, failed);
        assert_all_pairs_completed(metadata, &[failed], &request.extractor_ids, "first cycle");
        let progress = worker.progress();
        assert_eq!(progress.completed, 2);
        assert_eq!(progress.failed, 0);
        assert_eq!(progress.skipped_already_completed, 0);
        assert_eq!(progress.last_processed_memory_id, Some(failed));
        assert!(pipeline_audit_entry(&metadata.read_txn().unwrap(), failed)
            .unwrap()
            .is_none());
        // Resume a memory with one durable pair and one pending pair.
        let txn = metadata.write_txn().unwrap();
        let DerivationRequeueOutcome::Selected(partial) =
            MetadataDb::apply_backfill_candidate(&txn, scope, skipped, 4).unwrap()
        else {
            panic!("skipped memory exists in its scope");
        };
        assert_eq!(partial.newly_queued, vec![skipped]);
        worker_checkpoints::mark_completed(&txn, BACKFILL_WORKER_ID, &item_key(skipped, 1), 4)
            .unwrap();
        txn.commit().unwrap();
        drop(worker);
        drop(fixture);

        let fixture = Fixture::reopen(dir.path(), namespace);
        let metadata = &fixture.owner.records[0];
        assert_all_pairs_completed(metadata, &[failed], &request.extractor_ids, "after reopen");

        assert!(!checkpoint_completed(
            metadata,
            BACKFILL_WORKER_ID,
            skipped,
            2
        ));

        let resumed = fixture.worker(1);
        resumed.submit(request.clone());
        fixture.finish(&resumed).await;
        let read = metadata.read_txn().unwrap();
        let queue = extraction_queue_drain(&read, 20).unwrap();
        assert_eq!(queue.len(), 4);
        assert!(queue.contains(&first_queue[0]));
        assert!(queue.contains(&(skipped, 4)));
        let prior_pair = worker_checkpoints::get(&read, BACKFILL_WORKER_ID, &item_key(skipped, 1))
            .unwrap()
            .unwrap();
        assert_eq!(prior_pair.completed_at_unix_nanos, 4);
        assert!(queue.iter().any(|(id, _)| *id == extracted));
        assert!(queue.iter().all(|(id, _)| *id != forgotten));
        assert_eq!(
            pipeline_audit_entry(&read, extracted)
                .unwrap()
                .unwrap()
                .status,
            pipeline_status::SUCCESS
        );
        assert!(pipeline_audit_entry(&read, skipped).unwrap().is_none());
        drop(read);
        let progress = resumed.progress();
        assert_all_pairs_completed(metadata, &ids, &request.extractor_ids, "after resume");
        assert_eq!(progress.completed, 5);
        assert_eq!(progress.failed, 0);
        assert_eq!(progress.skipped_already_completed, 5);
        assert_eq!(progress.last_processed_memory_id, ids.last().copied());
        let positioned = MemoryId::from_raw(6);
        let txn = metadata.write_txn().unwrap();
        let DerivationRequeueOutcome::Selected(first) = MetadataDb::apply_positioned_reextract(
            &txn,
            scope,
            positioned,
            WriteKey::new(41, 0),
            41,
        )
        .unwrap() else {
            panic!("memory exists in its scope");
        };
        assert_eq!(first.newly_queued, vec![positioned]);
        assert_eq!(first.memory().unwrap().write_lsn(), Some(41));
        txn.commit().unwrap();
        let txn = metadata.write_txn().unwrap();
        let DerivationRequeueOutcome::Selected(retry) = MetadataDb::apply_positioned_reextract(
            &txn,
            scope,
            positioned,
            WriteKey::new(42, 0),
            42,
        )
        .unwrap() else {
            panic!("memory exists in its scope");
        };
        assert!(retry.newly_queued.is_empty());
        assert_eq!(retry.memory().unwrap().write_lsn(), Some(41));
        txn.commit().unwrap();
        assert_eq!(
            MetadataDb::preview_positioned_reextract(
                &metadata.read_txn().unwrap(),
                scope,
                positioned
            )
            .unwrap(),
            DerivationRequeueOutcome::Selected(retry),
        );
    });
}

#[test]
fn memories_backfill_audited_rerun() {
    use brain_metadata::extraction_queue_drain;
    use brain_metadata::tables::extractor_audit::{
        pipeline_audit_entry, pipeline_status, record_extracted, ExtractorItemCounts,
        ExtractorPipelineAuditEntry,
    };
    use brain_metadata::tables::memory_payload::put_text_self_scoped;
    use brain_workers::workers::extractor::drain_fixture_records;
    use brain_workers::{ExtractorKnobs, ExtractorWorker};

    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let mut fixture = Fixture::provision(dir.path());
        let namespace = fixture.owner.namespace;
        for (id, force_rerun) in ids(1).take(2).zip([false, true]) {
            let metadata = &fixture.owner.records[0];
            let txn = metadata.write_txn().unwrap();
            let scope = brain_metadata::tables::memory_payload::keying_of_row_in_write(&txn, id)
                .unwrap()
                .scope();
            let keys = metadata.subject_keys(scope);
            put_text_self_scoped(
                &txn,
                keys.as_deref().map(|keys| keys as _),
                id,
                b"operator rerun fixture",
            )
            .unwrap();
            let original_audit_time = 1;
            record_extracted(
                &txn,
                &ExtractorPipelineAuditEntry::new(
                    id,
                    original_audit_time,
                    pipeline_status::SUCCESS,
                    String::new(),
                    0,
                    0,
                    0,
                    ExtractorItemCounts::zero(),
                    0,
                ),
            )
            .unwrap();
            txn.commit().unwrap();

            let worker = fixture.worker(16);
            worker.submit(BackfillRequest::new(
                BackfillRange::ById { start: id, end: id },
                vec![ExtractorId(1)],
            ));
            fixture.finish(&worker).await;
            assert_eq!(worker.progress().completed, 1);
            drop(worker);
            drop(fixture);

            fixture = Fixture::reopen(dir.path(), namespace);
            let metadata = &fixture.owner.records[0];
            assert!(checkpoint_completed(metadata, BACKFILL_WORKER_ID, id, 1));
            {
                let read = metadata.read_txn().unwrap();
                let queue = extraction_queue_drain(&read, 10).unwrap();
                assert_eq!(queue.len(), 1);
                assert_eq!(queue[0].0, id);
                let audit = pipeline_audit_entry(&read, id).unwrap().unwrap();
                assert_eq!(audit.status, pipeline_status::SUCCESS);
                assert_eq!(audit.extracted_at_unix_nanos, original_audit_time);
            }

            let (_tx, rx) = flume::bounded(1);
            let extractor = ExtractorWorker::new(rx);
            let extractor = if force_rerun {
                extractor.with_knobs(ExtractorKnobs {
                    skip_already_extracted: false,
                    ..ExtractorKnobs::default()
                })
            } else {
                extractor
            };
            assert_eq!(
                drain_fixture_records(&extractor, &fixture.ctx, metadata)
                    .await
                    .unwrap(),
                1
            );
            let read = metadata.read_txn().unwrap();
            assert!(extraction_queue_drain(&read, 10).unwrap().is_empty());
            let audit = pipeline_audit_entry(&read, id).unwrap().unwrap();
            if force_rerun {
                assert!(audit.extracted_at_unix_nanos > original_audit_time);
            } else {
                assert_eq!(audit.extracted_at_unix_nanos, original_audit_time);
                assert_eq!(audit.status, pipeline_status::SUCCESS);
            }
        }
    });
}

fn dry_run(extractors: &[ExtractorId]) -> BackfillRequest {
    BackfillRequest::new(BackfillRange::All, extractors.to_vec()).dry_run()
}

#[test]
fn processes_all_seeded_memories() {
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::provision(dir.path());
        let worker = fixture.worker(4);
        let extractors = [ExtractorId(1)];
        worker.submit(dry_run(&extractors));
        fixture.finish(&worker).await;
        assert_eq!(worker.progress().completed, 12);
        assert_eq!(worker.progress().failed, 0);
        assert_eq!(
            fixture.count_completed(BACKFILL_DRY_RUN_WORKER_ID, &extractors),
            12
        );
    });
}

#[test]
fn resumes_after_restart_without_dup_or_skip() {
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::provision(dir.path());
        let namespace = fixture.owner.namespace;
        let extractors = [ExtractorId(1)];
        let request = dry_run(&extractors);
        let worker = fixture.worker(1);
        worker.submit(request.clone());
        assert_eq!(fixture.next_batch(&worker).await, 1);
        assert_eq!(fixture.next_batch(&worker).await, 1);
        assert!(worker.progress().running);
        assert_eq!(worker.progress().completed, 2);
        assert_eq!(
            fixture.count_completed(BACKFILL_DRY_RUN_WORKER_ID, &extractors),
            2
        );
        drop(worker);
        drop(fixture);

        let fixture = Fixture::reopen(dir.path(), namespace);
        let worker = fixture.worker(2);
        worker.submit(request);
        fixture.finish(&worker).await;
        assert_eq!(worker.progress().completed, 10);
        assert_eq!(worker.progress().skipped_already_completed, 2);
        assert_eq!(
            fixture.count_completed(BACKFILL_DRY_RUN_WORKER_ID, &extractors),
            12
        );
    });
}

#[test]
fn cancel_stops_run_within_a_cycle() {
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::provision(dir.path());
        let extractors = [ExtractorId(1)];
        let worker = fixture.worker(1);
        let run = worker.submit(dry_run(&extractors));
        assert_eq!(fixture.next_batch(&worker).await, 1);
        assert!(worker.progress().running);
        assert!(worker.cancel(run));
        assert_eq!(fixture.cycle(&worker).await, 0);
        assert!(!worker.progress().running);
        assert_eq!(worker.progress().completed, 1);
        assert_eq!(
            fixture.count_completed(BACKFILL_DRY_RUN_WORKER_ID, &extractors),
            1
        );
    });
}

#[test]
fn batch_boundary_processes_all_extractors_of_a_memory() {
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::provision(dir.path());
        let worker = fixture.worker(2);
        let id = ids(1).next().unwrap();
        let extractors = vec![ExtractorId(1), ExtractorId(2), ExtractorId(3)];
        worker.submit(BackfillRequest::new(id_range(id, id), extractors.clone()).dry_run());
        assert_eq!(fixture.next_batch(&worker).await, 3);
        fixture.finish(&worker).await;
        assert_eq!(worker.progress().completed, 3);
        assert_eq!(
            fixture.count_completed(BACKFILL_DRY_RUN_WORKER_ID, &extractors),
            3
        );
    });
}

#[test]
fn permanently_failed_item_is_counted_failed_not_skipped() {
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::provision(dir.path());
        let records = &fixture.owner.records[0];
        let id = ids(1).next().unwrap();
        let key = item_key(id, 1);
        let txn = records.write_txn().unwrap();
        for _ in 0..MAX_ATTEMPTS_PER_ITEM {
            worker_checkpoints::mark_failed(&txn, BACKFILL_WORKER_ID, &key, "fixture failure", 1)
                .unwrap();
        }
        txn.commit().unwrap();
        let failed = checkpoint(records, BACKFILL_WORKER_ID, id, 1).unwrap();
        assert!(failed.is_failed());
        assert_eq!(failed.attempts, MAX_ATTEMPTS_PER_ITEM);

        let worker = fixture.worker(2);
        let extractors = [ExtractorId(1)];
        worker.submit(BackfillRequest::new(
            BackfillRange::All,
            extractors.to_vec(),
        ));
        fixture.finish(&worker).await;
        let progress = worker.progress();
        assert_eq!(progress.failed, 1);
        assert_eq!(progress.skipped_already_completed, 0);
        assert_eq!(progress.completed, 11);
        assert_eq!(fixture.count_completed(BACKFILL_WORKER_ID, &extractors), 11);
        assert_eq!(
            checkpoint(records, BACKFILL_WORKER_ID, id, 1)
                .unwrap()
                .attempts,
            MAX_ATTEMPTS_PER_ITEM
        );
    });
}

#[test]
fn idle_worker_run_cycle_is_a_noop() {
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::provision(dir.path());
        let worker = fixture.worker(2);
        assert_eq!(worker.kind(), WorkerKind::Backfill);
        assert_eq!(fixture.cycle(&worker).await, 0);
        assert!(!worker.progress().running);
        assert_eq!(
            fixture.count_completed(BACKFILL_DRY_RUN_WORKER_ID, &[ExtractorId(1)]),
            0
        );
    });
}

#[test]
fn dry_run_checkpoints_use_dry_run_id_in_space_records() {
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::provision(dir.path());
        let worker = fixture.worker(4);
        let id = ids(1).next().unwrap();
        worker.submit(BackfillRequest::new(id_range(id, id), vec![ExtractorId(1)]).dry_run());
        fixture.finish(&worker).await;
        let records = &fixture.owner.records[0];
        assert!(checkpoint_completed(records, "backfill.dry_run", id, 1));
        assert!(checkpoint(records, BACKFILL_WORKER_ID, id, 1).is_none());
        assert!(
            brain_metadata::extraction_queue_drain(&records.read_txn().unwrap(), 12)
                .unwrap()
                .is_empty()
        );
    });
}

#[test]
fn chaos_exactly_once_under_repeated_interruption() {
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let mut fixture = Fixture::provision(dir.path());
        let namespace = fixture.owner.namespace;
        for (first, extractor_count, batch, seed) in
            [(1, 1, 2, 1), (2, 2, 3, 2), (4, 3, 4, 3), (7, 4, 2, 4)]
        {
            let extractors: Vec<_> = (first..first + extractor_count).map(ExtractorId).collect();
            let total = 12 * u64::from(extractor_count);
            let request = dry_run(&extractors);
            let mut rng = Rng::new(seed);
            let mut completed = 0;
            let mut previous = 0;
            for _ in 0..8 {
                let worker = fixture.worker(batch);
                worker.submit(request.clone());
                for _ in 0..rng.range(1, 3) {
                    fixture.cycle(&worker).await;
                }
                completed += worker.progress().completed;
                let durable = fixture.count_completed(BACKFILL_DRY_RUN_WORKER_ID, &extractors);
                assert!((previous..=total).contains(&durable), "seed {seed}");
                assert_eq!(completed, durable, "seed {seed}");
                previous = durable;
                drop(worker);
                drop(fixture);
                fixture = Fixture::reopen(dir.path(), namespace);
            }
            let worker = fixture.worker(batch);
            worker.submit(request);
            fixture.finish(&worker).await;
            assert_eq!(
                completed + worker.progress().completed,
                total,
                "seed {seed}"
            );
            assert_eq!(
                fixture.count_completed(BACKFILL_DRY_RUN_WORKER_ID, &extractors),
                total,
                "seed {seed}"
            );
        }
    });
}

#[test]
fn chaos_crash_mid_memory_completes_all_extractors_on_resume() {
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let mut fixture = Fixture::provision(dir.path());
        let namespace = fixture.owner.namespace;
        for (first, extractor_count, batch, pre) in
            [(1, 3, 2, 1), (4, 3, 2, 2), (7, 4, 3, 1), (11, 4, 2, 3)]
        {
            let id = ids(1).next().unwrap();
            let txn = fixture.owner.records[0].write_txn().unwrap();
            for ext in first..first + pre {
                worker_checkpoints::mark_completed(
                    &txn,
                    BACKFILL_DRY_RUN_WORKER_ID,
                    &item_key(id, ext),
                    1,
                )
                .unwrap();
            }
            txn.commit().unwrap();
            drop(fixture);

            fixture = Fixture::reopen(dir.path(), namespace);
            let extractors: Vec<_> = (first..first + extractor_count).map(ExtractorId).collect();
            let total = 12 * u64::from(extractor_count);
            let worker = fixture.worker(batch);
            worker.submit(dry_run(&extractors));
            fixture.finish(&worker).await;
            assert_eq!(worker.progress().skipped_already_completed, u64::from(pre));
            assert_eq!(worker.progress().completed, total - u64::from(pre));
            assert_eq!(
                fixture.count_completed(BACKFILL_DRY_RUN_WORKER_ID, &extractors),
                total
            );
        }
    });
}

#[test]
fn chaos_cancel_then_resubmit_resumes_remaining_pairs() {
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::provision(dir.path());
        let extractors = [ExtractorId(1), ExtractorId(2)];
        let request = dry_run(&extractors);
        let worker = fixture.worker(2);
        let run = worker.submit(request.clone());
        assert_eq!(fixture.next_batch(&worker).await, 2);
        assert_eq!(fixture.next_batch(&worker).await, 2);
        assert!(worker.progress().running);
        assert!(worker.cancel(run));
        assert_eq!(fixture.cycle(&worker).await, 0);
        assert!(!worker.progress().running);
        assert_eq!(worker.progress().completed, 4);
        assert_eq!(
            fixture.count_completed(BACKFILL_DRY_RUN_WORKER_ID, &extractors),
            4
        );
        worker.submit(request);
        fixture.finish(&worker).await;
        assert_eq!(worker.progress().completed, 20);
        assert_eq!(worker.progress().skipped_already_completed, 4);
        assert_eq!(
            fixture.count_completed(BACKFILL_DRY_RUN_WORKER_ID, &extractors),
            24
        );
    });
}

#[test]
fn memories_backfill_skips_other_spaces_memory() {
    glommio_run(|| async {
        let dir = tempfile::tempdir().unwrap();
        let fixture = Fixture::provision(dir.path());
        let worker = fixture.worker(3);
        let ext = [ExtractorId(1), ExtractorId(2)];
        let start = ids(1).next().unwrap();
        let end = ids(2).last().unwrap();
        worker.submit(BackfillRequest::new(id_range(start, end), ext.to_vec()));
        fixture.finish(&worker).await;
        assert_eq!(worker.progress().completed, 24);
        assert_eq!(worker.progress().skipped_already_completed, 0);
        assert_eq!(worker.progress().failed, 0);
        for (index, &space) in SPACES.iter().enumerate() {
            for id in ids(space) {
                for extractor in ext {
                    assert!(checkpoint_completed(
                        &fixture.owner.records[index],
                        BACKFILL_WORKER_ID,
                        id,
                        extractor.raw()
                    ));
                    assert!(checkpoint(
                        &fixture.owner.records[1 - index],
                        BACKFILL_WORKER_ID,
                        id,
                        extractor.raw()
                    )
                    .is_none());
                }
            }
        }
    });
}
