//! Slot reclaim and namespace purge remove persisted HyPE question vectors.
//! HyPE admission serializes these jobs with question publication and restore.

#[cfg(panic = "unwind")]
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use brain_core::{MemoryId, VECTOR_DIM};
use brain_index::hype_hnsw::HypeHnswIndex;
use brain_metadata::MetadataDb;
use parking_lot::RwLock;

use tokio::sync::{oneshot, OwnedSemaphorePermit, Semaphore};

/// A committed revision and its question vectors in ordinal order.
type CommittedQuestionVectors = (u64, Vec<(u8, [f32; VECTOR_DIM])>);

/// One worker thread and one admission permit per shard.
pub struct HypeCleanup {
    pool: Result<Arc<rayon::ThreadPool>, rayon::ThreadPoolBuildError>,
    admission: Arc<Semaphore>,
}

/// Holds admission for one job. Dropping an unused token releases admission.
pub struct HypeAdmission {
    pool: Arc<rayon::ThreadPool>,
    permit: OwnedSemaphorePermit,
}

/// Excludes HyPE cleanup while held across a RESTORE commit.
pub struct RestoreFence {
    _permit: OwnedSemaphorePermit,
}

#[derive(Debug, thiserror::Error)]
pub enum HypeWorkerError {
    #[error("HyPE cleanup worker unavailable: {0}")]
    Unavailable(String),
    #[error("HyPE question storage unavailable: {0}")]
    Storage(String),
    #[error("committed HyPE questions await index refresh: {0}")]
    RefreshPending(String),
    #[cfg(panic = "unwind")]
    #[error("HyPE cleanup worker panicked")]
    Panicked,
    #[error("HyPE cleanup worker dropped its result: {0}")]
    Stopped(#[source] oneshot::error::RecvError),
}

impl Default for HypeCleanup {
    fn default() -> Self {
        Self::new()
    }
}

impl HypeCleanup {
    pub fn new() -> Self {
        Self {
            pool: rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .thread_name(|_| "brain-hype-cleanup".into())
                .build()
                .map(Arc::new),
            admission: Arc::new(Semaphore::new(1)),
        }
    }

    /// Returns an error if the worker thread could not start. The shard must
    /// refuse to boot on this error.
    pub fn ready(&self) -> Result<(), &rayon::ThreadPoolBuildError> {
        self.pool.as_ref().map(|_| ())
    }

    /// Waits for any admitted delete to finish before RESTORE can commit.
    /// A delete admitted after RESTORE commits skips the memory while it is ACTIVE.
    pub async fn restore_fence(&self) -> RestoreFence {
        RestoreFence {
            _permit: self.acquire_admission().await,
        }
    }

    async fn acquire_admission(&self) -> OwnedSemaphorePermit {
        Arc::clone(&self.admission)
            .acquire_owned()
            .await
            .expect("HyPE cleanup admission is never closed")
    }

    /// Reserves the worker's single admission permit.
    pub async fn admit(&self) -> Result<HypeAdmission, HypeWorkerError> {
        let pool = self
            .pool
            .as_ref()
            .map_err(|error| HypeWorkerError::Unavailable(error.to_string()))?;
        let permit = self.acquire_admission().await;
        Ok(HypeAdmission {
            pool: Arc::clone(pool),
            permit,
        })
    }

    /// Publish only the current active revision. Return false for stale work.
    pub async fn publish_questions(
        &self,
        open_store: impl FnOnce() -> Result<Arc<MetadataDb>, HypeWorkerError> + Send + 'static,
        is_current: impl Fn() -> Result<bool, HypeWorkerError> + Send + 'static,
        index: Arc<RwLock<HypeHnswIndex>>,
        memory: MemoryId,
        revision: u64,
        vectors: Vec<(u8, [f32; VECTOR_DIM])>,
    ) -> Result<bool, HypeWorkerError> {
        self.admit()
            .await?
            .run(move || {
                let store = open_store()?;
                if !is_current()? {
                    return Ok(false);
                }
                Self::commit_question_vectors(&store, memory, revision, &vectors)?;
                if !is_current()
                    .map_err(|error| HypeWorkerError::RefreshPending(error.to_string()))?
                {
                    return Ok(false);
                }
                let Some(mut index) = index.try_write() else {
                    return Err(HypeWorkerError::RefreshPending("index is busy".into()));
                };
                index.refresh_memory(memory, revision, &vectors);
                Ok(true)
            })
            .await
            .map_err(|error| HypeWorkerError::RefreshPending(error.to_string()))?
    }

    /// Retire live points after the owning memory write commits.
    pub async fn retire_question_points(
        &self,
        index: Arc<RwLock<HypeHnswIndex>>,
        memories: Vec<MemoryId>,
    ) -> Result<(), HypeWorkerError> {
        self.run(move || {
            let mut index = index.write();
            for memory in memories {
                index.mark_memory_tombstoned(memory);
            }
        })
        .await
    }

    /// Reinsert the committed question revision after a soft restore.
    pub async fn restore_question_points(
        &self,
        index: Arc<RwLock<HypeHnswIndex>>,
        memory: MemoryId,
        load: impl FnOnce() -> Result<Option<CommittedQuestionVectors>, HypeWorkerError>
            + Send
            + 'static,
    ) -> Result<(), HypeWorkerError> {
        self.run(move || {
            if let Some((revision, vectors)) = load()? {
                index.write().refresh_memory(memory, revision, &vectors);
            }
            Ok(())
        })
        .await?
    }

    /// Commit the exact revision's vectors to the namespace aid cache.
    pub fn commit_question_vectors(
        store: &MetadataDb,
        memory: MemoryId,
        revision: u64,
        vectors: &[(u8, [f32; VECTOR_DIM])],
    ) -> Result<(), HypeWorkerError> {
        let aids = store
            .aids()
            .ok_or_else(|| HypeWorkerError::Storage("question aid cache is unavailable".into()))?;
        let txn = aids.write_txn().map_err(storage_error)?;
        if vectors.is_empty() {
            brain_metadata::hype_vectors_delete_memory(&txn, memory).map_err(storage_error)?;
        }
        for (ordinal, vector) in vectors {
            brain_metadata::hype_vector_put(&txn, memory, revision, *ordinal, vector)
                .map_err(storage_error)?;
        }
        txn.commit().map_err(storage_error)
    }

    /// Acquires admission and runs the job on the worker.
    pub async fn run<T, F>(&self, job: F) -> Result<T, HypeWorkerError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        self.admit().await?.run(job).await
    }
}

fn storage_error(error: impl std::fmt::Display) -> HypeWorkerError {
    HypeWorkerError::Storage(error.to_string())
}

impl HypeAdmission {
    /// Runs the job in the caller's tracing span. A submitted job retains
    /// admission until it finishes, even if the awaiter is dropped.
    /// A job panic returns a worker error in unwind builds and terminates the
    /// process in abort builds.
    pub async fn run<T, F>(self, job: F) -> Result<T, HypeWorkerError>
    where
        T: Send + 'static,
        F: FnOnce() -> T + Send + 'static,
    {
        let Self { pool, permit } = self;
        let (tx, rx) = oneshot::channel();
        let span = tracing::Span::current();
        pool.spawn(move || {
            let _entered = span.enter();
            #[cfg(panic = "unwind")]
            let result = catch_unwind(AssertUnwindSafe(job)).map_err(|_| HypeWorkerError::Panicked);
            #[cfg(panic = "abort")]
            let result = Ok(job());
            drop(permit);
            let _ = tx.send(result);
        });
        rx.await.map_err(HypeWorkerError::Stopped)?
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{MemoryId, MemoryKind, SessionId, SpaceId, TrustTier};
    use brain_metadata::aids::tables::{
        HYPE_QUESTION_KEY_BYTES, HYPE_QUESTION_VECTORS_TABLE, HYPE_VECTOR_BYTES,
    };
    use brain_metadata::hype_vector_put;
    use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
    use brain_metadata::{AidsCache, AidsCacheError, HypeOpError, MetadataDb};
    use brain_planner::SharedMetadataDb;
    use redb::ReadableTable;

    use brain_core::RequestId;
    use brain_storage::wal::payload::{ForgetMode, ForgetPayload, ForgetReason};

    const FIXTURE_REVISION: u64 = 1;

    #[derive(Debug, thiserror::Error)]
    enum DeleteError {
        #[error("could not open aid write transaction: {0}")]
        Begin(#[source] AidsCacheError),
        #[error("could not open metadata read transaction: {0}")]
        ReadMetadata(#[source] redb::TransactionError),
        #[error("could not open memories table: {0}")]
        OpenMemories(#[source] redb::TableError),
        #[error("could not read memory row: {0}")]
        ReadMemory(#[source] redb::StorageError),
        #[error("could not delete HyPE rows: {0}")]
        Delete(#[source] HypeOpError),
        #[error("could not commit HyPE deletion: {0}")]
        Commit(#[source] AidsCacheError),
    }

    fn delete_rows(
        store: &MetadataDb,
        aids: &AidsCache,
        memory_id: MemoryId,
    ) -> Result<usize, DeleteError> {
        let wtxn = aids.write_txn().map_err(DeleteError::Begin)?;
        {
            let rtxn = store.read_txn().map_err(DeleteError::ReadMetadata)?;
            let table = rtxn
                .open_table(MEMORIES_TABLE)
                .map_err(DeleteError::OpenMemories)?;
            let Some(row) = table
                .get(memory_id.to_be_bytes())
                .map_err(DeleteError::ReadMemory)?
            else {
                return Ok(0);
            };
            if row.value().is_active() {
                return Ok(0);
            }
        }
        let removed = brain_metadata::hype_vectors_delete_memory(&wtxn, memory_id)
            .map_err(DeleteError::Delete)?;
        wtxn.commit().map_err(DeleteError::Commit)?;
        Ok(removed)
    }

    fn build_store() -> (tempfile::TempDir, SharedMetadataDb) {
        let dir = tempfile::tempdir().unwrap();
        let aids = AidsCache::open(dir.path().join(brain_metadata::AIDS_CACHE_FILE)).unwrap();
        let metadata = MetadataDb::open(dir.path().join("meta.redb"))
            .unwrap()
            .with_aids(Arc::new(aids));
        (dir, Arc::new(metadata))
    }

    fn mem(n: u128) -> MemoryId {
        MemoryId::from(n)
    }

    fn write_memory(metadata: &MetadataDb, row: &MemoryMetadata) {
        let txn = metadata.write_txn().unwrap();
        txn.open_table(MEMORIES_TABLE)
            .unwrap()
            .insert(row.memory_id().to_be_bytes(), row)
            .unwrap();
        txn.commit().unwrap();
    }

    fn active_row(id: MemoryId) -> MemoryMetadata {
        MemoryMetadata::new_active(
            id,
            id.namespace(),
            SpaceId::NIL,
            SessionId(0),
            id.slot(),
            id.version(),
            None,
            TrustTier::Observed,
            MemoryKind::Episodic,
            [0xAB; 16],
            0.5,
            0,
            1,
        )
    }

    fn seed_forgotten(metadata: &MetadataDb, id: MemoryId) {
        write_memory(metadata, &active_row(id));
        let payload = ForgetPayload {
            memory_id: id,
            request_id: RequestId::new(),
            namespace_id: id.namespace(),
            space_id: SpaceId::NIL,
            mode: ForgetMode::Soft,
            reason: ForgetReason::ClientRequest,
        };
        let txn = metadata.write_txn().unwrap();
        let prior = metadata
            .forget_memory_in_txn(&txn, 0, 10, &payload)
            .unwrap();
        assert_eq!(prior, brain_metadata::SpaceMemoryState::Active);
        txn.commit().unwrap();
    }

    /// Seed `count` question vectors at slots `0..count`, each filled with a
    /// value derived from the memory so a cross-memory leak would be visible.
    fn seed(metadata: &SharedMetadataDb, memory_id: MemoryId, count: u8) {
        let aids = metadata
            .aids()
            .expect("the namespace store opens its aid cache");
        let wtxn = aids.write_txn().expect("write txn");
        for i in 0..count {
            let v = [f32::from(i) + 1.0; brain_core::VECTOR_DIM];
            hype_vector_put(&wtxn, memory_id, FIXTURE_REVISION, i, &v).expect("put");
        }
        wtxn.commit().expect("commit");
    }

    /// Row count for one memory, read straight off the table rather than
    /// through `hype_has_vectors` — the tests need "how many", not "any".
    fn rows_for(metadata: &SharedMetadataDb, memory_id: MemoryId) -> usize {
        let aids = metadata
            .aids()
            .expect("the namespace store opens its aid cache");
        let rtxn = aids.read_txn().expect("read txn");
        let t = rtxn
            .inner()
            .open_table(HYPE_QUESTION_VECTORS_TABLE)
            .expect("table is materialized at open");
        let prefix = memory_id.to_be_bytes();
        t.iter()
            .expect("iter")
            .filter(|e| {
                let (k, _) = e.as_ref().expect("row");
                k.value()[..16] == prefix
            })
            .count()
    }

    fn total_rows(metadata: &SharedMetadataDb) -> usize {
        let aids = metadata
            .aids()
            .expect("the namespace store opens its aid cache");
        let rtxn = aids.read_txn().expect("read txn");
        let t = rtxn
            .inner()
            .open_table(HYPE_QUESTION_VECTORS_TABLE)
            .expect("table is materialized at open");
        t.iter().expect("iter").count()
    }

    /// A memory that was never put through HyPE owns no rows, and the
    /// delete leaves the table exactly as it found it.
    #[test]
    fn memory_with_no_vectors_changes_nothing() {
        let (_dir, metadata) = build_store();
        seed_forgotten(&metadata, mem(1));
        seed(&metadata, mem(2), 3);
        let before = total_rows(&metadata);

        delete_rows(&metadata, metadata.aids().unwrap(), mem(1)).unwrap();

        assert_eq!(rows_for(&metadata, mem(1)), 0);
        assert_eq!(
            total_rows(&metadata),
            before,
            "a memory with no rows must not disturb anyone else's",
        );
    }

    /// All of a memory's slots go, not just the first. The rows are keyed
    /// `memory_id ++ question_index`, so a delete that stopped at the first
    /// hit would leave slots 1..n probing for a forgotten memory.
    #[test]
    fn every_slot_goes() {
        let (_dir, metadata) = build_store();
        seed_forgotten(&metadata, mem(1));
        seed(&metadata, mem(1), 5);
        assert_eq!(rows_for(&metadata, mem(1)), 5);

        delete_rows(&metadata, metadata.aids().unwrap(), mem(1)).unwrap();

        assert_eq!(rows_for(&metadata, mem(1)), 0);
    }

    #[test]
    fn unknown_memory_id_is_a_no_op() {
        let (_dir, metadata) = build_store();
        let id = mem(0xDEAD_BEEF);
        seed(&metadata, id, 2);
        assert_eq!(
            delete_rows(&metadata, metadata.aids().unwrap(), id).unwrap(),
            0
        );
        assert_eq!(rows_for(&metadata, id), 2);
    }

    #[test]
    fn restore_fence_held_then_active_row_skips_delete() {
        futures_lite::future::block_on(async {
            let (_dir, metadata) = build_store();
            let cleanup = HypeCleanup::new();
            let id = mem(1);
            seed_forgotten(&metadata, id);
            seed(&metadata, id, 2);

            let fence = cleanup.restore_fence().await;
            let store = metadata.clone();
            let mut delete = std::pin::pin!(
                cleanup.run(move || { delete_rows(&store, store.aids().unwrap(), id) })
            );
            assert!(futures_lite::future::poll_once(delete.as_mut())
                .await
                .is_none());

            write_memory(&metadata, &active_row(id));
            drop(fence);

            assert_eq!(delete.await.unwrap().unwrap(), 0);
            assert_eq!(rows_for(&metadata, id), 2);
        });
    }

    /// Deleting the same forgotten memory twice leaves its neighbours intact.
    #[test]
    fn deleting_twice_is_idempotent() {
        let (_dir, metadata) = build_store();
        seed_forgotten(&metadata, mem(1));
        seed(&metadata, mem(1), 3);
        seed(&metadata, mem(2), 2);

        delete_rows(&metadata, metadata.aids().unwrap(), mem(1)).unwrap();
        delete_rows(&metadata, metadata.aids().unwrap(), mem(1)).unwrap();

        assert_eq!(rows_for(&metadata, mem(1)), 0);
        assert_eq!(
            rows_for(&metadata, mem(2)),
            2,
            "the repeat run must not widen into a neighbour",
        );
    }

    /// The range is `memory_id ++ 0x00 ..= memory_id ++ 0xFF`, and ids sort
    /// adjacently in the same table — so the one way this could go wrong is
    /// running off the end of a memory's slots into the next memory's. Use
    /// neighbouring ids on both sides of the target to pin the bound.
    #[test]
    fn neighbouring_memories_keep_their_vectors() {
        let (_dir, metadata) = build_store();
        seed_forgotten(&metadata, mem(2));
        seed(&metadata, mem(1), 2);
        seed(&metadata, mem(2), 4);
        seed(&metadata, mem(3), 2);

        delete_rows(&metadata, metadata.aids().unwrap(), mem(2)).unwrap();

        assert_eq!(rows_for(&metadata, mem(2)), 0);
        assert_eq!(rows_for(&metadata, mem(1)), 2, "lower neighbour intact");
        assert_eq!(rows_for(&metadata, mem(3)), 2, "upper neighbour intact");
        assert_eq!(total_rows(&metadata), 4);
    }

    /// The last slot is index 255, and the range is inclusive of it. An
    /// exclusive upper bound would strand the final slot — invisible with
    /// the handful of questions HyPE generates in practice.
    #[test]
    fn the_last_slot_is_inside_the_range() {
        let (_dir, metadata) = build_store();
        seed_forgotten(&metadata, mem(1));
        {
            let aids = metadata
                .aids()
                .expect("the namespace store opens its aid cache");
            let wtxn = aids.write_txn().expect("write txn");
            hype_vector_put(
                &wtxn,
                mem(1),
                FIXTURE_REVISION,
                0,
                &[1.0; brain_core::VECTOR_DIM],
            )
            .expect("put");
            hype_vector_put(
                &wtxn,
                mem(1),
                FIXTURE_REVISION,
                u8::MAX,
                &[2.0; brain_core::VECTOR_DIM],
            )
            .expect("put");
            wtxn.commit().expect("commit");
        }
        assert_eq!(rows_for(&metadata, mem(1)), 2);

        delete_rows(&metadata, metadata.aids().unwrap(), mem(1)).unwrap();

        assert_eq!(rows_for(&metadata, mem(1)), 0);
    }

    #[test]
    fn the_delete_removes_every_revision() {
        let (_dir, metadata) = build_store();
        let target = mem(1);
        let neighbor = mem(2);
        seed_forgotten(&metadata, target);
        seed(&metadata, neighbor, 1);
        let aids = metadata.aids().unwrap();
        {
            let wtxn = aids.write_txn().expect("write txn");
            hype_vector_put(
                &wtxn,
                target,
                FIXTURE_REVISION + 1,
                0,
                &[1.0; brain_core::VECTOR_DIM],
            )
            .expect("put newer revision");

            let mut key = [0; HYPE_QUESTION_KEY_BYTES];
            key[..16].copy_from_slice(&target.to_be_bytes());
            key[16..24].copy_from_slice(&FIXTURE_REVISION.to_be_bytes());
            wtxn.inner()
                .open_table(HYPE_QUESTION_VECTORS_TABLE)
                .expect("open question vectors")
                .insert(key.as_slice(), &[0; HYPE_VECTOR_BYTES])
                .expect("insert older revision");
            wtxn.commit().expect("commit");
        }
        assert_eq!(rows_for(&metadata, target), 2);

        delete_rows(&metadata, aids, target).unwrap();

        assert_eq!(rows_for(&metadata, target), 0);
        assert_eq!(rows_for(&metadata, neighbor), 1);
    }

    #[test]
    fn held_admission_blocks_second_admit_until_job_finishes() {
        use futures_lite::future::{block_on, poll_once};

        let cleanup = HypeCleanup::new();
        block_on(async {
            let admission = cleanup.admit().await.unwrap();
            let mut second = Box::pin(cleanup.admit());
            assert!(poll_once(&mut second).await.is_none());

            admission.run(|| ()).await.unwrap();

            assert!(poll_once(&mut second).await.unwrap().is_ok());
        });
    }

    #[test]
    fn dropped_admission_releases_permit() {
        use futures_lite::future::{block_on, poll_once};

        let cleanup = HypeCleanup::new();
        block_on(async {
            let admission = cleanup.admit().await.unwrap();
            let mut second = Box::pin(cleanup.admit());
            assert!(poll_once(&mut second).await.is_none());

            drop(admission);

            assert!(poll_once(&mut second).await.unwrap().is_ok());
        });
    }

    #[test]
    fn admission_run_returns_job_value() {
        let cleanup = HypeCleanup::new();
        let admission = futures_lite::future::block_on(cleanup.admit()).unwrap();
        drop(cleanup);

        assert_eq!(
            futures_lite::future::block_on(admission.run(|| 7)).unwrap(),
            7
        );
    }

    #[cfg(panic = "unwind")]
    #[test]
    fn worker_panic_returns_typed_failure_and_releases_admission() {
        let cleanup = HypeCleanup::new();
        let error = futures_lite::future::block_on(cleanup.run::<(), _>(|| panic!("test job")))
            .unwrap_err();
        assert!(matches!(error, HypeWorkerError::Panicked));
        assert_eq!(
            futures_lite::future::block_on(cleanup.run(|| 7)).unwrap(),
            7
        );
    }

    #[test]
    fn dropping_awaiter_and_pool_drains_in_flight_job() {
        use std::time::Duration;

        let cleanup = HypeCleanup::new();
        let (started_tx, started_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (finished_tx, finished_rx) = std::sync::mpsc::channel();
        let mut job = Box::pin(cleanup.run(move || {
            started_tx.send(()).unwrap();
            release_rx.recv_timeout(Duration::from_secs(5)).unwrap();
            finished_tx.send(()).unwrap();
        }));

        assert!(
            futures_lite::future::block_on(futures_lite::future::poll_once(&mut job)).is_none()
        );
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(job);
        assert!(cleanup.admission.try_acquire().is_err());
        drop(cleanup);
        release_tx.send(()).unwrap();
        finished_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }
}
