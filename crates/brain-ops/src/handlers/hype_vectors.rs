//! Aid-cache HyPE rows supply the boot rebuild of the in-memory HyPE HNSW.
//! Surviving rows can keep a forgotten memory eligible as a probe target
//! while its metadata row remains.
//! FORGET and TXN_COMMIT's buffered forgets run this cleanup. The slot-reclaim
//! worker deletes the same rows at grace expiry. Deletion is idempotent.
//! A store without an aid cache has nothing to remove.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use brain_core::MemoryId;
use brain_metadata::tables::memory::MEMORIES_TABLE;
use brain_metadata::{AidsCache, AidsCacheError, HypeOpError, MetadataDb, MetadataDbError};
use tokio::sync::{oneshot, Semaphore};

use crate::context::OpsContext;

/// One worker thread and one admission permit per shard. Cleanup waits
/// asynchronously for admission. Each waiting FORGET or TXN_COMMIT occupies
/// one request slot, so each connection's in-flight request limit
/// (`max_requests_in_flight`) bounds its waiting cleanups.
pub struct HypeCleanup {
    pool: Result<rayon::ThreadPool, rayon::ThreadPoolBuildError>,
    admission: Arc<Semaphore>,
    failures: AtomicU64,
    #[cfg(test)]
    fail_next_aid_write: Arc<std::sync::atomic::AtomicBool>,
}

/// Excludes HyPE cleanup while held across a RESTORE commit.
pub struct RestoreFence {
    _permit: tokio::sync::OwnedSemaphorePermit,
}

#[derive(Debug, thiserror::Error)]
enum DeleteError {
    #[error("could not resolve tenant store: {0}")]
    Store(#[source] MetadataDbError),
    #[error("HyPE cleanup worker unavailable: {0}")]
    Unavailable(String),
    #[error("HyPE cleanup worker panicked")]
    Panicked,
    #[error("HyPE cleanup worker dropped its result: {0}")]
    Stopped(#[source] oneshot::error::RecvError),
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
                .build(),
            admission: Arc::new(Semaphore::new(1)),
            failures: AtomicU64::new(0),
            #[cfg(test)]
            fail_next_aid_write: Arc::default(),
        }
    }

    #[cfg(test)]
    fn fail_next_aid_write(&self) {
        self.fail_next_aid_write.store(true, Ordering::Relaxed);
    }

    /// Returns an error if the worker thread could not start. The shard must
    /// refuse to boot on this error.
    pub fn ready(&self) -> Result<(), &rayon::ThreadPoolBuildError> {
        self.pool.as_ref().map(|_| ())
    }

    /// Counts reported worker and storage failures during cleanup.
    pub fn failures(&self) -> u64 {
        self.failures.load(Ordering::Relaxed)
    }

    /// Waits for any admitted delete to finish before RESTORE can commit.
    /// A delete admitted after RESTORE commits skips the memory while it is ACTIVE.
    pub async fn restore_fence(&self) -> RestoreFence {
        RestoreFence {
            _permit: self.acquire_admission().await,
        }
    }

    async fn acquire_admission(&self) -> tokio::sync::OwnedSemaphorePermit {
        Arc::clone(&self.admission)
            .acquire_owned()
            .await
            .expect("HyPE cleanup admission is never closed")
    }

    async fn run(
        &self,
        job: impl FnOnce() -> Result<usize, DeleteError> + Send + 'static,
    ) -> Result<usize, DeleteError> {
        let pool = self
            .pool
            .as_ref()
            .map_err(|error| DeleteError::Unavailable(error.to_string()))?;
        let permit = self.acquire_admission().await;
        let (tx, rx) = oneshot::channel();
        let span = tracing::Span::current();
        pool.spawn(move || {
            let _entered = span.enter();
            let result = match catch_unwind(AssertUnwindSafe(job)) {
                Ok(result) => result,
                Err(_) => Err(DeleteError::Panicked),
            };
            drop(permit);
            let _ = tx.send(result);
        });
        rx.await.map_err(DeleteError::Stopped)?
    }

    fn report(&self, memory_id: MemoryId, result: Result<usize, DeleteError>) {
        match result {
            Ok(0) => {}
            Ok(removed) => tracing::debug!(
                target: "brain_ops::forget",
                memory_id = %format_args!("{:032x}", memory_id.raw()),
                removed,
                "removed HyPE question-vectors",
            ),
            Err(error) => {
                self.failures.fetch_add(1, Ordering::Relaxed);
                tracing::warn!(
                    target: "brain_ops::forget",
                    memory_id = %format_args!("{:032x}", memory_id.raw()),
                    %error,
                    "HyPE question-vector cleanup failed",
                );
            }
        }
    }
}

/// Deletes aids on the worker only while the memory's metadata row exists
/// with ACTIVE clear. An active or missing memory is a successful skip.
/// The FORGET response is independent of the cleanup result. Each reported
/// failure increments the failure counter and emits one WARN.
pub async fn delete_hype_vectors(ctx: &OpsContext, memory_id: MemoryId) {
    let cleanup = ctx.hype_cleanup();
    let result = match ctx.executor.tenant_store() {
        Ok(store) if store.aids().is_none() => Ok(0),
        Ok(store) => {
            #[cfg(test)]
            let fail_next_aid_write = Arc::clone(&cleanup.fail_next_aid_write);
            cleanup
                .run(move || {
                    store.aids().map_or(Ok(0), |aids| {
                        #[cfg(test)]
                        if fail_next_aid_write.swap(false, Ordering::Relaxed) {
                            return Err(DeleteError::Begin(AidsCacheError::Io {
                                path: aids.path().to_path_buf(),
                                source: std::io::Error::other("injected aid write failure"),
                            }));
                        }
                        delete_rows(&store, aids, memory_id)
                    })
                })
                .await
        }
        Err(error) => Err(DeleteError::Store(error)),
    };
    cleanup.report(memory_id, result);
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

#[cfg(test)]
mod tests {
    use super::*;
    use brain_core::{MemoryKind, SessionId, SpaceId, TrustTier};
    use brain_embed::{Dispatcher, VECTOR_DIM};
    use brain_index::{IndexParams, SharedHnsw};
    use brain_metadata::aids::tables::HYPE_QUESTION_VECTORS_TABLE;
    use brain_metadata::hype_vector_put;
    use brain_metadata::tables::memory::{flags, MemoryMetadata};
    use brain_planner::SharedMetadataDb;
    use redb::ReadableTable;
    use std::collections::BTreeMap;
    use std::sync::{Arc, Mutex};
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Level, Metadata, Subscriber};

    struct MockDispatcher;
    impl Dispatcher for MockDispatcher {
        fn embed<'a>(&'a self, _t: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(texts.iter().map(|_| [0.0; VECTOR_DIM]).collect()) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0xAB; 16]
        }
    }

    fn build_ctx() -> (tempfile::TempDir, OpsContext, SharedMetadataDb) {
        let dir = tempfile::tempdir().expect("tempdir");
        let metadata: SharedMetadataDb =
            Arc::new(MetadataDb::open(dir.path().join("meta.redb")).expect("open metadata"));
        let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default_v1()).expect("hnsw");
        let executor = crate::test_support::keyed_executor_for_tests(
            Arc::new(MockDispatcher) as Arc<dyn Dispatcher>,
            shared,
            hnsw_writer,
            metadata.clone(),
            dir.path(),
        );
        let ctx = crate::test_support::ops_context_for_tests(executor, dir.path());
        // The store the delete resolves. Seeding the shard store instead
        // would leave the rows in a file the helper never opens, and every
        // assertion would read zero whatever the delete did.
        let metadata = ctx
            .executor
            .tenant_store()
            .expect("caller namespace store must open");
        (dir, ctx, metadata)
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

    fn seed_forgotten(metadata: &MetadataDb, id: MemoryId) -> MemoryMetadata {
        let mut row = MemoryMetadata::new_active(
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
        );
        row.flags = 0;
        row.tombstoned_at_unix_nanos = Some(10);
        write_memory(metadata, &row);
        row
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
            hype_vector_put(&wtxn, memory_id, i, &v).expect("put");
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
    /// delete leaves the table exactly as it found it. The common case:
    /// most memories never generate questions, and every FORGET calls this.
    #[test]
    fn memory_with_no_vectors_changes_nothing() {
        let (_dir, _ctx, metadata) = build_ctx();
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
        let (_dir, _ctx, metadata) = build_ctx();
        seed_forgotten(&metadata, mem(1));
        seed(&metadata, mem(1), 5);
        assert_eq!(rows_for(&metadata, mem(1)), 5);

        delete_rows(&metadata, metadata.aids().unwrap(), mem(1)).unwrap();

        assert_eq!(rows_for(&metadata, mem(1)), 0);
    }

    #[test]
    fn unknown_memory_id_is_a_no_op() {
        let (_dir, _ctx, metadata) = build_ctx();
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
            let (_dir, ctx, metadata) = build_ctx();
            let id = mem(1);
            let mut row = seed_forgotten(&metadata, id);
            seed(&metadata, id, 2);
            let failures_before = ctx.hype_cleanup().failures();

            let fence = ctx.hype_cleanup().restore_fence().await;
            let mut delete = std::pin::pin!(delete_hype_vectors(&ctx, id));
            assert!(futures_lite::future::poll_once(delete.as_mut())
                .await
                .is_none());

            row.flags |= flags::ACTIVE;
            row.tombstoned_at_unix_nanos = None;
            write_memory(&metadata, &row);
            drop(fence);

            delete.await;
            assert_eq!(rows_for(&metadata, id), 2);
            assert_eq!(ctx.hype_cleanup().failures(), failures_before);
        });
    }

    /// Idempotent by contract: the non-txn FORGET, the TXN commit replay
    /// and the slot-reclaim worker at grace can all run this for the same
    /// memory, and the second and third runs must be harmless.
    #[test]
    fn deleting_twice_is_idempotent() {
        let (_dir, _ctx, metadata) = build_ctx();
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
        let (_dir, _ctx, metadata) = build_ctx();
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
        let (_dir, _ctx, metadata) = build_ctx();
        seed_forgotten(&metadata, mem(1));
        {
            let aids = metadata
                .aids()
                .expect("the namespace store opens its aid cache");
            let wtxn = aids.write_txn().expect("write txn");
            hype_vector_put(&wtxn, mem(1), 0, &[1.0; brain_core::VECTOR_DIM]).expect("put");
            hype_vector_put(&wtxn, mem(1), u8::MAX, &[2.0; brain_core::VECTOR_DIM]).expect("put");
            wtxn.commit().expect("commit");
        }
        assert_eq!(rows_for(&metadata, mem(1)), 2);

        delete_rows(&metadata, metadata.aids().unwrap(), mem(1)).unwrap();

        assert_eq!(rows_for(&metadata, mem(1)), 0);
    }

    #[test]
    fn worker_panic_returns_typed_failure_and_releases_admission() {
        let cleanup = HypeCleanup::new();
        let result = futures_lite::future::block_on(cleanup.run(|| panic!("test job")));
        assert!(matches!(result, Err(DeleteError::Panicked)));
        cleanup.report(mem(1), result);
        assert_eq!(cleanup.failures(), 1);
        assert_eq!(
            futures_lite::future::block_on(cleanup.run(|| Ok(7))).unwrap(),
            7
        );
    }

    #[test]
    fn committed_forget_survives_hype_failure_and_repairs_on_replay() {
        use crate::test_support::{run_in_glommio, single_body};
        use crate::{dispatch, RequestCaller};
        use brain_protocol::envelope::request::{
            EncodeRequest, ForgetMode, ForgetRequest, RequestBody,
        };
        use brain_protocol::envelope::response::ResponseBody;
        use std::time::Duration;

        run_in_glommio(|| async {
            let (_dir, ctx, metadata) = build_ctx();
            let caller = RequestCaller::for_tests();
            let encode = RequestBody::Encode(EncodeRequest {
                text: "memory with HyPE cleanup to retry".into(),
                session_id: 42,
                request_id: [1; 16],
                txn_id: None,
                occurred_at_unix_nanos: None,
                act_as: None,
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: false,
            });
            let ResponseBody::Encode(encoded) =
                single_body(dispatch(encode, caller.clone(), &ctx).await.unwrap())
            else {
                panic!("expected ENCODE response");
            };
            let id = mem(encoded.memory_id);
            let memory_row = || {
                let txn = metadata.read_txn().unwrap();
                let table = txn.open_table(MEMORIES_TABLE).unwrap();
                let row = table.get(id.to_be_bytes()).unwrap().unwrap();
                row.value()
            };
            assert!(memory_row().is_active());
            seed(&metadata, id, 2);
            assert_eq!(rows_for(&metadata, id), 2);

            let request = ForgetRequest {
                memory_id: id.raw(),
                mode: ForgetMode::Soft,
                request_id: [2; 16],
                txn_id: None,
                act_as: None,
            };
            let forget = || async {
                let pending = dispatch(RequestBody::Forget(request.clone()), caller.clone(), &ctx);
                let outcome = futures_lite::future::race(async { Some(pending.await) }, async {
                    glommio::timer::sleep(Duration::from_secs(5)).await;
                    None
                })
                .await
                .expect("FORGET dispatch timed out")
                .expect("FORGET dispatch failed");
                let ResponseBody::Forget(response) = single_body(outcome) else {
                    panic!("expected FORGET response");
                };
                response
            };

            let capture = ForgetWarnings::default();
            let _subscriber = tracing::subscriber::set_default(capture.clone());
            let cleanup = ctx.hype_cleanup();
            let failures_before = cleanup.failures();
            cleanup.fail_next_aid_write();

            let committed = forget().await;
            assert_eq!(committed.memory_id, id.raw());
            assert!(!committed.was_already_forgotten);
            assert_eq!(committed.edges_removed, 0);
            let row = memory_row();
            assert!(!row.is_active());
            let tombstone = row.tombstoned_at_unix_nanos.expect("FORGET tombstone");
            assert_eq!(rows_for(&metadata, id), 2);
            assert_eq!(cleanup.failures(), failures_before + 1);
            {
                let warnings = capture.0.lock().unwrap();
                assert_eq!(warnings.len(), 1);
                assert_eq!(
                    warnings[0]["message"],
                    "HyPE question-vector cleanup failed"
                );
                assert_eq!(warnings[0]["memory_id"], format!("{:032x}", id.raw()));
                let error = &warnings[0]["error"];
                assert!(error.starts_with("could not open aid write transaction:"));
                assert!(error.contains("injected aid write failure"));
            }

            assert_eq!(forget().await, committed);
            let row = memory_row();
            assert!(!row.is_active());
            assert_eq!(row.tombstoned_at_unix_nanos, Some(tombstone));
            assert_eq!(rows_for(&metadata, id), 0);
            assert_eq!(cleanup.failures(), failures_before + 1);
            assert_eq!(capture.0.lock().unwrap().len(), 1);
        });
    }

    #[derive(Clone, Default)]
    struct ForgetWarnings(Arc<Mutex<Vec<BTreeMap<String, String>>>>);

    impl Subscriber for ForgetWarnings {
        fn enabled(&self, metadata: &Metadata<'_>) -> bool {
            metadata.is_event()
                && metadata.target() == "brain_ops::forget"
                && *metadata.level() == Level::WARN
        }

        fn new_span(&self, _: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }

        fn record(&self, _: &Id, _: &Record<'_>) {}

        fn record_follows_from(&self, _: &Id, _: &Id) {}

        fn event(&self, event: &Event<'_>) {
            struct Fields(BTreeMap<String, String>);

            impl Visit for Fields {
                fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
                    self.0.insert(field.name().to_owned(), format!("{value:?}"));
                }

                fn record_str(&mut self, field: &Field, value: &str) {
                    self.0.insert(field.name().to_owned(), value.to_owned());
                }
            }

            let mut fields = Fields(BTreeMap::new());
            event.record(&mut fields);
            self.0.lock().unwrap().push(fields.0);
        }

        fn enter(&self, _: &Id) {}

        fn exit(&self, _: &Id) {}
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
            Ok(0)
        }));

        assert!(
            futures_lite::future::block_on(futures_lite::future::poll_once(&mut job)).is_none()
        );
        started_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        drop(job);
        drop(cleanup);
        release_tx.send(()).unwrap();
        finished_rx.recv_timeout(Duration::from_secs(5)).unwrap();
    }
}
