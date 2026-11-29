//! Idempotency cleanup worker integration tests.
//!
//! Guards TTL expiry of the request-idempotency table: entries past the
//! TTL are removed and younger entries are kept, with a custom TTL
//! honoured. Pins per-cycle batch caps and multi-cycle convergence so a
//! large backlog is fully swept, plus the no-op / batch-size-zero edges
//! and the processed-count metric the scheduler consumes.

use std::rc::Rc;
use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::tables::idempotency::{response_kind, IdempotencyEntry, IDEMPOTENCY_TABLE};
use brain_ops::OpsContext;
use brain_planner::SharedMetadataDb;
use brain_workers::{
    IdempotencyCleanupWorker, Worker, WorkerConfig, WorkerContext, WorkerKind, WorkerScheduler,
};
use redb::ReadableTable;

const HOUR_NS: u64 = 60 * 60 * 1_000_000_000;

// ---------------------------------------------------------------------------
// Fixture.
// ---------------------------------------------------------------------------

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

struct Fixture {
    ctx: Rc<OpsContext>,
    metadata: SharedMetadataDb,
    tenant: SharedMetadataDb,
    _tempdir: tempfile::TempDir,
}

fn build_fixture() -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();

    let fx = brain_workers::test_support::shard_fixture(
        tempdir.path(),
        Arc::new(NopDispatcher) as Arc<dyn Dispatcher>,
    );
    // `submit` stamps idempotency rows in the writing namespace's store; the
    // sweep visits every namespace store and the shard store. Most tests seed
    // the shard store; `expired_entries_in_a_namespace_store_are_removed`
    // seeds the tenant's.
    let metadata = fx.shard.clone();
    let tenant = fx.tenant.clone();
    let executor = fx.executor;

    Fixture {
        ctx: Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)),
        metadata,
        tenant,
        _tempdir: tempdir,
    }
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

fn rid(i: u8) -> [u8; 16] {
    let mut b = [0u8; 16];
    b[15] = i;
    b
}

fn seed_entry(metadata: &SharedMetadataDb, byte: u8, created_at_unix_nanos: u64) {
    let wtxn = metadata.write_txn().unwrap();
    {
        let mut t = wtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
        let entry = IdempotencyEntry::new(
            response_kind::ENCODE,
            None,
            vec![byte, byte ^ 0xAA],
            [byte; 32],
            created_at_unix_nanos,
            0,
        );
        t.insert(rid(byte), entry).unwrap();
    }
    wtxn.commit().unwrap();
}

fn count_entries(metadata: &SharedMetadataDb) -> usize {
    let rtxn = metadata.read_txn().unwrap();
    let t = rtxn.open_table(IDEMPOTENCY_TABLE).unwrap();
    t.iter().unwrap().count()
}

async fn run_one(
    worker: &IdempotencyCleanupWorker,
    ops: Rc<OpsContext>,
) -> Result<usize, brain_workers::WorkerError> {
    let shutdown_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let wctx = WorkerContext {
        ops,
        shutdown: shutdown_flag.clone(),
    };
    worker.run_cycle(&wctx).await
}

// ===========================================================================
// Cycle behaviour (5).
// ===========================================================================

#[test]
fn expired_entries_are_removed() {
    glommio_run(|| async {
        let fix = build_fixture();
        let now = now_unix_nanos();
        // 25h ago — past the 24h TTL.
        for i in 1..=5u8 {
            seed_entry(&fix.metadata, i, now - 25 * HOUR_NS);
        }
        assert_eq!(count_entries(&fix.metadata), 5);
        let worker = IdempotencyCleanupWorker::new();
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 5);
        assert_eq!(count_entries(&fix.metadata), 0);
    });
}

/// `submit` stamps a write's idempotency row in its own namespace's store, so
/// a sweep of the shard store alone left every tenant's rows to grow forever.
#[test]
fn expired_entries_in_a_namespace_store_are_removed() {
    glommio_run(|| async {
        let fix = build_fixture();
        let now = now_unix_nanos();
        for i in 1..=3u8 {
            seed_entry(&fix.tenant, i, now - 25 * HOUR_NS);
        }
        seed_entry(&fix.tenant, 9, now - HOUR_NS);
        assert_eq!(count_entries(&fix.tenant), 4);
        let worker = IdempotencyCleanupWorker::new();
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 3);
        assert_eq!(count_entries(&fix.tenant), 1, "the young row survives");
    });
}

#[test]
fn young_entries_are_kept() {
    glommio_run(|| async {
        let fix = build_fixture();
        let now = now_unix_nanos();
        // 1h ago — well within the 24h TTL.
        for i in 1..=5u8 {
            seed_entry(&fix.metadata, i, now - HOUR_NS);
        }
        let worker = IdempotencyCleanupWorker::new();
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 0);
        assert_eq!(count_entries(&fix.metadata), 5);
    });
}

#[test]
fn mixed_entries_only_expired_removed() {
    glommio_run(|| async {
        let fix = build_fixture();
        let now = now_unix_nanos();
        for i in 1..=3u8 {
            seed_entry(&fix.metadata, i, now - 30 * HOUR_NS); // expired
        }
        for i in 10..=12u8 {
            seed_entry(&fix.metadata, i, now - 2 * HOUR_NS); // young
        }
        assert_eq!(count_entries(&fix.metadata), 6);
        let worker = IdempotencyCleanupWorker::new();
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 3);
        assert_eq!(count_entries(&fix.metadata), 3);
    });
}

#[test]
fn multi_cycle_convergence() {
    glommio_run(|| async {
        let fix = build_fixture();
        let now = now_unix_nanos();
        // 25 expired entries, batch_size=10. Single cycle loops until
        // scanned_to_end or max_runtime; should remove all 25 in one
        // call because the loop continues across batches inside the
        // cycle.
        for i in 1..=25u8 {
            seed_entry(&fix.metadata, i, now - 50 * HOUR_NS);
        }
        let cfg = WorkerConfig {
            enabled: true,
            interval: Duration::from_secs(60),
            batch_size: 10,
            max_runtime: Duration::from_secs(60),
        };
        let worker = IdempotencyCleanupWorker::new().with_config(cfg);
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 25);
        assert_eq!(count_entries(&fix.metadata), 0);
    });
}

#[test]
fn custom_ttl_honoured() {
    glommio_run(|| async {
        let fix = build_fixture();
        let now = now_unix_nanos();
        // 2h-old entries — kept under default 24h TTL.
        for i in 1..=4u8 {
            seed_entry(&fix.metadata, i, now - 2 * HOUR_NS);
        }
        // Default TTL keeps them.
        let kept = run_one(&IdempotencyCleanupWorker::new(), fix.ctx.clone())
            .await
            .unwrap();
        assert_eq!(kept, 0);
        assert_eq!(count_entries(&fix.metadata), 4);

        // 1h TTL → 2h-old entries are expired.
        let short = IdempotencyCleanupWorker::new().with_ttl(Duration::from_secs(60 * 60));
        let removed = run_one(&short, fix.ctx).await.unwrap();
        assert_eq!(removed, 4);
        assert_eq!(count_entries(&fix.metadata), 0);
    });
}

// ===========================================================================
// Worker integration (3).
// ===========================================================================

#[test]
fn cycle_processed_count_feeds_metrics() {
    glommio_run(|| async {
        let fix = build_fixture();
        let now = now_unix_nanos();
        for i in 1..=4u8 {
            seed_entry(&fix.metadata, i, now - 30 * HOUR_NS);
        }
        let cfg = WorkerConfig {
            enabled: true,
            interval: Duration::from_millis(20),
            batch_size: 100,
            max_runtime: Duration::from_secs(1),
        };
        let mut sched = WorkerScheduler::new();
        sched
            .register(
                Rc::new(IdempotencyCleanupWorker::new().with_config(cfg)),
                fix.ctx,
            )
            .unwrap();
        let metrics = sched
            .metrics(WorkerKind::IdempotencyCleanup.name())
            .unwrap();
        let deadline = std::time::Instant::now() + Duration::from_millis(500);
        while std::time::Instant::now() < deadline {
            if metrics.processed_total.load(Ordering::Relaxed) >= 4 {
                break;
            }
            glommio::timer::sleep(Duration::from_millis(5)).await;
        }
        sched.shutdown().await.unwrap();
        assert!(metrics.processed_total.load(Ordering::Relaxed) >= 4);
    });
}

// ===========================================================================
// Edge cases (2).
// ===========================================================================

#[test]
fn empty_table_cycle_is_noop() {
    glommio_run(|| async {
        let fix = build_fixture();
        let worker = IdempotencyCleanupWorker::new();
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 0);
    });
}

#[test]
fn batch_size_zero_returns_zero() {
    glommio_run(|| async {
        let fix = build_fixture();
        let now = now_unix_nanos();
        for i in 1..=3u8 {
            seed_entry(&fix.metadata, i, now - 30 * HOUR_NS);
        }
        let cfg = WorkerConfig {
            enabled: true,
            interval: Duration::from_secs(60),
            batch_size: 0,
            max_runtime: Duration::from_secs(60),
        };
        let worker = IdempotencyCleanupWorker::new().with_config(cfg);
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 0);
        assert_eq!(
            count_entries(&fix.metadata),
            3,
            "no deletions when batch_size=0"
        );
    });
}

fn glommio_run<F, Fut, T>(f: F) -> T
where
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = T> + 'static,
    T: Send + 'static,
{
    glommio::LocalExecutorBuilder::default()
        .name("worker-test")
        .spawn(move || async move { f().await })
        .expect("spawn glommio test executor")
        .join()
        .expect("test executor join")
}
