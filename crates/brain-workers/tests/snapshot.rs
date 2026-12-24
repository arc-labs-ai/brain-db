//! Snapshot worker tests.
//!
//! Guards the retention policy (`decide_retention`: drop oldest past
//! max-count, drop aged past max-age, and the two combined) and the
//! worker that applies it: an enabled worker takes a snapshot, reports
//! the count, and deletes expired snapshots via its source. Pins the
//! failing-source -> `WorkerError` path and the skip-first-tick default.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_ops::{OpsContext, RealWriterHandle};
use brain_planner::WriterHandle;
use brain_workers::snapshot::{DeleteFuture, ListFuture, TakeFuture};
use brain_workers::{
    decide_retention, DisabledSnapshotSource, ReplayBudget, RetentionPolicy, SnapshotDesc,
    SnapshotId, SnapshotSource, SnapshotSourceError, SnapshotWorker, WalProgress, Worker,
    WorkerConfig, WorkerContext, WorkerKind,
};
use parking_lot::Mutex;

const DAY_NS: u64 = 24 * 60 * 60 * 1_000_000_000;

/// A log that has grown since the last checkpoint, with no measured replay
/// rate: the worker's first poll finds a checkpoint due.
const GROWN_LOG: WalProgress = WalProgress {
    appended_bytes: 1,
    since_checkpoint_bytes: 1,
};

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

fn make_ops_context() -> (Rc<OpsContext>, tempfile::TempDir) {
    let tempdir = tempfile::tempdir().unwrap();

    let mut parts = brain_workers::test_support::shard_parts(tempdir.path());

    // Seed one entry so the HNSW is non-empty: `do_snapshot_cycle` skips
    // empty-HNSW shards (no semantic state worth checkpointing), but these
    // tests exercise the retention path and need the cycle to actually
    // call the (mock) snapshot source.
    parts
        .hnsw_writer
        .insert(brain_core::MemoryId::pack(0, 1, 1), &[0.0; VECTOR_DIM])
        .unwrap();

    let writer = Arc::new(RealWriterHandle::new(
        parts.stores.clone(),
        parts.hnsw_writer,
    ));
    // The writer and the executor over the one resolver.
    let executor = brain_workers::test_support::executor_over(
        &parts.stores,
        parts.index,
        Arc::new(NopDispatcher) as Arc<dyn Dispatcher>,
        writer as Arc<dyn WriterHandle>,
    );

    (
        Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)),
        tempdir,
    )
}

async fn run_one(
    worker: &SnapshotWorker,
    ops: Rc<OpsContext>,
) -> Result<usize, brain_workers::WorkerError> {
    let shutdown_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let wctx = WorkerContext {
        ops,
        shutdown: shutdown_flag.clone(),
    };
    worker.run_cycle(&wctx).await
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64
}

fn snap(id: u64, taken_at: u64) -> SnapshotDesc {
    SnapshotDesc {
        id: SnapshotId(id),
        taken_at_unix_nanos: taken_at,
        size_bytes: 0,
    }
}

// ===========================================================================
// decide_retention (5).
// ===========================================================================

#[test]
fn empty_snapshots_returns_empty() {
    let r = decide_retention(&[], now_unix_nanos(), RetentionPolicy::default());
    assert!(r.is_empty());
}

#[test]
fn under_max_count_keeps_everything() {
    let now = now_unix_nanos();
    let s = [
        snap(1, now - DAY_NS),
        snap(2, now - 2 * DAY_NS),
        snap(3, now - 3 * DAY_NS),
    ];
    let r = decide_retention(&s, now, RetentionPolicy::default());
    assert!(r.is_empty());
}

#[test]
fn over_max_count_drops_oldest() {
    let now = now_unix_nanos();
    // 10 snapshots, ages 1..=10 days; max_count=7 → drop the 3 oldest.
    let s: Vec<SnapshotDesc> = (1..=10).map(|i| snap(i, now - i * DAY_NS)).collect();
    let policy = RetentionPolicy {
        max_count: 7,
        max_age: Duration::from_secs(365 * 24 * 3600),
    };
    let r = decide_retention(&s, now, policy);
    let mut ids: Vec<u64> = r.into_iter().map(|i| i.0).collect();
    ids.sort();
    assert_eq!(ids, vec![8, 9, 10]);
}

#[test]
fn over_max_age_drops_old_regardless_of_count() {
    let now = now_unix_nanos();
    let s = [
        snap(1, now - DAY_NS),
        snap(2, now - 40 * DAY_NS),
        snap(3, now - 60 * DAY_NS),
    ];
    let policy = RetentionPolicy {
        max_count: 7,
        max_age: Duration::from_secs(30 * 24 * 3600),
    };
    let r = decide_retention(&s, now, policy);
    let mut ids: Vec<u64> = r.into_iter().map(|i| i.0).collect();
    ids.sort();
    assert_eq!(ids, vec![2, 3]);
}

#[test]
fn count_and_age_combined() {
    let now = now_unix_nanos();
    // 10 snapshots, 5 of them older than 30 days.
    let s: Vec<SnapshotDesc> = (1..=10)
        .map(|i| {
            let age_days = if i <= 5 { i * 10 } else { i }; // i=1..5 → 10..50d; 6..10 → 6..10d
            snap(i, now - age_days * DAY_NS)
        })
        .collect();
    let policy = RetentionPolicy {
        max_count: 7,
        max_age: Duration::from_secs(30 * 24 * 3600),
    };
    let r = decide_retention(&s, now, policy);
    let mut ids: Vec<u64> = r.into_iter().map(|i| i.0).collect();
    ids.sort();
    // Old snapshots (i=3,4,5 with age 30,40,50 days) are over max_age.
    // i=3 is age 30d which equals max_age → "age >= max_age" → drop.
    // Sorted newest first (idx 0 = i=10, idx 6 = i=4, idx 7 = i=5...):
    // sorted by taken_at desc: i=10 (6d), 9 (9d), 8 (8d), 7 (7d), 6 (6d), 1 (10d), 2 (20d), 3 (30d), 4 (40d), 5 (50d).
    // Hmm — i=1 has age 10d, i=6 has age 6d. So sort order is
    // 10,9,8,7,6 (all <=10d), then 1 (10d), 2 (20d), 3 (30d), 4 (40d), 5 (50d).
    // max_count=7 means idx 7,8,9 dropped via count → {3,4,5} (sorted by age desc).
    // age >= 30 days drops i=3,4,5. Union = {3,4,5}.
    assert_eq!(ids, vec![3, 4, 5]);
}

#[test]
fn keep_floor_retains_newest_even_when_all_past_max_age() {
    let now = now_unix_nanos();
    // Every snapshot is far older than max_age (30d). Without the
    // keep-floor this would delete ALL of them, leaving nothing to
    // restore from (invariant #7 — the only backup path).
    let s = [
        snap(1, now - 40 * DAY_NS),
        snap(2, now - 50 * DAY_NS),
        snap(3, now - 60 * DAY_NS),
    ];
    let policy = RetentionPolicy {
        max_count: 7,
        max_age: Duration::from_secs(30 * 24 * 3600),
    };
    let r = decide_retention(&s, now, policy);
    let mut ids: Vec<u64> = r.into_iter().map(|i| i.0).collect();
    ids.sort();
    // Newest (id 1, 40d) is kept by the floor; the older two are dropped.
    assert_eq!(
        ids,
        vec![2, 3],
        "keep-floor never deletes the newest snapshot"
    );
}

// ===========================================================================
// Stub sources.
// ===========================================================================

struct StubSource {
    next_id: AtomicU64,
    snapshots: Mutex<Vec<SnapshotDesc>>,
    deleted: Arc<Mutex<Vec<SnapshotId>>>,
    take_age_offset_nanos: u64,
}

impl StubSource {
    fn new() -> Rc<Self> {
        Rc::new(Self {
            next_id: AtomicU64::new(1),
            snapshots: Mutex::new(Vec::new()),
            deleted: Arc::new(Mutex::new(Vec::new())),
            take_age_offset_nanos: 0,
        })
    }
}

impl SnapshotSource for StubSource {
    fn take_snapshot(&self) -> TakeFuture<'_> {
        let id = SnapshotId(self.next_id.fetch_add(1, Ordering::Relaxed));
        let taken_at = now_unix_nanos().saturating_sub(self.take_age_offset_nanos);
        self.snapshots.lock().push(SnapshotDesc {
            id,
            taken_at_unix_nanos: taken_at,
            size_bytes: 0,
        });
        Box::pin(async move { Ok(id) })
    }
    fn list_snapshots(&self) -> ListFuture<'_> {
        let snaps = self.snapshots.lock().clone();
        Box::pin(async move { Ok(snaps) })
    }
    fn delete_snapshot(&self, id: SnapshotId) -> DeleteFuture<'_> {
        self.snapshots.lock().retain(|s| s.id != id);
        self.deleted.lock().push(id);
        Box::pin(async move { Ok(()) })
    }
    fn wal_progress(&self) -> WalProgress {
        GROWN_LOG
    }
}

struct FailingSource;
impl SnapshotSource for FailingSource {
    fn take_snapshot(&self) -> TakeFuture<'_> {
        Box::pin(async { Err(SnapshotSourceError::Failed("disk full".into())) })
    }
    fn list_snapshots(&self) -> ListFuture<'_> {
        Box::pin(async { Err(SnapshotSourceError::Failed("io".into())) })
    }
    fn delete_snapshot(&self, _: SnapshotId) -> DeleteFuture<'_> {
        Box::pin(async { Err(SnapshotSourceError::Failed("io".into())) })
    }
    fn wal_progress(&self) -> WalProgress {
        GROWN_LOG
    }
}

// ===========================================================================
// Source surface (3).
// ===========================================================================

#[test]
fn failed_source_propagates_as_worker_error() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let mut cfg = WorkerConfig::defaults_for(WorkerKind::Snapshot);
        cfg.enabled = true;
        let worker = SnapshotWorker::new(Rc::new(FailingSource)).with_config(cfg);
        let r = run_one(&worker, ops).await;
        assert!(
            matches!(r, Err(brain_workers::WorkerError::Ops(_))),
            "Failed must surface, got {r:?}"
        );
    });
}

/// Holds more snapshots than retention allows, fails every take, and records
/// every delete it is asked to perform.
struct FailingTakeSource {
    snapshots: Vec<SnapshotDesc>,
    deleted: Arc<Mutex<Vec<SnapshotId>>>,
}

impl SnapshotSource for FailingTakeSource {
    fn take_snapshot(&self) -> TakeFuture<'_> {
        Box::pin(async {
            Err(SnapshotSourceError::Failed(
                "sync snapshots root: injected".into(),
            ))
        })
    }
    fn list_snapshots(&self) -> ListFuture<'_> {
        let snaps = self.snapshots.clone();
        Box::pin(async move { Ok(snaps) })
    }
    fn delete_snapshot(&self, id: SnapshotId) -> DeleteFuture<'_> {
        self.deleted.lock().push(id);
        Box::pin(async move { Ok(()) })
    }
    fn wal_progress(&self) -> WalProgress {
        GROWN_LOG
    }
}

#[test]
fn failed_take_never_deletes_older_snapshots() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let now = now_unix_nanos();
        let deleted = Arc::new(Mutex::new(Vec::new()));
        let source = Rc::new(FailingTakeSource {
            snapshots: (1..=9u64)
                .map(|i| snap(i, now.saturating_sub(i * DAY_NS)))
                .collect(),
            deleted: deleted.clone(),
        });
        let mut cfg = WorkerConfig::defaults_for(WorkerKind::Snapshot);
        cfg.enabled = true;
        let worker = SnapshotWorker::new(source as Rc<dyn SnapshotSource>)
            .with_config(cfg)
            .with_retention(RetentionPolicy {
                max_count: 2,
                max_age: Duration::from_secs(24 * 3600),
            });
        let r = run_one(&worker, ops).await;
        assert!(
            matches!(r, Err(brain_workers::WorkerError::Ops(_))),
            "failed take must surface, got {r:?}"
        );
        assert!(
            deleted.lock().is_empty(),
            "older snapshots must be kept after a failed take"
        );
    });
}

// ===========================================================================
// Cycle (3).
// ===========================================================================

#[test]
fn enabled_worker_takes_snapshot_and_reports_count() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let stub = StubSource::new();
        let snaps = stub.clone();
        let mut cfg = WorkerConfig::defaults_for(WorkerKind::Snapshot);
        cfg.enabled = true;
        let worker = SnapshotWorker::new(snaps as Rc<dyn SnapshotSource>).with_config(cfg);
        let processed = run_one(&worker, ops).await.unwrap();
        assert_eq!(processed, 1, "took 1 new snapshot, no retention deletions");
        assert_eq!(stub.snapshots.lock().len(), 1);
    });
}

#[test]
fn enabled_worker_deletes_old_snapshots_per_retention() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let stub = StubSource::new();
        // Pre-seed 9 old snapshots.
        {
            let now = now_unix_nanos();
            let mut g = stub.snapshots.lock();
            for i in 1..=9u64 {
                g.push(SnapshotDesc {
                    id: SnapshotId(100 + i),
                    taken_at_unix_nanos: now.saturating_sub(i * DAY_NS),
                    size_bytes: 0,
                });
            }
            stub.next_id.store(110, Ordering::Relaxed);
        }
        let snaps = stub.clone();
        let mut cfg = WorkerConfig::defaults_for(WorkerKind::Snapshot);
        cfg.enabled = true;
        let worker = SnapshotWorker::new(snaps as Rc<dyn SnapshotSource>)
            .with_config(cfg)
            .with_retention(RetentionPolicy {
                max_count: 7,
                max_age: Duration::from_secs(365 * 24 * 3600),
            });
        // Cycle: takes 1 new (total 10), retention drops 3 → processed = 4.
        let processed = run_one(&worker, ops).await.unwrap();
        assert_eq!(processed, 4);
        assert_eq!(stub.snapshots.lock().len(), 7);
        assert_eq!(stub.deleted.lock().len(), 3);
    });
}

// ===========================================================================
// Worker integration (2).
// ===========================================================================

#[test]
fn default_config_enabled_and_worker_skips_first_tick() {
    glommio_run(|| async {
        let cfg = WorkerConfig::defaults_for(WorkerKind::Snapshot);
        assert!(cfg.enabled, "Snapshot enabled by default post-Task-3");
        // skip-first-tick is a Worker trait method, not a config knob.
        let worker = SnapshotWorker::new(Rc::new(DisabledSnapshotSource));
        assert!(
            brain_workers::Worker::skip_first_tick(&worker),
            "Snapshot worker skips its first tick"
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

// ===========================================================================
// Replay-budget trigger.
// ===========================================================================

/// Reports whatever log growth the test sets and counts the checkpoints taken.
struct GrowingLogSource {
    progress: Cell<WalProgress>,
    taken: Cell<u64>,
}

impl SnapshotSource for GrowingLogSource {
    fn take_snapshot(&self) -> TakeFuture<'_> {
        self.taken.set(self.taken.get() + 1);
        let id = SnapshotId(self.taken.get());
        Box::pin(async move { Ok(id) })
    }
    fn list_snapshots(&self) -> ListFuture<'_> {
        Box::pin(async { Ok(Vec::new()) })
    }
    fn delete_snapshot(&self, _: SnapshotId) -> DeleteFuture<'_> {
        Box::pin(async { Ok(()) })
    }
    fn wal_progress(&self) -> WalProgress {
        self.progress.get()
    }
}

#[test]
fn checkpoint_is_taken_once_wal_bytes_since_the_last_checkpoint_cross_the_replay_threshold() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let measured = brain_core::bounds::ReplayRate::measured(64 << 20, Duration::from_secs(1));
        let budget = ReplayBudget::new(Duration::from_secs(5), measured);
        let source = Rc::new(GrowingLogSource {
            progress: Cell::new(WalProgress::default()),
            taken: Cell::new(0),
        });
        let worker = SnapshotWorker::new(source.clone() as Rc<dyn SnapshotSource>)
            .with_replay_budget(budget);
        let interval = worker.interval_at(measured.unwrap().floor_bytes_per_sec());
        let threshold = interval.wal_bytes();
        assert!(threshold > 0);
        assert_eq!(
            worker.config().interval,
            interval.poll(),
            "the worker polls at the interval's cadence"
        );

        // The appended counter holds still, so the process's own growth rate
        // stays zero and the measured rate alone sets the threshold.
        let appended_bytes = threshold;
        for since_checkpoint_bytes in [0, 1, threshold - 1] {
            source.progress.set(WalProgress {
                appended_bytes,
                since_checkpoint_bytes,
            });
            assert_eq!(run_one(&worker, ops.clone()).await.unwrap(), 0);
            assert_eq!(
                source.taken.get(),
                0,
                "{since_checkpoint_bytes} bytes are under the threshold"
            );
        }

        source.progress.set(WalProgress {
            appended_bytes,
            since_checkpoint_bytes: threshold,
        });
        assert_eq!(run_one(&worker, ops.clone()).await.unwrap(), 1);
        assert_eq!(source.taken.get(), 1, "crossing the threshold checkpoints");

        // The checkpoint resets the bytes since it; the next poll waits again.
        source.progress.set(WalProgress {
            appended_bytes,
            since_checkpoint_bytes: 0,
        });
        assert_eq!(run_one(&worker, ops).await.unwrap(), 0);
        assert_eq!(source.taken.get(), 1);
    });
}
