//! Replay checkpoint trigger and overrun guarantees.

use std::cell::Cell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::{Duration, Instant};

use brain_core::bounds::{
    checkpoint_interval, CheckpointOverrun, ReplayRate, DEFAULT_BOOT_REPLAY_BUDGET,
};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_ops::{OpsContext, RealWriterHandle};
use brain_planner::WriterHandle;
use brain_workers::snapshot::{DeleteFuture, ListFuture, TakeFuture};
use brain_workers::{
    CheckpointFuture, CheckpointSource, CheckpointWorker, ReplayBudget, SnapshotId, SnapshotSource,
    WalProgress, Worker, WorkerContext,
};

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

    // A nonempty memory index makes the checkpoint worker eligible to run.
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
    worker: &CheckpointWorker,
    ops: Rc<OpsContext>,
) -> Result<usize, brain_workers::WorkerError> {
    let shutdown_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
    let wctx = WorkerContext {
        ops,
        shutdown: shutdown_flag.clone(),
    };
    worker.run_cycle(&wctx).await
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

#[derive(Default)]
struct Source {
    progress: Cell<WalProgress>,
    checkpoint_calls: Cell<usize>,
    take_calls: Cell<usize>,
    list_calls: Cell<usize>,
    delete_calls: Cell<usize>,
    delay: Cell<Duration>,
    polled_at: Cell<Option<Instant>>,
    checkpoint_started: Cell<Option<Instant>>,
    checkpoint_elapsed: Cell<Duration>,
}

impl CheckpointSource for Source {
    fn checkpoint(&self) -> CheckpointFuture<'_> {
        Box::pin(async move {
            self.checkpoint_calls.set(self.checkpoint_calls.get() + 1);
            let started = Instant::now();
            self.checkpoint_started.set(Some(started));
            if !self.delay.get().is_zero() {
                glommio::timer::sleep(self.delay.get()).await;
            }
            self.checkpoint_elapsed.set(started.elapsed());
            Ok(())
        })
    }

    fn wal_progress(&self) -> WalProgress {
        self.polled_at.set(Some(Instant::now()));
        self.progress.get()
    }
}

impl SnapshotSource for Source {
    fn take_snapshot(&self) -> TakeFuture<'_> {
        self.take_calls.set(self.take_calls.get() + 1);
        Box::pin(async { Ok(SnapshotId(1)) })
    }

    fn list_snapshots(&self) -> ListFuture<'_> {
        self.list_calls.set(self.list_calls.get() + 1);
        Box::pin(async { Ok(Vec::new()) })
    }

    fn delete_snapshot(&self, _: SnapshotId) -> DeleteFuture<'_> {
        self.delete_calls.set(self.delete_calls.get() + 1);
        Box::pin(async { Ok(()) })
    }
}

#[test]
fn a_fresh_saturated_shard_checkpoints_without_touching_backup_bundles() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let source = Rc::new(Source::default());
        source.progress.set(WalProgress {
            appended_bytes: u64::MAX,
            since_checkpoint_bytes: u64::MAX,
        });
        let worker = CheckpointWorker::new(source.clone());
        // Half the budget is reserved for the poll.
        assert_eq!(worker.config().interval, DEFAULT_BOOT_REPLAY_BUDGET / 2);
        assert!(worker.skip_first_tick());
        assert_eq!(run_one(&worker, ops).await.unwrap(), 1);
        assert_eq!(source.checkpoint_calls.get(), 1);
        assert_eq!(source.take_calls.get(), 0);
        assert_eq!(source.list_calls.get(), 0);
        assert_eq!(source.delete_calls.get(), 0);
    });
}

fn measured_budget() -> ReplayBudget {
    // A synthetic floor from replaying 64 MiB in one second.
    let measured = ReplayRate::measured(64 << 20, Duration::from_secs(1));
    ReplayBudget::new(DEFAULT_BOOT_REPLAY_BUDGET, measured)
}

#[test]
fn only_wal_growth_at_or_above_the_threshold_triggers_a_checkpoint() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let source = Rc::new(Source::default());
        let worker = CheckpointWorker::new(source.clone()).with_replay_budget(measured_budget());
        let threshold = worker.interval_in_force().wal_bytes();
        assert!(threshold > 0);

        // The cumulative append counter stays fixed to isolate the measured floor.
        for (since_checkpoint_bytes, calls) in [(0, 0), (threshold - 1, 0), (threshold, 1), (0, 0)]
        {
            source.progress.set(WalProgress {
                appended_bytes: threshold,
                since_checkpoint_bytes,
            });
            assert_eq!(run_one(&worker, ops.clone()).await.unwrap(), calls);
        }
        assert_eq!(source.checkpoint_calls.get(), 1);
    });
}

#[test]
fn checkpoint_overrun_reserves_the_bytes_appended_at_the_observed_peak() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let source = Rc::new(Source::default());
        let budget = measured_budget();
        let floor = budget.measured().unwrap().floor_bytes_per_sec();
        let worker = CheckpointWorker::new(source.clone()).with_replay_budget(budget);
        assert_eq!(run_one(&worker, ops.clone()).await.unwrap(), 0);
        let first_poll = source.polled_at.get().unwrap();
        let after_first = Instant::now();

        // Give the live rate a measurable interval and keep its peak below the
        // replay floor by appending at most one millisecond's worth at that floor.
        let delay = Duration::from_millis(30);
        glommio::timer::sleep(delay).await;
        let bytes = (floor * Duration::from_millis(1).as_secs_f64()) as u64;
        source.delay.set(delay);
        source.progress.set(WalProgress {
            appended_bytes: bytes,
            since_checkpoint_bytes: u64::MAX,
        });

        let before = Instant::now();
        assert_eq!(run_one(&worker, ops.clone()).await.unwrap(), 1);
        let after = Instant::now();
        let second_poll = source.polled_at.get().unwrap();

        // The worker observes each poll after its source returns. The timer
        // measured by the source is inside the time measured by the worker.
        let started = source.checkpoint_started.get().unwrap();
        let min_peak = bytes as f64 / started.duration_since(first_poll).as_secs_f64();
        let max_peak = bytes as f64 / second_poll.duration_since(after_first).as_secs_f64();
        let min_duration = source.checkpoint_elapsed.get();
        let max_duration = after.duration_since(before);
        assert!(min_duration >= delay);
        let min_threshold = checkpoint_interval(
            floor,
            budget.budget(),
            CheckpointOverrun::new(max_duration, max_peak),
        )
        .wal_bytes();
        let max_threshold = checkpoint_interval(
            floor,
            budget.budget(),
            CheckpointOverrun::new(min_duration, min_peak),
        )
        .wal_bytes();
        let actual = worker.interval_in_force().wal_bytes();
        let no_overrun =
            checkpoint_interval(floor, budget.budget(), CheckpointOverrun::NONE).wal_bytes();
        assert!((min_threshold..=max_threshold).contains(&actual));
        assert!(actual < no_overrun);

        source.delay.set(Duration::ZERO);
        assert_eq!(run_one(&worker, ops).await.unwrap(), 1);
        assert_eq!(worker.interval_in_force().wal_bytes(), actual);
    });
}
