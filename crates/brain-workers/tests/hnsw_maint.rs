//! HNSW maintenance worker integration tests.
//!
//! Guards the rebuild-decision policy and its execution: `decide_action`
//! maps tombstone-ratio and measured-recall against thresholds to
//! none / schedule / full-rebuild, and a cycle that decides to rebuild
//! pulls fresh vectors from the rebuild source and atomically swaps the
//! index. Pins that a disabled source skips the swap and that a failing
//! source surfaces as a `WorkerError`.

use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use brain_core::MemoryId;
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::{
    IndexParams, PendingAdmissionError, PendingCapacity, PendingMutation, SharedHnsw,
};
use brain_ops::{OpsContext, RealWriterHandle};
use brain_workers::worker::NotifiedWork;
use brain_workers::{
    decide_action, Action, DisabledRebuildSource, HnswMaintenanceWorker, IndexStats, RebuildSource,
    RebuildSourceError, RebuildThresholds, Worker, WorkerContext, WorkerScheduler,
};
use glommio::timer::sleep;

// ---------------------------------------------------------------------------
// Fixture: real OpsContext + helpers to drive insert / forget on the
// underlying SharedHnsw + writer so the maintenance worker observes
// real stats.
// ---------------------------------------------------------------------------

struct MockDispatcher;
impl Dispatcher for MockDispatcher {
    fn embed<'a>(&'a self, text: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move {
            let mut v = [0.0f32; VECTOR_DIM];
            for (i, b) in text.as_bytes().iter().enumerate() {
                v[i % VECTOR_DIM] += f32::from(*b) / 255.0;
            }
            Ok(v)
        })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move {
            let mut out = Vec::with_capacity(texts.len());
            for t in texts {
                out.push(self.embed(t).await?);
            }
            Ok(out)
        })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0xCD; 16]
    }
}

struct Fixture {
    ctx: Rc<OpsContext>,
    index: SharedHnsw,
    _tempdir: tempfile::TempDir,
}

fn build_fixture() -> Fixture {
    let tempdir = tempfile::tempdir().unwrap();

    let fx = brain_workers::test_support::shard_fixture(
        tempdir.path(),
        Arc::new(MockDispatcher) as Arc<dyn Dispatcher>,
    );
    let index = fx.index.clone();
    let executor = fx.executor;

    Fixture {
        ctx: Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)),
        index,
        _tempdir: tempdir,
    }
}

fn make_id(slot: u64) -> MemoryId {
    let mut b = [0u8; 16];
    b[8..16].copy_from_slice(&slot.to_be_bytes());
    MemoryId::from_be_bytes(b)
}

fn make_vector(seed: u64) -> [f32; VECTOR_DIM] {
    let mut v = [0.0f32; VECTOR_DIM];
    v[(seed as usize) % VECTOR_DIM] = 1.0;
    v
}

async fn run_one(
    worker: &HnswMaintenanceWorker,
    ops: Rc<OpsContext>,
) -> Result<usize, brain_workers::WorkerError> {
    let wctx = WorkerContext {
        ops,
        shutdown: Arc::new(AtomicBool::new(false)),
    };
    worker.run_cycle(&wctx).await
}

/// Stub that returns a captured snapshot.
struct StubRebuildSource {
    vectors: Vec<(MemoryId, [f32; VECTOR_DIM])>,
}
impl RebuildSource<{ VECTOR_DIM }> for StubRebuildSource {
    fn snapshot_vectors(&self) -> Result<Vec<(MemoryId, [f32; VECTOR_DIM])>, RebuildSourceError> {
        Ok(self.vectors.clone())
    }
}

/// Stub that always fails.
struct FailingRebuildSource;
impl RebuildSource<{ VECTOR_DIM }> for FailingRebuildSource {
    fn snapshot_vectors(&self) -> Result<Vec<(MemoryId, [f32; VECTOR_DIM])>, RebuildSourceError> {
        Err(RebuildSourceError::Failed("boom".into()))
    }
}

// ===========================================================================
// decide_action (6).
// ===========================================================================

fn stats(ratio: f32, recall: f32) -> IndexStats {
    IndexStats {
        total_entries: 100,
        tombstone_count: (ratio * 100.0) as usize,
        tombstone_ratio: ratio,
        recall_estimate: recall,
    }
}

#[test]
fn none_below_all_thresholds() {
    let a = decide_action(stats(0.10, 1.0), RebuildThresholds::default());
    assert_eq!(a, Action::None);
}

#[test]
fn full_rebuild_when_tombstone_above_30() {
    let a = decide_action(stats(0.35, 1.0), RebuildThresholds::default());
    assert_eq!(a, Action::FullRebuild);
}

#[test]
fn full_rebuild_when_recall_below_90() {
    let a = decide_action(stats(0.0, 0.85), RebuildThresholds::default());
    assert_eq!(a, Action::FullRebuild);
}

#[test]
fn schedule_when_tombstone_between_15_and_30() {
    let a = decide_action(stats(0.20, 1.0), RebuildThresholds::default());
    assert_eq!(a, Action::ScheduleRebuildSoon);
}

#[test]
fn schedule_when_recall_between_90_and_93() {
    let a = decide_action(stats(0.0, 0.91), RebuildThresholds::default());
    assert_eq!(a, Action::ScheduleRebuildSoon);
}

#[test]
fn custom_thresholds_honoured() {
    let t = RebuildThresholds {
        tombstone_full_rebuild: 0.5,
        recall_full_rebuild: 0.5,
        tombstone_schedule: 0.4,
        recall_schedule: 0.6,
    };
    // ratio=0.35 would be FullRebuild under defaults, but under
    // custom thresholds it's below schedule and full → None.
    let a = decide_action(stats(0.35, 1.0), t);
    assert_eq!(a, Action::None);
}

// ===========================================================================
// Stats collection (2).
// ===========================================================================

#[test]
fn cycle_observes_zero_tombstones_initially() {
    glommio_run(|| async {
        let fix = build_fixture();
        let worker = HnswMaintenanceWorker::new(Arc::new(DisabledRebuildSource));
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 0);
        assert_eq!(fix.index.tombstone_count(), 0);
    });
}

#[test]
fn cycle_reports_tombstone_after_forget_and_attempts_rebuild() {
    glommio_run(|| async {
        // Build an index with 4 entries and tombstone 2 → 50% > 30% →
        // FullRebuild. With DisabledRebuildSource, the rebuild is a
        // logged no-op (processed=0); the tombstones remain.
        let fix = build_fixture();
        let (_other, mut writer) = SharedHnsw::new(IndexParams::default_v1()).unwrap();
        let _ = (_other, &mut writer); // sink unused
                                       // We need to mutate the live index. The fixture's `index` is a
                                       // reader; the writer side is owned by RealWriterHandle. Reach
                                       // through it: insert and mark_tombstoned via the shared mutex.
                                       // Easiest path: build a fresh (shared, writer) and rebuild into
                                       // the live index. But for this test we just want to observe
                                       // tombstone_count > 0 from the worker — we can swap a populated
                                       // index in directly.
        let (replacement_reader, mut replacement_writer) =
            SharedHnsw::new(IndexParams::default_v1()).unwrap();
        for slot in 1..=4u64 {
            replacement_writer
                .insert(make_id(slot), &make_vector(slot))
                .unwrap();
        }
        replacement_writer.mark_tombstoned(make_id(1)).unwrap();
        replacement_writer.mark_tombstoned(make_id(2)).unwrap();
        // Take ownership of the new HnswIndex by re-creating with the
        // worker-side `swap` API. We can do this by reading what we have
        // through the new reader's params and rebuild — but simplest is
        // to construct an `HnswIndex` directly and call swap on the
        // fixture's index.
        let params = fix.index.params();
        let source: Vec<_> = (1..=4u64)
            .map(|slot| (make_id(slot), make_vector(slot)))
            .collect();
        let (mut new_idx, _r) = brain_index::rebuild::rebuild_impl(params, source).unwrap();
        new_idx.mark_tombstoned(make_id(1)).unwrap();
        new_idx.mark_tombstoned(make_id(2)).unwrap();
        fix.index.swap(new_idx);
        let _ = replacement_reader; // not used; exists to keep the writer alive

        assert_eq!(fix.index.len(), 4);
        assert_eq!(fix.index.tombstone_count(), 2);

        let worker = HnswMaintenanceWorker::new(Arc::new(DisabledRebuildSource));
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 0, "disabled source can't rebuild");
        assert_eq!(
            fix.index.tombstone_count(),
            2,
            "tombstones remain after disabled-source cycle"
        );
    });
}

// ===========================================================================
// Rebuild source (3).
// ===========================================================================

#[test]
fn failed_source_propagates_error_as_worker_error() {
    glommio_run(|| async {
        let fix = build_fixture();
        // Force a FullRebuild action with low thresholds.
        let (params, _w) = (fix.index.params(), ()); // shadowing to avoid unused warning
        let _ = params;
        let source: Vec<_> = (1..=4u64)
            .map(|slot| (make_id(slot), make_vector(slot)))
            .collect();
        let (mut new_idx, _r) =
            brain_index::rebuild::rebuild_impl(fix.index.params(), source).unwrap();
        new_idx.mark_tombstoned(make_id(1)).unwrap();
        new_idx.mark_tombstoned(make_id(2)).unwrap();
        fix.index.swap(new_idx);

        let worker = HnswMaintenanceWorker::new(Arc::new(FailingRebuildSource));
        let res = run_one(&worker, fix.ctx).await;
        assert!(
            matches!(res, Err(brain_workers::WorkerError::Ops(_))),
            "failing source must surface as WorkerError::Ops, got {res:?}"
        );
    });
}

// ===========================================================================
// Cycle (3).
// ===========================================================================

#[test]
fn cycle_with_no_action_returns_zero() {
    glommio_run(|| async {
        let fix = build_fixture();
        let worker = HnswMaintenanceWorker::new(Arc::new(DisabledRebuildSource));
        assert_eq!(run_one(&worker, fix.ctx).await.unwrap(), 0);
    });
}

#[test]
fn full_rebuild_via_stub_source_swaps_index_and_returns_one() {
    glommio_run(|| async {
        let fix = build_fixture();
        // Seed 4 entries + 2 tombstones → 50% ratio → FullRebuild.
        let source: Vec<_> = (1..=4u64)
            .map(|slot| (make_id(slot), make_vector(slot)))
            .collect();
        let (mut new_idx, _r) =
            brain_index::rebuild::rebuild_impl(fix.index.params(), source).unwrap();
        new_idx.mark_tombstoned(make_id(1)).unwrap();
        new_idx.mark_tombstoned(make_id(2)).unwrap();
        fix.index.swap(new_idx);
        assert_eq!(fix.index.tombstone_count(), 2);

        // Stub returns only the 2 active ids so the rebuilt index has
        // zero tombstones.
        let stub = StubRebuildSource {
            vectors: vec![(make_id(3), make_vector(3)), (make_id(4), make_vector(4))],
        };
        let worker = HnswMaintenanceWorker::new(Arc::new(stub));
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 1, "FullRebuild + stub source → 1 rebuild");

        assert_eq!(fix.index.len(), 2);
        assert_eq!(fix.index.tombstone_count(), 0);
        assert!(fix.index.contains(make_id(3)));
        assert!(fix.index.contains(make_id(4)));
    });
}

#[test]
fn disabled_source_with_rebuild_needed_returns_zero_no_swap() {
    glommio_run(|| async {
        let fix = build_fixture();
        // Force FullRebuild action.
        let source: Vec<_> = (1..=4u64)
            .map(|slot| (make_id(slot), make_vector(slot)))
            .collect();
        let (mut new_idx, _r) =
            brain_index::rebuild::rebuild_impl(fix.index.params(), source).unwrap();
        new_idx.mark_tombstoned(make_id(1)).unwrap();
        new_idx.mark_tombstoned(make_id(2)).unwrap();
        fix.index.swap(new_idx);
        let pre_count = fix.index.tombstone_count();
        assert_eq!(pre_count, 2);

        let worker = HnswMaintenanceWorker::new(Arc::new(DisabledRebuildSource));
        let processed = run_one(&worker, fix.ctx).await.unwrap();
        assert_eq!(processed, 0);
        assert_eq!(
            fix.index.tombstone_count(),
            pre_count,
            "disabled source must not swap the index"
        );
    });
}

struct CountingSource<F> {
    calls: AtomicUsize,
    on_call: F,
}

impl<F> CountingSource<F>
where
    F: Fn(usize) -> Result<(), RebuildSourceError>,
{
    fn new(on_call: F) -> Self {
        Self {
            calls: AtomicUsize::new(0),
            on_call,
        }
    }
}

impl<F> RebuildSource<VECTOR_DIM> for CountingSource<F>
where
    F: Fn(usize) -> Result<(), RebuildSourceError> + Send + Sync + 'static,
{
    fn snapshot_vectors(&self) -> Result<Vec<(MemoryId, [f32; VECTOR_DIM])>, RebuildSourceError> {
        let call = self.calls.fetch_add(1, Ordering::Relaxed);
        (self.on_call)(call)?;
        Ok(Vec::new())
    }
}

fn count_fixture<T>(prepare: impl FnOnce(&mut brain_index::Writer) -> T) -> (Fixture, T) {
    let tempdir = tempfile::tempdir().unwrap();
    let parts = brain_workers::test_support::shard_parts(tempdir.path());
    let (index, mut writer) = SharedHnsw::new_with_pending_capacity(
        IndexParams::default_v1(),
        PendingCapacity::new(4).unwrap(),
    )
    .unwrap();
    let prepared = prepare(&mut writer);
    let writer = Arc::new(RealWriterHandle::new(parts.stores.clone(), writer));
    let executor = brain_workers::test_support::executor_over(
        &parts.stores,
        index.clone(),
        Arc::new(MockDispatcher),
        writer,
    );
    let fixture = Fixture {
        ctx: Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)),
        index,
        _tempdir: tempdir,
    };
    (fixture, prepared)
}

fn worker_context(fixture: &Fixture) -> WorkerContext {
    WorkerContext {
        ops: fixture.ctx.clone(),
        shutdown: Arc::new(AtomicBool::new(false)),
    }
}

fn seed_below_threshold_refusal(writer: &mut brain_index::Writer) {
    writer.mark_tombstoned(make_id(1)).unwrap();
    assert!(matches!(
        writer.try_reserve(4),
        Err(PendingAdmissionError::Full {
            requested: 4,
            available: 3
        })
    ));
}

#[test]
fn stale_count_wake_does_not_rebuild() {
    glommio_run(|| async {
        let (fixture, reservation) = count_fixture(|writer| {
            writer.insert(make_id(1), &make_vector(1)).unwrap();
            writer.insert(make_id(2), &make_vector(2)).unwrap();
            writer.try_reserve(1).unwrap()
        });
        let reservation = Mutex::new(Some(reservation));
        let source = Arc::new(CountingSource::new(move |_| {
            if let Some(reservation) = reservation.lock().unwrap().take() {
                reservation.commit(&[PendingMutation::Upsert(make_id(3), &make_vector(3))]);
            }
            Ok(())
        }));
        let worker = HnswMaintenanceWorker::new(source.clone()).with_pending_count(&fixture.index);
        let wake = worker.work_notification().unwrap();
        let ctx = worker_context(&fixture);

        wake.try_recv().unwrap();
        assert!(matches!(
            worker.run_notified_work(&ctx).await.unwrap(),
            NotifiedWork::Complete(1)
        ));
        assert_eq!(fixture.index.pending_len(), 1);
        assert_eq!(source.calls.load(Ordering::Relaxed), 1);

        wake.try_recv().unwrap();
        assert!(matches!(
            worker.run_notified_work(&ctx).await.unwrap(),
            NotifiedWork::Complete(0)
        ));
        assert_eq!(source.calls.load(Ordering::Relaxed), 1);
    });
}

#[test]
fn below_threshold_refusal_publishes() {
    glommio_run(|| async {
        let (fixture, ()) = count_fixture(seed_below_threshold_refusal);
        let source = Arc::new(CountingSource::new(|_| Ok(())));
        let worker = HnswMaintenanceWorker::new(source.clone()).with_pending_count(&fixture.index);
        let ctx = worker_context(&fixture);

        worker.work_notification().unwrap().try_recv().unwrap();
        assert_eq!(fixture.index.tombstone_count(), 1);
        assert!(matches!(
            worker.run_notified_work(&ctx).await.unwrap(),
            NotifiedWork::Complete(1)
        ));
        assert_eq!(source.calls.load(Ordering::Relaxed), 1);
        assert_eq!(fixture.index.tombstone_count(), 0);
    });
}

#[test]
fn count_source_error_keeps_refusal_demand_for_retry() {
    glommio_run(|| async {
        let (fixture, ()) = count_fixture(seed_below_threshold_refusal);
        let source = Arc::new(CountingSource::new(|call| {
            if call == 0 {
                return Err(RebuildSourceError::Failed("boom".into()));
            }
            Ok(())
        }));
        let worker = HnswMaintenanceWorker::new(source.clone()).with_pending_count(&fixture.index);
        let name = worker.name();
        assert_eq!(fixture.index.tombstone_count(), 1);

        let mut scheduler = WorkerScheduler::new();
        scheduler
            .register(Rc::new(worker), fixture.ctx.clone())
            .unwrap();
        assert!(scheduler.pause(name));
        let metrics = scheduler.metrics(name).unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while metrics.snapshot().processed_total == 0 && Instant::now() < deadline {
            sleep(Duration::from_millis(10)).await;
        }

        assert!(scheduler.shutdown().await.unwrap());
        let snapshot = metrics.snapshot();
        assert_eq!(snapshot.errors_total, 1);
        assert_eq!(snapshot.processed_total, 1, "scheduled retry must publish");
        assert_eq!(source.calls.load(Ordering::Relaxed), 2);
        assert_eq!(fixture.index.tombstone_count(), 0);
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
