//! Scheduler integration tests.
//!
//! Drives the trait + scheduler with a `TestWorker` fixture that
//! exposes controllable per-cycle behaviour (work units, error
//! injection, sleep). The ops layer comes from a real `OpsContext`
//! built over a tempdir — these tests don't touch it, but the
//! scheduler's `register` signature requires one.

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_ops::OpsContext;
use brain_workers::{
    drive_batch, Worker, WorkerConfig, WorkerContext, WorkerError, WorkerKind, WorkerScheduler,
};

// ---------------------------------------------------------------------------
// OpsContext fixture (shared by every test). These tests don't exercise
// the ops layer through workers, but the scheduler signature demands one.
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

    let fx = brain_workers::test_support::shard_fixture(
        tempdir.path(),
        Arc::new(NopDispatcher) as Arc<dyn Dispatcher>,
    );
    // The store the sweep reaches, not the shard store.
    let _metadata = fx.tenant.clone();
    let executor = fx.executor;

    (
        Rc::new(brain_ops::test_support::ops_context_for_tests_owning_tempdir(executor)),
        tempdir,
    )
}

// ---------------------------------------------------------------------------
// TestWorker: per-cycle behaviour driven by an injected closure.
// ---------------------------------------------------------------------------

// The Worker trait drops Send+Sync; the test CycleBody alias matches.
type CycleBody =
    Arc<dyn Fn(&WorkerContext) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>>>>>;

struct TestWorker {
    name: &'static str,
    kind: WorkerKind,
    config: WorkerConfig,
    body: CycleBody,
}

impl TestWorker {
    fn new(name: &'static str, kind: WorkerKind, config: WorkerConfig, body: CycleBody) -> Self {
        Self {
            name,
            kind,
            config,
            body,
        }
    }
}

impl Worker for TestWorker {
    fn name(&self) -> &'static str {
        self.name
    }
    fn kind(&self) -> WorkerKind {
        self.kind
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        (self.body)(ctx)
    }
}

fn fast_config() -> WorkerConfig {
    WorkerConfig {
        enabled: true,
        interval: Duration::from_millis(20),
        batch_size: 1,
        max_runtime: Duration::from_secs(1),
    }
}

// Poll a closure until it returns `true` or the deadline elapses.
async fn wait_until<F>(deadline_ms: u64, mut pred: F) -> bool
where
    F: FnMut() -> bool,
{
    let start = std::time::Instant::now();
    let deadline = Duration::from_millis(deadline_ms);
    while start.elapsed() < deadline {
        if pred() {
            return true;
        }
        glommio::timer::sleep(Duration::from_millis(5)).await;
    }
    pred()
}

// ===========================================================================
// Trait conformance (3 tests).
// ===========================================================================

#[test]
fn worker_runs_at_least_once() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let mut sched = WorkerScheduler::new();
        let body: CycleBody = Arc::new(|_ctx| Box::pin(async { Ok(1) }));
        sched
            .register(
                Rc::new(TestWorker::new(
                    "decay",
                    WorkerKind::Decay,
                    fast_config(),
                    body,
                )),
                ops,
            )
            .unwrap();
        let metrics = sched.metrics("decay").unwrap();
        let ran = wait_until(500, || metrics.cycles_total.load(Ordering::Relaxed) >= 2).await;
        sched.shutdown().await.unwrap();
        assert!(
            ran,
            "expected >= 2 cycles, got {}",
            metrics.cycles_total.load(Ordering::Relaxed)
        );
    });
}

#[test]
fn worker_processed_count_feeds_processed_total() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let mut sched = WorkerScheduler::new();
        let body: CycleBody = Arc::new(|_ctx| Box::pin(async { Ok(7) }));
        sched
            .register(
                Rc::new(TestWorker::new(
                    "access_boost",
                    WorkerKind::AccessBoost,
                    fast_config(),
                    body,
                )),
                ops,
            )
            .unwrap();
        let metrics = sched.metrics("access_boost").unwrap();
        let ok = wait_until(500, || {
            let cycles = metrics.cycles_total.load(Ordering::Relaxed);
            let processed = metrics.processed_total.load(Ordering::Relaxed);
            cycles >= 3 && processed == cycles * 7
        })
        .await;
        sched.shutdown().await.unwrap();
        assert!(
            ok,
            "processed_total ({}) must equal 7 × cycles_total ({})",
            metrics.processed_total.load(Ordering::Relaxed),
            metrics.cycles_total.load(Ordering::Relaxed)
        );
    });
}

#[test]
fn disabled_worker_never_executes() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let mut sched = WorkerScheduler::new();
        let body: CycleBody = Arc::new(|_ctx| Box::pin(async { Ok(1) }));
        let cfg = WorkerConfig {
            enabled: false,
            ..fast_config()
        };
        sched
            .register(
                Rc::new(TestWorker::new("snapshot", WorkerKind::Snapshot, cfg, body)),
                ops,
            )
            .unwrap();
        let metrics = sched.metrics("snapshot").unwrap();
        glommio::timer::sleep(Duration::from_millis(200)).await;
        sched.shutdown().await.unwrap();
        assert_eq!(
            metrics.cycles_total.load(Ordering::Relaxed),
            0,
            "disabled worker must not run"
        );
    });
}

// ===========================================================================
// drive_batch helper (4 tests).
// ===========================================================================

#[test]
fn drive_batch_respects_batch_size_bound() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let shutdown_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ctx = WorkerContext {
            ops,
            shutdown: shutdown_flag.clone(),
        };
        let cfg = WorkerConfig {
            enabled: true,
            interval: Duration::from_secs(1),
            batch_size: 10,
            max_runtime: Duration::from_secs(60),
        };
        let processed = drive_batch(&cfg, &ctx, |_| async { Ok::<_, WorkerError>(true) })
            .await
            .unwrap();
        assert_eq!(processed, 10);
    });
}

#[test]
fn drive_batch_respects_max_runtime() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let shutdown_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ctx = WorkerContext {
            ops,
            shutdown: shutdown_flag.clone(),
        };
        let cfg = WorkerConfig {
            enabled: true,
            interval: Duration::from_secs(1),
            batch_size: 10_000,
            max_runtime: Duration::from_millis(120),
        };
        let processed = drive_batch(&cfg, &ctx, |_| async {
            glommio::timer::sleep(Duration::from_millis(20)).await;
            Ok::<_, WorkerError>(true)
        })
        .await
        .unwrap();
        // Each unit takes ~20ms; max_runtime=120ms allows ~6 units before
        // the check terminates. Wide bound to avoid flake.
        assert!(
            (1..=12).contains(&processed),
            "expected 1..=12 units within 120ms, got {processed}"
        );
    });
}

#[test]
fn drive_batch_stops_when_unit_returns_false() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let shutdown_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ctx = WorkerContext {
            ops,
            shutdown: shutdown_flag.clone(),
        };
        let cfg = WorkerConfig {
            enabled: true,
            interval: Duration::from_secs(1),
            batch_size: 100,
            max_runtime: Duration::from_secs(60),
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_clone = calls.clone();
        let processed = drive_batch(&cfg, &ctx, move |_| {
            let calls = calls_clone.clone();
            async move {
                let n = calls.fetch_add(1, Ordering::Relaxed) + 1;
                Ok::<_, WorkerError>(n < 3)
            }
        })
        .await
        .unwrap();
        assert_eq!(processed, 2, "stopped before third call returned false");
        assert_eq!(calls.load(Ordering::Relaxed), 3, "unit was called 3 times");
    });
}

#[test]
fn drive_batch_exits_on_shutdown() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let shutdown_flag = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let ctx = WorkerContext {
            ops,
            shutdown: shutdown_flag.clone(),
        };
        let cfg = WorkerConfig {
            enabled: true,
            interval: Duration::from_secs(1),
            batch_size: 10_000,
            max_runtime: Duration::from_secs(60),
        };
        // Fire shutdown after 30ms.
        let tx_handle = glommio::spawn_local(async move {
            glommio::timer::sleep(Duration::from_millis(30)).await;
            shutdown_flag.store(true, std::sync::atomic::Ordering::Relaxed);
        });
        let processed = drive_batch(&cfg, &ctx, |_| async {
            glommio::timer::sleep(Duration::from_millis(5)).await;
            Ok::<_, WorkerError>(true)
        })
        .await
        .unwrap();
        tx_handle.await;
        // ~6 units in 30ms; bound generously.
        assert!(
            processed < 10_000,
            "shutdown must short-circuit drive_batch, got {processed}"
        );
    });
}

// ===========================================================================
// Lifecycle (3 tests).
// ===========================================================================

#[test]
fn shutdown_waits_for_in_progress_cycle() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let mut sched = WorkerScheduler::new();
        let cycle_finished = Arc::new(AtomicBool::new(false));
        let cycle_finished_clone = cycle_finished.clone();
        let body: CycleBody = Arc::new(move |_ctx| {
            let flag = cycle_finished_clone.clone();
            Box::pin(async move {
                glommio::timer::sleep(Duration::from_millis(150)).await;
                flag.store(true, Ordering::Release);
                Ok(1)
            })
        });
        sched
            .register(
                Rc::new(TestWorker::new(
                    "consolidation",
                    WorkerKind::Consolidation,
                    WorkerConfig {
                        enabled: true,
                        interval: Duration::from_millis(10),
                        batch_size: 1,
                        max_runtime: Duration::from_secs(1),
                    },
                    body,
                )),
                ops,
            )
            .unwrap();

        // Let the cycle kick off.
        glommio::timer::sleep(Duration::from_millis(30)).await;
        assert!(sched.shutdown().await.unwrap(), "scheduler drained");
        assert!(
            cycle_finished.load(Ordering::Acquire),
            "in-progress cycle must complete before shutdown returns"
        );
    });
}

#[test]
fn errors_increment_errors_total_and_loop_continues() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let mut sched = WorkerScheduler::new();
        let call_count = Arc::new(AtomicUsize::new(0));
        let calls_clone = call_count.clone();
        let body: CycleBody = Arc::new(move |_ctx| {
            let calls = calls_clone.clone();
            Box::pin(async move {
                let n = calls.fetch_add(1, Ordering::Relaxed);
                if n == 0 {
                    Err(WorkerError::Ops("first cycle fails".into()))
                } else {
                    Ok(2)
                }
            })
        });
        sched
            .register(
                Rc::new(TestWorker::new(
                    "edge_scrub",
                    WorkerKind::EdgeScrub,
                    fast_config(),
                    body,
                )),
                ops,
            )
            .unwrap();
        let metrics = sched.metrics("edge_scrub").unwrap();
        let ok = wait_until(500, || {
            metrics.errors_total.load(Ordering::Relaxed) >= 1
                && metrics.cycles_total.load(Ordering::Relaxed) >= 1
        })
        .await;
        sched.shutdown().await.unwrap();
        assert!(ok);
        assert!(call_count.load(Ordering::Relaxed) >= 2);
        assert_eq!(metrics.errors_total.load(Ordering::Relaxed), 1);
        // cycles_total only increments for successful cycles; errors don't
        // count toward it (the scheduler only bumps cycles on Ok).
        assert!(metrics.cycles_total.load(Ordering::Relaxed) >= 1);
    });
}

#[test]
fn scheduler_rejects_duplicate_worker_names() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let mut sched = WorkerScheduler::new();
        let body: CycleBody = Arc::new(|_| Box::pin(async { Ok(0) }));
        sched
            .register(
                Rc::new(TestWorker::new(
                    "decay",
                    WorkerKind::Decay,
                    fast_config(),
                    body.clone(),
                )),
                ops.clone(),
            )
            .unwrap();
        let dup = sched.register(
            Rc::new(TestWorker::new(
                "decay",
                WorkerKind::Decay,
                fast_config(),
                body,
            )),
            ops,
        );
        assert!(matches!(dup, Err(WorkerError::Internal(_))));
        sched.shutdown().await.unwrap();
    });
}

#[test]
fn roster_lists_registered_worker_names_sorted() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let mut sched = WorkerScheduler::new();
        assert!(sched.roster().is_empty());
        let body: CycleBody = Arc::new(|_| Box::pin(async { Ok(0) }));
        for (name, kind) in [
            ("snapshot", WorkerKind::Snapshot),
            ("decay", WorkerKind::Decay),
        ] {
            sched
                .register(
                    Rc::new(TestWorker::new(name, kind, fast_config(), body.clone())),
                    ops.clone(),
                )
                .unwrap();
        }
        assert_eq!(sched.roster(), vec!["decay", "snapshot"]);
        sched.shutdown().await.unwrap();
    });
}

// ===========================================================================
// Panic isolation (1 test).
// ===========================================================================

#[test]
fn panic_in_run_cycle_is_isolated_and_shutdown_stays_clean() {
    // A worker whose `run_cycle` panics every tick must NOT (a) kill its own
    // task — it must survive and tick again, (b) affect other workers, or
    // (c) poison `shutdown()` (the stored task's panic must never re-raise at
    // join). A caught panic is counted like an error (`errors_total`).
    //
    // NOTE: relies on the unwinding panic strategy (dev/test default). The
    // release profile sets `panic = "abort"`, under which `catch_unwind`
    // cannot intercept and the process aborts instead — a fail-stop, not a
    // silent cessation.
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let mut sched = WorkerScheduler::new();

        // Panicking worker: panics on every cycle.
        let panic_body: CycleBody = Arc::new(|_ctx| {
            Box::pin(async {
                panic!("invariant: injected worker-cycle panic");
                #[allow(unreachable_code)]
                Ok(0)
            })
        });
        sched
            .register(
                Rc::new(TestWorker::new(
                    "forget_cascade",
                    WorkerKind::ForgetCascade,
                    fast_config(),
                    panic_body,
                )),
                ops.clone(),
            )
            .unwrap();

        // Healthy worker registered alongside it.
        let healthy_body: CycleBody = Arc::new(|_ctx| Box::pin(async { Ok(1) }));
        sched
            .register(
                Rc::new(TestWorker::new(
                    "decay",
                    WorkerKind::Decay,
                    fast_config(),
                    healthy_body,
                )),
                ops,
            )
            .unwrap();

        let panic_metrics = sched.metrics("forget_cascade").unwrap();
        let healthy_metrics = sched.metrics("decay").unwrap();

        // The panicking worker must survive its own panic and tick again:
        // errors_total >= 2 proves the task was not killed by the first panic.
        // The healthy worker keeps ticking independently.
        let ok = wait_until(1000, || {
            panic_metrics.errors_total.load(Ordering::Relaxed) >= 2
                && healthy_metrics.cycles_total.load(Ordering::Relaxed) >= 2
        })
        .await;

        // Shutdown must complete cleanly and NOT propagate the stored panic.
        let shutdown = sched.shutdown().await;

        assert!(
            ok,
            "panicking worker must survive (errors_total={}, need >=2) and healthy \
             worker must keep ticking (cycles_total={}, need >=2)",
            panic_metrics.errors_total.load(Ordering::Relaxed),
            healthy_metrics.cycles_total.load(Ordering::Relaxed),
        );
        assert!(
            shutdown.is_ok(),
            "shutdown must not propagate a worker-cycle panic"
        );
        // A caught panic is counted, never a successful cycle.
        assert_eq!(
            panic_metrics.cycles_total.load(Ordering::Relaxed),
            0,
            "panicking cycles must not count as successful cycles"
        );
        // Panics are also tracked distinctly, so a silently-ceasing-turned-
        // isolated worker is visible in its own series (not just errors_total).
        assert!(
            panic_metrics.panics_total.load(Ordering::Relaxed) >= 2,
            "each isolated panic must bump panics_total (got {})",
            panic_metrics.panics_total.load(Ordering::Relaxed),
        );
        // A logical Err worker never bumps panics_total.
        assert_eq!(
            healthy_metrics.panics_total.load(Ordering::Relaxed),
            0,
            "a healthy worker must never register a panic"
        );
    });
}

#[test]
fn erroring_worker_advances_last_run() {
    // `last_run` tracks the last *attempted* cycle, not the last success.
    // A worker that returns `Err` every tick is still alive; its
    // `last_run_unix_secs` must advance past the default 0 so operators
    // don't read it as a dead worker.
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let mut sched = WorkerScheduler::new();
        let body: CycleBody =
            Arc::new(|_ctx| Box::pin(async { Err(WorkerError::Ops("always fails".into())) }));
        sched
            .register(
                Rc::new(TestWorker::new(
                    "edge_scrub",
                    WorkerKind::EdgeScrub,
                    fast_config(),
                    body,
                )),
                ops,
            )
            .unwrap();
        let metrics = sched.metrics("edge_scrub").unwrap();
        let ok = wait_until(1000, || {
            metrics.errors_total.load(Ordering::Relaxed) >= 1
                && metrics.last_run_unix_secs.load(Ordering::Relaxed) > 0
        })
        .await;
        sched.shutdown().await.unwrap();
        assert!(
            ok,
            "erroring worker must bump errors_total (got {}) AND advance last_run (got {})",
            metrics.errors_total.load(Ordering::Relaxed),
            metrics.last_run_unix_secs.load(Ordering::Relaxed),
        );
        // cycles_total stays 0 — an erroring cycle is not a success.
        assert_eq!(metrics.cycles_total.load(Ordering::Relaxed), 0);
    });
}

#[test]
fn metrics_snapshot_reports_paused_state() {
    // The scheduler's snapshot must carry each worker's live pause state
    // so the admin `GET /v1/workers` list can report paused vs running.
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let mut sched = WorkerScheduler::new();
        let body: CycleBody = Arc::new(|_| Box::pin(async { Ok(1) }));
        sched
            .register(
                Rc::new(TestWorker::new(
                    "decay",
                    WorkerKind::Decay,
                    fast_config(),
                    body,
                )),
                ops,
            )
            .unwrap();

        // Running worker: snapshot reports paused=false.
        let snap = sched.metrics_snapshot();
        let (_, _, m) = snap.iter().find(|(n, _, _)| *n == "decay").unwrap();
        assert!(!m.paused, "a running worker must snapshot paused=false");

        // After pause, the snapshot flips to paused=true.
        assert!(sched.pause("decay"));
        let snap = sched.metrics_snapshot();
        let (_, _, m) = snap.iter().find(|(n, _, _)| *n == "decay").unwrap();
        assert!(m.paused, "a paused worker must snapshot paused=true");

        // Resume flips it back.
        assert!(sched.resume("decay"));
        let snap = sched.metrics_snapshot();
        let (_, _, m) = snap.iter().find(|(n, _, _)| *n == "decay").unwrap();
        assert!(!m.paused, "a resumed worker must snapshot paused=false");

        sched.shutdown().await.unwrap();
    });
}

// ===========================================================================
// Multi-worker (1 test).
// ===========================================================================

#[test]
fn multiple_workers_run_independently() {
    glommio_run(|| async {
        let (ops, _td) = make_ops_context();
        let mut sched = WorkerScheduler::new();
        let body1: CycleBody = Arc::new(|_| Box::pin(async { Ok(1) }));
        let body2: CycleBody = Arc::new(|_| Box::pin(async { Ok(5) }));
        sched
            .register(
                Rc::new(TestWorker::new(
                    "decay",
                    WorkerKind::Decay,
                    WorkerConfig {
                        enabled: true,
                        interval: Duration::from_millis(20),
                        batch_size: 1,
                        max_runtime: Duration::from_secs(1),
                    },
                    body1,
                )),
                ops.clone(),
            )
            .unwrap();
        sched
            .register(
                Rc::new(TestWorker::new(
                    "wal_retention",
                    WorkerKind::WalRetention,
                    WorkerConfig {
                        enabled: true,
                        interval: Duration::from_millis(30),
                        batch_size: 1,
                        max_runtime: Duration::from_secs(1),
                    },
                    body2,
                )),
                ops,
            )
            .unwrap();
        assert_eq!(sched.len(), 2);
        let names = sched.names();
        assert!(names.contains(&"decay"));
        assert!(names.contains(&"wal_retention"));

        let m1 = sched.metrics("decay").unwrap();
        let m2 = sched.metrics("wal_retention").unwrap();
        let ok = wait_until(500, || {
            m1.cycles_total.load(Ordering::Relaxed) >= 2
                && m2.cycles_total.load(Ordering::Relaxed) >= 2
        })
        .await;
        sched.shutdown().await.unwrap();
        assert!(ok, "both workers must run independently");
        // Each worker's processed_total reflects its own per-cycle return.
        assert_eq!(
            m1.processed_total.load(Ordering::Relaxed),
            m1.cycles_total.load(Ordering::Relaxed)
        );
        assert_eq!(
            m2.processed_total.load(Ordering::Relaxed),
            m2.cycles_total.load(Ordering::Relaxed) * 5
        );
    });
}

// ===========================================================================
// Default cadence table (1 test).
//
// Pins each WorkerKind's default interval + enabled flag in one place
// so the per-worker test files don't each re-assert their own cadence.
// ===========================================================================

#[test]
fn default_cadence_table_is_pinned() {
    let cases: &[(WorkerKind, Duration, bool)] = &[
        (WorkerKind::Decay, Duration::from_secs(3600), true),
        (WorkerKind::AccessBoost, Duration::from_secs(10), true),
        (WorkerKind::Consolidation, Duration::from_secs(300), true),
        (WorkerKind::HnswMaintenance, Duration::from_secs(300), true),
        (
            WorkerKind::IdempotencyCleanup,
            Duration::from_secs(3600),
            true,
        ),
        (WorkerKind::SlotReclamation, Duration::from_secs(600), true),
        (WorkerKind::WalRetention, Duration::from_secs(60), true),
        (WorkerKind::EdgeScrub, Duration::from_secs(1800), true),
        (
            WorkerKind::CounterReconcile,
            Duration::from_secs(3600),
            true,
        ),
        (WorkerKind::Statistics, Duration::from_secs(300), true),
        (
            WorkerKind::EmbedderCacheEvict,
            Duration::from_secs(60),
            true,
        ),
        (WorkerKind::Snapshot, Duration::from_secs(3600), true),
    ];
    for (kind, interval, enabled) in cases {
        let cfg = WorkerConfig::defaults_for(*kind);
        assert_eq!(
            cfg.interval,
            *interval,
            "{} default interval drifted",
            kind.name()
        );
        assert_eq!(
            cfg.enabled,
            *enabled,
            "{} default enabled flag drifted",
            kind.name()
        );
    }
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
