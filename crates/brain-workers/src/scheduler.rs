//! The per-shard worker scheduler.
//!
//! The scheduler runs **inside a Glommio executor** — one per shard.
//! `register(...)` spawns one
//! `glommio::Task` per worker via `spawn_local`. Each task runs the
//! standard `worker_loop`. Optional cycles run on the interval or on
//! request while enabled and unpaused. Mandatory work runs on notification
//! independently of those controls. The loop checks shutdown before dispatch.
//!
//! Shutdown: set the flag, await every spawned `Task<()>` with a 5 s
//! soft budget. Tasks still alive after the budget
//! are cancelled (Glommio `Task::cancel`). Workers then drain blocking jobs.

use std::cell::Cell;
use std::collections::HashMap;
use std::panic::AssertUnwindSafe;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_metadata::frames::reclaim::FrameRefusalReason;
use brain_ops::metrics::{BusyTimed, BusyWork, WorkerBusyIndex, BUSY_WORKER_COUNT};
use brain_ops::OpsContext;
use futures_lite::FutureExt;
use futures_util::future::{join_all, FutureExt as UtilFutureExt};
use glommio::timer::sleep;
use glommio::{Latency, Shares, Task, TaskQueueHandle};
use tokio::sync::watch;
use tracing::{debug, error, info, warn, Instrument};

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::metrics::WorkerMetrics;
use crate::worker::{NotifiedWork, Worker};

const BUSY_WORKER_KINDS: [WorkerKind; BUSY_WORKER_COUNT] = [
    WorkerKind::Decay,
    WorkerKind::AccessBoost,
    WorkerKind::Consolidation,
    WorkerKind::HnswMaintenance,
    WorkerKind::IdempotencyCleanup,
    WorkerKind::SlotReclamation,
    WorkerKind::WalRetention,
    WorkerKind::EdgeScrub,
    WorkerKind::CounterReconcile,
    WorkerKind::EmbedderCacheEvict,
    WorkerKind::Snapshot,
    WorkerKind::Backfill,
    WorkerKind::ForgetCascade,
    WorkerKind::SchemaMigration,
    WorkerKind::SupersessionSweeper,
    WorkerKind::StatementReclaim,
    WorkerKind::FrameReclaim,
    WorkerKind::PredicateGc,
    WorkerKind::AuditLogSweeper,
    WorkerKind::LlmCacheSweeper,
    WorkerKind::StaleExtractionDetector,
    WorkerKind::EntityGc,
    WorkerKind::EntityCollect,
    WorkerKind::AutoEdge,
    WorkerKind::Extractor,
    WorkerKind::TemporalEdge,
    WorkerKind::CausalEdge,
    WorkerKind::StatementEmbed,
    WorkerKind::ConfidenceSweep,
    WorkerKind::AmbiguityResolver,
    WorkerKind::SpaceGraphWarm,
    WorkerKind::Residency,
    WorkerKind::SpaceLink,
    WorkerKind::SpaceConsolidation,
];
const fn busy_worker_slot(kind: WorkerKind) -> usize {
    match kind {
        WorkerKind::Decay
        | WorkerKind::AccessBoost
        | WorkerKind::Consolidation
        | WorkerKind::HnswMaintenance
        | WorkerKind::IdempotencyCleanup
        | WorkerKind::SlotReclamation
        | WorkerKind::WalRetention
        | WorkerKind::EdgeScrub
        | WorkerKind::CounterReconcile
        | WorkerKind::EmbedderCacheEvict
        | WorkerKind::Snapshot
        | WorkerKind::Backfill
        | WorkerKind::ForgetCascade
        | WorkerKind::SchemaMigration
        | WorkerKind::SupersessionSweeper
        | WorkerKind::StatementReclaim
        | WorkerKind::FrameReclaim
        | WorkerKind::PredicateGc
        | WorkerKind::AuditLogSweeper
        | WorkerKind::LlmCacheSweeper
        | WorkerKind::StaleExtractionDetector
        | WorkerKind::EntityGc
        | WorkerKind::EntityCollect
        | WorkerKind::AutoEdge
        | WorkerKind::Extractor
        | WorkerKind::TemporalEdge
        | WorkerKind::CausalEdge
        | WorkerKind::StatementEmbed
        | WorkerKind::ConfidenceSweep
        | WorkerKind::AmbiguityResolver
        | WorkerKind::SpaceGraphWarm
        | WorkerKind::Residency
        | WorkerKind::SpaceLink
        | WorkerKind::SpaceConsolidation => kind as usize,
    }
}

const _: () = {
    let mut index = 0;
    while index < BUSY_WORKER_KINDS.len() {
        assert!(busy_worker_slot(BUSY_WORKER_KINDS[index]) == index);
        index += 1;
    }
};

const NOTIFIED_RETRY_DELAY: Duration = Duration::from_secs(1);
const SHUTDOWN_DRAIN_BUDGET: Duration = Duration::from_secs(5);
// Long waits use steps that fit Glommio's io_uring timeout.
const MAX_OPTIONAL_SLEEP: Duration = Duration::from_secs(86_400);

/// Cadences that can change while the scheduler is running.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LiveWorkerIntervals {
    embedder_cache_eviction: Duration,
}

impl LiveWorkerIntervals {
    /// Accepts positive intervals that can be scheduled on the monotonic clock.
    #[must_use]
    pub fn new(embedder_cache_eviction: Duration) -> Option<Self> {
        if embedder_cache_eviction.is_zero()
            || Instant::now()
                .checked_add(embedder_cache_eviction)
                .is_none()
        {
            return None;
        }
        Some(Self {
            embedder_cache_eviction,
        })
    }

    #[must_use]
    pub fn embedder_cache_eviction(self) -> Duration {
        self.embedder_cache_eviction
    }
}

#[derive(Clone, Copy)]
struct VersionedInterval {
    duration: Duration,
    // Tracks cadence changes even when the watched duration returns to its prior value.
    revision: u64,
}

impl VersionedInterval {
    fn new(duration: Duration) -> Self {
        Self {
            duration,
            revision: 0,
        }
    }

    fn update(&mut self, duration: Duration) -> bool {
        if self.duration == duration {
            return false;
        }
        self.duration = duration;
        self.revision = self.revision.wrapping_add(1);
        true
    }
}

struct IntervalSnapshot {
    embedder_cache_eviction: VersionedInterval,
}

/// Shares a single cadence snapshot with the subscribed shard schedulers.
#[derive(Clone)]
pub struct LiveWorkerIntervalPublisher {
    sender: watch::Sender<IntervalSnapshot>,
}

impl LiveWorkerIntervalPublisher {
    #[must_use]
    pub fn new(initial: LiveWorkerIntervals) -> Self {
        let (sender, _) = watch::channel(IntervalSnapshot {
            embedder_cache_eviction: VersionedInterval::new(initial.embedder_cache_eviction()),
        });
        Self { sender }
    }

    #[must_use]
    pub fn current(&self) -> LiveWorkerIntervals {
        let snapshot = self.sender.borrow();
        LiveWorkerIntervals {
            embedder_cache_eviction: snapshot.embedder_cache_eviction.duration,
        }
    }

    /// Publishes the cadence and wakes subscribers only when it differs.
    pub fn publish(&self, intervals: LiveWorkerIntervals) {
        self.sender.send_if_modified(|current| {
            current
                .embedder_cache_eviction
                .update(intervals.embedder_cache_eviction())
        });
    }
}

/// Per-worker control surface.
///
/// - `paused`: when true, the loop skips `run_cycle` but keeps
///   ticking on its interval. Set by `WorkerScheduler::pause` /
///   `::resume`.
/// - `wake_tx`/`wake_rx`: a bounded `flume` channel the loop races
///   against `sleep(interval)`. `WorkerScheduler::run_now` sends a
///   unit value; the loop wakes immediately and runs the next
///   cycle. Bounded(1) coalesces multiple run-now signals into one
///   wakeup.
pub struct WorkerControls {
    pub paused: AtomicBool,
    pub wake_tx: flume::Sender<()>,
    pub wake_rx: flume::Receiver<()>,
}

impl WorkerControls {
    fn new() -> Arc<Self> {
        let (wake_tx, wake_rx) = flume::bounded(1);
        Arc::new(Self {
            paused: AtomicBool::new(false),
            wake_tx,
            wake_rx,
        })
    }
}

/// Per-worker entry tracked by the scheduler.
pub struct WorkerHandle {
    pub name: &'static str,
    pub kind: WorkerKind,
    pub config: WorkerConfig,
    pub metrics: Arc<WorkerMetrics>,
    pub controls: Arc<WorkerControls>,
    task: Task<()>,
    worker: Rc<dyn Worker>,
    cycle_in_flight: Rc<Cell<bool>>,
}

impl WorkerHandle {
    async fn join_with_budget(
        self,
        deadline: impl std::future::Future<Output = ()>,
    ) -> JoinOutcome {
        let Self {
            name,
            mut task,
            cycle_in_flight,
            ..
        } = self;
        let join = async {
            Pin::new(&mut task).await;
            JoinOutcome::Joined
        };
        let timeout = async {
            deadline.await;
            let cancelled = if cycle_in_flight.get() {
                Cancelled::MidCycle
            } else {
                Cancelled::Idle
            };
            JoinOutcome::Cancelled(cancelled)
        };
        let outcome = join.or(timeout).await;
        match &outcome {
            JoinOutcome::Joined => debug!(worker = name, "worker exited cleanly"),
            JoinOutcome::Cancelled(cancelled) => {
                cancelled.log(name);
                task.cancel().await;
            }
        }
        outcome
    }
}

enum JoinOutcome {
    Joined,
    Cancelled(Cancelled),
}

enum Cancelled {
    Idle,
    MidCycle,
}

impl Cancelled {
    fn log(&self, name: &'static str) {
        match self {
            Self::Idle => debug!(worker = name, "shutdown timed out; cancelling idle worker"),
            Self::MidCycle => warn!(worker = name, "shutdown timed out; cancelling worker cycle"),
        }
    }
}

#[derive(Default)]
struct ShutdownSummary {
    joined: usize,
    cancelled_idle: usize,
    cancelled_mid_cycle: usize,
    elapsed_ms: u64,
}

impl ShutdownSummary {
    fn log(&self) {
        info!(
            workers_joined = self.joined,
            cancelled_idle = self.cancelled_idle,
            cancelled_mid_cycle = self.cancelled_mid_cycle,
            elapsed_ms = self.elapsed_ms,
            "scheduler shutdown complete"
        );
    }
}

/// each shard owns one scheduler, living on the shard's single Glommio
/// executor. Construction is sync (no runtime needed); `register`
/// requires Glommio executor context.
pub struct WorkerScheduler {
    handles: HashMap<&'static str, WorkerHandle>,
    shutdown: Arc<AtomicBool>,
    live_intervals: Option<watch::Receiver<IntervalSnapshot>>,
    /// The task queue every worker runs in, created on first `register`.
    ///
    /// Derivation runs here rather than in the executor's default queue, which
    /// serves incoming requests. Glommio schedules queues by share, so sharing
    /// the request lane would rank a derivation burst and a client's ENCODE as
    /// equals — and derivation is not a polite neighbour: each finished
    /// provider call brings JSON decode, projection, a redb commit and an HNSW
    /// insert back onto that lane. At a 128-wide extractor fan-out that
    /// starves the request path badly enough to return
    /// `503 engine.unavailable` on 9 of 120 writes.
    ///
    /// Fewer shares on a queue of its own fixes the priority rather than the
    /// width: derivation gets whatever CPU the request path is not using, and
    /// yields when it is. Shards cannot be split across threads to solve this
    /// — `OpsContext` is `!Send` by design, so a worker and the requests it
    /// competes with necessarily share one executor. Priority is the only
    /// lever that exists here, and it is the right one.
    background: Option<TaskQueueHandle>,
}

/// Shares for the worker queue, against the default queue's 1000.
///
/// Deliberately a minority share: a write that has acked is a promise kept,
/// while derivation is enrichment that is allowed to arrive late. Under
/// contention workers get roughly a fifth of the lane; with the request path
/// idle — which is most of the time on most deployments — they get all of it,
/// because shares only bind when something else wants to run.
const WORKER_QUEUE_SHARES: usize = 250;

/// The longest a worker task holds the shard's thread before a foreground
/// request is served.
///
/// A queue's latency requirement sets the executor's preemption timer while
/// that queue is active. `Latency::NotImportant` leaves it at the executor
/// default, 100 ms, and every yield a worker makes is then no more frequent
/// than that. This is what makes shares and yields take effect, and it is a
/// bound on foreground delay, not a deadline on worker progress.
const WORKER_QUEUE_LATENCY: Duration = Duration::from_millis(2);

impl WorkerScheduler {
    /// Returns worker labels in busy-work index order, allocating no heap memory.
    #[must_use]
    pub fn busy_worker_labels() -> &'static [&'static str; BUSY_WORKER_COUNT] {
        static LABELS: std::sync::OnceLock<[&'static str; BUSY_WORKER_COUNT]> =
            std::sync::OnceLock::new();
        LABELS.get_or_init(|| BUSY_WORKER_KINDS.map(WorkerKind::name))
    }

    #[must_use]
    pub fn new() -> Self {
        Self {
            handles: HashMap::new(),
            shutdown: Arc::new(AtomicBool::new(false)),
            live_intervals: None,
            background: None,
        }
    }

    /// Opt this scheduler into live cache eviction cadences.
    #[must_use]
    pub fn with_live_intervals(publisher: &LiveWorkerIntervalPublisher) -> Self {
        Self {
            live_intervals: Some(publisher.sender.subscribe()),
            ..Self::new()
        }
    }

    /// The worker queue, created on first use.
    ///
    /// Not built in `new()`: creating a task queue requires a running
    /// executor, and `new()` is not documented to need one. `register` is.
    fn background_queue(&mut self) -> TaskQueueHandle {
        *self.background.get_or_insert_with(|| {
            glommio::executor().create_task_queue(
                Shares::Static(WORKER_QUEUE_SHARES),
                Latency::Matters(WORKER_QUEUE_LATENCY),
                "brain-workers",
            )
        })
    }

    /// Register a worker. Spawns the loop task immediately on the
    /// current Glommio executor. The registry uses `worker.name()` as
    /// the key — duplicate names are rejected.
    ///
    /// **Must be called from inside a Glommio executor.**
    pub fn register(
        &mut self,
        worker: Rc<dyn Worker>,
        ops: Rc<OpsContext>,
    ) -> Result<(), WorkerError> {
        let name = worker.name();
        let kind = worker.kind();
        let config = worker.config();
        if self.handles.contains_key(name) {
            return Err(WorkerError::Internal(format!(
                "worker '{name}' already registered"
            )));
        }
        let metrics = Arc::new(WorkerMetrics::default());
        let controls = WorkerControls::new();
        let ctx = WorkerContext {
            ops,
            shutdown: self.shutdown.clone(),
        };
        let queue = self.background_queue();
        let cycle_in_flight = Rc::new(Cell::new(false));
        let live_interval = self.live_intervals.as_ref().and_then(|intervals| {
            LiveInterval::for_worker(kind).map(|interval| IntervalSubscription {
                intervals: intervals.clone(),
                interval,
            })
        });
        let busy_metrics = ctx.ops.busy_work_metrics().cloned();
        let busy_index = WorkerBusyIndex::new(busy_worker_slot(kind));
        let worker_task = {
            let worker = worker.clone();
            let metrics = metrics.clone();
            let controls = controls.clone();
            let cycle_in_flight = cycle_in_flight.clone();
            async move {
                let worker = std::pin::pin!(worker_loop(
                    worker,
                    ctx,
                    metrics,
                    controls,
                    cycle_in_flight,
                    live_interval,
                ));
                match busy_index {
                    Some(index) => {
                        BusyTimed::new(worker, busy_metrics, BusyWork::Worker(index)).await
                    }
                    None => worker.await,
                }
            }
        };
        let task = glommio::spawn_local_into(worker_task.in_current_span(), queue)
            .expect("invariant: the worker task queue was created on this executor");
        self.handles.insert(
            name,
            WorkerHandle {
                name,
                kind,
                config,
                metrics,
                controls,
                task,
                worker,
                cycle_in_flight,
            },
        );
        debug!(worker = name, ?kind, "worker registered");
        Ok(())
    }

    /// Pause a registered worker. The loop keeps ticking on
    /// its interval but skips `run_cycle` until [`Self::resume`].
    /// Returns false if no such worker.
    pub fn pause(&self, name: &str) -> bool {
        match self.handles.get(name) {
            Some(h) => {
                h.controls.paused.store(true, Ordering::Relaxed);
                info!(worker = name, "worker paused");
                true
            }
            None => false,
        }
    }

    /// Resume a paused worker. Returns false if no such worker.
    pub fn resume(&self, name: &str) -> bool {
        match self.handles.get(name) {
            Some(h) => {
                h.controls.paused.store(false, Ordering::Relaxed);
                // Kick the loop so it doesn't wait out the rest of
                // its current sleep before running the next cycle.
                let _ = h.controls.wake_tx.try_send(());
                info!(worker = name, "worker resumed");
                true
            }
            None => false,
        }
    }

    /// Request an immediate cycle. The loop wakes from its
    /// current sleep and runs `run_cycle` once. No-op if the
    /// worker is paused. Returns false if no such worker.
    pub fn run_now(&self, name: &str) -> bool {
        match self.handles.get(name) {
            Some(h) => {
                // Bounded(1) channel coalesces — try_send drops on
                // overflow, which is fine; the loop runs at most one
                // extra cycle per wake.
                let _ = h.controls.wake_tx.try_send(());
                info!(worker = name, "worker run-now requested");
                true
            }
            None => false,
        }
    }

    /// Metrics for a registered worker.
    #[must_use]
    pub fn metrics(&self, name: &str) -> Option<Arc<WorkerMetrics>> {
        self.handles.get(name).map(|h| h.metrics.clone())
    }

    /// snapshot every registered worker's metrics.
    /// Wraps each handle's atomics into a plain
    /// [`crate::metrics::MetricsSnapshot`] so callers don't have to chase
    /// `Arc<AtomicU64>` instances. Used by `brain-server`'s admin
    /// `/metrics` endpoint.
    ///
    /// Returned order is HashMap iteration order (not registration
    /// order). Callers needing stable output should sort.
    #[must_use]
    pub fn metrics_snapshot(
        &self,
    ) -> Vec<(&'static str, WorkerKind, crate::metrics::MetricsSnapshot)> {
        self.handles
            .values()
            .map(|h| {
                let mut snap = h.metrics.snapshot();
                // `paused` lives in `WorkerControls`, not `WorkerMetrics`,
                // so stamp it here where both are in scope. This is what
                // lets the admin `GET /v1/workers` list report paused vs
                // running.
                snap.paused = h.controls.paused.load(Ordering::Relaxed);
                (h.name, h.kind, snap)
            })
            .collect()
    }

    /// Configuration as registered (post-default-resolution).
    #[must_use]
    pub fn config(&self, name: &str) -> Option<WorkerConfig> {
        self.handles.get(name).map(|h| h.config.clone())
    }

    /// Names of every registered worker — HashMap ordering, not
    /// registration order. Callers needing stable order should sort.
    #[must_use]
    /// Includes paused registrations and reads no worker queue or metric.
    pub fn names(&self) -> Vec<&'static str> {
        self.handles.keys().copied().collect()
    }

    /// Names of all registered workers in ascending order.
    #[must_use]
    pub fn roster(&self) -> Vec<&'static str> {
        let mut names = self.names();
        names.sort_unstable();
        names
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.handles.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    /// Join or cancel worker cycles, then drain any outstanding jobs.
    /// Returns false if any worker task had to be cancelled.
    pub async fn shutdown(self) -> Result<bool, WorkerError> {
        let summary = self.shutdown_with_budget(SHUTDOWN_DRAIN_BUDGET).await;
        Ok(summary.cancelled_idle == 0 && summary.cancelled_mid_cycle == 0)
    }

    async fn shutdown_with_budget(self, budget: Duration) -> ShutdownSummary {
        let WorkerScheduler {
            handles, shutdown, ..
        } = self;
        let start = Instant::now();
        shutdown.store(true, Ordering::Relaxed);

        // Kick every worker's wake channel so a loop parked on
        // `sleep(cfg.interval)` wakes immediately, observes the
        // shutdown flag, and exits — instead of sleeping out a long
        // interval and being force-timed-out below. Without this a
        // worker with a multi-second interval would consume the whole
        // drain budget on its own.
        for handle in handles.values() {
            let _ = handle.controls.wake_tx.try_send(());
        }

        let workers: Vec<_> = handles
            .values()
            .map(|handle| handle.worker.clone())
            .collect();
        let deadline = UtilFutureExt::shared(async {
            let remaining = budget.saturating_sub(start.elapsed());
            if !remaining.is_zero() {
                sleep(remaining).await;
            }
        });
        let outcomes = join_all(
            handles
                .into_values()
                .map(|handle| handle.join_with_budget(deadline.clone())),
        )
        .await;
        let mut summary = ShutdownSummary::default();
        for outcome in outcomes {
            match outcome {
                JoinOutcome::Joined => summary.joined += 1,
                JoinOutcome::Cancelled(Cancelled::Idle) => summary.cancelled_idle += 1,
                JoinOutcome::Cancelled(Cancelled::MidCycle) => summary.cancelled_mid_cycle += 1,
            }
        }
        // Blocking jobs can outlive the cancelled cycle that submitted them.
        for worker in workers {
            let start = Instant::now();
            worker.drain().await;
            let drain_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
            debug!(worker = worker.name(), drain_ms, "worker drained");
        }
        summary.elapsed_ms = u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
        summary.log();
        summary
    }
}

impl Default for WorkerScheduler {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy)]
enum CycleWake {
    Optional,
    Notified,
}

#[derive(Clone, Copy)]
enum LiveInterval {
    EmbedderCacheEviction,
}

impl LiveInterval {
    fn for_worker(kind: WorkerKind) -> Option<Self> {
        match kind {
            WorkerKind::EmbedderCacheEvict => Some(Self::EmbedderCacheEviction),
            _ => None,
        }
    }

    fn read(self, intervals: &IntervalSnapshot) -> VersionedInterval {
        match self {
            Self::EmbedderCacheEviction => intervals.embedder_cache_eviction,
        }
    }
}

struct IntervalSubscription {
    intervals: watch::Receiver<IntervalSnapshot>,
    interval: LiveInterval,
}

impl IntervalSubscription {
    fn read(&mut self) -> VersionedInterval {
        self.interval.read(&self.intervals.borrow_and_update())
    }
}

struct OptionalTimer {
    interval: VersionedInterval,
    deadline: Option<Instant>,
    subscription: Option<IntervalSubscription>,
}

impl OptionalTimer {
    fn new(interval: Duration, mut subscription: Option<IntervalSubscription>) -> Self {
        let interval = subscription.as_mut().map_or_else(
            || VersionedInterval::new(interval),
            IntervalSubscription::read,
        );
        Self {
            interval,
            deadline: Instant::now().checked_add(interval.duration),
            subscription,
        }
    }

    fn reset(&mut self) {
        self.deadline = Instant::now().checked_add(self.interval.duration);
    }

    async fn wait(&mut self) {
        enum Wake {
            Tick,
            Updated(VersionedInterval),
            Closed,
        }

        loop {
            let deadline = self.deadline;
            let timer = async move {
                if let Some(at) = deadline {
                    loop {
                        let remaining = at.saturating_duration_since(Instant::now());
                        sleep(remaining.min(MAX_OPTIONAL_SLEEP)).await;
                        if remaining <= MAX_OPTIONAL_SLEEP {
                            break;
                        }
                    }
                } else {
                    std::future::pending::<()>().await;
                }
                Wake::Tick
            };
            let Some(subscription) = self.subscription.as_mut() else {
                timer.await;
                return;
            };
            let change = async {
                match subscription.intervals.changed().await {
                    Ok(()) => Wake::Updated(subscription.read()),
                    Err(_) => Wake::Closed,
                }
            };
            match change.or(timer).await {
                Wake::Tick => return,
                Wake::Updated(interval) if interval.revision != self.interval.revision => {
                    self.interval = interval;
                    self.reset();
                }
                Wake::Updated(_) => {}
                Wake::Closed => self.subscription = None,
            }
        }
    }
}

/// Runs optional cycles at `cfg.interval` or on a `run_now` wake while the
/// worker is enabled and unpaused. Workers with `skip_first_tick` wait one
/// interval for their first scheduled tick. Other workers tick immediately.
///
/// A notification triggers mandatory work regardless of whether the worker is
/// enabled or paused. Both kinds of work share panic and error accounting.
/// Mandatory attempts that error, panic, or return `NotifiedWork::Retry`
/// retry after `NOTIFIED_RETRY_DELAY`. A queued signal and a pending retry
/// count as one attempt. The loop checks shutdown before and after every wait.
///
/// Queue-bearing workers (extractor, auto_edge, temporal_edge, causal_edge)
/// also wait inside `run_cycle` on `recv_async().or(sleep(interval))`, so
/// work enqueued during that wait can be drained immediately.
async fn worker_loop(
    worker: Rc<dyn Worker>,
    ctx: WorkerContext,
    metrics: Arc<WorkerMetrics>,
    controls: Arc<WorkerControls>,
    cycle_in_flight: Rc<Cell<bool>>,
    live_interval: Option<IntervalSubscription>,
) {
    let name = worker.name();
    let cfg = worker.config();
    let notifications = worker.work_notification();
    let mut retry_at: Option<Instant> = None;
    let mut first_tick = !worker.skip_first_tick();
    let mut optional_timer = OptionalTimer::new(cfg.interval, live_interval);
    loop {
        if ctx.is_shutdown() {
            break;
        }
        let wake = if std::mem::take(&mut first_tick) {
            CycleWake::Optional
        } else {
            let retry_deadline = retry_at;
            let notifications = notifications.as_ref();
            let wake_rx = &controls.wake_rx;
            let optional = async {
                optional_timer.wait().await;
                CycleWake::Optional
            };
            let run_now = async move {
                let _ = wake_rx.recv_async().await;
                CycleWake::Optional
            };
            let notified = async move {
                if let Some(at) = retry_deadline {
                    sleep(at.saturating_duration_since(Instant::now())).await;
                    return CycleWake::Notified;
                }
                if let Some(rx) = notifications {
                    if rx.recv_async().await.is_ok() {
                        return CycleWake::Notified;
                    }
                }
                std::future::pending().await
            };
            optional.or(notified).or(run_now).await
        };
        if ctx.is_shutdown() {
            break;
        }
        let mandatory = matches!(wake, CycleWake::Notified);
        // A retry and a queued signal represent one attempt.
        if mandatory && retry_at.take().is_some() {
            if let Some(rx) = &notifications {
                let _ = rx.try_recv();
            }
        }
        let paused = controls.paused.load(Ordering::Relaxed);
        if mandatory || (cfg.enabled && !paused) {
            let start = Instant::now();
            // Isolate the cycle behind `catch_unwind`. A panic in
            // `run_cycle` (an `expect`, a slice OOB, arithmetic overflow on a
            // malformed row) would otherwise unwind the whole worker task:
            // the feature would silently cease with no metric and no restart,
            // and the panicked `Task` — held in `WorkerHandle` — would re-raise
            // at shutdown join, aborting the rest of clean shutdown. Instead we
            // treat a caught panic like an `Err` (bump `errors_total`, plus the
            // distinct `panics_total`), log, and continue to the next tick. The
            // `async` wrapper ensures a
            // panic during future *construction* is caught too, not only one
            // during polling.
            //
            // UNWIND-SAFETY: `AssertUnwindSafe` asserts the future's captured
            // state is safe to observe after a panic. That holds here by the
            // resilience model — a worker cycle is retried on its next tick, and
            // its durable state is transactional: a panic mid-cycle drops any
            // open redb write txn uncommitted (ACID rollback, no partial
            // commit), and any in-memory index left inconsistent is rebuilt by
            // its maintenance worker. A panicked-then-retried cycle is the
            // intended failure mode, not a poisoning one.
            let cycle = AssertUnwindSafe(async {
                match wake {
                    CycleWake::Optional => worker.run_cycle(&ctx).await.map(NotifiedWork::Complete),
                    CycleWake::Notified => worker.run_notified_work(&ctx).await,
                }
            });
            cycle_in_flight.set(true);
            let outcome = UtilFutureExt::catch_unwind(cycle).await;
            cycle_in_flight.set(false);
            // `last_run` tracks the last *attempted* cycle, updated on
            // every arm (Ok / Err / caught-panic). A worker that errors or
            // panics every tick is still running — freezing `last_run` to
            // the last success would make it read as dead. The
            // errors_total / panics_total counters remain the failure
            // signal.
            metrics
                .last_run_unix_secs
                .store(now_unix_secs(), Ordering::Relaxed);
            if mandatory && !matches!(&outcome, Ok(Ok(NotifiedWork::Complete(_)))) {
                retry_at = Some(Instant::now() + NOTIFIED_RETRY_DELAY);
            }
            match outcome {
                Ok(Ok(NotifiedWork::Retry)) => {}
                Ok(Ok(NotifiedWork::Complete(processed))) => {
                    metrics.cycles_total.fetch_add(1, Ordering::Relaxed);
                    metrics
                        .processed_total
                        .fetch_add(processed as u64, Ordering::Relaxed);
                    let duration_ms =
                        u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX);
                    metrics
                        .last_cycle_duration_ms
                        .store(duration_ms, Ordering::Relaxed);
                    debug!(worker = name, processed, duration_ms, "cycle complete");
                }
                Ok(Err(e)) => {
                    metrics.errors_total.fetch_add(1, Ordering::Relaxed);
                    match e {
                        WorkerError::FrameReclaimRefused {
                            namespace,
                            space,
                            refusal,
                        } => {
                            let refusal = refusal.as_ref();
                            let cause = FrameReclaimCause::of(refusal.reason());
                            tracing::warn_span!(
                                "frame_reclaim_space",
                                namespace = namespace.raw(),
                                space = %space.0.simple(),
                            )
                            .in_scope(|| {
                                warn!(
                                    worker = name,
                                    segment = refusal.segment,
                                    frame_offset = refusal.frame_offset,
                                    frame_index = refusal.frame_index,
                                    reason = cause.code,
                                    cause = %cause.text,
                                    "frame reclaim refused live frame"
                                );
                            });
                        }
                        _ => warn!(worker = name, error = %e, "worker cycle error"),
                    }
                }
                Err(panic) => {
                    // Caught panic: count it and survive to the next tick. The
                    // scheduler task must never unwind, so shutdown's join can
                    // never observe a worker-cycle panic. Bump both errors_total
                    // (the "all failures" series) and the distinct panics_total
                    // so a panic isn't hidden among ordinary Err cycles.
                    metrics.errors_total.fetch_add(1, Ordering::Relaxed);
                    metrics.panics_total.fetch_add(1, Ordering::Relaxed);
                    let payload = panic_message(&panic);
                    error!(
                        worker = name,
                        panic = %payload,
                        "worker cycle panicked; isolated and continuing to next tick"
                    );
                }
            }
        }
        if !mandatory {
            optional_timer.reset();
        }
    }
    debug!(worker = name, "loop exiting");
}

/// Best-effort human-readable text for a caught panic payload. The
/// standard library packages `panic!`/`expect` payloads as `&str` or
/// `String`; anything else is reported opaquely.
fn panic_message(payload: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        "<non-string panic payload>".to_string()
    }
}

/// A refused frame reclaim's stable code and its typed cause text.
struct FrameReclaimCause {
    code: &'static str,
    text: String,
}

impl FrameReclaimCause {
    fn of(reason: &FrameRefusalReason) -> Self {
        Self {
            code: reason.code(),
            text: reason.to_string(),
        }
    }
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use std::future::Future;

    use brain_core::MemoryId;
    use brain_embed::{Dispatcher, EmbedBatchFuture, EmbedFuture};
    use brain_index::{HnswIndex, IndexParams, PendingCapacity, SharedHnsw};

    use super::*;

    #[test]
    fn frame_reclaim_warning_carries_cause() {
        let io = FrameReclaimCause::of(&FrameRefusalReason::Io(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "segment unreadable",
        )));
        assert_eq!(io.code, "io");
        assert_eq!(io.text, "reading source segment failed: segment unreadable");

        let boundary = FrameReclaimCause::of(&FrameRefusalReason::InvalidFrameBoundary);
        assert_eq!(boundary.code, "invalid_frame_boundary");
        assert_eq!(boundary.text, "pointer does not name a frame boundary");
    }

    struct UnusedDispatcher;

    impl Dispatcher for UnusedDispatcher {
        fn embed<'a>(&'a self, _text: &'a str) -> EmbedFuture<'a> {
            unreachable!()
        }

        fn embed_batch<'a>(&'a self, _texts: &'a [&'a str]) -> EmbedBatchFuture<'a> {
            unreachable!()
        }

        fn query_prefix(&self) -> &str {
            ""
        }

        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
    }

    struct IntervalProbeWorker {
        kind: WorkerKind,
        optional: flume::Sender<Instant>,
        notifications: flume::Receiver<()>,
        notified: flume::Sender<Instant>,
        should_retry: Cell<bool>,
    }

    impl Worker for IntervalProbeWorker {
        fn name(&self) -> &'static str {
            self.kind.name()
        }

        fn kind(&self) -> WorkerKind {
            self.kind
        }

        fn config(&self) -> WorkerConfig {
            let mut config = WorkerConfig::defaults_for(self.kind);
            config.enabled = true;
            config.interval = Duration::from_secs(60);
            config
        }

        fn skip_first_tick(&self) -> bool {
            true
        }

        fn work_notification(&self) -> Option<flume::Receiver<()>> {
            Some(self.notifications.clone())
        }

        fn run_cycle<'a>(
            &'a self,
            _ctx: &'a WorkerContext,
        ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
            Box::pin(async {
                let _ = self.optional.try_send(Instant::now());
                Ok(0)
            })
        }

        fn run_notified_work<'a>(
            &'a self,
            _ctx: &'a WorkerContext,
        ) -> Pin<Box<dyn Future<Output = Result<NotifiedWork, WorkerError>> + 'a>> {
            Box::pin(async {
                let _ = self.notified.try_send(Instant::now());
                if self.should_retry.replace(false) {
                    return Ok(NotifiedWork::Retry);
                }
                Ok(NotifiedWork::Complete(0))
            })
        }
    }

    async fn probe_cycle(rx: &flume::Receiver<Instant>) -> Instant {
        async { rx.recv_async().await.unwrap() }
            .or(async {
                sleep(Duration::from_secs(3)).await;
                panic!("worker did not run before the test deadline")
            })
            .await
    }

    #[test]
    fn live_worker_intervals_reschedule_selected_workers_without_forcing_cycles() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let root = tempfile::tempdir().unwrap();
                let fixture =
                    crate::test_support::shard_fixture(root.path(), Arc::new(UnusedDispatcher));
                let ops = Rc::new(brain_ops::test_support::ops_context_for_tests(
                    fixture.executor,
                    root.path(),
                ));
                let busy_metrics = Arc::new(brain_ops::metrics::BusyWorkMetrics::new(
                    WorkerScheduler::busy_worker_labels(),
                ));
                assert!(ops.busy_work_metrics().is_none());
                let metered_ops = Rc::new(
                    (*ops)
                        .clone()
                        .with_busy_work_metrics(Arc::clone(&busy_metrics)),
                );
                let long = Duration::from_secs(60);
                let short = Duration::from_millis(80);
                let initial = LiveWorkerIntervals::new(long).unwrap();
                let publisher = LiveWorkerIntervalPublisher::new(initial);
                let mut scheduler = WorkerScheduler::with_live_intervals(&publisher);
                let (cache, cache_ticks) = flume::bounded(2);
                let (fixed, fixed_ticks) = flume::bounded(2);
                let (notify, notifications) = flume::bounded(1);
                let (notified, mandatory_ticks) = flume::bounded(2);
                scheduler
                    .register(
                        Rc::new(IntervalProbeWorker {
                            kind: WorkerKind::EmbedderCacheEvict,
                            optional: cache,
                            notifications: flume::bounded(1).1,
                            notified: flume::bounded(1).0,
                            should_retry: Cell::new(false),
                        }),
                        metered_ops,
                    )
                    .unwrap();
                scheduler
                    .register(
                        Rc::new(IntervalProbeWorker {
                            kind: WorkerKind::FrameReclaim,
                            optional: fixed,
                            notifications,
                            notified,
                            should_retry: Cell::new(true),
                        }),
                        ops,
                    )
                    .unwrap();
                let fixed_name = WorkerKind::FrameReclaim.name();
                assert!(scheduler.pause(fixed_name));
                sleep(Duration::from_millis(10)).await;

                let worker_seconds = |name| {
                    busy_metrics
                        .snapshot()
                        .iter()
                        .find(|(label, _)| label.kind() == "worker" && label.name() == name)
                        .unwrap()
                        .1
                };
                let cache_name = WorkerKind::EmbedderCacheEvict.name();
                let published_at = Instant::now();
                let changed = LiveWorkerIntervals::new(short).unwrap();
                publisher.publish(changed);
                assert_eq!(publisher.current(), changed);
                let first = probe_cycle(&cache_ticks).await;
                assert!(first.duration_since(published_at) >= short);
                assert_eq!(worker_seconds(cache_name), 0.0);
                assert!(fixed_ticks.is_empty());

                notify.try_send(()).unwrap();
                let notified_at = probe_cycle(&mandatory_ticks).await;
                publisher.publish(LiveWorkerIntervals::new(short).unwrap());
                drop(publisher);
                let next = probe_cycle(&cache_ticks).await;
                assert!(next.duration_since(first) >= short);
                let retried_at = probe_cycle(&mandatory_ticks).await;
                assert!(retried_at.duration_since(notified_at) >= NOTIFIED_RETRY_DELAY);
                assert!(fixed_ticks.is_empty());

                assert!(scheduler.resume(fixed_name));
                probe_cycle(&fixed_ticks).await;
                assert!(scheduler.run_now(fixed_name));
                probe_cycle(&fixed_ticks).await;
                assert!(scheduler.shutdown().await.unwrap());

                assert_eq!(worker_seconds(fixed_name), 0.0);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn live_worker_intervals_ignore_unchanged_values_and_keep_deadline_after_close() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let interval = Duration::from_secs(60);
                assert!(LiveWorkerIntervals::new(Duration::ZERO).is_none());
                assert!(LiveWorkerIntervals::new(Duration::MAX).is_none());
                let initial = LiveWorkerIntervals::new(interval).unwrap();
                let publisher = LiveWorkerIntervalPublisher::new(initial);
                let mut timer = OptionalTimer::new(
                    interval,
                    Some(IntervalSubscription {
                        intervals: publisher.sender.subscribe(),
                        interval: LiveInterval::EmbedderCacheEviction,
                    }),
                );
                let deadline = timer.deadline;
                publisher.publish(initial);
                assert!(!timer
                    .subscription
                    .as_ref()
                    .unwrap()
                    .intervals
                    .has_changed()
                    .unwrap());
                publisher.publish(initial);
                assert!(futures_lite::future::poll_once(timer.wait())
                    .await
                    .is_none());
                assert_eq!(timer.deadline, deadline);
                drop(publisher);
                assert!(futures_lite::future::poll_once(timer.wait())
                    .await
                    .is_none());
                assert!(timer.subscription.is_none());
                assert_eq!(timer.deadline, deadline);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn live_worker_intervals_reset_deadline_after_coalesced_changes() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let interval = Duration::from_secs(60);
                let initial = LiveWorkerIntervals::new(interval).unwrap();
                let publisher = LiveWorkerIntervalPublisher::new(initial);
                let mut cache = OptionalTimer::new(
                    interval,
                    Some(IntervalSubscription {
                        intervals: publisher.sender.subscribe(),
                        interval: LiveInterval::EmbedderCacheEviction,
                    }),
                );
                let mut fixed = OptionalTimer::new(interval, None);
                let prior_deadline = Some(Instant::now() + interval / 2);
                cache.deadline = prior_deadline;
                fixed.deadline = prior_deadline;

                publisher.publish(LiveWorkerIntervals::new(interval * 2).unwrap());
                publisher.publish(initial);
                assert_eq!(publisher.current(), initial);

                let before_observation = Instant::now();
                assert!(futures_lite::future::poll_once(cache.wait())
                    .await
                    .is_none());
                assert_eq!(cache.interval.duration, interval);
                assert!(cache.deadline.unwrap() >= before_observation + interval);

                assert!(futures_lite::future::poll_once(fixed.wait())
                    .await
                    .is_none());
                assert_eq!(fixed.deadline, prior_deadline);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    struct CancelledWorker {
        started: flume::Sender<()>,
        dropped: Cell<bool>,
        drain_started: flume::Sender<()>,
        release_drain: flume::Receiver<()>,
    }

    impl Worker for CancelledWorker {
        fn name(&self) -> &'static str {
            self.kind().name()
        }

        fn kind(&self) -> WorkerKind {
            WorkerKind::FrameReclaim
        }

        fn config(&self) -> WorkerConfig {
            let mut config = WorkerConfig::defaults_for(self.kind());
            config.enabled = true;
            config
        }

        fn run_cycle<'a>(
            &'a self,
            _ctx: &'a WorkerContext,
        ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
            struct MarkDropped<'a>(&'a Cell<bool>);
            impl Drop for MarkDropped<'_> {
                fn drop(&mut self) {
                    self.0.set(true);
                }
            }

            Box::pin(async {
                let _guard = MarkDropped(&self.dropped);
                self.started.try_send(()).unwrap();
                std::future::pending().await
            })
        }

        fn drain(&self) -> Pin<Box<dyn Future<Output = ()> + '_>> {
            Box::pin(async {
                assert!(self.dropped.get());
                self.drain_started.try_send(()).unwrap();
                self.release_drain.recv_async().await.unwrap();
            })
        }
    }

    #[test]
    fn frame_reclaim_shutdown_cancels_cycle_then_awaits_worker_drain() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let root = tempfile::tempdir().unwrap();
                let fixture =
                    crate::test_support::shard_fixture(root.path(), Arc::new(UnusedDispatcher));
                let ops = Rc::new(brain_ops::test_support::ops_context_for_tests(
                    fixture.executor,
                    root.path(),
                ));
                let (started, running) = flume::bounded(1);
                let (drain_started, draining) = flume::bounded(1);
                let (release, release_drain) = flume::bounded(1);
                let worker = Rc::new(CancelledWorker {
                    started,
                    dropped: Cell::new(false),
                    drain_started,
                    release_drain,
                });
                let mut scheduler = WorkerScheduler::new();
                scheduler.register(worker, ops).unwrap();
                running.recv_async().await.unwrap();
                let mut shutdown = Box::pin(scheduler.shutdown_with_budget(Duration::ZERO));
                let mut shutdown_returned = false;
                while draining.try_recv().is_err() {
                    if futures_lite::future::poll_once(&mut shutdown)
                        .await
                        .is_some()
                    {
                        shutdown_returned = true;
                        break;
                    }
                    glommio::executor().yield_now().await;
                }
                assert!(!shutdown_returned, "shutdown must await the drain");
                assert!(futures_lite::future::poll_once(&mut shutdown)
                    .await
                    .is_none());
                release.try_send(()).unwrap();
                assert_eq!(shutdown.await.cancelled_mid_cycle, 1);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn shutdown_joins_responsive_workers_within_the_shared_budget() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let root = tempfile::tempdir().unwrap();
                let fixture =
                    crate::test_support::shard_fixture(root.path(), Arc::new(UnusedDispatcher));
                let ops = Rc::new(brain_ops::test_support::ops_context_for_tests(
                    fixture.executor,
                    root.path(),
                ));
                let (started, running) = flume::bounded(1);
                let (drain_started, _draining) = flume::bounded(1);
                let (release, release_drain) = flume::bounded(1);
                release.try_send(()).unwrap();
                let mut scheduler = WorkerScheduler::new();
                scheduler
                    .register(
                        Rc::new(CancelledWorker {
                            started,
                            dropped: Cell::new(false),
                            drain_started,
                            release_drain,
                        }),
                        ops.clone(),
                    )
                    .unwrap();
                let responsive_worker = || {
                    let (index, _) = SharedHnsw::new_with_pending_capacity(
                        IndexParams::default_v1(),
                        PendingCapacity::new(3).unwrap(),
                    )
                    .unwrap();
                    Rc::new(PendingCountWorker {
                        index,
                        enabled: false,
                        attempts: Cell::new(0),
                        completed: flume::bounded(1).0,
                    })
                };
                scheduler
                    .register(responsive_worker(), ops.clone())
                    .unwrap();
                running.recv_async().await.unwrap();
                let budget = Duration::from_millis(50);
                let summary = scheduler
                    .shutdown_with_budget(budget)
                    .or(async {
                        sleep(Duration::from_secs(1)).await;
                        panic!("shutdown exceeded the shared budget and scheduling allowance");
                    })
                    .await;
                assert_eq!(summary.joined, 1);
                assert_eq!(summary.cancelled_mid_cycle, 1);
                assert_eq!(summary.cancelled_idle, 0);
                let elapsed = Duration::from_millis(summary.elapsed_ms);
                assert!(elapsed >= budget);
                assert!(elapsed < Duration::from_secs(1));

                let mut scheduler = WorkerScheduler::new();
                scheduler.register(responsive_worker(), ops).unwrap();
                let summary = scheduler.shutdown_with_budget(Duration::ZERO).await;
                assert_eq!(summary.cancelled_idle, 1);
                assert_eq!(summary.cancelled_mid_cycle, 0);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    struct PendingCountWorker {
        index: SharedHnsw,
        enabled: bool,
        attempts: Cell<usize>,
        completed: flume::Sender<()>,
    }

    impl Worker for PendingCountWorker {
        fn name(&self) -> &'static str {
            self.kind().name()
        }

        fn kind(&self) -> WorkerKind {
            WorkerKind::HnswMaintenance
        }

        fn config(&self) -> WorkerConfig {
            let mut config = WorkerConfig::defaults_for(self.kind());
            config.enabled = self.enabled;
            config.interval = Duration::from_secs(60);
            config
        }

        fn run_cycle<'a>(
            &'a self,
            _ctx: &'a WorkerContext,
        ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
            panic!("optional maintenance must not run");
        }

        fn work_notification(&self) -> Option<flume::Receiver<()>> {
            Some(self.index.pending_count_receiver())
        }

        fn run_notified_work<'a>(
            &'a self,
            _ctx: &'a WorkerContext,
        ) -> Pin<Box<dyn Future<Output = Result<NotifiedWork, WorkerError>> + 'a>> {
            Box::pin(async {
                let attempt = self.attempts.get() + 1;
                self.attempts.set(attempt);
                if self.enabled && attempt == 1 {
                    return Err(WorkerError::Internal("injected publication failure".into()));
                }
                let publication = self.index.try_begin_publication().unwrap();
                let graph = HnswIndex::new(IndexParams::default_v1()).unwrap();
                let report = publication.prepare(graph).publish().ok().unwrap();
                self.completed.try_send(()).unwrap();
                Ok(NotifiedWork::Complete(report.entries_flushed))
            })
        }
    }

    #[test]
    fn pending_count_wake_runs_with_optional_maintenance_paused() {
        glommio::LocalExecutorBuilder::default()
            .spawn(|| async {
                let root = tempfile::tempdir().unwrap();
                let fixture =
                    crate::test_support::shard_fixture(root.path(), Arc::new(UnusedDispatcher));
                let ops = Rc::new(brain_ops::test_support::ops_context_for_tests(
                    fixture.executor,
                    root.path(),
                ));
                for enabled in [true, false] {
                    let (index, mut writer) = SharedHnsw::new_with_pending_capacity(
                        IndexParams::default_v1(),
                        PendingCapacity::new(3).unwrap(),
                    )
                    .unwrap();
                    let (completed, done) = flume::bounded(1);
                    let worker = Rc::new(PendingCountWorker {
                        index: index.clone(),
                        enabled,
                        attempts: Cell::new(0),
                        completed,
                    });
                    let mut scheduler = WorkerScheduler::new();
                    scheduler.register(worker.clone(), ops.clone()).unwrap();
                    if enabled {
                        assert!(scheduler.pause(worker.name()));
                    }

                    writer.mark_tombstoned(MemoryId::pack(0, 1, 1)).unwrap();
                    let notification = index.pending_count_receiver();
                    assert!(notification.is_empty());
                    assert!(writer.try_reserve(4).is_err());
                    assert!(notification.is_empty());
                    assert!(writer.try_reserve(3).is_err());
                    assert_eq!(notification.len(), 1);
                    notification.try_recv().unwrap();
                    writer.mark_tombstoned(MemoryId::pack(0, 2, 1)).unwrap();
                    assert_eq!(notification.len(), 1);
                    writer.mark_tombstoned(MemoryId::pack(0, 3, 1)).unwrap();
                    assert!(writer.try_reserve(1).is_err());
                    assert_eq!(notification.len(), 1);

                    let started = Instant::now();
                    let finished = async { done.recv_async().await.is_ok() }
                        .or(async {
                            sleep(Duration::from_secs(5)).await;
                            false
                        })
                        .await;
                    assert!(finished, "pending count did not publish");
                    assert_eq!(index.tombstone_count(), 0);
                    assert!(writer.try_reserve(3).is_ok());
                    assert!(notification.is_empty());
                    assert_eq!(worker.attempts.get(), if enabled { 2 } else { 1 });
                    if enabled {
                        assert!(started.elapsed() >= NOTIFIED_RETRY_DELAY);
                    }
                    let snapshot = scheduler.metrics(worker.name()).unwrap().snapshot();
                    assert_eq!(snapshot.errors_total, u64::from(enabled));
                    assert_eq!(snapshot.processed_total, 3);
                    assert!(scheduler.shutdown().await.unwrap());
                }
            })
            .unwrap()
            .join()
            .unwrap();
    }
}
