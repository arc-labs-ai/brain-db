//! Snapshot worker.
//!
//! Checkpoint trigger with retention policy. This worker is **on by
//! default**: it checkpoints once the log bytes appended since the last
//! checkpoint reach the interval derived from the boot replay budget
//! ([`brain_core::bounds::checkpoint_interval`]), so a restart replays the
//! log for no longer than that budget. It polls at the interval's cadence
//! and takes no checkpoint on a log that has not grown past the threshold.
//! Deployments that prefer external backup tooling leave the source
//! `DisabledSnapshotSource`.
//!
//! ## The replay throughput it assumes
//!
//! The boots' measured replay rate ([`ReplayRate`]), when the shard has one,
//! and the fastest the log has grown while this process ran. Each is a lower
//! bound on replay throughput: a measured boot replayed at least that fast,
//! and a shard cannot append faster than it replays. The worker assumes the
//! larger. A shard that has neither checkpoints whenever its log has grown.
//!
//! ## What a snapshot covers
//!
//! The memory-HNSW graph, and only that. `ShardSnapshotSource` in
//! brain-server drives `SharedHnsw::save_snapshot`, which gives a fast
//! memory-index cold-start. A snapshot is **not** a full-shard backup:
//! it bundles neither the arena, nor metadata-redb, nor the WAL tail,
//! and writes no manifest, so there is no checkpoint-then-copy
//! sequencing to depend on. A deployment that needs a restorable backup
//! must take one with external tooling.
//!
//! [`DisabledSnapshotSource`] is the default for deployments that
//! prefer exactly that; `ShardSnapshotSource` is the live source.

use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use brain_core::bounds::{
    checkpoint_interval, CheckpointInterval, ReplayRate, DEFAULT_BOOT_REPLAY_BUDGET,
};

use thiserror::Error;
use tracing::trace;

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

// ---------------------------------------------------------------------------
// Descriptors.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct SnapshotId(pub u64);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotDesc {
    pub id: SnapshotId,
    pub taken_at_unix_nanos: u64,
    pub size_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RetentionPolicy {
    /// Keep at most this many snapshots.2 default = 7.
    pub max_count: usize,
    /// Drop snapshots older than this age.2 default = 30d.
    pub max_age: Duration,
}

impl Default for RetentionPolicy {
    fn default() -> Self {
        Self {
            max_count: 7,
            max_age: Duration::from_secs(30 * 24 * 3600),
        }
    }
}

// ---------------------------------------------------------------------------
// Pure retention logic.
// ---------------------------------------------------------------------------

/// Absolute floor on retained snapshots: retention never deletes the
/// newest `MIN_SNAPSHOTS_KEPT` snapshots, even when they are older than
/// `max_age`. Without this floor a long-idle shard whose every snapshot
/// has aged past `max_age` would delete *all* of them, leaving nothing
/// to restore from (invariant #7 — this is the only backup path). Must
/// be >= 1.
const MIN_SNAPSHOTS_KEPT: usize = 1;

/// Return ids of snapshots to delete given the current set + policy.
/// A snapshot is deletable if **either**:
///   - its age >= `max_age` (oldness rule), or
///   - it's outside the newest `max_count` (count rule),
///
/// **and** it is not within the newest `MIN_SNAPSHOTS_KEPT` (the
/// keep-floor always wins). The count/age combination is "either".
#[must_use]
pub fn decide_retention(
    snapshots: &[SnapshotDesc],
    now_unix_nanos: u64,
    policy: RetentionPolicy,
) -> Vec<SnapshotId> {
    if snapshots.is_empty() {
        return Vec::new();
    }
    let max_age_nanos = u64::try_from(policy.max_age.as_nanos()).unwrap_or(u64::MAX);

    // Sort newest-first by taken_at.
    let mut by_age: Vec<&SnapshotDesc> = snapshots.iter().collect();
    by_age.sort_by_key(|s| std::cmp::Reverse(s.taken_at_unix_nanos));

    let mut out = Vec::new();
    for (idx, snap) in by_age.iter().enumerate() {
        // Keep-floor: never delete the newest N. Guarantees at least one
        // restorable backup always survives.
        if idx < MIN_SNAPSHOTS_KEPT {
            continue;
        }
        let age = now_unix_nanos.saturating_sub(snap.taken_at_unix_nanos);
        let too_old = age >= max_age_nanos;
        let excess = idx >= policy.max_count;
        if too_old || excess {
            out.push(snap.id);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Source trait — a real impl is injected here.
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum SnapshotSourceError {
    #[error("snapshot source disabled")]
    Disabled,
    #[error("snapshot source failed: {0}")]
    Failed(String),
}

pub type TakeFuture<'a> =
    Pin<Box<dyn Future<Output = Result<SnapshotId, SnapshotSourceError>> + 'a>>;
pub type ListFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Vec<SnapshotDesc>, SnapshotSourceError>> + 'a>>;
pub type DeleteFuture<'a> = Pin<Box<dyn Future<Output = Result<(), SnapshotSourceError>> + 'a>>;

/// How far the shard's log has grown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalProgress {
    /// Log bytes appended since this process opened the log. Never decreases.
    pub appended_bytes: u64,
    /// Log bytes a restart now would replay: those appended since the last
    /// completed checkpoint began, or since boot when this process has not
    /// checkpointed, plus what boot replayed.
    pub since_checkpoint_bytes: u64,
}

/// Pluggable seam for the snapshot worker. Production deployments
/// inject an impl backed by the per-shard arena + WAL + metadata
/// (`ShardSnapshotSource`).
///
/// The trait is `!Send + !Sync`: real adapters hold
/// `Rc<RefCell<…>>` per-shard state and run on the per-shard Glommio
/// executor.
pub trait SnapshotSource: 'static {
    fn take_snapshot(&self) -> TakeFuture<'_>;
    fn list_snapshots(&self) -> ListFuture<'_>;
    fn delete_snapshot(&self, id: SnapshotId) -> DeleteFuture<'_>;
    fn wal_progress(&self) -> WalProgress;
}

pub struct DisabledSnapshotSource;

impl SnapshotSource for DisabledSnapshotSource {
    fn take_snapshot(&self) -> TakeFuture<'_> {
        Box::pin(async { Err(SnapshotSourceError::Disabled) })
    }
    fn list_snapshots(&self) -> ListFuture<'_> {
        Box::pin(async { Err(SnapshotSourceError::Disabled) })
    }
    fn delete_snapshot(&self, _id: SnapshotId) -> DeleteFuture<'_> {
        Box::pin(async { Err(SnapshotSourceError::Disabled) })
    }
    fn wal_progress(&self) -> WalProgress {
        WalProgress::default()
    }
}

/// The boot replay budget the checkpoint interval keeps, and the replay rate
/// the shard's earlier boots measured, if any.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReplayBudget {
    budget: Duration,
    measured: Option<ReplayRate>,
}

impl ReplayBudget {
    #[must_use]
    pub fn new(budget: Duration, measured: Option<ReplayRate>) -> Self {
        Self { budget, measured }
    }

    #[must_use]
    pub fn budget(&self) -> Duration {
        self.budget
    }

    #[must_use]
    pub fn measured(&self) -> Option<ReplayRate> {
        self.measured
    }
}

impl Default for ReplayBudget {
    fn default() -> Self {
        Self::new(DEFAULT_BOOT_REPLAY_BUDGET, None)
    }
}

/// The fastest the log has grown between two polls of this process.
#[derive(Default)]
struct LiveGrowth {
    last_poll: Cell<Option<(Instant, u64)>>,
    peak_bytes_per_sec: Cell<f64>,
}

impl LiveGrowth {
    fn observe(&self, now: Instant, appended_bytes: u64) -> f64 {
        if let Some((at, appended)) = self.last_poll.get() {
            let secs = now.saturating_duration_since(at).as_secs_f64();
            if secs > 0.0 && appended_bytes >= appended {
                let rate = (appended_bytes - appended) as f64 / secs;
                self.peak_bytes_per_sec
                    .set(self.peak_bytes_per_sec.get().max(rate));
            }
        }
        self.last_poll.set(Some((now, appended_bytes)));
        self.peak_bytes_per_sec.get()
    }
}

// ---------------------------------------------------------------------------
// SnapshotWorker.
// ---------------------------------------------------------------------------

pub struct SnapshotWorker {
    config: WorkerConfig,
    retention: RetentionPolicy,
    source: Rc<dyn SnapshotSource>,
    replay: ReplayBudget,
    growth: LiveGrowth,
}

impl SnapshotWorker {
    #[must_use]
    pub fn new(source: Rc<dyn SnapshotSource>) -> Self {
        Self {
            // WorkerKind::Snapshot defaults enabled=true (hourly).
            config: WorkerConfig::defaults_for(WorkerKind::Snapshot),
            retention: RetentionPolicy::default(),
            source,
            replay: ReplayBudget::default(),
            growth: LiveGrowth::default(),
        }
    }

    #[must_use]
    pub fn with_replay_budget(mut self, replay: ReplayBudget) -> Self {
        self.replay = replay;
        self
    }

    /// The interval in force for a replay throughput of `bytes_per_sec`.
    #[must_use]
    pub fn interval_at(&self, bytes_per_sec: f64) -> CheckpointInterval {
        checkpoint_interval(bytes_per_sec, self.replay.budget)
    }

    /// Whether the log's growth makes a checkpoint due at `now`.
    fn checkpoint_due(&self, progress: WalProgress, now: Instant) -> bool {
        let live = self.growth.observe(now, progress.appended_bytes);
        let measured = self
            .replay
            .measured
            .map_or(0.0, |rate| rate.floor_bytes_per_sec());
        self.interval_at(measured.max(live))
            .is_due(progress.since_checkpoint_bytes)
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }

    #[must_use]
    pub fn with_retention(mut self, p: RetentionPolicy) -> Self {
        self.retention = p;
        self
    }

    #[must_use]
    pub fn retention(&self) -> RetentionPolicy {
        self.retention
    }
}

impl Worker for SnapshotWorker {
    fn name(&self) -> &'static str {
        WorkerKind::Snapshot.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::Snapshot
    }
    fn config(&self) -> WorkerConfig {
        // The poll cadence is the checkpoint interval's, which depends only
        // on the budget.
        WorkerConfig {
            interval: self.interval_at(0.0).poll(),
            ..self.config.clone()
        }
    }
    fn skip_first_tick(&self) -> bool {
        // Don't snapshot at shard spawn — see Worker::skip_first_tick.
        true
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(do_snapshot_cycle(self, ctx))
    }
}

async fn do_snapshot_cycle(
    worker: &SnapshotWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    // Skip when there's nothing meaningful to snapshot. The empty-HNSW
    // case fires on every shard's first tick (workers run a cycle
    // immediately at register, before any encodes have populated the
    // index) — without this guard each shard would write a redundant
    // CHECKPOINT_BEGIN/END pair to the WAL at startup, which throws
    // off any consumer that reasons about exact LSN positions
    // (recovery tests, downstream tooling). Admin-driven take_snapshot
    // calls bypass the worker and don't need this gate.
    if ctx.ops.executor.index.is_empty() {
        return Ok(0);
    }
    let progress = worker.source.wal_progress();
    if !worker.checkpoint_due(progress, Instant::now()) {
        return Ok(0);
    }

    // Take the snapshot.
    let new_id = match worker.source.take_snapshot().await {
        Ok(id) => id,
        Err(SnapshotSourceError::Disabled) => return Ok(0),
        Err(SnapshotSourceError::Failed(e)) => {
            return Err(WorkerError::Ops(format!("snapshot take: {e}")));
        }
    };

    // List + apply retention.
    let snapshots = match worker.source.list_snapshots().await {
        Ok(v) => v,
        Err(SnapshotSourceError::Disabled) => {
            // Took one but can't enumerate; report the single unit
            // of work.
            return Ok(1);
        }
        Err(SnapshotSourceError::Failed(e)) => {
            return Err(WorkerError::Ops(format!("snapshot list: {e}")));
        }
    };
    let now_nanos = now_unix_nanos();
    let to_delete = decide_retention(&snapshots, now_nanos, worker.retention);

    let mut deleted = 0usize;
    for id in to_delete {
        if ctx.is_shutdown() {
            break;
        }
        match worker.source.delete_snapshot(id).await {
            Ok(()) => deleted += 1,
            Err(SnapshotSourceError::Disabled) => break,
            Err(SnapshotSourceError::Failed(e)) => {
                return Err(WorkerError::Ops(format!("snapshot delete: {e}")));
            }
        }
    }

    trace!(
        new_id = new_id.0,
        deleted,
        retained = snapshots.len() + 1 - deleted,
        "snapshot cycle"
    );
    Ok(1 + deleted)
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}
