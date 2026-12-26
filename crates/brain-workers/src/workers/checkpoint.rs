//! Replay checkpoints bound WAL replay without copying a backup bundle.
//!
//! The replay floor is the larger of the boots' measured floor and the
//! fastest observed live WAL append rate. An unmeasured shard checkpoints
//! whenever it has replay work. The threshold reserves time for one poll
//! and for appends observed during the longest checkpoint.

use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::time::{Duration, Instant};

use brain_core::bounds::{
    checkpoint_interval, CheckpointInterval, CheckpointOverrun, ReplayRate,
    DEFAULT_BOOT_REPLAY_BUDGET,
};
use thiserror::Error;

use crate::{Worker, WorkerConfig, WorkerContext, WorkerError, WorkerKind};

#[derive(Debug, Error)]
pub enum CheckpointSourceError {
    #[error("checkpoint source disabled")]
    Disabled,
    #[error("checkpoint source failed: {0}")]
    Failed(String),
}

pub type CheckpointFuture<'a> =
    Pin<Box<dyn Future<Output = Result<(), CheckpointSourceError>> + 'a>>;

/// How far the shard's log has grown.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalProgress {
    /// Log bytes appended since this process opened the log. Never decreases.
    pub appended_bytes: u64,
    /// Bytes above the durable replay point, including any unapplied gap
    /// from before the last checkpoint began or bytes replayed at boot.
    pub since_checkpoint_bytes: u64,
}

/// Advances the shard's durable replay point on its local executor.
pub trait CheckpointSource: 'static {
    fn checkpoint(&self) -> CheckpointFuture<'_>;
    fn wal_progress(&self) -> WalProgress;
}

pub struct DisabledCheckpointSource;

impl CheckpointSource for DisabledCheckpointSource {
    fn checkpoint(&self) -> CheckpointFuture<'_> {
        Box::pin(async { Err(CheckpointSourceError::Disabled) })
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
    fn observe(&self, now: Instant, appended_bytes: u64) {
        if let Some((at, appended)) = self.last_poll.get() {
            let secs = now.saturating_duration_since(at).as_secs_f64();
            if secs > 0.0 && appended_bytes >= appended {
                let rate = (appended_bytes - appended) as f64 / secs;
                self.peak_bytes_per_sec
                    .set(self.peak_bytes_per_sec.get().max(rate));
            }
        }
        self.last_poll.set(Some((now, appended_bytes)));
    }
}

pub struct CheckpointWorker {
    source: Rc<dyn CheckpointSource>,
    replay: ReplayBudget,
    growth: LiveGrowth,
    longest_checkpoint: Cell<Duration>,
}

impl CheckpointWorker {
    #[must_use]
    pub fn new(source: Rc<dyn CheckpointSource>) -> Self {
        Self {
            source,
            replay: ReplayBudget::default(),
            growth: LiveGrowth::default(),
            longest_checkpoint: Cell::new(Duration::ZERO),
        }
    }

    #[must_use]
    pub fn with_replay_budget(mut self, replay: ReplayBudget) -> Self {
        self.replay = replay;
        self
    }

    /// Computes the threshold and cadence from measurements already observed.
    #[must_use]
    pub fn interval_in_force(&self) -> CheckpointInterval {
        let peak = self.growth.peak_bytes_per_sec.get();
        let measured = self
            .replay
            .measured
            .map_or(0.0, |rate| rate.floor_bytes_per_sec());
        checkpoint_interval(
            measured.max(peak),
            self.replay.budget,
            CheckpointOverrun::new(self.longest_checkpoint.get(), peak),
        )
    }
}

impl Worker for CheckpointWorker {
    fn name(&self) -> &'static str {
        WorkerKind::Checkpoint.name()
    }

    fn kind(&self) -> WorkerKind {
        WorkerKind::Checkpoint
    }

    fn config(&self) -> WorkerConfig {
        WorkerConfig {
            interval: self.interval_in_force().poll(),
            ..WorkerConfig::defaults_for(WorkerKind::Checkpoint)
        }
    }

    fn skip_first_tick(&self) -> bool {
        true
    }

    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(async move {
            if ctx.ops.executor.index.is_empty() {
                return Ok(0);
            }
            let progress = self.source.wal_progress();
            self.growth.observe(Instant::now(), progress.appended_bytes);
            if !self
                .interval_in_force()
                .is_due(progress.since_checkpoint_bytes)
            {
                return Ok(0);
            }

            let started = Instant::now();
            let result = self.source.checkpoint().await;
            self.longest_checkpoint
                .set(self.longest_checkpoint.get().max(started.elapsed()));
            match result {
                Ok(()) => Ok(1),
                Err(CheckpointSourceError::Disabled) => Ok(0),
                Err(CheckpointSourceError::Failed(error)) => {
                    Err(WorkerError::Ops(format!("checkpoint: {error}")))
                }
            }
        })
    }
}
