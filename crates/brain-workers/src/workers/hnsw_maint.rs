//! HNSW maintenance worker.
//!
//! Each cycle collects [`IndexStats`] and calls [`decide_action`]. On
//! [`Action::FullRebuild`], [`rebuild_memory_index`] acquires a publication
//! lease, scans the source, folds the captured pending overlay, and builds
//! the whole shard-wide index on the blocking pool. The shard installs the
//! result if the lease is still valid. The build does not catch up from the WAL.
//! Per-space graph construction lives in `crate::workers::space_graph_warm`.
//!
//! Optional cycles set `recall_estimate` to 1.0 and rebuild on the tombstone
//! threshold. Pending-count notifications request publication independently
//! of optional maintenance. The runtime source reads the write-time vector
//! for every durable memory from redb.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use brain_core::MemoryId;
use brain_embed::VECTOR_DIM;
use brain_index::{FlushReport, HnswError, PendingPublication, SharedHnsw};
use thiserror::Error;
use tracing::{trace, Instrument};

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::{NotifiedWork, Worker};

// ---------------------------------------------------------------------------
// Stats + decision logic.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IndexStats {
    /// `SharedHnsw::len()` — total entries including tombstones.
    pub total_entries: usize,
    pub tombstone_count: usize,
    /// `tombstone_count / total_entries`, with `total_entries == 0`
    /// mapped to 0.0.
    pub tombstone_ratio: f32,
    /// Sampled recall@K estimate. Nothing measures it, so the worker
    /// always stamps `1.0` and the recall thresholds never fire.
    pub recall_estimate: f32,
}

/// Configurable thresholds for the rebuild decision.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RebuildThresholds {
    pub tombstone_full_rebuild: f32,
    pub recall_full_rebuild: f32,
    pub tombstone_schedule: f32,
    pub recall_schedule: f32,
}

impl Default for RebuildThresholds {
    fn default() -> Self {
        Self {
            tombstone_full_rebuild: 0.30,
            recall_full_rebuild: 0.90,
            tombstone_schedule: 0.15,
            recall_schedule: 0.93,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Action {
    None,
    ScheduleRebuildSoon,
    FullRebuild,
}

/// decision function. Pure; unit-testable
/// without a runtime.
#[must_use]
pub fn decide_action(stats: IndexStats, t: RebuildThresholds) -> Action {
    if stats.tombstone_ratio > t.tombstone_full_rebuild {
        return Action::FullRebuild;
    }
    if stats.recall_estimate < t.recall_full_rebuild {
        return Action::FullRebuild;
    }
    if stats.tombstone_ratio > t.tombstone_schedule || stats.recall_estimate < t.recall_schedule {
        return Action::ScheduleRebuildSoon;
    }
    Action::None
}

// ---------------------------------------------------------------------------
// RebuildSource trait — an arena-backed impl is injected here.
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum RebuildSourceError {
    /// The source cannot supply vectors by id, so no rebuild is
    /// possible. What [`DisabledRebuildSource`] always returns.
    #[error("rebuild source disabled")]
    Disabled,
    #[error("rebuild source failed: {0}")]
    Failed(String),
}

/// Supplies active memory vectors to a blocking rebuild job.
pub trait RebuildSource<const D: usize>: Send + Sync + 'static {
    fn snapshot_vectors(&self) -> Result<Vec<(MemoryId, [f32; D])>, RebuildSourceError>;
}

/// A source that disables rebuilding.
pub struct DisabledRebuildSource;

impl<const D: usize> RebuildSource<D> for DisabledRebuildSource {
    fn snapshot_vectors(&self) -> Result<Vec<(MemoryId, [f32; D])>, RebuildSourceError> {
        Err(RebuildSourceError::Disabled)
    }
}

/// The result of a rebuild attempt that encountered no error.
pub enum RebuildOutcome {
    /// The graph was installed, with its publication report.
    Published(FlushReport),
    /// A publication is active or the retired epoch is still pinned.
    Busy,
    /// The index changed during the build and the graph was discarded.
    Stale,
}

/// A failure to read the source, build the graph, or receive the job result.
#[derive(Debug, Error)]
pub enum RebuildError {
    #[error("rebuild source: {0}")]
    Source(#[from] RebuildSourceError),
    #[error("rebuild graph: {0}")]
    Build(#[from] HnswError),
    #[error("rebuild job ended without a result")]
    JobEnded,
}

/// Capture one publication lease before enumerating the durable source.
/// Once started, publication completes even if the caller stops waiting.
pub async fn rebuild_memory_index(
    index: &SharedHnsw,
    source: Arc<dyn RebuildSource<VECTOR_DIM>>,
) -> Result<RebuildOutcome, RebuildError> {
    let Some(lease) = index.try_begin_publication() else {
        return Ok(RebuildOutcome::Busy);
    };
    rebuild_with_lease(index, source, lease).await
}

async fn rebuild_with_lease(
    index: &SharedHnsw,
    source: Arc<dyn RebuildSource<VECTOR_DIM>>,
    lease: PendingPublication,
) -> Result<RebuildOutcome, RebuildError> {
    let params = index.params();
    let index = index.clone();
    let started = std::time::Instant::now();
    let (tx, rx) = flume::bounded(1);
    glommio::spawn_local(
        async move {
            let build_index = index.clone();
            let built = glommio::executor()
                .spawn_blocking(move || {
                    if !build_index.reclaim_retired_epoch() {
                        return Ok(None);
                    }
                    let mut vectors = source.snapshot_vectors()?;
                    lease.fold_pending_into(&mut vectors);
                    let (graph, _) = brain_index::rebuild::rebuild_impl(params, vectors)?;
                    Ok::<_, RebuildError>(Some(lease.prepare(graph)))
                })
                .await;
            let result = match built {
                Ok(Some(prepared)) => match prepared.publish() {
                    Ok(report) => {
                        glommio::executor()
                            .spawn_blocking(move || index.reclaim_retired_epoch())
                            .await;
                        tracing::debug!(
                            new_epoch = report.new_epoch,
                            entries_flushed = report.entries_flushed,
                            graph_len = report.main_len_after,
                            elapsed_ms = started.elapsed().as_millis() as u64,
                            "memory HNSW publication complete"
                        );
                        Ok(RebuildOutcome::Published(report))
                    }
                    Err(stale) => {
                        glommio::executor()
                            .spawn_blocking(move || drop(stale))
                            .await;
                        Ok(RebuildOutcome::Stale)
                    }
                },
                Ok(None) => Ok(RebuildOutcome::Busy),
                Err(error) => Err(error),
            };
            let _ = tx.send_async(result).await;
        }
        .in_current_span(),
    )
    .detach();
    rx.recv_async().await.map_err(|_| RebuildError::JobEnded)?
}

// ---------------------------------------------------------------------------
// HnswMaintenanceWorker.
// ---------------------------------------------------------------------------

pub struct HnswMaintenanceWorker {
    config: WorkerConfig,
    thresholds: RebuildThresholds,
    rebuild_source: Arc<dyn RebuildSource<{ VECTOR_DIM }>>,
    pending_count: Option<flume::Receiver<()>>,
}

impl HnswMaintenanceWorker {
    #[must_use]
    pub fn new(rebuild_source: Arc<dyn RebuildSource<{ VECTOR_DIM }>>) -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::HnswMaintenance),
            thresholds: RebuildThresholds::default(),
            rebuild_source,
            pending_count: None,
        }
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }

    #[must_use]
    pub fn with_thresholds(mut self, t: RebuildThresholds) -> Self {
        self.thresholds = t;
        self
    }

    #[must_use]
    pub fn with_pending_count(mut self, index: &SharedHnsw) -> Self {
        self.pending_count = Some(index.pending_count_receiver());
        self
    }
}

impl Worker for HnswMaintenanceWorker {
    fn name(&self) -> &'static str {
        WorkerKind::HnswMaintenance.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::HnswMaintenance
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn work_notification(&self) -> Option<flume::Receiver<()>> {
        self.pending_count.clone()
    }
    fn run_notified_work<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<NotifiedWork, WorkerError>> + 'a>> {
        Box::pin(async move {
            if ctx.is_shutdown() {
                return Ok(NotifiedWork::Complete(0));
            }
            let index = &ctx.ops.executor.index;
            let lease = match index.try_begin_count_publication() {
                Ok(Some(lease)) => lease,
                Ok(None) => return Ok(NotifiedWork::Complete(0)),
                Err(_) => return Ok(NotifiedWork::Retry),
            };
            match rebuild_with_lease(index, self.rebuild_source.clone(), lease).await {
                Ok(RebuildOutcome::Published(_)) => Ok(NotifiedWork::Complete(1)),
                Ok(RebuildOutcome::Busy | RebuildOutcome::Stale) => Ok(NotifiedWork::Retry),
                Err(error) => Err(WorkerError::Ops(error.to_string())),
            }
        })
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(do_rebuild_cycle(self, ctx))
    }
}

async fn do_rebuild_cycle(
    worker: &HnswMaintenanceWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    let index = ctx.ops.executor.index.clone();

    // 1. Collect stats.
    let total = index.len();
    let tombstoned = index.tombstone_count();
    let tombstone_ratio = if total == 0 {
        0.0
    } else {
        tombstoned as f32 / total as f32
    };
    let stats = IndexStats {
        total_entries: total,
        tombstone_count: tombstoned,
        tombstone_ratio,
        recall_estimate: 1.0, // v1: no query-sample logging
    };
    let action = decide_action(stats, worker.thresholds);

    match action {
        Action::None => {
            trace!(?stats, "hnsw maintenance: no action");
            Ok(0)
        }
        Action::ScheduleRebuildSoon => {
            // v1: just log it. The rebuild can later be deferred to a
            // less-busy window.
            trace!(?stats, "hnsw maintenance: schedule rebuild soon");
            Ok(0)
        }
        Action::FullRebuild => {
            if ctx.is_shutdown() {
                return Ok(0);
            }
            match rebuild_memory_index(&index, worker.rebuild_source.clone()).await {
                Ok(RebuildOutcome::Published(_)) => Ok(1),
                Ok(RebuildOutcome::Busy | RebuildOutcome::Stale)
                | Err(RebuildError::Source(RebuildSourceError::Disabled)) => Ok(0),
                Err(error) => Err(WorkerError::Ops(error.to_string())),
            }
        }
    }
}
