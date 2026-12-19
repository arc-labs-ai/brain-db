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
use std::time::Instant;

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
    #[error("metadata at {store}: {source}")]
    StoredRow {
        store: std::path::PathBuf,
        #[source]
        source: brain_metadata::tables::StoredRowDecodeError,
    },
}

/// One scan of the durable active memory set.
pub struct RebuildScan<const D: usize> {
    vectors: Vec<(MemoryId, [f32; D])>,
    carry_forward: std::collections::HashSet<MemoryId>,
    unreadable_rows: usize,
}

impl<const D: usize> RebuildScan<D> {
    /// Create a scan with readable vectors and no read failures.
    pub fn new(vectors: Vec<(MemoryId, [f32; D])>) -> Self {
        Self {
            vectors,
            carry_forward: std::collections::HashSet::new(),
            unreadable_rows: 0,
        }
    }

    /// Record a readable vector from a live row.
    pub fn push_vector(&mut self, id: MemoryId, vector: [f32; D]) {
        self.vectors.push((id, vector));
    }

    /// Count one authoritative live row whose vector read failed.
    /// Supply its ID when the existing graph vector may be reused.
    pub fn record_unreadable(&mut self, carry_forward: Option<MemoryId>) {
        self.unreadable_rows += 1;
        self.carry_forward.extend(carry_forward);
    }

    pub fn unreadable_rows(&self) -> usize {
        self.unreadable_rows
    }

    /// Split the readable vectors from the disjoint set eligible for carry-forward.
    pub fn into_vectors_and_carry_forward(
        self,
    ) -> (
        Vec<(MemoryId, [f32; D])>,
        std::collections::HashSet<MemoryId>,
    ) {
        (self.vectors, self.carry_forward)
    }
}

/// Supplies one result per authoritative live row to a blocking rebuild job.
pub trait RebuildSource<const D: usize>: Send + Sync + 'static {
    fn snapshot_vectors(&self) -> Result<RebuildScan<D>, RebuildSourceError>;
}

/// A source that disables rebuilding.
pub struct DisabledRebuildSource;

impl<const D: usize> RebuildSource<D> for DisabledRebuildSource {
    fn snapshot_vectors(&self) -> Result<RebuildScan<D>, RebuildSourceError> {
        Err(RebuildSourceError::Disabled)
    }
}

/// The result of a rebuild attempt that encountered no error.
pub enum RebuildOutcome {
    /// The graph was installed after scanning the durable active set.
    Published {
        report: FlushReport,
        unreadable_rows: usize,
    },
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

enum RebuildSummary {
    Published {
        report: FlushReport,
        unreadable_rows: usize,
        build: brain_index::rebuild::RebuildReport,
    },
    Busy,
    Stale {
        unreadable_rows: usize,
    },
    Disabled,
    Failed {
        error: RebuildError,
        unreadable_rows: Option<usize>,
    },
}

impl RebuildSummary {
    fn log(&self, started: Instant) {
        let elapsed_ms = started.elapsed().as_millis() as u64;
        match self {
            Self::Published {
                report,
                unreadable_rows,
                build,
            } => {
                macro_rules! emit_publication {
                    ($level:expr) => {
                        tracing::event!(
                            $level,
                            new_epoch = report.new_epoch,
                            entries_flushed = report.entries_flushed,
                            graph_len = report.main_len_after,
                            build_insertions = build.memories_inserted,
                            build_ms = build.duration.as_millis() as u64,
                            elapsed_ms,
                            unreadable_rows,
                            outcome = "published",
                            "memory HNSW publication complete"
                        );
                    };
                }
                if *unreadable_rows > 0 {
                    emit_publication!(tracing::Level::WARN);
                } else {
                    emit_publication!(tracing::Level::DEBUG);
                }
            }
            Self::Busy => {
                tracing::debug!(outcome = "busy", elapsed_ms, "memory HNSW rebuild complete");
            }
            Self::Stale { unreadable_rows } => {
                macro_rules! emit_stale {
                    ($level:expr) => {
                        tracing::event!(
                            $level,
                            outcome = "stale",
                            elapsed_ms,
                            unreadable_rows,
                            "memory HNSW rebuild complete"
                        );
                    };
                }
                if *unreadable_rows > 0 {
                    emit_stale!(tracing::Level::WARN);
                } else {
                    emit_stale!(tracing::Level::DEBUG);
                }
            }
            Self::Disabled => {
                tracing::debug!(
                    outcome = "disabled",
                    elapsed_ms,
                    "memory HNSW rebuild complete"
                );
            }
            Self::Failed {
                error,
                unreadable_rows,
            } => {
                tracing::warn!(
                    outcome = "failed",
                    elapsed_ms,
                    unreadable_rows,
                    error = %error,
                    "memory HNSW rebuild complete"
                );
            }
        }
    }

    fn finish(self, started: Instant) -> Result<RebuildOutcome, RebuildError> {
        self.log(started);
        match self {
            Self::Published {
                report,
                unreadable_rows,
                ..
            } => Ok(RebuildOutcome::Published {
                report,
                unreadable_rows,
            }),
            Self::Busy => Ok(RebuildOutcome::Busy),
            Self::Stale { .. } => Ok(RebuildOutcome::Stale),
            Self::Disabled => Err(RebuildSourceError::Disabled.into()),
            Self::Failed { error, .. } => Err(error),
        }
    }
}

/// Capture one publication lease before enumerating the durable source.
/// Once started, publication completes even if the caller stops waiting.
pub async fn rebuild_memory_index(
    index: &SharedHnsw,
    source: Arc<dyn RebuildSource<VECTOR_DIM>>,
) -> Result<RebuildOutcome, RebuildError> {
    let started = Instant::now();
    let Some(lease) = index.try_begin_publication() else {
        return RebuildSummary::Busy.finish(started);
    };
    rebuild_with_lease(index, source, lease, started).await
}

async fn rebuild_with_lease(
    index: &SharedHnsw,
    source: Arc<dyn RebuildSource<VECTOR_DIM>>,
    lease: PendingPublication,
    started: Instant,
) -> Result<RebuildOutcome, RebuildError> {
    let params = index.params();
    let index = index.clone();
    let (tx, rx) = flume::bounded(1);
    glommio::spawn_local(
        async move {
            let build_index = index.clone();
            let span = tracing::Span::current();
            let built = glommio::executor()
                .spawn_blocking(move || {
                    let _entered = span.enter();
                    if !build_index.reclaim_retired_epoch() {
                        return Ok(None);
                    }
                    let scan = source.snapshot_vectors().map_err(|error| match error {
                        RebuildSourceError::Disabled => RebuildSummary::Disabled,
                        error => RebuildSummary::Failed {
                            error: error.into(),
                            unreadable_rows: None,
                        },
                    })?;
                    let unreadable_rows = scan.unreadable_rows();
                    let (mut vectors, carry_forward) = scan.into_vectors_and_carry_forward();
                    lease.fold_unreadable_and_pending_into(&carry_forward, &mut vectors);
                    let (graph, build) = brain_index::rebuild::rebuild_impl(params, vectors)
                        .map_err(|error| RebuildSummary::Failed {
                            error: error.into(),
                            unreadable_rows: Some(unreadable_rows),
                        })?;
                    Ok(Some((lease.prepare(graph), unreadable_rows, build)))
                })
                .await;
            let summary = match built {
                Ok(Some((prepared, unreadable_rows, build))) => match prepared.publish() {
                    Ok(report) => {
                        let span = tracing::Span::current();
                        glommio::executor()
                            .spawn_blocking(move || span.in_scope(|| index.reclaim_retired_epoch()))
                            .await;
                        RebuildSummary::Published {
                            report,
                            unreadable_rows,
                            build,
                        }
                    }
                    Err(stale) => {
                        let span = tracing::Span::current();
                        glommio::executor()
                            .spawn_blocking(move || span.in_scope(|| drop(stale)))
                            .await;
                        RebuildSummary::Stale { unreadable_rows }
                    }
                },
                Ok(None) => RebuildSummary::Busy,
                Err(summary) => summary,
            };
            let _ = tx.send_async(summary.finish(started)).await;
        }
        .in_current_span(),
    )
    .detach();
    match rx.recv_async().await {
        Ok(result) => result,
        Err(_) => RebuildSummary::Failed {
            error: RebuildError::JobEnded,
            unreadable_rows: None,
        }
        .finish(started),
    }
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
            let started = Instant::now();
            let lease = match index.try_begin_count_publication() {
                Ok(Some(lease)) => lease,
                Ok(None) => return Ok(NotifiedWork::Complete(0)),
                Err(_) => {
                    RebuildSummary::Busy.log(started);
                    return Ok(NotifiedWork::Retry);
                }
            };
            match rebuild_with_lease(index, self.rebuild_source.clone(), lease, started).await {
                Ok(RebuildOutcome::Published { .. }) => Ok(NotifiedWork::Complete(1)),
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
                Ok(RebuildOutcome::Published { .. }) => Ok(1),
                Ok(RebuildOutcome::Busy | RebuildOutcome::Stale)
                | Err(RebuildError::Source(RebuildSourceError::Disabled)) => Ok(0),
                Err(error) => Err(WorkerError::Ops(error.to_string())),
            }
        }
    }
}
