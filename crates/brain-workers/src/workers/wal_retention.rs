//! WAL retention worker.
//!
//! Deletes WAL segments whose entire LSN range is covered by the
//! latest checkpoint, minus a configurable retention buffer.
//!
//! The keep-point is the metadata sink's durable point, which the shard's
//! checkpoint advances. A segment is retired only once every record in it is
//! recoverable without the log. [`DisabledWalRetentionSource`] remains the
//! default until a shard plugs its source in.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use thiserror::Error;
use tracing::trace;

use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

// ---------------------------------------------------------------------------
// Descriptor types (kept dependency-free so brain-storage doesn't need to
// know about them).
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentDesc {
    pub segment_id: u64,
    pub first_lsn: u64,
    pub last_lsn: u64,
    pub size_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointDesc {
    pub durable_lsn: u64,
}

// ---------------------------------------------------------------------------
// Pure decision logic.
// ---------------------------------------------------------------------------

/// Return the ids of segments fully covered by the checkpoint, minus
/// the retention buffer. A segment is deletable iff it is **not** the
/// active segment **and** its true `last_lsn <
/// (durable_lsn - retention_extra_lsns)`: every record it holds is
/// already covered by the checkpoint.
///
/// Two safety rails, both about invariant #7 (no silent data loss):
///
/// - **Straddlers stay.** The comparison uses the segment's *true*
///   `last_lsn` (supplied by the source). A segment straddling the
///   cutoff (`first_lsn < cutoff <= last_lsn`) still holds records past
///   the checkpoint that live only in the WAL, so it is kept. An
///   under-reported `last_lsn` would wrongly delete such a segment.
/// - **Active segment stays.** The highest-seq segment is the live
///   append target; records appended after the last checkpoint live only
///   there. It is never eligible, regardless of its reported `last_lsn`.
///
/// The cutoff saturates at 0 when the buffer exceeds the checkpoint
/// (early life of a shard), so nothing is deleted.
#[must_use]
pub fn decide_deletions(
    segments: &[SegmentDesc],
    checkpoint: CheckpointDesc,
    retention_extra_lsns: u64,
) -> Vec<u64> {
    let safe_cutoff = checkpoint.durable_lsn.saturating_sub(retention_extra_lsns);
    let active_segment_id = segments.iter().map(|s| s.segment_id).max();
    segments
        .iter()
        .filter(|s| Some(s.segment_id) != active_segment_id)
        .filter(|s| s.last_lsn < safe_cutoff)
        .map(|s| s.segment_id)
        .collect()
}

// ---------------------------------------------------------------------------
// Source trait — a brain-storage-backed impl is injected here.
// ---------------------------------------------------------------------------

#[derive(Debug, Error)]
pub enum WalRetentionSourceError {
    /// v1 default — no WAL hookup yet.
    #[error("WAL retention source disabled")]
    Disabled,
    /// safety check denied this operation; the worker should
    /// skip it and try again next cycle.
    #[error("WAL retention source rejected operation: {0}")]
    Rejected(String),
    /// Underlying I/O / WAL error. Surfaces to the worker as a real
    /// failure (`WorkerError::Ops`).
    #[error("WAL retention source failed: {0}")]
    Failed(String),
}

pub type CheckpointFuture<'a> =
    Pin<Box<dyn Future<Output = Result<CheckpointDesc, WalRetentionSourceError>> + 'a>>;

pub type SegmentListFuture<'a> =
    Pin<Box<dyn Future<Output = Result<Vec<SegmentDesc>, WalRetentionSourceError>> + 'a>>;

pub type DeleteFuture<'a> = Pin<Box<dyn Future<Output = Result<(), WalRetentionSourceError>> + 'a>>;

/// Pluggable seam for the WAL retention worker. Production
/// deployments inject an impl backed by `brain_storage::Wal`
/// (`WalDirRetentionSource`). Same `Pin<Box<Future>>` pattern as
/// `Summarizer` / `RebuildSource`.
///
/// The trait is `!Send + !Sync`: the per-shard Glommio
/// executor is single-threaded, so the trait only needs `'static`
/// for `Arc<dyn …>` storage inside the worker.
pub trait WalRetentionSource: 'static {
    fn current_checkpoint(&self) -> CheckpointFuture<'_>;
    fn list_segments(&self) -> SegmentListFuture<'_>;
    fn delete_segment(&self, segment_id: u64) -> DeleteFuture<'_>;
}

/// Default no-op source. Every method returns `Disabled`; the worker
/// reports zero deletions and moves on.
pub struct DisabledWalRetentionSource;

impl WalRetentionSource for DisabledWalRetentionSource {
    fn current_checkpoint(&self) -> CheckpointFuture<'_> {
        Box::pin(async { Err(WalRetentionSourceError::Disabled) })
    }
    fn list_segments(&self) -> SegmentListFuture<'_> {
        Box::pin(async { Err(WalRetentionSourceError::Disabled) })
    }
    fn delete_segment(&self, _segment_id: u64) -> DeleteFuture<'_> {
        Box::pin(async { Err(WalRetentionSourceError::Disabled) })
    }
}

// ---------------------------------------------------------------------------
// WalRetentionWorker.
// ---------------------------------------------------------------------------

pub struct WalRetentionWorker {
    config: WorkerConfig,
    retention_extra_lsns: u64,
    source: Arc<dyn WalRetentionSource>,
}

impl WalRetentionWorker {
    #[must_use]
    pub fn new(source: Arc<dyn WalRetentionSource>) -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::WalRetention),
            retention_extra_lsns: 0,
            source,
        }
    }

    #[must_use]
    pub fn with_config(mut self, cfg: WorkerConfig) -> Self {
        self.config = cfg;
        self
    }

    /// Override the LSN retention buffer. v1 default is 0. The
    /// retention buffer is expressed in bytes ("256 MiB"); the LSN/byte
    /// ratio depends on record size, so the source impl converts from
    /// `wal.segment_size`.
    #[must_use]
    pub fn with_retention_extra_lsns(mut self, n: u64) -> Self {
        self.retention_extra_lsns = n;
        self
    }
}

impl Worker for WalRetentionWorker {
    fn name(&self) -> &'static str {
        WorkerKind::WalRetention.name()
    }
    fn kind(&self) -> WorkerKind {
        WorkerKind::WalRetention
    }
    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }
    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(do_retention_cycle(self, ctx))
    }
}

async fn do_retention_cycle(
    worker: &WalRetentionWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    let cfg = worker.config.clone();
    if cfg.batch_size == 0 || ctx.is_shutdown() {
        return Ok(0);
    }
    let cycle_started = Instant::now();

    // 1. Latest checkpoint.
    let checkpoint = match worker.source.current_checkpoint().await {
        Ok(c) => c,
        Err(WalRetentionSourceError::Disabled) | Err(WalRetentionSourceError::Rejected(_)) => {
            return Ok(0);
        }
        Err(WalRetentionSourceError::Failed(e)) => {
            return Err(WorkerError::Ops(format!("wal checkpoint: {e}")));
        }
    };

    // 2. Segment list.
    let Some(listed) = ctx.until_shutdown(worker.source.list_segments()).await else {
        return Ok(0);
    };
    let segments = match listed {
        Ok(s) => s,
        Err(WalRetentionSourceError::Disabled) | Err(WalRetentionSourceError::Rejected(_)) => {
            return Ok(0);
        }
        Err(WalRetentionSourceError::Failed(e)) => {
            return Err(WorkerError::Ops(format!("wal list: {e}")));
        }
    };
    if ctx.is_shutdown() {
        return Ok(0);
    }

    // 3. Decide.
    let candidates = decide_deletions(&segments, checkpoint, worker.retention_extra_lsns);
    if candidates.is_empty() {
        return Ok(0);
    }

    // 4. Retire the oldest segments first, bounded by batch_size +
    //    max_runtime + shutdown. `candidates` is in ascending segment order,
    //    so stopping early always leaves a contiguous run of segments: the
    //    log refuses to open across a gap in the segment sequence, so a
    //    segment that cannot be retired ends the cycle and every later
    //    candidate stays until the next one.
    let delete_started = Instant::now();
    let mut deleted = 0usize;
    for id in candidates.into_iter().take(cfg.batch_size) {
        if delete_started.elapsed() >= cfg.max_runtime {
            break;
        }
        if ctx.is_shutdown() {
            break;
        }
        match worker.source.delete_segment(id).await {
            Ok(()) => deleted += 1,
            Err(WalRetentionSourceError::Rejected(_)) => break,
            Err(WalRetentionSourceError::Disabled) => break,
            Err(WalRetentionSourceError::Failed(e)) => {
                return Err(WorkerError::Ops(format!("wal delete: {e}")));
            }
        }
        glommio::executor().yield_if_needed().await;
    }

    trace!(
        deleted,
        durable_lsn = checkpoint.durable_lsn,
        cycle_ms = cycle_started.elapsed().as_millis() as u64,
        "wal retention cycle"
    );
    Ok(deleted)
}
