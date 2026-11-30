//! Snapshot worker.
//!
//! Periodic snapshot trigger with retention policy. This worker is
//! **on by default** (hourly): a periodic snapshot bounds the WAL
//! replay the next restart has to do. Deployments that prefer external
//! backup tooling disable it via `[workers.snapshot].enabled = false`
//! (or leave the source `DisabledSnapshotSource`).
//!
//! ## What a snapshot covers
//!
//! `ShardSnapshotSource` in brain-server checkpoints the WAL and bundles
//! the arena, the shard store, each namespace's `ns.meta` and each
//! space's rows, the WAL tail and the derived index snapshots, with a
//! manifest of BLAKE3 digests. No memory graph rides in the bundle: a
//! space's graph is folded from its own rows.
//!
//! [`DisabledSnapshotSource`] is the default for deployments that
//! prefer exactly that; `ShardSnapshotSource` is the live source.

use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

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
}

// ---------------------------------------------------------------------------
// SnapshotWorker.
// ---------------------------------------------------------------------------

pub struct SnapshotWorker {
    config: WorkerConfig,
    retention: RetentionPolicy,
    source: Rc<dyn SnapshotSource>,
}

impl SnapshotWorker {
    #[must_use]
    pub fn new(source: Rc<dyn SnapshotSource>) -> Self {
        Self {
            // WorkerKind::Snapshot defaults enabled=true (hourly).
            config: WorkerConfig::defaults_for(WorkerKind::Snapshot),
            retention: RetentionPolicy::default(),
            source,
        }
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
        self.config.clone()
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

/// Whether any space on the shard holds a memory row — the test for "there
/// is something worth checkpointing".
#[must_use]
pub fn any_memory(stores: &brain_planner::executor::context::NamespaceStores) -> bool {
    use redb::ReadableTableMetadata;
    stores.sweep_targets().iter().any(|store| {
        store
            .read_txn()
            .ok()
            .and_then(|rtxn| {
                rtxn.open_table(brain_metadata::tables::memory::MEMORIES_TABLE)
                    .ok()
            })
            .and_then(|table| table.len().ok())
            .is_some_and(|n| n > 0)
    })
}

async fn do_snapshot_cycle(
    worker: &SnapshotWorker,
    ctx: &WorkerContext,
) -> Result<usize, WorkerError> {
    // Skip when there's nothing meaningful to snapshot: no space holds a
    // memory yet. This fires on every fresh shard's first tick (workers run
    // a cycle immediately at register, before any encode) — without this
    // guard each shard would write a redundant CHECKPOINT_BEGIN/END pair to
    // the WAL at startup, which throws off any consumer that reasons about
    // exact LSN positions (recovery tests, downstream tooling). Admin-driven
    // take_snapshot calls bypass the worker and don't need this gate.
    if !any_memory(&ctx.ops.executor.stores) {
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
