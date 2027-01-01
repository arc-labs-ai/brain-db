//! Per-shard Glommio executor + on-disk arena.
//!
//! One OS thread per shard hosts a `glommio::LocalExecutor` (single-threaded,
//! io_uring-driven) that owns the shard's `ArenaFile` + `SlotAllocator`.
//! The Tokio connection sends work through a `flume::Sender<ShardRequest>`.
//! `DispatchOp` replies over a
//! `tokio::sync::oneshot` channel. The shard stops polling a read's work when
//! the caller drops the receiver. A write runs to completion.
//! Every other request carries a per-call `flume::Sender` for its reply.
//!
//! On-disk layout:
//!
//! ```text
//!   <data_dir>/<shard_id>/
//!     shard.uuid            16 raw bytes; generated once on first open
//!     arena.bin             mmap'd by ArenaFile
//!     metadata.redb         the authoritative store
//!     llm_cache.redb        LLM extractor response cache
//!     wal/                  *.wal segments
//!     ns/
//!       <id>/
//!         spaces/<space>/derived/
//!           memory_text.tantivy/  lexical index over the space's memory text
//!           statements.tantivy/   lexical index over the space's statements
//!     snapshots/            snapshot bundles, once one is taken
//! ```
//!
//! `ensure_dirs` creates the root and `wal/`; a space's lexical index
//! directories are created when the space is first indexed or recovered;
//! `spawn_shard` creates the three files. The entity and
//! statement vector indexes live only in RAM and are rebuilt from redb
//! at boot: nothing writes `entity.hnsw` or `statement.hnsw`.
//!
//! Lifecycle is a two-handle split:
//!
//! ```text
//!   spawn_shard() ─▶ (ShardHandle, ShardJoiner)
//!                       │              │
//!                       │              │  (single-ownership;
//!                       │              │   not cloneable)
//!                       ▼              ▼
//!                 clone freely;   used by graceful
//!                 each clone      shutdown to await
//!                 owns a Sender   the thread's exit
//!                       │
//!                       ▼  (drop every clone)
//!                 channel closes ─▶ shard_main_loop exits ─▶ joiner.join() returns
//! ```
//!
//! flume is the boundary primitive between the connection layer and the
//! shard; a per-shard `Rc<Cell<bool>>` flag drives in-shard shutdown.

#![cfg(target_os = "linux")]
// OpsContext is intentionally `!Send + !Sync`. The
// per-shard Glommio executor is the containment boundary; `Rc<OpsContext>`
// is used in the shard's main loop without crossing threads.
// `shard.wal` is `Rc<RefCell<Option<Wal>>>`. The main loop's
// `AppendWalRecord` handler takes an *immutable* `borrow()` on the
// outer cell across `Wal::append(...).await`. The snapshot
// adapter also takes immutable borrows. The single-threaded Glommio
// executor + the discipline that the *only* `borrow_mut()` site is the
// shutdown path (after the scheduler has drained) guarantee no
// runtime panic. Without this allow, clippy's `await_holding_refcell_ref`
// rejects the per-shard refactor en masse.
#![allow(clippy::await_holding_refcell_ref)]

use redb::ReadableTable;
mod adapters;
mod cpu_profile;
pub mod credential_resolver;
#[cfg(test)]
mod deep_dispatch_permit;
mod derived_sweep;
#[cfg(feature = "deterministic-test-hooks")]
pub mod deterministic_hooks;
pub mod keys;
pub mod llm_bridge;
pub mod llm_setup;
pub mod quarantine;
mod rebuild;
mod replay_rate;
pub mod restore;
mod snapshot_bundle;
mod snapshot_capture;
pub mod snapshot_manifest;
mod space_adapters;
mod space_consolidation_adapter;
mod space_operations;
mod space_recovery;
mod space_retire;
pub mod tantivy_recovery;
pub mod tenant_embedder;
#[cfg(test)]
pub mod test_support;
pub mod worker_status;

pub use cpu_profile::{ActiveCpuProfile, CpuProfile, CpuProfileError, PendingCpuProfile};
pub use rebuild::RebuildTarget;
pub use space_operations::{
    KeyDestruction, RegistrySample, SlotRead, SpaceRequeueOutcome, SpaceRequeueReport,
    SpaceSubjectEraseOutcome, SpaceSubjectErasure, StatementVectorDirectory,
    StatementVectorSettings, StatementVectorShard,
};

use std::cell::{Cell, RefCell};
use std::future::Future;
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::Arc;

use brain_core::{BackfillId, BackfillProgress, BackfillRequest, MemoryId, ShardId, SlotVersion};
use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_index::entity_hnsw::{EntityHnswIndex, EntityHnswParams};
use brain_index::tantivy_shard::LexicalCoverage;
use brain_index::{HnswError, HnswIndex, IndexParams, PendingCapacity, SharedHnsw, SpaceAddress};
use brain_metadata::cascade::ForgetGrace;
use brain_metadata::tables::shard_model::{
    decide_bind, persist_binding, read_binding, BoundModel, NO_MODEL, SHARD_MODEL_TABLE,
};
use brain_metadata::{MetadataDb, PlacementState, SpacePlacement, SpacePlacements};
use brain_ops::error::OpError;
use brain_ops::index::text_indexer::rebuild::{MemoryRepairAck, MemoryRepairRequest};
use brain_ops::index::text_indexer::IndexerControl;
use brain_ops::subscribe::EventEnvelope;
use brain_ops::writer::WalSinkError;
use brain_ops::{OpsContext, RealWriterHandle, RedbCommittedWatermark};
use brain_planner::executor::context::{
    NamespaceStorePartition, NamespaceStores, NamespaceStoresError,
};
use brain_planner::{ExecutorContext, SharedMetadataDb, WriterHandle};
use brain_protocol::envelope::request::RequestBody;
use brain_storage::arena::{
    AllocError, ArenaFile, ArenaOpenError, SlotAllocator, DEFAULT_INITIAL_CAPACITY_SLOTS,
};
#[cfg(test)]
use brain_storage::recovery::recover;
use brain_storage::recovery::{MetadataSink, RecoveryError, RecoverySinks, SinkRouteError};
use brain_storage::wal::kinds::WalRecordKind;
use brain_storage::wal::{Lsn, Wal, WalConfig, WalError, WalRecord};
use brain_storage::ShardPaths;
use brain_workers::cache_evict::CacheEvictionSource;
use brain_workers::snapshot::SnapshotSource;
use brain_workers::wal_retention::WalRetentionSource;
use brain_workers::workers::frame_reclaim::FrameReclaimKnobs;
use brain_workers::{rebuild_memory_index, RebuildOutcome, RebuildSource};
use brain_workers::{
    AccessBoostWorker, AutoEdgeKnobs, AutoEdgeWorker, CacheEvictionWorker, CheckpointSource,
    CheckpointWorker, CounterReconcileWorker, DecayWorker, DisabledCacheEvictionSource,
    EdgeScrubWorker, ExtractorKnobs, ExtractorWorker, GlommioClassifierOffload,
    HnswMaintenanceWorker, IdempotencyCleanupWorker, LiveWorkerIntervalPublisher, LlmCacheSweeper,
    MetricsSnapshot, ReplayBudget, SlotReclamationWorker, SnapshotWorker, SpaceLinkWorker,
    WalRetentionWorker, Worker, WorkerConfig, WorkerKind, WorkerScheduler,
};

use self::adapters::{
    install_wal_checkpoint_barrier, ArenaSpaceVectorSource, RedbRebuildSource, ShardSnapshotSource,
};
use flume::{Receiver, Sender};
use glommio::{ExecutorJoinHandle, LocalExecutorBuilder, Placement};
use tokio::sync::oneshot;
use tracing::{debug, error, info, warn, Instrument as _};

// ---------------------------------------------------------------------------
// Request type.
// ---------------------------------------------------------------------------

type SubscriptionReadTask = std::pin::Pin<Box<dyn Future<Output = ()>>>;
type SubscriptionReadJob =
    Box<dyn FnOnce(Arc<space_operations::SpaceOperations>) -> SubscriptionReadTask + Send>;

enum ShardRequest {
    /// Trivial round-trip. The shard replies with `()`.
    Ping {
        reply_tx: Sender<()>,
    },
    SubscriptionRead(SubscriptionReadJob),
    /// Allocate a fresh slot. Returns `(slot_idx, slot_version)`.
    AllocSlot {
        reply_tx: Sender<Result<(u64, SlotVersion), ShardOpError>>,
    },
    /// Route a native request using its authenticated effective caller.
    DispatchOp(Box<DispatchWork>),
    /// Append a pre-built record to the WAL. Returns the durable LSN.
    /// Low-level op — `RealWriterHandle` wraps the real
    /// encode/forget/link payload construction inside a higher-level op.
    AppendWalRecord {
        record: WalRecord,
        reply_tx: Sender<Result<u64, ShardOpError>>,
    },
    /// Snapshot every per-shard worker's metrics. Used by the admin
    /// `/metrics` endpoint.
    SchedulerSnapshot {
        pending_work: worker_status::PendingRead,
        reply_tx: worker_status::Reply,
    },
    /// Registered worker names, independent of pending-depth collection.
    RegisteredWorkerNames {
        reply_tx: Sender<Vec<&'static str>>,
    },
    /// Attach a disabled CPU sampling event to this executor thread.
    OpenCpuProfile {
        reply_tx: Sender<Result<PendingCpuProfile, CpuProfileError>>,
    },
    /// Trigger a synchronous snapshot.
    /// The reply carries the snapshot id (mapped from
    /// `brain_workers::snapshot::SnapshotId.0`).
    TakeSnapshot {
        reply_tx: Sender<Result<u64, String>>,
    },
    /// List all on-disk snapshots for this shard.
    ListSnapshots {
        reply_tx: Sender<Result<Vec<SnapshotInfo>, String>>,
    },
    /// Delete a single snapshot by id.
    DeleteSnapshot {
        id: u64,
        reply_tx: Sender<Result<(), String>>,
    },
    /// Trigger an immediate memory-HNSW rebuild on this shard. What
    /// `POST /v1/rebuild-ann` dispatches; equivalent to
    /// `RebuildIndex { target: MemoryHnsw }`.
    RebuildHnsw {
        reply_tx: Sender<Result<RebuildReport, String>>,
    },
    /// Rebuild a chosen derived index from authoritative redb state
    /// (admin `POST /v1/rebuild?index=<target>`). Runs on the shard
    /// executor and shares its implementation with the boot-recovery
    /// path (`shard::rebuild`).
    RebuildIndex {
        target: rebuild::RebuildTarget,
        reply_tx: Sender<Result<RebuildReport, String>>,
    },
    /// Lift a namespace's custody quarantine after a re-anchor: replay its held WAL
    /// records in order, rebuild its derived indexes, then admit operations.
    LiftQuarantine {
        namespace: brain_storage::NamespaceUuid,
        reply_tx: Sender<Result<quarantine::LiftOutcome, ShardError>>,
    },
    /// Rotate the root key of one space's generation through the space's
    /// lane: the rotation is logged, synced and applied at its WAL position.
    RotateSpaceKey {
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
        deadline: std::time::Instant,
        reply_tx: oneshot::Sender<Result<space_operations::KeyRotation, OpError>>,
    },
    /// Snapshot the HNSW index counts. Used by the admin `/metrics`
    /// path to emit `brain_hnsw_*` families.
    HnswSnapshot {
        reply_tx: Sender<HnswCounts>,
    },
    #[cfg(feature = "telemetry")]
    DrainSpans {
        buffer: Vec<brain_telemetry::SpanRecord>,
        reply_tx: oneshot::Sender<Vec<brain_telemetry::SpanRecord>>,
    },
    TelemetrySnapshot {
        buffer: brain_telemetry::RecorderSnapshot,
        reply_tx: oneshot::Sender<TelemetrySnapshot>,
    },
    /// Sample the shard's on-disk storage footprint. Used by the
    /// admin `/metrics` path to emit `brain_wal_*`,
    /// `brain_metadata_size_bytes`, and `brain_arena_*` families.
    StorageStats {
        reply_tx: Sender<StorageStatsSnapshot>,
    },
    /// Sample the space registry's slots, counters and lane timings. Used by
    /// the admin `/metrics` path to emit the `brain_space_*` families.
    SpaceRegistrySample {
        reply_tx: Sender<RegistrySample>,
    },
    /// Measure the durable extraction (derivation) backlog from the
    /// shard's namespace stores. Used by metrics and the debug snapshot.
    /// A sample includes whether it covers the whole namespace catalog.
    ExtractionBacklog {
        reply_tx: Sender<Result<Option<ExtractionBacklogSnapshot>, ShardError>>,
    },
    /// Snapshot the predicate review queue — the qnames this shard's
    /// corpus coined that no schema declared, with sighting counts.
    /// Read-only operator diagnostic; not on any hot path.
    PredicateReview {
        reply_tx: Sender<Result<Vec<(String, u64)>, ShardError>>,
    },
    /// Pause / resume / run-now a single background worker.
    /// Replies with `true` iff the named worker exists.
    WorkerControl {
        name: String,
        action: WorkerAction,
        reply_tx: Sender<bool>,
    },
    /// `EXTRACT_BACKFILL`: put memories of one exact space back on its
    /// derivation queue (admin `POST /v1/extract/backfill`). A shard that does
    /// not hold the namespace or the space answers `NotFound`.
    ExtractBackfill {
        namespace: String,
        space: brain_core::SpaceId,
        selector: brain_protocol::BackfillSelector,
        reply_tx: Sender<Result<space_operations::SpaceRequeueOutcome, String>>,
    },
    /// Submit a resumable backfill run to this shard's `BackfillWorker`
    /// (admin `POST /v1/backfill`). Distinct from `ExtractBackfill`,
    /// which is a one-shot synchronous re-enqueue: this drives the
    /// durable, checkpointed, cancellable worker. The `Err(String)`
    /// reply is returned when the worker isn't provisioned on this
    /// shard, surfaced to the HTTP layer as a 500.
    BackfillSubmit {
        request: BackfillRequest,
        reply_tx: Sender<Result<BackfillId, String>>,
    },
    /// Flag the in-flight resumable backfill run matching `id` for
    /// cancellation (admin `DELETE /v1/backfill/<id>`). Reply is
    /// `Ok(true)` iff a matching run was flagged.
    BackfillCancel {
        id: BackfillId,
        reply_tx: Sender<Result<bool, String>>,
    },
    /// Snapshot this shard's most-recent resumable backfill progress
    /// (admin `GET /v1/backfill`).
    BackfillProgressSnapshot {
        reply_tx: Sender<Result<BackfillProgress, String>>,
    },
    /// Auto-abort every Active txn owned by `connection_id`. Fanned out
    /// by the connection layer the moment a TCP/TLS connection drops
    /// before TXN_COMMIT. Reply carries the
    /// count of aborted entries for connection-layer logging; the
    /// individual `TxnId`s stay on the shard.
    AbortOrphanedTxns {
        connection_id: [u8; 16],
        reply_tx: Sender<usize>,
    },
    /// Restore a soft-forgotten memory of one exact space and revert its
    /// FORGET cascade (admin `POST /v1/memories/{id}/restore`). A shard that
    /// does not hold the namespace, the space or the memory answers
    /// `NotFound`. The `Err(String)` reply is a real failure, surfaced to HTTP
    /// as `500`.
    RestoreMemory {
        namespace: String,
        space: brain_core::SpaceId,
        memory_id: brain_core::MemoryId,
        reply_tx: Sender<Result<brain_ops::AdminRestoreOutcome, String>>,
    },
    /// Erase one subject from one space's generation through the space's
    /// lane (admin `POST /v1/erasure`, once per active placement).
    EraseSpaceSubject {
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
        subject: brain_core::SubjectId,
        request_id: brain_core::RequestId,
        reply_tx: oneshot::Sender<Result<SpaceSubjectEraseOutcome, OpError>>,
    },
    /// Query the historical audit tables (`GET /v1/audit`). Runs on the
    /// shard executor, which owns the `metadata.redb` handle. Reads one
    /// index page (`limit` rows, resuming after `cursor`) and returns
    /// the decoded rows plus the cursor to continue from. Deployment-wide
    /// operator surface — no tenant scoping (the admin token owns the
    /// deployment).
    AuditQuery {
        selector: AuditSelector,
        limit: usize,
        cursor: Option<AuditCursor>,
        reply_tx: Sender<Result<AuditPage, ShardError>>,
    },
}

pub use space_operations::RecallCredential;

struct DispatchWork {
    credential: Option<RecallCredential>,
    req: RequestBody,
    caller: brain_ops::RequestCaller,
    /// The request's deadline, resolved when it was dispatched.
    deadline: brain_core::deadline::RequestDeadline,
    reply_tx: oneshot::Sender<ShardReply>,
    metadata: brain_protocol::envelope::RequestEnvelope,
    clock: brain_telemetry::StageClock,
    /// The caller span supplies local context for the dispatched request.
    parent_span: tracing::Span,
}

/// Action verbs for the `WorkerControl` shard request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkerAction {
    /// Pause the worker. Loop keeps ticking but skips `run_cycle`.
    Pause,
    /// Resume a paused worker (kicks the wake channel so the next
    /// cycle runs immediately rather than waiting out the current
    /// sleep).
    Resume,
    /// Wake the worker now; run one cycle outside the schedule.
    RunNow,
}

/// Counts surfaced by `ShardRequest::HnswSnapshot`. Pure data type so
/// it crosses the Tokio↔Glommio boundary without further plumbing.
#[derive(Clone, Copy, Debug, Default)]
pub struct HnswCounts {
    pub node_count: u64,
    pub tombstone_count: u64,
}

impl HnswCounts {
    /// Tombstone ratio in `[0, 1]`. Returns 0 when `node_count == 0`.
    #[must_use]
    pub fn tombstone_ratio(self) -> f64 {
        if self.node_count == 0 {
            0.0
        } else {
            self.tombstone_count as f64 / self.node_count as f64
        }
    }
}

/// Shard-local telemetry copied into the scraper's recording buffer.
pub struct TelemetrySnapshot {
    pub recording: brain_telemetry::RecorderSnapshot,
    #[cfg(feature = "telemetry")]
    pub resources: ResourceSnapshot,
    pub spans_sampled: u64,
    pub spans_dropped: u64,
    pub span_drain_cycles: u64,
    pub receipt_entries: u64,
    pub receipt_evictions: u64,
    #[cfg(feature = "telemetry")]
    pub metadata_io: brain_metadata::counting_backend::IoSnapshot,
}

#[cfg(feature = "telemetry")]
pub struct ResourceSnapshot {
    pub foreground: std::time::Duration,
    pub worker: Option<std::time::Duration>,
    pub reserved: u64,
    pub pending_receipts: u64,
    pub wal_buffers: u64,
}

#[cfg(feature = "telemetry")]
#[derive(Default)]
struct BusyTime {
    foreground: std::time::Duration,
    worker: std::time::Duration,
}

#[cfg(feature = "telemetry")]
impl BusyTime {
    fn sample_queue(total: &mut std::time::Duration, queue: glommio::TaskQueueHandle) {
        match glommio::executor().task_queue_stats(queue) {
            Ok(stats) => *total += stats.runtime(),
            Err(error) => debug!(%error, "shard task queue runtime unavailable"),
        }
    }

    fn sample(
        &mut self,
        scheduler: Option<&WorkerScheduler>,
        memory: &ShardRuntimeMemory,
        receipts: &operation_receipts::OperationReceipts,
        wal: Option<&Wal>,
    ) -> ResourceSnapshot {
        use brain_telemetry::MemoryFootprint;

        Self::sample_queue(
            &mut self.foreground,
            glommio::executor().current_task_queue(),
        );
        let worker = scheduler
            .and_then(WorkerScheduler::worker_task_queue)
            .map(|queue| {
                Self::sample_queue(&mut self.worker, queue);
                self.worker
            });
        ResourceSnapshot {
            foreground: self.foreground,
            worker,
            reserved: memory.memory_bytes(),
            pending_receipts: receipts.memory_bytes(),
            wal_buffers: wal.map_or(0, Wal::buffered_bytes),
        }
    }
}

#[cfg(feature = "telemetry")]
impl brain_telemetry::MemoryFootprint for ShardRuntimeMemory {
    fn memory_bytes(&self) -> u64 {
        self.envelopes
            .iter()
            .map(|(_, budget)| budget.reserved_bytes())
            .sum()
    }
}

/// On-disk storage footprint surfaced by
/// `ShardRequest::StorageStats`. Pure data type so it crosses the
/// Tokio↔Glommio boundary without further plumbing. All sizes are
/// sampled lazily on the scrape that asks for them — there is no
/// background tick.
#[derive(Clone, Copy, Debug, Default)]
pub struct StorageStatsSnapshot {
    /// Sum of bytes of every `wal/*.wal` segment file.
    pub wal_size_bytes: u64,
    /// Count of `wal/*.wal` segment files.
    pub wal_segments: u64,
    /// Byte size of the shard's `metadata.redb` file.
    pub metadata_size_bytes: u64,
    /// Addressable arena capacity in bytes (`capacity_slots * 1600`).
    pub arena_capacity_bytes: u64,
    /// Bytes backing currently-allocated slots (occupied + tombstoned).
    pub arena_used_bytes: u64,
    /// Currently-allocated slots (occupied + tombstoned).
    pub arena_slots_used: u64,
    /// Reclaimed slots sitting on the free list, ready to reuse.
    pub arena_slots_free: u64,
}

/// Derivation backlog surfaced by `ShardRequest::ExtractionBacklog`.
/// Pure data type so it crosses the Tokio↔Glommio boundary without
/// further plumbing.
///
/// Writes accepted by a shard outrun its extractor worker by a wide
/// margin, so this pair — how much work is owed and how stale the
/// oldest of it is — is what tells an operator a workspace is degrading
/// while every request still returns 200.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtractionBacklogSnapshot {
    /// Memories durably queued in the stores measured.
    pub depth: u64,
    /// Seconds the oldest scanned memory has waited. Zero when empty.
    pub oldest_age_secs: u64,
    pub catch_up_pending: Option<u64>,
    coverage: BacklogCoverage,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BacklogCoverage {
    Complete,
    Partial,
}

impl ExtractionBacklogSnapshot {
    /// Whether all cataloged namespaces and every open store were measured.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        self.coverage == BacklogCoverage::Complete
    }
}

/// Owned snapshot descriptor surfaced through `ShardHandle`. Mirrors
/// `brain_workers::snapshot::SnapshotDesc` but with plain types so it
/// can cross the admin HTTP boundary unchanged.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SnapshotInfo {
    pub id: u64,
    pub taken_at_unix_nanos: u64,
    pub size_bytes: u64,
}

/// Report returned by `rebuild-ann`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RebuildReport {
    /// Number of entries in the new index after rebuild.
    pub entries: usize,
    /// Wall-clock duration of the rebuild, in milliseconds.
    pub elapsed_ms: u64,
}

/// Which audit index an audit-log query walks. Pure data — crosses the
/// Tokio↔Glommio channel unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AuditSelector {
    /// Extraction-audit rows for one memory (`EXTRACTOR_AUDIT_BY_MEMORY`).
    Memory([u8; 16]),
    /// Extraction-audit rows produced by one extractor
    /// (`EXTRACTOR_AUDIT_BY_EXTRACTOR`).
    Extractor(u32),
    /// Extraction-audit rows whose `started_at_unix_nanos` falls in
    /// `[since, until]` (`EXTRACTOR_AUDIT_BY_TIME`).
    Time { since: u64, until: u64 },
    /// Entity-resolution-audit rows whose `created_at_unix_nanos` falls in
    /// `[since, until]`. The resolution table has no secondary index, so
    /// the scan walks the primary key (UUIDv7 ≈ creation order) and
    /// filters on the window.
    Resolution { since: u64, until: u64 },
}

/// Opaque pagination position: the last index key returned in the prior
/// page. `ts` is the leading key component for the `Time` selector; it is
/// ignored for `Memory` / `Extractor` / `Resolution`, whose scans have a
/// fixed (or absent) leading component and resume on `audit_id` alone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AuditCursor {
    pub ts: u64,
    pub audit_id: [u8; 16],
}

/// One page of audit rows plus the cursor to resume after the last row.
/// `next` is `Some` iff at least one further row exists past this page.
#[derive(Clone, Debug)]
pub enum AuditPage {
    Extraction {
        rows: Vec<brain_metadata::tables::audit::ExtractionAudit>,
        next: Option<AuditCursor>,
    },
    Resolution {
        rows: Vec<ResolutionAuditView>,
        next: Option<AuditCursor>,
    },
}

/// A resolution audit row as the admin surface returns it: the stored row,
/// and its candidate surface opened with the owning tenant's keys.
///
/// The surface is opened here, in the shard, because this is where the
/// tenant's store and the row's scope are both in hand; nothing past this
/// point holds a key.
#[derive(Clone)]
pub struct ResolutionAuditView {
    pub audit: brain_metadata::tables::audit::ResolutionAudit,
    /// `None` when the row records no surface, when its subject has been
    /// erased, or when the tenant's keys are not loaded — the admin surface
    /// does not say which, as a read of an erased mention does not.
    pub candidate_name: Option<String>,
}

/// Prints shape only: the surface is a subject's words, and a `Debug` that
/// rendered it would put them in a log line no erasure reaches.
impl std::fmt::Debug for ResolutionAuditView {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ResolutionAuditView")
            .field("audit_id", &self.audit.audit_id_bytes)
            .field("has_candidate_name", &self.candidate_name.is_some())
            .finish_non_exhaustive()
    }
}

// ---------------------------------------------------------------------------
// Spawn config
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct ShardRuntimeMemory {
    envelopes: Vec<(brain_core::CacheConsumer, brain_core::MemoryBudget)>,
}

impl ShardRuntimeMemory {
    fn from_boot(memory: &crate::machine::BootMemory, shard: usize) -> Self {
        Self {
            envelopes: brain_core::CacheConsumer::ALL
                .into_iter()
                .filter_map(|consumer| {
                    memory
                        .runtime_envelope(shard, consumer)
                        .map(|envelope| (consumer, envelope.clone()))
                })
                .collect(),
        }
    }

    fn runtime_envelope(
        &self,
        consumer: brain_core::CacheConsumer,
    ) -> Option<&brain_core::MemoryBudget> {
        self.envelopes
            .iter()
            .find_map(|(class, budget)| (*class == consumer).then_some(budget))
    }

    fn namespace_store_partition(
        &self,
        bounds: &brain_core::bounds::MachineBounds,
    ) -> NamespaceStorePartition {
        use brain_core::CacheConsumer as C;

        let envelope_bytes = |consumer| {
            self.runtime_envelope(consumer)
                .and_then(|budget| budget.ceiling().bytes())
                .expect("boot ledger provides a bounded namespace store envelope")
        };
        let bytes = envelope_bytes(C::NamespaceMetadataPageCaches)
            .checked_add(envelope_bytes(C::AidsPageCaches))
            .expect("namespace store envelopes fit the boot ledger");
        NamespaceStorePartition::new(brain_core::MemoryBudget::from_sensed(Some(bytes)), bounds)
    }
}

#[cfg(all(test, feature = "telemetry"))]
mod runtime_memory_tests {
    use super::{BusyTime, ShardRuntimeMemory};
    use brain_core::{CacheConsumer, MemoryBudget};
    use brain_telemetry::MemoryFootprint;

    #[test]
    fn executor_busy_time_excludes_idle_for_foreground_and_worker() {
        use std::time::{Duration, Instant};
        use tracing::Instrument as _;

        glommio::LocalExecutorBuilder::default()
            .make()
            .expect("create shard executor")
            .run(async {
                let executor = glommio::executor();
                let foreground = executor.current_task_queue();
                let worker = executor.create_task_queue(
                    glommio::Shares::Static(1),
                    glommio::Latency::NotImportant,
                    "test-worker",
                );
                for queue in [foreground, worker] {
                    let mut total = Duration::ZERO;
                    BusyTime::sample_queue(&mut total, queue);
                    let before_idle = total;
                    glommio::timer::sleep(Duration::from_millis(50)).await;
                    BusyTime::sample_queue(&mut total, queue);
                    assert!(total - before_idle < Duration::from_millis(10));
                    let before_work = total;
                    glommio::spawn_local_into(
                        async {
                            let started = Instant::now();
                            while started.elapsed() < Duration::from_millis(20) {
                                std::hint::spin_loop();
                            }
                        }
                        .in_current_span(),
                        queue,
                    )
                    .expect("spawn queue workload")
                    .await;
                    glommio::timer::sleep(Duration::from_millis(1)).await;
                    BusyTime::sample_queue(&mut total, queue);
                    let work = total - before_work;
                    assert!(work >= Duration::from_millis(10), "{queue:?}: {work:?}");
                }
            });
    }

    #[test]
    fn shard_runtime_footprint_tracks_live_reservations() {
        let consumer = CacheConsumer::NamespaceMetadataPageCaches;
        let budget = MemoryBudget::from_sensed(Some(4096));
        let memory = ShardRuntimeMemory {
            envelopes: vec![(consumer, budget.clone())],
        };
        assert_eq!(memory.memory_bytes(), 0);
        let grant = budget.reserve(consumer, 1024).expect("within budget");
        assert_eq!(memory.memory_bytes(), 1024);
        drop(grant);
        assert_eq!(memory.memory_bytes(), 0);
    }
}

#[derive(Clone)]
pub struct PublicationCache {
    budget: brain_core::MemoryBudget,
    bytes: std::num::NonZeroUsize,
}

impl PublicationCache {
    fn new(budget: brain_core::MemoryBudget) -> Self {
        let bytes =
            usize::try_from(brain_core::bounds::active().space_publication_cache_bytes_per_store)
                .expect("resolved publication cache size fits usize");
        Self {
            budget,
            bytes: std::num::NonZeroUsize::new(bytes)
                .expect("resolved publication cache size is positive"),
        }
    }

    #[cfg(test)]
    fn fixture() -> Self {
        let bytes = std::num::NonZeroU64::new(
            brain_core::bounds::active().space_publication_cache_bytes_per_store,
        )
        .expect("resolved publication cache size is positive");
        Self::new(brain_core::MemoryBudget::new(brain_core::Ceiling::Sensed(
            bytes,
        )))
    }
}

/// Validated settings and shared dependencies for shard startup.
#[derive(Clone)]
pub struct ShardSpawnConfig {
    checkpoint: Option<Arc<brain_metadata::CheckpointDurability>>,
    runtime_memory: Option<ShardRuntimeMemory>,
    boot_nonce: BootNonce,
    receipt_config: crate::config::ReceiptConfig,
    memory_inspect_max_rows: brain_ops::memory_artifact::InspectPageLimit,
    telemetry_switches: Arc<brain_telemetry::TelemetrySwitches>,
    channel_capacity: usize,
    /// How long an event page stays resumable after its cursor is issued.
    event_cursor_idle: std::time::Duration,
    /// How long the shard's exit waits for its blocking pool's lanes: the
    /// server's shard drain budget. Lanes still in a job then are named in a
    /// WARN and left detached, so a stuck job cannot hold the shard thread.
    blocking_drain: std::time::Duration,
    /// How many shards this deployment runs in total (`[storage]
    /// shard_count`). A shard only ever reads its own data, so handlers
    /// need this to say whether their answer covers the deployment —
    /// `SPACE_LIST`'s `cross_shard_complete`. Defaults to 1.
    total_shards: usize,
    /// Root data directory. Per-shard subdir is `<data_dir>/<shard_id>/`.
    data_dir: PathBuf,
    /// Initial arena capacity in slots. The arena is populated only
    /// during WAL replay, which grows it on demand via
    /// `ArenaFile::grow_to` to fit the whole recovered dataset
    /// regardless of this initial size. In a live run the only write
    /// that reaches it is a hard FORGET zeroing a slot, and the only
    /// read is the one boot-time scan that rebuilds the memory HNSW;
    /// every live vector is served from its pointer-selected sealed frame.
    arena_initial_capacity_slots: u64,
    /// WAL configuration (segment size limit, retained-bytes threshold).
    wal_config: WalConfig,
    /// Requests the shard dispatches at once.
    dispatch_permits: usize,
    /// HNSW geometry + search knobs for this shard's vector index,
    /// ferried from `[hnsw]`. The section's defaults equal
    /// `IndexParams::default()`.
    index_params: IndexParams,
    /// Maximum number of occupied or reserved slots in the memory index's pending tier.
    pending_capacity: PendingCapacity,
    statement_maintainers: Option<Arc<brain_metadata::StatementMaintainers>>,
    statement_vectors: Option<Arc<StatementVectorShard>>,
    /// Startup maintenance cadences from `[workers]`, resolved against the
    /// built-in table and paired with the kind each one governs.
    maintenance_worker_configs: [(WorkerKind, WorkerConfig); 9],
    /// How long a restart may spend replaying the log, from `[server]`.
    boot_replay_budget: std::time::Duration,
    forget_grace: ForgetGrace,
    list_visit_budget: NonZeroUsize,
    /// The recall fraction disk IVF probes are planned to reach, from `[memory]`.
    ivf_recall_target: brain_planner::query::RecallTarget,
    history_retention: brain_metadata::HistoryRetention,
    /// Process-wide updates to supported maintenance cadences.
    live_worker_intervals: Option<LiveWorkerIntervalPublisher>,
    /// Per-shard auto-edge worker knobs. Defaults registered
    /// every shard with a 100 ms tick, top_k=5, threshold=0.85,
    /// channel cap 1024. Set `enabled=false` to skip registration
    /// entirely (no worker, no channel, encodes see a `None` sender).
    auto_edge: AutoEdgeSpawnConfig,
    /// Per-shard extractor pipeline knobs. Same shape as
    /// `auto_edge` — `enabled=false` skips registration entirely.
    extractor: ExtractorSpawnConfig,
    /// Per-shard causal-edge worker knobs. Extractor-driven;
    /// `enabled=false` skips registration entirely (no worker, no
    /// channel, the extractor's enqueue path stays `None`).
    causal_edge: CausalEdgeSpawnConfig,
    /// Retracted-statement GC worker knobs. Off by default.
    statement_reclaim: StatementReclaimSpawnConfig,
    /// Memory-frame reclamation is disabled unless explicitly provisioned.
    frame_reclaim: WorkerConfig,
    /// Source-frame limit for each frame-reclaim write exclusion.
    frame_reclaim_knobs: FrameReclaimKnobs,
    predicate_gc: PredicateGcSpawnConfig,
    /// Superseded-statement GC worker knobs. Off by default.
    supersession_sweeper: SupersessionSweeperSpawnConfig,
    /// Entity merge-review-queue sweeper cadence.
    ambiguity_resolver: AmbiguityResolverSpawnConfig,
    /// Statement confidence-refresh sweep cadence.
    confidence_sweep: ConfidenceSweepSpawnConfig,
    /// LLM extractor response-cache TTL sweep cadence.
    llm_cache_sweep: LlmCacheSweepSpawnConfig,
    classifier: ShardClassifier,
    /// Extractor pipeline tuning for entity resolution.
    extractor_tuning: ExtractorTuningSpawnConfig,
    /// Index-pipeline tuning (tantivy commit cadence).
    index: IndexSpawnConfig,
    /// Text → vector dispatcher used inside the shard's executor.
    ///
    /// The same `Arc` is cloned into every shard at process startup, so one
    /// endpoint binding serves all N shards. In production this is the
    /// configured endpoint's dispatcher; tests inject a file-local stub.
    dispatcher: Arc<dyn Dispatcher>,
    /// The process's cue cache. Every shard holds the same one, and every
    /// embedder a shard hands out is scoped through it by namespace.
    cue_cache: Arc<brain_embed::CueCache>,
    /// When a recall's query-cue embed sends its one hedge.
    query_embed_hedge: brain_ops::QueryEmbedHedge,
    /// When a write window's embedding pass sends its one hedge.
    write_embed_hedge: brain_ops::WriteEmbedHedge,
    /// Operator gate on the cross-encoder rerank capability. Operator
    /// flips `enabled = false` to opt out — recall then orders by RRF
    /// alone, with no rerank stage and no error. Enabled-but-fails-to-load
    /// is a hard spawn failure (see [`ShardError::CrossEncoderInitFailed`]).
    rerank: RerankSpawnConfig,
    /// Provider credentials / model overrides for the LLM extractor
    /// tier, ferried from `Config.llm`. Resolved env-first /
    /// config-fallback at shard spawn (`llm_setup::build_llm_deps`).
    llm: LlmSpawnConfig,
    /// The vector space this deployment's embedder is bound to, measured
    /// from its own rows. `None` on a deployment whose embedder serves no
    /// measurable space, where no tenant embedding credential can be
    /// registered and every tenant embeds on the operator's key.
    embedding_identity: Option<brain_llm::embedding::VectorSpaceIdentity>,
    /// What supplies each namespace store's key sources: the space key a
    /// provisioning mints, the name-tag MAC key the entity index is keyed
    /// on, and the per-subject data keys mentions are sealed under.
    ///
    /// `None` is the **no key material** state, and it is a refusal rather
    /// than a mode: every namespace store this shard opens then provisions
    /// no space, mints no key and serves no entity graph. Production builds
    /// one from `[keystore]` (`self::keys::open`); a test that needs a write
    /// to land supplies
    /// [`FixtureKeySources`](brain_planner::executor::context::FixtureKeySources).
    key_sources: Option<Arc<dyn brain_planner::executor::context::NamespaceKeySources>>,
    generation_custody: Option<Arc<keys::KeystoreKeySources>>,
    /// How exact-space memories are linked: the similarity and temporal
    /// stages of `[workers.auto_edge]` and `[workers.succession]`.
    space_link_policy: brain_metadata::SpaceLinkPolicy,
    #[cfg(feature = "wal-crash-test-hooks")]
    wal_sync_marker: Option<PathBuf>,
}

/// Knobs ferried from `Config.llm` into the spawn path: the single
/// provider credential + model id for the LLM extractor tier. Local to
/// the shard module (mirrors the other `*SpawnConfig` types) so the
/// `#[path]`-mounted integration tests don't pull in `crate::config`.
/// Empty / `None` fields fall back to the environment at resolution
/// time. The provider is derived from the model id, not configured.
#[derive(Clone, Debug, Default)]
pub struct LlmSpawnConfig {
    /// Model id extraction falls back to when a tenant's registered
    /// credential does not name one.
    pub model: Option<String>,
    /// `[extractors.llm] max_tokens` sets the declared extractors' ceiling.
    pub extractor_max_tokens: Option<u32>,
    pub compose_window_tokens: Option<std::num::NonZeroU32>,
    /// The deployment's credential sealing key, and where each shard
    /// publishes its own view of the namespaces it holds.
    ///
    /// A tenant's provider key lives in that tenant's own directory on this
    /// shard, sealed under this key. `None` leaves the model derivation
    /// stages degraded with a per-write reason, which is what a test harness
    /// that never registers a credential wants.
    pub credentials: Option<Arc<self::credential_resolver::ShardCredentials>>,
    /// The deployment's egress policy: a tenant embedding endpoint is used
    /// only when it admits it.
    pub egress: brain_llm::EgressPolicy,
}

/// Knobs ferried from `Config.rerank` into the spawn path.
///
/// The derived `Default` is `enabled: false` (model-free): the cross-encoder
/// needs an on-disk model an operator provides, and an enabled-but-unloadable
/// capability is a hard shard-spawn failure. Production overrides this
/// explicitly from `Config.rerank.enabled` (see main.rs); the default only
/// feeds `ShardSpawnConfig::new`, used by tests, so it must spawn without models.
#[derive(Clone, Debug, Default)]
pub struct RerankSpawnConfig {
    pub enabled: bool,
}

/// Knobs ferried from `Config.workers.auto_edge` into the spawn path.
/// Lives here (vs. server::config) so the shard crate doesn't have to
/// depend on the parent server crate's TOML wrapper.
#[derive(Clone, Debug)]
pub struct AutoEdgeSpawnConfig {
    pub enabled: bool,
    pub interval_ms: u64,
    pub batch_size: usize,
    pub similarity_threshold: f32,
    pub top_k: usize,
    pub ef_search: usize,
    pub channel_capacity: usize,
}

impl Default for AutoEdgeSpawnConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            interval_ms: 100,
            batch_size: 256,
            similarity_threshold: 0.85,
            top_k: 5,
            ef_search: 64,
            channel_capacity: 1024,
        }
    }
}

/// Knobs ferried from `Config.workers.extractor` into the spawn path.
/// Tuning for the extraction pipeline worker. The worker is always
/// provisioned — extraction is a non-configurable, always-on capability
/// (like the embedder) — so there is no separate `enabled` knob here.
#[derive(Clone, Debug)]
pub struct ExtractorSpawnConfig {
    pub interval_ms: u64,
    pub drain_per_cycle: usize,
    pub channel_capacity: usize,
    pub skip_already_extracted: bool,
    /// Memories the extractor worker batches into one classifier
    /// forward pass per cycle iteration.
    pub batch_size: usize,
    /// Retry and attribution bounds the extractor worker is held to, ferried
    /// from `[workers.extractor]`. Carried as the worker's own policy type so
    /// the spawn path hands it over whole and the defaults stay derived.
    pub retry_policy: brain_workers::workers::extractor::ExtractorRetryPolicy,
}

impl ExtractorSpawnConfig {
    fn without_fixture_drain(mut self) -> Self {
        self.drain_per_cycle = 0;
        self
    }
}

impl Default for ExtractorSpawnConfig {
    fn default() -> Self {
        Self {
            interval_ms: 1000,
            drain_per_cycle: 32,
            channel_capacity: 1024,
            skip_already_extracted: true,
            batch_size: brain_core::bounds::active().llm_fanout,
            retry_policy: brain_workers::workers::extractor::ExtractorRetryPolicy::default(),
        }
    }
}

/// Knobs ferried from `Config.workers.causal_edge` into the spawn
/// path. Mirrors `AutoEdgeSpawnConfig` but with causal-specific
/// fields (whitelist, per-statement fan-out caps, confidence floor).
#[derive(Clone, Debug)]
pub struct CausalEdgeSpawnConfig {
    pub enabled: bool,
    pub interval_ms: u64,
    pub batch_size: usize,
    pub min_confidence: f32,
    /// Explicit `(namespace, name)` pairs. An empty list permits no
    /// causal-edge derivation.
    pub whitelist_qnames: Vec<(String, String)>,
    pub max_effect_memories_per_statement: usize,
    pub max_cause_memories_per_statement: usize,
    pub max_related_statements_per_entity: usize,
    pub channel_capacity: usize,
}

impl Default for CausalEdgeSpawnConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            interval_ms: 200,
            batch_size: 64,
            min_confidence: 0.6,
            whitelist_qnames: Vec::new(),
            max_effect_memories_per_statement: brain_workers::DEFAULT_MAX_EFFECT_MEMORIES,
            max_cause_memories_per_statement: brain_workers::DEFAULT_MAX_CAUSE_MEMORIES,
            max_related_statements_per_entity: brain_workers::DEFAULT_MAX_RELATED_STATEMENTS,
            channel_capacity: 1024,
        }
    }
}

/// Knobs ferried from `Config.workers.statement_reclaim` into the spawn
/// path. The retracted-statement GC worker is off by default.
#[derive(Clone, Copy, Debug)]
pub struct StatementReclaimSpawnConfig {
    pub enabled: bool,
    pub grace_seconds: u64,
    pub period_seconds: u64,
}

impl Default for StatementReclaimSpawnConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            grace_seconds: brain_workers::workers::statement_reclaim::DEFAULT_GRACE_SECONDS,
            period_seconds: brain_workers::workers::statement_reclaim::DEFAULT_PERIOD_SECONDS,
        }
    }
}

/// Knobs ferried from `Config.workers.predicate_gc` into the shard spawn
/// path. Coined-predicate GC is off by default.
#[derive(Clone, Copy, Debug)]
pub struct PredicateGcSpawnConfig {
    pub enabled: bool,
    pub grace_seconds: u64,
    pub period_seconds: u64,
    pub dry_run: bool,
}

impl Default for PredicateGcSpawnConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            grace_seconds: brain_workers::workers::predicate_gc::DEFAULT_GRACE_SECONDS,
            period_seconds: brain_workers::workers::predicate_gc::DEFAULT_PERIOD_SECONDS,
            dry_run: false,
        }
    }
}

/// Knobs ferried from `Config.workers.supersession_sweeper` into the
/// spawn path. `enabled` is the gate and defaults to `false`, so the
/// worker is not registered unless an operator opts in;
/// `retention_seconds` is tuning (how old a superseded row must be
/// before physical delete). Superseded rows are filtered from every
/// read regardless, so this only controls disk reclamation.
#[derive(Clone, Copy, Debug)]
pub struct SupersessionSweeperSpawnConfig {
    pub enabled: bool,
    pub retention_seconds: u64,
    pub period_seconds: u64,
    pub dry_run: bool,
}

impl Default for SupersessionSweeperSpawnConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            retention_seconds: 0,
            period_seconds: brain_workers::workers::supersession_sweeper::DEFAULT_PERIOD_SECONDS,
            dry_run: false,
        }
    }
}

/// Knobs ferried from `Config.workers.ambiguity_resolver`.
#[derive(Clone, Copy, Debug)]
pub struct AmbiguityResolverSpawnConfig {
    pub enabled: bool,
    pub interval_secs: u64,
}

impl Default for AmbiguityResolverSpawnConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            interval_secs: brain_workers::workers::ambiguity_resolver::DEFAULT_INTERVAL_SECS,
        }
    }
}

/// Knobs ferried from `Config.workers.confidence_sweep`.
#[derive(Clone, Copy, Debug)]
pub struct ConfidenceSweepSpawnConfig {
    pub enabled: bool,
    pub interval_secs: u64,
}

impl Default for ConfidenceSweepSpawnConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            interval_secs: brain_workers::workers::confidence_sweep::DEFAULT_INTERVAL_SECS,
        }
    }
}

/// Knobs ferried from `Config.workers.llm_cache_sweep`.
#[derive(Clone, Copy, Debug)]
pub struct LlmCacheSweepSpawnConfig {
    pub enabled: bool,
    pub interval_secs: u64,
}

impl Default for LlmCacheSweepSpawnConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            interval_secs: brain_workers::workers::llm_cache_sweeper::DEFAULT_INTERVAL_SECS,
        }
    }
}

/// A classifier, the configuration reported for that model, and how many
/// classifications one shard may keep waiting on it at once.
#[derive(Clone, Default)]
pub struct ShardClassifier {
    config: brain_extractors::ClassifierConfig,
    model: Option<Arc<dyn brain_extractors::ClassifierModel>>,
    /// The shard's share of the model's in-flight batch capacity; zero when
    /// no model serves the shard.
    lanes: usize,
}

impl ShardClassifier {
    /// Bundle a loaded model with its diagnostic configuration.
    pub fn new(
        config: brain_extractors::ClassifierConfig,
        model: Arc<dyn brain_extractors::ClassifierModel>,
    ) -> Self {
        Self {
            config,
            model: Some(model),
            lanes: 0,
        }
    }

    /// Let each shard keep `lanes` classifications waiting on the model.
    #[must_use]
    pub fn with_lanes(mut self, lanes: usize) -> Self {
        self.lanes = lanes;
        self
    }
}

/// Knobs for entity resolution.
#[derive(Clone, Debug)]
pub struct ExtractorTuningSpawnConfig {
    /// Tier-3 entity-resolution cosine floor.
    pub resolver_embed_threshold: f32,
}

impl Default for ExtractorTuningSpawnConfig {
    fn default() -> Self {
        Self {
            resolver_embed_threshold: brain_extractors::resolver::EMBED_RESOLVE_THRESHOLD,
        }
    }
}

/// Knobs ferried from `Config.index` into the spawn path. Tantivy
/// group-commit cadence.
#[derive(Clone, Copy, Debug)]
pub struct IndexSpawnConfig {
    pub tantivy_commit_n: usize,
    pub tantivy_commit_ms: u64,
}

impl Default for IndexSpawnConfig {
    fn default() -> Self {
        Self {
            tantivy_commit_n: brain_ops::index::text_indexer::DEFAULT_COMMIT_N,
            tantivy_commit_ms: brain_ops::index::text_indexer::DEFAULT_COMMIT_MS,
        }
    }
}

impl IndexSpawnConfig {
    /// The commit cadence the text indexers run, at least one write and one
    /// millisecond.
    pub fn commit_policy(self) -> brain_ops::index::text_indexer::CommitPolicy {
        brain_ops::index::text_indexer::CommitPolicy::new(
            self.tantivy_commit_n.max(1),
            std::time::Duration::from_millis(self.tantivy_commit_ms.max(1)),
        )
    }
}

/// Process-wide dependencies shared by all shards.
pub struct ShardDeps {
    dispatcher: Arc<dyn Dispatcher>,
    cue_cache: Arc<brain_embed::CueCache>,
    embedding_identity: Option<brain_llm::embedding::VectorSpaceIdentity>,
    credentials: Option<Arc<credential_resolver::ShardCredentials>>,
    key_sources: Option<Arc<dyn brain_planner::executor::context::NamespaceKeySources>>,
    classifier: ShardClassifier,
}

impl ShardDeps {
    /// Collects the process-wide dependencies shared by all shards.
    #[must_use]
    pub fn new(
        dispatcher: Arc<dyn Dispatcher>,
        cue_cache: Arc<brain_embed::CueCache>,
        embedding_identity: Option<brain_llm::embedding::VectorSpaceIdentity>,
        credentials: Option<Arc<credential_resolver::ShardCredentials>>,
        key_sources: Option<Arc<dyn brain_planner::executor::context::NamespaceKeySources>>,
        classifier: ShardClassifier,
    ) -> Self {
        Self {
            dispatcher,
            cue_cache,
            embedding_identity,
            credentials,
            key_sources,
            classifier,
        }
    }
}

/// Refusal to construct a shard configuration.
#[derive(Debug, thiserror::Error)]
pub enum ShardSpawnConfigError {
    /// The pending buffer cannot hold a maximum-size transaction.
    #[error("hnsw.pending_capacity is {capacity} and must be >= {limit}")]
    PendingCapacityBelowTxnLimit { capacity: usize, limit: usize },
    /// The edge sections do not form a space link policy.
    #[error(transparent)]
    SpaceLinkPolicy(#[from] crate::config::ConfigError),
    /// The query-embed hedge delay is out of range.
    #[error("retrieval.query_embed_hedge_ms: {0}")]
    QueryEmbedHedge(#[from] brain_ops::HedgeDelayTooLong),
    /// The write-embed hedge share is out of range.
    #[error("shard.write_embed_hedge_percent: {0}")]
    WriteEmbedHedge(#[from] brain_ops::HedgeShareTooHigh),
}

/// Bounds the number of queued requests in a shard's request channel.
const SHARD_CHANNEL_CAPACITY: usize = 1024;

impl ShardSpawnConfig {
    /// Wait at most `drain` for the shard's blocking lanes when it exits.
    #[must_use]
    pub fn with_blocking_drain(mut self, drain: std::time::Duration) -> Self {
        self.blocking_drain = drain;
        self
    }

    pub fn with_statement_maintainers(
        mut self,
        maintainers: Arc<brain_metadata::StatementMaintainers>,
    ) -> Self {
        self.statement_maintainers = Some(maintainers);
        self
    }

    #[must_use]
    pub fn with_statement_vector_deployment(
        mut self,
        deployment: &crate::config::StatementVectorDeployment,
        mut base_transactional: Vec<Arc<dyn brain_metadata::StatementIndexMaintainer>>,
        mut base_resident: Vec<Arc<dyn brain_metadata::ResidentStatementIndexMaintainer>>,
        change_limit: usize,
        max_resident: usize,
    ) -> Self {
        let settings = StatementVectorSettings::new(
            deployment.width(),
            deployment.batch_size(),
            deployment.permits(),
        )
        .expect("validated at config load");
        let directory = Arc::new(StatementVectorDirectory::new(max_resident));
        base_transactional.push(Arc::new(brain_metadata::StatementVectorMaintainer));
        base_resident.push(directory.clone());
        self.statement_vectors = Some(Arc::new(StatementVectorShard::new(directory, settings)));
        self.with_statement_maintainers(Arc::new(brain_metadata::StatementMaintainers::new(
            base_transactional,
            base_resident,
            change_limit,
        )))
    }

    #[must_use]
    pub fn with_telemetry_switches(
        mut self,
        switches: Arc<brain_telemetry::TelemetrySwitches>,
    ) -> Self {
        self.telemetry_switches = switches;
        self
    }

    #[must_use]
    pub fn with_boot_nonce(mut self, nonce: BootNonce) -> Self {
        self.boot_nonce = nonce;
        self
    }

    #[must_use]
    pub fn with_checkpoint_registry(
        mut self,
        checkpoint: Arc<brain_metadata::CheckpointDurability>,
    ) -> Self {
        self.checkpoint = Some(checkpoint);
        self
    }

    #[must_use]
    pub fn with_runtime_memory(
        mut self,
        memory: &crate::machine::BootMemory,
        shard: usize,
    ) -> Self {
        self.runtime_memory = Some(ShardRuntimeMemory::from_boot(memory, shard));
        self
    }

    /// Construct with arena under `data_dir`, every other knob
    /// defaulted. The caller supplies the embedding `dispatcher` because a
    /// real one is an endpoint, a credential and a measured vector space
    /// that cannot reasonably default; tests pass in their own stub. The cue
    /// store is disabled, so tenant cues reach the tenant's endpoint every
    /// time.
    #[must_use]
    pub fn new(data_dir: impl Into<PathBuf>, dispatcher: Arc<dyn Dispatcher>) -> Self {
        Self {
            checkpoint: None,
            runtime_memory: None,
            boot_nonce: BootNonce::from_clock(),
            receipt_config: crate::config::ReceiptConfig::default(),
            memory_inspect_max_rows: Default::default(),
            telemetry_switches: Arc::new(brain_telemetry::TelemetrySwitches::new(
                true,
                false,
                0,
                u32::MAX,
            )),
            channel_capacity: SHARD_CHANNEL_CAPACITY,
            event_cursor_idle: space_operations::RegistryBounds::EVENT_CURSOR_IDLE,
            blocking_drain: crate::shutdown::DEFAULT_SHARD_DRAIN_BUDGET,
            total_shards: 1,
            data_dir: data_dir.into(),
            arena_initial_capacity_slots: DEFAULT_INITIAL_CAPACITY_SLOTS,
            wal_config: WalConfig::default(),
            dispatch_permits: brain_core::bounds::active().dispatch_permits_per_shard,
            index_params: IndexParams::default(),
            pending_capacity: PendingCapacity::default(),
            maintenance_worker_configs: crate::config::WorkersConfig::default()
                .maintenance_worker_configs(),
            boot_replay_budget: brain_core::bounds::DEFAULT_BOOT_REPLAY_BUDGET,
            forget_grace: ForgetGrace::DEFAULT,
            list_visit_budget: crate::config::MemoryConfig::default().list_visit_budget(),
            ivf_recall_target: crate::config::MemoryConfig::default().ivf_recall_target(),
            history_retention: crate::config::MemoryConfig::default().history_retention(),
            live_worker_intervals: None,
            auto_edge: AutoEdgeSpawnConfig::default(),
            extractor: ExtractorSpawnConfig::default(),
            causal_edge: CausalEdgeSpawnConfig::default(),
            statement_reclaim: StatementReclaimSpawnConfig::default(),
            frame_reclaim: WorkerConfig::defaults_for(WorkerKind::FrameReclaim),
            frame_reclaim_knobs: FrameReclaimKnobs::default(),
            predicate_gc: PredicateGcSpawnConfig::default(),
            supersession_sweeper: SupersessionSweeperSpawnConfig::default(),
            ambiguity_resolver: AmbiguityResolverSpawnConfig::default(),
            confidence_sweep: ConfidenceSweepSpawnConfig::default(),
            llm_cache_sweep: LlmCacheSweepSpawnConfig::default(),
            classifier: ShardClassifier::default(),
            extractor_tuning: ExtractorTuningSpawnConfig::default(),
            index: IndexSpawnConfig::default(),
            dispatcher,
            cue_cache: Arc::new(brain_embed::CueCache::disabled()),
            query_embed_hedge: brain_ops::QueryEmbedHedge::default(),
            write_embed_hedge: brain_ops::WriteEmbedHedge::default(),
            rerank: RerankSpawnConfig::default(),
            llm: LlmSpawnConfig::default(),
            embedding_identity: None,
            // No key material by default. A shard spawned this way
            // provisions no space and serves no entity graph, which is the
            // state a deployment with no `[keystore]` is in; a caller that
            // needs writes to land attaches a source explicitly.
            key_sources: None,
            generation_custody: None,
            statement_maintainers: None,
            statement_vectors: None,
            space_link_policy: crate::config::WorkersConfig::default()
                .space_link_policy()
                .expect("the default edge sections form a space link policy"),
            #[cfg(feature = "wal-crash-test-hooks")]
            wal_sync_marker: None,
        }
    }

    /// Resolve shard settings and require enough pending slots for a maximum-size transaction.
    pub fn from_config(
        cfg: &crate::config::Config,
        deps: ShardDeps,
    ) -> Result<Self, ShardSpawnConfigError> {
        let pending_capacity = Self::validate_pending_capacity(cfg.hnsw.pending_capacity)?;
        let bounds = brain_core::bounds::active();
        let causal_whitelist: Vec<(String, String)> = cfg
            .workers
            .causal_edge
            .whitelist_qnames
            .iter()
            .filter_map(|s| {
                let (ns, name) = s.split_once(':')?;
                if ns.is_empty() || name.is_empty() {
                    tracing::warn!(
                        qname = %s,
                        "causal_edge whitelist entry is not in `namespace:name` form; skipping",
                    );
                    return None;
                }
                Some((ns.to_string(), name.to_string()))
            })
            .collect();

        Ok(Self {
            checkpoint: None,
            runtime_memory: None,
            boot_nonce: BootNonce::from_clock(),
            receipt_config: cfg.monitoring.receipts.clone(),
            memory_inspect_max_rows: cfg.retrieval.memory_inspect_max_rows,
            telemetry_switches: Arc::new(brain_telemetry::TelemetrySwitches::new(
                true,
                false,
                0,
                u32::MAX,
            )),
            channel_capacity: SHARD_CHANNEL_CAPACITY,
            event_cursor_idle: space_operations::RegistryBounds::EVENT_CURSOR_IDLE,
            blocking_drain: crate::shutdown::DEFAULT_SHARD_DRAIN_BUDGET,
            total_shards: cfg.storage.shards(),
            data_dir: cfg.storage.data_dir.clone(),
            arena_initial_capacity_slots: DEFAULT_INITIAL_CAPACITY_SLOTS,
            wal_config: wal_config_for(cfg.shard.wal_segment_size_bytes),
            dispatch_permits: bounds.dispatch_permits_per_shard,
            index_params: cfg.hnsw.index_params(),
            pending_capacity,
            maintenance_worker_configs: cfg.workers.maintenance_worker_configs(),
            boot_replay_budget: cfg.server.boot_replay_budget(),
            forget_grace: cfg.memory.forget_grace(),
            list_visit_budget: cfg.memory.list_visit_budget(),
            ivf_recall_target: cfg.memory.ivf_recall_target(),
            history_retention: cfg.memory.history_retention(),
            live_worker_intervals: None,
            auto_edge: AutoEdgeSpawnConfig {
                enabled: cfg.workers.auto_edge.enabled,
                interval_ms: cfg.workers.auto_edge.interval_ms,
                batch_size: cfg.workers.auto_edge.batch_size,
                similarity_threshold: cfg.workers.auto_edge.similarity_threshold,
                top_k: cfg.workers.auto_edge.top_k,
                ef_search: cfg.workers.auto_edge.ef_search,
                channel_capacity: cfg.workers.auto_edge.channel_capacity,
            },
            extractor: ExtractorSpawnConfig {
                interval_ms: cfg.workers.extractor.interval_ms,
                drain_per_cycle: cfg.workers.extractor.drain_per_cycle,
                channel_capacity: cfg.workers.extractor.channel_capacity,
                skip_already_extracted: cfg.workers.extractor.skip_already_extracted,
                // The process reports this resolved fan-out width, which incorporates
                // the operator setting and is bounded by the shard's request lane.
                batch_size: bounds.llm_fanout,
                retry_policy: brain_workers::workers::extractor::ExtractorRetryPolicy {
                    max_apply_attempts_per_memory: cfg
                        .workers
                        .extractor
                        .max_apply_attempts_per_memory,
                    provider_reachable_window_nanos: cfg
                        .workers
                        .extractor
                        .provider_reachable_window_ms
                        .saturating_mul(1_000_000),
                    transient: brain_metadata::tables::extractor_audit::TransientRetryBudget {
                        max_item_attributable_failures: cfg
                            .workers
                            .extractor
                            .max_item_attributable_failures,
                        max_attempts: cfg.workers.extractor.max_transient_attempts,
                    },
                    backoff: cfg.workers.extractor.retry_backoff,
                },
            },
            causal_edge: CausalEdgeSpawnConfig {
                enabled: cfg.workers.causal_edge.enabled,
                interval_ms: cfg.workers.causal_edge.interval_ms,
                batch_size: cfg.workers.causal_edge.batch_size,
                min_confidence: cfg.workers.causal_edge.min_confidence,
                whitelist_qnames: causal_whitelist,
                max_effect_memories_per_statement: cfg
                    .workers
                    .causal_edge
                    .max_effect_memories_per_statement,
                max_cause_memories_per_statement: cfg
                    .workers
                    .causal_edge
                    .max_cause_memories_per_statement,
                max_related_statements_per_entity: cfg
                    .workers
                    .causal_edge
                    .max_related_statements_per_entity,
                channel_capacity: cfg.workers.causal_edge.channel_capacity,
            },
            statement_reclaim: StatementReclaimSpawnConfig {
                enabled: cfg.workers.statement_reclaim.enabled,
                grace_seconds: cfg.workers.statement_reclaim.grace_seconds,
                period_seconds: cfg.workers.statement_reclaim.period_seconds,
            },
            frame_reclaim: cfg.workers.frame_reclaim.worker_config(),
            frame_reclaim_knobs: cfg.workers.frame_reclaim.knobs(),
            predicate_gc: PredicateGcSpawnConfig {
                enabled: cfg.workers.predicate_gc.enabled,
                grace_seconds: cfg.workers.predicate_gc.grace_seconds,
                period_seconds: cfg.workers.predicate_gc.period_seconds,
                dry_run: cfg.workers.predicate_gc.dry_run,
            },
            supersession_sweeper: SupersessionSweeperSpawnConfig {
                enabled: cfg.workers.supersession_sweeper.enabled,
                retention_seconds: cfg.workers.supersession_sweeper.retention_seconds,
                period_seconds: cfg.workers.supersession_sweeper.period_seconds,
                dry_run: cfg.workers.supersession_sweeper.dry_run,
            },
            ambiguity_resolver: AmbiguityResolverSpawnConfig {
                enabled: cfg.workers.ambiguity_resolver.enabled,
                interval_secs: cfg.workers.ambiguity_resolver.interval_secs,
            },
            confidence_sweep: ConfidenceSweepSpawnConfig {
                enabled: cfg.workers.confidence_sweep.enabled,
                interval_secs: cfg.workers.confidence_sweep.interval_secs,
            },
            llm_cache_sweep: LlmCacheSweepSpawnConfig {
                enabled: cfg.workers.llm_cache_sweep.enabled,
                interval_secs: cfg.workers.llm_cache_sweep.interval_secs,
            },
            classifier: deps.classifier,
            extractor_tuning: ExtractorTuningSpawnConfig {
                resolver_embed_threshold: cfg.extractors.resolver.embed_threshold,
            },
            index: IndexSpawnConfig {
                tantivy_commit_n: cfg.index.tantivy_commit_n,
                tantivy_commit_ms: cfg.index.tantivy_commit_ms,
            },
            dispatcher: deps.dispatcher,
            cue_cache: deps.cue_cache,
            query_embed_hedge: brain_ops::QueryEmbedHedge::from_millis(
                cfg.retrieval.query_embed_hedge_ms,
            )?,
            write_embed_hedge: brain_ops::WriteEmbedHedge::from_percent(
                cfg.shard.write_embed_hedge_percent,
            )?,
            rerank: RerankSpawnConfig {
                enabled: cfg.rerank.enabled,
            },
            llm: LlmSpawnConfig {
                model: cfg.llm.model.clone(),
                extractor_max_tokens: cfg.extractors.llm.max_tokens(),
                compose_window_tokens: cfg.extractors.llm.compose_window_tokens(),
                credentials: deps.credentials,
                egress: cfg.egress.policy(),
            },
            embedding_identity: deps.embedding_identity,
            key_sources: deps.key_sources,
            generation_custody: None,
            statement_maintainers: None,
            statement_vectors: None,
            space_link_policy: cfg.workers.space_link_policy()?,
            #[cfg(feature = "wal-crash-test-hooks")]
            wal_sync_marker: None,
        })
    }

    /// Event pages stay resumable for `idle` after each cursor is issued.
    #[must_use]
    pub fn with_event_cursor_idle(mut self, idle: std::time::Duration) -> Self {
        self.event_cursor_idle = idle;
        self
    }

    /// Subscribe the shard scheduler to the process's live worker cadences.
    #[must_use]
    pub fn with_live_worker_intervals(mut self, publisher: LiveWorkerIntervalPublisher) -> Self {
        self.live_worker_intervals = Some(publisher);
        self
    }

    fn validate_pending_capacity(
        pending_capacity: PendingCapacity,
    ) -> Result<PendingCapacity, ShardSpawnConfigError> {
        let capacity = pending_capacity.get();
        let limit = brain_ops::handlers::txn::MAX_TXN_OPS as usize;
        if capacity < limit {
            return Err(ShardSpawnConfigError::PendingCapacityBelowTxnLimit { capacity, limit });
        }
        Ok(pending_capacity)
    }

    /// Attaches the LLM configuration for the shard.
    #[must_use]
    pub fn with_llm(mut self, llm: LlmSpawnConfig) -> Self {
        self.llm = llm;
        self
    }

    /// Attaches the rerank configuration for the shard.
    #[must_use]
    pub fn with_rerank(mut self, rerank: RerankSpawnConfig) -> Self {
        self.rerank = rerank;
        self
    }

    #[cfg(test)]
    #[must_use]
    pub fn with_frame_reclaim(mut self, config: WorkerConfig, knobs: FrameReclaimKnobs) -> Self {
        self.frame_reclaim = config;
        self.frame_reclaim_knobs = knobs;
        self
    }

    #[cfg(test)]
    #[must_use]
    pub fn frame_reclaim(&self) -> &WorkerConfig {
        &self.frame_reclaim
    }

    #[cfg(test)]
    #[must_use]
    pub fn frame_reclaim_knobs(&self) -> FrameReclaimKnobs {
        self.frame_reclaim_knobs
    }

    /// Reports whether namespace key sources are attached. Without them the shard provisions no space.
    #[must_use]
    pub fn has_key_sources(&self) -> bool {
        self.key_sources.is_some()
    }

    /// Attach what supplies each namespace store's key sources.
    #[must_use]
    pub fn with_key_sources(
        mut self,
        keys: Arc<dyn brain_planner::executor::context::NamespaceKeySources>,
    ) -> Self {
        self.key_sources = Some(keys);
        self
    }

    #[must_use]
    pub fn with_generation_custody(
        mut self,
        custody: Option<Arc<keys::KeystoreKeySources>>,
    ) -> Self {
        self.generation_custody = custody;
        self
    }

    /// The grace after which reclamation removes a tombstoned memory.
    #[cfg(test)]
    #[must_use]
    pub fn with_forget_grace(mut self, grace: ForgetGrace) -> Self {
        self.forget_grace = grace;
        self
    }

    #[cfg(feature = "wal-crash-test-hooks")]
    #[must_use]
    pub fn with_wal_sync_marker(mut self, marker: PathBuf) -> Self {
        self.wal_sync_marker = Some(marker);
        self
    }

    /// Attach the in-process fixture key sources.
    ///
    /// **Test-only.** A shard with no key material provisions no space and
    /// admits no write, which is correct and is what a deployment with no
    /// `[keystore]` is — so a test that needs a write to land has to supply
    /// something rather than have the engine invent a key. This is that
    /// something, and it is weaker than production in every respect that
    /// matters: the material is held in a map, so a destruction here is not a
    /// destruction record and proves nothing, and every namespace shares one
    /// tag key, so nothing on it proves cross-namespace tag isolation.
    #[doc(hidden)]
    #[must_use]
    pub fn with_fixture_key_sources(self) -> Self {
        self.with_key_sources(Arc::new(
            brain_planner::executor::context::FixtureKeySources,
        ))
    }

    /// Attach a deterministic detector to the in-process test harness.
    #[doc(hidden)]
    #[must_use]
    pub fn with_fixture_classifier(
        mut self,
        classifier: Arc<dyn brain_extractors::ClassifierModel>,
    ) -> Self {
        self.classifier = ShardClassifier::new(Default::default(), classifier);
        self
    }

    /// Leave the extractor's durable queue undrained.
    ///
    /// **Test-only.** Every memory a write enqueues stays queued, so a test can
    /// observe extractor backlog.
    #[doc(hidden)]
    #[must_use]
    pub fn with_fixture_extractor_drain_disabled(mut self) -> Self {
        self.extractor = self.extractor.without_fixture_drain();
        self
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// Spawn-time / lifecycle errors. Returned by `spawn_shard` and the
/// handle's send/recv helpers.
#[derive(Debug, thiserror::Error)]
pub enum ShardError {
    #[error("failed to open shard receipt store: {0}")]
    ReceiptStore(#[from] brain_metadata::receipt_store::ReceiptStoreError),

    #[error("shard has shut down or is unreachable")]
    ShardDisconnected,

    #[error("shard request panicked")]
    RequestPanicked,

    #[error("custody quarantine lift failed: {0}")]
    QuarantineLift(String),

    #[error("failed to launch Glommio executor: {0}")]
    Spawn(String),

    /// A quarantined namespace's held WAL records could not be read or made durable.
    #[error("custody quarantine hold failed: {0}")]
    Quarantine(#[from] quarantine::QuarantineError),

    #[error("namespace {0} is not in the shard catalog at its quarantined address")]
    QuarantinedNamespaceMissing(String),

    #[error("failed to join shard executor thread: {0}")]
    Join(String),

    #[error("failed to initialize the shard checkpoint source: {0}")]
    CheckpointSource(#[source] brain_workers::CheckpointSourceError),

    #[error("snapshot operation failed: {0}")]
    Snapshot(String),

    #[error("backfill control failed: {0}")]
    Backfill(String),

    #[error("audit query failed: {0}")]
    AuditQuery(String),

    #[error("shard {shard_id} memory HNSW startup recovery failed: {source}")]
    MemoryIndexRecovery {
        shard_id: ShardId,
        #[source]
        source: brain_workers::RebuildError,
    },

    /// The shard's space registry could not be sized from its bounds.
    #[error("space registry startup failed: {0}")]
    SpaceRegistry(String),

    #[error("failed to open arena: {0}")]
    ArenaOpen(#[from] ArenaOpenError),

    /// The model an empty arena was bound to could not be made durable.
    /// Without it the shard cannot tell which model its vectors came
    /// from, so it refuses to start rather than accept writes it could
    /// never prove comparable.
    #[error("failed to bind the shard's embedding model: {0}")]
    EmbeddingModelBind(#[from] brain_storage::arena::ArenaBindError),

    /// The durable vector model conflicts with the model offered at boot.
    #[error("shard embedding model conflict: {0}")]
    EmbeddingModelConflict(#[from] brain_metadata::tables::shard_model::ModelBindError),

    /// The model binding must be readable and durable before serving vectors.
    #[error("shard embedding model metadata failed: {0}")]
    EmbeddingModelStore(#[from] redb::Error),

    #[error("shard {shard_id} namespace catalog activation failed: {source}")]
    NamespaceCatalogActivation {
        shard_id: ShardId,
        #[source]
        source: NamespaceStoresError,
    },

    #[error("failed to create shard directory at {path}: {source}")]
    DirCreate {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    /// The shard's `wal/` directory could not be listed. The spawn path
    /// decides whether to replay the WAL or boot fresh from this listing, and
    /// a listing we could not read is not evidence that the directory is
    /// empty — concluding "no segments" from a failed `readdir` would skip
    /// recovery over durable records. So any failure to enumerate, including
    /// one on a single entry partway through, aborts the spawn.
    #[error("failed to list WAL directory at {path}: {source}")]
    WalDirScan {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("failed to read/write shard.uuid at {path}: {source}")]
    UuidFile {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("WAL recovery failed: {0}")]
    Recovery(#[from] RecoveryError),

    #[error("space repair journal: {0}")]
    SpaceRepairJournal(#[from] brain_metadata::SpaceRepairJournalError),

    #[error("pending space repair requires WAL through {required}, found through {found}")]
    SpaceRepairPrefix { required: u64, found: u64 },

    #[error("WAL init failed: {0}")]
    WalInit(#[from] WalError),

    #[error("metadata open failed: {0}")]
    MetadataOpen(#[from] brain_metadata::MetadataDbError),

    #[error("LLM cache open failed: {0}")]
    LlmCache(#[from] brain_metadata::LlmCacheError),

    /// Lexical retrieval is a core capability — a shard that can't
    /// open its tantivy indexes can't serve recalls correctly, so we
    /// refuse to spawn rather than degrade silently.
    #[error("tantivy init failed: {source}")]
    TantivyInitFailed {
        #[source]
        source: brain_index::LexicalOpenError,
    },

    /// Snapshot-restore + rebuild on tantivy open failed. Same
    /// rationale as `TantivyInitFailed` — the spawn must abort so
    /// the operator sees the problem.
    #[error("tantivy recovery failed: {source}")]
    TantivyRecoveryFailed {
        #[source]
        source: crate::shard::tantivy_recovery::RecoveryError,
    },

    /// The operator enabled rerank but the
    /// cross-encoder model failed to load. We refuse to spawn rather
    /// than silently degrade — an opt-in rerank request against a
    /// silently-degraded shard would produce wrong results.
    #[error("cross-encoder init failed: {0}")]
    CrossEncoderInitFailed(String),

    /// An enabled extractor tier failed to initialise at shard spawn.
    /// Disabled-by-config tiers never raise this; only tiers the
    /// operator explicitly opted into.
    #[error("extractor tier \"{tier}\" init failed: {source}")]
    ExtractorInitFailed {
        tier: &'static str,
        #[source]
        source: Box<dyn std::error::Error + Send + Sync>,
    },
}

impl ShardError {
    fn dir_create(path: PathBuf, source: std::io::Error) -> Self {
        Self::DirCreate { path, source }
    }
    fn wal_dir_scan(path: PathBuf, source: std::io::Error) -> Self {
        Self::WalDirScan { path, source }
    }
    fn uuid_file(path: PathBuf, source: std::io::Error) -> Self {
        Self::UuidFile { path, source }
    }
}

/// In-shard, op-time errors. Sent back through `reply_tx` for per-request
/// failures (vs. `ShardError` which is spawn-time). Future variants:
/// `MetadataConflict`, ...
#[derive(Debug, thiserror::Error)]
pub enum ShardOpError {
    #[error("arena allocation failed: {0}")]
    ArenaFull(#[from] AllocError),
    #[error("WAL append failed: {0}")]
    Wal(#[from] WalError),
}

// ---------------------------------------------------------------------------
// Public handle types
// ---------------------------------------------------------------------------

/// An event or a count of events missed by the shard's live feed.
#[derive(Clone, Debug)]
#[expect(
    clippy::large_enum_variant,
    reason = "The shard feed stores events inline"
)]
pub enum ShardFeedItem {
    Event(EventEnvelope),
    Missed(u64),
}

/// Cloneable, `Send + Sync` handle the connection layer (Tokio) holds.
/// Each clone holds a `flume::Sender`. When every clone drops, the
/// shard's request channel closes and the executor's main loop exits.
/// The thread itself is awaited through [`ShardJoiner::join`].
#[derive(Clone)]
pub struct ShardHandle {
    /// Shared resolver for the namespace registry and tenant row stores.
    namespace_stores: Option<brain_planner::executor::context::NamespaceStores>,
    /// Memories queued for derivation in this shard's space generations.
    derivation_backlog: space_operations::SpaceDerivationBacklog,
    hype_cleanup: Arc<brain_ops::handlers::HypeCleanup>,
    shard_id: ShardId,
    tx: Sender<ShardRequest>,
    #[cfg(feature = "telemetry")]
    span_ready: Receiver<std::time::Instant>,
    dispatch_permits: Receiver<()>,
    /// Events and missed-event counts for the connection layer's shard bridge.
    events: Receiver<ShardFeedItem>,
    /// Absolute path to this shard's WAL directory. Surfaced so the
    /// connection layer's subscribe-replay path (`run_subscription_task`'s
    /// replay prologue) can open a [`brain_storage::wal::reader::WalReader`]
    /// without round-tripping through the executor for every read.
    wal_dir: std::path::PathBuf,
    /// Shard UUID — required to validate WAL segment headers during
    /// subscribe-replay. Same value that's stamped in every WAL
    /// segment + arena slot.
    shard_uuid: [u8; 16],
    /// AutoEdgeWorker metrics shared with the writer for
    /// this shard. `None` when the worker is disabled in spawn
    /// config. The `/metrics` exposition reads this directly (no
    /// channel hop — the atomics are `Send + Sync` and the handle
    /// itself is shared by `Arc`).
    auto_edge_metrics: Option<Arc<brain_ops::AutoEdgeMetrics>>,
    /// ExtractorWorker metrics. Same shape as [`Self::auto_edge_metrics`].
    extractor_metrics: Option<Arc<brain_ops::ExtractorMetrics>>,
    /// CausalEdgeWorker metrics. Same shape.
    causal_edge_metrics: Option<Arc<brain_ops::CausalEdgeMetrics>>,
    /// Space consolidation failure counters. Wired on every shard; they stay
    /// at zero on a shard that runs no consolidation worker.
    space_consolidation_metrics:
        Arc<brain_workers::workers::space_consolidation::ConsolidationMetrics>,
    /// LLM cache sweeper metrics. Wired on every spawned shard. The sweeper
    /// itself is registered only when the shard opened an LLM cache and the
    /// worker is enabled, so a family standing at zero is a sweeper that is
    /// not running. `None` only on a test-constructed handle, which has no
    /// worker behind it.
    llm_cache_sweep_metrics: Option<Arc<brain_ops::LlmCacheSweepMetrics>>,
    /// ConfidenceSweepWorker metrics. Wired on every spawned shard. The worker
    /// is registered unless `[workers.confidence_sweep] enabled = false`, so a
    /// family standing at zero is a sweep that found no drift or an operator
    /// who opted out. `/metrics` exposition reads this directly.
    confidence_sweep_metrics: Arc<brain_ops::ConfidenceSweepMetrics>,
    /// Read-path per-retriever metrics. Always wired — recall runs on
    /// every shard. Shared by `Arc` with the shard's `OpsContext`, which
    /// records into it after each `execute`; `/metrics` reads it here.
    retriever_metrics: Arc<brain_ops::RetrieverMetrics>,
    /// End-to-end RECALL (query) metrics. Same shared-by-`Arc` shape as
    /// [`Self::retriever_metrics`].
    query_metrics: Arc<brain_ops::QueryMetrics>,
    /// Write-path metrics: per-phase submit counters and the ack
    /// path's per-stage latency histograms. Always wired — every shard
    /// serves writes. Shared by `Arc` with the shard's
    /// `RealWriterHandle`, which records into it on every submit;
    /// `/metrics` reads it here.
    writer_metrics: Arc<brain_ops::WriterMetrics>,
    /// The process's cue cache, the same one every shard holds. `/metrics`
    /// reads its counts here.
    cue_cache: Arc<brain_embed::CueCache>,
}

impl crate::erasure_access::ShardNamespaceStores for ShardHandle {
    fn namespace_stores(&self) -> Option<&brain_planner::executor::context::NamespaceStores> {
        self.namespace_stores.as_ref()
    }
}

impl ShardHandle {
    /// Test-only constructor: builds a `ShardHandle` around a caller-owned
    /// request channel so tests can observe the `ShardRequest`s the
    /// connection layer sends (e.g. the disconnect-time orphan-txn sweep)
    /// without spawning a real Glommio executor. The caller drains `tx`'s
    /// receiver to count / reply to requests.
    #[cfg(test)]
    fn new_for_test(shard_id: ShardId, tx: Sender<ShardRequest>) -> Self {
        let (_events_tx, events_rx) = flume::bounded::<ShardFeedItem>(1);
        Self {
            namespace_stores: None,
            derivation_backlog: space_operations::SpaceDerivationBacklog::default(),
            hype_cleanup: Arc::default(),
            shard_id,
            tx,
            dispatch_permits: flume::bounded(0).1,
            #[cfg(feature = "telemetry")]
            span_ready: flume::bounded(1).1,
            events: events_rx,
            wal_dir: std::path::PathBuf::new(),
            shard_uuid: [0u8; 16],
            auto_edge_metrics: None,
            extractor_metrics: None,
            causal_edge_metrics: None,
            space_consolidation_metrics: Arc::default(),
            llm_cache_sweep_metrics: None,
            confidence_sweep_metrics: Arc::new(brain_ops::ConfidenceSweepMetrics::new()),
            retriever_metrics: Arc::new(brain_ops::RetrieverMetrics::new()),
            query_metrics: Arc::new(brain_ops::QueryMetrics::new()),
            writer_metrics: Arc::new(brain_ops::WriterMetrics::new()),
            cue_cache: Arc::new(brain_embed::CueCache::disabled()),
        }
    }

    #[must_use]
    pub fn shard_id(&self) -> ShardId {
        self.shard_id
    }

    #[must_use]
    pub fn hype_cleanup(&self) -> &brain_ops::handlers::HypeCleanup {
        &self.hype_cleanup
    }

    /// Whether this shard's executor loop is still draining requests.
    ///
    /// The request channel's receiver lives on the shard executor; if
    /// that thread exits (panic, leaked drain on a hung shutdown), the
    /// flume `Sender` reports `is_disconnected()` and no further request
    /// can ever be served. The readiness probe (`GET /readyz`) flips the
    /// node to `503` when any shard fails this check so a load balancer
    /// drains it instead of routing to a dead shard.
    #[must_use]
    pub fn is_alive(&self) -> bool {
        !self.tx.is_disconnected()
    }

    /// Number of shard requests queued on this shard's request
    /// channel but not yet drained by the executor loop — the
    /// dispatch-queue depth.
    ///
    /// Because the shard is single-writer (the executor drains the
    /// channel serially), this is the count of requests waiting their
    /// turn. It reads the flume channel length directly, without a
    /// round-trip through the executor, so it is safe to call from the
    /// admin (Tokio) side and cheap enough for a per-scrape gauge.
    #[must_use]
    pub fn queue_depth(&self) -> usize {
        self.tx.len()
    }

    /// Number of admitted detached dispatches holding a permit.
    #[must_use]
    pub fn active_tasks(&self) -> usize {
        self.dispatch_permits
            .capacity()
            .expect("dispatch permit channel is bounded")
            - self.dispatch_permits.len()
    }

    /// Read-only handle to the AutoEdgeWorker metric
    /// state for this shard. `None` when the worker was disabled in
    /// spawn config (no-schema deployments / tests).
    #[must_use]
    pub fn auto_edge_metrics(&self) -> Option<Arc<brain_ops::AutoEdgeMetrics>> {
        self.auto_edge_metrics.clone()
    }

    /// Read-only handle to the ExtractorWorker metric
    /// state for this shard.
    #[must_use]
    pub fn extractor_metrics(&self) -> Option<Arc<brain_ops::ExtractorMetrics>> {
        self.extractor_metrics.clone()
    }

    /// Read-only handle to the CausalEdgeWorker metric
    /// state for this shard.
    #[must_use]
    pub fn causal_edge_metrics(&self) -> Option<Arc<brain_ops::CausalEdgeMetrics>> {
        self.causal_edge_metrics.clone()
    }

    /// The space consolidation worker's failure counters for this shard.
    #[must_use]
    pub fn space_consolidation_metrics(
        &self,
    ) -> &brain_workers::workers::space_consolidation::ConsolidationMetrics {
        &self.space_consolidation_metrics
    }

    /// Read-only handle to the LLM cache sweeper's metric state.
    /// `/metrics` exposition reads this directly. `None` only on a
    /// test-constructed handle; every spawned shard wires it.
    #[must_use]
    pub fn llm_cache_sweep_metrics(&self) -> Option<Arc<brain_ops::LlmCacheSweepMetrics>> {
        self.llm_cache_sweep_metrics.clone()
    }

    /// The process's cue cache, shared by every shard.
    #[must_use]
    pub fn cue_cache(&self) -> &brain_embed::CueCache {
        &self.cue_cache
    }

    /// Read-only handle to the ConfidenceSweepWorker's metric state. Wired on
    /// every shard; the worker behind it is registered unless the operator
    /// disabled it. `/metrics` exposition reads this directly.
    #[must_use]
    pub fn confidence_sweep_metrics(&self) -> Arc<brain_ops::ConfidenceSweepMetrics> {
        self.confidence_sweep_metrics.clone()
    }

    /// Read-only handle to the read-path per-retriever metric state.
    /// Always wired — recall runs on every shard. `/metrics` exposition
    /// reads this directly.
    #[must_use]
    pub fn retriever_metrics(&self) -> Arc<brain_ops::RetrieverMetrics> {
        self.retriever_metrics.clone()
    }

    /// Read-only handle to the end-to-end RECALL (query) metric state.
    /// Always wired. `/metrics` exposition reads this directly.
    #[must_use]
    pub fn query_metrics(&self) -> Arc<brain_ops::QueryMetrics> {
        self.query_metrics.clone()
    }

    /// Read-only handle to the write-path metric state — per-phase
    /// submit counters plus the ack path's per-stage latency
    /// histograms. Always wired. `/metrics` exposition reads this
    /// directly.
    #[must_use]
    pub fn writer_metrics(&self) -> Arc<brain_ops::WriterMetrics> {
        self.writer_metrics.clone()
    }

    /// Share the shard feed queue with the connection layer's broadcast bridge.
    #[must_use]
    pub fn events(&self) -> Receiver<ShardFeedItem> {
        self.events.clone()
    }

    /// Absolute path to this shard's WAL directory. The connection
    /// layer's subscribe-replay opens a [`brain_storage::wal::reader::WalReader`]
    /// from this path to project records into events.
    #[must_use]
    pub fn wal_dir(&self) -> std::path::PathBuf {
        self.wal_dir.clone()
    }

    /// Shard UUID — used by the WAL reader to validate segment headers.
    #[must_use]
    pub fn shard_uuid(&self) -> [u8; 16] {
        self.shard_uuid
    }

    /// Round-trip Ping. Returns once the shard has replied.
    pub async fn ping(&self) -> Result<(), ShardError> {
        let (reply_tx, reply_rx) = flume::bounded::<()>(1);
        self.tx
            .send_async(ShardRequest::Ping { reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        Ok(())
    }

    pub async fn subscription_read<T: Send + 'static>(
        &self,
        caller: brain_ops::RequestCaller,
        read: impl FnOnce(SlotRead) -> Result<T, brain_ops::OpError> + Send + 'static,
    ) -> Result<T, brain_ops::OpError> {
        let unavailable = || brain_ops::OpError::NamespaceStorageUnavailable {
            detail: "subscription owner is disconnected".into(),
        };
        let (reply_tx, reply_rx) = oneshot::channel();
        let job: SubscriptionReadJob = Box::new(move |spaces| {
            let distrusting = Arc::clone(&spaces);
            let space = caller.space_id;
            let work = async move {
                let admitted = spaces.subscription_read(&caller).await?;
                brain_ops::dispatch::blocking_storage(move || read(admitted)).await
            };
            Box::pin(dispatch_reply(
                reply_tx,
                true,
                "SUBSCRIBE",
                contain_space_request("SUBSCRIBE", work, move || {
                    distrusting.distrust_after_panic(space)
                }),
            ))
        });
        self.tx
            .send_async(ShardRequest::SubscriptionRead(job))
            .await
            .map_err(|_| unavailable())?;
        reply_rx.await.map_err(|_| unavailable())?
    }

    /// Ask the shard's allocator for a fresh slot. Returns the slot
    /// index and its commit metadata.
    pub async fn alloc_slot(&self) -> Result<(u64, SlotVersion), AllocSlotError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::AllocSlot { reply_tx })
            .await
            .map_err(|_| AllocSlotError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| AllocSlotError::ShardDisconnected)?
            .map_err(AllocSlotError::Op)
    }

    /// Append a pre-built `WalRecord` to the shard's WAL. Returns the
    /// record's durable LSN once the kernel has acknowledged the fsync.
    pub async fn append_wal_record(&self, record: WalRecord) -> Result<u64, AppendWalError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::AppendWalRecord { record, reply_tx })
            .await
            .map_err(|_| AppendWalError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| AppendWalError::ShardDisconnected)?
            .map_err(AppendWalError::Op)
    }

    /// Snapshot every per-worker metric record. Returns
    /// `(name, kind, snapshot)` tuples in HashMap iteration order
    /// (not registration order). The admin `/metrics` endpoint reads
    /// this once per scrape.
    pub async fn scheduler_snapshot(
        &self,
    ) -> Result<Vec<(&'static str, WorkerKind, MetricsSnapshot)>, ShardError> {
        let stores = self.namespace_stores.clone();
        let spaces = self.derivation_backlog.clone();
        self.scheduler_snapshot_with_read(Box::new(move || {
            stores
                .as_ref()
                .map(extraction_pending_work)
                .unwrap_or(0)
                .saturating_add(spaces.depth())
        }))
        .await
    }

    /// Registered worker names without metric collection or status admission.
    pub async fn registered_worker_names(&self) -> Result<Vec<&'static str>, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::RegisteredWorkerNames { reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)
    }

    /// Attach a CPU profiler to this shard's executor thread.
    pub async fn open_cpu_profile(&self) -> Result<PendingCpuProfile, CpuProfileError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .try_send(ShardRequest::OpenCpuProfile { reply_tx })
            .map_err(|_| CpuProfileError::ShardUnavailable)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| CpuProfileError::ShardUnavailable)?
    }

    async fn scheduler_snapshot_with_read(
        &self,
        pending_work: worker_status::PendingRead,
    ) -> Result<Vec<(&'static str, WorkerKind, MetricsSnapshot)>, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::SchedulerSnapshot {
                pending_work,
                reply_tx,
            })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
    }

    /// Trigger a synchronous snapshot of this shard. Returns the
    /// snapshot's id on success.
    pub async fn take_snapshot(&self) -> Result<u64, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::TakeSnapshot { reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
            .map_err(ShardError::Snapshot)
    }

    /// List the snapshots persisted for this shard.
    pub async fn list_snapshots(&self) -> Result<Vec<SnapshotInfo>, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::ListSnapshots { reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
            .map_err(ShardError::Snapshot)
    }

    /// Delete a single snapshot by id.
    pub async fn delete_snapshot(&self, id: u64) -> Result<(), ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::DeleteSnapshot { id, reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
            .map_err(ShardError::Snapshot)
    }

    /// Snapshot the HNSW index counts for this shard. Used by the
    /// admin `/metrics` exposition path. Cheap; reads
    /// two atomics inside the shard executor.
    pub async fn hnsw_snapshot(&self) -> Result<HnswCounts, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::HnswSnapshot { reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)
    }

    #[cfg(feature = "telemetry")]
    pub async fn wait_for_spans(&self) -> Result<std::time::Instant, ShardError> {
        self.span_ready
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)
    }

    /// Sample this shard's on-disk storage footprint for the admin
    /// `/metrics` exposition. The shard handler stats the WAL
    /// directory and `metadata.redb`, and reads the arena
    #[cfg(feature = "telemetry")]
    pub async fn drain_spans(
        &self,
        buffer: Vec<brain_telemetry::SpanRecord>,
    ) -> Result<Vec<brain_telemetry::SpanRecord>, ShardError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send_async(ShardRequest::DrainSpans { buffer, reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx.await.map_err(|_| ShardError::ShardDisconnected)
    }

    pub async fn telemetry_snapshot(
        &self,
        buffer: brain_telemetry::RecorderSnapshot,
    ) -> Result<TelemetrySnapshot, ShardError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send_async(ShardRequest::TelemetrySnapshot { buffer, reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx.await.map_err(|_| ShardError::ShardDisconnected)
    }

    /// capacity / allocator occupancy in-process.
    pub async fn storage_stats(&self) -> Result<StorageStatsSnapshot, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::StorageStats { reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)
    }

    /// Sample this shard's space registry for the admin `/metrics`
    /// exposition: slots by state, counters and lane timings, with no
    /// per-space label.
    pub async fn space_registry_sample(&self) -> Result<RegistrySample, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::SpaceRegistrySample { reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)
    }

    /// Measure this shard's derivation backlog — the durable extraction
    /// queue, not the extractor's wakeup channel. Sampled on the call
    /// that asks for it, inside the shard executor where the metadata
    /// read txn lives; nothing on the write path pays for it.
    ///
    /// `Ok(None)` means the backlog is unknown. A successful measurement
    /// includes catalog coverage and can report a known empty shard.
    pub async fn extraction_backlog(
        &self,
    ) -> Result<Option<ExtractionBacklogSnapshot>, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::ExtractionBacklog { reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
    }

    /// Snapshot this shard's predicate review queue: `(qname, count)`
    /// pairs, descending by count. These are predicates the extractor
    /// coined because no schema declared them — the statements are
    /// committed and queryable (Brain's vocabulary is open), so this is a
    /// promotion shortlist, not an error log.
    pub async fn predicate_review(&self) -> Result<Vec<(String, u64)>, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::PredicateReview { reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
    }

    /// Pause / resume / run-now a named background worker on
    /// this shard. Returns `Ok(true)` iff the worker exists,
    /// `Ok(false)` if there's no such worker (caller should reply
    /// `404 unknown worker`).
    pub async fn worker_control(
        &self,
        name: String,
        action: WorkerAction,
    ) -> Result<bool, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::WorkerControl {
                name,
                action,
                reply_tx,
            })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)
    }

    /// Requeue memories of `(namespace, space)` for derivation on this
    /// shard. Backs the admin `POST /v1/extract/backfill` route, which fans
    /// out to every shard; a shard that does not hold the space reports
    /// [`space_operations::SpaceRequeueOutcome::NotFound`].
    pub async fn extract_backfill(
        &self,
        namespace: String,
        space: brain_core::SpaceId,
        selector: brain_protocol::BackfillSelector,
    ) -> Result<space_operations::SpaceRequeueOutcome, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::ExtractBackfill {
                namespace,
                space,
                selector,
                reply_tx,
            })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
            .map_err(ShardError::Snapshot)
    }

    /// Erase `subject` from the generation of `(namespace, space)` on this
    /// shard, behind every write the space's lane already holds. A space this
    /// shard does not hold answers [`SpaceSubjectEraseOutcome::NotFound`]; a
    /// legal hold covering the subject in the space is refused with
    /// `Conflict` and nothing changed.
    pub async fn erase_space_subject(
        &self,
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
        subject: brain_core::SubjectId,
        request_id: brain_core::RequestId,
    ) -> Result<SpaceSubjectEraseOutcome, DispatchError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send_async(ShardRequest::EraseSpaceSubject {
                namespace,
                space,
                subject,
                request_id,
                reply_tx,
            })
            .await
            .map_err(|_| DispatchError::ShardDisconnected)?;
        reply_rx
            .await
            .map_err(|_| DispatchError::ShardDisconnected)?
            .map_err(DispatchError::Op)
    }

    /// Restore a soft-forgotten memory of `(namespace, space)` on this shard.
    /// Backs the admin `POST /v1/memories/{id}/restore` route, which fans out
    /// to every shard; a shard that does not hold it reports
    /// [`brain_ops::AdminRestoreOutcome::NotFound`].
    pub async fn restore_memory(
        &self,
        namespace: String,
        space: brain_core::SpaceId,
        memory_id: brain_core::MemoryId,
    ) -> Result<brain_ops::AdminRestoreOutcome, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::RestoreMemory {
                namespace,
                space,
                memory_id,
                reply_tx,
            })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
            .map_err(ShardError::Snapshot)
    }

    /// Submit a resumable backfill run to this shard's `BackfillWorker`
    /// and return its id. Backs the admin `POST /v1/backfill` route.
    /// Errors if the worker isn't provisioned on this shard.
    pub async fn backfill_submit(
        &self,
        request: BackfillRequest,
    ) -> Result<BackfillId, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::BackfillSubmit { request, reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
            .map_err(ShardError::Backfill)
    }

    /// Flag this shard's in-flight resumable backfill run matching `id`
    /// for cancellation. Backs the admin `DELETE /v1/backfill/<id>`
    /// route. Returns `true` iff a matching run was flagged.
    pub async fn backfill_cancel(&self, id: BackfillId) -> Result<bool, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::BackfillCancel { id, reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
            .map_err(ShardError::Backfill)
    }

    /// Snapshot this shard's most-recent resumable backfill progress.
    /// Backs the admin `GET /v1/backfill` route.
    pub async fn backfill_progress(&self) -> Result<BackfillProgress, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::BackfillProgressSnapshot { reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
            .map_err(ShardError::Backfill)
    }

    /// Trigger an immediate full HNSW rebuild. Returns the new
    /// entry count + elapsed time.
    pub async fn rebuild_hnsw(&self) -> Result<RebuildReport, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::RebuildHnsw { reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
            .map_err(ShardError::Snapshot)
    }

    /// Rebuild a chosen derived index from authoritative redb state.
    /// Backs the admin `POST /v1/rebuild?index=<target>` route. For
    /// `RebuildTarget::All` the returned report aggregates the per-target
    /// entry counts (sum) and total elapsed time.
    pub async fn rebuild_index(
        &self,
        target: rebuild::RebuildTarget,
    ) -> Result<RebuildReport, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::RebuildIndex { target, reply_tx })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
            .map_err(ShardError::Snapshot)
    }

    /// Lift a namespace's quarantine. This blocks and must run on the blocking pool.
    pub fn lift_quarantine(
        &self,
        namespace: brain_storage::NamespaceUuid,
    ) -> Result<quarantine::LiftOutcome, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send(ShardRequest::LiftQuarantine {
                namespace,
                reply_tx,
            })
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx.recv().map_err(|_| ShardError::ShardDisconnected)?
    }

    /// Rotate the root key of the generation `(namespace, space)` names on
    /// this shard, behind every write the space's lane already holds: the
    /// next root generation is staged, its record is logged and synced
    /// through this shard's WAL, and the generation's name tags are re-keyed
    /// at that position before the generation activates. Every other space
    /// keeps its key.
    ///
    /// # Errors
    /// The lane's refusal or fault — space write backpressure when the lane
    /// cannot reach the rotation before `deadline` — and
    /// [`DispatchError::ShardDisconnected`] when the shard is gone.
    pub async fn rotate_space_key(
        &self,
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
        deadline: std::time::Instant,
    ) -> Result<space_operations::KeyRotation, DispatchError> {
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send_async(ShardRequest::RotateSpaceKey {
                namespace,
                space,
                deadline,
                reply_tx,
            })
            .await
            .map_err(|_| DispatchError::ShardDisconnected)?;
        reply_rx
            .await
            .map_err(|_| DispatchError::ShardDisconnected)?
            .map_err(DispatchError::Op)
    }

    /// Send a native request and its authenticated effective caller to the shard.
    pub async fn dispatch_op(
        &self,
        req: RequestBody,
        caller: brain_ops::RequestCaller,
        parent_span: tracing::Span,
    ) -> Result<brain_ops::DispatchOutcome, DispatchError> {
        self.dispatch_operation(
            req,
            caller,
            parent_span,
            brain_protocol::envelope::RequestEnvelope::default(),
            brain_telemetry::StageClock::start(),
            None,
        )
        .await?
        .result
    }

    pub async fn dispatch_operation(
        &self,
        req: RequestBody,
        caller: brain_ops::RequestCaller,
        parent_span: tracing::Span,
        metadata: brain_protocol::envelope::RequestEnvelope,
        clock: brain_telemetry::StageClock,
        credential: Option<RecallCredential>,
    ) -> Result<ShardReply, DispatchError> {
        let deadline = brain_core::deadline::RequestDeadline::resolve(
            std::time::Instant::now(),
            metadata.client_timeout(),
            brain_core::deadline::service(),
        );
        let (reply_tx, reply_rx) = oneshot::channel();
        self.tx
            .send_async(ShardRequest::DispatchOp(Box::new(DispatchWork {
                credential,
                req,
                caller,
                deadline,
                reply_tx,
                parent_span,
                metadata,
                clock,
            })))
            .await
            .map_err(|_| DispatchError::ShardDisconnected)?;
        reply_rx.await.map_err(|_| DispatchError::ShardDisconnected)
    }

    /// Auto-abort every Active txn this shard holds for the given
    /// wire session. The connection layer invokes this on every shard
    /// in the topology when a TCP/TLS connection drops before the
    /// client committed: on TXN_ABORT or connection drop before commit,
    /// none of the operations take effect. The
    /// shard does the work synchronously inside its Glommio executor;
    /// the reply carries the number of entries swept so the
    /// connection-layer logger can summarise.
    ///
    /// Returns `Ok(0)` when no txns belonged to that session (the
    /// common case — most connections don't open a txn).
    pub async fn abort_orphaned_for_connection(
        &self,
        connection_id: [u8; 16],
    ) -> Result<usize, DispatchError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::AbortOrphanedTxns {
                connection_id,
                reply_tx,
            })
            .await
            .map_err(|_| DispatchError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| DispatchError::ShardDisconnected)
    }

    /// Read one page of the historical audit tables. Backs the admin
    /// `GET /v1/audit` + `/v1/audit/export` routes. `limit` bounds the
    /// page; `cursor` resumes strictly after a prior page's last row.
    /// The returned `AuditPage::next` is `Some` when more rows remain.
    pub async fn audit_query(
        &self,
        selector: AuditSelector,
        limit: usize,
        cursor: Option<AuditCursor>,
    ) -> Result<AuditPage, ShardError> {
        let (reply_tx, reply_rx) = flume::bounded(1);
        self.tx
            .send_async(ShardRequest::AuditQuery {
                selector,
                limit,
                cursor,
                reply_tx,
            })
            .await
            .map_err(|_| ShardError::ShardDisconnected)?;
        reply_rx
            .recv_async()
            .await
            .map_err(|_| ShardError::ShardDisconnected)?
    }
}

/// Caller-facing error for [`ShardHandle::alloc_slot`]. Either the shard
/// is gone (lifecycle) or the allocator declined the request (op-time).
#[derive(Debug, thiserror::Error)]
pub enum AllocSlotError {
    #[error("shard has shut down or is unreachable")]
    ShardDisconnected,
    #[error(transparent)]
    Op(#[from] ShardOpError),
}

/// Caller-facing error for [`ShardHandle::append_wal_record`].
#[derive(Debug, thiserror::Error)]
pub enum AppendWalError {
    #[error("shard has shut down or is unreachable")]
    ShardDisconnected,
    #[error(transparent)]
    Op(#[from] ShardOpError),
}

#[derive(Clone, Default)]
struct AdminReplay {
    required: bool,
    matched: Arc<std::sync::atomic::AtomicBool>,
}

impl AdminReplay {
    fn new(required: bool) -> Self {
        Self {
            required,
            ..Self::default()
        }
    }

    fn required(&self) -> bool {
        self.required
    }

    fn mark(&self) {
        self.matched
            .store(true, std::sync::atomic::Ordering::Relaxed);
    }

    fn matched(&self) -> bool {
        self.matched.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// Caller-facing error for [`ShardHandle::dispatch_op`]. Either the
/// shard's request channel is closed (lifecycle) or `brain_ops::dispatch`
/// returned a structured `OpError` (op-time).
pub struct ShardReply {
    pub server_request_id: brain_protocol::envelope::ServerRequestId,
    pub result: Result<brain_ops::DispatchOutcome, DispatchError>,
    pub receipt: brain_protocol::receipt::Receipt,
    pub trace_id: Option<[u8; 16]>,
}

#[derive(Debug, thiserror::Error)]
pub enum DispatchError {
    #[error("shard has shut down or is unreachable")]
    ShardDisconnected,
    #[error(transparent)]
    Op(#[from] OpError),
}

/// One-shot ownership of the shard's OS thread. Returned alongside
/// [`ShardHandle`] from [`spawn_shard`]. Call [`ShardJoiner::join`] *after*
/// every `ShardHandle` clone has been dropped to wait for the executor
/// thread to exit cleanly. Forgetting to call `join()` leaks the thread.
pub struct ShardJoiner {
    shard_id: ShardId,
    handle: Option<ExecutorJoinHandle<()>>,
}

impl ShardJoiner {
    /// The shard this joiner belongs to. Used by
    /// `graceful_shutdown_shards` for per-shard timeout logging.
    #[must_use]
    pub fn shard_id(&self) -> ShardId {
        self.shard_id
    }

    /// Block the current thread until the shard's executor exits.
    pub fn join(mut self) -> Result<(), ShardError> {
        let Some(h) = self.handle.take() else {
            return Ok(());
        };
        h.join().map_err(|e| ShardError::Join(e.to_string()))
    }
}

impl Drop for ShardJoiner {
    fn drop(&mut self) {
        if self.handle.is_some() {
            warn!(
                shard_id = self.shard_id,
                "ShardJoiner dropped without calling join(); thread will leak"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Per-shard owned state
// ---------------------------------------------------------------------------

mod operation_receipts;
mod request_identity;
pub use request_identity::BootNonce;

#[cfg(feature = "telemetry")]
struct ShardSpans {
    ring: brain_telemetry::SpanRing,
    ready: Sender<std::time::Instant>,
    drain_cycles: u64,
}

#[cfg(feature = "telemetry")]
impl ShardSpans {
    fn new(ready: Sender<std::time::Instant>) -> Self {
        Self {
            ring: brain_telemetry::SpanRing::with_capacity(1024),
            ready,
            drain_cycles: 0,
        }
    }

    fn signal(&self) {
        match self.ready.try_send(std::time::Instant::now()) {
            Ok(()) | Err(flume::TrySendError::Full(_)) => {}
            Err(flume::TrySendError::Disconnected(_)) => {
                debug!("trace drain receiver closed");
            }
        }
    }

    fn push(&mut self, span: brain_telemetry::SpanRecord) {
        let was_empty = self.ring.is_empty();
        self.ring.push(span);
        if was_empty && !self.ring.is_empty() {
            self.signal();
        }
    }

    fn drain_into(&mut self, buffer: &mut Vec<brain_telemetry::SpanRecord>) {
        self.drain_cycles = self.drain_cycles.saturating_add(1);
        self.ring.drain_into(buffer);
        if !self.ring.is_empty() {
            self.signal();
        }
    }

    fn counters(&self) -> (u64, u64, u64) {
        (self.ring.sampled(), self.ring.dropped(), self.drain_cycles)
    }
}

#[derive(Clone)]
struct QuarantineLift {
    quarantine: Arc<quarantine::Quarantine>,
    custody: Option<Arc<keys::KeystoreKeySources>>,
    shard_uuid: [u8; 16],
    resident: NonZeroUsize,
}

/// Crash-test pause point inside a quarantine lift: a request file in the namespace
/// root holds the lift after its memory-index publish and before the quarantine
/// lifts, until a resume file appears. A saturation request file makes the lift
/// hold every other namespace's store across its first derived-index attempt
/// or across all attempts when the request contains `all-attempts`.
#[cfg(feature = "wal-crash-test-hooks")]
pub mod lift_pause {
    use std::time::Duration;

    pub const REQUEST: &str = "lift-pause-request";
    pub const PAUSED: &str = "lift-paused";
    pub const RESUME: &str = "lift-resume";

    pub const SATURATE_REQUEST: &str = "lift-saturate-request";
    pub const SATURATED: &str = "lift-saturated";

    pub struct Saturation {
        held: Vec<brain_planner::SharedMetadataDb>,
        all_attempts: bool,
    }

    /// Holds a live store handle for every other catalogued namespace, waiting
    /// while admission is saturated by transient handles, so the next sweep that
    /// needs another store is refused for capacity. Panics when a store cannot be pinned.
    pub fn saturate_if_requested(
        root: &std::path::Path,
        stores: &brain_planner::executor::context::NamespaceStores,
        lifting: brain_core::NamespaceId,
    ) -> Option<Saturation> {
        use brain_metadata::{db::StoreAdmission, MetadataDbError};

        let request = root.join(SATURATE_REQUEST);
        let all_attempts = match std::fs::read(&request) {
            Ok(content) if content.is_empty() => false,
            Ok(content) if content == b"all-attempts" => true,
            Ok(_) => panic!("invalid quarantine lift saturation request"),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return None,
            Err(error) => panic!("read quarantine lift saturation request: {error}"),
        };
        std::fs::remove_file(&request).expect("consume quarantine lift saturation request");
        let mut held = Vec::new();
        'namespaces: for id in stores
            .catalog()
            .snapshot()
            .keys()
            .copied()
            .filter(|&id| id != lifting)
        {
            for attempt in 1..=300 {
                match stores.get(id) {
                    Ok(store) => {
                        held.push(store);
                        continue 'namespaces;
                    }
                    Err(MetadataDbError::Admission(StoreAdmission::Saturated { .. })) => {
                        if attempt < 300 {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                    }
                    Err(error) => {
                        panic!(
                            "quarantine lift saturation could not pin namespace {}'s store: {error}",
                            id.raw()
                        );
                    }
                }
            }
            panic!(
                "quarantine lift saturation could not pin namespace {}'s store: every slot stayed held by live handles",
                id.raw()
            );
        }
        Some(Saturation { held, all_attempts })
    }

    impl Saturation {
        /// Releases the pinned stores after the requested failure and records its reason.
        pub fn record_failure(
            &mut self,
            root: &std::path::Path,
            refusal: &str,
            final_attempt: bool,
        ) {
            if self.held.is_empty() || (self.all_attempts && !final_attempt) {
                return;
            }
            self.held.clear();
            std::fs::write(root.join(SATURATED), refusal)
                .expect("record quarantine lift saturation");
        }
    }

    pub async fn pause_if_requested(root: &std::path::Path) {
        let request = root.join(REQUEST);
        match std::fs::metadata(&request) {
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return,
            Err(error) => panic!("read quarantine lift pause request: {error}"),
        }
        std::fs::remove_file(&request).expect("consume quarantine lift pause request");
        std::fs::write(root.join(PAUSED), b"").expect("record quarantine lift pause");

        let resume = root.join(RESUME);
        for _ in 0..3000 {
            if resume.try_exists().expect("read quarantine lift resume") {
                std::fs::remove_file(&resume).expect("consume quarantine lift resume");
                return;
            }
            glommio::timer::sleep(Duration::from_millis(10)).await;
        }
        panic!(
            "quarantine lift pause at {} was never resumed",
            root.display()
        );
    }
}

struct QuarantineLiftJob {
    lift: QuarantineLift,
    space_operations: Arc<space_operations::SpaceOperations>,
    stores: NamespaceStores,
    shard_root: PathBuf,
    entity_hnsw: Arc<parking_lot::RwLock<EntityHnswIndex>>,
    lexical_indexes: Arc<brain_index::LexicalIndexes>,
    lexical_keys: Arc<tantivy_recovery::GenerationLexical>,
    embedder: Arc<dyn Dispatcher>,
    hnsw_shared: SharedHnsw,
}

impl QuarantineLiftJob {
    async fn run(
        self,
        address: brain_storage::NamespaceUuid,
    ) -> Result<quarantine::LiftOutcome, String> {
        use std::time::Duration;

        use quarantine::{LiftOutcome, LiftRefusal};

        const LIFT_RESEED_RETRY: Duration = Duration::from_millis(50);
        const LIFT_RESEED_ATTEMPTS: usize = 20;
        const LIFT_INDEX_ATTEMPTS: usize = 60;
        const LIFT_DRAIN_WAIT: Duration = Duration::from_secs(5);

        let QuarantineLift {
            quarantine,
            custody,
            shard_uuid,
            resident,
        } = self.lift;
        let Some(custody) = custody else {
            return Ok(LiftOutcome::NotQuarantined);
        };
        let catalog = self.stores.catalog();
        let Some(id) = catalog
            .snapshot()
            .iter()
            .find_map(|(&id, entry)| (entry.uuid == address).then_some(id))
        else {
            return Ok(LiftOutcome::NotQuarantined);
        };
        let ticket = match quarantine.begin_lift(id) {
            Ok(ticket) => ticket,
            Err(LiftRefusal::NotQuarantined) => return Ok(LiftOutcome::NotQuarantined),
            Err(LiftRefusal::InProgress | LiftRefusal::HoldUnreadable) => {
                return Ok(LiftOutcome::Held);
            }
        };
        self.space_operations.forget_custody(address);
        // The lift recovers the namespace from its records files, so every
        // generation the registry holds open in it closes first.
        if !self
            .space_operations
            .close_namespace(id, address, std::time::Instant::now() + LIFT_DRAIN_WAIT)
            .await
        {
            let reason = "a generation of the namespace is still in use";
            quarantine.abort_lift(ticket, reason);
            return Err(reason.into());
        }
        let namespace = brain_storage::NamespacePaths::at(catalog.shard_root(), address);
        #[cfg(feature = "wal-crash-test-hooks")]
        let pause_root = namespace.root().to_path_buf();
        let stores = self.stores.admitting(id);
        let source: Arc<dyn RebuildSource<{ VECTOR_DIM }>> =
            Arc::new(RedbRebuildSource::<{ VECTOR_DIM }>::new(
                stores.clone(),
                self.shard_root.clone(),
            ));
        // A space that faulted on a synced write when the custody loss was
        // found has every write it logged from the fault on still in the WAL;
        // the lift applies them with the held records, then the space opens
        // again.
        let faults = self.space_operations.synced_faults_in(id);
        let result: Result<Option<(u64, u64, space_recovery::ReplayedWork)>, String> = async {
            let restore_root = self.shard_root.clone();
            let restore_stores = stores.clone();
            let lexical_indexes = self.lexical_indexes;
            let lexical_keys = Arc::new(self.lexical_keys.admitting(id));
            let span = tracing::Span::current();
            let replayed = brain_blocking::spawn(move || {
                span.in_scope(|| {
                    match custody.check_custody(&namespace) {
                        Ok(()) => {}
                        Err(keys::NamespaceKeystoreError::ReplicaLost { .. }) => {
                            return Ok(None);
                        }
                        Err(error) => return Err(error.to_string()),
                    }
                    let shard_paths = ShardPaths::at(&restore_root);
                    let mut faulted = Vec::new();
                    let mut replayable = Vec::with_capacity(faults.len());
                    for fault in faults {
                        let records = space_recovery::faulted_records(
                            &shard_paths.wal_dir(),
                            shard_uuid,
                            fault.identity(),
                            fault.lsn(),
                        )
                        .map_err(|error| error.to_string())?;
                        if let Some(records) = records {
                            faulted.extend(records);
                            replayable.push(fault);
                        }
                    }
                    let held = space_recovery::replay_held_namespace(
                        &restore_stores,
                        Arc::clone(&custody),
                        &shard_paths,
                        shard_uuid,
                        id,
                        address,
                        resident,
                        faulted,
                    )
                    .map_err(|error| error.to_string())?;
                    let records_repairs = held.records_repairs;
                    let store = restore_stores.get(id).map_err(|error| error.to_string())?;
                    let dirs = lexical_keys.dirs();
                    let mut recovery =
                        tantivy_recovery::LexicalRecovery::new(&lexical_indexes, dirs.as_ref())
                            .with_records_repairs(records_repairs);
                    lexical_keys
                        .recover(&mut recovery, id, store.as_ref())
                        .map_err(|error| error.to_string())?;
                    recovery.finish().log();
                    quarantine::HeldRecords::remove(&namespace)
                        .map_err(|error| error.to_string())?;
                    Ok(Some((held.replayed, held.marked_work, replayable)))
                })
            })
            .await?;
            let Some((held_replayed, marked_work, replayable)) = replayed else {
                return Ok(None);
            };
            for fault in &replayable {
                self.space_operations.release_fault(fault);
            }

            #[cfg(feature = "wal-crash-test-hooks")]
            let mut saturation = {
                let (root, stores) = (pause_root.clone(), stores.clone());
                let span = tracing::Span::current();
                brain_blocking::spawn(move || {
                    span.in_scope(|| lift_pause::saturate_if_requested(&root, &stores, id))
                })
                .await
            };

            for attempt in 1..=LIFT_INDEX_ATTEMPTS {
                let entity_hnsw = self.entity_hnsw.clone();
                let embedder = self.embedder.clone();
                let stores = stores.clone();
                let shard_root = self.shard_root.clone();
                let span = tracing::Span::current();
                let entity_result = brain_blocking::spawn(move || {
                    span.in_scope(|| {
                        rebuild::rebuild_entity_hnsw(
                            &entity_hnsw,
                            &rebuild::NamespaceSweep::complete(&stores, &shard_root)?,
                            embedder.as_ref(),
                        )
                    })
                })
                .await;
                let result = match entity_result {
                    Ok(_) => match rebuild_memory_index(&self.hnsw_shared, source.clone()).await {
                        Ok(RebuildOutcome::Published { report, .. }) => Ok(report.new_epoch),
                        Ok(RebuildOutcome::Busy) => {
                            Err("memory index rebuild already in progress".into())
                        }
                        Ok(RebuildOutcome::Stale) => {
                            Err("memory index changed during rebuild".into())
                        }
                        Err(error) => Err(error.to_string()),
                    },
                    Err(reason) => Err(reason),
                };
                match result {
                    Ok(epoch) => return Ok(Some((held_replayed, epoch, marked_work))),
                    Err(reason) => {
                        #[cfg(feature = "wal-crash-test-hooks")]
                        if let Some(saturation) = &mut saturation {
                            saturation.record_failure(
                                &pause_root,
                                &reason,
                                attempt == LIFT_INDEX_ATTEMPTS,
                            );
                        }
                        if attempt == LIFT_INDEX_ATTEMPTS {
                            return Err(format!("{reason} (after {attempt} attempts)"));
                        }
                        tracing::debug!(
                            target: "brain_server::shard",
                            namespace = %address,
                            attempt,
                            reason = %reason,
                            "quarantine lift index rebuild refused; retrying"
                        );
                        glommio::timer::sleep(LIFT_RESEED_RETRY).await;
                    }
                }
            }
            unreachable!("the final index rebuild attempt returns a result")
        }
        .await;
        match result {
            Ok(Some((count, published_epoch, marked_work))) => {
                #[cfg(feature = "wal-crash-test-hooks")]
                lift_pause::pause_if_requested(&pause_root).await;
                let outcome = quarantine.finish_lift(ticket, count);
                // The replay marked its queued post-ack work durably; the
                // running shard tracks it once the namespace admits again.
                if let Err(error) = self.space_operations.track_replayed_work(marked_work) {
                    tracing::warn!(
                        target: "brain_server::shard",
                        namespace = %address,
                        %error,
                        "queued work replayed by the quarantine lift is not tracked; it is found on the next write to its space or the next restart"
                    );
                }
                // Rebuilds that scan during a lift may omit the namespace. Re-seed
                // unless the lift's publication still covers it.
                let covered = match self.hnsw_shared.try_begin_publication() {
                    Some(lease) => {
                        let same = self.hnsw_shared.epoch() == published_epoch;
                        drop(lease);
                        same
                    }
                    None => false,
                };
                if covered {
                    return Ok(outcome);
                }

                for attempts in 1..=LIFT_RESEED_ATTEMPTS {
                    let error = match rebuild_memory_index(&self.hnsw_shared, source.clone()).await
                    {
                        Ok(RebuildOutcome::Published { .. }) => return Ok(outcome),
                        Ok(RebuildOutcome::Busy | RebuildOutcome::Stale)
                            if attempts < LIFT_RESEED_ATTEMPTS =>
                        {
                            glommio::timer::sleep(LIFT_RESEED_RETRY).await;
                            continue;
                        }
                        Ok(RebuildOutcome::Busy | RebuildOutcome::Stale) => None,
                        Err(error) => Some(error.to_string()),
                    };
                    tracing::warn!(
                        target: "brain_server::shard",
                        namespace = %address,
                        attempts,
                        error = error.as_deref(),
                        "memory index re-seed after quarantine lift did not publish; vector recall for the namespace is incomplete until the next memory index rebuild"
                    );
                    break;
                }
                Ok(outcome)
            }
            Ok(None) => {
                quarantine.abort_lift(ticket, "another custody replica is still lost");
                Ok(LiftOutcome::Held)
            }
            Err(reason) => {
                quarantine.abort_lift(ticket, &reason);
                Err(reason)
            }
        }
    }
}

struct Shard {
    quarantine_lift: QuarantineLift,
    #[cfg(feature = "telemetry")]
    runtime_memory: ShardRuntimeMemory,
    recorder: Rc<RefCell<brain_telemetry::Recorder>>,
    #[cfg(feature = "telemetry")]
    spans: Rc<RefCell<ShardSpans>>,
    #[cfg(feature = "telemetry")]
    metadata_io: Arc<brain_metadata::counting_backend::IoCounters>,
    telemetry_switches: Arc<brain_telemetry::TelemetrySwitches>,
    request_ids: request_identity::ShardRequestIds,
    receipts: Rc<operation_receipts::OperationReceipts>,
    /// `Rc<RefCell<…>>` so the shard's worker adapters — `ShardSnapshotSource`
    /// among them — can hold an
    /// independent handle into the same on-disk arena. The main loop's
    /// `AllocSlot` handler borrows mutably for the duration of one
    /// `allocator.alloc(&mut arena)` call (no `.await` while held);
    /// adapters borrow immutably inside their futures. The single-
    /// threaded Glommio executor guarantees no concurrent borrows.
    arena: Rc<RefCell<ArenaFile>>,
    allocator: SlotAllocator,
    /// `Rc<RefCell<Option<Wal>>>` so `ShardSnapshotSource` can call
    /// `Wal::append` (via `write_checkpoint`) while the main loop also
    /// holds a handle. `Option` so the shutdown path can `.take()`
    /// before awaiting `Wal::shutdown` (which consumes the value).
    wal: Rc<RefCell<Option<Wal>>>,
    /// Per-shard OpsContext — embedder, index, metadata, writer.
    /// Constructed inside the executor.
    ops: Rc<OpsContext>,
    space_operations: Arc<space_operations::SpaceOperations>,
    publication_cache: PublicationCache,
    writer: Arc<RealWriterHandle>,
    /// Per-shard worker scheduler. `Option` so shutdown can `.take()`.
    scheduler: Option<WorkerScheduler>,
    classifier_offload: Arc<GlommioClassifierOffload>,
    /// Backup source shared with the scheduler for the admin routes.
    snapshot_source: Rc<dyn SnapshotSource>,
    /// Durable replay checkpoint source for shutdown.
    checkpoint_source: Rc<dyn CheckpointSource>,
    /// Rebuild source for the admin `rebuild-ann` route.
    /// Same `Arc` the `HnswMaintenanceWorker` holds.
    rebuild_source: Arc<dyn RebuildSource<{ VECTOR_DIM }>>,
    /// The shared HNSW handle. `rebuild-ann` swaps a freshly-
    /// rebuilt index in via `SharedHnsw::swap()`.
    hnsw_shared: SharedHnsw,
    /// Entity resolver HNSW. Same `Arc` the resolver + boot rebuild
    /// hold, so an on-demand `RebuildIndex { EntityHnsw }` reinserts in
    /// place and is immediately visible on the resolve path.
    entity_hnsw: Arc<parking_lot::RwLock<EntityHnswIndex>>,
    /// The per-shard event-fanout task. Held (not detached) so the
    /// drain path can cancel it: it captures its own broadcast
    /// `EventBus` sender clone, so its `recv()` never observes
    /// `Closed` and the task would otherwise stay alive forever,
    /// keeping the Glommio executor from terminating after the main
    /// loop returns.
    fanout_task: Option<glommio::Task<()>>,
    /// The per-shard WAL-drain task. Same rationale as `fanout_task`:
    /// cancelled explicitly at drain so no live detached task blocks
    /// executor teardown.
    wal_drain_task: Option<glommio::Task<()>>,
    /// The per-shard lexical (tantivy) indexer tasks, with the signal
    /// that tells each to flush and exit.
    ///
    /// Unlike `fanout_task` / `wal_drain_task` these are **joined, not
    /// cancelled**: their final `commit()` is durable work. Detaching
    /// them lost that commit — a Glommio executor drops pending tasks
    /// once its main future returns — which left a hard-FORGETten
    /// memory's text on disk and keyword-searchable.
    memory_text_task: Option<(flume::Sender<()>, glommio::Task<()>)>,
    statement_text_task: Option<(flume::Sender<()>, glommio::Task<()>)>,
    statement_vector_task: Option<(flume::Sender<()>, glommio::Task<()>)>,
    memory_vector_task: Option<(flume::Sender<()>, glommio::Task<()>)>,
    /// The per-space lexical index registry. The hot rebuild releases each
    /// rebuilt space from it; the retriever reads from it and opens the
    /// rebuilt indexes on that space's next query, so one space's rebuild
    /// never disturbs another's readers.
    lexical_indexes: Arc<brain_index::LexicalIndexes>,
    lexical_keys: Arc<tantivy_recovery::GenerationLexical>,
    lexical_readiness: tantivy_recovery::LexicalReadiness,
    /// Shard directory — root of `ns/<id>/`, the per-namespace stores every
    /// derived-index rebuild reads its rows from.
    shard_root: std::path::PathBuf,
    lexical_rebuild: Rc<LexicalRebuildCoordinator>,
}

/// Load a page of `ExtractionAudit` rows from the primary audit table
/// given an ascending iterator of candidate `audit_id`s (produced by
/// walking one of the three extractor-audit indexes). Collects at most
/// `limit` rows; when a further candidate exists past the page, the
/// returned cursor points at the last row actually returned so the caller
/// can resume strictly after it. Dangling index entries (no primary row)
/// are skipped without consuming page budget.
fn collect_extraction_page<I, T>(
    audit_ids: I,
    primary: &T,
    limit: usize,
) -> Result<
    (
        Vec<brain_metadata::tables::audit::ExtractionAudit>,
        Option<AuditCursor>,
    ),
    String,
>
where
    I: IntoIterator<Item = Result<[u8; 16], String>>,
    T: redb::ReadableTable<[u8; 16], brain_metadata::tables::audit::ExtractionAudit>,
{
    let mut rows = Vec::new();
    let mut last: Option<AuditCursor> = None;
    let mut next = None;
    for audit_id in audit_ids {
        let audit_id = audit_id?;
        if rows.len() >= limit {
            // One candidate beyond the page → there is a next page.
            next = last;
            break;
        }
        if let Some(v) = primary.get(&audit_id).map_err(|e| format!("get: {e}"))? {
            let row = v.value();
            last = Some(AuditCursor {
                ts: row.started_at_unix_nanos,
                audit_id: row.audit_id_bytes,
            });
            rows.push(row);
        }
    }
    Ok((rows, next))
}

/// Order a page gathered from several namespace stores and cut it to `limit`.
///
/// `key` is the selector's own order — `audit_id` alone for the by-memory and
/// by-extractor indexes, `(started_at, audit_id)` for the by-time index — and
/// it must match the bound the cursor is applied with, or a resumed page skips
/// or repeats rows. Each store contributed one row more than the page holds, so
/// a surplus here proves a further page exists.
fn merge_extraction_pages<K: Ord>(
    mut rows: Vec<brain_metadata::tables::audit::ExtractionAudit>,
    limit: usize,
    key: impl Fn(&brain_metadata::tables::audit::ExtractionAudit) -> K,
) -> AuditPage {
    rows.sort_by_key(&key);
    let next = (rows.len() > limit).then(|| {
        let last = &rows[limit - 1];
        AuditCursor {
            ts: last.started_at_unix_nanos,
            audit_id: last.audit_id_bytes,
        }
    });
    rows.truncate(limit);
    AuditPage::Extraction { rows, next }
}

/// Durable extractor backlog summed over the namespace stores open on this
/// shard. A cataloged namespace the boot opener has not reached yet is not
/// counted until its store opens.
fn extraction_pending_work(stores: &brain_planner::executor::context::NamespaceStores) -> u64 {
    let mut depth = 0u64;
    for store in stores.sweep_targets() {
        let Ok(rtxn) = store.read_txn().inspect_err(|error| {
            warn!(%error, "extractor queue depth transaction failed");
        }) else {
            continue;
        };
        let Ok(count) = brain_metadata::extraction_queue_len(&rtxn).inspect_err(|error| {
            warn!(%error, "extractor queue depth read failed");
        }) else {
            continue;
        };
        depth = depth.saturating_add(count);
    }
    depth
}

/// Measure namespace queues one store at a time against the catalog as of collection, and
/// add the memories queued in this shard's space generations. Age is the
/// oldest scanned namespace queue entry; space queues carry no age.
fn extraction_backlog(
    stores: &NamespaceStores,
    spaces: &space_operations::SpaceDerivationBacklog,
) -> Option<ExtractionBacklogSnapshot> {
    let catalog = stores.catalog().snapshot();
    let now = brain_ops::clock::now_unix_nanos();
    let mut measured = 0;
    let mut depth = 0u64;
    let mut oldest_age_secs = 0u64;
    for &namespace in catalog.keys() {
        let Ok(store) = stores.get(namespace).inspect_err(|error| {
            warn!(namespace = namespace.raw(), %error, "extraction backlog store open failed");
        }) else {
            continue;
        };
        let Ok(rtxn) = store.read_txn().inspect_err(|error| {
            warn!(namespace = namespace.raw(), %error, "extraction backlog read_txn failed");
        }) else {
            continue;
        };
        let Ok(backlog) = brain_metadata::extraction_queue_backlog(
            &rtxn,
            brain_metadata::EXTRACTION_BACKLOG_SCAN_CAP,
        )
        .inspect_err(|error| {
            warn!(namespace = namespace.raw(), %error, "extraction backlog read failed");
        }) else {
            continue;
        };
        measured += 1;
        depth += backlog.depth;
        oldest_age_secs = oldest_age_secs.max(backlog.oldest_age_secs(now));
    }
    let coverage = if measured == catalog.len() && spaces.complete() {
        BacklogCoverage::Complete
    } else if measured > 0 {
        BacklogCoverage::Partial
    } else {
        return None;
    };
    Some(ExtractionBacklogSnapshot {
        depth: depth.saturating_add(spaces.depth()),
        oldest_age_secs,
        catch_up_pending: spaces.catch_up_pending(),
        coverage,
    })
}

impl Shard {
    fn quarantine_lift_job(&self) -> QuarantineLiftJob {
        QuarantineLiftJob {
            lift: self.quarantine_lift.clone(),
            space_operations: self.space_operations.clone(),
            stores: self.ops.executor.stores.clone(),
            shard_root: self.shard_root.clone(),
            entity_hnsw: self.entity_hnsw.clone(),
            lexical_indexes: self.lexical_indexes.clone(),
            lexical_keys: self.lexical_keys.clone(),
            embedder: self.ops.executor.embedder.clone(),
            hnsw_shared: self.hnsw_shared.clone(),
        }
    }

    /// Read one page of the historical audit tables under a single redb
    /// read transaction. Walks the index matching `selector`, resuming
    /// strictly after `cursor`, and loads at most `limit` rows. Returns
    /// `AuditPage::next` = `Some` iff at least one further row exists.
    ///
    /// Runs on the shard executor (the sole owner of the `metadata.redb`
    /// handle). Deployment-wide operator surface — no tenant scoping.
    fn run_audit_query(
        &self,
        selector: AuditSelector,
        limit: usize,
        cursor: Option<AuditCursor>,
    ) -> Result<AuditPage, String> {
        use brain_metadata::tables::audit::{
            ENTITY_RESOLUTION_AUDIT_TABLE, EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE,
            EXTRACTOR_AUDIT_BY_MEMORY_TABLE, EXTRACTOR_AUDIT_BY_TIME_TABLE, EXTRACTOR_AUDIT_TABLE,
        };
        use std::ops::Bound;

        // A `limit` of 0 would loop forever below (never fills a page yet
        // never terminates the "one-past" check); the handler caps it, but
        // guard here too so the executor can never wedge.
        let limit = limit.max(1);
        // An audit row is written in the transaction that extracted the memory
        // it describes, which is the memory's own namespace store. The shard
        // store holds no audit row, so this page is gathered from every
        // namespace and ordered by the selector's key — the same key the cursor
        // bounds each store's range with, so a resumed page neither skips nor
        // repeats. Each store yields one row past the page, which is what
        // proves whether a further page exists once the pages are merged.
        let stores = self.tenant_stores()?;
        let per_store = limit.saturating_add(1);

        match selector {
            AuditSelector::Memory(mem) => {
                let mut merged = Vec::new();
                rebuild::TenantStores::visit(&stores, &mut |_, store| {
                    let rtxn = store.read_txn().map_err(|e| format!("read txn: {e}"))?;
                    let idx = rtxn
                        .open_table(EXTRACTOR_AUDIT_BY_MEMORY_TABLE)
                        .map_err(|e| format!("open by-memory index: {e}"))?;
                    let primary = rtxn
                        .open_table(EXTRACTOR_AUDIT_TABLE)
                        .map_err(|e| format!("open audit table: {e}"))?;
                    let lo = match cursor {
                        Some(c) => Bound::Excluded((mem, c.audit_id)),
                        None => Bound::Included((mem, [0u8; 16])),
                    };
                    let hi = Bound::Included((mem, [0xffu8; 16]));
                    let range = idx.range((lo, hi)).map_err(|e| format!("range: {e}"))?;
                    let (rows, _) = collect_extraction_page(
                        range.map(|e| e.map(|(k, _)| k.value().1).map_err(|e| format!("row: {e}"))),
                        &primary,
                        per_store,
                    )?;
                    merged.extend(rows);
                    Ok(())
                })?;
                Ok(merge_extraction_pages(merged, limit, |row| {
                    row.audit_id_bytes
                }))
            }
            AuditSelector::Extractor(ext) => {
                let mut merged = Vec::new();
                rebuild::TenantStores::visit(&stores, &mut |_, store| {
                    let rtxn = store.read_txn().map_err(|e| format!("read txn: {e}"))?;
                    let idx = rtxn
                        .open_table(EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE)
                        .map_err(|e| format!("open by-extractor index: {e}"))?;
                    let primary = rtxn
                        .open_table(EXTRACTOR_AUDIT_TABLE)
                        .map_err(|e| format!("open audit table: {e}"))?;
                    let lo = match cursor {
                        Some(c) => Bound::Excluded((ext, c.audit_id)),
                        None => Bound::Included((ext, [0u8; 16])),
                    };
                    let hi = Bound::Included((ext, [0xffu8; 16]));
                    let range = idx.range((lo, hi)).map_err(|e| format!("range: {e}"))?;
                    let (rows, _) = collect_extraction_page(
                        range.map(|e| e.map(|(k, _)| k.value().1).map_err(|e| format!("row: {e}"))),
                        &primary,
                        per_store,
                    )?;
                    merged.extend(rows);
                    Ok(())
                })?;
                Ok(merge_extraction_pages(merged, limit, |row| {
                    row.audit_id_bytes
                }))
            }
            AuditSelector::Time { since, until } => {
                let mut merged = Vec::new();
                rebuild::TenantStores::visit(&stores, &mut |_, store| {
                    let rtxn = store.read_txn().map_err(|e| format!("read txn: {e}"))?;
                    let idx = rtxn
                        .open_table(EXTRACTOR_AUDIT_BY_TIME_TABLE)
                        .map_err(|e| format!("open by-time index: {e}"))?;
                    let primary = rtxn
                        .open_table(EXTRACTOR_AUDIT_TABLE)
                        .map_err(|e| format!("open audit table: {e}"))?;
                    let lo = match cursor {
                        Some(c) => Bound::Excluded((c.ts, c.audit_id)),
                        None => Bound::Included((since, [0u8; 16])),
                    };
                    let hi = Bound::Included((until, [0xffu8; 16]));
                    let range = idx.range((lo, hi)).map_err(|e| format!("range: {e}"))?;
                    let (rows, _) = collect_extraction_page(
                        range.map(|e| e.map(|(k, _)| k.value().1).map_err(|e| format!("row: {e}"))),
                        &primary,
                        per_store,
                    )?;
                    merged.extend(rows);
                    Ok(())
                })?;
                Ok(merge_extraction_pages(merged, limit, |row| {
                    (row.started_at_unix_nanos, row.audit_id_bytes)
                }))
            }
            AuditSelector::Resolution { since, until } => {
                // The resolution audit is keyed by owning scope, so a scan
                // visits one tenant's rows before the next tenant's rather
                // than every row in creation order. A page is ordered by the
                // `(created_at, audit_id)` pair the cursor carries, so a
                // resumed page continues from the last row returned whichever
                // scope the next row belongs to. The window filter is applied
                // in memory since no time index exists for this table.
                let lo = Bound::Included((0u32, [0u8; 16], [0u8; 16]));
                let hi = Bound::Included((u32::MAX, [0xffu8; 16], [0xffu8; 16]));
                let mut ordered = Vec::new();
                rebuild::TenantStores::visit(&stores, &mut |_, store| {
                    // A store without its keys answers every surface `None`:
                    // the rows are still listed, their words are not.
                    let rtxn = store.read_txn().map_err(|e| format!("read txn: {e}"))?;
                    let table = rtxn
                        .open_table(ENTITY_RESOLUTION_AUDIT_TABLE)
                        .map_err(|e| format!("open resolution table: {e}"))?;
                    for entry in table.range((lo, hi)).map_err(|e| format!("range: {e}"))? {
                        let (k, v) = entry.map_err(|e| format!("row: {e}"))?;
                        let (namespace_id, space_id_bytes, _) = k.value();
                        let row = v.value();
                        if row.created_at_unix_nanos < since || row.created_at_unix_nanos > until {
                            continue;
                        }
                        if let Some(c) = cursor {
                            if (row.created_at_unix_nanos, row.audit_id_bytes) <= (c.ts, c.audit_id)
                            {
                                continue;
                            }
                        }
                        let scope =
                            brain_metadata::RowScope::from_bytes(namespace_id, space_id_bytes);
                        // An unopenable surface — the subject erased — is
                        // `None`, the same answer as a row that has none.
                        let candidate_name = store
                            .entity_keys(scope)
                            .ok()
                            .and_then(|k| row.open_candidate(&*k, scope).ok().flatten())
                            .map(|name| name.to_string());
                        ordered.push(ResolutionAuditView {
                            audit: row,
                            candidate_name,
                        });
                    }
                    Ok(())
                })?;
                ordered.sort_by_key(|v| (v.audit.created_at_unix_nanos, v.audit.audit_id_bytes));
                let next = if ordered.len() > limit {
                    let last = &ordered[limit - 1].audit;
                    Some(AuditCursor {
                        ts: last.created_at_unix_nanos,
                        audit_id: last.audit_id_bytes,
                    })
                } else {
                    None
                };
                ordered.truncate(limit);
                Ok(AuditPage::Resolution {
                    rows: ordered,
                    next,
                })
            }
        }
    }

    /// Sample storage footprint without blocking the shard executor.
    fn storage_stats(&self) -> impl Future<Output = StorageStatsSnapshot> + 'static {
        use brain_metadata::tables::memory::MEMORIES_TABLE;
        use redb::ReadableTableMetadata;

        let stores = self.ops.executor.stores.clone();
        let capacity_slots = self.arena.borrow().capacity_slots();
        let wal_dir = brain_storage::ShardPaths::at(&self.shard_root).wal_dir();
        let span = tracing::Span::current();
        async move {
            brain_blocking::spawn(move || {
                span.in_scope(|| {
                    let (wal_size_bytes, wal_segments) = brain_storage::wal_segment_stats(&wal_dir);
                    let mut metadata_size_bytes = 0;
                    let mut arena_slots_used = 0;
                    for store in stores.sweep_targets() {
                        match std::fs::metadata(store.path()) {
                            Ok(metadata) => metadata_size_bytes += metadata.len(),
                            Err(error) => debug!(%error, "storage size unavailable"),
                        }
                        match store
                            .read_txn()
                            .map_err(|error| error.to_string())
                            .and_then(|txn| {
                                let table = txn
                                    .open_table(MEMORIES_TABLE)
                                    .map_err(|error| error.to_string())?;
                                table.len().map_err(|error| error.to_string())
                            }) {
                            Ok(rows) => arena_slots_used += rows,
                            Err(error) => debug!(%error, "storage row count unavailable"),
                        }
                    }
                    let slot_bytes = brain_storage::SLOT_SIZE_BYTES as u64;
                    StorageStatsSnapshot {
                        wal_size_bytes,
                        wal_segments,
                        metadata_size_bytes,
                        arena_capacity_bytes: capacity_slots * slot_bytes,
                        arena_used_bytes: arena_slots_used * slot_bytes,
                        arena_slots_used,
                        arena_slots_free: 0,
                    }
                })
            })
            .await
        }
    }

    /// Publish a memory graph built from durable vectors and captured pending mutations.
    async fn do_rebuild_memory(&self) -> Result<RebuildReport, String> {
        let start = std::time::Instant::now();
        match rebuild_memory_index(&self.hnsw_shared, self.rebuild_source.clone())
            .await
            .map_err(|error| error.to_string())?
        {
            RebuildOutcome::Published { report, .. } => Ok(RebuildReport {
                entries: report.main_len_after,
                elapsed_ms: start.elapsed().as_millis() as u64,
            }),
            RebuildOutcome::Busy => Err("memory index rebuild already in progress; retry".into()),
            RebuildOutcome::Stale => Err("memory index changed during rebuild; retry".into()),
        }
    }

    /// The per-namespace stores a derived-index rebuild reads, complete or
    /// refused.
    ///
    /// A derived index is shard-wide, so one published over a store set missing
    /// a namespace reports that tenant's rows as absent — which is what a
    /// best-effort sweep would do for a namespace whose store will not open.
    /// A rebuild refuses instead, naming the namespace, and leaves the live
    /// index in place.
    fn tenant_stores(&self) -> Result<rebuild::NamespaceSweep, String> {
        rebuild::NamespaceSweep::complete(&self.ops.executor.stores, &self.shard_root)
    }

    /// Rebuild one derived index from authoritative redb state. The HNSW
    /// helpers reinsert in place under the index's write lock, so the
    /// rebuild is immediately visible on the serve path and a failure
    /// leaves the prior index intact. `All` runs each HNSW target in turn
    /// and returns an aggregate report (summed entries, total elapsed).
    ///
    /// Each index is shard-wide and every tenant row is in a per-namespace
    /// store, so a rebuild **gathers the whole store set and publishes once**.
    /// Publishing per namespace would leave only the namespace published last,
    /// since each publish replaces the index rather than adding to it.
    async fn do_rebuild_index(
        &self,
        target: rebuild::RebuildTarget,
    ) -> Result<RebuildReport, String> {
        use rebuild::RebuildTarget as T;
        let embedder = self.ops.executor.embedder.as_ref();
        match target {
            T::MemoryHnsw => self.do_rebuild_memory().await,
            T::EntityHnsw => {
                let start = std::time::Instant::now();
                let stores = self.tenant_stores()?;
                let entries = rebuild::rebuild_entity_hnsw(&self.entity_hnsw, &stores, embedder)?;
                Ok(RebuildReport {
                    entries,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                })
            }
            T::All => {
                let start = std::time::Instant::now();
                let mut entries = 0usize;
                // Memory first (async snapshot), then the in-place HNSW
                // rebuilds. Any failure short-circuits with the prior
                // indexes intact (each target swaps atomically).
                entries += self.do_rebuild_memory().await?.entries;
                let stores = self.tenant_stores()?;
                entries += rebuild::rebuild_entity_hnsw(&self.entity_hnsw, &stores, embedder)?;
                Ok(RebuildReport {
                    entries,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                })
            }
            // Tantivy rebuilds live via the quiesce → rebuild → swap dance.
            T::TantivyMemory | T::TantivyStatement => self.do_rebuild_tantivy(target).await,
        }
    }

    /// Rebuild both lexical scopes of each active generation. Both writers park
    /// before the snapshot is read, and the reopened pair is published before
    /// either resumes. A quiesced batch is reconstructed from committed rows.
    /// Each parked indexer is resumed before returning the first failure.
    async fn do_rebuild_tantivy(
        &self,
        target: rebuild::RebuildTarget,
    ) -> Result<RebuildReport, String> {
        let start = std::time::Instant::now();
        let stores = self.ops.executor.stores.clone();
        let root = self.shard_root.clone();
        let span = tracing::Span::current();
        let sweep = brain_blocking::spawn(move || {
            span.in_scope(|| rebuild::NamespaceSweep::complete(&stores, &root))
        })
        .await?;
        let sweep = Arc::new(sweep);
        let catalog = self.ops.executor.stores.catalog().clone();

        let mut entries: u64 = 0;
        let mut first_error: Option<String> = None;
        for &namespace in sweep.namespaces() {
            let Some(paths) = catalog.lookup(namespace) else {
                first_error.get_or_insert_with(|| {
                    format!("namespace {} has no placement address", namespace.raw())
                });
                continue;
            };
            let span = tracing::Span::current();
            let sweep = Arc::clone(&sweep);
            let placements = brain_blocking::spawn(move || {
                span.in_scope(|| -> Result<_, String> {
                    let Some(control) = sweep.open(namespace)? else {
                        return Ok(Vec::new());
                    };
                    tantivy_recovery::namespace_placements(namespace, &control, &paths)
                        .map_err(|error| error.to_string())
                })
            })
            .await;
            let placements = match placements {
                Ok(placements) => placements,
                Err(error) => {
                    tracing::error!(namespace = namespace.raw(), %error, "namespace lexical rebuild failed");
                    first_error.get_or_insert(error);
                    continue;
                }
            };
            for placement in placements {
                let space = SpaceAddress::new(namespace, placement.intent().identity().space());
                match self.lexical_rebuild.rebuild_space(space, placement).await {
                    Ok(rebuilt) => entries += rebuilt.rows,
                    Err(error) => {
                        tracing::error!(
                            namespace = namespace.raw(),
                            space = %space.space().0,
                            %error,
                            "space lexical rebuild failed; remaining spaces still run",
                        );
                        first_error.get_or_insert(error);
                    }
                }
            }
        }

        if let Some(error) = first_error {
            return Err(error);
        }
        tracing::info!(
            target = match target {
                rebuild::RebuildTarget::TantivyMemory => "tantivy_memory",
                rebuild::RebuildTarget::TantivyStatement => "tantivy_statement",
                _ => unreachable!("only lexical targets use the lexical rebuild"),
            },
            entries,
            elapsed_ms = start.elapsed().as_millis() as u64,
            "tantivy indexes rebuilt live per space",
        );
        Ok(RebuildReport {
            entries: entries as usize,
            elapsed_ms: start.elapsed().as_millis() as u64,
        })
    }
}

struct LexicalRebuildCoordinator {
    spaces: Arc<space_operations::SpaceOperations>,
    indexes: Arc<brain_index::LexicalIndexes>,
    memory_control: Option<Sender<IndexerControl>>,
    statement_control: Option<Sender<IndexerControl>>,
    swap_permit: Rc<glommio::sync::Semaphore>,
}

impl LexicalRebuildCoordinator {
    async fn rebuild_space(
        &self,
        space: SpaceAddress,
        placement: SpacePlacement,
    ) -> Result<LexicalRebuilt, String> {
        let _permit = self
            .swap_permit
            .acquire_static_permit(1)
            .await
            .map_err(|error| error.to_string())?;
        let key = space_operations::SlotKey::new(space.namespace(), space.space())
            .map_err(|error| error.to_string())?;
        drive_tantivy_rebuild(
            space,
            self.memory_control.as_ref(),
            self.statement_control.as_ref(),
            |memory_quiesced, statements_quiesced| async move {
                let rebuild_result = if memory_quiesced && statements_quiesced {
                    self.rebuild_pinned(space, key, placement).await
                } else {
                    Err("lexical writers have not quiesced".to_owned())
                };
                RebuildMiddle { rebuild_result }
            },
        )
        .await
    }

    async fn rebuild_pinned(
        &self,
        space: SpaceAddress,
        key: space_operations::SlotKey,
        placement: SpacePlacement,
    ) -> Result<LexicalRebuilt, String> {
        let read = self
            .spaces
            .lexical_rebuild_read(key, placement)
            .await
            .map_err(|error| error.to_string())?;
        let indexes = Arc::clone(&self.indexes);
        let span = tracing::Span::current();
        brain_blocking::spawn(move || {
            span.in_scope(|| rebuild_lexical_snapshot(&indexes, space, &read))
        })
        .await
    }

    async fn run_repairs(
        &self,
        stores: NamespaceStores,
        requests: Receiver<MemoryRepairRequest>,
        stop: Receiver<()>,
    ) {
        loop {
            let request = tokio::select! {
                biased;
                _ = stop.recv_async() => return,
                request = requests.recv_async() => match request {
                    Ok(request) => request,
                    Err(_) => return,
                },
            };
            let ack = match self.repair_memory(&stores, &request).await {
                Ok(ack) => ack,
                Err(error) => {
                    let space = request.space();
                    warn!(
                        namespace = space.namespace().raw(),
                        space = %space.space().0,
                        generation = %uuid::Uuid::from_bytes(*request.identity().generation()),
                        %error,
                        "memory text generation rebuild failed; retry scheduled",
                    );
                    MemoryRepairAck::Retry
                }
            };
            request.acknowledge(ack);
        }
    }

    async fn repair_memory(
        &self,
        stores: &NamespaceStores,
        request: &MemoryRepairRequest,
    ) -> Result<MemoryRepairAck, String> {
        let space = request.space();
        let expected = request.identity();
        let stores = stores.clone();
        let placement = brain_blocking::spawn(move || {
            let Some(paths) = stores.catalog().lookup(space.namespace()) else {
                return Ok(None);
            };
            let control = stores
                .get(space.namespace())
                .map_err(|error| error.to_string())?;
            if paths.metadata_db() != control.path() {
                return Err("lexical repair control store has a different owner".to_owned());
            }
            SpacePlacements::new(control.db(), paths.uuid(), NonZeroU64::MIN)
                .and_then(|placements| placements.lookup(space.space()))
                .map_err(|error| error.to_string())
        })
        .await?;
        let Some(placement) = placement else {
            return Ok(MemoryRepairAck::Obsolete);
        };
        let current = tantivy_recovery::lexical_identity(placement.intent().identity())
            .map_err(|error| error.to_string())?;
        if current != expected || !matches!(placement.state(), PlacementState::Active(_)) {
            return Ok(MemoryRepairAck::Obsolete);
        }
        let rebuilt = self.rebuild_space(space, placement).await?;
        match rebuilt.memory_coverage {
            LexicalCoverage::Complete(through) => Ok(MemoryRepairAck::Committed(through)),
            LexicalCoverage::Unavailable => {
                Err("rebuilt memory frontier is unavailable".to_owned())
            }
        }
    }
}

struct LexicalRebuilt {
    rows: u64,
    memory_coverage: LexicalCoverage,
}

fn rebuild_lexical_snapshot(
    indexes: &brain_index::LexicalIndexes,
    space: brain_index::SpaceAddress,
    read: &space_operations::SlotRead,
) -> Result<LexicalRebuilt, String> {
    use brain_ops::index::text_indexer::{
        rebuild_memory_text, rebuild_statements, RebuildSnapshot,
    };

    let dirs = indexes.dirs().as_ref();
    let identity = read.records().identity();
    let physical =
        tantivy_recovery::lexical_identity(identity).map_err(|error| error.to_string())?;
    let result = read.records().with_scoped_snapshot(
        |error| error.to_string(),
        |txn, scope| {
            let snapshot = RebuildSnapshot::new(identity, scope, txn, read.keys())
                .map_err(|error| error.to_string())?;
            let memory = rebuild_memory_text(dirs, indexes.writers(), &snapshot)
                .map_err(|error| error.to_string())?;
            let statements = rebuild_statements(dirs, indexes.writers(), &snapshot)
                .map_err(|error| error.to_string())?;
            Ok::<_, String>(memory.rows_processed + statements.rows_processed)
        },
    );
    indexes.release(space);
    let rows = result?;
    let reopened = brain_index::SpaceLexical::open_generation(dirs, space, physical)
        .map_err(|error| error.to_string())?;
    if !matches!(reopened.memory_status, brain_index::IndexStatus::Ready)
        || !matches!(reopened.statements_status, brain_index::IndexStatus::Ready)
    {
        return Err("rebuilt lexical scopes are incomplete".to_owned());
    }
    let memory_coverage = LexicalCoverage::load(
        &reopened.lexical.memory_text.index,
        physical,
        brain_index::LexicalScope::MemoryText,
    )
    .map_err(|error| error.to_string())?;
    indexes
        .replace(reopened.lexical)
        .map_err(|error| error.to_string())?;
    Ok(LexicalRebuilt {
        rows,
        memory_coverage,
    })
}

/// How long the hot rebuild waits for an indexer to acknowledge a control
/// message before giving up. Generous: the ack rides the same
/// single-threaded executor and is normally near-instant; the bound only
/// guards against a dead/wedged indexer task.
const INDEXER_CONTROL_ACK_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// Middle phase of the hot tantivy rebuild, produced between a space's
/// quiesce and its resume.
#[cfg(target_os = "linux")]
struct RebuildMiddle<T> {
    rebuild_result: Result<T, String>,
}

/// Run the replacement between the quiesce and resume acknowledgements.
/// A failed acknowledgement can still leave an indexer parked. Resume both
/// indexers before returning any failure.
#[cfg(target_os = "linux")]
async fn drive_tantivy_rebuild<M, F, T>(
    space: brain_index::SpaceAddress,
    memory_control: Option<&flume::Sender<brain_ops::index::text_indexer::IndexerControl>>,
    statement_control: Option<&flume::Sender<brain_ops::index::text_indexer::IndexerControl>>,
    middle: M,
) -> Result<T, String>
where
    M: FnOnce(bool, bool) -> F,
    F: std::future::Future<Output = RebuildMiddle<T>>,
{
    let mem_quiesce_err = quiesce_indexer(memory_control, space, "memory_text")
        .await
        .err();
    let stmt_quiesce_err = quiesce_indexer(statement_control, space, "statements")
        .await
        .err();

    let RebuildMiddle { rebuild_result } =
        middle(mem_quiesce_err.is_none(), stmt_quiesce_err.is_none()).await;

    let mut resume_err: Option<String> = None;
    if let Err(e) = resume_indexer(memory_control, space, "memory_text").await {
        resume_err.get_or_insert(e);
    }
    if let Err(e) = resume_indexer(statement_control, space, "statements").await {
        resume_err.get_or_insert(e);
    }

    if let Some(e) = mem_quiesce_err {
        return Err(e);
    }
    if let Some(e) = stmt_quiesce_err {
        return Err(e);
    }
    let entries = rebuild_result?;
    if let Some(e) = resume_err {
        return Err(e);
    }
    Ok(entries)
}

/// Send `Quiesce` for one space to an indexer (if it is running) and await
/// its ack. The indexer drops that space's writer, releasing its lock,
/// while continuing to drain every other space. A `None` control channel
/// means the indexer never spawned — nothing holds the lock, so this is a
/// no-op.
#[cfg(target_os = "linux")]
async fn quiesce_indexer(
    control: Option<&flume::Sender<brain_ops::index::text_indexer::IndexerControl>>,
    space: brain_index::SpaceAddress,
    label: &str,
) -> Result<(), String> {
    let Some(control) = control else {
        return Ok(());
    };
    let (ack_tx, ack_rx) = flume::bounded::<()>(1);
    control
        .send_async(brain_ops::index::text_indexer::IndexerControl::Quiesce { space, ack: ack_tx })
        .await
        .map_err(|_| format!("{label} indexer control channel closed (quiesce, space {space})"))?;
    await_ack(&ack_rx, label, "quiesce").await
}

/// Send `Resume` for one space and await the ack. The indexer re-asks the
/// registry for that space's handle, picking up the rebuilt index and its
/// commit generation. A `None` control channel is a no-op.
#[cfg(target_os = "linux")]
async fn resume_indexer(
    control: Option<&flume::Sender<brain_ops::index::text_indexer::IndexerControl>>,
    space: brain_index::SpaceAddress,
    label: &str,
) -> Result<(), String> {
    let Some(control) = control else {
        return Ok(());
    };
    let (ack_tx, ack_rx) = flume::bounded::<()>(1);
    control
        .send_async(brain_ops::index::text_indexer::IndexerControl::Resume { space, ack: ack_tx })
        .await
        .map_err(|_| format!("{label} indexer control channel closed (resume, space {space})"))?;
    await_ack(&ack_rx, label, "resume").await
}

/// Await a control ack with a bounded timeout so a dead indexer task can
/// never wedge the rebuild indefinitely.
#[cfg(target_os = "linux")]
async fn await_ack(ack_rx: &flume::Receiver<()>, label: &str, phase: &str) -> Result<(), String> {
    // `Err` = the deadline elapsed; `Ok(false)` = the ack sender was
    // dropped (the indexer task died). Only `Ok(true)` is a real ack.
    let res = glommio::timer::timeout(INDEXER_CONTROL_ACK_TIMEOUT, async {
        Ok::<bool, glommio::GlommioError<()>>(ack_rx.recv_async().await.is_ok())
    })
    .await;
    if matches!(res, Ok(true)) {
        Ok(())
    } else {
        Err(format!(
            "{label} indexer {phase} ack timed out or task died"
        ))
    }
}

struct ShardBackfillOwner(Arc<space_operations::SpaceOperations>);

impl brain_workers::workers::backfill::BackfillOwner for ShardBackfillOwner {
    fn backfill_next(
        &self,
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
        step: brain_workers::workers::backfill::BackfillStep,
    ) -> std::pin::Pin<
        Box<
            dyn Future<
                    Output = Result<
                        brain_workers::workers::backfill::BackfillNext,
                        brain_workers::WorkerError,
                    >,
                > + '_,
        >,
    > {
        Box::pin(async move {
            let write = space_operations::BackfillWrite::new(
                step.after,
                step.last,
                step.extractor_ids,
                step.mode,
            );
            self.0
                .clone()
                .backfill_next(namespace, space, write)
                .await
                .map_err(|error| brain_workers::WorkerError::Ops(error.to_string()))
        })
    }
}

struct ShardSpaceReclaimOwner(Arc<space_operations::SpaceOperations>);

impl brain_workers::slot_reclaim::SpaceReclaimOwner for ShardSpaceReclaimOwner {
    fn reclaim_expired(
        &self,
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
        now: u64,
        budget: NonZeroUsize,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<usize, brain_workers::WorkerError>> + '_>>
    {
        Box::pin(async move {
            self.0
                .reclaim_expired(namespace, space, now, budget.get())
                .await
                .map_err(|error| brain_workers::WorkerError::Ops(error.to_string()))
        })
    }
}

struct ShardHistoryExpiryOwner(Arc<space_operations::SpaceOperations>);

impl brain_workers::HistoryExpiryOwner for ShardHistoryExpiryOwner {
    fn expire_history(
        &self,
        namespace: brain_core::NamespaceId,
        space: brain_core::SpaceId,
        now: u64,
        budget: NonZeroUsize,
    ) -> std::pin::Pin<Box<dyn Future<Output = Result<usize, brain_workers::WorkerError>> + '_>>
    {
        Box::pin(async move {
            self.0
                .expire_history(namespace, space, now, budget)
                .await
                .map_err(|error| brain_workers::WorkerError::Ops(error.to_string()))
        })
    }
}

/// Register the eleven maintenance workers. Nine take their cadence from
/// `[workers]`. Access boost uses its built-in tick and the checkpoint worker
/// polls at the cadence derived from `replay_budget`.
///
/// The shard's other workers — backfill, the extractor, statement
/// embedding, the edge workers and the reclaim / sweep family — are
/// registered at the spawn site, each on its own section's gate.
#[allow(clippy::too_many_arguments)]
fn register_phase8_workers(
    scheduler: &mut WorkerScheduler,
    ops: Rc<OpsContext>,
    maintenance_worker_configs: &[(WorkerKind, WorkerConfig); 9],
    rebuild_source: Arc<dyn RebuildSource<{ VECTOR_DIM }>>,
    wal_retention_source: Arc<dyn WalRetentionSource>,
    snapshot_source: Rc<dyn SnapshotSource>,
    checkpoint_source: Rc<dyn CheckpointSource>,
    cache_eviction_source: Arc<dyn CacheEvictionSource>,
    access_boost: AccessBoostWorker,
    writer: Arc<RealWriterHandle>,
    space_reclaim_owner: Rc<dyn brain_workers::slot_reclaim::SpaceReclaimOwner>,
    forget_grace: ForgetGrace,
    replay_budget: ReplayBudget,
) -> Result<(), brain_workers::WorkerError> {
    // Register a worker on the cadence `[workers]` declares for the kind the
    // worker itself reports. Reading the kind off the instance is what keeps a
    // cadence from being paired with the wrong worker here, which is a mistake
    // no config-level test can catch.
    macro_rules! register_tuned {
        ($w:expr) => {{
            let w = $w;
            let kind = w.kind();
            let w = match maintenance_worker_configs
                .iter()
                .find(|(declared, _)| *declared == kind)
            {
                Some((_, worker_cfg)) => w.with_config(worker_cfg.clone()),
                // `access_boost` has no cadence key; it keeps its built-in tick.
                None => w,
            };
            scheduler.register(Rc::new(w), ops.clone())?;
        }};
    }

    register_tuned!(access_boost);
    register_tuned!(DecayWorker::new());
    let hnsw_worker =
        HnswMaintenanceWorker::new(rebuild_source).with_pending_count(&ops.executor.index);
    register_tuned!(hnsw_worker);
    register_tuned!(IdempotencyCleanupWorker::new());
    register_tuned!(EdgeScrubWorker::new());
    register_tuned!(SlotReclamationWorker::new(
        writer,
        space_reclaim_owner,
        Rc::new(brain_workers::SystemWorkerClock),
    )
    .with_forget_grace(forget_grace));
    register_tuned!(CounterReconcileWorker::new());
    register_tuned!(CacheEvictionWorker::new(cache_eviction_source));
    register_tuned!(WalRetentionWorker::new(wal_retention_source));
    register_tuned!(SnapshotWorker::new(snapshot_source));
    scheduler.register(
        Rc::new(CheckpointWorker::new(checkpoint_source).with_replay_budget(replay_budget)),
        ops,
    )?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Fanout lag observability
// ---------------------------------------------------------------------------

/// Process-global count of events skipped by shard fan-out.
static FANOUT_LAGGED_EVENTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Count skipped shard events and warn about the lag.
fn record_fanout_lag(skipped: u64) {
    FANOUT_LAGGED_EVENTS.fetch_add(skipped, std::sync::atomic::Ordering::Relaxed);
    warn!(skipped, "shard fan-out lagged and missed events");
}

/// Relay live events and report upstream gaps to the shard feed.
pub async fn fanout_task(
    mut rx: tokio::sync::broadcast::Receiver<EventEnvelope>,
    events_tx: Sender<ShardFeedItem>,
) {
    use tokio::sync::broadcast::error::RecvError;

    loop {
        let item = match rx.recv().await {
            Ok(event) => ShardFeedItem::Event(event),
            Err(RecvError::Lagged(skipped)) => {
                record_fanout_lag(skipped);
                ShardFeedItem::Missed(skipped)
            }
            Err(RecvError::Closed) => break,
        };
        if events_tx.send_async(item).await.is_err() {
            break;
        }
    }
}

/// Read the process-global fanout-lag counter. Test/introspection hook.
#[cfg(test)]
fn fanout_lagged_events() -> u64 {
    FANOUT_LAGGED_EVENTS.load(std::sync::atomic::Ordering::Relaxed)
}

/// Require the executor to complete initialization and report startup failures.
fn interpret_shard_ready(
    signal: Result<Result<(), ShardError>, flume::RecvError>,
) -> Result<(), ShardError> {
    match signal {
        Ok(Ok(())) => Ok(()),
        Ok(Err(err)) => Err(err),
        Err(_) => Err(ShardError::Spawn(
            "shard executor exited before becoming ready".to_string(),
        )),
    }
}

/// Classify one `read_dir` item as a WAL segment.
///
/// `DirEntry::path()` and `Path::extension()` issue no syscalls, so the only
/// failure this can see is the directory iterator itself reporting an error
/// from `readdir` — a failing disk, a stale NFS handle, a directory removed
/// mid-iteration. That error is returned rather than folded into `false`:
/// the caller uses the answer to decide whether durable WAL state exists, and
/// an unreadable entry is not evidence that it does not.
fn entry_is_wal_segment(entry: std::io::Result<std::fs::DirEntry>) -> std::io::Result<bool> {
    let entry = entry?;
    // protocol-token: WAL segment file extension
    Ok(entry.path().extension().is_some_and(|ext| ext == "wal"))
}

/// Whether `wal_dir` holds at least one `*.wal` segment.
///
/// `true` routes the spawn through WAL recovery; `false` boots the shard
/// fresh at LSN 1. Because the `false` answer skips replay of durable
/// records, it is only ever returned for a directory that was enumerated
/// end to end. Any failure — opening the directory or reading a single entry
/// out of it — aborts the spawn instead, so a shard never concludes it has no
/// WAL from a listing it could not complete.
fn wal_segments_present(wal_dir: &Path) -> Result<bool, ShardError> {
    for entry in wal_dir
        .read_dir()
        .map_err(|e| ShardError::wal_dir_scan(wal_dir.to_path_buf(), e))?
    {
        if entry_is_wal_segment(entry)
            .map_err(|e| ShardError::wal_dir_scan(wal_dir.to_path_buf(), e))?
        {
            return Ok(true);
        }
    }
    Ok(false)
}

/// Open the shard's catalog before WAL replay resolves a tenant store.
fn activate_namespace_stores(
    shard_id: ShardId,
    shard_root: &Path,
    metadata: SharedMetadataDb,
    partition: NamespaceStorePartition,
) -> Result<NamespaceStores, ShardError> {
    let activation_error = |source| ShardError::NamespaceCatalogActivation { shard_id, source };
    let stores = NamespaceStores::try_new(metadata, shard_root)
        .map_err(activation_error)?
        .with_admission(partition);
    let scan = || -> std::io::Result<()> {
        let entries = stores.catalog().snapshot();
        let addressed: std::collections::HashSet<_> =
            entries.values().map(|entry| entry.uuid).collect();
        debug!(
            namespaces = entries.len(),
            "namespace catalog reconciled with the metadata store"
        );
        for item in std::fs::read_dir(ShardPaths::at(shard_root).ns_root())? {
            let item = item?;
            if !item.file_type()?.is_dir() {
                continue;
            }
            let name = item.file_name();
            let known = name
                .to_str()
                .and_then(brain_storage::NamespaceUuid::parse_dir_name)
                .is_some_and(|uuid| addressed.contains(&uuid));
            if !known {
                warn!(path = %item.path().display(),
                    "namespace directory names no namespace this catalog holds; preserved");
            }
        }
        Ok(())
    };
    scan().map_err(|error| {
        activation_error(NamespaceStoresError::Catalog(
            brain_storage::NamespaceCatalogError::Io(error),
        ))
    })?;
    Ok(stores)
}

#[derive(Default)]
struct NamespaceOpenSummary {
    opened: usize,
    failed: usize,
}

impl NamespaceOpenSummary {
    fn log(&self, elapsed_ms: u64) {
        info!(
            opened = self.opened,
            failed = self.failed,
            elapsed_ms,
            "namespace stores opened"
        );
    }
}

/// Shutdown lets an in-flight open complete and stops the backlog between namespaces.
async fn open_namespace_backlog(stores: NamespaceStores, stop: Rc<Cell<bool>>) {
    let started = std::time::Instant::now();
    let mut summary = NamespaceOpenSummary::default();
    for namespace in stores.unopened() {
        if stop.get() {
            break;
        }
        let stores = stores.clone();
        let span = tracing::Span::current();
        let result =
            brain_blocking::spawn(move || span.in_scope(move || stores.open_idle(namespace))).await;
        match result {
            Ok(()) => summary.opened += 1,
            Err(error) => {
                summary.failed += 1;
                warn!(
                    namespace = %format_args!("{:08x}", namespace.raw()),
                    %error,
                    opened = summary.opened,
                    failed = summary.failed,
                    "namespace store open failed"
                );
            }
        }
    }
    summary.log(started.elapsed().as_millis() as u64);
}

// ---------------------------------------------------------------------------
// The stores WAL recovery replays into
// ---------------------------------------------------------------------------

/// The stores a WAL replay writes into: one per namespace, plus the shard
/// store.
///
/// A tenant read resolves through the per-namespace store and a live write
/// applies to the record's own namespace, so a replay rebuilds each record's
/// rows into that same store. The shard store takes only what is never split
/// by namespace: the checkpoint rows and the LSN watermark a boot must read
/// before it knows which namespaces exist.
///
/// This holds the ONE resolver the shard builds. redb takes an exclusive lock
/// per file, so a namespace's store is opened once and cached for the life of
/// the shard; a replay is usually the first thing to open each of them, and
/// the writer, the lexical rebuild and every sweep then reach the same handles.
/// Stores open lazily, one per namespace the log actually names — never one per
/// record, and never batched by namespace, because the log decides order and a
/// batch would replay a namespace's records out of it.
struct ShardRecoverySinks {
    stores: brain_planner::executor::context::NamespaceStores,
    space: Option<space_recovery::SpaceRecovery>,
    holds: Option<Arc<quarantine::Quarantine>>,
    receipts: Option<Arc<brain_metadata::receipt_store::ReceiptStore>>,
}

/// A namespace's replay store and the resolver for its spaces' frame paths.
///
/// ENCODE replay writes a synced one-row frame and commits its pointer with the
/// memory row. All frame I/O is synchronous on the recovery caller, before the
/// shard executor starts. Other records retain the metadata store's apply path.
struct NamespaceRecoverySink {
    store: SharedMetadataDb,
    paths: brain_storage::NamespacePaths,
}

impl MetadataSink for NamespaceRecoverySink {
    fn durable_lsn(&self) -> u64 {
        MetadataSink::durable_lsn(self.store.as_ref())
    }

    fn apply(
        &self,
        lsn: u64,
        timestamp_ns: u64,
        payload: &brain_storage::wal::payload::WalPayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        match payload {
            brain_storage::wal::payload::WalPayload::Encode(p) => self
                .store
                .apply_encode_with_frames(lsn, timestamp_ns, p, &self.paths.space(p.space_id)),
            _ => self.store.apply(lsn, timestamp_ns, payload),
        }
    }
}

impl ShardRecoverySinks {
    fn new(stores: brain_planner::executor::context::NamespaceStores) -> Self {
        Self {
            stores,
            space: None,
            holds: None,
            receipts: None,
        }
    }

    fn with_holds(mut self, holds: Arc<quarantine::Quarantine>) -> Self {
        self.holds = Some(holds);
        self
    }

    fn with_receipts(mut self, store: Arc<brain_metadata::receipt_store::ReceiptStore>) -> Self {
        self.receipts = Some(store);
        self
    }

    fn held(&self, address: brain_storage::NamespaceUuid) -> bool {
        self.holds.as_ref().is_some_and(|q| q.holds(address))
    }

    fn with_space_custody(
        mut self,
        custody: Option<Arc<keys::KeystoreKeySources>>,
        pending: Vec<brain_metadata::SpaceRepairIntent>,
        resident: std::num::NonZeroUsize,
    ) -> Result<Self, brain_metadata::SpaceRepairJournalError> {
        self.space = custody
            .map(|custody| space_recovery::SpaceRecovery::new(custody, pending, resident))
            .transpose()?;
        Ok(self)
    }

    /// Whether this shard owns `namespace`.
    ///
    /// Read from the shard store's namespace registry, which is the authority:
    /// interning a namespace is a direct commit there, ahead of the WAL append
    /// of anything written under it, so the registry is complete before replay
    /// starts. The per-namespace DIRECTORY is deliberately not consulted — it
    /// is created on first access, so its presence would answer yes for any id
    /// at all, which is the defaulting this routing exists to remove.
    fn registered(&self, namespace: brain_core::NamespaceId) -> Result<bool, SinkRouteError> {
        let rtxn =
            self.stores
                .shared()
                .read_txn()
                .map_err(|error| SinkRouteError::StoreUnavailable {
                    namespace: namespace.raw(),
                    reason: format!("shard store read transaction: {error}"),
                })?;
        brain_metadata::namespace::namespace_row(&rtxn, namespace)
            .map(|row| row.is_some())
            .map_err(|error| SinkRouteError::StoreUnavailable {
                namespace: namespace.raw(),
                reason: format!("namespace registry read: {error}"),
            })
    }
}

impl RecoverySinks for ShardRecoverySinks {
    fn hold(
        &self,
        namespace: brain_storage::NamespaceUuid,
        record: &WalRecord,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        match &self.holds {
            Some(q) => {
                q.hold(namespace, record);
                Ok(())
            }
            None => Err(brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                "no quarantine holds records".into(),
            )),
        }
    }

    fn durable_lsn(&self) -> u64 {
        MetadataSink::durable_lsn(self.stores.shared().as_ref())
    }

    fn apply_operation_receipt(
        &self,
        _lsn: Lsn,
        record: &brain_storage::wal::payload::OperationReceiptPayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        use brain_metadata::receipt_store::CompletedReceipt;
        use brain_storage::recovery::MetadataSinkError;

        let store = self.receipts.as_ref().ok_or_else(|| {
            MetadataSinkError::ScopeMismatch(
                "operation receipt recovery owner is unavailable".into(),
            )
        })?;
        let receipt = CompletedReceipt::from_wal(record)
            .map_err(|error| MetadataSinkError::Corruption(error.to_string()))?;
        store
            .replay(&receipt, operation_receipts::unix_seconds())
            .map_err(|error| MetadataSinkError::Transient(error.to_string()))
    }

    fn apply_space_encode(
        &self,
        lsn: brain_storage::wal::record::Lsn,
        record: &brain_storage::wal::payload::SpaceEncodePayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply(&self.stores, lsn, record)
    }

    fn apply_space_transaction(
        &self,
        lsn: brain_storage::wal::record::Lsn,
        record: &brain_storage::wal::payload::SpaceTransactionPayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        // Schema rebuild pages share the exact-space replay and commit receipt.
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply_transaction(&self.stores, lsn, record)
    }

    fn apply_space_claim(
        &self,
        lsn: brain_storage::wal::record::Lsn,
        record: &brain_storage::wal::payload::SpaceClaimPayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply_claim(&self.stores, lsn, record)
    }

    fn apply_space_derivation(
        &self,
        lsn: brain_storage::wal::record::Lsn,
        record: &brain_storage::wal::payload::SpaceDerivationPayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply_derivation(&self.stores, lsn, record)
    }

    fn apply_space_edit(
        &self,
        lsn: brain_storage::wal::record::Lsn,
        record: &brain_storage::wal::payload::SpaceEditPayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply_edit(&self.stores, lsn, record)
    }

    fn apply_space_usage(
        &self,
        lsn: brain_storage::wal::record::Lsn,
        record: &brain_storage::wal::payload::SpaceUsagePayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply_usage(&self.stores, lsn, record)
    }

    fn apply_space_consolidation(
        &self,
        lsn: brain_storage::wal::record::Lsn,
        record: &brain_storage::wal::payload::SpaceConsolidationPayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply_consolidation(&self.stores, lsn, record)
    }

    fn apply_space_schema(
        &self,
        lsn: brain_storage::wal::record::Lsn,
        record: &brain_storage::wal::payload::SpaceSchemaPayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply_schema(&self.stores, lsn, record)
    }

    fn apply_space_link(
        &self,
        lsn: brain_storage::wal::record::Lsn,
        record: &brain_storage::wal::payload::SpaceLinkPayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply_link(&self.stores, lsn, record)
    }

    fn apply_space_entity_vectors(
        &self,
        lsn: brain_storage::wal::record::Lsn,
        record: &brain_storage::wal::payload::SpaceEntityVectorsPayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply_entity_vectors(&self.stores, lsn, record)
    }

    fn apply_space_retire(
        &self,
        lsn: brain_storage::wal::record::Lsn,
        record: &brain_storage::wal::payload::SpaceRetirePayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply_retire(&self.stores, lsn, record)
    }

    fn apply_space_subject_erase(
        &self,
        lsn: brain_storage::wal::record::Lsn,
        record: &brain_storage::wal::payload::SpaceSubjectErasePayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply_subject_erase(&self.stores, lsn, record)
    }

    fn apply_space_key_rotation(
        &self,
        lsn: brain_storage::wal::DurableLsn,
        record: &brain_storage::wal::payload::SpaceKeyRotationPayload,
    ) -> Result<(), brain_storage::recovery::MetadataSinkError> {
        let address = record.identity().namespace();
        if self.held(address) {
            return Err(brain_storage::recovery::MetadataSinkError::Held(address));
        }
        self.space
            .as_ref()
            .ok_or_else(|| {
                brain_storage::recovery::MetadataSinkError::ScopeMismatch(
                    "generation custody is unavailable during startup".into(),
                )
            })?
            .apply_key_rotation(&self.stores, lsn, record)
    }

    fn namespace_sink(
        &self,
        namespace: brain_core::NamespaceId,
    ) -> Result<Arc<dyn MetadataSink>, SinkRouteError> {
        if !self.registered(namespace)? {
            return Err(SinkRouteError::UnknownNamespace(namespace.raw()));
        }
        let paths = self.stores.namespace_paths(namespace).map_err(|error| {
            SinkRouteError::StoreUnavailable {
                namespace: namespace.raw(),
                reason: error.to_string(),
            }
        })?;
        if self.held(paths.uuid()) {
            return Err(SinkRouteError::Held(paths.uuid()));
        }
        let store =
            self.stores
                .get(namespace)
                .map_err(|error| SinkRouteError::StoreUnavailable {
                    namespace: namespace.raw(),
                    reason: error.to_string(),
                })?;
        Ok(Arc::new(NamespaceRecoverySink { store, paths }))
    }

    fn shard_sink(&self) -> Arc<dyn MetadataSink> {
        Arc::clone(self.stores.shared()) as Arc<dyn MetadataSink>
    }

    /// The namespace a phase body was written under, read out of the body.
    ///
    /// Every body carries its owning scope in the clear, which is what makes
    /// routing possible without opening a payload: the namespace is the key the
    /// store is chosen by, so it cannot be sealed under a key that store holds.
    ///
    /// A `SchemaUpdate` names its namespace by NAME rather than by id, so that
    /// one resolves through the shard store's registry — the same registry the
    /// live schema path interned it in.
    ///
    /// A kind this build does not decode is REFUSED rather than sent to the
    /// shard store. The sink already refuses a phase body it cannot replay, for
    /// the reason that applies here too: a record that moves durable state,
    /// written where nothing reads it, restores a claim to a state an operator
    /// deliberately left.
    fn phase_body_namespace(
        &self,
        record: &brain_storage::wal::payload::PhaseBodyRecord,
    ) -> Result<brain_core::NamespaceId, SinkRouteError> {
        use brain_metadata::recovery::phase_bodies as bodies;
        use brain_storage::wal::kinds::WalRecordKind as Kind;

        let kind = record.kind.as_u8();
        let body = record.body.as_slice();
        let unreadable = |reason: String| SinkRouteError::UnreadableBody { kind, reason };
        let decoded = |reason: bodies::PhaseBodyError| unreadable(reason.to_string());

        let raw = match record.kind {
            Kind::EntityCreate => {
                bodies::decode_entity_create(body)
                    .map_err(decoded)?
                    .scope()
                    .namespace_id
            }
            Kind::EntityUpdate => {
                bodies::decode_entity_update(body)
                    .map_err(decoded)?
                    .scope()
                    .namespace_id
            }
            Kind::EntityRename => {
                bodies::decode_entity_rename(body)
                    .map_err(decoded)?
                    .scope()
                    .namespace_id
            }
            Kind::EntityMerge => {
                bodies::decode_entity_merge(body)
                    .map_err(decoded)?
                    .scope()
                    .namespace_id
            }
            Kind::EntityUnmerge => {
                bodies::decode_entity_unmerge(body)
                    .map_err(decoded)?
                    .scope()
                    .namespace_id
            }
            Kind::EntityTombstone => {
                bodies::decode_entity_tombstone(body)
                    .map_err(decoded)?
                    .scope()
                    .namespace_id
            }
            Kind::StatementCreate => {
                bodies::decode_statement_create(body)
                    .map_err(decoded)?
                    .meta
                    .scope()
                    .namespace_id
            }
            Kind::StatementSupersede => {
                bodies::decode_statement_supersede(body)
                    .map_err(decoded)?
                    .new
                    .scope()
                    .namespace_id
            }
            Kind::StatementTombstone => {
                bodies::decode_statement_tombstone(body)
                    .map_err(decoded)?
                    .scope()
                    .namespace_id
            }
            Kind::StatementResolveConflict => {
                bodies::decode_statement_resolve_conflict(body)
                    .map_err(decoded)?
                    .scope()
                    .namespace_id
            }
            Kind::StatementVoid => {
                bodies::decode_statement_void(body)
                    .map_err(decoded)?
                    .scope()
                    .namespace_id
            }
            Kind::StatementRetier => {
                bodies::decode_statement_retier(body)
                    .map_err(decoded)?
                    .scope()
                    .namespace_id
            }
            Kind::SpaceCreate => {
                bodies::decode_space_create(body)
                    .map_err(decoded)?
                    .namespace_id
            }
            Kind::SpaceDelete => {
                bodies::decode_space_delete(body)
                    .map_err(decoded)?
                    .namespace_id
            }
            // The one body that names its namespace by name. The registry is
            // the same one the live upload interned it in, and it is on the
            // shard store, so it is readable before any namespace store is.
            Kind::SchemaUpdate => {
                let schema = bodies::decode_schema_update(body).map_err(decoded)?;
                let rtxn = self.stores.shared().read_txn().map_err(|error| {
                    unreadable(format!("shard store read transaction: {error}"))
                })?;
                brain_metadata::namespace::namespace_lookup_by_name(&rtxn, &schema.namespace)
                    .map_err(|error| unreadable(format!("namespace registry read: {error}")))?
                    .ok_or_else(|| {
                        unreadable(format!(
                            "the schema namespace {:?} is not interned on this shard",
                            schema.namespace
                        ))
                    })?
                    .raw()
            }
            other => {
                return Err(unreadable(format!(
                    "record kind {other:?} carries a phase body this build does not route; \
                     replaying it into the shard store would write durable state where no \
                     tenant read resolves"
                )));
            }
        };
        Ok(brain_core::NamespaceId::from(raw))
    }
}

// ---------------------------------------------------------------------------
// Public spawn entry point
// ---------------------------------------------------------------------------

#[derive(Default)]
struct ShardBootSummary {
    arena_capacity: u64,
    arena_used: u64,
    memory_hnsw: usize,
    entity_hnsw: usize,
    lexical_indexes: usize,
    lexical_initialised: usize,
    lexical_rebuilt: usize,
    lexical_readiness: tantivy_recovery::LexicalReadiness,
    space_records_repaired: usize,
    wal_replayed: u64,
    wal_skipped: u64,
    wal_discarded: u64,
    wal_replay_ms: u64,
    replay_floor_bytes_per_sec: u64,
    checkpoint_wal_bytes: u64,
    next_lsn: u64,
    workers: usize,
    init_ms: u64,
}

enum BootIndex {
    Entity,
}

impl ShardBootSummary {
    fn record_wal(
        &mut self,
        report: Option<&brain_storage::recovery::RecoveryReport>,
        next_lsn: u64,
    ) {
        if let Some(report) = report {
            self.wal_replayed = report.records_replayed;
            self.wal_skipped = report.records_skipped;
            self.wal_discarded = report.records_discarded;
        }
        self.next_lsn = next_lsn;
    }

    /// Zero floor and threshold mean no boot has measured a replay yet.
    fn record_replay(&mut self, elapsed: std::time::Duration, replay: ReplayBudget) {
        self.wal_replay_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
        let floor = replay
            .measured()
            .map_or(0.0, |rate| rate.floor_bytes_per_sec());
        // `as` saturates and truncates, which reports at or under the floor.
        self.replay_floor_bytes_per_sec = floor as u64;
        self.checkpoint_wal_bytes = brain_core::bounds::checkpoint_interval(
            floor,
            replay.budget(),
            brain_core::bounds::CheckpointOverrun::NONE,
        )
        .wal_bytes();
    }

    fn record_arena(&mut self, arena: &ArenaFile, allocator: &SlotAllocator) {
        self.arena_capacity = arena.capacity_slots();
        self.arena_used = allocator.used_count();
    }

    fn record_lexical(&mut self, recovery: &tantivy_recovery::RecoverySummary) {
        self.lexical_indexes = recovery.index_count();
        self.lexical_initialised = recovery.initialised_count();
        self.lexical_rebuilt = recovery.rebuilt_count();
        self.lexical_readiness = recovery.readiness();
        self.space_records_repaired = recovery.records_repaired_count();
    }

    fn record_runtime(&mut self, memory_hnsw: usize, workers: usize) {
        self.memory_hnsw = memory_hnsw;
        self.workers = workers;
    }

    fn finish(&mut self, init_started: std::time::Instant) {
        self.init_ms = init_started.elapsed().as_millis() as u64;
    }

    fn record_index(&mut self, index: BootIndex, result: Result<usize, String>) {
        let (name, count) = match index {
            BootIndex::Entity => ("entity HNSW", &mut self.entity_hnsw),
        };
        match result {
            Ok(indexed) => *count = indexed,
            Err(e) => {
                error!(index = name, error = %e, "startup rebuild failed; capability degraded")
            }
        }
    }

    fn log_index_recovery(index: &str, rows: u64, reason: &dyn std::fmt::Display) {
        if rows > 0 {
            warn!(index, rows, %reason, "index recovery applied");
        } else {
            debug!(index, rows, %reason, "index recovery found no rows");
        }
    }

    fn log(&self) {
        info!(
            arena_capacity = self.arena_capacity,
            arena_used = self.arena_used,
            memory_hnsw = self.memory_hnsw,
            entity_hnsw = self.entity_hnsw,
            lexical_indexes = self.lexical_indexes,
            lexical_initialised = self.lexical_initialised,
            lexical_rebuilt = self.lexical_rebuilt,
            lexical_memory_ready = self.lexical_readiness.memory_ready(),
            lexical_statements_ready = self.lexical_readiness.statements_ready(),
            lexical_empty_generations = self.lexical_readiness.deferred_empty(),
            lexical_custody_faults = self.lexical_readiness.custody_faults(),
            lexical_authentication_faults = self.lexical_readiness.authentication_faults(),
            lexical_records_faults = self.lexical_readiness.records_faults(),
            space_records_repaired = self.space_records_repaired,
            wal_replayed = self.wal_replayed,
            wal_skipped = self.wal_skipped,
            wal_discarded = self.wal_discarded,
            wal_replay_ms = self.wal_replay_ms,
            replay_floor_bytes_per_sec = self.replay_floor_bytes_per_sec,
            checkpoint_wal_bytes = self.checkpoint_wal_bytes,
            next_lsn = self.next_lsn,
            workers = self.workers,
            init_ms = self.init_ms,
            "shard ready"
        );
    }
}

struct ShardShutdownSummary {
    lexical: tantivy_recovery::LexicalReadiness,
    scheduler_drained: bool,
    duration_ms: u64,
}

impl ShardShutdownSummary {
    fn log(&self) {
        info!(
            duration_ms = self.duration_ms,
            scheduler_drained = self.scheduler_drained,
            boot_lexical_memory_ready = self.lexical.memory_ready(),
            boot_lexical_statements_ready = self.lexical.statements_ready(),
            boot_lexical_empty_generations = self.lexical.deferred_empty(),
            boot_lexical_custody_faults = self.lexical.custody_faults(),
            boot_lexical_authentication_faults = self.lexical.authentication_faults(),
            boot_lexical_records_faults = self.lexical.records_faults(),
            "shard stopped"
        );
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WalReplyDisposition {
    OutsideMetadata,
    MayAbandon,
    MustReplay,
}

/// The transaction a routed native request reads through, and what its
/// reader serves: a buffered FORGET, LINK or UNLINK checks its transaction's
/// authority, and a transactional RECALL queries the transaction's
/// generation. Every other route reads through no transaction.
fn native_transaction_reader(
    route: &brain_ops::NativeRoute,
) -> Option<([u8; 16], space_operations::TransactionReaderPurpose)> {
    use brain_ops::{NativeRoute, OwnerRequest};
    use space_operations::TransactionReaderPurpose::{Authority, Query};

    match route {
        NativeRoute::Transaction(body) => match body {
            RequestBody::Forget(request) => request.txn_id.map(|id| (id, Authority)),
            RequestBody::Link(request) => request.txn_id.map(|id| (id, Authority)),
            RequestBody::Unlink(request) => request.txn_id.map(|id| (id, Authority)),
            _ => unreachable!("only exact transaction members route here"),
        },
        NativeRoute::Owner(OwnerRequest::Recall(request)) if request.event_operator.is_none() => {
            request.txn_id.map(|id| (id, Query))
        }
        NativeRoute::Owner(OwnerRequest::Plan(request)) => request.txn_id.map(|id| (id, Query)),
        NativeRoute::Owner(OwnerRequest::Reason(request)) => request.txn_id.map(|id| (id, Query)),
        NativeRoute::Owner(_)
        | NativeRoute::Catalog(_)
        | NativeRoute::Ingress
        | NativeRoute::SpaceRequired
        | NativeRoute::Refused(_) => None,
    }
}

impl WalReplyDisposition {
    fn for_records(records: &[WalRecord]) -> Self {
        if records.is_empty() {
            return Self::OutsideMetadata;
        }
        let mut disposition = Self::MayAbandon;
        for record in records {
            if matches!(
                record.kind,
                WalRecordKind::Reclaim
                    | WalRecordKind::SpaceEncode
                    | WalRecordKind::SpaceTransaction
                    | WalRecordKind::SpaceClaim
                    | WalRecordKind::SpaceDerivation
                    | WalRecordKind::SpaceEdit
                    | WalRecordKind::SpaceUsage
                    | WalRecordKind::SpaceSchema
                    | WalRecordKind::SpaceLink
                    | WalRecordKind::SpaceEntityVectors
                    | WalRecordKind::SpaceRetire
                    | WalRecordKind::SpaceSubjectErase
                    | WalRecordKind::SpaceKeyRotation
                    | WalRecordKind::SpaceConsolidation
                    | WalRecordKind::OperationReceipt
            ) {
                disposition = Self::MustReplay;
            }
        }
        disposition
    }

    fn complete(
        self,
        watermark: &RedbCommittedWatermark,
        reply: flume::Sender<Result<Vec<brain_storage::wal::DurableLsn>, WalSinkError>>,
        outcome: Result<Vec<brain_storage::wal::DurableLsn>, WalSinkError>,
    ) {
        if self != Self::OutsideMetadata {
            if let Ok(lsns) = &outcome {
                if let Some((first, last)) = lsns.first().zip(lsns.last()) {
                    let (first, last) = (first.lsn().raw(), last.lsn().raw());
                    watermark.reserve(first, last);
                    if reply.send(outcome).is_err() && self == Self::MayAbandon {
                        watermark.abandon(first, last);
                    }
                    return;
                }
            }
        }
        let _ = reply.send(outcome);
    }
}

/// A batch the WAL drain enqueued, waiting for its sync before its reply.
struct EnqueuedBatch {
    enqueued: Result<brain_storage::wal::Enqueued, WalSinkError>,
    disposition: WalReplyDisposition,
    reply: flume::Sender<Result<Vec<brain_storage::wal::DurableLsn>, WalSinkError>>,
}

impl EnqueuedBatch {
    /// Await the batch's durability, then reply.
    async fn complete(self, watermark: &RedbCommittedWatermark) {
        let outcome = match self.enqueued {
            Ok(enqueued) => enqueued.durable().await.map_err(wal_sink_error),
            Err(error) => Err(error),
        };
        self.disposition.complete(watermark, self.reply, outcome);
    }
}

/// `From<WalError>` owns the classification: a latched WAL-broken fault
/// becomes `StorageFaulted`, which the wire marks non-retryable. The detail
/// is logged here because the client-facing message carries none of it.
fn wal_sink_error(error: brain_storage::wal::WalError) -> WalSinkError {
    let mapped = WalSinkError::from(error);
    if let WalSinkError::StorageFaulted { detail } = &mapped {
        tracing::error!(
            detail = %detail,
            "shard write-ahead log is terminally faulted; writes fail until this shard \
             process is restarted"
        );
    }
    mapped
}

/// Open the shard's data directory + arena, then launch its `LocalExecutor`
/// on a dedicated OS thread.
pub fn spawn_shard(
    shard_id: ShardId,
    cfg: ShardSpawnConfig,
) -> Result<(ShardHandle, ShardJoiner), ShardError> {
    spawn_shard_with_bounds(shard_id, cfg, brain_core::bounds::active(), None)
}

/// Give the calling shard thread its blocking pool, sized by the bounds in
/// force. The shard closes it with [`brain_blocking::close`] and its drain
/// budget once its teardown has finished.
fn install_blocking_pool() {
    let installed = brain_blocking::install(brain_blocking::Pool::for_current_thread());
    assert!(
        installed.is_ok(),
        "a shard thread starts without a blocking pool"
    );
}

/// Start a shard with its own grant from the boot schema budget.
pub fn spawn_shard_with_schema_budget(
    shard_id: ShardId,
    cfg: ShardSpawnConfig,
    budget: crate::machine::SchemaShardBudget,
) -> Result<(ShardHandle, ShardJoiner), ShardError> {
    spawn_shard_with_bounds(shard_id, cfg, brain_core::bounds::active(), Some(budget))
}

fn configure_shard_metadata(
    metadata: MetadataDb,
    forget_grace: ForgetGrace,
    history_retention: brain_metadata::HistoryRetention,
    statement_maintainers: Option<&Arc<brain_metadata::StatementMaintainers>>,
) -> MetadataDb {
    let metadata = metadata
        .with_forget_grace(forget_grace)
        .with_history_retention(history_retention);
    match statement_maintainers {
        Some(maintainers) => metadata.with_statement_maintainers(Arc::clone(maintainers)),
        None => metadata,
    }
}

fn shard_lexical_indexes(
    dirs: Arc<brain_ops::index::text_indexer::ShardLexicalDirs>,
    bounds: &brain_core::bounds::MachineBounds,
    policy: brain_ops::index::text_indexer::CommitPolicy,
) -> Arc<brain_index::LexicalIndexes> {
    brain_ops::index::text_indexer::lexical_indexes_sized(
        dirs,
        bounds.text_writers_per_shard,
        policy,
    )
}

fn spawn_shard_with_bounds(
    shard_id: ShardId,
    cfg: ShardSpawnConfig,
    bounds: &brain_core::bounds::MachineBounds,
    schema_budget: Option<crate::machine::SchemaShardBudget>,
) -> Result<(ShardHandle, ShardJoiner), ShardError> {
    let init_started = std::time::Instant::now();
    let span = tracing::info_span!("shard", shard_id);
    let _entered = span.enter();
    let executor_span = span.clone();
    let mut summary = ShardBootSummary::default();
    let publication_consumer = brain_core::CacheConsumer::SpacePublicationPageCaches;
    let runtime_memory = match cfg.runtime_memory.clone() {
        Some(memory) => memory,
        None => {
            let bounds = brain_core::bounds::MachineBounds {
                shards: 1,
                ..*bounds
            };
            let memory = crate::machine::reserve_boot_memory(None, &bounds)
                .map_err(|error| ShardError::Spawn(error.to_string()))?;
            ShardRuntimeMemory::from_boot(&memory, 0)
        }
    };
    let publication_cache = PublicationCache::new(
        runtime_memory
            .runtime_envelope(publication_consumer)
            .ok_or_else(|| ShardError::Spawn(format!("missing {publication_consumer} envelope")))?
            .clone(),
    );
    let hype_cleanup = Arc::new(brain_ops::handlers::HypeCleanup::new());
    hype_cleanup
        .ready()
        .map_err(|error| ShardError::Spawn(format!("HyPE cleanup blocking pool: {error}")))?;
    let hype_cleanup_for_shard = Arc::clone(&hype_cleanup);

    // ---- 1. Directory layout ------------------------------------------------
    //
    // `ensure_dirs` mkdir-p's the shard root, `wal/`, and
    // the opaque-body tantivy directories. It's idempotent over
    // existing substrate shards (no-op when present) and bootstraps fresh
    // ones. Typed-graph files (entity snapshots,
    // llm_cache.redb) are created lazily by their owning modules.
    let dir = cfg.data_dir.join(shard_id.to_string());
    brain_storage::ensure_dirs(&dir).map_err(|e| ShardError::dir_create(dir.clone(), e))?;
    let paths = brain_storage::ShardPaths::at(&dir);
    let checkpoint = cfg.checkpoint.clone().unwrap_or_default();
    let receipt_store = Arc::new(brain_metadata::receipt_store::ReceiptStore::open(
        &paths.receipts_db(),
        cfg.receipt_config.capacity,
        cfg.receipt_config.ttl_secs,
        &checkpoint,
    )?);

    // ---- 2. UUID (generate or read existing) -------------------------------
    let uuid_path = paths.shard_uuid();
    let shard_uuid = read_or_generate_uuid(&uuid_path)?;

    // ---- 3. Arena open / create -------------------------------------------
    let arena_path = paths.arena();
    let mut arena = ArenaFile::open(&arena_path, shard_uuid, cfg.arena_initial_capacity_slots)?;
    debug!(
        path = %arena_path.display(),
        capacity = arena.capacity_slots(),
        "arena opened"
    );

    // ---- 4. MetadataDb open + the namespace-store resolver ----------------
    //
    // The shard store holds what is never split by namespace: the namespace
    // name→id registry, the checkpoint rows, the worker checkpoints. It holds
    // no tenant row, and recovery no longer writes one into it.
    //
    // It therefore needs no key material. The replay-only key shims that used
    // to be installed here — a space-key source and a payload-key source, each
    // routing on the namespace a record named, so that a replay into the SHARD
    // store could still seal under the right tenant's key tree — exist only
    // because recovery was handed the wrong store. Each namespace store is
    // keyed with its own namespace's real sources by the resolver below, which
    // also gives a replayed entity phase the `EntityKeys` handle neither shim
    // could carry.
    let metadata_path = paths.metadata_db();
    #[cfg(feature = "telemetry")]
    let metadata_io = Arc::new(brain_metadata::counting_backend::IoCounters::default());
    #[cfg(feature = "telemetry")]
    let metadata = MetadataDb::open_counted(&metadata_path, Arc::clone(&metadata_io), checkpoint)?;
    #[cfg(not(feature = "telemetry"))]
    let metadata = MetadataDb::open_shared(&metadata_path, checkpoint)?;
    let metadata: SharedMetadataDb = Arc::new(configure_shard_metadata(
        metadata,
        cfg.forget_grace,
        cfg.history_retention,
        cfg.statement_maintainers.as_ref(),
    ));

    // The durable binding owns the vector space even when the arena is lost.
    // A surviving arena establishes an absent binding with its original model.
    // A blank arena offered another model is refused before it can be bound.
    let loaded_model_fp = cfg.dispatcher.fingerprint();
    let embedding_model_fp_active = {
        let wtxn = metadata.write_txn().map_err(redb::Error::from)?;
        let bound = {
            let mut table = wtxn
                .open_table(SHARD_MODEL_TABLE)
                .map_err(redb::Error::from)?;
            let current = read_binding(&table).map_err(redb::Error::from)?;
            // Zero-fingerprint dispatchers do not establish a model binding.
            if loaded_model_fp != NO_MODEL {
                let offered = arena.embedding_model_fp_active().unwrap_or(loaded_model_fp);
                if let Some(fp) = decide_bind(current, offered)? {
                    persist_binding(&mut table, fp).map_err(redb::Error::from)?;
                }
            }
            read_binding(&table).map_err(redb::Error::from)?
        };
        wtxn.commit().map_err(redb::Error::from)?;
        match bound {
            BoundModel::Bound(fp) => Some(fp),
            BoundModel::Unbound => None,
        }
    };
    if loaded_model_fp != NO_MODEL {
        if let Some(fp) = embedding_model_fp_active {
            arena.bind_embedding_model(fp)?;
        }
    }
    let fingerprint_hex =
        |fp: [u8; 16]| -> String { fp.iter().map(|byte| format!("{byte:02x}")).collect() };
    match embedding_model_fp_active {
        Some(fp) if fp == loaded_model_fp => {
            debug!(embedding_model_fp = %fingerprint_hex(fp), "shard embedding model");
        }
        Some(fp) => {
            error!(
                stored_embedding_model_fp = %fingerprint_hex(fp),
                loaded_embedding_model_fp = %fingerprint_hex(loaded_model_fp),
                "loaded embedding model is not the one this shard's vectors came from; every \
                 vector-bearing write and every semantic query will be refused until the \
                 original model is restored or the data set is re-ingested"
            );
        }
        None => {}
    }

    // Namespace→store resolution, keyed once here and shared by WAL recovery,
    // the writer, the executor, the lexical rebuild and every derived-index
    // rebuild.
    //
    // One resolver, not two: it caches each database it opens, and a second
    // resolver over the same shard root would try to open the same file again
    // — redb refuses that. Key sources are attached before WAL recovery
    // opens any tenant store.
    //
    // With no key material the resolver keys nothing, and every namespace
    // store it opens refuses every entity write and every space provisioning.
    // That is the state to be in, named at boot rather than discovered on a
    // first write.
    let (stores, quarantine) = {
        let resolver = activate_namespace_stores(
            shard_id,
            &dir,
            metadata.clone(),
            runtime_memory.namespace_store_partition(bounds),
        )?;
        let resolver = match cfg.key_sources.clone() {
            Some(sources) => resolver.with_key_sources(sources),
            None => {
                tracing::error!(
                    target: "brain_server::shard",
                    "no key material is configured: this shard provisions no space, \
                     mints no key and serves no entity graph. Set [keystore] dir and \
                     [keystore] replica_dir.",
                );
                resolver
            }
        };
        let quarantine = Arc::new(quarantine::Quarantine::assess(
            resolver.catalog(),
            cfg.generation_custody.as_deref(),
        ));
        let stores = resolver.with_gate(
            Arc::clone(&quarantine) as Arc<dyn brain_planner::executor::context::StoreGate>
        );
        (stores, quarantine)
    };

    // The LLM extractor cache (`llm_cache.redb`) is opened exactly
    // once per shard — inside the Glommio executor closure below via
    // `llm_setup::build_llm_deps`. redb's lock is process-wide and
    // inode-keyed; pre-opening here and dropping would race the
    // executor's open (the closure runs concurrently with the rest
    // of this function) and produce "Database already open".
    let wal_dir = paths.wal_dir();
    // `ensure_dirs` above already created wal_dir; this assertion documents
    // the precondition for the segment scan below.
    debug_assert!(wal_dir.is_dir(), "ensure_dirs must have created wal/");
    let resident = NonZeroUsize::new(
        brain_core::bounds::space_registry_bounds(bounds, requests_in_flight_for(&cfg))
            .max_resident(),
    )
    .unwrap_or(NonZeroUsize::MIN);
    let replay_started = std::time::Instant::now();
    let (report, allocator, mut reconciled_wal) = space_recovery::ReconciledSpaceWal::reconcile(
        &mut arena,
        paths.clone(),
        shard_uuid,
        &stores,
        &receipt_store,
        cfg.generation_custody.clone(),
        &quarantine,
        resident,
    )?;
    let replay_elapsed = replay_started.elapsed();
    // Records recovery replayed, out of every record it read.
    let replayed_records = report.as_ref().map_or((0, 0), |report| {
        (
            report.records_replayed,
            report.records_replayed
                + report.records_skipped
                + report.records_discarded
                + report.records_held,
        )
    });
    let segments_present = report.is_some();
    let next_lsn_after_recovery = report.as_ref().map_or(1, |report| report.next_lsn);
    // Physical tail the WAL segment must be truncated to before reopening
    // for append — recovery validated it. Passed to
    // `Wal::open_existing` so a crash-left torn tail or never-committed
    // dangling-transaction prefix is dropped rather than appended past.
    let recovered_tail = report.as_ref().and_then(|report| report.tail);
    if let Some(report) = &report {
        debug!(
            records_replayed = report.records_replayed,
            records_skipped = report.records_skipped,
            records_discarded = report.records_discarded,
            records_held = report.records_held,
            next_lsn = report.next_lsn,
            tail_segment_seq = report.tail.map(|tail| tail.segment_seq),
            tail_offset = report.tail.map(|tail| tail.offset),
            "WAL recovery complete"
        );
    }
    summary.record_wal(report.as_ref(), next_lsn_after_recovery);
    summary.record_arena(&arena, &allocator);

    let mut records_repairs = reconciled_wal.take_records_repairs();
    if let Some(custody) = cfg.generation_custody.clone() {
        for (id, address) in quarantine.intact_holds() {
            let Ok(ticket) = quarantine.begin_lift(id) else {
                continue;
            };
            let replayed = space_recovery::replay_held_namespace(
                &stores,
                Arc::clone(&custody),
                &paths,
                shard_uuid,
                id,
                address,
                resident,
                Vec::new(),
            )
            .and_then(|held| {
                let namespace = stores
                    .catalog()
                    .lookup(id)
                    .ok_or_else(|| ShardError::QuarantinedNamespaceMissing(address.to_string()))?;
                quarantine::HeldRecords::remove(&namespace)?;
                Ok((held.replayed, held.records_repairs))
            });
            match replayed {
                Ok((count, repairs)) => {
                    records_repairs.extend(repairs);
                    quarantine.finish_lift(ticket, count);
                }
                Err(error) => quarantine.abort_lift(ticket, &error.to_string()),
            }
        }
    }
    quarantine.report().log();

    // ---- 4b. Lexical registry + recovery --------------------------------
    //
    // Reconcile active records before recovering their lexical indexes.
    // Generations whose records cannot open stay unavailable.
    let generation_custody = Arc::new(
        space_operations::CustodyCache::new(cfg.generation_custody.clone())
            .with_gate(
                Arc::clone(&quarantine) as Arc<dyn brain_planner::executor::context::StoreGate>
            ),
    );
    let lexical_keys = Arc::new(tantivy_recovery::GenerationLexical::new(
        stores.clone(),
        generation_custody.clone(),
        brain_core::bounds::SlotStoreBounds::for_machine(bounds),
    ));
    let lexical_dirs = lexical_keys.dirs();
    let lexical_indexes =
        shard_lexical_indexes(lexical_dirs.clone(), bounds, cfg.index.commit_policy());
    // Every on-disk namespace must finish recovery before it can serve.
    // Catalog entries without directories have no rows to recover.
    let tenant_stores = rebuild::NamespaceSweep::complete(&stores, &dir).map_err(|reason| {
        ShardError::TantivyRecoveryFailed {
            source: tantivy_recovery::RecoveryError::Stores(reason),
        }
    })?;
    let startup_records = reconciled_wal.startup_records(&stores, &generation_custody)?;
    let mut recovery = tantivy_recovery::LexicalRecovery::for_startup(
        &lexical_indexes,
        lexical_dirs.as_ref(),
        &startup_records,
    )
    .with_records_repairs(records_repairs);
    let mut failed: Option<tantivy_recovery::RecoveryError> = None;
    let visited = rebuild::TenantStores::visit(&tenant_stores, &mut |namespace, store| {
        lexical_keys
            .recover(&mut recovery, namespace, store.as_ref())
            .map_err(|error| {
                let text = error.to_string();
                failed = Some(error);
                text
            })
    });
    if let Some(source) = failed {
        return Err(ShardError::TantivyRecoveryFailed { source });
    }
    visited.map_err(|reason| ShardError::TantivyRecoveryFailed {
        source: tantivy_recovery::RecoveryError::Stores(reason),
    })?;
    let lexical_recovery = recovery.finish();
    summary.record_lexical(&lexical_recovery);
    lexical_recovery.log();
    let lexical_repair_faults = lexical_recovery.into_repair_faults();
    // One retriever over the same registry the indexer workers write
    // through, so the read path and the rebuild path share one view of every
    // namespace's indexes.
    let lexical_retriever: Arc<dyn brain_index::LexicalRetriever> = Arc::new(
        brain_index::TantivyLexicalRetriever::new(lexical_indexes.clone()),
    );

    // ---- 5. Spawn the Glommio executor + build the rest of the stack -----
    let (tx, rx) = flume::bounded::<ShardRequest>(cfg.channel_capacity);
    // The connection bridge receives live events and missed-event counts.
    let (events_tx, events_rx) = flume::bounded::<ShardFeedItem>(1024);
    // A shard's executor is schedulable on any core. The alternative,
    // `Placement::Fixed`, was reachable only through a spawn-config field that
    // defaulted to none, that `spawn_shards` never set, and that no
    // configuration key fed, so no deployment could ask for a pinned shard.
    let placement = Placement::Unbound;
    let (permit_tx, permit_rx) = dispatch_permit_channel(requests_in_flight_for(&cfg));
    let space_registry_bounds =
        space_operations::RegistryBounds::for_shard(bounds, requests_in_flight_for(&cfg))
            .with_event_cursor_idle(cfg.event_cursor_idle);
    let vector_budget_bytes = bounds.space_graph_cache_bytes_per_store;
    let dispatch_permits = permit_rx.clone();
    let wal_config = cfg.wal_config;
    let total_shards_for_ops = cfg.total_shards;
    let auto_edge_spawn_cfg_for_closure = cfg.auto_edge.clone();
    let extractor_spawn_cfg_for_closure = cfg.extractor.clone();
    let causal_edge_spawn_cfg_for_closure = cfg.causal_edge.clone();
    let statement_reclaim_spawn_cfg = cfg.statement_reclaim;
    let frame_reclaim_spawn_cfg = cfg.frame_reclaim;
    let frame_reclaim_knobs = cfg.frame_reclaim_knobs;
    let predicate_gc_spawn_cfg = cfg.predicate_gc;
    let supersession_sweeper_spawn_cfg = cfg.supersession_sweeper;
    let ambiguity_resolver_spawn_cfg = cfg.ambiguity_resolver;
    let confidence_sweep_spawn_cfg = cfg.confidence_sweep;
    let llm_cache_sweep_spawn_cfg = cfg.llm_cache_sweep;
    let extractor_tuning_spawn_cfg = cfg.extractor_tuning;
    let classifier = cfg.classifier;
    let index_spawn_cfg = cfg.index;
    let maintenance_worker_configs = cfg.maintenance_worker_configs;
    let boot_replay_budget = cfg.boot_replay_budget;
    let forget_grace = cfg.forget_grace;
    let list_visit_budget = cfg.list_visit_budget;
    let ivf_recall_target = cfg.ivf_recall_target;
    let live_worker_intervals = cfg.live_worker_intervals;

    // ---- Cross-encoder (rerank) capability gate ----------------------------
    //
    // Loaded outside the Glommio executor so failures map to a clean
    // `ShardError::CrossEncoderInitFailed` instead of an in-closure panic.
    // The `Arc<CrossEncoder>` is then cloned into the closure and lives
    // on `OpsContext` via `CrossEncoderSlot::Enabled`. When the operator
    // turns rerank off in config, the slot is `Disabled` and recall orders
    // by RRF alone — `GET_CAPABILITIES` carries `rerank: false`, which is
    // how a client learns whether the results it holds were reranked.
    #[cfg(feature = "rerank")]
    let cross_encoder_slot: brain_ops::CrossEncoderSlot = if cfg.rerank.enabled {
        match brain_rerank::try_load() {
            Ok(Some(encoder)) => {
                tracing::info!(
                    target: "brain_server::shard",
                    "cross-encoder loaded; rerank capability online",
                );
                // Move the encoder onto its own thread: the forward
                // pass is heavy CPU work that must not block the shard
                // core. The shard awaits scores over a channel instead.
                brain_ops::CrossEncoderSlot::Enabled(Arc::new(brain_rerank::RerankService::spawn(
                    encoder,
                )))
            }
            Ok(None) => {
                // Operator left `rerank.enabled = true` but no model
                // is on disk. We treat this as a misconfiguration —
                // an opt-in rerank request would silently fall back
                // to RRF otherwise, and the operator wouldn't notice
                // the rerank capability is dead.
                return Err(ShardError::CrossEncoderInitFailed(
                    "no cross-encoder model found (set BRAIN_RERANK_MODEL_DIR to its \
                     directory); set [rerank] enabled = false to opt out explicitly"
                        .to_string(),
                ));
            }
            Err(err) => {
                return Err(ShardError::CrossEncoderInitFailed(format!(
                    "cross-encoder load failed: {err}",
                )));
            }
        }
    } else {
        brain_ops::CrossEncoderSlot::Disabled
    };
    #[cfg(not(feature = "rerank"))]
    let cross_encoder_for_closure = if cfg.rerank.enabled {
        return Err(ShardError::CrossEncoderInitFailed(
            "rerank.enabled requires a build with the rerank feature".into(),
        ));
    } else {
        brain_ops::CrossEncoderSlot::Disabled
    };
    #[cfg(feature = "rerank")]
    let cross_encoder_for_closure = cross_encoder_slot;

    // Extraction is always-on. All three tiers materialise
    // unconditionally — extraction populates the typed graph that reads
    // fuse, so a shard serving with extraction off would return incoherent
    // graph-backed reads. A materialiser init error surfaces as
    // `ShardError::ExtractorInitFailed` (hard spawn failure); a tier whose
    // dep (classifier model / LLM client) is absent materialises degraded and
    // emits `SkippedDisabled` audit rows rather than failing to spawn.
    // The extraction pipeline (worker + queue drain) is always provisioned:
    // extraction is a non-configurable always-on capability.
    let extractor_pipeline_enabled = true;
    // Provider credentials / model overrides for the LLM extractor
    // tier, resolved env-first / config-fallback inside the closure.
    let llm_config_for_closure = cfg.llm.clone();
    // Construct the AutoEdge / Extractor metric handles up-front so we
    // can both stash them on `ShardHandle` (for /metrics exposition)
    // and inject them into the writer + worker (so both sides bump
    // the same atomics). `None` when the worker is disabled in
    // spawn config — exposition simply skips that family.
    let auto_edge_metrics_for_handle: Option<Arc<brain_ops::AutoEdgeMetrics>> =
        if cfg.auto_edge.enabled {
            Some(Arc::new(brain_ops::AutoEdgeMetrics::new()))
        } else {
            None
        };
    let extractor_metrics_for_handle: Option<Arc<brain_ops::ExtractorMetrics>> =
        if extractor_pipeline_enabled {
            Some(Arc::new(brain_ops::ExtractorMetrics::new()))
        } else {
            None
        };
    let causal_edge_metrics_for_handle: Option<Arc<brain_ops::CausalEdgeMetrics>> =
        if cfg.causal_edge.enabled {
            Some(Arc::new(brain_ops::CausalEdgeMetrics::new()))
        } else {
            None
        };
    let auto_edge_metrics_for_closure = auto_edge_metrics_for_handle.clone();
    let extractor_metrics_for_closure = extractor_metrics_for_handle.clone();
    let causal_edge_metrics_for_closure = causal_edge_metrics_for_handle.clone();
    let space_consolidation_metrics_for_handle =
        Arc::new(brain_workers::workers::space_consolidation::ConsolidationMetrics::new());
    let space_consolidation_metrics_for_closure =
        Arc::clone(&space_consolidation_metrics_for_handle);
    // LLM cache sweep metrics are always constructed: whether the
    // sweeper actually runs depends on `OpsContext.llm_cache` (set
    // inside the executor closure once `build_llm_deps` completes),
    // and we want `/metrics` exposition wired even for "cache
    // configured but no rows swept yet" shards.
    let llm_cache_sweep_metrics_for_handle: Arc<brain_ops::LlmCacheSweepMetrics> =
        Arc::new(brain_ops::LlmCacheSweepMetrics::new());
    let llm_cache_sweep_metrics_for_closure = llm_cache_sweep_metrics_for_handle.clone();
    // Confidence sweep metrics are exposed for every shard.
    let confidence_sweep_metrics_for_handle: Arc<brain_ops::ConfidenceSweepMetrics> =
        Arc::new(brain_ops::ConfidenceSweepMetrics::new());
    let confidence_sweep_metrics_for_closure = confidence_sweep_metrics_for_handle.clone();
    // Read-path metric families are unconditionally constructed: recall
    // runs on every shard. One `Arc` is injected into the shard's
    // `OpsContext` (the RECALL handler records into it) and the twin is
    // stashed on `ShardHandle` for `/metrics` exposition.
    let retriever_metrics_for_handle: Arc<brain_ops::RetrieverMetrics> =
        Arc::new(brain_ops::RetrieverMetrics::new());
    let retriever_metrics_for_closure = retriever_metrics_for_handle.clone();
    let query_metrics_for_handle: Arc<brain_ops::QueryMetrics> =
        Arc::new(brain_ops::QueryMetrics::new());
    let query_metrics_for_closure = query_metrics_for_handle.clone();
    // The write path's family is built out here for the same reason:
    // the writer itself lives inside the executor closure, so the
    // `/metrics` side needs its own `Arc` to the same counters.
    let writer_metrics_for_handle: Arc<brain_ops::WriterMetrics> =
        Arc::new(brain_ops::WriterMetrics::new());
    let writer_metrics_for_closure = writer_metrics_for_handle.clone();
    // Clone the process-wide dispatcher and cue cache into the executor
    // closure. Both are built once at startup and shared across every shard,
    // so one cue cache and one bound vector space serve them all no matter
    // how many spawn.
    let dispatcher_for_closure = cfg.dispatcher.clone();
    let cue_cache_for_closure = cfg.cue_cache.clone();
    let query_embed_hedge = cfg.query_embed_hedge;
    let write_embed_hedge = cfg.write_embed_hedge;
    let cue_cache_for_handle = cfg.cue_cache.clone();
    let embedding_identity_for_closure = cfg.embedding_identity.clone();
    // `IndexParams` is `Copy`, so the move-closure gets its own copy.
    let index_params_for_closure = cfg.index_params;
    let pending_capacity_for_closure = cfg.pending_capacity;
    let wal_dir_for_executor = wal_dir.clone();
    let metadata_path_for_executor = metadata_path.clone();
    let snapshots_root_for_executor = dir.join(brain_storage::layout::SNAPSHOTS_DIR);
    // The shard dir is also home to the per-shard LLM
    // extractor response cache (`<shard_dir>/llm_cache.redb`).
    let shard_dir_for_executor = dir.clone();
    // The lexical registry is built above and propagated into the closure.
    // The closure cannot downgrade lexical retrieval to `None`.
    let lexical_indexes_for_closure = lexical_indexes.clone();
    let lexical_retriever_for_closure = lexical_retriever.clone();
    // Registry + shard dir, captured for the shard's hot per-namespace
    // rebuild (`do_rebuild_tantivy`).
    let lexical_indexes_for_shard = lexical_indexes.clone();
    let quarantine_lift = QuarantineLift {
        quarantine: Arc::clone(&quarantine),
        custody: cfg.generation_custody.clone(),
        shard_uuid,
        resident,
    };
    let shard_root_for_closure = dir.clone();
    let stores_for_closure = stores.clone();
    let space_link_policy = cfg.space_link_policy;
    let derivation_backlog = space_operations::SpaceDerivationBacklog::default();
    let derivation_backlog_for_closure = derivation_backlog.clone();
    // The executor reports WAL open errors and signals success when the shard is ready.
    let (shard_ready_tx, shard_ready_rx) = flume::bounded::<Result<(), ShardError>>(1);
    #[cfg(feature = "telemetry")]
    let (span_ready_for_shard, span_ready) = flume::bounded(1);
    let blocking_drain = cfg.blocking_drain;
    let run_shard = move || {
        install_blocking_pool();
        let run = async move {
            // Build per-shard HNSW; tombstones rebuilt by HnswMaintenanceWorker.
            let (hnsw_shared, hnsw_writer) = SharedHnsw::new_with_pending_capacity(
                index_params_for_closure,
                pending_capacity_for_closure,
            )
            .expect("SharedHnsw::new_with_pending_capacity");
            let dispatcher: Arc<dyn Dispatcher> = dispatcher_for_closure;
            // Per-shard EntityHnswIndex. Read by the extractor's
            // resolver Tier 3b (embedding tie-break) and written by
            // the resolver itself on every new entity create. In-
            // memory only — on restart the index reseeds via the
            // resolver's tier-4 path the first time each surface
            // form is re-extracted.
            let entity_hnsw_for_shard: Arc<parking_lot::RwLock<EntityHnswIndex>> =
                Arc::new(parking_lot::RwLock::new(
                    EntityHnswIndex::new(EntityHnswParams::default())
                        .expect("EntityHnswIndex::new"),
                ));
            // The semantic retriever shares the shard memory graph.
            let semantic_retriever_concrete =
                brain_ops::index::semantic_retriever::BrainSemanticRetriever::new(
                    dispatcher.clone(),
                    hnsw_shared.clone(),
                    None,
                    stores_for_closure.clone(),
                );
            // A cue embedded by any model other than the redb binding
            // is refused before any index is read.
            let semantic_retriever_concrete = match embedding_model_fp_active {
                Some(fp) => semantic_retriever_concrete.with_active_model_fp(fp),
                None => semantic_retriever_concrete,
            };
            let semantic_retriever_concrete = Arc::new(semantic_retriever_concrete);
            let semantic_retriever_for_ops: Arc<dyn brain_index::SemanticRetriever> =
                semantic_retriever_concrete;
            // Per-shard graph retriever. Reads the entity / relation /
            // statement redb tables of the namespace the request carries,
            // resolved per walk from the store set rather than from one
            // handle, so a walk never answers out of a tenant it was not
            // scoped to.
            let graph_retriever_for_ops: Arc<dyn brain_index::GraphRetriever> =
                Arc::new(brain_ops::index::graph_retriever::BrainGraphRetriever::new(
                    stores_for_closure.clone(),
                ));
            // Per-shard writer wraps metadata + hnsw_writer. The
            // Memory ids carry tenant and slot identity; LINK, UNLINK, and
            // FORGET execute on the request space's shard.
            //
            // The shared `event_bus` is also handed to OpsContext
            // below so the writer's commit-time publishes land on
            // the same bus the SubscriptionRegistry listens on —
            // without this link, SUBSCRIBE clients silently see
            // zero events.
            let event_bus = Arc::new(brain_ops::subscribe::EventBus::default());
            // The writer and the resident owner share one WAL sink. The
            // receiver stays on the shard executor with the open WAL.
            let (wal_sink, wal_drain_rx) = brain_ops::writer::channel_wal_sink();
            let receipt_wal: Arc<dyn brain_ops::writer::WalSink> = wal_sink.clone();

            // Per-shard AutoEdgeWorker channel. The sender
            // lives on the writer; the worker (registered below in
            // register_phase8_workers) drains the receiver when work arrives.
            // We construct the channel here so the
            // writer can be stamped before being wrapped in
            // `Arc<dyn WriterHandle>` (the trait surface intentionally
            // doesn't expose the sender setter).
            let auto_edge_spawn_cfg = auto_edge_spawn_cfg_for_closure.clone();
            let (auto_edge_sender, auto_edge_receiver) = if auto_edge_spawn_cfg.enabled {
                let (tx, rx) = flume::bounded::<brain_ops::AutoEdgeEnqueue>(
                    auto_edge_spawn_cfg.channel_capacity.max(1),
                );
                (Some(tx), Some(rx))
            } else {
                (None, None)
            };

            // Per-shard ExtractorWorker channel. Provisioned iff the extraction
            // pipeline is enabled (≥1 tier on) — no tiers means no channel, no
            // worker, no overhead. The writer stores the Sender; the Receiver
            // moves into the worker we register below.
            let extractor_spawn_cfg = extractor_spawn_cfg_for_closure.clone();
            let (extractor_sender, extractor_receiver) = if extractor_pipeline_enabled {
                let (tx, rx) = flume::bounded::<brain_ops::ExtractorEnqueue>(
                    extractor_spawn_cfg.channel_capacity.max(1),
                );
                (Some(tx), Some(rx))
            } else {
                (None, None)
            };

            // Per-shard CausalEdgeWorker channel. Driven by
            // the ExtractorWorker (statement-create post-commit), not
            // the encode-time writer. The channel is created here so
            // the extractor can be stamped with the sender before
            // worker registration moves the receiver into the worker.
            let causal_edge_spawn_cfg = causal_edge_spawn_cfg_for_closure.clone();
            let (causal_edge_sender, causal_edge_receiver) = if causal_edge_spawn_cfg.enabled {
                let (tx, rx) = flume::bounded::<brain_ops::CausalEdgeEnqueue>(
                    causal_edge_spawn_cfg.channel_capacity.max(1),
                );
                (Some(tx), Some(rx))
            } else {
                (None, None)
            };

            // Materialise the persisted `EXTRACTORS_TABLE`
            // rows (seeded by the system-schema bootstrap at
            // MetadataDb::open) into a runtime ExtractorRegistry.
            //
            // The LLM-tier deps the materializer needs: the per-namespace
            // credential resolver over Brain's credential store, and the
            // per-shard `llm_cache.redb`. Both slots default to `None` so a
            // shard started without either stays usable for writes.
            // The shard's own view over the namespaces it holds. A
            // namespace's credentials are in that namespace's directory,
            // named through this shard's registry and catalog, so the view
            // answers for the namespaces this shard owns and for no others.
            // Opened before the resolver, which reads through it.
            let llm_credentials_for_ops = llm_config_for_closure.credentials.as_ref().map(|c| {
                c.open_for_shard(
                    stores_for_closure.shared().clone(),
                    stores_for_closure.catalog().clone(),
                )
            });
            let llm_deps =
                llm_setup::build_llm_deps(&shard_dir_for_executor, &llm_config_for_closure);
            // Every model-backed stage resolves its credential per namespace,
            // so a shard with no credential store has none of them. Writes
            // still land and the non-model derivation stages still run.
            if llm_deps.resolver.is_none() {
                tracing::warn!(
                    target: "brain_server::shard",
                    "no LLM credential store wired; LLM extraction, entity \
                     disambiguation and space consolidation are off. Writes still \
                     land and the non-model derivation stages still run",
                );
            }
            let llm_cache_for_ops = llm_deps.cache.clone();
            // Same resolver the LLM extractor tier uses, handed to the ops
            // layer so ENCODE can reject a namespace with no provider key at
            // the door instead of acking a write it cannot ground.
            let llm_resolver_for_ops = llm_deps.resolver.clone();
            let entity_disambiguator_for_worker = llm_deps.disambiguator;
            // Tantivy is opened (and any post-recovery rebuilds run)
            // before the executor closure spawns — see "Tantivy open
            // + recovery" above. We just consume the pre-built handle
            // here. `IndexStatus::NeedsRebuild` is *not* a spawn
            // failure: the maintenance worker handles steady-state
            // rebuilds while the live indexes keep serving reads.
            let lexical_indexes_for_ops = lexical_indexes_for_closure;

            let ShardClassifier {
                config: classifier_config,
                model: classifier_model,
                lanes: classifier_lanes,
            } = classifier;
            let classifier_offload = Arc::new(if classifier_lanes == 0 {
                GlommioClassifierOffload::default()
            } else {
                GlommioClassifierOffload::with_lane_count(classifier_lanes)
            });
            let materialize_deps = brain_extractors::MaterializeDeps {
                classifier_model,
                classifier_offload: Some(classifier_offload.clone()),
                credential_resolver: llm_deps.resolver,
                llm_cache: llm_deps.cache,
                llm_max_tokens: llm_deps.max_tokens,
            };
            let extractor_registry = {
                let rtxn = metadata
                    .read_txn()
                    .expect("read_txn after MetadataDb::open");
                let defs =
                    brain_metadata::extractor_list(&rtxn).expect("extractor_list at shard startup");
                drop(rtxn);

                let (registry, errors) =
                    brain_extractors::build_registry_from_definitions(&defs, &materialize_deps);
                if !errors.is_empty() {
                    // An extractor tier that fails to materialise is a hard
                    // spawn failure, not a silent degrade: a shard serving
                    // with a quietly-missing tier returns wrong audit status
                    // on every ENCODE and hides the misconfiguration.
                    // Fail-stop, the same convention the classifier-model load
                    // above uses.
                    let detail = errors
                        .iter()
                        .map(|(id, err)| format!("extractor {}: {err}", id.raw()))
                        .collect::<Vec<_>>()
                        .join("; ");
                    panic!(
                        "enabled extractor tier(s) failed to initialise at shard spawn: {detail}"
                    );
                }
                registry
            };

            // Spawn the per-shard text indexer drain
            // tasks and install their dispatchers. The writer holds
            // the memory dispatcher so single-op ENCODE and TXN
            // batches share one dispatch point; OpsContext also
            // carries it so FORGET (which doesn't go through the
            // writer's post-commit hook) can tombstone the row.
            // Held (not detached) so `shard_main_loop` can flush the
            // lexical indexes before the executor drops pending tasks.
            let mut __memory_text_task: Option<(flume::Sender<()>, glommio::Task<()>)> = None;
            let mut __statement_text_task: Option<(flume::Sender<()>, glommio::Task<()>)> = None;
            let mut __statement_vector_task: Option<(flume::Sender<()>, glommio::Task<()>)> = None;
            let mut __memory_vector_task: Option<(flume::Sender<()>, glommio::Task<()>)> = None;
            // Control-plane senders for the hot tantivy rebuild.
            let mut __memory_text_control: Option<
                flume::Sender<brain_ops::index::text_indexer::IndexerControl>,
            > = None;
            let mut __statement_text_control: Option<
                flume::Sender<brain_ops::index::text_indexer::IndexerControl>,
            > = None;
            let (memory_repair_tx, memory_repair_rx) = flume::bounded(1);
            let lexical_updates = {
                let policy = index_spawn_cfg.commit_policy();

                let memory_dispatcher = {
                    let (dispatcher, receiver) =
                        brain_ops::index::text_indexer::MemoryTextDispatcher::default_channel();
                    let (stop_tx, stop_rx) = flume::bounded::<()>(1);
                    // Control channel is unbounded-ish (cap 4): the rebuild
                    // sends at most a Quiesce then a Resume at a time.
                    let (control_tx, control_rx) =
                        flume::bounded::<brain_ops::index::text_indexer::IndexerControl>(4);
                    let task =
                        brain_ops::index::text_indexer::memory::spawn_memory_text_indexer_local(
                            lexical_indexes_for_ops.clone(),
                            receiver,
                            policy,
                            stop_rx,
                            control_rx,
                            memory_repair_tx,
                        );
                    __memory_text_task = Some((stop_tx, task));
                    __memory_text_control = Some(control_tx);
                    Some(Arc::new(dispatcher))
                };

                let statement_dispatcher = {
                    let (dispatcher, receiver) =
                        brain_ops::index::text_indexer::StatementTextDispatcher::default_channel();
                    let (stop_tx, stop_rx) = flume::bounded::<()>(1);
                    let (control_tx, control_rx) =
                        flume::bounded::<brain_ops::index::text_indexer::IndexerControl>(4);
                    let task = brain_ops::index::text_indexer::statement::spawn_statement_text_indexer_local(
                        lexical_indexes_for_ops.clone(),
                        receiver,
                        policy,
                        stop_rx,
                        control_rx,
                        dispatcher.ready().clone(),
                    );
                    __statement_text_task = Some((stop_tx, task));
                    __statement_text_control = Some(control_tx);
                    Some(Arc::new(dispatcher))
                };

                brain_ops::index::text_indexer::LexicalUpdates::new(
                    memory_dispatcher,
                    statement_dispatcher,
                )
            };

            // Per-shard redb-committed-LSN watermark. The writer advances
            // it after each successful `wtxn.commit()`; the snapshot
            // source reads the SAME handle for `CHECKPOINT_END.durable_lsn`
            // (see `ShardSnapshotSource`). Seed it to the post-recovery
            // committed tail: recovery replays every WAL record up to
            // `next_lsn - 1` into redb and commits, so that LSN is durable
            // in metadata at boot. A fresh shard seeds 0.
            let redb_committed_watermark = brain_ops::RedbCommittedWatermark::sealed_through(
                next_lsn_after_recovery.saturating_sub(1),
            );

            // The one resolver, built before tantivy recovery and moved in
            // here. Not rebuilt: a second resolver over the same shard root
            // would re-open files this one already holds, which redb refuses.
            let stores = stores_for_closure;
            let holds_generation_custody = generation_custody.sources().is_some();
            let stats_consumer = brain_core::CacheConsumer::StatsRebuildScans;
            let Some(stats_envelope) = runtime_memory.runtime_envelope(stats_consumer).cloned()
            else {
                if shard_ready_tx
                    .send(Err(ShardError::Spawn(format!(
                        "missing {stats_consumer} envelope"
                    ))))
                    .is_err()
                {
                    tracing::debug!("shard readiness receiver closed");
                }
                return;
            };
            let span = tracing::Span::current();
            let stats_scans = brain_blocking::spawn(move || {
                span.in_scope(|| {
                    crate::machine::StatsScanExecutor::new(
                        stats_envelope,
                        brain_core::bounds::active(),
                    )
                })
            })
            .await;
            let stats_scans = match stats_scans {
                Ok(executor) => Arc::new(executor),
                Err(error) => {
                    if shard_ready_tx
                        .send(Err(ShardError::SpaceRegistry(error.to_string())))
                        .is_err()
                    {
                        tracing::debug!("shard readiness receiver closed");
                    }
                    return;
                }
            };
            let space_operations = space_operations::SpaceOperations::with_shared_custody(
                stores.clone(),
                generation_custody,
                wal_sink.clone(),
                redb_committed_watermark.clone(),
                space_registry_bounds,
                Some(reconciled_wal),
                lexical_repair_faults,
                stats_scans.clone(),
            )
            .and_then(|operations| operations.with_history_retention(cfg.history_retention))
            .map(|operations| {
                let operations = operations
                    .with_forget_grace(forget_grace)
                    .with_list_visit_budget(space_operations::ListVisitBudget::new(
                        list_visit_budget,
                    ))
                    .with_vector_budget(vector_budget_bytes)
                    .with_ivf_recall_target(ivf_recall_target)
                    .with_statement_vectors(cfg.statement_vectors.clone())
                    .with_memory_inspect_max_rows(cfg.memory_inspect_max_rows);
                match schema_budget {
                    Some(budget) => operations.with_schema_budget(budget),
                    None => operations,
                }
            });
            let space_operations = match space_operations {
                Ok(space_operations) => space_operations,
                Err(error) => {
                    let span = tracing::Span::current();
                    brain_blocking::spawn(move || span.in_scope(|| drop(stats_scans))).await;
                    if shard_ready_tx
                        .send(Err(ShardError::SpaceRegistry(error.to_string())))
                        .is_err()
                    {
                        tracing::debug!("shard readiness receiver closed");
                    }
                    return;
                }
            };
            drop(stats_scans);
            #[cfg(feature = "wal-crash-test-hooks")]
            let space_operations =
                space_operations.with_wal_sync_marker(cfg.wal_sync_marker.clone());
            let space_operations = Arc::new(
                space_operations
                    .with_lexical_updates(lexical_updates.clone())
                    .with_lexical_reader(lexical_retriever_for_closure.clone())
                    .with_events(event_bus.clone())
                    .with_derivation_backlog(derivation_backlog_for_closure),
            );
            space_operations.rebuild_derivation_backlog().await;

            let mut real_writer = RealWriterHandle::new_with_hype_cleanup(
                stores.clone(),
                hnsw_writer,
                Arc::clone(&hype_cleanup_for_shard),
            )
            .with_glommio_frame_io()
            .with_event_bus(event_bus.clone())
            .with_wal_sink(wal_sink)
            .with_writer_metrics(writer_metrics_for_closure.clone())
            .with_redb_committed_watermark(redb_committed_watermark.clone());
            // A shard that cannot reserve arena slots refuses to start: handing out slots
            // from the start of the space over live memories overwrites them.
            real_writer.open_slot_run().unwrap_or_else(|e| {
                panic!(
                    "shard {shard_id}: cannot reserve a run of arena slots: {e}. Refusing to \
                     start: a shard that issues slots a live memory already holds overwrites it."
                )
            });
            // Bind the writer to the model committed in redb, so a
            // vector-bearing write carrying any other fingerprint is
            // refused before the WAL append.
            if let Some(fp) = embedding_model_fp_active {
                real_writer.seed_embedding_model(fp);
            }
            if let Some(tx) = auto_edge_sender {
                real_writer.set_auto_edge_sender(tx);
            }
            if let Some(tx) = extractor_sender {
                real_writer.set_extractor_sender(tx);
            }
            if let Some(m) = auto_edge_metrics_for_closure.clone() {
                real_writer.set_auto_edge_metrics(m);
            }
            if let Some(m) = extractor_metrics_for_closure.clone() {
                real_writer.set_extractor_metrics(m);
            }
            real_writer.set_lexical_updates(lexical_updates.clone());
            let real_writer = Arc::new(real_writer);
            let writer: Arc<dyn WriterHandle> = real_writer.clone();
            // Wrap the arena in `Rc<RefCell<…>>` now (rather than after WAL
            // open below) so the by-slot vector source can be built and
            // handed to the ExecutorContext here. Single-threaded executor →
            // sound; the discipline is "drop the borrow before .await", and
            // `arena` isn't touched again before this point.
            let arena_cell = Rc::new(RefCell::new(arena));

            // HTTP backfill control and the scheduler share this shard's
            // resumable worker.
            let backfill_worker = Rc::new(brain_workers::workers::backfill::BackfillWorker::new(
                real_writer.clone(),
                Rc::new(ShardBackfillOwner(space_operations.clone())),
            ));

            let executor_ctx = ExecutorContext::new(
                dispatcher.clone(),
                hnsw_shared.clone(),
                stores.clone(),
                writer,
            )
            // Per-space brute-force retrieval lane: exact cosine scan of a
            // small single-space query's own arena vectors.
            .with_space_vectors(Rc::new(ArenaSpaceVectorSource::new(arena_cell.clone())))
            // Backfill control handle — same Arc registered in the
            // scheduler below.
            .with_backfill_handle(backfill_worker.clone())
            .with_semantic_retriever(semantic_retriever_for_ops.clone());

            // The lexical retriever was constructed alongside the
            // tantivy open above and propagated in here pre-built.
            // Retrieval consumes it via
            // `OpsContext.lexical_retriever`.
            let lexical_retriever_for_ops = lexical_retriever_for_closure;

            // Per-tenant embedding. A namespace that registered its own
            // embedding key embeds every write and every semantic read on it;
            // one that registered none embeds on the operator's. The resolved
            // dispatcher reports this shard's own embedding fingerprint,
            // because the write path stamps that fingerprint on rows it
            // embedded through the tenant's endpoint. A tenant credential
            // needs both a store to read it from and a bound vector space to
            // have been registered against; without either, every tenant
            // embeds on the operator's key.
            let tenant_embedder_for_ops: Option<
                Arc<dyn brain_ops::embed_credential::TenantEmbedderResolver>,
            > = llm_credentials_for_ops
                .clone()
                .zip(embedding_identity_for_closure.clone())
                .zip(llm_config_for_closure.credentials.as_ref())
                .map(|((credentials, bound_identity), deployment)| {
                    Arc::new(self::tenant_embedder::StoreTenantEmbedderResolver::new(
                        credentials,
                        Arc::new(self::credential_resolver::PooledEmbedTransports::over_pool(
                            deployment.provider_pool(),
                        )),
                        bound_identity,
                        dispatcher.fingerprint(),
                        self::tenant_embedder::DEFAULT_TENANT_DISPATCHERS,
                        llm_config_for_closure.egress,
                    ))
                        as Arc<dyn brain_ops::embed_credential::TenantEmbedderResolver>
                });

            let ops = Rc::new(
                OpsContext::new_with_hype_cleanup(
                    executor_ctx,
                    lexical_retriever_for_ops,
                    semantic_retriever_for_ops,
                    graph_retriever_for_ops,
                    Arc::clone(&hype_cleanup_for_shard),
                )
                .with_event_bus(event_bus.clone())
                .with_extractor_registry(extractor_registry)
                .with_classifier_config(classifier_config)
                .with_llm_cache(llm_cache_for_ops)
                .with_llm_credential_resolver(llm_resolver_for_ops)
                .with_llm_credentials(llm_credentials_for_ops)
                .with_tenant_embedder_resolver(tenant_embedder_for_ops)
                .with_cue_cache(cue_cache_for_closure)
                .with_query_embed_hedge(query_embed_hedge)
                .with_write_embed_hedge(write_embed_hedge)
                .with_entity_vector_index(std::sync::Arc::new(
                    self::adapters::ShardEntityVectorIndex::new(entity_hnsw_for_shard.clone()),
                ))
                .with_lexical_updates(lexical_updates)
                .with_cross_encoder(cross_encoder_for_closure)
                .with_recall_metrics(
                    retriever_metrics_for_closure.clone(),
                    query_metrics_for_closure.clone(),
                )
                .with_shard_count(total_shards_for_ops),
            );

            // Fan-out forwards missed-event counts so live subscriptions are
            // told how many events they missed when the shard feed falls behind.
            let __fanout_task = Some(glommio::spawn_local(
                fanout_task(ops.events.receiver(), events_tx.clone()).in_current_span(),
            ));

            // The shard must open its WAL before accepting requests.
            let wal_open_result = if segments_present {
                Wal::open_existing(
                    &wal_dir_for_executor,
                    shard_uuid,
                    next_lsn_after_recovery,
                    recovered_tail.expect("segments present implies a recovered WAL tail"),
                    wal_config,
                )
                .await
            } else {
                Wal::create_with_config(&wal_dir_for_executor, shard_uuid, wal_config).await
            };
            let wal = match wal_open_result {
                Ok(wal) => wal,
                Err(err) => {
                    let _ = shard_ready_tx.send(Err(ShardError::WalInit(err)));
                    return;
                }
            };

            // Wrap the WAL in `Rc<RefCell<…>>` so adapters can share the
            // handle with the main loop. `arena_cell` was wrapped earlier
            // (before the ExecutorContext build). Single-threaded executor →
            // sound; the discipline is "drop the borrow before .await".
            let wal_cell = Rc::new(RefCell::new(Some(wal)));

            // Boot's replay throughput: the log recovery read over the time it
            // took. A restart replays again what boot replayed until the first
            // checkpoint; the replayed records' share of the bytes read
            // estimates it.
            let scanned_bytes = if segments_present {
                wal_cell.borrow().as_ref().map_or(0, Wal::retained_bytes)
            } else {
                0
            };
            let (replay_rate, persisted) =
                replay_rate::record_boot(&shard_dir_for_executor, scanned_bytes, replay_elapsed);
            if let Err(error) = persisted {
                warn!(
                    %error,
                    "the measured replay rate was not persisted; the next boot measures afresh"
                );
            }
            let (replayed, read) = replayed_records;
            let boot_replay_bytes = if read == 0 {
                0
            } else {
                u64::try_from(
                    (u128::from(scanned_bytes) * u128::from(replayed)).div_ceil(u128::from(read)),
                )
                .unwrap_or(scanned_bytes)
            };
            let replay_budget = ReplayBudget::new(boot_replay_budget, replay_rate);
            summary.record_replay(replay_elapsed, replay_budget);

            // WAL drain task: takes every batch the writer's and the space
            // owners' `ChannelWalSink`s send, in channel order, assigns its
            // LSNs and hands it to the group committer without waiting for
            // the sync, so batches from every space on this shard share
            // whichever syncs they reach. A second loop in the same task
            // awaits each batch's durability in the order the batches were
            // enqueued, which is LSN order, and only then replies: no batch
            // is answered before its records are on stable storage. The
            // enqueue borrows the `Rc<RefCell<Option<Wal>>>` it shares with
            // the main loop only while it assigns LSNs; it waits on a sync
            // with that borrow held only across a segment rollover.
            //
            // Closing the channel requires both the writer and the resident
            // owner's sink handles to be released.
            let wal_cell_for_drain = wal_cell.clone();
            let redb_committed_watermark_for_drain = redb_committed_watermark.clone();
            let redb_committed_watermark_for_acks = redb_committed_watermark.clone();
            let wal_drain = async move {
                // Unbounded: what it holds is bounded by the batches the
                // senders' byte budgets admitted.
                let (enqueued_tx, enqueued_rx) = flume::unbounded::<EnqueuedBatch>();
                let enqueue = async move {
                    while let Ok(msg) = wal_drain_rx.recv_async().await {
                        let disposition = WalReplyDisposition::for_records(&msg.records);
                        let enqueued = {
                            let guard = wal_cell_for_drain.borrow();
                            match guard.as_ref() {
                                Some(wal) => {
                                    wal.enqueue_many(msg.records).await.map_err(wal_sink_error)
                                }
                                None => Err(WalSinkError::Disconnected),
                            }
                        };
                        let batch = EnqueuedBatch {
                            enqueued,
                            disposition,
                            reply: msg.reply,
                        };
                        if let Err(flume::SendError(batch)) = enqueued_tx.send(batch) {
                            batch.complete(&redb_committed_watermark_for_drain).await;
                        }
                    }
                };
                let acknowledge = async move {
                    while let Ok(batch) = enqueued_rx.recv_async().await {
                        batch.complete(&redb_committed_watermark_for_acks).await;
                    }
                };
                futures_lite::future::zip(enqueue, acknowledge).await;
            };
            let __wal_drain_task = glommio::spawn_local(wal_drain.in_current_span());

            // Build real worker adapters.
            //
            // The durable metadata store holds the write-time vector for every
            // live memory, so boot and runtime rebuilds enumerate the same source.
            let redb_rebuild_source: Arc<dyn RebuildSource<{ VECTOR_DIM }>> =
                Arc::new(RedbRebuildSource::<{ VECTOR_DIM }>::new(
                    stores.clone(),
                    shard_root_for_closure.clone(),
                ));
            // Keep a clone for the admin `rebuild-ann` route.
            let rebuild_source_for_shard = redb_rebuild_source.clone();
            let source = redb_rebuild_source.clone();

            // Recovery step 6: install the memory graph for the complete durable active set.
            let params = hnsw_shared.params();
            let memory_snapshots_root = snapshots_root_for_executor.clone();
            let recovery_span = tracing::Span::current();
            let outcome = brain_blocking::spawn(move || {
                let _entered = recovery_span.enter();
                clean_interrupted_snapshots(&memory_snapshots_root);
                let (snapshot, snapshot_dir) =
                    load_memory_snapshot(&memory_snapshots_root, shard_uuid, params);
                let started = std::time::Instant::now();
                let scan = source.snapshot_vectors()?;
                let (index, summary) = recover_memory_index(params, snapshot, scan)?;
                let elapsed_ms = started.elapsed().as_millis() as u64;
                Ok::<_, brain_workers::RebuildError>((index, summary, elapsed_ms, snapshot_dir))
            })
            .await;
            let derived_snap_dir = match outcome {
                Ok((index, summary, elapsed_ms, snapshot_dir)) => {
                    let nodes = index.len();
                    hnsw_shared.swap(index);
                    summary.log(nodes, hnsw_shared.epoch(), elapsed_ms);
                    snapshot_dir
                }
                Err(error) => {
                    let _ = shard_ready_tx.send(Err(ShardError::MemoryIndexRecovery {
                        shard_id,
                        source: error,
                    }));
                    return;
                }
            };

            // Restore each derived index from a checkpoint validated against
            // the recovered tenant stores, or rebuild it from those rows.
            summary.record_index(
                BootIndex::Entity,
                self::rebuild::load_or_rebuild_entity_hnsw(
                    &entity_hnsw_for_shard,
                    &tenant_stores,
                    dispatcher.as_ref(),
                    shard_uuid,
                    derived_snap_dir.as_deref(),
                ),
            );
            drop(tenant_stores);

            let source = ShardSnapshotSource::new(
                shard_uuid,
                snapshots_root_for_executor,
                metadata_path_for_executor,
                arena_cell.clone(),
                wal_cell.clone(),
                metadata.clone(),
                stores.clone(),
                hnsw_shared.clone(),
                redb_committed_watermark.clone(),
                self::rebuild::DerivedIndexes {
                    entity: entity_hnsw_for_shard.clone(),
                },
            )
            .await;
            let source = match source {
                Ok(source) => Rc::new(source.with_boot_replay_bytes(boot_replay_bytes)),
                Err(error) => {
                    let _ = shard_ready_tx.send(Err(ShardError::CheckpointSource(error)));
                    return;
                }
            };
            let wal_retention_source: Arc<dyn WalRetentionSource> =
                Arc::new(source.wal_retention_source());
            let snapshot_source: Rc<dyn SnapshotSource> = source.clone();
            let checkpoint_source: Rc<dyn CheckpointSource> = source;
            // Force a durable replay point once the WAL outgrows its bound.
            install_wal_checkpoint_barrier(
                wal_cell
                    .borrow()
                    .as_ref()
                    .expect("a shard's log is live for the whole of its setup"),
                checkpoint_source.clone(),
                redb_committed_watermark.clone(),
            );
            // The cue cache has no age-based prune, so the eviction
            // source is the disabled one.
            let cache_eviction_source: Arc<dyn CacheEvictionSource> =
                Arc::new(DisabledCacheEvictionSource);

            // Spawn the per-shard scheduler + register all background workers.
            let mut scheduler = live_worker_intervals
                .as_ref()
                .map_or_else(WorkerScheduler::new, WorkerScheduler::with_live_intervals);
            register_phase8_workers(
                &mut scheduler,
                ops.clone(),
                &maintenance_worker_configs,
                redb_rebuild_source,
                wal_retention_source,
                snapshot_source.clone(),
                checkpoint_source.clone(),
                cache_eviction_source,
                AccessBoostWorker::new().with_space_source(space_operations.clone()),
                real_writer.clone(),
                Rc::new(ShardSpaceReclaimOwner(space_operations.clone())),
                forget_grace,
                replay_budget,
            )
            .expect("register Phase-8 workers");

            // The scheduler drives active runs through their checkpoints.
            // An idle worker reports zero processed items.
            scheduler
                .register(backfill_worker.clone(), ops.clone())
                .expect("register BackfillWorker");

            // LLM cache sweeper. Registered when enabled AND the shard
            // actually has an LLM cache — without a cache the worker is a
            // no-op, and the operator can opt out via `enabled = false`.
            if llm_cache_sweep_spawn_cfg.enabled && ops.llm_cache.is_some() {
                let sweeper = LlmCacheSweeper::new()
                    .with_interval_secs(llm_cache_sweep_spawn_cfg.interval_secs)
                    .with_metrics(llm_cache_sweep_metrics_for_closure.clone());
                scheduler
                    .register(Rc::new(sweeper), ops.clone())
                    .expect("register LlmCacheSweeper");
            }

            // ConfidenceSweepWorker — periodically re-aggregates the
            // stored confidence on active Statement rows via noisy-OR
            // with kind-specific decay. The query ranker uses this
            // value as a weight, so without the sweep long-running
            // deployments accumulate over-confident stale Facts and
            // Preferences whose evidence has aged out.
            //
            // On by default (low-cost maintenance); operator can opt out via
            // `[workers.confidence_sweep] enabled = false`, which skips
            // registration entirely.
            if confidence_sweep_spawn_cfg.enabled {
                let worker = brain_workers::ConfidenceSweepWorker::new(stores.clone())
                    .with_interval_secs(confidence_sweep_spawn_cfg.interval_secs)
                    .with_metrics(confidence_sweep_metrics_for_closure.clone());
                scheduler
                    .register(Rc::new(worker), ops.clone())
                    .expect("register ConfidenceSweepWorker");
            }

            // StatementReclaimWorker — physically reclaims retracted
            // statement rows (plus their secondary-index + evidence-
            // overflow entries) after the retract grace period. Off by
            // default (`[workers.statement_reclaim] enabled = false`); gated by
            // skip-registration like every other optional worker — a disabled
            // worker is simply not registered. `set_enabled(true)` overrides the
            // worker's own off-by-default so that, once provisioned, it actually
            // runs. Closes the tombstone-grace-then-reclaim loop on the
            // statement side, mirroring slot reclamation for memories.
            if statement_reclaim_spawn_cfg.enabled {
                let worker =
                    brain_workers::workers::statement_reclaim::StatementReclaimWorker::new()
                        .set_enabled(true)
                        .with_grace_seconds(statement_reclaim_spawn_cfg.grace_seconds)
                        .with_period_seconds(statement_reclaim_spawn_cfg.period_seconds);
                scheduler
                    .register(Rc::new(worker), ops.clone())
                    .expect("register StatementReclaimWorker");
            }

            const HISTORY_EXPIRY_ROW_BUDGET: NonZeroUsize = NonZeroUsize::new(256).unwrap();
            let history_expiry = brain_workers::HistoryExpiryWorker::new(
                real_writer.clone(),
                Rc::new(ShardHistoryExpiryOwner(space_operations.clone())),
                HISTORY_EXPIRY_ROW_BUDGET,
                Rc::new(brain_workers::SystemWorkerClock),
            );
            scheduler
                .register(Rc::new(history_expiry), ops.clone())
                .expect("register HistoryExpiryWorker");

            // Disabled frame reclamation has no scheduled task.
            if frame_reclaim_spawn_cfg.enabled {
                let worker = brain_workers::FrameReclaimWorker::new(real_writer.clone())
                    .with_config(frame_reclaim_spawn_cfg)
                    .with_knobs(frame_reclaim_knobs);
                scheduler
                    .register(Rc::new(worker), ops.clone())
                    .expect("register FrameReclaimWorker");
            }

            // PredicateGcWorker — reclaims coined (ImplicitFromWrite)
            // predicates once no live statement references them. Off by
            // default (`[workers.predicate_gc] enabled = false`); a disabled
            // worker is simply not registered, like every other optional one.
            // Schema-declared predicates are never candidates — undeclaring
            // those is SCHEMA_DROP's job. Closes the vocabulary side of the
            // reclaim story, after statements are hard-reclaimed above.
            if predicate_gc_spawn_cfg.enabled {
                let worker = brain_workers::workers::predicate_gc::PredicateGcWorker::new()
                    .set_enabled(true)
                    .with_grace_seconds(predicate_gc_spawn_cfg.grace_seconds)
                    .with_period_seconds(predicate_gc_spawn_cfg.period_seconds)
                    .with_dry_run(predicate_gc_spawn_cfg.dry_run);
                scheduler
                    .register(Rc::new(worker), ops.clone())
                    .expect("register PredicateGcWorker");
            }

            // SupersessionSweeper — physically reclaims superseded
            // statement rows after the configured retention window. Off
            // by default and gated on `[workers.supersession_sweeper]
            // enabled`: superseded rows are filtered from every read
            // regardless, so this is purely a disk-reclamation opt-in.
            // Mirrors StatementReclaimWorker for the supersession side,
            // closing the supersede-then-reclaim loop instead of letting
            // superseded rows accumulate on disk forever. `retention_seconds`
            // is now tuning (how old before delete), not the on/off gate.
            if supersession_sweeper_spawn_cfg.enabled {
                let mut worker =
                    brain_workers::workers::supersession_sweeper::SupersessionSweeper::new()
                        .with_retention_seconds(supersession_sweeper_spawn_cfg.retention_seconds)
                        .with_period_seconds(supersession_sweeper_spawn_cfg.period_seconds);
                if supersession_sweeper_spawn_cfg.dry_run {
                    worker = worker.dry_run();
                }
                scheduler
                    .register(Rc::new(worker), ops.clone())
                    .expect("register SupersessionSweeper");
            }

            // Register the AutoEdgeWorker when the channel was
            // created above (i.e. when `cfg.auto_edge.enabled` is true).
            // The worker drains the receiver feeding off post-commit
            // encodes and writes `SimilarTo` edges back through the
            // unified edge tables.
            if let Some(rx) = auto_edge_receiver {
                let worker_cfg = WorkerConfig {
                    enabled: auto_edge_spawn_cfg.enabled,
                    interval: std::time::Duration::from_millis(
                        auto_edge_spawn_cfg.interval_ms.max(1),
                    ),
                    batch_size: auto_edge_spawn_cfg.batch_size,
                    max_runtime: std::time::Duration::from_secs(5),
                };
                let knobs = AutoEdgeKnobs {
                    top_k: auto_edge_spawn_cfg.top_k,
                    similarity_threshold: auto_edge_spawn_cfg.similarity_threshold,
                    ef_search: Some(auto_edge_spawn_cfg.ef_search),
                };
                let mut auto_edge_worker = AutoEdgeWorker::new(rx)
                    .with_config(worker_cfg)
                    .with_knobs(knobs);
                if let Some(m) = auto_edge_metrics_for_closure.clone() {
                    auto_edge_worker = auto_edge_worker.with_metrics(m);
                }
                scheduler
                    .register(Rc::new(auto_edge_worker), ops.clone())
                    .expect("register AutoEdgeWorker");
            }

            // AuditLogSweeper — enforces the extractor-audit retention
            // window (default 90d). Without it the extractor-audit table
            // grows unbounded on long-running shards.
            {
                let worker = brain_workers::workers::audit_log_sweeper::AuditLogSweeper::new();
                scheduler
                    .register(Rc::new(worker), ops.clone())
                    .expect("register AuditLogSweeper");
            }

            // EntityGcWorker — tombstones orphaned entities past a grace
            // window (default 30d). Off by default: `EntityGcWorker::new()`
            // ships disabled and its `defaults_for(EntityGc)` config carries
            // `enabled = false`, so the scheduler leaves it idle until an
            // operator opts in. Provisioned unconditionally so it *can* run
            // when enabled; without registration it could never run at all.
            {
                let worker = brain_workers::workers::entity_gc::EntityGcWorker::new();
                scheduler
                    .register(Rc::new(worker), ops.clone())
                    .expect("register EntityGcWorker");
            }

            // EntityCollectWorker — drives §9's entity lifecycle: expires a
            // FORGET's grace window (range-deleting the archived mentions and
            // relation rows, then collecting the entity rows that qualify) and
            // runs erasure phase 2's collection pass against the deadline the
            // receipt named. On by default, unlike the reclaimers above: one
            // pass is the only thing that ever removes an archived mention and
            // the other is the second half of an erasure guarantee, so an
            // unregistered or disabled worker means the deadline is never met.
            {
                let worker =
                    brain_workers::EntityCollectWorker::new().with_forget_grace(forget_grace);
                scheduler
                    .register(Rc::new(worker), ops.clone())
                    .expect("register EntityCollectWorker");
            }

            // AmbiguityResolverWorker — promotes / expires entries in the
            // entity-merge review queue using the per-shard entity HNSW. Each
            // recheck's embed runs on the credential the entity's owning
            // namespace registered, so the handle is resolved per entity
            // rather than wired here. Without the worker ambiguous
            // resolutions accumulate and
            // entity-resolution quality decays over time. On by default
            // (low-cost maintenance); operator can opt out via
            // `[workers.ambiguity_resolver] enabled = false`.
            if ambiguity_resolver_spawn_cfg.enabled {
                let worker = brain_workers::AmbiguityResolverWorker::new(
                    stores.clone(),
                    entity_hnsw_for_shard.clone(),
                )
                .with_interval_secs(ambiguity_resolver_spawn_cfg.interval_secs);
                scheduler
                    .register(Rc::new(worker), ops.clone())
                    .expect("register AmbiguityResolverWorker");
            }

            // Exact-space memories are linked whenever this shard holds
            // generation custody: every queued memory settles its similarity
            // and temporal stages, a disabled stage as `Empty`.
            if holds_generation_custody {
                let worker = SpaceLinkWorker::new(
                    Rc::new(space_adapters::SpaceLinkAdapter::new(
                        Arc::clone(&space_operations),
                        space_link_policy,
                    )),
                    space_operations.link_input(),
                );
                scheduler
                    .register(Rc::new(worker), ops.clone())
                    .expect("register SpaceLinkWorker");
            }

            // Exact-space near-duplicates are consolidated whenever this shard
            // holds generation custody and resolves LLM credentials: each
            // summary is billed to the namespace's own key.
            if let (true, Some(resolver)) = (
                holds_generation_custody,
                ops.llm_credential_resolver.clone(),
            ) {
                let worker =
                    brain_workers::workers::space_consolidation::SpaceConsolidationWorker::new(
                        Rc::new(space_consolidation_adapter::SpaceConsolidationAdapter::new(
                            Arc::clone(&space_operations),
                            ops.clone(),
                            space_consolidation_adapter::ClusterSummarizer::new(resolver),
                            Arc::clone(&real_writer),
                        )),
                    )
                    .with_metrics(Arc::clone(&space_consolidation_metrics_for_closure));
                scheduler
                    .register(Rc::new(worker), ops.clone())
                    .expect("register SpaceConsolidationWorker");
            }

            // Register the ExtractorWorker when its channel was
            // created above (i.e. when the extraction pipeline is enabled —
            // ≥1 tier on). The worker drains the writer's post-encode channel
            // and dispatches derivation work for the memory's owning scope.
            if let Some(rx) = extractor_receiver {
                let worker_cfg = WorkerConfig {
                    // The receiver only exists when the pipeline is enabled, so
                    // the worker is unconditionally enabled within this branch.
                    enabled: true,
                    interval: std::time::Duration::from_millis(
                        extractor_spawn_cfg.interval_ms.max(1),
                    ),
                    batch_size: extractor_spawn_cfg.drain_per_cycle,
                    max_runtime: std::time::Duration::from_secs(5),
                };
                let knobs = ExtractorKnobs {
                    drain_per_cycle: extractor_spawn_cfg.drain_per_cycle,
                    skip_already_extracted: extractor_spawn_cfg.skip_already_extracted,
                    batch_size: extractor_spawn_cfg.batch_size,
                };
                let mut extractor_worker = ExtractorWorker::new(rx)
                    .with_config(worker_cfg)
                    .with_knobs(knobs)
                    .with_retry_policy(extractor_spawn_cfg.retry_policy)
                    .with_compose_window_tokens(llm_config_for_closure.compose_window_tokens)
                    .with_embed_deps(brain_extractors::resolver::EmbeddingDeps {
                        hnsw: entity_hnsw_for_shard.clone(),
                        embedder: dispatcher.clone(),
                        embed_threshold: extractor_tuning_spawn_cfg.resolver_embed_threshold,
                    });
                // Exact-space memories drain through the shard's space owner.
                extractor_worker = extractor_worker
                    .with_space_input(space_operations.extraction_input())
                    .with_space_derivation(Rc::new(
                        space_operations::SpaceDerivationAdapter::new(Arc::clone(
                            &space_operations,
                        ))
                        .with_question_embedder(ops.clone()),
                    ))
                    .with_space_entity_index(Rc::new(
                        space_adapters::SpaceEntityIndexAdapter::new(Arc::clone(&space_operations)),
                    ));
                // Give the worker the deps to rebuild the registry live when a
                // SCHEMA_UPLOAD declares a new extractor — no restart needed.
                extractor_worker = extractor_worker.with_registry_rebuild_deps(materialize_deps);
                if let Some(d) = entity_disambiguator_for_worker.clone() {
                    extractor_worker = extractor_worker.with_entity_disambiguator(d);
                }
                if let Some(m) = extractor_metrics_for_closure.clone() {
                    extractor_worker = extractor_worker.with_metrics(m);
                }
                // When the CausalEdgeWorker is also enabled
                // we hand the extractor its sender + the qname
                // whitelist so post-commit causal statements fan out.
                // Without this wire, the extractor never enqueues onto
                // the causal channel even if the worker is spawned.
                if let (Some(tx), Some(metrics)) = (
                    causal_edge_sender.clone(),
                    causal_edge_metrics_for_closure.clone(),
                ) {
                    use std::collections::HashSet;
                    let whitelist: HashSet<(String, String)> = causal_edge_spawn_cfg
                        .whitelist_qnames
                        .iter()
                        .cloned()
                        .collect();
                    let feed = brain_workers::extractor::CausalEdgeFeed {
                        sender: tx,
                        metrics,
                        whitelist_qnames: whitelist,
                    };
                    extractor_worker = extractor_worker.with_causal_edge_feed(feed);
                }
                scheduler
                    .register(Rc::new(extractor_worker), ops.clone())
                    .expect("register ExtractorWorker");
            }

            // Exact-space memories are embedded after their ENCODE ack
            // whenever this shard holds generation custody.
            if holds_generation_custody {
                if let Some(queue) = scheduler.worker_task_queue() {
                    let (stop_tx, stop_rx) = flume::bounded::<()>(1);
                    let task = brain_workers::workers::space_memory_vectors::MemoryVectorTask::new(
                        Rc::new(space_adapters::SpaceMemoryVectorAdapter::new(Arc::clone(
                            &space_operations,
                        ))),
                        ops.clone(),
                    );
                    let handle = glommio::spawn_local_into(
                        task.run(stop_rx, space_operations.memory_vector_input())
                            .in_current_span(),
                        queue,
                    )
                    .expect("worker task queue accepts the memory vector task");
                    __memory_vector_task = Some((stop_tx, handle));
                } else {
                    warn!(
                        reason = "no worker task queue",
                        "memory vector task not spawned"
                    );
                }
            }

            if let Some(settings) = space_operations.statement_vector_settings() {
                if let Some(queue) = scheduler.worker_task_queue() {
                    let (stop_tx, stop_rx) = flume::bounded::<()>(1);
                    let task =
                        brain_workers::workers::space_statement_vectors::StatementVectorTask::new(
                            Rc::new(space_adapters::SpaceStatementVectorAdapter::new(
                                Arc::clone(&space_operations),
                            )),
                            ops.clone(),
                            settings.batch_size(),
                            settings.permits(),
                        );
                    let handle = glommio::spawn_local_into(
                        task.run(stop_rx, space_operations.statement_vector_input())
                            .in_current_span(),
                        queue,
                    )
                    .expect("worker task queue accepts the statement vector task");
                    __statement_vector_task = Some((stop_tx, handle));
                } else {
                    warn!(
                        reason = "no worker task queue",
                        "statement vector task not spawned"
                    );
                }
            }

            // Register the CausalEdgeWorker when its channel
            // was created above. The worker drains the extractor's
            // post-commit channel, walks the cause/effect mapping, and
            // writes `Caused` edges between memories.
            if let Some(rx) = causal_edge_receiver {
                let worker_cfg = WorkerConfig {
                    enabled: causal_edge_spawn_cfg.enabled,
                    interval: std::time::Duration::from_millis(
                        causal_edge_spawn_cfg.interval_ms.max(1),
                    ),
                    batch_size: causal_edge_spawn_cfg.batch_size,
                    max_runtime: std::time::Duration::from_secs(5),
                };
                let knobs = brain_workers::CausalEdgeKnobs {
                    whitelist_qnames: causal_edge_spawn_cfg.whitelist_qnames.clone(),
                    min_confidence: causal_edge_spawn_cfg.min_confidence,
                    max_effect_memories_per_statement: causal_edge_spawn_cfg
                        .max_effect_memories_per_statement,
                    max_cause_memories_per_statement: causal_edge_spawn_cfg
                        .max_cause_memories_per_statement,
                    max_related_statements_per_entity: causal_edge_spawn_cfg
                        .max_related_statements_per_entity,
                };
                let mut causal_edge_worker = brain_workers::CausalEdgeWorker::new(rx)
                    .with_config(worker_cfg)
                    .with_knobs(knobs);
                if let Some(m) = causal_edge_metrics_for_closure.clone() {
                    causal_edge_worker = causal_edge_worker.with_metrics(m);
                }
                scheduler
                    .register(Rc::new(causal_edge_worker), ops.clone())
                    .expect("register CausalEdgeWorker");
            }

            debug!(worker_names = %scheduler.roster().join(","), "per-shard scheduler online");
            summary.record_runtime(hnsw_shared.len(), scheduler.len());
            let lexical_rebuild = Rc::new(LexicalRebuildCoordinator {
                spaces: Arc::clone(&space_operations),
                indexes: Arc::clone(&lexical_indexes_for_shard),
                memory_control: __memory_text_control,
                statement_control: __statement_text_control,
                swap_permit: Rc::new(glommio::sync::Semaphore::new(1)),
            });
            let shard = Shard {
                quarantine_lift,
                #[cfg(feature = "telemetry")]
                runtime_memory,
                #[cfg(feature = "telemetry")]
                spans: Rc::new(RefCell::new(ShardSpans::new(span_ready_for_shard))),
                #[cfg(feature = "telemetry")]
                metadata_io,
                telemetry_switches: cfg.telemetry_switches,
                receipts: Rc::new(operation_receipts::OperationReceipts::new(
                    receipt_store,
                    receipt_wal,
                    redb_committed_watermark.clone(),
                )),
                recorder: Rc::new(RefCell::new(brain_telemetry::Recorder::with_capacity(0))),
                request_ids: request_identity::ShardRequestIds::new(cfg.boot_nonce, shard_id),
                arena: arena_cell,
                allocator,
                wal: wal_cell,
                ops,
                space_operations,
                publication_cache,
                writer: real_writer,
                scheduler: Some(scheduler),
                classifier_offload,
                snapshot_source,
                checkpoint_source,
                rebuild_source: rebuild_source_for_shard,
                hnsw_shared,
                entity_hnsw: entity_hnsw_for_shard.clone(),
                fanout_task: __fanout_task,
                wal_drain_task: Some(__wal_drain_task),
                memory_text_task: __memory_text_task,
                statement_text_task: __statement_text_task,
                statement_vector_task: __statement_vector_task,
                memory_vector_task: __memory_vector_task,
                lexical_indexes: lexical_indexes_for_shard,
                lexical_keys,
                lexical_readiness: summary.lexical_readiness,
                shard_root: shard_root_for_closure.clone(),
                lexical_rebuild,
            };
            summary.finish(init_started);
            summary.log();
            let _ = shard_ready_tx.send(Ok(()));
            let opener_stop = Rc::new(Cell::new(false));
            let opener = glommio::spawn_local(
                open_namespace_backlog(stores, Rc::clone(&opener_stop)).in_current_span(),
            );
            shard_main_loop(
                shard,
                rx,
                (permit_tx, permit_rx),
                (opener_stop, opener),
                memory_repair_rx,
            )
            .await;
            let _ = brain_blocking::close(blocking_drain);
        };
        run.instrument(executor_span)
    };
    let join_handle = LocalExecutorBuilder::new(placement)
        // The executor's own blocking pool serves only glommio's file
        // syscalls; everything this shard offloads runs on its adaptive pool
        // (`brain_blocking`).
        .name(&format!("brain-shard-{shard_id}"))
        .spawn(run_shard)
        .map_err(|e| ShardError::Spawn(e.to_string()))?;
    // Publish the handle after the executor has finished initialization. An
    // executor that exits without signalling is joined, so the refusal names
    // what stopped it (an io_uring setup the runtime denies, a panic).
    if let Err(error) = interpret_shard_ready(shard_ready_rx.recv()) {
        return Err(match join_handle.join() {
            Err(exit) => ShardError::Spawn(format!(
                "shard executor exited before becoming ready: {exit}"
            )),
            Ok(()) => error,
        });
    }
    let handle = ShardHandle {
        namespace_stores: Some(stores),
        derivation_backlog,
        hype_cleanup,
        shard_id,
        tx,
        dispatch_permits,
        #[cfg(feature = "telemetry")]
        span_ready,
        events: events_rx,
        wal_dir: wal_dir.clone(),
        shard_uuid,
        auto_edge_metrics: auto_edge_metrics_for_handle,
        extractor_metrics: extractor_metrics_for_handle,
        causal_edge_metrics: causal_edge_metrics_for_handle,
        space_consolidation_metrics: space_consolidation_metrics_for_handle,
        llm_cache_sweep_metrics: Some(llm_cache_sweep_metrics_for_handle),
        confidence_sweep_metrics: confidence_sweep_metrics_for_handle,
        retriever_metrics: retriever_metrics_for_handle,
        query_metrics: query_metrics_for_handle,
        writer_metrics: writer_metrics_for_handle,
        cue_cache: cue_cache_for_handle,
    };
    let joiner = ShardJoiner {
        shard_id,
        handle: Some(join_handle),
    };
    Ok((handle, joiner))
}

// ---------------------------------------------------------------------------
// Shard main loop
// ---------------------------------------------------------------------------

/// The WAL configuration a shard is spawned with: the operator's segment
/// size. A shard spawned without this ran the library default whatever the
/// configuration said.
#[must_use]
pub fn wal_config_for(segment_size_bytes: u64) -> WalConfig {
    WalConfig {
        max_segment_bytes: usize::try_from(segment_size_bytes).unwrap_or(usize::MAX),
        ..WalConfig::default()
    }
}

/// Requests a shard spawned with `cfg` dispatches at once: the resolved
/// [`dispatch_permits_per_shard`](brain_core::bounds::MachineBounds::dispatch_permits_per_shard)
/// unless the spawn set its own.
#[must_use]
pub fn requests_in_flight_for(cfg: &ShardSpawnConfig) -> usize {
    cfg.dispatch_permits
}

fn dispatch_permit_channel(capacity: usize) -> (Sender<()>, Receiver<()>) {
    let (tx, rx) = flume::bounded(capacity);
    for _ in 0..capacity {
        tx.try_send(())
            .expect("permit channel just created with this capacity");
    }
    (tx, rx)
}

/// One admitted request's dispatch permit. Drop returns it on completion,
/// panic or cancellation without blocking the executor.
struct DispatchPermit(Sender<()>);

impl Drop for DispatchPermit {
    fn drop(&mut self) {
        match self.0.try_send(()) {
            Ok(()) => {}
            Err(flume::TrySendError::Disconnected(())) => {
                // All receivers are gone, so no request is waiting for admission.
            }
            Err(flume::TrySendError::Full(())) => {
                // Capacity is the shard's permit count. A full channel means
                // a permit was returned twice.
                tracing::error!("dispatch permit channel full on return");
            }
        }
    }
}

struct RequestBoundary;

impl RequestBoundary {
    async fn run<F: Future>(work: F) -> Result<F::Output, brain_core::ContainedPanic> {
        let mut work = std::pin::pin!(work);
        std::future::poll_fn(|cx| match brain_core::contain(|| work.as_mut().poll(cx)) {
            Ok(poll) => poll.map(Ok),
            Err(panic) => std::task::Poll::Ready(Err(panic)),
        })
        .await
    }

    fn report(op: &'static str, panic: &brain_core::ContainedPanic) {
        let unknown = "unknown";
        let site: &dyn std::fmt::Display = match panic.site() {
            Some(site) => site,
            None => &unknown,
        };
        tracing::error!(op, site = %site, "shard request panicked");
    }
}

/// A panicking request fails that request with InternalError; the shard keeps serving.
async fn contain_request<T>(
    op: &'static str,
    work: impl Future<Output = Result<T, OpError>>,
) -> Result<T, OpError> {
    match RequestBoundary::run(work).await {
        Ok(result) => result,
        Err(panic) => {
            RequestBoundary::report(op, &panic);
            Err(OpError::Internal("shard request panicked".into()))
        }
    }
}

/// A panicking request on one space fails that request with InternalError
/// and distrusts the space through `distrust`, so its next use reopens it
/// from its stores instead of serving state the panic may have left
/// mid-update. The shard and every other space keep serving.
async fn contain_space_request<T>(
    op: &'static str,
    work: impl Future<Output = Result<T, OpError>>,
    distrust: impl FnOnce(),
) -> Result<T, OpError> {
    match RequestBoundary::run(work).await {
        Ok(result) => result,
        Err(panic) => {
            RequestBoundary::report(op, &panic);
            distrust();
            Err(OpError::Internal("shard request panicked".into()))
        }
    }
}

/// Contains a request panic and preserves the admin operation’s String error reply.
async fn contain_admin_request<T>(
    op: &'static str,
    work: impl Future<Output = Result<T, String>>,
) -> Result<T, String> {
    contain_request(op, async { Ok(work.await) })
        .await
        .map_err(|error| error.to_string())?
}

/// Contains a panic in an admin request, distrusting the spaces it addressed
/// through `distrust` as [`contain_space_request`] does, and preserves the
/// admin operation’s String error reply.
async fn contain_admin_space_request<T>(
    op: &'static str,
    work: impl Future<Output = Result<T, String>>,
    distrust: impl FnOnce(),
) -> Result<T, String> {
    contain_space_request(op, async { Ok(work.await) }, distrust)
        .await
        .map_err(|error| error.to_string())?
}

/// Admit one request and detach it onto this shard's local executor. The
/// request owns the permit until it completes, panics or is dropped.
///
/// The request is queued behind the admitting task and first polled by the
/// executor's run loop, never on the admitting task's stack, so a request's
/// stack depth does not add to the receive loop's. Its state lives on the
/// heap, so spawning moves a pointer rather than the request's whole state.
async fn admit_and_spawn<F, Fut>(permit_rx: Receiver<()>, permit_tx: Sender<()>, future_factory: F)
where
    F: FnOnce() -> Fut + 'static,
    Fut: Future<Output = ()> + 'static,
{
    permit_rx
        .recv_async()
        .await
        .expect("the dispatch permit sender is live");
    let permit = DispatchPermit(permit_tx);
    let work = Box::pin(async move {
        let _permit = permit;
        future_factory().await;
    });
    let request = async move {
        if let Err(panic) = RequestBoundary::run(work).await {
            RequestBoundary::report("dispatch", &panic);
        }
    };
    let queue = glommio::executor().current_task_queue();
    glommio::spawn_local_into(request.in_current_span(), queue)
        .expect("the admitting task's own queue exists")
        .detach();
}

/// Only dispatched requests requiring RECALL alone may be aborted
/// (brain-ops/src/dispatch.rs:1035, required_permission).
pub fn is_cancellable_read(req: &RequestBody) -> bool {
    match req {
        RequestBody::EntityResolve(req) => !req.allow_create,
        RequestBody::Recall(_)
        | RequestBody::Plan(_)
        | RequestBody::Reason(_)
        | RequestBody::MemoryList(_)
        | RequestBody::MemorySpeakers(_)
        | RequestBody::MemoryInspect(_)
        | RequestBody::MemoryHistory(_)
        | RequestBody::MemoryRelated(_)
        | RequestBody::MemoryGet(_)
        | RequestBody::SessionGet(_)
        | RequestBody::MemorySimilar(_)
        | RequestBody::SchemaGet(_)
        | RequestBody::SchemaList(_)
        | RequestBody::SchemaValidate(_)
        | RequestBody::EntityGet(_)
        | RequestBody::EntityList(_)
        | RequestBody::EntityTypeList(_)
        | RequestBody::StatementGet(_)
        | RequestBody::StatementHistory(_)
        | RequestBody::StatementList(_)
        | RequestBody::RelationGet(_)
        | RequestBody::RelationListFrom(_)
        | RequestBody::RelationListTo(_)
        | RequestBody::RelationTraverse(_)
        | RequestBody::QueryExplain(_)
        | RequestBody::QueryTrace(_)
        | RequestBody::GraphFetch(_)
        | RequestBody::MaterializeProcedural(_)
        | RequestBody::SpaceList(_)
        | RequestBody::SessionList(_) => true,
        _ => false,
    }
}

/// A read yields its shard work when the caller releases the reply receiver.
async fn dispatch_reply<T>(
    mut reply_tx: oneshot::Sender<T>,
    cancellable: bool,
    op: &'static str,
    work: impl Future<Output = T>,
) {
    let out = if cancellable {
        tokio::select! {
            biased;
            _ = reply_tx.closed() => {
                debug!(op, "shard read cancelled");
                return;
            }
            out = work => out,
        }
    } else {
        work.await
    };
    if reply_tx.send(out).is_err() {
        debug!(op, "shard reply dropped");
    }
}

/// The shard's long-lived parts in the order they start. Teardown stops
/// them in the reverse order, so each part stops before the parts it
/// depends on and nothing calls into a part that has stopped.
#[derive(Clone, Copy)]
enum ShardPart {
    /// The classifier lanes the workers call.
    ClassifierLanes,
    /// The space registry every write commits through.
    SpaceRegistry,
    /// The background workers, which commit through the space registry and
    /// drain through it.
    Workers,
    /// The periodic flush of operation receipts, started with the main loop.
    ReceiptFlush,
    /// The lexical repair task, started with the main loop.
    RepairTask,
}

impl ShardPart {
    const BOOT_ORDER: [Self; 5] = [
        Self::ClassifierLanes,
        Self::SpaceRegistry,
        Self::Workers,
        Self::ReceiptFlush,
        Self::RepairTask,
    ];

    /// The order teardown stops the parts in.
    fn teardown_order() -> impl Iterator<Item = Self> {
        Self::BOOT_ORDER.into_iter().rev()
    }
}

async fn shard_main_loop(
    mut shard: Shard,
    rx: Receiver<ShardRequest>,
    (permit_tx, permit_rx): (Sender<()>, Receiver<()>),
    namespace_opener: (Rc<Cell<bool>>, glommio::Task<()>),
    memory_repair_rx: Receiver<MemoryRepairRequest>,
) {
    let max_in_flight = permit_rx
        .capacity()
        .expect("dispatch permit channel is bounded");
    let worker_status = worker_status::WorkerStatus::new();
    let receipt_flush = shard.receipts.start_flush();
    let (repair_stop, repair_shutdown) = flume::bounded(1);
    let repair_task = {
        let coordinator = Rc::clone(&shard.lexical_rebuild);
        let stores = shard.ops.executor.stores.clone();
        glommio::spawn_local(
            async move {
                coordinator
                    .run_repairs(stores, memory_repair_rx, repair_shutdown)
                    .await;
            }
            .in_current_span(),
        )
    };
    #[cfg(feature = "telemetry")]
    let mut busy_time = BusyTime::default();
    debug!(max_in_flight, "shard executor entering main loop");
    while let Ok(req) = rx.recv_async().await {
        match req {
            ShardRequest::Ping { reply_tx } => {
                if reply_tx.send_async(()).await.is_err() {
                    debug!("Ping reply dropped (caller gone)");
                }
            }
            ShardRequest::SubscriptionRead(job) => {
                let spaces = Arc::clone(&shard.space_operations);
                admit_and_spawn(permit_rx.clone(), permit_tx.clone(), move || job(spaces)).await;
            }
            ShardRequest::AllocSlot { reply_tx } => {
                // Borrow mutably for the duration of the (synchronous)
                // allocator call. The borrow is dropped before the
                // following `.await`, satisfying the RefCell discipline.
                let out = {
                    let mut arena = shard.arena.borrow_mut();
                    shard
                        .allocator
                        .alloc(&mut arena)
                        .map_err(ShardOpError::from)
                };
                if reply_tx.send_async(out).await.is_err() {
                    debug!("AllocSlot reply dropped (caller gone)");
                }
            }
            ShardRequest::RegisteredWorkerNames { reply_tx } => {
                let names = shard
                    .scheduler
                    .as_ref()
                    .map(WorkerScheduler::names)
                    .unwrap_or_default();
                let _ = reply_tx.try_send(names);
            }
            ShardRequest::OpenCpuProfile { reply_tx } => {
                if !reply_tx.is_disconnected() {
                    let _ = reply_tx.try_send(cpu_profile::open_current_thread());
                }
            }
            ShardRequest::SchedulerSnapshot {
                pending_work,
                reply_tx,
            } => {
                let snap = shard
                    .scheduler
                    .as_ref()
                    .map(|s| s.metrics_snapshot())
                    .unwrap_or_default();
                let hnsw_depth = shard.hnsw_shared.pending_mutation_count() as u64;
                worker_status.dispatch(snap, hnsw_depth, pending_work, reply_tx);
            }
            ShardRequest::TakeSnapshot { reply_tx } => {
                let result = contain_admin_request("TakeSnapshot", async {
                    match shard.snapshot_source.take_snapshot().await {
                        Ok(id) => Ok(id.0),
                        Err(e) => Err(e.to_string()),
                    }
                })
                .await;
                if reply_tx.send_async(result).await.is_err() {
                    debug!("TakeSnapshot reply dropped (caller gone)");
                }
            }
            ShardRequest::ListSnapshots { reply_tx } => {
                if reply_tx.is_disconnected() {
                    continue;
                }
                let result = contain_admin_request("ListSnapshots", async {
                    match shard.snapshot_source.list_snapshots().await {
                        Ok(descs) => Ok(descs
                            .into_iter()
                            .map(|d| SnapshotInfo {
                                id: d.id.0,
                                taken_at_unix_nanos: d.taken_at_unix_nanos,
                                size_bytes: d.size_bytes,
                            })
                            .collect()),
                        Err(e) => Err(e.to_string()),
                    }
                })
                .await;
                if reply_tx.send_async(result).await.is_err() {
                    debug!("ListSnapshots reply dropped (caller gone)");
                }
            }
            ShardRequest::DeleteSnapshot { id, reply_tx } => {
                let result = contain_admin_request("DeleteSnapshot", async {
                    match shard
                        .snapshot_source
                        .delete_snapshot(brain_workers::snapshot::SnapshotId(id))
                        .await
                    {
                        Ok(()) => Ok(()),
                        Err(e) => Err(e.to_string()),
                    }
                })
                .await;
                if reply_tx.send_async(result).await.is_err() {
                    debug!("DeleteSnapshot reply dropped (caller gone)");
                }
            }
            ShardRequest::HnswSnapshot { reply_tx } => {
                if reply_tx.is_disconnected() {
                    continue;
                }
                let counts = HnswCounts {
                    node_count: shard.hnsw_shared.len() as u64,
                    tombstone_count: shard.hnsw_shared.tombstone_count() as u64,
                };
                if reply_tx.send_async(counts).await.is_err() {
                    debug!("HnswSnapshot reply dropped (caller gone)");
                }
            }
            #[cfg(feature = "telemetry")]
            ShardRequest::DrainSpans {
                mut buffer,
                reply_tx,
            } => {
                shard.spans.borrow_mut().drain_into(&mut buffer);
                if reply_tx.send(buffer).is_err() {
                    debug!("DrainSpans reply dropped (caller gone)");
                }
            }
            ShardRequest::TelemetrySnapshot {
                mut buffer,
                reply_tx,
            } => {
                shard.recorder.borrow().snapshot_into(&mut buffer);
                #[cfg(feature = "telemetry")]
                let (spans_sampled, spans_dropped, span_drain_cycles) =
                    shard.spans.borrow().counters();
                #[cfg(not(feature = "telemetry"))]
                let (spans_sampled, spans_dropped, span_drain_cycles) = (0, 0, 0);
                let snapshot = TelemetrySnapshot {
                    recording: buffer,
                    #[cfg(feature = "telemetry")]
                    resources: busy_time.sample(
                        shard.scheduler.as_ref(),
                        &shard.runtime_memory,
                        &shard.receipts,
                        shard.wal.borrow().as_ref(),
                    ),
                    spans_sampled,
                    spans_dropped,
                    span_drain_cycles,
                    receipt_entries: shard.receipts.entries(),
                    receipt_evictions: shard.receipts.evictions(),
                    #[cfg(feature = "telemetry")]
                    metadata_io: shard.metadata_io.snapshot(),
                };
                if reply_tx.send(snapshot).is_err() {
                    debug!("TelemetrySnapshot reply dropped (caller gone)");
                }
            }
            ShardRequest::StorageStats { reply_tx } => {
                if reply_tx.is_disconnected() {
                    continue;
                }
                let sample = shard.storage_stats();
                let span = tracing::Span::current();
                admit_and_spawn(permit_rx.clone(), permit_tx.clone(), move || {
                    async move {
                        if reply_tx.is_disconnected() {
                            return;
                        }
                        let stats = sample.await;
                        if reply_tx.send_async(stats).await.is_err() {
                            debug!("StorageStats reply dropped (caller gone)");
                        }
                    }
                    .instrument(span)
                })
                .await;
            }
            ShardRequest::SpaceRegistrySample { reply_tx } => {
                if reply_tx.is_disconnected() {
                    continue;
                }
                let sample = shard.space_operations.registry_sample();
                if reply_tx.send_async(sample).await.is_err() {
                    debug!("SpaceRegistrySample reply dropped (caller gone)");
                }
            }
            ShardRequest::ExtractionBacklog { reply_tx } => {
                if reply_tx.is_disconnected() {
                    continue;
                }
                let stores = shard.ops.executor.stores.clone();
                let spaces = shard.space_operations.derivation_backlog().clone();
                let span = tracing::Span::current();
                let backlog = contain_request("ExtractionBacklog", async {
                    Ok(brain_blocking::spawn(move || {
                        span.in_scope(|| extraction_backlog(&stores, &spaces))
                    })
                    .await)
                })
                .await
                // The request boundary already logged the panic.
                .map_err(|_| ShardError::RequestPanicked);
                if reply_tx.send_async(backlog).await.is_err() {
                    debug!("ExtractionBacklog reply dropped (caller gone)");
                }
            }
            ShardRequest::PredicateReview { reply_tx } => {
                if reply_tx.is_disconnected() {
                    continue;
                }
                let result = contain_request("PredicateReview", async {
                    #[cfg(feature = "deterministic-test-hooks")]
                    deterministic_hooks::request_panic::Request::PredicateReview
                        .panic_if_armed(&shard.shard_root);
                    // A predicate is interned in the declaring namespace's own
                    // store, so the review queue is one queue per namespace and
                    // this operator surface is their concatenation. The shard
                    // store holds no predicate. A namespace whose queue cannot be
                    // read is reported and the rest are still returned: an
                    // operator reviewing a shorter list is better served than one
                    // handed nothing.
                    let mut queue = Vec::new();
                    for store in shard.ops.executor.stores.sweep_targets() {
                        let read = store
                            .read_txn()
                            .map_err(|e| e.to_string())
                            .and_then(|rtxn| {
                                brain_metadata::predicate_review_list(&rtxn).map_err(|e| e.to_string())
                            });
                        match read {
                            Ok(rows) => queue.extend(rows),
                            Err(e) => warn!(
                                store = %store.path().display(),
                                error = %e,
                                "predicate review queue read failed"
                            ),
                        }
                    }
                    Ok(queue)
                })
                .await
                // The request boundary already logged the panic.
                .map_err(|_| ShardError::RequestPanicked);
                if reply_tx.send_async(result).await.is_err() {
                    debug!("PredicateReview reply dropped (caller gone)");
                }
            }
            ShardRequest::WorkerControl {
                name,
                action,
                reply_tx,
            } => {
                let applied = match &shard.scheduler {
                    Some(scheduler) => match action {
                        WorkerAction::Pause => scheduler.pause(&name),
                        WorkerAction::Resume => scheduler.resume(&name),
                        WorkerAction::RunNow => scheduler.run_now(&name),
                    },
                    None => false,
                };
                if reply_tx.send_async(applied).await.is_err() {
                    debug!("WorkerControl reply dropped (caller gone)");
                }
            }
            ShardRequest::ExtractBackfill {
                namespace,
                space,
                selector,
                reply_tx,
            } => {
                let distrusting = shard.space_operations.clone();
                let out = contain_admin_space_request(
                    "ExtractBackfill",
                    async {
                        #[cfg(feature = "deterministic-test-hooks")]
                        deterministic_hooks::request_panic::Request::ExtractBackfill
                            .panic_if_armed(&shard.shard_root);
                        shard
                            .space_operations
                            .clone()
                            .requeue_derivations(namespace, space, requeue_selector(selector))
                            .await
                            .map_err(|error| format!("extract backfill: {error}"))
                    },
                    move || distrusting.distrust_after_panic(space),
                )
                .await;
                if reply_tx.send_async(out).await.is_err() {
                    debug!("ExtractBackfill reply dropped (caller gone)");
                }
            }
            ShardRequest::RestoreMemory {
                namespace,
                space,
                memory_id,
                reply_tx,
            } => {
                let distrusting = shard.space_operations.clone();
                let out = contain_admin_space_request(
                    "RestoreMemory",
                    async {
                        #[cfg(feature = "deterministic-test-hooks")]
                        deterministic_hooks::request_panic::Request::RestoreMemory
                            .panic_if_armed(&shard.shard_root);
                        shard
                            .space_operations
                            .clone()
                            .restore_memory(namespace, space, memory_id)
                            .await
                            .map_err(|error| format!("restore: {error}"))
                    },
                    move || distrusting.distrust_after_panic(space),
                )
                .await;
                if reply_tx.send_async(out).await.is_err() {
                    debug!("RestoreMemory reply dropped (caller gone)");
                }
            }
            ShardRequest::EraseSpaceSubject {
                namespace,
                space,
                subject,
                request_id,
                reply_tx,
            } => {
                let space_operations = shard.space_operations.clone();
                admit_and_spawn(permit_rx.clone(), permit_tx.clone(), move || {
                    let distrusting = space_operations.clone();
                    let work = async move {
                        space_operations
                            .erase_space_subject(namespace, space, subject, request_id)
                            .await
                    };
                    dispatch_reply(
                        reply_tx,
                        false,
                        "EraseSpaceSubject",
                        contain_space_request("EraseSpaceSubject", work, move || {
                            distrusting.distrust_after_panic(space)
                        }),
                    )
                })
                .await;
            }
            ShardRequest::BackfillSubmit { request, reply_tx } => {
                // Reach the per-shard worker handle: the
                // `Arc<dyn BackfillControl>` threaded
                // onto the executor context at shard construction. `submit`
                // is a synchronous `&self` push onto worker-owned state, so
                // no borrow crosses the reply `.await`.
                let out = match shard.ops.executor.backfill_handle.as_ref() {
                    Some(handle) => Ok(handle.submit(request)),
                    None => Err("backfill worker not provisioned on this shard".to_owned()),
                };
                if reply_tx.send_async(out).await.is_err() {
                    debug!("BackfillSubmit reply dropped (caller gone)");
                }
            }
            ShardRequest::BackfillCancel { id, reply_tx } => {
                let out = match shard.ops.executor.backfill_handle.as_ref() {
                    Some(handle) => Ok(handle.cancel(id)),
                    None => Err("backfill worker not provisioned on this shard".to_owned()),
                };
                if reply_tx.send_async(out).await.is_err() {
                    debug!("BackfillCancel reply dropped (caller gone)");
                }
            }
            ShardRequest::BackfillProgressSnapshot { reply_tx } => {
                if reply_tx.is_disconnected() {
                    continue;
                }
                let out = match shard.ops.executor.backfill_handle.as_ref() {
                    Some(handle) => Ok(handle.progress()),
                    None => Err("backfill worker not provisioned on this shard".to_owned()),
                };
                if reply_tx.send_async(out).await.is_err() {
                    debug!("BackfillProgressSnapshot reply dropped (caller gone)");
                }
            }
            ShardRequest::RebuildHnsw { reply_tx } => {
                // A rebuild reads every space's rows on the shard, so a
                // panic in it distrusts every resident space.
                let distrusting = shard.space_operations.clone();
                let result = contain_admin_space_request(
                    "RebuildHnsw",
                    async {
                        #[cfg(feature = "deterministic-test-hooks")]
                        deterministic_hooks::request_panic::Request::RebuildHnsw
                            .panic_if_armed(&shard.shard_root);
                        shard.do_rebuild_memory().await
                    },
                    move || distrusting.distrust_every_resident_after_panic(),
                )
                .await;
                if reply_tx.send_async(result).await.is_err() {
                    debug!("RebuildHnsw reply dropped (caller gone)");
                }
            }
            ShardRequest::RebuildIndex { target, reply_tx } => {
                let distrusting = shard.space_operations.clone();
                let result = contain_admin_space_request(
                    "RebuildIndex",
                    async {
                        #[cfg(feature = "deterministic-test-hooks")]
                        deterministic_hooks::request_panic::Request::RebuildIndex
                            .panic_if_armed(&shard.shard_root);
                        shard.do_rebuild_index(target).await
                    },
                    move || distrusting.distrust_every_resident_after_panic(),
                )
                .await;
                if reply_tx.send_async(result).await.is_err() {
                    debug!("RebuildIndex reply dropped (caller gone)");
                }
            }
            ShardRequest::RotateSpaceKey {
                namespace,
                space,
                deadline,
                reply_tx,
            } => {
                let space_operations = shard.space_operations.clone();
                admit_and_spawn(permit_rx.clone(), permit_tx.clone(), move || {
                    let distrusting = space_operations.clone();
                    let work = async move {
                        space_operations
                            .rotate_space_key(namespace, space, deadline)
                            .await
                    };
                    dispatch_reply(
                        reply_tx,
                        false,
                        "RotateSpaceKey",
                        contain_space_request("RotateSpaceKey", work, move || {
                            distrusting.distrust_after_panic(space)
                        }),
                    )
                })
                .await;
            }
            ShardRequest::LiftQuarantine {
                namespace,
                reply_tx,
            } => {
                let job = shard.quarantine_lift_job();
                glommio::spawn_local(
                    async move {
                        let result = contain_request("LiftQuarantine", async move {
                            #[cfg(feature = "deterministic-test-hooks")]
                            deterministic_hooks::request_panic::Request::LiftQuarantine
                                .panic_if_armed(&job.shard_root);
                            Ok(job.run(namespace).await.map_err(ShardError::QuarantineLift))
                        })
                        .await
                        // The request boundary already logged the panic.
                        .map_err(|_| ShardError::RequestPanicked)
                        .and_then(|result| result);
                        if reply_tx.send_async(result).await.is_err() {
                            debug!("LiftQuarantine reply dropped (caller gone)");
                        }
                    }
                    .in_current_span(),
                )
                .detach();
            }
            ShardRequest::AbortOrphanedTxns {
                connection_id,
                reply_tx,
            } => {
                // Synchronous on the shard executor: `TxnStore` is a
                // parking_lot::Mutex over a HashMap, so the sweep is
                // a single bounded pass. Returning the count (not the
                // ids) keeps the cross-runtime reply trivially Send.
                let aborted = shard
                    .ops
                    .txn_store
                    .abort_orphaned_for_connection(connection_id)
                    .len();
                #[cfg(feature = "deterministic-test-hooks")]
                deterministic_hooks::commit_hold::record_sweep(&shard.shard_root, aborted);
                if reply_tx.send_async(aborted).await.is_err() {
                    debug!("AbortOrphanedTxns reply dropped (caller gone)");
                }
            }
            ShardRequest::AuditQuery {
                selector,
                limit,
                cursor,
                reply_tx,
            } => {
                if reply_tx.is_disconnected() {
                    continue;
                }
                let out = contain_request("AuditQuery", async {
                    #[cfg(feature = "deterministic-test-hooks")]
                    deterministic_hooks::request_panic::Request::AuditQuery
                        .panic_if_armed(&shard.shard_root);
                    Ok(shard
                        .run_audit_query(selector, limit, cursor)
                        .map_err(ShardError::AuditQuery))
                })
                .await
                // The request boundary already logged the panic.
                .map_err(|_| ShardError::RequestPanicked)
                .and_then(|result| result);
                if reply_tx.send_async(out).await.is_err() {
                    debug!("AuditQuery reply dropped (caller gone)");
                }
            }
            ShardRequest::DispatchOp(work) => {
                let DispatchWork {
                    credential,
                    req,
                    caller,
                    deadline,
                    reply_tx,
                    parent_span,
                    metadata,
                    clock,
                } = *work;
                // The shard is single-threaded but dispatches concurrently:
                // each !Send request is detached onto this executor with
                // `spawn_local`, never `spawn`. The permit bound is derived
                // from the WAL group-commit batch so it limits in-flight
                // records to the useful fsync-amortisation window. Redb
                // writes still self-serialize because each write transaction
                // contains no await and is therefore atomic on this executor.
                let ops = shard.ops.clone();
                let space_operations = shard.space_operations.clone();
                let publication_cache = shard.publication_cache.clone();
                #[cfg(feature = "deterministic-test-hooks")]
                let shard_root = shard.shard_root.clone();
                let writer = shard.writer.clone();
                // Parking this receive also parks Ping, AllocSlot, and the
                // other cheap requests. In-order service of a saturated shard
                // is preferable to a second scheduling lane with unreasoned
                // starvation behavior.
                use brain_protocol::receipt::Stage;
                let recorder = Rc::clone(&shard.recorder);
                let switches = Arc::clone(&shard.telemetry_switches);
                #[cfg(feature = "telemetry")]
                let spans = Rc::clone(&shard.spans);
                let receipts = Rc::clone(&shard.receipts);
                let read_only = req.is_read_only();
                let id = shard.request_ids.next();
                let opcode = req.opcode();
                #[cfg(feature = "telemetry")]
                let parent = metadata
                    .trace_context
                    .as_ref()
                    .and_then(|trace| trace.parent());
                #[cfg(feature = "telemetry")]
                let trace_id = if switches.tracing_enabled() {
                    match (&metadata.trace_context, parent) {
                        (_, Some((trace_id, _, _))) => Some(trace_id),
                        (None, None) => Some(id.0.to_be_bytes()),
                        (Some(_), None) => None,
                    }
                } else {
                    None
                };
                #[cfg(not(feature = "telemetry"))]
                let trace_id = None;
                let operation_key = metadata.idempotency_key.unwrap_or_else(|| {
                    caller
                        .operation_key()
                        .unwrap_or_else(|_| id.0.to_be_bytes())
                });
                let caller = caller
                    .with_operation_key(operation_key)
                    .with_client_request_id(metadata.client_request_id);
                let space = caller.space_id;
                let request_span = parent_span.in_scope(|| {
                    crate::bootstrap::tracing::request_span(
                        id,
                        opcode,
                        metadata.trace_context.as_ref(),
                        trace_id.is_some(),
                    )
                });
                clock.mark(Stage::Queue);
                let cancellable = metadata.idempotency_key.is_none() && is_cancellable_read(&req);
                admit_and_spawn(permit_rx.clone(), permit_tx.clone(), move || {
                    dispatch_reply(reply_tx, cancellable, "DispatchOp", async move {
                        use brain_ops::NativeRoute;
                        clock.mark(Stage::Admit);
                        let mut memories_written = None;
                        let mut schema_version = None;
                        let mut receipt_scope = None;
                        let mut flight = None;
                        let mut original = None;
                        let mut admin_replay = None;
                        let embed_usage = brain_embed::usage::EmbedUsageMeter::new();
                        let distrusting = space_operations.clone();
                        let result = contain_space_request("DispatchOp", std::pin::pin!(brain_embed::usage::UsageScope::new(Arc::clone(&embed_usage), async {
                        #[cfg(feature = "deterministic-test-hooks")]
                        deterministic_hooks::request_panic::Request::DispatchOp
                            .panic_if_armed(&shard_root);
                        let route = NativeRoute::for_caller(req, &caller);
                        clock.mark(Stage::Route);
                        let route = route?;
                        // A refused route, transactional or not, answers
                        // before any transaction or space is read.
                        match &route {
                            NativeRoute::SpaceRequired => return Err(OpError::SpaceRequired),
                            NativeRoute::Refused(refusal) => {
                                return Err(OpError::ExactSpaceUnsupported(*refusal));
                            }
                            NativeRoute::Ingress => {
                                return Err(OpError::InvalidRequest(
                                    "request requires the connection layer".into(),
                                ));
                            }
                            NativeRoute::Transaction(_)
                            | NativeRoute::Owner(_)
                            | NativeRoute::Catalog(_) => {}
                        }
                        if metadata.idempotency_key.is_some() || opcode == brain_protocol::Opcode::ReceiptLookupReq {
                            let operations = space_operations.clone();
                            let resolving = caller.clone();
                            let create = match &route {
                                NativeRoute::Owner(brain_ops::OwnerRequest::SpaceCreate(request)) => Some(request.clone()),
                                _ => None,
                            };
                            let span = tracing::Span::current();
                            let namespace = brain_blocking::spawn(move || {
                                span.in_scope(|| operations.receipt_namespace(&resolving, create))
                            }).await?;
                            let scope = operation_receipts::ReceiptScope {
                                namespace,
                                space: *space.0.as_bytes(),
                            };
                            receipt_scope = Some(scope);
                            if let Some(key) = metadata.idempotency_key {
                                use operation_receipts::Admission;
                                match receipts.admit(scope, key, id).await? {
                                    Admission::New(reservation) => flight = Some(reservation),
                                    Admission::Existing(receipt) if !read_only => {
                                        let session_write = matches!(
                                            route,
                                            NativeRoute::Owner(brain_ops::OwnerRequest::SessionCreate(_)
                                                | brain_ops::OwnerRequest::SessionDelete(_))
                                        );
                                        let supports_replay = matches!(route,
                                            NativeRoute::Owner(brain_ops::OwnerRequest::Encode(_)
                                                | brain_ops::OwnerRequest::MemorySupersede(_)
                                                | brain_ops::OwnerRequest::Edit(_)
                                                | brain_ops::OwnerRequest::MemoryFeedback(_)
                                                | brain_ops::OwnerRequest::Restore(_)
                                                | brain_ops::OwnerRequest::Reextract(_)
                                                | brain_ops::OwnerRequest::Schema(_)));
                                        let same_op = receipt.op == opcode.as_u16();
                                        let successful = receipt.outcome == brain_protocol::receipt::ReceiptOutcome::Ok;
                                        let can_replay = same_op && (session_write || (supports_replay && successful));
                                        // A failed session call can have committed generation state.
                                        if !session_write || !same_op || successful {
                                            original = Some(receipt);
                                        }
                                        if !can_replay {
                                            return Err(OpError::Conflict("idempotency key already completed".into()));
                                        }
                                    }
                                    Admission::InFlight => {
                                        return Err(OpError::Conflict("idempotency key in flight".into()));
                                    }
                                    Admission::Existing(_) => {}
                                }
                            }
                        }
                        let authorized_ops = if let Some((txn_id, purpose)) = native_transaction_reader(&route) {
                            let (authority, reader) = space_operations
                                .clone()
                                .authorize_transaction_request_with_reader(
                                    caller.clone(),
                                    txn_id,
                                    Arc::clone(&ops.txn_store),
                                    purpose,
                                )
                                .await?;
                            (*ops)
                                .clone()
                                .with_transaction_authority(authority)
                                .with_transaction_space_reader(reader)?
                        } else {
                            (*ops).clone()
                        };
                        match route {
                            NativeRoute::SpaceRequired | NativeRoute::Refused(_) | NativeRoute::Ingress => {
                                unreachable!("refusals and ingress are resolved before accessing the store")
                            }
                            NativeRoute::Transaction(body) => {
                                brain_ops::dispatch::dispatch(body, caller, &authorized_ops).await
                            }
                            NativeRoute::Catalog(RequestBody::SpaceList(request)) => {
                                space_operations
                                    .list_spaces(caller, request, ops.single_shard_deployment())
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::SpaceList(response),
                                    ))
                            }
                            NativeRoute::Catalog(body) => {
                                brain_ops::dispatch::dispatch(body, caller, &ops).await
                            }
                            NativeRoute::Owner(owner) => match owner {
                                // A memory write outside a transaction commits
                                // in the caller's exact generation or not at all.
                                brain_ops::OwnerRequest::SingleOperation(single) => {
                                    match brain_ops::NativeSingleOperation::prepare(&caller, single) {
                                        Ok(single) => space_operations
                                            .single_operation(caller, single)
                                            .await
                                            .map(brain_ops::DispatchOutcome::single),
                                        Err(error) => Err(error),
                                    }
                                }
                                brain_ops::OwnerRequest::Restore(request) => {
                                    let replay = AdminReplay::new(original.is_some());
                                    admin_replay = Some(replay.clone());
                                    space_operations
                                        .restore_for_caller(caller, request.memory_id.into(), replay)
                                        .await
                                        .map(|response| brain_ops::DispatchOutcome::single(
                                            brain_protocol::envelope::response::ResponseBody::Restore(response),
                                        ))
                                }
                                brain_ops::OwnerRequest::MemoryHistory(request) => space_operations
                                    .memory_history(caller, request)
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::MemoryHistory(response),
                                    )),
                                brain_ops::OwnerRequest::MemoryRelated(request) => space_operations
                                    .memory_related(caller, request)
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::MemoryRelated(response),
                                    )),
                                brain_ops::OwnerRequest::Reextract(request) => {
                                    let replay = AdminReplay::new(original.is_some());
                                    admin_replay = Some(replay.clone());
                                    space_operations
                                        .reextract_with_replay(caller, request.memory_id.into(), replay)
                                        .await
                                        .map(|response| brain_ops::DispatchOutcome::single(
                                            brain_protocol::envelope::response::ResponseBody::Reextract(response),
                                        ))
                                }
                                brain_ops::OwnerRequest::Claim(claim) => space_operations
                                    .write_claim(caller, claim)
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::StatementCreate(response),
                                    )),
                                brain_ops::OwnerRequest::Graph(graph) => space_operations
                                    .write_graph(caller, graph)
                                    .await
                                    .map(brain_ops::DispatchOutcome::single),
                                // A schema change at scope=space creates the
                                // space's next schema version in its exact
                                // generation or not at all.
                                brain_ops::OwnerRequest::Schema(schema) => space_operations
                                    .write_schema(caller, schema)
                                    .await
                                    .map(brain_ops::DispatchOutcome::single),
                                // Feedback is counted in the caller's exact
                                // generation or not at all.
                                brain_ops::OwnerRequest::MemoryFeedback(feedback) => space_operations
                                    .record_feedback(caller, feedback)
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::MemoryFeedback(response),
                                    )),
                                // A claim, entity or relation correction commits
                                // as one edit of the caller's exact generation or
                                // not at all.
                                brain_ops::OwnerRequest::Edit(edit) => space_operations
                                    .edit(caller, edit)
                                    .await
                                    .map(brain_ops::DispatchOutcome::single),
                                // A read of the caller's memories, claims, graph,
                                // sessions or schema is answered by the caller's
                                // exact generation; a type-hinted ENTITY_RESOLVE
                                // the lexical tiers cannot place continues with
                                // its embedding tier.
                                brain_ops::OwnerRequest::Read(read) => {
                                    match brain_ops::NativeSpaceRead::prepare(&caller, read) {
                                        Ok(read) => space_adapters::read_space(
                                            space_operations,
                                            &ops,
                                            caller,
                                            read,
                                        )
                                        .await
                                        .map(brain_ops::DispatchOutcome::single),
                                        Err(error) => Err(error),
                                    }
                                }
                                // A space is deleted by retiring its exact
                                // generation; a caller without an exact space is
                                // refused.
                                brain_ops::OwnerRequest::SpaceState(_) => space_operations
                                    .space_state(caller)
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::SpaceState(response),
                                    )),
                                brain_ops::OwnerRequest::SpaceStatus(_) => space_operations
                                    .space_status(caller)
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::SpaceStatus(response),
                                    )),
                                brain_ops::OwnerRequest::ReceiptLookup(request) => {
                                    let scope = receipt_scope.expect("receipt lookup resolves its scope");
                                    receipts.lookup(scope, request.by).await.map(|response|
                                        brain_ops::DispatchOutcome::single(
                                            brain_protocol::envelope::response::ResponseBody::ReceiptLookup(response),
                                        )
                                    )
                                }
                                brain_ops::OwnerRequest::SpaceDelete(request) => space_operations
                                    .delete_space(caller, request)
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::SpaceDelete(response),
                                    )),
                                brain_ops::OwnerRequest::SessionCreate(request) => space_operations
                                    .create_session(caller, request)
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::SessionCreate(response),
                                    )),
                                brain_ops::OwnerRequest::SessionDelete(request) => space_operations
                                    .delete_session(caller, request)
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::SessionDelete(response),
                                    )),
                                // A space caller's schema namespaces are its
                                // space's own schema's.
                                brain_ops::OwnerRequest::Capabilities(_) => {
                                    let schema_namespaces = space_operations.schema_namespaces(caller).await;
                                    Ok(brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::GetCapabilities(
                                            brain_ops::handlers::capabilities::capabilities(&ops, schema_namespaces),
                                        ),
                                    ))
                                }
                                brain_ops::OwnerRequest::Encode(request) => space_operations
                                    .encode(caller, request, &ops, writer, &clock)
                                    .await
                                    .map(|(response, written, version)| {
                                        memories_written = written;
                                        schema_version = version;
                                        brain_ops::DispatchOutcome::single(
                                            brain_protocol::envelope::response::ResponseBody::Encode(response),
                                        )
                                    }),
                                brain_ops::OwnerRequest::MemorySupersede(request) => space_operations
                                    .supersede(caller, request, &ops, writer, &clock)
                                    .await
                                    .map(|(response, written, version)| {
                                        memories_written = written;
                                        schema_version = version;
                                        brain_ops::DispatchOutcome::single(
                                            brain_protocol::envelope::response::ResponseBody::MemorySupersede(response),
                                        )
                                    }),
                                brain_ops::OwnerRequest::MemoryGet(request) => space_operations
                                    .memory_get(caller, request)
                                    .await
                                    .map(brain_ops::DispatchOutcome::single),
                                brain_ops::OwnerRequest::SessionGet(request) => {
                                    let read = brain_ops::NativeSpaceRead::session_get(&caller, request)?;
                                    space_operations.read_space(caller, read).await
                                        .map(brain_ops::DispatchOutcome::single)
                                }
                                brain_ops::OwnerRequest::MemorySimilar(request) => space_operations
                                    .memory_similar(
                                        caller,
                                        request,
                                        deadline.expires_at(),
                                    )
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::ResponseBody::MemorySimilar(response),
                                    )),
                                brain_ops::OwnerRequest::MemoryInspect(request) => space_operations
                                    .inspect(caller, request)
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::MemoryInspect(Box::new(response)),
                                    )),
                                brain_ops::OwnerRequest::QueryExplain(request) => space_operations
                                    .explain(
                                        caller,
                                        request,
                                        authorized_ops.planner_ctx.config,
                                        deadline.expires_at(),
                                    )
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::QueryExplain(response),
                                    )),
                                brain_ops::OwnerRequest::Plan(request) => space_operations
                                    .plan(caller, request, &authorized_ops).await,
                                brain_ops::OwnerRequest::Reason(request) => space_operations
                                    .reason(caller, request, &authorized_ops).await,
                                brain_ops::OwnerRequest::Recall(request) => space_operations
                                    .recall(
                                        caller,
                                        request,
                                        id,
                                        &authorized_ops,
                                        deadline.expires_at(),
                                        &clock,
                                        credential,
                                    )
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::Recall(response),
                                    )),
                                brain_ops::OwnerRequest::SpaceCreate(request) => space_operations
                                    .create_admitted_until(caller, request, publication_cache, deadline)
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::SpaceCreate(response),
                                    )),
                                brain_ops::OwnerRequest::TxnBegin(request) => space_operations
                                    .begin_transaction(caller, request, &ops.txn_store)
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::TxnBegin(response),
                                    )),
                                brain_ops::OwnerRequest::TxnCommit(request) => space_operations
                                    .commit_transaction(
                                        caller,
                                        request.txn_id,
                                        Arc::clone(&ops.txn_store),
                                    )
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::TxnCommit(response),
                                    )),
                                brain_ops::OwnerRequest::TxnAbort(request) => space_operations
                                    .abort_transaction(
                                        caller,
                                        request.txn_id,
                                        Arc::clone(&ops.txn_store),
                                    )
                                    .await
                                    .map(|response| brain_ops::DispatchOutcome::single(
                                        brain_protocol::envelope::response::ResponseBody::TxnAbort(response),
                                    )),
                            },
                        }
                        })), || distrusting.distrust_after_panic(space)).await;
                        if result.is_ok() && !matches!(opcode, brain_protocol::Opcode::EncodeReq | brain_protocol::Opcode::RecallReq) {
                            clock.mark(Stage::Execute);
                        }
                        clock.mark(Stage::Respond);
                        let (stages_us, total_us) = clock.finish();
                        let outcome = crate::network::receipt_outcome(&result);
                        let mut receipt = brain_protocol::receipt::Receipt::new(opcode.as_u16(), id, outcome);
                        if space != brain_core::SpaceId::NIL {
                            receipt.space = Some(*space.0.as_bytes());
                        }
                        receipt.namespace = receipt_scope.map(|scope| scope.namespace);
                        receipt.memories_written = memories_written;
                        crate::network::record_embed_usage(&mut receipt, &embed_usage.snapshot());
                        if let Ok(brain_ops::DispatchOutcome::Single(body)) = &result {
                            use brain_protocol::envelope::response::ResponseBody;
                            let version = match body {
                                ResponseBody::Recall(response) => {
                                    receipt.memories_read = Some(response.memories.len() as u64);
                                    None
                                }
                                ResponseBody::SchemaGet(response) => Some(response.schema_version),
                                ResponseBody::SchemaUpload(response) => Some(response.schema_version),
                                ResponseBody::SchemaReplace(response) => Some(response.schema_version),
                                ResponseBody::SchemaDrop(response) => Some(response.schema_version),
                                _ => None,
                            };
                            schema_version = version.filter(|version| *version != 0).map(u64::from).or(schema_version);
                        }
                        receipt.schema_version = schema_version;
                        receipt.stages_us = stages_us;
                        receipt.total_us = total_us;
                        if switches.counters_enabled() {
                            recorder.borrow_mut().fold(&receipt);
                        }
                        #[cfg(feature = "telemetry")]
                        if let Some(trace_id) = trace_id {
                            let refused = matches!(outcome, brain_protocol::receipt::ReceiptOutcome::Refused { .. });
                            if switches.sampler().keeps(id, parent.is_some_and(|(_, _, sampled)| sampled), refused, total_us) {
                                let unix_now = match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
                                    Ok(elapsed) => u64::try_from(elapsed.as_nanos()).unwrap_or(u64::MAX),
                                    Err(error) => {
                                        debug!(%error, "trace timestamp unavailable");
                                        0
                                    }
                                };
                                spans.borrow_mut().push(brain_telemetry::SpanRecord::from_receipt(
                                    &receipt,
                                    trace_id,
                                    parent.map(|(_, span, _)| span),
                                    unix_now,
                                ));
                            }
                        }
                        // Overload refusals release the key for another attempt.
                        if let Some(reservation) = flight.filter(|_| {
                            !result.as_ref().is_err_and(|error| {
                                error.error_code() == brain_ops::ErrorCode::Overloaded
                            })
                        }) {
                            reservation.complete(receipt.clone()).await;
                        }
                        let receipt = match admin_replay {
                            Some(replay) if result.is_ok() && replay.matched() => {
                                original.map_or(receipt, |original| *original).into_replayed()
                            }
                            Some(_) => receipt,
                            None => original.map_or(receipt, |receipt| receipt.into_replayed()),
                        };
                        ShardReply { server_request_id: id, result: result.map_err(DispatchError::Op), receipt, trace_id }
                    })
                    .instrument(request_span)
                })
                .await;
            }
            ShardRequest::AppendWalRecord { record, reply_tx } => {
                // `Wal::append` is itself async (group-commit), so we
                // can't hold the cell borrow across the `.await`. Clone
                // the inner `Wal` reference is impossible (Wal is !Clone);
                // instead, we keep `Wal` inside `Rc<RefCell<Option<…>>>`
                // and take a short borrow to capture an `&Wal` pointer
                // that's owned by the `Rc`. The borrow stays alive for
                // the duration of one append, but releases on .await
                // suspension is unnecessary: a single executor task is
                // running at a time, so re-borrows can't race.
                // Implementation: just `borrow()` for the call window.
                let out = {
                    let wal_guard = shard.wal.borrow();
                    match wal_guard.as_ref() {
                        Some(wal) => {
                            // `wal.append` borrows `&self` (`Wal` uses
                            // interior mutability via RefCell<WalInner>),
                            // so holding the outer RefCell borrow is
                            // sound for the duration of the future.
                            // Single-threaded executor means no other
                            // task on this shard will reborrow.
                            wal.append(record)
                                .await
                                .map(|lsn| lsn.raw())
                                .map_err(ShardOpError::from)
                        }
                        None => Err(ShardOpError::Wal(WalError::DirectoryNotEmpty {
                            dir: std::path::PathBuf::new(),
                        })),
                    }
                };
                if reply_tx.send_async(out).await.is_err() {
                    debug!("AppendWalRecord reply dropped (caller gone)");
                }
            }
        }
    }
    let shutdown_started = std::time::Instant::now();
    debug!("shard main loop exiting (channel closed)");

    let (opener_stop, opener) = namespace_opener;
    opener_stop.set(true);
    opener.await;

    // Every detached dispatch returns its permit on drop, so holding all
    // max_in_flight permits proves that no dispatch is still in flight; no task-handle
    // bookkeeping is needed. This must complete before teardown begins because the
    // scheduler drain assumes no further background jobs will be enqueued, and the final
    // snapshot assumes the committed watermark it samples is final.
    for _ in 0..max_in_flight {
        let _ = permit_rx.recv_async().await;
    }
    let mut repair = Some((repair_stop, repair_task));
    let mut receipt_flush = Some(receipt_flush);
    let mut scheduler_drained = true;
    for part in ShardPart::teardown_order() {
        match part {
            ShardPart::RepairTask => {
                if let Some((stop, task)) = repair.take() {
                    let _ = stop.try_send(());
                    task.await;
                }
            }
            ShardPart::ReceiptFlush => {
                if let Some(flush) = receipt_flush.take() {
                    flush.cancel().await;
                    shard.receipts.flush().await;
                }
            }
            ShardPart::Workers => {
                if let Some(scheduler) = shard.scheduler.take() {
                    scheduler_drained = match scheduler.shutdown().await {
                        Ok(drained) => drained,
                        Err(e) => {
                            warn!(error = %e, "scheduler shutdown failed");
                            false
                        }
                    };
                }
            }
            ShardPart::SpaceRegistry => shard.space_operations.clone().close().await,
            ShardPart::ClassifierLanes => shard.classifier_offload.drain().await,
        }
    }

    // Flush the lexical indexes and stop statement embedding before tearing down the WAL.
    //
    // These are JOINED, not cancelled: their final `commit()` is durable
    // work, and a Glommio executor drops still-pending tasks once this
    // future returns. Detaching them lost exactly that commit — a hard
    // FORGET purges the redb `TEXTS` row inside the tombstone's own write
    // txn, but its lexical delete rides the indexer queue, so the text
    // stayed on disk and keyword-searchable after a graceful shutdown.
    //
    // The join is bounded. The op channel's senders sit behind `Arc`s in
    // `OpsContext` and the writer, so this cannot prove the queue is
    // closed; an unbounded wait would trade a stale index entry for a
    // hung shard join, which is strictly worse. On expiry we log and move
    // on — the same posture `bootstrap::shutdown` takes when a shard join
    // times out.
    let flush_wait =
        brain_ops::index::text_indexer::teardown_flush_wait(shard.lexical_indexes.writers());
    for (label, slot) in [
        ("memory_text", shard.memory_text_task.take()),
        ("statement_text", shard.statement_text_task.take()),
        ("statement_vector", shard.statement_vector_task.take()),
        ("memory_vector", shard.memory_vector_task.take()),
    ] {
        let Some((stop, task)) = slot else {
            continue;
        };
        // Best-effort: if the loop already exited via `Disconnected`
        // the send fails and the join below returns immediately.
        let _ = stop.send(());
        let flushed = glommio::timer::timeout(flush_wait, async move {
            task.await;
            Ok(())
        })
        .await
        .is_ok();
        if !flushed && label == "statement_vector" {
            error!(
                timeout_ms = flush_wait.as_millis() as u64,
                "statement vector task did not stop"
            );
        } else if !flushed {
            error!(
                indexer = label,
                timeout_ms = flush_wait.as_millis() as u64,
                "lexical indexer did not flush within timeout; \
                 recently indexed or deleted docs may be missing"
            );
        }
    }

    // Cancel the detached per-shard helper tasks BEFORE reclaiming the WAL.
    //
    // `wal_drain_task` holds a *shared* `RefCell` borrow of `shard.wal`
    // across its `wal.append_many(...).await`. It is an independently
    // spawned Glommio task, not a scheduler-driven adapter, so draining the
    // scheduler above does *not* guarantee it has dropped that borrow: on a
    // single-threaded executor it can be parked mid-append (borrow live)
    // when control returns here. If we called `shard.wal.borrow_mut()` while
    // that shared borrow was outstanding, the `RefCell` would panic
    // (`already borrowed`), aborting the shard thread mid-shutdown and
    // skipping the WAL/arena flush below.
    //
    // `cancel().await` drops the task's future — releasing any live borrow —
    // and joins it, so no shared borrow can be outstanding when we `take()`.
    // The main loop has already exited (its channel is closed) and the
    // scheduler is drained, so no new records can enqueue after this point.
    // Only a not-yet-acked, still-in-flight append is abandoned; every acked
    // write was fsynced before its LSN was returned, so WAL-before-ack holds
    // and no durable work is lost. The fanout task touches no shared state
    // but is cancelled here too so it can't keep the executor runnable.
    if let Some(t) = shard.wal_drain_task.take() {
        t.cancel().await;
    }
    if let Some(t) = shard.fanout_task.take() {
        t.cancel().await;
    }
    // With writes drained, persist the applied prefix before closing the WAL.
    // A shard with no indexed memories skips this final checkpoint.
    if !shard.ops.executor.index.is_empty() {
        if let Err(error) = shard.checkpoint_source.checkpoint().await {
            warn!(%error, "final checkpoint at shutdown failed; next start will replay more WAL");
        }
    }
    // Take the WAL out of its cell. The scheduler is drained and the WAL
    // drain task is cancelled/joined above, so no `Rc` clone of `shard.wal`
    // holds a live borrow. `take()` is therefore safe.
    let wal = shard.wal.borrow_mut().take();
    if let Some(wal) = wal {
        if let Err(e) = wal.shutdown().await {
            warn!(error = %e, "wal shutdown failed");
        }
    }
    let flush = shard.arena.borrow().msync_task();
    if let Err(e) = brain_blocking::spawn(flush).await {
        warn!(error = %e, "msync_all at shutdown failed");
    }
    ShardShutdownSummary {
        lexical: shard.lexical_readiness,
        scheduler_drained,
        duration_ms: shutdown_started.elapsed().as_millis() as u64,
    }
    .log();
}

// ---------------------------------------------------------------------------
// Extract-backfill selector
// ---------------------------------------------------------------------------

/// The space requeue an admin backfill selector names.
fn requeue_selector(
    selector: brain_protocol::BackfillSelector,
) -> brain_storage::wal::payload::DerivationRequeueSelector {
    use brain_protocol::BackfillSelector;
    use brain_storage::wal::payload::DerivationRequeueSelector;
    match selector {
        BackfillSelector::Memory(memory_id) => DerivationRequeueSelector::Memory(memory_id.into()),
        BackfillSelector::Since { since_unix_nanos } => DerivationRequeueSelector::CreatedSince {
            unix_nanos: since_unix_nanos,
        },
        BackfillSelector::All => DerivationRequeueSelector::All,
    }
}

// ---------------------------------------------------------------------------
// UUID helper
// ---------------------------------------------------------------------------

/// Select the newest bundle with a readable manifest.
/// A missing root or a scan with only missing or invalid manifests returns `Ok(None)`.
/// Other root or entry failures are discovery faults, as is a hard manifest
/// fault on a checkpoint newer than every readable bundle.
/// Once a bundle is selected, no older manifest is read.
fn find_latest_snapshot_dir(
    root: &Path,
) -> std::io::Result<Option<(PathBuf, snapshot_manifest::SnapshotManifest)>> {
    use snapshot_bundle::parse_snapshot_id;
    use snapshot_manifest::{SnapshotManifest, MANIFEST_FILE};
    use std::io::ErrorKind;

    let entries = match std::fs::read_dir(root) {
        Ok(entries) => entries,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error),
    };
    let mut candidates = Vec::new();
    for entry in entries {
        let entry = entry?;
        let Some(id) = entry.file_name().to_str().and_then(parse_snapshot_id) else {
            continue;
        };
        match entry.file_type() {
            Ok(kind) if kind.is_dir() => {}
            Ok(_) => continue,
            Err(error) if error.kind() == ErrorKind::NotFound => continue,
            Err(error) => return Err(error),
        }
        candidates.push((id, entry.path()));
    }
    candidates.sort_unstable_by_key(|&(id, _)| std::cmp::Reverse(id));
    for (id, path) in candidates {
        match SnapshotManifest::read_from(&path.join(MANIFEST_FILE)) {
            Ok(manifest) => return Ok(Some((path, manifest))),
            Err(error) if matches!(error.kind(), ErrorKind::NotFound | ErrorKind::InvalidData) => {
                debug!(snapshot_id = id, error = %error, "snapshot bundle skipped: manifest unreadable");
            }
            Err(error) => return Err(error),
        }
    }
    Ok(None)
}

fn clean_interrupted_snapshots(root: &Path) {
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        if !entry.file_type().is_ok_and(|kind| kind.is_dir()) {
            continue;
        }
        let name = entry.file_name();
        let id = name
            .to_str()
            .and_then(snapshot_bundle::parse_staging_snapshot_id);
        if let Some(id) = id {
            let path = entry.path();
            match std::fs::remove_dir_all(&path) {
                Ok(()) => warn!(
                    snapshot_id = id,
                    path = %path.display(),
                    "removed interrupted snapshot"
                ),
                Err(error) => warn!(
                    snapshot_id = id,
                    path = %path.display(),
                    %error,
                    "interrupted snapshot cleanup failed"
                ),
            }
        }
    }
}

/// Restore the memory graph from the newest published bundle and log one
/// outcome: loaded (DEBUG), no snapshot (INFO) or a fault (WARN with the
/// cause). Returns the graph, if restored, and the bundle directory the
/// derived indexes restore from; a discovery fault yields neither.
fn load_memory_snapshot(
    root: &Path,
    shard_uuid: [u8; 16],
    configured: IndexParams,
) -> (Option<HnswIndex>, Option<PathBuf>) {
    let (outcome, bundle_dir) = match find_latest_snapshot_dir(root) {
        Ok(Some((dir, manifest))) => (
            read_memory_snapshot(&dir, &manifest, shard_uuid, configured),
            Some(dir),
        ),
        Ok(None) => (Ok(None), None),
        Err(error) => (Err(HnswError::SnapshotIo(error)), None),
    };
    let index = match outcome {
        Ok(Some((index, taken_at_lsn))) => {
            debug!(taken_at_lsn, "memory HNSW snapshot loaded");
            Some(index)
        }
        Ok(None) => {
            info!("memory HNSW no snapshot");
            None
        }
        Err(HnswError::SnapshotParamsMismatch {
            snapshot_m,
            configured_m,
            snapshot_ef_construction,
            configured_ef_construction,
        }) => {
            warn!(
                snapshot_m,
                configured_m,
                snapshot_ef_construction,
                configured_ef_construction,
                "memory HNSW snapshot parameters changed; rebuilding"
            );
            None
        }
        Err(error) => {
            warn!(error = %error, "memory HNSW snapshot load failed");
            None
        }
    };
    (index, bundle_dir)
}

/// The bundle's memory graph, or `None` when the bundle published none.
fn read_memory_snapshot(
    dir: &Path,
    manifest: &snapshot_manifest::SnapshotManifest,
    shard_uuid: [u8; 16],
    configured: IndexParams,
) -> Result<Option<(HnswIndex, u64)>, HnswError> {
    if !manifest.memory_graph_present() {
        debug!(
            snapshot_id = manifest.checkpoint_id,
            "snapshot has no published memory HNSW graph"
        );
        return Ok(None);
    }
    let (index, taken_at_lsn) = SharedHnsw::load_snapshot(dir, "hnsw", shard_uuid)?;
    Ok(Some((
        index.with_configured_params(configured)?,
        taken_at_lsn,
    )))
}

#[derive(Debug, PartialEq, Eq)]
enum RecoverySource {
    Snapshot,
    Rebuilt,
    Empty,
}

struct MemoryIndexRecovery {
    source: RecoverySource,
    inserted: u64,
    forgotten: usize,
    unreadable_rows: usize,
}

impl MemoryIndexRecovery {
    fn log(&self, nodes: usize, epoch: u64, elapsed_ms: u64) {
        let source = match self.source {
            RecoverySource::Snapshot => "snapshot",
            RecoverySource::Rebuilt => "rebuilt",
            RecoverySource::Empty => "empty",
        };
        macro_rules! emit_recovery {
            ($level:expr) => {
                tracing::event!(
                    $level,
                    source,
                    nodes,
                    inserted = self.inserted,
                    forgotten = self.forgotten,
                    unreadable_rows = self.unreadable_rows,
                    epoch,
                    elapsed_ms,
                    "memory HNSW recovered"
                )
            };
        }
        if self.unreadable_rows > 0 {
            emit_recovery!(tracing::Level::WARN);
        } else {
            emit_recovery!(tracing::Level::DEBUG);
        }
    }
}

/// Reconcile an owned graph against the complete durable active set.
fn recover_memory_index(
    params: IndexParams,
    snapshot: Option<HnswIndex>,
    scan: brain_workers::hnsw_maint::RebuildScan<VECTOR_DIM>,
) -> Result<(HnswIndex, MemoryIndexRecovery), HnswError> {
    let unreadable_rows = scan.unreadable_rows();
    let (mut vectors, carry_forward) = scan.into_vectors_and_carry_forward();
    if let Some(index) = &snapshot {
        index.append_searchable_vectors(&carry_forward, &mut vectors);
    }
    let source = if snapshot.is_none() && vectors.is_empty() {
        RecoverySource::Empty
    } else {
        RecoverySource::Rebuilt
    };
    if let Some(mut index) = snapshot {
        let mut inserted = 0;
        let reconciled = vectors.iter().all(|(id, vector)| {
            if index.contains(*id) {
                !index.is_tombstoned(*id)
            } else {
                match index.insert(*id, vector) {
                    Ok(added) => {
                        inserted += u64::from(added);
                        true
                    }
                    Err(_) => false,
                }
            }
        });
        if reconciled {
            let active: std::collections::HashSet<_> = vectors.iter().map(|(id, _)| *id).collect();
            let forgotten: Vec<_> = index
                .id_map()
                .iter_forward()
                .map(|(bytes, _)| MemoryId::from_be_bytes(bytes))
                .filter(|id| !active.contains(id) && !index.is_tombstoned(*id))
                .collect();
            let forgotten_count = forgotten.len();
            for id in forgotten {
                index.mark_tombstoned(id)?;
            }
            return Ok((
                index,
                MemoryIndexRecovery {
                    source: RecoverySource::Snapshot,
                    inserted,
                    forgotten: forgotten_count,
                    unreadable_rows,
                },
            ));
        }
    }

    let (index, report) = brain_index::rebuild::rebuild_impl(params, vectors)?;
    Ok((
        index,
        MemoryIndexRecovery {
            source,
            inserted: report.memories_inserted,
            forgotten: 0,
            unreadable_rows,
        },
    ))
}

fn read_or_generate_uuid(path: &Path) -> Result<[u8; 16], ShardError> {
    use brain_storage::layout::SHARD_UUID_TEMP_FILE;

    let file_error = |source| ShardError::uuid_file(path.to_owned(), source);
    match std::fs::read(path) {
        Ok(bytes) => {
            let uuid = bytes.try_into().map_err(|other: Vec<u8>| {
                file_error(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    format!("shard.uuid expected 16 bytes, got {}", other.len()),
                ))
            })?;
            let temporary = path.with_file_name(SHARD_UUID_TEMP_FILE);
            match std::fs::remove_file(&temporary) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => return Err(file_error(error)),
            }
            // Complete publication even if the prior boot stopped after rename.
            std::fs::File::open(temporary.parent().expect("shard root"))
                .and_then(|root| root.sync_all())
                .map_err(file_error)?;
            Ok(uuid)
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            let bytes = *uuid::Uuid::now_v7().as_bytes();
            brain_storage::write_atomic_file(path, SHARD_UUID_TEMP_FILE, &bytes)
                .map_err(file_error)?;
            Ok(bytes)
        }
        Err(source) => Err(file_error(source)),
    }
}

// ---------------------------------------------------------------------------
// Compile-time invariants
// ---------------------------------------------------------------------------

const _: fn() = || {
    fn require_send_sync<T: Send + Sync>() {}
    require_send_sync::<ShardHandle>();
    require_send_sync::<Sender<ShardRequest>>();
    fn require_send<T: Send>() {}
    require_send::<ShardJoiner>();
};

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::snapshot_bundle::NewSnapshotManifest as _;
    use super::*;
    use brain_metadata::tables::namespace::NAMESPACE_BY_NAME_TABLE;
    use redb::ReadableTable;
    use tempfile::TempDir;

    fn wal_reply_record(kind: WalRecordKind, flags: u8) -> WalRecord {
        WalRecord {
            lsn: Lsn::ZERO,
            kind,
            flags,
            timestamp_ns: 0,
            space_id_lo64: 0,
            payload: Vec::new(),
        }
    }

    #[test]
    fn wal_reply_disposition_keeps_synced_mutation_until_exact_commit() {
        for kind in [
            WalRecordKind::Reclaim,
            WalRecordKind::SpaceEncode,
            WalRecordKind::SpaceTransaction,
            WalRecordKind::SpaceClaim,
            WalRecordKind::SpaceDerivation,
            WalRecordKind::SpaceEdit,
            WalRecordKind::SpaceUsage,
            WalRecordKind::SpaceSchema,
            WalRecordKind::SpaceLink,
            WalRecordKind::SpaceEntityVectors,
            WalRecordKind::SpaceRetire,
            WalRecordKind::SpaceSubjectErase,
            WalRecordKind::SpaceKeyRotation,
            WalRecordKind::SpaceConsolidation,
            WalRecordKind::OperationReceipt,
        ] {
            let watermark = RedbCommittedWatermark::sealed_through(10);
            let (reply, receiver) = flume::bounded(1);
            drop(receiver);
            WalReplyDisposition::for_records(&[wal_reply_record(kind, 0)]).complete(
                &watermark,
                reply,
                Ok(vec![brain_storage::wal::DurableLsn::fixture(Lsn(11))]),
            );

            let (reply, receiver) = flume::bounded(1);
            WalReplyDisposition::for_records(&[wal_reply_record(WalRecordKind::Encode, 0)])
                .complete(
                    &watermark,
                    reply,
                    Ok(vec![brain_storage::wal::DurableLsn::fixture(Lsn(12))]),
                );
            assert_eq!(
                receiver.try_recv().unwrap().unwrap(),
                [brain_storage::wal::DurableLsn::fixture(Lsn(12))]
            );
            watermark.commit(12, 12);
            assert_eq!(watermark.load(), 10, "{kind:?} must survive lost reply");
            watermark.commit(11, 11);
            assert_eq!(watermark.load(), 12);
        }
    }

    #[test]
    fn wal_reply_disposition_abandons_ordinary_writes_with_lost_replies() {
        // Writer records: the writer's own reservation abandons them when its
        // write fails after the WAL sync.
        for kind in [
            WalRecordKind::Encode,
            WalRecordKind::SpaceCreate,
            WalRecordKind::SpaceDelete,
            WalRecordKind::Link,
        ] {
            let watermark = RedbCommittedWatermark::sealed_through(10);
            let (reply, receiver) = flume::bounded(1);
            drop(receiver);
            WalReplyDisposition::for_records(&[wal_reply_record(kind, 0)]).complete(
                &watermark,
                reply,
                Ok(vec![brain_storage::wal::DurableLsn::fixture(Lsn(11))]),
            );
            watermark.reserve(12, 12);
            watermark.commit(12, 12);
            assert_eq!(watermark.load(), 12, "{kind:?} is abandoned with its reply");
        }
    }

    #[test]
    fn wal_reply_disposition_keeps_empty_and_failed_results_outside_metadata() {
        let watermark = RedbCommittedWatermark::sealed_through(10);

        let (reply, receiver) = flume::bounded(1);
        WalReplyDisposition::for_records(&[]).complete(&watermark, reply, Ok(Vec::new()));
        assert!(receiver.try_recv().unwrap().unwrap().is_empty());

        let (reply, receiver) = flume::bounded(1);
        WalReplyDisposition::for_records(&[wal_reply_record(WalRecordKind::SpaceEncode, 0)])
            .complete(&watermark, reply, Err(WalSinkError::Disconnected));
        assert!(matches!(
            receiver.try_recv().unwrap(),
            Err(WalSinkError::Disconnected)
        ));
    }

    struct WorkerSnapshotFixture {
        handle: Option<ShardHandle>,
        joiner: Option<ShardJoiner>,
        directory: Option<TempDir>,
    }

    impl WorkerSnapshotFixture {
        fn new() -> Self {
            let directory = TempDir::new().unwrap();
            let (handle, joiner) = spawn_shard(0, stub_spawn_config(directory.path())).unwrap();
            Self {
                handle: Some(handle),
                joiner: Some(joiner),
                directory: Some(directory),
            }
        }

        fn handle(&self) -> ShardHandle {
            self.handle.as_ref().unwrap().clone()
        }

        async fn stop(mut self) {
            drop(self.handle.take());
            let joiner = self.joiner.take().unwrap();
            tokio::task::spawn_blocking(move || joiner.join())
                .await
                .unwrap()
                .unwrap();
        }
    }

    impl Drop for WorkerSnapshotFixture {
        fn drop(&mut self) {
            drop(self.handle.take());
            if let Some(joiner) = self.joiner.take() {
                let directory = self.directory.take();
                std::thread::spawn(move || {
                    let _ = joiner.join();
                    drop(directory);
                });
            }
        }
    }

    struct WorkerSnapshotReadGate {
        entered: Receiver<()>,
        release: Sender<()>,
    }

    impl WorkerSnapshotReadGate {
        fn new() -> (Self, worker_status::PendingRead) {
            let (entered_tx, entered) = flume::bounded(1);
            let (release, release_rx) = flume::bounded(1);
            let read = Box::new(move || {
                let _ = entered_tx.try_send(());
                release_rx
                    .recv_timeout(std::time::Duration::from_secs(15))
                    .expect("test gate must release its blocking read");
                89
            });
            (Self { entered, release }, read)
        }

        async fn wait_until_entered(&self) {
            tokio::time::timeout(std::time::Duration::from_secs(5), self.entered.recv_async())
                .await
                .expect("status collector must reach the blocking pool")
                .unwrap();
        }

        fn release(self) {
            drop(self);
        }
    }

    impl Drop for WorkerSnapshotReadGate {
        fn drop(&mut self) {
            let _ = self.release.try_send(());
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn worker_snapshot_blocked_read_does_not_park_mailbox() {
        let fixture = WorkerSnapshotFixture::new();
        let (gate, read) = WorkerSnapshotReadGate::new();
        let handle = fixture.handle();
        let snapshot = tokio::spawn(async move { handle.scheduler_snapshot_with_read(read).await });
        gate.wait_until_entered().await;

        tokio::time::timeout(std::time::Duration::from_secs(2), fixture.handle().ping())
            .await
            .expect("a held status read must not park Ping")
            .unwrap();
        let data = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            fixture.handle().dispatch_op(
                RequestBody::TxnCommit(brain_protocol::envelope::request::TxnCommitRequest {
                    act_as: None,
                    txn_id: [91; 16],
                }),
                brain_ops::RequestCaller::for_tests(),
                tracing::Span::none(),
            ),
        )
        .await
        .expect("a held status read must not park data dispatch");
        assert!(
            matches!(data, Err(DispatchError::Op(OpError::SpaceRequired))),
            "an unscoped TXN_COMMIT is refused before its transaction is looked up: {data:?}"
        );
        gate.release();
        let metrics = snapshot.await.unwrap().unwrap();
        assert_eq!(
            metrics
                .iter()
                .find(|(_, kind, _)| *kind == WorkerKind::Extractor)
                .unwrap()
                .2
                .pending_work_estimate,
            89,
        );
        fixture.stop().await;
    }

    fn worker_snapshot_extractor_depth(snapshot: &worker_status::Snapshot) -> u64 {
        snapshot
            .iter()
            .find(|(_, kind, _)| *kind == WorkerKind::Extractor)
            .unwrap()
            .2
            .pending_work_estimate
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn worker_snapshot_budget_is_bounded() {
        let fixture = WorkerSnapshotFixture::new();
        let baseline = fixture
            .handle()
            .scheduler_snapshot_with_read(Box::new(|| 37))
            .await
            .unwrap();
        assert_eq!(worker_snapshot_extractor_depth(&baseline), 37);

        let (gate, read) = WorkerSnapshotReadGate::new();
        let handle = fixture.handle();
        let snapshot = tokio::spawn(
            async move { handle.scheduler_snapshot_with_read(read).await }.in_current_span(),
        );
        gate.wait_until_entered().await;
        let mut overlaps = tokio::task::JoinSet::new();
        for _ in 0..16 {
            let handle = fixture.handle();
            overlaps.spawn(
                async move {
                    tokio::time::timeout(
                        std::time::Duration::from_secs(2),
                        handle.scheduler_snapshot_with_read(Box::new(|| {
                            panic!("an over-budget status read must not run")
                        })),
                    )
                    .await
                    .expect("status saturation must not park the mailbox")
                    .unwrap()
                }
                .in_current_span(),
            );
        }
        while let Some(snapshot) = overlaps.join_next().await {
            assert_eq!(worker_snapshot_extractor_depth(&snapshot.unwrap()), 37);
        }
        tokio::time::timeout(std::time::Duration::from_secs(2), fixture.handle().ping())
            .await
            .expect("a held status read must not park Ping")
            .unwrap();
        gate.release();
        snapshot.await.unwrap().unwrap();
        fixture.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn worker_snapshot_cancel_keeps_actual_job_bounded() {
        let fixture = WorkerSnapshotFixture::new();
        let (gate, read) = WorkerSnapshotReadGate::new();
        let handle = fixture.handle();
        let snapshot = tokio::spawn(
            async move { handle.scheduler_snapshot_with_read(read).await }.in_current_span(),
        );
        gate.wait_until_entered().await;
        snapshot.abort();
        assert!(snapshot.await.unwrap_err().is_cancelled());
        let (ran, completed) = tokio::sync::oneshot::channel();
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            let cached = fixture
                .handle()
                .scheduler_snapshot_with_read(Box::new(move || {
                    let _ = ran.send(());
                    47
                }))
                .await
                .unwrap();
            assert!(
                completed.await.is_err(),
                "the held collector must keep the overlapping reader from running"
            );
            assert_eq!(worker_snapshot_extractor_depth(&cached), 0);
        })
        .await
        .expect("overlap must receive cached status and drop its reader");
        fixture.handle().ping().await.unwrap();
        gate.release();

        let recovered = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            loop {
                let (ran, completed) = tokio::sync::oneshot::channel();
                let snapshot = fixture
                    .handle()
                    .scheduler_snapshot_with_read(Box::new(move || {
                        let _ = ran.send(());
                        89
                    }))
                    .await
                    .unwrap();
                if completed.await.is_ok() {
                    break snapshot;
                }
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("completed blocking work must return its permit");
        assert_eq!(worker_snapshot_extractor_depth(&recovered), 89);
        fixture.stop().await;
    }

    struct WorkerSnapshotAdmin {
        address: std::net::SocketAddr,
        shutdown: crate::network::connection::ShutdownTrigger,
        task: Option<tokio::task::JoinHandle<std::io::Result<std::net::SocketAddr>>>,
        _directory: TempDir,
    }

    impl WorkerSnapshotAdmin {
        async fn new(handle: ShardHandle) -> Self {
            let directory = TempDir::new().unwrap();
            let auth =
                Arc::new(crate::auth::AuthStore::open(directory.path().join("auth.redb")).unwrap());
            let state = Arc::new(crate::admin::AdminState::new(
                Arc::new(vec![handle]),
                Arc::new(crate::network::connection::ConnectionMetrics::default()),
                Arc::new(crate::config::Config::for_tests()),
                Arc::new(crate::metrics::request::RequestMetrics::new()),
                auth,
                None,
            ));
            let (shutdown, signal) = crate::network::connection::ShutdownSignal::channel();
            let bound =
                crate::admin::AdminServer::new("127.0.0.1:0".parse().unwrap(), state, signal)
                    .bind()
                    .await
                    .unwrap();
            let address = bound.local_addr();
            let task = tokio::spawn(bound.serve().in_current_span());
            Self {
                address,
                shutdown,
                task: Some(task),
                _directory: directory,
            }
        }

        async fn post(&self, path: &str) -> String {
            self.request("POST", path).await
        }

        async fn get(&self, path: &str) -> String {
            let response =
                tokio::time::timeout(std::time::Duration::from_secs(2), self.request("GET", path))
                    .await
                    .expect("HTTP telemetry must not wait for depth collection");
            assert!(response.starts_with("HTTP/1.1 200 "), "{response}");
            let (_, body) = response.split_once("\r\n\r\n").unwrap();
            body.to_owned()
        }

        async fn request(&self, method: &str, path: &str) -> String {
            use tokio::io::{AsyncReadExt, AsyncWriteExt};
            let mut stream = tokio::net::TcpStream::connect(self.address).await.unwrap();
            let request = format!(
                "{method} {path} HTTP/1.1\r\nhost: localhost\r\nauthorization: Bearer test-admin-token\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
            );
            stream.write_all(request.as_bytes()).await.unwrap();
            let mut response = Vec::new();
            stream.read_to_end(&mut response).await.unwrap();
            String::from_utf8(response).unwrap()
        }

        async fn stop(mut self) {
            self.shutdown.signal();
            if let Some(mut task) = self.task.take() {
                if tokio::time::timeout(std::time::Duration::from_secs(2), &mut task)
                    .await
                    .is_err()
                {
                    task.abort();
                    let _ = task.await;
                    panic!("worker-control test admin must stop");
                }
            }
        }
    }

    impl Drop for WorkerSnapshotAdmin {
        fn drop(&mut self) {
            self.shutdown.signal();
            if let Some(task) = self.task.take() {
                task.abort();
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn worker_snapshot_registration_is_independent() {
        let fixture = WorkerSnapshotFixture::new();
        let admin = WorkerSnapshotAdmin::new(fixture.handle()).await;
        let (gate, read) = WorkerSnapshotReadGate::new();
        let handle = fixture.handle();
        let snapshot = tokio::spawn(
            async move { handle.scheduler_snapshot_with_read(read).await }.in_current_span(),
        );
        gate.wait_until_entered().await;

        let names = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            fixture.handle().registered_worker_names(),
        )
        .await
        .expect("registration lookup must not wait for depth collection")
        .unwrap();
        assert!(names.contains(&"decay"));
        let response = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            admin.post("/v1/workers/decay/stop"),
        )
        .await
        .expect("HTTP control must not wait for depth collection");
        let still_busy = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            fixture.handle().scheduler_snapshot(),
        )
        .await
        .expect("worker telemetry must not wait for depth collection")
        .unwrap();
        assert_eq!(still_busy.len(), names.len());
        for name in names {
            assert!(still_busy.iter().any(|(worker, _, _)| *worker == name));
        }
        gate.release();
        snapshot.await.unwrap().unwrap();
        admin.stop().await;
        fixture.stop().await;
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn worker_snapshot_held_collection_keeps_telemetry() {
        let fixture = WorkerSnapshotFixture::new();
        let handle = fixture.handle();
        let admin = WorkerSnapshotAdmin::new(handle.clone()).await;
        let names = handle.registered_worker_names().await.unwrap();
        let shard_id = handle.shard_id();
        let (gate, read) = WorkerSnapshotReadGate::new();
        let snapshot = tokio::spawn(
            async move { handle.scheduler_snapshot_with_read(read).await }.in_current_span(),
        );
        gate.wait_until_entered().await;

        let workers: serde_json::Value =
            serde_json::from_str(&admin.get("/v1/workers").await).unwrap();
        assert!(workers.get("errors").is_none());
        let roster = workers["workers"].as_array().unwrap();
        assert_eq!(roster.len(), names.len());
        for name in &names {
            assert!(roster
                .iter()
                .any(|entry| entry["name"].as_str() == Some(*name)));
        }

        let diagnostics_path = format!("/v1/diagnostics/debug-snapshot?shard={shard_id}");
        let diagnostics: serde_json::Value =
            serde_json::from_str(&admin.get(&diagnostics_path).await).unwrap();
        assert!(!diagnostics["workers"].as_array().unwrap().is_empty());

        let metrics = admin.get("/metrics").await;
        for name in names {
            let sample =
                format!("brain_worker_cycles_total{{shard=\"{shard_id}\",worker=\"{name}\"}} ");
            assert!(
                metrics.lines().any(|line| line.starts_with(&sample)),
                "{sample}"
            );
        }

        gate.release();
        let completed = snapshot.await.unwrap().unwrap();
        assert_eq!(worker_snapshot_extractor_depth(&completed), 89);

        let (gate, read) = WorkerSnapshotReadGate::new();
        let handle = fixture.handle();
        let snapshot = tokio::spawn(
            async move { handle.scheduler_snapshot_with_read(read).await }.in_current_span(),
        );
        gate.wait_until_entered().await;
        let cached = tokio::time::timeout(
            std::time::Duration::from_secs(2),
            fixture.handle().scheduler_snapshot(),
        )
        .await
        .expect("a held status read must serve the last completed depth")
        .unwrap();
        assert_eq!(worker_snapshot_extractor_depth(&cached), 89);
        gate.release();
        snapshot.await.unwrap().unwrap();

        admin.stop().await;
        fixture.stop().await;
    }

    #[test]
    fn worker_snapshot_fixture_configuration_preserves_other_knobs() {
        let before = ExtractorSpawnConfig::default();
        let after = before.clone().without_fixture_drain();
        assert_eq!(after.drain_per_cycle, 0);
        assert_eq!(after.interval_ms, before.interval_ms);
        assert_eq!(after.channel_capacity, before.channel_capacity);
        assert_eq!(after.skip_already_extracted, before.skip_already_extracted);
        assert_eq!(after.batch_size, before.batch_size);
        assert_eq!(
            format!("{:?}", after.retry_policy),
            format!("{:?}", before.retry_policy)
        );
    }

    #[test]
    fn worker_snapshot_queue_fault_counts_other_store() {
        let (directory, metadata) = catalog_fixture();
        let good_id = intern_ns(&metadata, "worker-depth-good");
        let bad_id = intern_ns(&metadata, "worker-depth-bad");
        let stores =
            activate_namespace_stores(0, directory.path(), metadata, fixture_partition(2)).unwrap();
        let good = stores.get(brain_core::NamespaceId::from(good_id)).unwrap();
        let bad = stores.get(brain_core::NamespaceId::from(bad_id)).unwrap();
        let write = good.write_txn().unwrap();
        brain_metadata::extraction_queue_enqueue(&write, MemoryId::from(1u128), 1).unwrap();
        write.commit().unwrap();
        let write = bad.write_txn().unwrap();
        write
            .delete_table(brain_metadata::tables::extraction_queue::EXTRACTION_QUEUE_TABLE)
            .unwrap();
        write.commit().unwrap();
        assert!(brain_metadata::extraction_queue_len(&bad.read_txn().unwrap()).is_err());
        assert_eq!(extraction_pending_work(&stores), 1);
    }

    #[test]
    fn extraction_backlog_coverage_known_empty_catalog_has_zero_depth_and_age() {
        let (directory, metadata) = catalog_fixture();
        let catalog = brain_storage::NamespaceCatalog::reconcile(directory.path(), &[]).unwrap();
        let stores = NamespaceStores::from_catalog(metadata, catalog);

        let backlog =
            extraction_backlog(&stores, &Default::default()).expect("empty catalog is measurable");
        assert!(backlog.is_complete());
        assert_eq!(backlog.depth, 0);
        assert_eq!(backlog.oldest_age_secs, 0);
    }

    #[test]
    fn extraction_backlog_coverage_adds_queued_space_derivations() {
        let (directory, metadata) = catalog_fixture();
        let catalog = brain_storage::NamespaceCatalog::reconcile(directory.path(), &[]).unwrap();
        let stores = NamespaceStores::from_catalog(metadata, catalog);
        let spaces = space_operations::SpaceDerivationBacklog::default();
        spaces.record(
            brain_workers::workers::SpaceDerivationTarget::new(
                brain_core::NamespaceId::from(7u32),
                brain_core::SpaceId::from([1; 16]),
            ),
            (3, 0),
        );

        let backlog = extraction_backlog(&stores, &spaces).expect("empty catalog is measurable");
        assert!(backlog.is_complete());
        assert_eq!(backlog.depth, 3);
    }

    #[test]
    fn extraction_backlog_coverage_requires_success_for_every_cataloged_store() {
        use brain_metadata::tables::extraction_queue::EXTRACTION_QUEUE_TABLE;

        let (directory, metadata) = catalog_fixture();
        let ready_id = brain_core::NamespaceId::from(intern_ns(&metadata, "queue-ready"));
        let late_id = brain_core::NamespaceId::from(intern_ns(&metadata, "queue-late"));
        let stores =
            activate_namespace_stores(0, directory.path(), metadata, fixture_partition(2)).unwrap();
        let ready = stores.get(ready_id).unwrap();
        let write = ready.write_txn().unwrap();
        brain_metadata::extraction_queue_enqueue(&write, MemoryId::from(1u128), 1).unwrap();
        write.commit().unwrap();

        assert_eq!(stores.unopened(), vec![late_id]);
        let complete =
            extraction_backlog(&stores, &Default::default()).expect("every queue was measured");
        assert!(complete.is_complete());
        assert_eq!(complete.depth, 1);
        assert!(complete.oldest_age_secs > 0);

        let late = stores.get(late_id).unwrap();
        let write = late.write_txn().unwrap();
        write.delete_table(EXTRACTION_QUEUE_TABLE).unwrap();
        write.commit().unwrap();
        let failed = extraction_backlog(&stores, &Default::default())
            .expect("healthy queues still yield an aggregate");
        assert!(!failed.is_complete());
        assert_eq!(failed.depth, 1);

        for (namespace, store) in stores.sweep_namespaces() {
            if namespace != late_id {
                let write = store.write_txn().unwrap();
                write.delete_table(EXTRACTION_QUEUE_TABLE).unwrap();
                write.commit().unwrap();
            }
        }
        assert!(extraction_backlog(&stores, &Default::default()).is_none());
    }

    fn write_snapshot_manifest(dir: &Path, id: u64, memory_graph_present: bool) {
        std::fs::create_dir(dir).unwrap();
        snapshot_manifest::SnapshotManifest::new(
            0,
            id,
            "00".repeat(16),
            0,
            Default::default(),
            memory_graph_present,
        )
        .write_to(&dir.join(snapshot_manifest::MANIFEST_FILE))
        .unwrap();
    }

    #[test]
    fn boot_skips_missing_memory_graph_without_warning() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use tracing_subscriber::layer::{Context, SubscriberExt};
        use tracing_subscriber::Layer;

        struct CountWarnings(Arc<AtomicUsize>);

        impl<S: tracing::Subscriber> Layer<S> for CountWarnings {
            fn on_event(&self, event: &tracing::Event<'_>, _ctx: Context<'_, S>) {
                if *event.metadata().level() == tracing::Level::WARN {
                    self.0.fetch_add(1, Ordering::Relaxed);
                }
            }
        }

        let root = TempDir::new().unwrap();
        let dir = root.path().join(format!("{:020}", 1));
        write_snapshot_manifest(&dir, 1, false);
        let warnings = Arc::new(AtomicUsize::new(0));
        let subscriber = tracing_subscriber::registry().with(CountWarnings(warnings.clone()));
        tracing::subscriber::with_default(subscriber, || {
            clean_interrupted_snapshots(root.path());
            assert!(
                load_memory_snapshot(root.path(), [0; 16], IndexParams::default())
                    .0
                    .is_none()
            );
            assert_eq!(warnings.load(Ordering::Relaxed), 0);

            let broken = root.path().join(format!("{:020}", 2));
            write_snapshot_manifest(&broken, 2, true);
            clean_interrupted_snapshots(root.path());
            assert!(
                load_memory_snapshot(root.path(), [0; 16], IndexParams::default())
                    .0
                    .is_none()
            );
            assert_eq!(warnings.load(Ordering::Relaxed), 1);
        });
    }

    #[test]
    fn boot_ignores_and_removes_interrupted_snapshot() {
        let root = TempDir::new().unwrap();
        let complete = root.path().join(format!("{:020}", 1));
        write_snapshot_manifest(&complete, 1, true);

        let mut index = HnswIndex::new(brain_index::IndexParams::default()).unwrap();
        let mut vector = [0.0; VECTOR_DIM];
        vector[0] = 1.0;
        index.insert(MemoryId::pack(0, 1, 1), &vector).unwrap();
        assert!(SharedHnsw::from_index(index)
            .0
            .save_snapshot(&complete, "hnsw", 0, [0; 16])
            .unwrap());

        let partial = snapshot_bundle::staging_dir(&root.path().join(format!("{:020}", 2)));
        std::fs::create_dir(&partial).unwrap();
        std::fs::write(partial.join("hnsw.brain"), b"partial").unwrap();
        let no_manifest = root.path().join(format!("{:020}", 3));
        std::fs::create_dir(&no_manifest).unwrap();
        let missing_field = root.path().join(format!("{:020}", 4));
        std::fs::create_dir(&missing_field).unwrap();
        let manifest_path = complete.join(snapshot_manifest::MANIFEST_FILE);
        let mut manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(manifest_path).unwrap()).unwrap();
        manifest
            .as_object_mut()
            .unwrap()
            .remove("memory_graph_present");
        std::fs::write(
            missing_field.join(snapshot_manifest::MANIFEST_FILE),
            serde_json::to_vec(&manifest).unwrap(),
        )
        .unwrap();

        clean_interrupted_snapshots(root.path());
        let (snapshot, dir) = load_memory_snapshot(root.path(), [0; 16], IndexParams::default());
        assert_eq!(dir, Some(complete));
        assert_eq!(snapshot.unwrap().len(), 1);
        assert!(!partial.exists());
    }

    /// File-local stub: substrate tests don't exercise embedding quality
    /// and must not reach a billed endpoint per `cargo test` invocation.
    /// Production paths go through the configured endpoint's dispatcher,
    /// built once at startup and scoped through the cue cache.
    struct TestStubDispatcher {
        fingerprint: [u8; 16],
    }
    impl Dispatcher for TestStubDispatcher {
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
            self.fingerprint
        }
    }

    pub fn stub_dispatcher() -> Arc<dyn Dispatcher> {
        Arc::new(TestStubDispatcher {
            fingerprint: NO_MODEL,
        })
    }

    fn stub_shard_deps() -> ShardDeps {
        ShardDeps::new(
            stub_dispatcher(),
            Arc::new(brain_embed::CueCache::disabled()),
            None,
            None,
            None,
            ShardClassifier::default(),
        )
    }

    #[tokio::test]
    async fn memories_list_visit_budget_applied() {
        use crate::classifier_native_fixture::support_harness::{
            start_with_real_keystore_from_config, stub_dispatcher,
        };
        use brain_ops::{DispatchOutcome, RequestCaller};
        use brain_protocol::{
            EncodeRequest, MemoryListDirWire, MemoryListRequest, MemoryListSortWire, ResponseBody,
            SpaceCreateRequest, WaitMode,
        };

        let dir = tempfile::tempdir().unwrap();
        let server = start_with_real_keystore_from_config(dir.path(), stub_dispatcher(), |cfg| {
            cfg.memory = toml::from_str("list_visit_budget = 5").unwrap();
        })
        .await;
        let handle = &server.handles[0];
        let namespace = "list-visit-budget";
        let space = "budget-test";
        let caller = RequestCaller::from_scope(
            brain_core::SpaceId::derive_from_string(namespace, space),
            [7; 16],
            [8; 16],
            namespace.into(),
            brain_metadata::api_keys::bits::FULL,
        )
        .with_space_string(space.into());
        let created = handle
            .dispatch_op(
                RequestBody::SpaceCreate(SpaceCreateRequest {
                    metadata: None,
                    act_as: None,
                    extraction: brain_protocol::ExtractionMode::Enabled,
                }),
                caller.clone().with_operation_key([21; 16]),
                tracing::Span::none(),
            )
            .await
            .unwrap();
        assert!(matches!(
            created,
            DispatchOutcome::Single(ResponseBody::SpaceCreate(response)) if response.created
        ));

        let list = MemoryListRequest {
            sort: MemoryListSortWire::Created,
            dir: MemoryListDirWire::Asc,
            limit: 50,
            cursor: Vec::new(),
            kinds: Vec::new(),
            q: None,
            state: Default::default(),
            pipeline: None,
            speaker: None,
            entity: None,
            session: None,
            ids: Vec::new(),
            ingested_from: None,
            ingested_to: None,
            act_as: None,
        };
        let sparse = MemoryListRequest {
            session: Some(u64::MAX),
            ..list.clone()
        };
        let mut first_page_ids = Vec::new();
        for index in 1..=20 {
            let result = handle
                .dispatch_op(
                    RequestBody::Encode(EncodeRequest {
                        source_context: None,
                        text: format!("Budget fixture memory {index}"),
                        session_id: 0,
                        txn_id: None,
                        act_as: None,
                        wait: WaitMode::Ack,
                        allow_duplicates: true,
                    }),
                    caller.clone().with_operation_key([index; 16]),
                    tracing::Span::none(),
                )
                .await
                .unwrap();
            assert!(matches!(
                result,
                DispatchOutcome::Single(ResponseBody::Encode(_))
            ));
            if index == 10 || index == 20 {
                let answer = handle
                    .dispatch_op(
                        RequestBody::MemoryList(list.clone()),
                        caller.clone(),
                        tracing::Span::none(),
                    )
                    .await
                    .unwrap();
                let DispatchOutcome::Single(ResponseBody::MemoryList(page)) = answer else {
                    panic!("expected a memory page, got {answer:?}");
                };
                assert_eq!(page.items.len(), 5);
                assert!(!page.next_cursor.is_empty());
                let boundary = page.items[4].ingested_at;
                assert_eq!(page.scanned_through, Some(boundary));
                let answer = handle
                    .dispatch_op(
                        RequestBody::MemoryList(sparse.clone()),
                        caller.clone(),
                        tracing::Span::none(),
                    )
                    .await
                    .unwrap();
                let DispatchOutcome::Single(ResponseBody::MemoryList(page_sparse)) = answer else {
                    panic!("expected a sparse memory page, got {answer:?}");
                };
                assert!(page_sparse.items.is_empty());
                assert!(!page_sparse.next_cursor.is_empty());
                assert_eq!(page_sparse.scanned_through, Some(boundary));

                let ids: Vec<_> = page.items.iter().map(|item| item.memory_id).collect();
                if index == 10 {
                    first_page_ids = ids;
                } else {
                    assert_eq!(first_page_ids, ids);
                }
            }
        }
        server.stop().await;
    }

    /// When a server's stop returns, every store file its shards opened is
    /// closed: the same data directory reopens at once, round after round,
    /// with writes and their background derivations in flight at each stop.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_stopped_server_has_closed_every_store_it_opened() {
        use crate::classifier_native_fixture::support_harness::{
            start_with_provider_from_config, stub_dispatcher, ProviderKey,
        };
        use crate::classifier_native_fixture::{generation_records, Client, NAMESPACE, TARGET};

        const ROUNDS: usize = 30;
        let dir = tempfile::tempdir().unwrap();
        for round in 0..ROUNDS {
            let server = start_with_provider_from_config(
                dir.path(),
                stub_dispatcher(),
                ProviderKey {
                    namespace: NAMESPACE,
                    provider: "openai",
                    base_url: "https://provider.invalid/v1",
                    model: "fixture-chat",
                    api_key: "sk-fixture-stop-reopen",
                },
                |_| {},
            )
            .await;
            let mut client = Client::connect(&server).await;
            if round == 0 {
                client.create_space(TARGET).await;
            }
            client
                .encode(
                    TARGET,
                    &format!("Ada met Grace in London on visit {round}."),
                )
                .await;
            drop(client);
            server.stop().await;
            let records = generation_records(dir.path(), TARGET);
            if let Err(error) = brain_metadata::MetadataDb::open(&records) {
                panic!("round {round}: the stopped server still holds its records: {error}");
            }
        }
    }

    /// A shard thread's blocking pool waits for its lanes at most the
    /// server's shard drain budget, unless a caller sets its own.
    #[test]
    fn shard_blocking_drain_is_the_shard_drain_budget() {
        let cfg = crate::config::Config::for_tests();
        let spawn = ShardSpawnConfig::from_config(&cfg, stub_shard_deps()).unwrap();
        assert_eq!(
            spawn.blocking_drain,
            crate::shutdown::DEFAULT_SHARD_DRAIN_BUDGET
        );
        let fixture = stub_spawn_config(TempDir::new().unwrap().path());
        assert_eq!(
            fixture.blocking_drain,
            crate::shutdown::DEFAULT_SHARD_DRAIN_BUDGET
        );
        let set = fixture.with_blocking_drain(std::time::Duration::from_millis(5));
        assert_eq!(set.blocking_drain, std::time::Duration::from_millis(5));
    }

    /// A shard thread whose blocking job is stuck past its drain deadline
    /// still exits at that deadline, and its close logs a WARN naming the
    /// pool and the stuck lane.
    #[test]
    fn a_shard_thread_whose_blocking_job_is_stuck_exits_at_its_drain_deadline() {
        use std::io::Write;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Mutex;
        use std::time::{Duration, Instant};

        #[derive(Clone, Default)]
        struct LogBuffer(Arc<Mutex<Vec<u8>>>);

        impl Write for LogBuffer {
            fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
                self.0.lock().unwrap().write(bytes)
            }

            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        let drain = Duration::from_millis(200);
        let release = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
        let started = Arc::new(AtomicBool::new(false));
        let log = LogBuffer::default();
        let (job_release, job_started, writer) =
            (Arc::clone(&release), Arc::clone(&started), log.clone());
        let stopping = Instant::now();
        let shard_thread = glommio::LocalExecutorBuilder::default()
            .name("brain-shard-stuck")
            .spawn(move || {
                install_blocking_pool();
                async move {
                    let running = Arc::clone(&job_started);
                    let stuck = brain_blocking::spawn(move || {
                        running.store(true, Ordering::SeqCst);
                        let (open, opened) = &*job_release;
                        let mut open = open.lock().unwrap();
                        while !*open {
                            open = opened.wait(open).unwrap();
                        }
                    });
                    drop(stuck);
                    while !job_started.load(Ordering::SeqCst) {
                        glommio::timer::sleep(Duration::from_millis(5)).await;
                    }
                    let subscriber = tracing_subscriber::fmt()
                        .json()
                        .with_max_level(tracing::Level::WARN)
                        .with_writer(move || writer.clone())
                        .finish();
                    let closing = Instant::now();
                    let drained = tracing::subscriber::with_default(subscriber, || {
                        brain_blocking::close(drain).expect("the shard thread has its pool")
                    });
                    (drained, closing.elapsed())
                }
            })
            .unwrap();
        let (drained, closed_in) = shard_thread.join().unwrap();
        let stopped_in = stopping.elapsed();
        {
            let (open, opened) = &*release;
            *open.lock().unwrap() = true;
            opened.notify_all();
        }

        assert!(
            closed_in >= drain && closed_in < drain + Duration::from_secs(2),
            "the close waited {closed_in:?} against a {drain:?} deadline"
        );
        assert!(
            stopped_in < drain + Duration::from_secs(5),
            "the shard thread took {stopped_in:?} to exit"
        );
        assert_eq!(drained.running_lanes().len(), 1, "{drained:?}");
        let bytes = log.0.lock().unwrap();
        let events: Vec<serde_json::Value> = serde_json::Deserializer::from_slice(&bytes)
            .into_iter()
            .collect::<Result<_, _>>()
            .unwrap();
        let warn = events
            .iter()
            .find(|event| {
                event["fields"]["message"]
                    == "blocking pool drain deadline passed; lanes left detached"
            })
            .expect("the close logs the stuck lane");
        assert_eq!(warn["level"], "WARN");
        let pool = warn["fields"]["pool"].as_str().expect("the pool is named");
        assert!(pool.starts_with("blk-brain-shard-stuck"), "{pool}");
        assert_eq!(warn["fields"]["running"], 1);
        assert_eq!(
            warn["fields"]["running_lanes"],
            drained.running_lanes()[0].to_string()
        );
    }

    #[test]
    fn memories_forget_grace_reaches_workers_from_config() {
        #[derive(serde::Deserialize)]
        struct MemorySection {
            memory: crate::config::MemoryConfig,
        }

        let mut cfg = crate::config::Config::for_tests();
        let section: MemorySection = toml::from_str("[memory]\nforget_grace = 2\n").unwrap();
        cfg.memory = section.memory;

        let spawn = ShardSpawnConfig::from_config(&cfg, stub_shard_deps()).unwrap();
        assert_eq!(
            spawn.forget_grace,
            ForgetGrace::new(std::time::Duration::from_secs(2)).unwrap()
        );
    }

    #[test]
    fn memories_history_policy_reaches_spawn_config() {
        #[derive(serde::Deserialize)]
        struct MemorySection {
            memory: crate::config::MemoryConfig,
        }

        let mut cfg = crate::config::Config::for_tests();
        let section: MemorySection =
            toml::from_str("[memory]\nmax_entries_per_memory = 7\nmax_age = 11\n").unwrap();
        cfg.memory = section.memory;

        let spawn = ShardSpawnConfig::from_config(&cfg, stub_shard_deps()).unwrap();
        let expected = brain_metadata::HistoryRetention::new(
            std::num::NonZeroU32::new(7).unwrap(),
            std::num::NonZeroU64::new(11_000_000_000).unwrap(),
        );
        assert_eq!(
            format!("{:?}", spawn.history_retention),
            format!("{expected:?}")
        );
    }

    #[test]
    fn memories_history_policy_installs_on_space_owner() {
        let dir = TempDir::new().unwrap();
        let mut cfg = stub_spawn_config(dir.path());
        let expected = brain_metadata::HistoryRetention::new(
            std::num::NonZeroU32::new(7).unwrap(),
            std::num::NonZeroU64::new(11_000_000_000).unwrap(),
        );
        cfg.history_retention = expected;

        let (handle, joiner) = spawn_shard(0, cfg).unwrap();
        let (reply_tx, reply_rx) = flume::bounded(1);
        let job: SubscriptionReadJob = Box::new(move |spaces| {
            Box::pin(async move {
                reply_tx
                    .send_async(spaces.history_retention())
                    .await
                    .unwrap();
            })
        });
        assert!(handle.tx.send(ShardRequest::SubscriptionRead(job)).is_ok());
        let installed = reply_rx.recv_timeout(std::time::Duration::from_secs(5));
        drop(handle);
        joiner.join().unwrap();

        assert_eq!(format!("{:?}", installed.unwrap()), format!("{expected:?}"));
    }

    #[tokio::test(flavor = "current_thread")]
    async fn memories_history_expiry_scheduler() {
        use std::num::{NonZeroU32, NonZeroU64};
        use std::time::Duration;

        use brain_metadata::{
            append_history, select_active_space, HistoryChange, HistoryEvent, HistoryPosition,
            HistoryRetention, HistorySnapshot,
        };
        use redb::{ReadableTableMetadata, TableDefinition};

        const DAY_NS: u64 = 86_400_000_000_000;
        const MEMORIES: u64 = 15;
        const ENTRIES: TableDefinition<&[u8], &[u8]> = TableDefinition::new("__memory_history");
        type AgeKey = ((u64, u64, u16, u16), u128);
        const AGE: TableDefinition<AgeKey, ()> = TableDefinition::new("__memory_history_by_age");

        let (root, keys, caller) = space_operations::published_encode_fixture();
        let shard_root = root.path().join("0");
        let retention = HistoryRetention::new(
            NonZeroU32::new(100).unwrap(),
            NonZeroU64::new(DAY_NS).unwrap(),
        );
        let mut config = stub_spawn_config(root.path()).with_generation_custody(Some(keys.clone()));
        config.history_retention = retention;
        config.frame_reclaim.enabled = false;

        let shared = Arc::new(MetadataDb::open(ShardPaths::at(&shard_root).metadata_db()).unwrap());
        let namespace = brain_metadata::namespace::namespace_lookup_by_name(
            &shared.read_txn().unwrap(),
            &caller.namespace,
        )
        .unwrap()
        .unwrap();
        drop(shared);
        let memory = |slot| MemoryId::pack(namespace.raw(), slot, 1);
        let with_records = |visit: &dyn Fn(&MetadataDb)| {
            let shared =
                Arc::new(MetadataDb::open(ShardPaths::at(&shard_root).metadata_db()).unwrap());
            let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
            let paths = stores.catalog().lookup(namespace).unwrap();
            let control = stores.get(namespace).unwrap();
            let (_, mut keystore, ring) = keys
                .open_generation_custody_existing(&paths)
                .unwrap()
                .into_parts();
            let selected = select_active_space(
                &control,
                stores.catalog(),
                namespace,
                caller.space_id,
                &mut keystore,
                &ring,
                NonZeroU64::MIN,
            )
            .unwrap();
            let (db, pin) = selected
                .pin()
                .unwrap()
                .open_clean_pinned(NonZeroUsize::new(4 * 1024 * 1024).unwrap())
                .unwrap();
            visit(&db);
            drop(db);
            drop(pin);
        };

        let recent = brain_ops::clock::now_unix_nanos();
        let expired = recent - 2 * DAY_NS;
        with_records(&|db| {
            let txn = db.write_txn().unwrap();
            for slot in 1..=MEMORIES {
                append_history(
                    &txn,
                    memory(slot),
                    if slot == MEMORIES { recent } else { expired },
                    slot,
                    &[HistoryEvent {
                        change: HistoryChange::Stored,
                        by_memory: None,
                        actor: None,
                    }],
                    retention,
                )
                .unwrap();
            }
            txn.commit().unwrap();
            let read = db.read_txn().unwrap();
            assert_eq!(read.open_table(ENTRIES).unwrap().len().unwrap(), MEMORIES);
            assert_eq!(read.open_table(AGE).unwrap().len().unwrap(), MEMORIES);
        });

        let (handle, joiner) = space_operations::spawn_fixture_shard(config).unwrap();
        let cycle = tokio::time::timeout(Duration::from_secs(10), async {
            assert_eq!(
                handle.space_registry_sample().await.unwrap().cold_opens(),
                0
            );
            let registered = handle.registered_worker_names().await.unwrap();
            assert!(!registered.contains(&WorkerKind::FrameReclaim.name()));
            assert!(handle
                .worker_control(
                    WorkerKind::HistoryExpiry.name().into(),
                    WorkerAction::RunNow
                )
                .await
                .unwrap());
            loop {
                let (_, _, snapshot) = handle
                    .scheduler_snapshot_with_read(Box::new(|| 0))
                    .await
                    .unwrap()
                    .into_iter()
                    .find(|(_, kind, _)| *kind == WorkerKind::HistoryExpiry)
                    .unwrap();
                assert_eq!(snapshot.errors_total, 0);
                assert_eq!(snapshot.panics_total, 0);
                if snapshot.processed_total > 0 {
                    break snapshot.processed_total;
                }
                tokio::time::sleep(Duration::from_millis(20)).await;
            }
        })
        .await;
        drop(handle);
        joiner.join().unwrap();
        assert_eq!(cycle.expect("history expiry cycle timed out"), MEMORIES - 1);

        with_records(&|db| {
            let read = db.read_txn().unwrap();
            assert_eq!(read.open_table(ENTRIES).unwrap().len().unwrap(), 1);
            assert_eq!(read.open_table(AGE).unwrap().len().unwrap(), 1);
            let snapshot = HistorySnapshot::open(&read, retention, recent).unwrap();
            for slot in 1..MEMORIES {
                let page = snapshot
                    .page(memory(slot), None, NonZeroUsize::MIN)
                    .unwrap();
                assert!(page.items.is_empty());
                assert_eq!(
                    page.truncated_before,
                    Some(HistoryPosition::new(expired, slot, 0))
                );
            }
            let page = snapshot
                .page(memory(MEMORIES), None, NonZeroUsize::MIN)
                .unwrap();
            assert_eq!(page.items.len(), 1);
            assert_eq!(
                page.items[0].position,
                HistoryPosition::new(recent, MEMORIES, 0)
            );
            assert!(page.truncated_before.is_none());
        });
    }

    #[test]
    fn from_config_maps_resolved_settings() {
        let mut cfg = crate::config::Config::for_tests();
        cfg.hnsw.pending_capacity = PendingCapacity::new(1_000).unwrap();
        cfg.hnsw.m = 32;
        cfg.storage.shard_count = Some(3);
        cfg.rerank.enabled = true;
        cfg.workers.frame_reclaim.enabled = true;
        cfg.workers.frame_reclaim.period_seconds = 172_800;
        cfg.workers.frame_reclaim.batch_size = 3;
        cfg.workers.frame_reclaim.frame_ceiling = 7;

        let spawn = ShardSpawnConfig::from_config(&cfg, stub_shard_deps()).unwrap();

        assert_eq!(spawn.pending_capacity, cfg.hnsw.pending_capacity);
        assert_eq!(spawn.index_params, cfg.hnsw.index_params());
        assert_eq!(spawn.total_shards, cfg.storage.shards());
        assert_eq!(spawn.rerank.enabled, cfg.rerank.enabled);
        let frame_reclaim = cfg.workers.frame_reclaim.worker_config();
        assert_eq!(spawn.frame_reclaim.enabled, frame_reclaim.enabled);
        assert_eq!(spawn.frame_reclaim.interval, frame_reclaim.interval);
        assert_eq!(spawn.frame_reclaim.batch_size, frame_reclaim.batch_size);
        assert_eq!(spawn.frame_reclaim.max_runtime, frame_reclaim.max_runtime);
        assert_eq!(spawn.frame_reclaim_knobs.frame_ceiling, 7);
    }

    #[test]
    fn extraction_token_policies_reach_the_shard_when_configured() {
        let source = include_str!("../../../../config/dev.toml");
        let cfg = toml::from_str(source).unwrap();
        let spawn = ShardSpawnConfig::from_config(&cfg, stub_shard_deps()).unwrap();
        assert_eq!(spawn.llm.extractor_max_tokens, None);
        assert_eq!(spawn.llm.compose_window_tokens, None);

        let mut configured: toml::Value = toml::from_str(source).unwrap();
        configured["extractors"]["llm"]
            .as_table_mut()
            .unwrap()
            .insert("max_tokens".into(), toml::Value::Integer(32_000));
        configured["extractors"]["llm"]
            .as_table_mut()
            .unwrap()
            .insert("compose_window_tokens".into(), toml::Value::Integer(2048));
        let cfg = configured.try_into().unwrap();
        let spawn = ShardSpawnConfig::from_config(&cfg, stub_shard_deps()).unwrap();
        assert_eq!(spawn.llm.extractor_max_tokens, Some(32_000));
        assert_eq!(
            spawn
                .llm
                .compose_window_tokens
                .map(std::num::NonZeroU32::get),
            Some(2048)
        );
    }

    #[test]
    fn from_config_rejects_pending_capacity_below_txn_limit() {
        let mut cfg = crate::config::Config::for_tests();
        cfg.hnsw.pending_capacity = PendingCapacity::new(999).unwrap();

        assert!(matches!(
            ShardSpawnConfig::from_config(&cfg, stub_shard_deps()),
            Err(ShardSpawnConfigError::PendingCapacityBelowTxnLimit {
                capacity: 999,
                limit: 1_000,
            })
        ));
    }

    #[test]
    fn retrieval_config_rejects_retired_subject_limits() {
        let error = toml::from_str::<crate::config::RetrievalConfig>(
            "[subject_recall]\nmax_subjects = 0\n",
        )
        .unwrap_err();
        assert!(error.to_string().contains("unknown field `subject_recall`"));
    }

    #[test]
    fn default_pending_capacity_admits_a_maximum_size_transaction() {
        assert!(ShardSpawnConfig::validate_pending_capacity(PendingCapacity::default()).is_ok());
    }

    /// A data directory holding generation custody keys and no namespace:
    /// the namespace a test's first create admits is the only one its shard
    /// catalog names, so no other tenant's store competes for a namespace
    /// store slot.
    fn custody_only_root() -> (tempfile::TempDir, Arc<keys::KeystoreKeySources>) {
        let root = tempfile::tempdir().unwrap();
        let keystore = crate::config::KeystoreConfig {
            dir: Some(root.path().join("keys")),
            replica_dir: Some(root.path().join("replica")),
            signing_seed: None,
        };
        let keys = Arc::new(keys::open(&keystore, root.path(), None).unwrap());
        (root, keys)
    }

    #[tokio::test(flavor = "current_thread")]
    async fn publication_cache_admission() {
        use brain_core::CacheConsumer;
        use brain_metadata::SpacePlacements;
        use brain_protocol::SpaceCreateRequest;
        use brain_storage::SpaceGenerationPaths;

        let (root, keys) = custody_only_root();
        let shard_root = root.path().join("0");
        let caller = brain_ops::RequestCaller::from_scope(
            brain_core::SpaceId::from([45; 16]),
            [7; 16],
            [8; 16],
            "publication-admission".into(),
            brain_metadata::api_keys::bits::ENCODE,
        )
        .with_space_string("publication-existing".into());
        // A first boot publishes the space every later refusal must leave as
        // it is.
        {
            let config =
                stub_spawn_config(root.path()).with_generation_custody(Some(Arc::clone(&keys)));
            let (handle, joiner) = spawn_shard(0, config).unwrap();
            let existing = handle
                .dispatch_op(
                    RequestBody::SpaceCreate(SpaceCreateRequest {
                        metadata: None,
                        act_as: None,
                        extraction: brain_protocol::ExtractionMode::Enabled,
                    }),
                    caller.clone(),
                    tracing::Span::none(),
                )
                .await
                .expect("publish the existing space");
            assert!(matches!(
                existing,
                brain_ops::DispatchOutcome::Single(brain_protocol::ResponseBody::SpaceCreate(response))
                    if response.created
            ));
            drop(handle);
            tokio::task::spawn_blocking(move || joiner.join())
                .await
                .unwrap()
                .unwrap();
        }
        let new_space = brain_core::SpaceId::from([47; 16]);
        let inspect = || {
            let shared =
                Arc::new(MetadataDb::open(ShardPaths::at(&shard_root).metadata_db()).unwrap());
            let namespace = brain_metadata::namespace::namespace_lookup_by_name(
                &shared.read_txn().unwrap(),
                &caller.namespace,
            )
            .unwrap()
            .unwrap();
            let stores = NamespaceStores::try_new(shared, &shard_root).unwrap();
            let paths = stores.catalog().lookup(namespace).unwrap();
            let control = stores.get(namespace).unwrap();
            let placements =
                SpacePlacements::new(control.db(), paths.uuid(), std::num::NonZeroU64::MIN)
                    .unwrap();
            let active = placements.lookup(caller.space_id).unwrap().unwrap();
            let generation =
                SpaceGenerationPaths::new(&shard_root, &paths, active.intent().identity()).unwrap();
            let manifest = std::fs::read(generation.publication_record()).unwrap();
            let records = std::fs::metadata(generation.records()).unwrap();
            use std::os::unix::fs::MetadataExt;
            (
                active,
                manifest,
                records.dev(),
                records.ino(),
                placements.lookup(new_space).unwrap(),
            )
        };
        let before = inspect();
        assert!(before.4.is_none());

        let consumer = CacheConsumer::SpacePublicationPageCaches;
        let bounds = brain_core::bounds::MachineBounds {
            blocking_lanes_min: 1,
            ..*brain_core::bounds::active()
        };
        let bytes = bounds.space_publication_cache_bytes_per_store;
        let boot = crate::machine::reserve_boot_memory(None, &bounds).unwrap();
        let budget = boot.runtime_envelope(0, consumer).unwrap();
        let config = stub_spawn_config(root.path())
            .with_generation_custody(Some(keys))
            .with_runtime_memory(&boot, 0);
        let (handle, joiner) = spawn_shard(0, config).unwrap();
        let admitted_caller = brain_ops::RequestCaller::from_scope(
            brain_core::SpaceId::from([46; 16]),
            [7; 16],
            [8; 16],
            caller.namespace.clone(),
            brain_metadata::api_keys::bits::ENCODE,
        )
        .with_space_string("publication-admitted".into());
        let admitted = handle
            .dispatch_op(
                RequestBody::SpaceCreate(SpaceCreateRequest {
                    metadata: None,
                    act_as: None,
                    extraction: brain_protocol::ExtractionMode::Enabled,
                }),
                admitted_caller,
                tracing::Span::none(),
            )
            .await
            .expect("create fits with one publication cache available");
        assert!(matches!(
            admitted,
            brain_ops::DispatchOutcome::Single(brain_protocol::ResponseBody::SpaceCreate(response))
                if response.created
        ));
        assert_eq!(budget.reserved_by(consumer), 0);

        let create = || {
            RequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: None,
                act_as: None,
                extraction: brain_protocol::ExtractionMode::Enabled,
            })
        };
        let caller_for = |space: [u8; 16], name: &str| {
            brain_ops::RequestCaller::from_scope(
                brain_core::SpaceId::from(space),
                [7; 16],
                [8; 16],
                caller.namespace.clone(),
                brain_metadata::api_keys::bits::ENCODE,
            )
            .with_space_string(name.into())
        };

        let occupied = budget.reserve(consumer, bytes).unwrap();
        let short_deadline = brain_protocol::envelope::RequestEnvelope {
            timeout_ms: std::num::NonZeroU32::new(200),
            ..Default::default()
        };
        let asked = std::time::Instant::now();
        let refused = handle
            .dispatch_operation(
                create(),
                caller_for([47; 16], "publication-admission"),
                tracing::Span::none(),
                short_deadline,
                brain_telemetry::StageClock::start(),
                None,
            )
            .await
            .map(|reply| reply.result);
        let waited = asked.elapsed();
        // The deadline refusal is an overload, so it carries the hint every
        // overload refusal gives.
        let overload_hint = brain_ops::OpError::Overloaded(String::new()).retry_after_ms();
        assert!(overload_hint.is_some());
        assert!(
            matches!(
                refused,
                Ok(Err(DispatchError::Op(ref error)))
                    if error.error_code() == brain_ops::ErrorCode::Overloaded
                        && error.retry_after_ms() == overload_hint
                        && error.to_string().contains(
                            "no space publication cache was released before the request deadline"
                        )
            ),
            "expected the deadline admission refusal with the overload retry hint, got {refused:?}"
        );
        assert!(
            waited >= std::time::Duration::from_millis(200)
                && waited < std::time::Duration::from_secs(5),
            "the refusal waits for the request's own deadline, not the service default: {waited:?}"
        );

        let released = std::time::Duration::from_millis(100);
        let asked = std::time::Instant::now();
        let (waiting, ()) = tokio::join!(
            handle.dispatch_op(
                create(),
                caller_for([48; 16], "publication-released"),
                tracing::Span::none(),
            ),
            async {
                tokio::time::sleep(released).await;
                drop(occupied);
            }
        );
        let waited = asked.elapsed();
        assert!(
            matches!(
                waiting,
                Ok(brain_ops::DispatchOutcome::Single(
                    brain_protocol::ResponseBody::SpaceCreate(ref response)
                )) if response.created
            ),
            "a create waiting for a publication cache proceeds once one is released, got {waiting:?}"
        );
        assert!(
            waited >= released,
            "the create waited for the release: {waited:?}"
        );

        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(inspect(), before);
        assert_eq!(budget.reserved_by(consumer), 0);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn publication_cache_create_delete_cycles_return_to_baseline() {
        use brain_core::CacheConsumer;
        use brain_ops::{DispatchOutcome, RequestCaller};
        use brain_protocol::{ResponseBody, SpaceCreateRequest, SpaceDeleteRequest};

        let (root, keys) = custody_only_root();
        let consumer = CacheConsumer::SpacePublicationPageCaches;
        let boot = crate::machine::reserve_boot_memory(None, brain_core::bounds::active()).unwrap();
        let budget = boot.runtime_envelope(0, consumer).unwrap();
        let baseline = budget.reserved_by(consumer);
        let config = stub_spawn_config(root.path())
            .with_generation_custody(Some(keys))
            .with_runtime_memory(&boot, 0);
        let (handle, joiner) = spawn_shard(0, config).unwrap();
        let cycle_caller = RequestCaller::from_scope(
            brain_core::SpaceId::from([48; 16]),
            [7; 16],
            [8; 16],
            "publication-cycles".into(),
            brain_metadata::api_keys::bits::FULL,
        )
        .with_space_string("publication-cycles".into());
        // One cycle more than the envelope has grants: a grant a cycle failed
        // to return would refuse the last create.
        let cycles = u8::try_from(brain_core::bounds::active().blocking_lanes_min + 1).unwrap();
        for cycle in 1..=cycles {
            let created = handle
                .dispatch_op(
                    RequestBody::SpaceCreate(SpaceCreateRequest {
                        metadata: None,
                        act_as: None,
                        extraction: brain_protocol::ExtractionMode::Enabled,
                    }),
                    cycle_caller.clone().with_operation_key([cycle; 16]),
                    tracing::Span::none(),
                )
                .await
                .expect("publish generation");
            assert!(matches!(
                created,
                DispatchOutcome::Single(ResponseBody::SpaceCreate(response)) if response.created
            ));
            assert_eq!(
                budget.reserved_by(consumer),
                baseline,
                "after create {cycle}"
            );
            let deleted = handle
                .dispatch_op(
                    RequestBody::SpaceDelete(SpaceDeleteRequest { act_as: None }),
                    cycle_caller.clone().with_operation_key([cycle + 100; 16]),
                    tracing::Span::none(),
                )
                .await
                .expect("delete generation");
            assert!(matches!(
                deleted,
                DispatchOutcome::Single(ResponseBody::SpaceDelete(response)) if response.existed
            ));
            assert_eq!(
                budget.reserved_by(consumer),
                baseline,
                "after delete {cycle}"
            );
        }
        drop(handle);
        let span = tracing::Span::current();
        tokio::task::spawn_blocking(move || span.in_scope(|| joiner.join()))
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn publication_cache_failed_create_releases_grant() {
        use brain_core::CacheConsumer;
        use brain_ops::RequestCaller;
        use brain_protocol::SpaceCreateRequest;

        let root = tempfile::tempdir().unwrap();
        let consumer = CacheConsumer::SpacePublicationPageCaches;
        let boot = crate::machine::reserve_boot_memory(None, brain_core::bounds::active()).unwrap();
        let budget = boot.runtime_envelope(0, consumer).unwrap();
        let config = stub_spawn_config(root.path()).with_runtime_memory(&boot, 0);
        let (handle, joiner) = spawn_shard(0, config).unwrap();
        let caller = RequestCaller::from_scope(
            brain_core::SpaceId::from([49; 16]),
            [7; 16],
            [8; 16],
            "publication-failure".into(),
            brain_metadata::api_keys::bits::ENCODE,
        )
        .with_space_string("publication-failure".into());
        let failed = handle
            .dispatch_op(
                RequestBody::SpaceCreate(SpaceCreateRequest {
                    metadata: None,
                    act_as: None,
                    extraction: brain_protocol::ExtractionMode::Enabled,
                }),
                caller,
                tracing::Span::none(),
            )
            .await
            .expect_err("publication requires generation custody");
        assert!(
            matches!(
                failed,
                DispatchError::Op(brain_ops::OpError::NamespaceStorageUnavailable { ref detail })
                    if detail == "generation custody is unavailable"
            ),
            "{failed:?}"
        );
        assert_eq!(budget.reserved_by(consumer), 0);
        drop(handle);
        let span = tracing::Span::current();
        tokio::task::spawn_blocking(move || span.in_scope(|| joiner.join()))
            .await
            .unwrap()
            .unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn memories_lifecycle_receipt_replay() {
        use brain_ops::{DispatchOutcome, RequestCaller};
        use brain_protocol::envelope::{request::EncodeRequest, RequestEnvelope};
        use brain_protocol::ops::memory::MemorySupersedeRequest;
        use brain_protocol::{ResponseBody, SpaceCreateRequest, WaitMode};

        let (root, keys, fixture_caller) = space_operations::published_encode_fixture();
        let caller = RequestCaller::from_scope(
            brain_core::SpaceId::from([50; 16]),
            [7; 16],
            [8; 16],
            fixture_caller.namespace,
            brain_metadata::api_keys::bits::FULL,
        )
        .with_space_string("lifecycle-receipt-replay".into());
        let config = stub_spawn_config(root.path()).with_generation_custody(Some(keys));
        let (handle, joiner) = space_operations::spawn_fixture_shard(config).unwrap();
        let created = handle
            .dispatch_op(
                RequestBody::SpaceCreate(SpaceCreateRequest {
                    metadata: None,
                    act_as: None,
                    extraction: brain_protocol::ExtractionMode::Enabled,
                }),
                caller.clone(),
                tracing::Span::none(),
            )
            .await
            .unwrap();
        assert!(matches!(
            created,
            DispatchOutcome::Single(ResponseBody::SpaceCreate(response)) if response.created
        ));
        let encoded = handle
            .dispatch_op(
                RequestBody::Encode(EncodeRequest {
                    source_context: None,
                    text: "The office opens on Monday.".into(),
                    session_id: 1,
                    txn_id: None,
                    act_as: None,
                    wait: WaitMode::Ack,
                    allow_duplicates: true,
                }),
                caller.clone(),
                tracing::Span::none(),
            )
            .await
            .unwrap();
        let DispatchOutcome::Single(ResponseBody::Encode(predecessor)) = encoded else {
            panic!("expected the predecessor ENCODE acknowledgement");
        };

        let supersede = |text: &str| {
            handle.dispatch_operation(
                RequestBody::MemorySupersede(MemorySupersedeRequest {
                    memory_id: predecessor.memory_id,
                    text: text.into(),
                    source_context: None,
                    session_id: 1,
                    act_as: None,
                }),
                caller.clone(),
                tracing::Span::none(),
                RequestEnvelope {
                    idempotency_key: Some([51; 16]),
                    ..RequestEnvelope::default()
                },
                brain_telemetry::StageClock::start(),
                None,
            )
        };
        let replacement_text = "The office opens on Tuesday.";
        let first = supersede(replacement_text).await.unwrap();
        let replay = supersede(replacement_text).await.unwrap();
        let conflict = supersede("The office opens on Wednesday.").await.unwrap();
        drop(handle);
        let span = tracing::Span::current();
        tokio::task::spawn_blocking(move || span.in_scope(|| joiner.join()))
            .await
            .unwrap()
            .unwrap();

        let DispatchOutcome::Single(ResponseBody::MemorySupersede(replacement)) =
            first.result.expect("initial supersede must succeed")
        else {
            panic!("expected the initial supersede acknowledgement");
        };
        assert_eq!(replacement.superseded_id, predecessor.memory_id);
        assert_ne!(replacement.memory_id, predecessor.memory_id);
        assert!(!first.receipt.replayed);
        assert_eq!(first.receipt.memories_written, Some(1));

        let DispatchOutcome::Single(ResponseBody::MemorySupersede(replayed)) =
            replay.result.expect("same-key supersede must succeed")
        else {
            panic!("expected the replayed supersede acknowledgement");
        };
        // The replay answers the same replacement; its outstanding stages are
        // those the replacement has not yet settled, so they can only shrink.
        assert!(replayed
            .pending_stages
            .iter()
            .all(|stage| replacement.pending_stages.contains(stage)));
        assert_eq!(
            (replayed.memory_id, replayed.superseded_id, replayed.lsn),
            (
                replacement.memory_id,
                replacement.superseded_id,
                replacement.lsn
            )
        );
        assert_eq!(replay.receipt, first.receipt.into_replayed());
        assert!(matches!(
            conflict.result,
            Err(DispatchError::Op(OpError::Conflict(message)))
                if message == "ENCODE request_id was used with different inputs"
        ));
    }

    async fn encode_with_model_and_stop(
        dir: &Path,
        keys: Arc<keys::KeystoreKeySources>,
        caller: brain_ops::RequestCaller,
        fingerprint: [u8; 16],
        text: &str,
    ) {
        use brain_ops::DispatchOutcome;
        use brain_protocol::envelope::request::EncodeRequest;
        use brain_protocol::envelope::response::ResponseBody;

        let mut cfg = stub_spawn_config(dir).with_generation_custody(Some(keys));
        cfg.dispatcher = Arc::new(TestStubDispatcher { fingerprint });
        let (handle, joiner) =
            space_operations::spawn_fixture_shard(cfg).expect("spawn with offered model");
        let caller = caller.delegated(Some(brain_core::SubjectId::from_bytes([9; 16])));
        let encoded = handle
            .dispatch_op(
                RequestBody::Encode(EncodeRequest {
                    source_context: None,
                    text: text.into(),
                    session_id: 1,
                    txn_id: None,
                    act_as: None,
                    wait: brain_protocol::WaitMode::Ack,
                    allow_duplicates: true,
                }),
                caller,
                tracing::Span::none(),
            )
            .await
            .expect("encode must acknowledge");
        assert!(matches!(
            encoded,
            DispatchOutcome::Single(ResponseBody::Encode(_)),
        ));
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .expect("blocking join")
            .expect("shard joins cleanly");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn exact_space_refuses_a_creating_entity_resolve() {
        let (dir, keys, caller) = space_operations::published_encode_fixture();
        let cfg = stub_spawn_config(dir.path()).with_generation_custody(Some(keys));
        let (handle, joiner) = space_operations::spawn_fixture_shard(cfg).expect("spawn shard");
        let created = handle
            .dispatch_op(
                RequestBody::EntityResolve(brain_protocol::EntityResolveRequest {
                    candidate_name: "Acme".into(),
                    resolution_context: String::new(),
                    entity_type_hint: 0,
                    allow_create: true,
                    act_as: None,
                }),
                caller.clone(),
                tracing::Span::none(),
            )
            .await;
        assert!(
            matches!(
                &created,
                Err(DispatchError::Op(OpError::ExactSpaceUnsupported(refusal)))
                    if refusal.operation() == "ENTITY_RESOLVE"
                        && refusal.to_string().starts_with("ENTITY_RESOLVE")
            ),
            "{created:?}"
        );
        // A resolve that creates nothing is a read of the generation.
        let resolved = handle
            .dispatch_op(
                RequestBody::EntityResolve(brain_protocol::EntityResolveRequest {
                    candidate_name: "Acme".into(),
                    resolution_context: String::new(),
                    entity_type_hint: 0,
                    allow_create: false,
                    act_as: None,
                }),
                caller.clone(),
                tracing::Span::none(),
            )
            .await;
        assert!(
            matches!(
                &resolved,
                Ok(brain_ops::DispatchOutcome::Single(
                    brain_protocol::envelope::response::ResponseBody::EntityResolve(_)
                ))
            ),
            "{resolved:?}"
        );
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .expect("blocking join")
            .expect("shard joins cleanly");
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn space_delete_retires_the_exact_space_and_refuses_a_caller_without_one() {
        use brain_protocol::envelope::response::ResponseBody;

        let (dir, keys, writer) = space_operations::published_encode_fixture();
        let caller = brain_ops::RequestCaller::from_scope(
            writer.space_id,
            [7; 16],
            [8; 16],
            writer.namespace.clone(),
            brain_metadata::api_keys::bits::FULL,
        );
        let cfg = stub_spawn_config(dir.path()).with_generation_custody(Some(keys));
        let (handle, joiner) = space_operations::spawn_fixture_shard(cfg).expect("spawn shard");
        let delete =
            || RequestBody::SpaceDelete(brain_protocol::SpaceDeleteRequest { act_as: None });

        let unscoped = handle
            .dispatch_op(
                delete(),
                brain_ops::RequestCaller::for_tests(),
                tracing::Span::none(),
            )
            .await;
        assert!(
            matches!(&unscoped, Err(DispatchError::Op(OpError::SpaceRequired))),
            "{unscoped:?}"
        );
        for (request, existed) in [(2, true), (3, false)] {
            let deleted = handle
                .dispatch_op(
                    delete(),
                    caller.clone().with_operation_key([request; 16]),
                    tracing::Span::none(),
                )
                .await;
            assert!(
                matches!(
                    &deleted,
                    Ok(brain_ops::DispatchOutcome::Single(ResponseBody::SpaceDelete(response)))
                        if response.existed == existed
                ),
                "delete {request}: {deleted:?}"
            );
        }
        drop(handle);
        tokio::task::spawn_blocking(move || joiner.join())
            .await
            .expect("blocking join")
            .expect("shard joins cleanly");
    }

    fn stored_model(dir: &Path) -> BoundModel {
        let metadata = MetadataDb::open(dir.join("0/metadata.redb")).expect("open metadata");
        let wtxn = metadata.write_txn().expect("binding transaction");
        let table = wtxn.open_table(SHARD_MODEL_TABLE).expect("binding table");
        read_binding(&table).expect("read binding")
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn durable_model_survives_arena_loss_and_refuses_another_model_at_boot() {
        use brain_metadata::tables::shard_model::ModelBindError;

        const MODEL_A: [u8; 16] = [0xA1; 16];
        const MODEL_B: [u8; 16] = [0xB2; 16];
        let (dir, keys, caller) = space_operations::published_encode_fixture();
        let arena_path = dir.path().join("0/arena.bin");

        encode_with_model_and_stop(
            dir.path(),
            keys.clone(),
            caller.clone(),
            MODEL_A,
            "first memory",
        )
        .await;
        assert_eq!(stored_model(dir.path()), BoundModel::Bound(MODEL_A));
        std::fs::remove_file(&arena_path).unwrap();
        encode_with_model_and_stop(dir.path(), keys.clone(), caller, MODEL_A, "second memory")
            .await;
        assert_eq!(stored_model(dir.path()), BoundModel::Bound(MODEL_A));

        std::fs::remove_file(&arena_path).unwrap();
        let mut cfg = stub_spawn_config(dir.path()).with_generation_custody(Some(keys.clone()));
        cfg.dispatcher = Arc::new(TestStubDispatcher {
            fingerprint: MODEL_B,
        });
        assert!(matches!(
            space_operations::spawn_fixture_shard(cfg),
            Err(ShardError::EmbeddingModelConflict(
                ModelBindError::AlreadyBoundToAnother {
                    bound: MODEL_A,
                    offered: MODEL_B,
                },
            )),
        ));
        assert_eq!(stored_model(dir.path()), BoundModel::Bound(MODEL_A));
        let paths = ShardPaths::at(dir.path().join("0"));
        let uuid = read_or_generate_uuid(&paths.shard_uuid()).unwrap();
        let arena = ArenaFile::open(&arena_path, uuid, 16).unwrap();
        assert_eq!(arena.embedding_model_fp_active(), None);
        drop(arena);

        std::fs::write(&arena_path, []).unwrap();
        let mut cfg = stub_spawn_config(dir.path()).with_generation_custody(Some(keys));
        cfg.dispatcher = Arc::new(TestStubDispatcher {
            fingerprint: MODEL_B,
        });
        assert!(matches!(
            space_operations::spawn_fixture_shard(cfg),
            Err(ShardError::EmbeddingModelConflict(
                ModelBindError::AlreadyBoundToAnother {
                    bound: MODEL_A,
                    offered: MODEL_B,
                },
            )),
        ));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn zero_fingerprint_keeps_encoding_without_binding_a_model() {
        let (dir, keys, caller) = space_operations::published_encode_fixture();
        encode_with_model_and_stop(
            dir.path(),
            keys.clone(),
            caller.clone(),
            NO_MODEL,
            "unbound first memory",
        )
        .await;
        assert_eq!(stored_model(dir.path()), BoundModel::Unbound);
        std::fs::remove_file(dir.path().join("0/arena.bin")).unwrap();
        encode_with_model_and_stop(dir.path(), keys, caller, NO_MODEL, "unbound second memory")
            .await;
        assert_eq!(stored_model(dir.path()), BoundModel::Unbound);
        let paths = ShardPaths::at(dir.path().join("0"));
        let uuid = read_or_generate_uuid(&paths.shard_uuid()).unwrap();
        let arena = ArenaFile::open(paths.arena(), uuid, 16).unwrap();
        assert_eq!(arena.embedding_model_fp_active(), None);
    }

    /// Every cadence `[workers]` declares must belong to a worker the
    /// scheduler actually runs.
    ///
    /// The cadence test in `config` proves a key reaches a `WorkerConfig`;
    /// it cannot see whether any worker was then registered under that kind.
    /// A kind with a cadence and no registration is a knob an operator can
    /// set, validate and never observe.
    #[test]
    fn every_declared_cadence_belongs_to_a_registered_worker() {
        let registered = glommio::LocalExecutorBuilder::default()
            .name("worker-registration-test")
            .spawn(|| async {
                let tempdir = TempDir::new().expect("tempdir");
                let metadata =
                    Arc::new(MetadataDb::open(tempdir.path().join("metadata.redb")).expect("open"));
                let (shared, hnsw_writer) = SharedHnsw::new(IndexParams::default()).expect("hnsw");
                let stores = brain_planner::executor::context::NamespaceStores::new(
                    metadata.clone(),
                    tempdir.path().to_path_buf(),
                )
                .with_key_sources(Arc::new(
                    brain_planner::executor::context::FixtureKeySources,
                ));
                let writer = Arc::new(RealWriterHandle::new(stores.clone(), hnsw_writer));
                let executor = ExecutorContext::new(
                    stub_dispatcher(),
                    shared,
                    stores,
                    writer.clone() as Arc<dyn WriterHandle>,
                );
                let ops = Rc::new(brain_ops::test_support::ops_context_for_tests(
                    executor,
                    tempdir.path(),
                ));
                struct NoSpaceReclaims;
                impl brain_workers::slot_reclaim::SpaceReclaimOwner for NoSpaceReclaims {
                    fn reclaim_expired(
                        &self,
                        _: brain_core::NamespaceId,
                        _: brain_core::SpaceId,
                        _: u64,
                        _: NonZeroUsize,
                    ) -> std::pin::Pin<
                        Box<dyn Future<Output = Result<usize, brain_workers::WorkerError>> + '_>,
                    > {
                        Box::pin(std::future::ready(Ok(0)))
                    }
                }

                let mut scheduler = WorkerScheduler::new();
                register_phase8_workers(
                    &mut scheduler,
                    ops,
                    &crate::config::WorkersConfig::default().maintenance_worker_configs(),
                    Arc::new(brain_workers::DisabledRebuildSource),
                    Arc::new(brain_workers::DisabledWalRetentionSource),
                    Rc::new(brain_workers::DisabledSnapshotSource),
                    Rc::new(brain_workers::DisabledCheckpointSource),
                    Arc::new(DisabledCacheEvictionSource),
                    AccessBoostWorker::new(),
                    writer,
                    Rc::new(NoSpaceReclaims),
                    ForgetGrace::DEFAULT,
                    ReplayBudget::default(),
                )
                .expect("registration");
                let names: Vec<String> =
                    scheduler.names().iter().map(|n| (*n).to_string()).collect();
                scheduler.shutdown().await.expect("shutdown");
                names
            })
            .expect("spawn glommio test executor")
            .join()
            .expect("test executor join");

        for (kind, _) in crate::config::WorkersConfig::default().maintenance_worker_configs() {
            assert!(
                registered.iter().any(|n| n == kind.name()),
                "{} declares a cadence but no worker registered under it",
                kind.name()
            );
        }
        assert!(registered
            .iter()
            .any(|name| name == WorkerKind::Checkpoint.name()));
    }

    #[test]
    fn empty_shard_summary_logs_index_counts_at_info() {
        let events = crate::logging::capture_json(|| {
            tracing::info_span!("shard", shard_id = 7).in_scope(|| {
                let mut summary = ShardBootSummary::default();
                summary.record_wal(None, 1);
                summary.log();
            });
        });
        assert_eq!(events.len(), 1);
        let event = &events[0];
        assert_eq!(event["level"], "INFO");
        assert_eq!(event["span"]["shard_id"], 7);
        assert_eq!(event["fields"]["message"], "shard ready");
        for index in [
            "arena_used",
            "memory_hnsw",
            "entity_hnsw",
            "lexical_indexes",
            "lexical_initialised",
            "lexical_rebuilt",
        ] {
            assert_eq!(event["fields"][index], 0, "{index}");
        }
        for index in ["hype_hnsw", "statement_hnsw", "question_bridge"] {
            assert!(event["fields"].get(index).is_none(), "{index}");
        }
        assert_eq!(event["fields"]["next_lsn"], 1);
    }

    #[test]
    fn shard_ready_ok_yields_ok() {
        assert!(interpret_shard_ready(Ok(Ok(()))).is_ok());
    }

    #[test]
    fn queue_depth_tracks_undrained_requests() {
        // The dispatch-queue depth reflects requests queued on the
        // request channel but not yet drained by the executor. With no
        // receiver draining, each send accumulates.
        let (tx, rx) = flume::unbounded::<ShardRequest>();
        let handle = ShardHandle::new_for_test(0, tx);
        assert_eq!(handle.queue_depth(), 0);

        let (reply_tx, _reply_rx) = flume::bounded(1);
        handle
            .tx
            .send(ShardRequest::Ping { reply_tx })
            .expect("send ping");
        assert_eq!(handle.queue_depth(), 1);

        let (reply_tx, _reply_rx) = flume::bounded(1);
        handle
            .tx
            .send(ShardRequest::HnswSnapshot { reply_tx })
            .expect("send snapshot");
        assert_eq!(handle.queue_depth(), 2);

        // Draining one request drops the depth.
        let _ = rx.recv().expect("drain one");
        assert_eq!(handle.queue_depth(), 1);
    }

    #[test]
    fn shard_ready_io_failure_fails_spawn() {
        // A WAL open/create IO failure reported by the closure must surface
        // as a spawn error, not a silently-dead serving shard.
        let err = WalError::NoSegmentsFound {
            dir: std::path::PathBuf::from("/nonexistent/wal"),
        };
        let out = interpret_shard_ready(Ok(Err(ShardError::WalInit(err))));
        assert!(matches!(out, Err(ShardError::WalInit(_))));
    }

    #[test]
    fn shard_ready_sender_dropped_fails_spawn() {
        // If the executor thread exits before signalling (e.g. an earlier
        // in-closure panic drops the sender), the spawn must still fail
        // rather than proceed to build a handle over a dead shard.
        let (tx, rx) = flume::bounded::<Result<(), ShardError>>(1);
        drop(tx);
        let out = interpret_shard_ready(rx.recv());
        assert!(matches!(out, Err(ShardError::Spawn(_))));
    }

    /// A shard spawned from the configuration dispatches as many requests at
    /// once as the resolved table reports for one shard.
    #[test]
    fn a_spawned_shard_dispatches_on_the_lane_the_process_reports() {
        let cfg = ShardSpawnConfig::new("/tmp/brain-lane-test", stub_dispatcher());
        assert_eq!(
            requests_in_flight_for(&cfg),
            brain_core::bounds::active().dispatch_permits_per_shard
        );
    }

    /// The segment size an operator configured is the one the shard rolls over
    /// at. `[shard].wal_segment_size_bytes` reached no shard before this.
    #[test]
    fn a_spawned_shard_rolls_over_at_the_configured_segment_size() {
        assert_eq!(wal_config_for(64 * 1024 * 1024).max_segment_bytes, 1 << 26);
        assert_ne!(
            wal_config_for(64 * 1024 * 1024).max_segment_bytes,
            WalConfig::default().max_segment_bytes,
            "the configured size must displace the library default"
        );
    }

    /// The extractor's spawn default is the resolved fan-out. A literal here
    /// was the figure the non-Linux config shim forked 4× against.
    #[test]
    fn the_extractor_spawn_default_is_the_resolved_fanout() {
        assert_eq!(
            ExtractorSpawnConfig::default().batch_size,
            brain_core::bounds::active().llm_fanout
        );
    }

    struct Rendezvous {
        parties: usize,
        arrived: std::sync::atomic::AtomicUsize,
    }

    impl Rendezvous {
        fn new(parties: usize) -> Arc<Self> {
            Arc::new(Self {
                parties,
                arrived: std::sync::atomic::AtomicUsize::new(0),
            })
        }

        async fn wait(&self) -> bool {
            use std::sync::atomic::Ordering;
            self.arrived.fetch_add(1, Ordering::SeqCst);
            for _ in 0..1024 {
                if self.arrived.load(Ordering::SeqCst) >= self.parties {
                    return true;
                }
                YieldOnce::default().await;
            }
            false
        }
    }

    #[derive(Default)]
    struct YieldOnce {
        yielded: bool,
    }

    impl Future for YieldOnce {
        type Output = ();

        fn poll(
            mut self: std::pin::Pin<&mut Self>,
            cx: &mut std::task::Context<'_>,
        ) -> std::task::Poll<()> {
            if self.yielded {
                return std::task::Poll::Ready(());
            }
            self.yielded = true;
            cx.waker().wake_by_ref();
            std::task::Poll::Pending
        }
    }

    #[test]
    fn the_rendezvous_tells_serial_awaits_from_composed_ones() {
        glommio::LocalExecutor::default().run(async {
            let gate = Rendezvous::new(2);
            let serial = (gate.wait().await, gate.wait().await);
            assert_eq!(serial, (false, true));

            let gate = Rendezvous::new(2);
            let first = glommio::spawn_local({
                let gate = gate.clone();
                async move { gate.wait().await }
            });
            let second = glommio::spawn_local({
                let gate = gate.clone();
                async move { gate.wait().await }
            });
            assert_eq!([first.await, second.await], [true, true]);
        });
    }

    #[test]
    fn bounded_dispatch_spawns_two_requests_in_flight() {
        glommio::LocalExecutor::default().run(async {
            let (permit_tx, permit_rx) = dispatch_permit_channel(2);
            let (request_tx, _request_rx) = flume::bounded(1);
            let handle = ShardHandle {
                dispatch_permits: permit_rx.clone(),
                ..ShardHandle::new_for_test(0, request_tx)
            };
            let (started_tx, started_rx) = flume::bounded(2);
            let (release_tx, release_rx) = flume::bounded(2);

            assert_eq!(handle.active_tasks(), 0);
            glommio::timer::timeout(std::time::Duration::from_secs(2), async {
                for _ in 0..2 {
                    let started_tx = started_tx.clone();
                    let release_rx = release_rx.clone();
                    admit_and_spawn(permit_rx.clone(), permit_tx.clone(), move || async move {
                        started_tx.try_send(()).expect("record dispatch start");
                        release_rx.recv_async().await.expect("release dispatch");
                    })
                    .await;
                }
                for _ in 0..2 {
                    started_rx.recv_async().await.expect("dispatch started");
                }
                assert_eq!(handle.active_tasks(), 2);
                for _ in 0..2 {
                    release_tx.try_send(()).expect("release dispatch");
                }
                while handle.active_tasks() != 0 {
                    glommio::timer::Timer::new(std::time::Duration::from_millis(1)).await;
                }
                Ok::<(), glommio::GlommioError<()>>(())
            })
            .await
            .expect("both detached dispatches start and return their permits");
        });
    }

    #[test]
    fn admitted_request_first_runs_after_admission_returns() {
        glommio::LocalExecutor::default().run(async {
            let (permit_tx, permit_rx) = dispatch_permit_channel(1);
            let started = Rc::new(Cell::new(false));
            let request_started = Rc::clone(&started);
            admit_and_spawn(permit_rx.clone(), permit_tx, move || async move {
                request_started.set(true);
            })
            .await;
            assert!(
                !started.get(),
                "an admitted request must not run on the admitting task's stack"
            );
            glommio::timer::timeout(std::time::Duration::from_secs(2), async {
                while permit_rx.is_empty() {
                    glommio::executor().yield_now().await;
                }
                Ok::<(), glommio::GlommioError<()>>(())
            })
            .await
            .expect("the admitted request runs and returns its permit");
            assert!(started.get());
        });
    }

    /// One fake write: park on the rendezvous (standing in for the WAL-append
    /// await, which is where two dispatches interleave), then run a critical
    /// region standing in for the redb write transaction. `overlap` is set if a
    /// party enters the region while another party is inside it.
    ///
    /// `yield_in_region` exists to calibrate the detector: a region that contains
    /// an await is exactly what the single-writer invariant forbids, and the
    /// calibration below asserts that such a region is caught. Without that, a
    /// passing assertion would only prove the detector never fires.
    async fn fake_write(
        gate: Arc<Rendezvous>,
        busy: Rc<std::cell::Cell<bool>>,
        overlap: Rc<std::cell::Cell<bool>>,
        yield_in_region: bool,
    ) -> bool {
        let in_flight_together = gate.wait().await;
        if busy.replace(true) {
            overlap.set(true);
        }
        if yield_in_region {
            YieldOnce::default().await;
        }
        busy.set(false);
        in_flight_together
    }

    #[test]
    fn concurrent_dispatches_do_not_overlap_sync_write_regions() {
        glommio::LocalExecutor::default().run(async {
            let run_pair = |gate: Arc<Rendezvous>,
                            busy: Rc<std::cell::Cell<bool>>,
                            overlap: Rc<std::cell::Cell<bool>>,
                            yield_in_region: bool| {
                let first = glommio::spawn_local({
                    let gate = gate.clone();
                    let busy = busy.clone();
                    let overlap = overlap.clone();
                    async move { fake_write(gate, busy, overlap, yield_in_region).await }
                });
                let second = glommio::spawn_local(async move {
                    fake_write(gate, busy, overlap, yield_in_region).await
                });
                async move { [first.await, second.await] }
            };

            let gate = Rendezvous::new(2);
            let busy = Rc::new(std::cell::Cell::new(false));
            let overlap = Rc::new(std::cell::Cell::new(false));
            let results = run_pair(gate, busy, overlap.clone(), false).await;
            assert!(results[0]);
            assert!(results[1]);
            assert!(!overlap.get());

            let gate = Rendezvous::new(2);
            let busy = Rc::new(std::cell::Cell::new(false));
            let overlap = Rc::new(std::cell::Cell::new(false));
            let results = run_pair(gate, busy, overlap.clone(), true).await;
            assert!(results[0]);
            assert!(results[1]);
            assert!(overlap.get());
        });
    }

    /// Spawn config with fixture keys, stub embeddings and reranking disabled.
    fn stub_spawn_config(dir: impl Into<std::path::PathBuf>) -> ShardSpawnConfig {
        let mut cfg = ShardSpawnConfig::new(dir, stub_dispatcher()).with_fixture_key_sources();
        cfg.rerank.enabled = false;
        cfg
    }

    #[test]
    fn fanout_lag_is_counted_not_silently_swallowed() {
        let before = fanout_lagged_events();
        record_fanout_lag(3);
        record_fanout_lag(5);
        let after = fanout_lagged_events();
        // Other shards may record lag in the same process.
        assert!(after - before >= 8, "fan-out must count skipped events");
    }

    /// Regression: a delivered-but-unacked quiesce must not strand one
    /// space's `memory_text` indexer. Quiesce and resume cover one space, and
    /// a quiesced-but-never-resumed space loses that space's later lexical
    /// ops.
    #[cfg(target_os = "linux")]
    #[test]
    fn first_quiesce_failure_still_resumes_memory_text() {
        use brain_ops::index::text_indexer::IndexerControl;
        use std::cell::Cell;
        use std::rc::Rc;

        glommio::LocalExecutorBuilder::default()
            .name("rebuild-quiesce-test")
            .spawn(|| async move {
                // Two control channels standing in for the two live indexers.
                let (mem_tx, mem_rx) = flume::bounded::<IndexerControl>(4);
                let (stmt_tx, stmt_rx) = flume::bounded::<IndexerControl>(4);

                // memory_text fake: on `Quiesce` it records receipt and DROPS
                // its ack without acking — modelling a delivered-but-timed-out
                // quiesce (the drain loop parked with its writer dropped). It
                // stays alive to receive `Resume`, proving it can be revived.
                let mem_quiesced = Rc::new(Cell::new(false));
                let mem_resumed = Rc::new(Cell::new(false));
                let mem_task = {
                    let mem_quiesced = mem_quiesced.clone();
                    let mem_resumed = mem_resumed.clone();
                    glommio::spawn_local(async move {
                        while let Ok(ctl) = mem_rx.recv_async().await {
                            match ctl {
                                IndexerControl::Quiesce { ack, .. } => {
                                    mem_quiesced.set(true);
                                    drop(ack); // parked; never acks
                                }
                                IndexerControl::Resume { ack, .. } => {
                                    mem_resumed.set(true);
                                    let _ = ack.send(());
                                    break;
                                }
                            }
                        }
                    })
                };

                // statements fake: acks both quiesce and resume normally.
                let stmt_resumed = Rc::new(Cell::new(false));
                let stmt_task = {
                    let stmt_resumed = stmt_resumed.clone();
                    glommio::spawn_local(async move {
                        while let Ok(ctl) = stmt_rx.recv_async().await {
                            match ctl {
                                IndexerControl::Quiesce { ack, .. } => {
                                    let _ = ack.send(());
                                }
                                IndexerControl::Resume { ack, .. } => {
                                    stmt_resumed.set(true);
                                    let _ = ack.send(());
                                    break;
                                }
                            }
                        }
                    })
                };

                // Record which per-index rebuilds the middle was asked to run.
                let mem_rebuild_run = Rc::new(Cell::new(false));
                let stmt_rebuild_run = Rc::new(Cell::new(false));
                let result = {
                    let mem_rebuild_run = mem_rebuild_run.clone();
                    let stmt_rebuild_run = stmt_rebuild_run.clone();
                    drive_tantivy_rebuild(
                        brain_index::SpaceAddress::new(
                            brain_core::NamespaceId::SYSTEM,
                            brain_core::SpaceId::default(),
                        ),
                        Some(&mem_tx),
                        Some(&stmt_tx),
                        move |mem_ok, stmt_ok| async move {
                            mem_rebuild_run.set(mem_ok);
                            stmt_rebuild_run.set(stmt_ok);
                            RebuildMiddle {
                                rebuild_result: Ok(0),
                            }
                        },
                    )
                    .await
                };

                // The rebuild fail-stops (the first quiesce never acked)...
                assert!(
                    result.is_err(),
                    "rebuild must fail-stop when the first quiesce ack does not arrive",
                );
                // ...yet memory_text is still RESUMED, not stranded parked...
                assert!(
                    mem_quiesced.get(),
                    "memory_text quiesce must have been delivered",
                );
                assert!(
                    mem_resumed.get(),
                    "memory_text must be resumed even though its quiesce ack failed",
                );
                // ...and statements was quiesced + resumed normally.
                assert!(stmt_resumed.get(), "statement indexer must be resumed");
                // The memory-text on-disk rebuild was SKIPPED (its indexer
                // never quiesced), while the statement rebuild was allowed.
                assert!(
                    !mem_rebuild_run.get(),
                    "memory rebuild must be skipped when its indexer did not quiesce",
                );
                assert!(
                    stmt_rebuild_run.get(),
                    "statement rebuild must run when its indexer quiesced",
                );

                mem_task.await;
                stmt_task.await;
            })
            .expect("spawn test executor")
            .join()
            .expect("join test executor");
    }

    #[test]
    fn shard_handle_is_send_sync_compile_check() {
        // Statically asserted above; this test exists so the file's
        // intent is discoverable from `cargo test` output.
    }

    #[test]
    fn shard_spawn_config_new_uses_arena_default_capacity() {
        let cfg = ShardSpawnConfig::new("/tmp/example", stub_dispatcher());
        assert_eq!(cfg.channel_capacity, 1024);
        assert_eq!(
            cfg.arena_initial_capacity_slots,
            DEFAULT_INITIAL_CAPACITY_SLOTS
        );
    }

    #[test]
    fn read_or_generate_uuid_creates_file_when_absent() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shard.uuid");
        let uuid = read_or_generate_uuid(&path).expect("generate");
        let on_disk = std::fs::read(&path).unwrap();
        assert_eq!(on_disk.len(), 16);
        assert_eq!(&on_disk[..], &uuid[..]);
    }

    #[test]
    fn read_or_generate_uuid_returns_existing() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shard.uuid");
        let canonical = [0xAB_u8; 16];
        std::fs::write(&path, canonical).unwrap();
        let uuid = read_or_generate_uuid(&path).expect("read existing");
        assert_eq!(uuid, canonical);
    }

    #[test]
    fn read_or_generate_uuid_replaces_an_unpublished_partial_identity() {
        let dir = TempDir::new().unwrap();
        let path = brain_storage::ShardPaths::at(dir.path()).shard_uuid();
        let temporary = path.with_file_name(brain_storage::layout::SHARD_UUID_TEMP_FILE);
        std::fs::write(&temporary, b"short").unwrap();

        let identity = read_or_generate_uuid(&path).unwrap();
        assert_eq!(std::fs::read(path).unwrap(), identity);
        assert!(!temporary.exists());
    }

    #[test]
    fn read_or_generate_uuid_keeps_the_published_identity_and_removes_a_stale_temporary() {
        let dir = TempDir::new().unwrap();
        let path = brain_storage::ShardPaths::at(dir.path()).shard_uuid();
        let temporary = path.with_file_name(brain_storage::layout::SHARD_UUID_TEMP_FILE);
        let identity = *uuid::Uuid::now_v7().as_bytes();
        std::fs::write(&path, identity).unwrap();
        std::fs::write(&temporary, b"short").unwrap();

        assert_eq!(read_or_generate_uuid(&path).unwrap(), identity);
        assert_eq!(std::fs::read(path).unwrap(), identity);
        assert!(!temporary.exists());
    }

    #[test]
    fn read_or_generate_uuid_rejects_short_file() {
        let dir = TempDir::new().unwrap();
        let path = dir.path().join("shard.uuid");
        std::fs::write(&path, b"short").unwrap();
        let err = read_or_generate_uuid(&path).expect_err("should reject");
        assert!(matches!(err, ShardError::UuidFile { .. }));
    }

    #[test]
    fn entry_error_is_not_classified_as_absent() {
        let err = std::io::Error::other("readdir failed");
        assert!(
            entry_is_wal_segment(Err(err)).is_err(),
            "a directory entry we could not read must not be reported as 'not a WAL segment'"
        );
    }

    #[test]
    fn wal_segments_present_detects_a_segment() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("000000.wal"), b"").unwrap();
        assert!(wal_segments_present(dir.path()).expect("listing succeeds"));
    }

    #[test]
    fn wal_segments_present_ignores_non_segment_files() {
        let dir = TempDir::new().unwrap();
        std::fs::write(dir.path().join("README"), b"").unwrap();
        std::fs::write(dir.path().join("000000.wal.bak"), b"").unwrap();
        assert!(!wal_segments_present(dir.path()).expect("listing succeeds"));
    }

    #[test]
    fn wal_segments_present_missing_dir_is_an_error() {
        let dir = TempDir::new().unwrap();
        let missing = dir.path().join("no-such-wal-dir");
        assert!(matches!(
            wal_segments_present(&missing),
            Err(ShardError::WalDirScan { .. })
        ));
    }

    #[test]
    fn wal_segments_present_unreadable_dir_is_an_error_not_absent() {
        use std::os::unix::fs::PermissionsExt;

        let dir = TempDir::new().unwrap();
        let wal = dir.path().join("wal");
        std::fs::create_dir(&wal).unwrap();
        std::fs::write(wal.join("000000.wal"), b"").unwrap();
        std::fs::set_permissions(&wal, std::fs::Permissions::from_mode(0o000)).unwrap();

        // Root ignores the permission bits, so the listing succeeds and there
        // is nothing to assert. Probe before asserting rather than reporting a
        // pass that was never exercised.
        let enforced = std::fs::read_dir(&wal).is_err();
        let observed = wal_segments_present(&wal);
        std::fs::set_permissions(&wal, std::fs::Permissions::from_mode(0o700)).unwrap();

        if enforced {
            assert!(
                matches!(observed, Err(ShardError::WalDirScan { .. })),
                "an unreadable WAL directory must abort the spawn, not read as empty"
            );
        }
    }

    #[test]
    fn spawn_unbound_and_join() {
        let dir = TempDir::new().unwrap();
        let cfg = stub_spawn_config(dir.path());
        let (handle, joiner) =
            spawn_shard(0, cfg).expect("Glommio spawn should succeed with Unbound placement");
        assert_eq!(handle.shard_id(), 0);
        drop(handle);
        joiner.join().expect("shard should join cleanly");
    }

    #[test]
    fn boot_constructs_only_reachable_components() {
        let dir = TempDir::new().unwrap();
        let (handle, joiner) = spawn_shard(0, stub_spawn_config(dir.path())).expect("spawn");
        let workers = futures_lite::future::block_on(handle.registered_worker_names())
            .expect("read worker roster");
        drop(handle);
        joiner.join().expect("shard should join cleanly");

        for retired in ["consolidation", "statement_embed"] {
            assert!(!workers.contains(&retired), "{retired} registered");
        }
        assert!(workers.contains(&"extractor"));
        assert!(workers.contains(&"wal_retention"));
    }

    /// A shard booted on a fresh directory holds no namespace: `ns/` is empty
    /// and the catalog names nothing, because the built-in schema lives in
    /// every store and the reserved system namespace has none of its own.
    #[test]
    fn a_fresh_shard_boot_creates_no_namespace_store() {
        let dir = TempDir::new().unwrap();
        let shard_dir = dir.path().join("4");
        let paths = ShardPaths::at(&shard_dir);
        let (handle, joiner) = spawn_shard(4, stub_spawn_config(dir.path())).expect("spawn");
        drop(handle);
        joiner.join().expect("shard should join cleanly");

        let entries: Vec<_> = std::fs::read_dir(paths.ns_root())
            .expect("ns/ exists")
            .flatten()
            .map(|entry| entry.file_name())
            .collect();
        assert!(
            entries.is_empty(),
            "a fresh boot opens no namespace store: {entries:?}"
        );
        assert_eq!(
            brain_storage::load_catalog(&shard_dir).expect("the catalog is written"),
            Vec::new(),
            "a fresh boot names no namespace in the catalog",
        );
    }

    /// Provisioning a namespace creates exactly that namespace's store, and a
    /// tenant store resolves the built-in `brain:*` schema from its own rows.
    #[test]
    fn provisioning_creates_exactly_the_tenant_store_which_sees_the_builtin_schema() {
        let (dir, md) = catalog_fixture();
        let acme = brain_core::NamespaceId::from(intern_ns(&md, "acme"));
        let stores = NamespaceStores::new(md, dir.path().to_path_buf());
        assert!(stores
            .catalog()
            .lookup(brain_core::NamespaceId::SYSTEM)
            .is_none());
        let tenant = stores.get(acme).expect("open the tenant store");

        let catalog = brain_storage::load_catalog(dir.path()).expect("catalog");
        assert_eq!(catalog.len(), 1);
        assert_eq!(catalog[0].id, acme.raw());
        let namespace_dirs: Vec<_> = std::fs::read_dir(ShardPaths::at(dir.path()).ns_root())
            .unwrap()
            .flatten()
            .collect();
        assert_eq!(namespace_dirs.len(), 1, "exactly the tenant's store");

        let rtxn = tenant.read_txn().unwrap();
        assert!(
            brain_metadata::schema::store::schema_active(
                &rtxn,
                brain_metadata::DeclScope::base("brain"),
            )
            .unwrap()
            .is_some(),
            "the tenant store holds the built-in schema",
        );
        assert!(brain_metadata::entity::types::entity_type_list_scoped(
            &rtxn,
            brain_metadata::TypeScope::base(acme.raw()),
            None,
            1,
            brain_protocol::ENTITY_TYPE_LIST_MAX_SCAN,
        )
        .unwrap()
        .into_parts()
        .0
        .is_empty());
    }

    /// Spawning a shard recovers the lexical indexes of every space of a
    /// namespace with a store, inside each space's directory.
    #[test]
    fn spawn_creates_graph_directories() {
        let dir = TempDir::new().unwrap();
        let shard_dir = dir.path().join("3");
        let paths = ShardPaths::at(&shard_dir);
        brain_storage::ensure_dirs(&shard_dir).unwrap();
        let metadata = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
        let system = {
            let wtxn = metadata.write_txn().unwrap();
            let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, "acme", 1).unwrap();
            wtxn.commit().unwrap();
            id
        };
        let stores = NamespaceStores::new(metadata, shard_dir.clone());
        stores.get(system).expect("provision the tenant store");
        drop(stores);

        let (handle, joiner) = spawn_shard(3, stub_spawn_config(dir.path())).expect("spawn");
        let catalog = handle.namespace_stores.as_ref().unwrap().catalog().clone();
        drop(handle);
        joiner.join().expect("shard should join cleanly");

        assert!(paths.wal_dir().is_dir(), "wal/ should exist");
        assert!(paths.ns_root().is_dir(), "ns/ should exist");
        // A lexical index belongs to a namespace, so none of them belongs at
        // the shard root. Checked by shape rather than by name: the names are
        // defined in the storage layout and nowhere else.
        for entry in std::fs::read_dir(&shard_dir)
            .expect("read shard root")
            .flatten()
        {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            assert!(
                !name.ends_with(".tantivy"),
                "no lexical index directory belongs at the shard root; found {name}"
            );
        }

        // Substrate files are present (arena + metadata + uuid).
        assert!(paths.arena().exists(), "arena.bin should exist");
        assert!(paths.metadata_db().exists(), "metadata.redb should exist");
        assert!(paths.shard_uuid().exists(), "shard.uuid should exist");

        // entity.hnsw / statement.hnsw — NOT created by spawn; the owning
        // modules open them on demand.
        assert!(
            !paths.entity_hnsw().exists(),
            "entity.hnsw is created on demand by its owning module, not by spawn"
        );
        assert!(
            !paths.statement_hnsw().exists(),
            "statement.hnsw is created on demand by its owning module, not by spawn"
        );

        // llm_cache.redb — IS created by spawn.
        assert!(
            paths.llm_cache_db().exists(),
            "llm_cache.redb should be created by spawn (sub-task 15.4)"
        );

        // A lexical index belongs to an active generation of its space.
        let namespace_root = catalog
            .resolve(system)
            .expect("system address")
            .root()
            .to_path_buf();
        for entry in std::fs::read_dir(&namespace_root)
            .expect("read namespace root")
            .flatten()
        {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            assert!(
                !name.ends_with(".tantivy"),
                "no lexical index directory belongs at the namespace root; found {name}"
            );
        }
        let knowledge =
            catalog
                .resolve(system)
                .expect("system address")
                .space(brain_core::SpaceId::from(brain_metadata::knowledge_space(
                    system.raw(),
                )));
        assert!(knowledge.root().starts_with(&namespace_root));
        assert!(
            !knowledge.memory_text_tantivy().exists() && !knowledge.statements_tantivy().exists(),
            "a control-only space has no lexical index or generation key",
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn memory_index_recovery_keeps_unreadable_live_frame() {
        use brain_core::{MemoryKind, NamespaceId, SessionId, SpaceId};
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};
        use brain_planner::executor::context::{FixtureKeySources, NamespaceStores};

        let dir = TempDir::new().unwrap();
        let (handle, joiner) = spawn_shard(0, stub_spawn_config(dir.path())).unwrap();
        let shard_uuid = handle.shard_uuid();
        drop(handle);
        joiner.join().unwrap();

        let shard_root = dir.path().join("0");
        let snapshot_dir = shard_root.join("snapshots/00000000000000000001");
        let params = IndexParams::default();
        let damaged = MemoryId::pack(0, 1, 1);
        let readable = MemoryId::pack(0, 2, 1);
        let mut damaged_vector = [0.0; VECTOR_DIM];
        damaged_vector[0] = 1.0;
        let mut readable_vector = [0.0; VECTOR_DIM];
        readable_vector[1] = 1.0;

        {
            let shared = Arc::new(
                MetadataDb::open(brain_storage::ShardPaths::at(&shard_root).metadata_db()).unwrap(),
            );
            let resolver = NamespaceStores::new(shared, shard_root.clone())
                .with_key_sources(Arc::new(FixtureKeySources));
            let metadata = resolver.get(NamespaceId::SYSTEM).unwrap();
            let write = metadata.write_txn().unwrap();
            for (id, vector) in [(damaged, &damaged_vector), (readable, &readable_vector)] {
                let row = MemoryMetadata::new_active(
                    id,
                    NamespaceId::SYSTEM,
                    SpaceId::default(),
                    SessionId(1),
                    id.slot(),
                    1,
                    None,
                    brain_core::TrustTier::Asserted,
                    MemoryKind::Episodic,
                    [0u8; 16],
                    0.5,
                    8,
                    1_700_000_000_000_000_000,
                );
                write
                    .open_table(MEMORIES_TABLE)
                    .unwrap()
                    .insert(&row.memory_id_bytes, &row)
                    .unwrap();
                brain_metadata::memory_frames::append_memory_frame(&metadata, &write, id, vector)
                    .unwrap();
            }
            write.commit().unwrap();

            let mut pointer =
                brain_metadata::memory_vector_pointer_get(&metadata.read_txn().unwrap(), damaged)
                    .unwrap()
                    .unwrap();
            pointer.segment = u64::MAX;
            let write = metadata.write_txn().unwrap();
            brain_metadata::memory_vector_pointer_put(&write, damaged, pointer).unwrap();
            write.commit().unwrap();

            let mut index = HnswIndex::new(params).unwrap();
            index.insert(damaged, &damaged_vector).unwrap();
            std::fs::create_dir_all(&snapshot_dir).unwrap();
            assert!(SharedHnsw::from_index(index)
                .0
                .save_snapshot(&snapshot_dir, "hnsw", 0, shard_uuid)
                .unwrap());
            snapshot_manifest::SnapshotManifest::new(
                0,
                1,
                shard_uuid
                    .iter()
                    .map(|byte| format!("{byte:02x}"))
                    .collect(),
                0,
                Default::default(),
                true,
            )
            .write_to(&snapshot_dir.join(snapshot_manifest::MANIFEST_FILE))
            .unwrap();

            let source = RedbRebuildSource::<VECTOR_DIM>::new(resolver, shard_root.clone());
            let (snapshot, _) =
                SharedHnsw::load_snapshot(&snapshot_dir, "hnsw", shard_uuid).unwrap();
            let (index, summary) =
                recover_memory_index(params, Some(snapshot), source.snapshot_vectors().unwrap())
                    .unwrap();
            assert_eq!(summary.unreadable_rows, 1);
            assert_eq!(summary.source, RecoverySource::Snapshot);
            assert_eq!(summary.inserted, 1);
            assert_eq!(summary.forgotten, 0);
            assert_eq!(
                index.search(&damaged_vector, 1, None, |_| true)[0].0,
                damaged
            );
            assert_eq!(
                index.search(&readable_vector, 1, None, |_| true)[0].0,
                readable
            );

            let (index, summary) =
                recover_memory_index(params, None, source.snapshot_vectors().unwrap()).unwrap();
            assert_eq!(summary.unreadable_rows, 1);
            assert_eq!(summary.source, RecoverySource::Rebuilt);
            assert_eq!(index.len(), 1);
            assert_eq!(
                index.search(&readable_vector, 1, None, |_| true)[0].0,
                readable
            );
        }

        let (handle, joiner) = spawn_shard(0, stub_spawn_config(dir.path())).unwrap();
        handle.ping().await.unwrap();
        let counts = handle.hnsw_snapshot().await.unwrap();
        assert_eq!(counts.node_count, 2);
        assert_eq!(counts.tombstone_count, 0);
        drop(handle);
        joiner.join().unwrap();
    }

    #[test]
    fn memory_index_recovery_skips_unreadable_graph_tombstone() {
        use brain_core::{MemoryKind, SessionId, SpaceId, TrustTier};
        use brain_metadata::memory_frames::append_memory_frame;
        use brain_metadata::tables::memory::{MemoryMetadata, MEMORIES_TABLE};

        let fixture = ReplayFixture::new();
        let namespace = fixture.intern("acme");
        let metadata = fixture.stores.get(namespace).unwrap();
        let damaged = MemoryId::pack(0, 1, 1);
        let readable = MemoryId::pack(0, 2, 1);
        let mut damaged_vector = [0.0; VECTOR_DIM];
        damaged_vector[0] = 1.0;
        let mut readable_vector = [0.0; VECTOR_DIM];
        readable_vector[1] = 1.0;

        let write = metadata.write_txn().unwrap();
        for (id, vector) in [(damaged, &damaged_vector), (readable, &readable_vector)] {
            let row = MemoryMetadata::new_active(
                id,
                namespace,
                SpaceId::default(),
                SessionId(1),
                id.slot(),
                1,
                None,
                TrustTier::Asserted,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                8,
                1,
            );
            write
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(id.to_be_bytes(), row)
                .unwrap();
            append_memory_frame(&metadata, &write, id, vector).unwrap();
        }
        write.commit().unwrap();

        let mut pointer =
            brain_metadata::memory_vector_pointer_get(&metadata.read_txn().unwrap(), damaged)
                .unwrap()
                .unwrap();
        pointer.segment = u64::MAX;
        let write = metadata.write_txn().unwrap();
        brain_metadata::memory_vector_pointer_put(&write, damaged, pointer).unwrap();
        write.commit().unwrap();

        let source = RedbRebuildSource::<VECTOR_DIM>::new(
            fixture.stores.clone(),
            fixture._dir.path().to_path_buf(),
        );
        let (_, carry_forward) = source
            .snapshot_vectors()
            .unwrap()
            .into_vectors_and_carry_forward();
        assert_eq!(carry_forward, std::collections::HashSet::from([damaged]));

        let params = IndexParams::default();
        for (snapshot_name, expected_source) in [
            ("reconcile", RecoverySource::Snapshot),
            ("fallback", RecoverySource::Rebuilt),
        ] {
            let snapshot_dir = fixture._dir.path().join(snapshot_name);
            let mut snapshot = HnswIndex::new(params).unwrap();
            snapshot.insert(damaged, &damaged_vector).unwrap();
            snapshot.mark_tombstoned(damaged).unwrap();
            if expected_source == RecoverySource::Rebuilt {
                snapshot.insert(readable, &readable_vector).unwrap();
                snapshot.mark_tombstoned(readable).unwrap();
            }
            std::fs::create_dir_all(&snapshot_dir).unwrap();
            assert!(SharedHnsw::from_index(snapshot)
                .0
                .save_snapshot(&snapshot_dir, "hnsw", 0, fixture.shard_uuid)
                .unwrap());

            let (snapshot, _) =
                SharedHnsw::load_snapshot(&snapshot_dir, "hnsw", fixture.shard_uuid).unwrap();
            assert!(snapshot.is_tombstoned(damaged));
            let (index, summary) =
                recover_memory_index(params, Some(snapshot), source.snapshot_vectors().unwrap())
                    .unwrap();
            assert_eq!(summary.unreadable_rows, 1);
            let hits = index.search(&damaged_vector, 2, None, |_| true);
            assert_eq!(hits.len(), 1);
            assert_eq!(hits[0].0, readable);
            assert_eq!(summary.source, expected_source);
        }
    }

    #[test]
    fn memory_index_recovery_rejects_unverified_frame_binding() {
        use brain_core::{MemoryKind, SessionId, SpaceId, TrustTier};
        use brain_metadata::memory_frames::append_memory_frame;
        use brain_metadata::tables::entity_mention::{MintingFixtureKeys, FIXTURE_SUBJECT};
        use brain_metadata::tables::memory::{MemoryMetadata, MemorySubject, MEMORIES_TABLE};
        use brain_metadata::{memory_vector_pointer_get, MEMORY_VECTOR_POINTERS_TABLE};
        use brain_planner::executor::context::{
            NamespaceKeyError, NamespaceKeySources, NamespaceKeys,
        };

        struct RecoveryKeySources(Arc<MintingFixtureKeys>);

        impl NamespaceKeySources for RecoveryKeySources {
            fn key_sources(
                &self,
                _namespace: &brain_storage::NamespacePaths,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                Ok(NamespaceKeys {
                    entity: Arc::new(brain_metadata::EveryScopeEntityKeys::new(self.0.clone())),
                    space: Arc::new(brain_metadata::registry::keys::InMemorySpaceKeys::new()),
                })
            }
        }

        let keys = Arc::new(MintingFixtureKeys::new());
        let fixture = ReplayFixture::with_key_sources(Arc::new(RecoveryKeySources(keys.clone())));
        let namespace = fixture.intern("acme");
        let metadata = fixture.stores.get(namespace).unwrap();
        let erased = MemoryId::pack(0, 1, 1);
        let key_unavailable = MemoryId::pack(0, 2, 1);
        let readable = MemoryId::pack(0, 3, 1);
        let subject = MemorySubject::new(FIXTURE_SUBJECT).unwrap();

        let params = IndexParams::default();
        let mut snapshot = HnswIndex::new(params).unwrap();
        let write = metadata.write_txn().unwrap();
        let mut readable_vector = [0.0; VECTOR_DIM];
        readable_vector[2] = 1.0;
        for (id, vector_lane, subject) in [
            (erased, 0, Some(subject)),
            (key_unavailable, 1, Some(subject)),
            (readable, 2, None),
        ] {
            let row = MemoryMetadata::new_active(
                id,
                namespace,
                SpaceId::default(),
                SessionId(1),
                id.slot(),
                1,
                subject,
                TrustTier::Asserted,
                MemoryKind::Episodic,
                [0; 16],
                0.5,
                8,
                1,
            );
            write
                .open_table(MEMORIES_TABLE)
                .unwrap()
                .insert(id.to_be_bytes(), row)
                .unwrap();
            let mut vector = [0.0; VECTOR_DIM];
            vector[vector_lane] = 1.0;
            append_memory_frame(&metadata, &write, id, &vector).unwrap();
            if subject.is_some() {
                snapshot.insert(id, &vector).unwrap();
            }
        }
        write.commit().unwrap();

        let snapshot_dir = fixture._dir.path().join("snapshot");
        std::fs::create_dir_all(&snapshot_dir).unwrap();
        assert!(SharedHnsw::from_index(snapshot)
            .0
            .save_snapshot(&snapshot_dir, "hnsw", 0, fixture.shard_uuid)
            .unwrap());

        let read = metadata.read_txn().unwrap();
        let mut invalid_pointer = memory_vector_pointer_get(&read, erased)
            .unwrap()
            .unwrap()
            .to_bytes();
        invalid_pointer[18] = u8::MAX;
        let write = metadata.write_txn().unwrap();
        {
            let mut memories = write.open_table(MEMORIES_TABLE).unwrap();
            let mut row = memories.get(erased.to_be_bytes()).unwrap().unwrap().value();
            row.subject_bytes = None;
            row.content_hash = None;
            assert!(row.is_active());
            memories.insert(erased.to_be_bytes(), row).unwrap();
            write
                .open_table(MEMORY_VECTOR_POINTERS_TABLE)
                .unwrap()
                .insert(erased.to_be_bytes(), invalid_pointer)
                .unwrap();
        }
        write.commit().unwrap();
        assert!(keys.destroy_subject(FIXTURE_SUBJECT));
        assert!(metadata
            .subject_keys(brain_metadata::RowScope::new(namespace, SpaceId::default()))
            .unwrap()
            .holds_space_payload_key());

        let source = RedbRebuildSource::<VECTOR_DIM>::new(
            fixture.stores.clone(),
            fixture._dir.path().to_path_buf(),
        );
        let (snapshot, _) =
            SharedHnsw::load_snapshot(&snapshot_dir, "hnsw", fixture.shard_uuid).unwrap();
        let (index, summary) =
            recover_memory_index(params, Some(snapshot), source.snapshot_vectors().unwrap())
                .unwrap();
        assert_eq!(summary.source, RecoverySource::Snapshot);
        assert_eq!(summary.unreadable_rows, 2);
        assert_eq!(summary.forgotten, 2);
        assert!(index.is_tombstoned(erased));
        assert!(index.is_tombstoned(key_unavailable));
        let hits = index.search(&readable_vector, 3, None, |_| true);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, readable);
    }

    #[test]
    fn memory_index_recovery_boot_classifies_absent_partial_and_corrupt_snapshots() {
        enum Prepare {
            Nothing,
            EmptyCheckpoint,
            Manifest { memory_graph_present: bool },
            CorruptArtifact(&'static str),
        }

        let root = TempDir::new().unwrap();
        let checkpoint = root.path().join("00000000000000000001");
        let missing_root = root.path().join("missing");
        let file_root = root.path().join("file");
        std::fs::write(&file_root, b"not a directory").unwrap();
        let discovery_error = match find_latest_snapshot_dir(&file_root) {
            Err(error) => error,
            Ok(_) => panic!("expected snapshot discovery I/O error"),
        };
        assert_eq!(discovery_error.kind(), std::io::ErrorKind::NotADirectory);
        let discovery_cause = discovery_error.to_string();
        let params = IndexParams::default();
        let id = MemoryId::pack(0, 1, 1);
        let mut vector = [0.0; VECTOR_DIM];
        vector[0] = 1.0;

        for (snapshots_root, prepare, level, message) in [
            (
                missing_root.as_path(),
                Prepare::Nothing,
                "INFO",
                "memory HNSW no snapshot",
            ),
            (
                file_root.as_path(),
                Prepare::Nothing,
                "WARN",
                "memory HNSW snapshot load failed",
            ),
            (
                root.path(),
                Prepare::Nothing,
                "INFO",
                "memory HNSW no snapshot",
            ),
            (
                root.path(),
                Prepare::EmptyCheckpoint,
                "INFO",
                "memory HNSW no snapshot",
            ),
            (
                root.path(),
                Prepare::Manifest {
                    memory_graph_present: false,
                },
                "INFO",
                "memory HNSW no snapshot",
            ),
            (
                root.path(),
                Prepare::Manifest {
                    memory_graph_present: true,
                },
                "WARN",
                "memory HNSW snapshot load failed",
            ),
            (
                root.path(),
                Prepare::CorruptArtifact("hnsw.hnsw.graph"),
                "WARN",
                "memory HNSW snapshot load failed",
            ),
            (
                root.path(),
                Prepare::CorruptArtifact("hnsw.brain"),
                "WARN",
                "memory HNSW snapshot load failed",
            ),
        ] {
            let artifact = match prepare {
                Prepare::Nothing => None,
                Prepare::EmptyCheckpoint => {
                    std::fs::create_dir_all(&checkpoint).unwrap();
                    None
                }
                Prepare::Manifest {
                    memory_graph_present,
                } => {
                    snapshot_manifest::SnapshotManifest::new(
                        0,
                        1,
                        "07".repeat(16),
                        0,
                        Default::default(),
                        memory_graph_present,
                    )
                    .write_to(&checkpoint.join(snapshot_manifest::MANIFEST_FILE))
                    .unwrap();
                    None
                }
                Prepare::CorruptArtifact(artifact) => {
                    std::fs::write(checkpoint.join(artifact), b"corrupt snapshot").unwrap();
                    Some(artifact)
                }
            };
            let events = crate::logging::capture_json(|| {
                let (snapshot, _) = load_memory_snapshot(snapshots_root, [7; 16], params);
                assert!(snapshot.is_none());
                let scan = brain_workers::hnsw_maint::RebuildScan::new(vec![(id, vector)]);
                let (index, summary) = recover_memory_index(params, snapshot, scan).unwrap();
                assert_eq!(summary.source, RecoverySource::Rebuilt);
                assert!(index.contains(id));
            });
            let snapshot_events: Vec<_> = events
                .iter()
                .filter(|event| {
                    matches!(
                        event["fields"]["message"].as_str(),
                        Some("memory HNSW no snapshot" | "memory HNSW snapshot load failed")
                    )
                })
                .collect();
            assert_eq!(snapshot_events.len(), 1);
            assert_eq!(snapshot_events[0]["level"], level);
            assert_eq!(snapshot_events[0]["fields"]["message"], message);
            if snapshots_root == file_root.as_path() {
                assert!(snapshot_events[0]["fields"]["error"]
                    .as_str()
                    .unwrap()
                    .contains(discovery_cause.as_str()));
            }
            if level == "WARN" {
                assert!(snapshot_events[0]["fields"]["error"].is_string());
            }
            if let Some(artifact) = artifact {
                std::fs::remove_file(checkpoint.join(artifact)).unwrap();
            }
        }
    }

    #[test]
    fn memory_index_recovery_selects_newest_bundle_regardless_of_listing_order() {
        use snapshot_manifest::{SnapshotManifest, MANIFEST_FILE};
        use std::io::ErrorKind;

        let create_checkpoint = |root: &Path, id: u64| {
            let dir = root.join(format!("{id:020}"));
            std::fs::create_dir(&dir).unwrap();
            dir
        };
        let write_manifest = |dir: &Path, id| {
            SnapshotManifest::new(0, id, "07".repeat(16), 0, Default::default(), false)
                .write_to(&dir.join(MANIFEST_FILE))
                .unwrap();
        };

        for ids in [[1, 2], [2, 1]] {
            let root = TempDir::new().unwrap();
            let [first, second] = ids.map(|id| {
                let dir = create_checkpoint(root.path(), id);
                if id == 1 {
                    std::fs::create_dir(dir.join(MANIFEST_FILE)).unwrap();
                } else {
                    write_manifest(&dir, id);
                }
                dir
            });
            let expected = if ids[0] == 2 { first } else { second };
            let (dir, manifest) = find_latest_snapshot_dir(root.path()).unwrap().unwrap();
            assert_eq!(dir, expected, "creation order {ids:?}");
            assert_eq!(manifest.checkpoint_id, 2);
        }

        {
            let root = TempDir::new().unwrap();
            write_manifest(&create_checkpoint(root.path(), 1), 1);
            let newer = create_checkpoint(root.path(), 2);
            std::fs::create_dir(newer.join(MANIFEST_FILE)).unwrap();

            let error = find_latest_snapshot_dir(root.path()).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::IsADirectory);
            let cause = error.to_string();
            let events = crate::logging::capture_json(|| {
                let (snapshot, bundle_dir) =
                    load_memory_snapshot(root.path(), [7; 16], IndexParams::default());
                assert!(snapshot.is_none());
                assert!(bundle_dir.is_none());

                let id = MemoryId::pack(0, 1, 1);
                let mut vector = [0.0; VECTOR_DIM];
                vector[0] = 1.0;
                let scan = brain_workers::hnsw_maint::RebuildScan::new(vec![(id, vector)]);
                let (index, summary) =
                    recover_memory_index(IndexParams::default(), snapshot, scan).unwrap();
                assert_eq!(summary.source, RecoverySource::Rebuilt);
                assert!(index.contains(id));
            });
            let snapshot_events: Vec<_> = events
                .iter()
                .filter(|event| {
                    matches!(
                        event["fields"]["message"].as_str(),
                        Some("memory HNSW no snapshot" | "memory HNSW snapshot load failed")
                    )
                })
                .collect();
            assert_eq!(snapshot_events.len(), 1);
            assert_eq!(snapshot_events[0]["level"], "WARN");
            assert_eq!(
                snapshot_events[0]["fields"]["message"],
                "memory HNSW snapshot load failed"
            );
            assert!(snapshot_events[0]["fields"]["error"]
                .as_str()
                .unwrap()
                .contains(cause.as_str()));
        }

        {
            let root = TempDir::new().unwrap();
            let older = create_checkpoint(root.path(), 1);
            write_manifest(&older, 1);
            let newer = create_checkpoint(root.path(), 2);
            std::fs::write(newer.join(MANIFEST_FILE), b"invalid manifest").unwrap();

            let (dir, manifest) = find_latest_snapshot_dir(root.path()).unwrap().unwrap();
            assert_eq!(dir, older);
            assert_eq!(manifest.checkpoint_id, 1);
        }
    }

    #[test]
    fn memory_index_recovery_from_snapshot_counts_only_searchable_vectors() {
        let params = IndexParams::default();
        let existing = MemoryId::pack(0, 1, 1);
        let searchable = MemoryId::pack(0, 2, 1);
        let directionless = MemoryId::pack(0, 3, 1);
        let mut existing_vector = [0.0; VECTOR_DIM];
        existing_vector[0] = 1.0;
        let mut new_vector = [0.0; VECTOR_DIM];
        new_vector[1] = 1.0;

        let mut snapshot = HnswIndex::new(params).unwrap();
        assert!(snapshot.insert(existing, &existing_vector).unwrap());
        let scan = brain_workers::hnsw_maint::RebuildScan::new(vec![
            (existing, existing_vector),
            (directionless, [0.0; VECTOR_DIM]),
            (searchable, new_vector),
        ]);

        let (index, summary) = recover_memory_index(params, Some(snapshot), scan).unwrap();

        assert_eq!(summary.source, RecoverySource::Snapshot);
        assert_eq!(summary.inserted, 1);
        assert_eq!(index.len(), 2);
        assert_eq!(
            index.search(&new_vector, 1, None, |_| true)[0].0,
            searchable
        );
        assert!(!index.contains(directionless));
    }

    #[test]
    fn memory_index_recovery_tail_exceeds_pending_capacity() {
        let params = IndexParams::default();
        let capacity = PendingCapacity::new(2).unwrap();
        let forgotten = MemoryId::pack(1, 1, 1);
        let restored = MemoryId::pack(1, 2, 1);
        let vector = |axis: usize| {
            let mut vector = [0.0; VECTOR_DIM];
            vector[axis] = 1.0;
            vector
        };
        let active = [
            (restored, vector(1)),
            (MemoryId::pack(1, 3, 1), vector(2)),
            (MemoryId::pack(1, 4, 1), vector(3)),
            (MemoryId::pack(1, 5, 1), vector(4)),
        ];

        for restore_tombstoned in [false, true] {
            let mut snapshot = HnswIndex::new(params).unwrap();
            snapshot.insert(forgotten, &vector(0)).unwrap();
            snapshot.insert(restored, &active[0].1).unwrap();
            if restore_tombstoned {
                snapshot.mark_tombstoned(restored).unwrap();
            }

            let (index, _writer) = SharedHnsw::new_with_pending_capacity(params, capacity).unwrap();
            let (recovered, summary) = recover_memory_index(
                params,
                Some(snapshot),
                brain_workers::hnsw_maint::RebuildScan::new(active.to_vec()),
            )
            .unwrap();
            index.swap(recovered);

            if restore_tombstoned {
                assert_eq!(summary.source, RecoverySource::Rebuilt);
            } else {
                assert_eq!(summary.source, RecoverySource::Snapshot);
                assert_eq!(summary.forgotten, 1);
            }

            assert_eq!(index.pending_len(), 0);
            assert!(!index.contains(forgotten));
            assert!(index
                .search_active(&vector(0), active.len(), None)
                .iter()
                .all(|(id, _)| *id != forgotten));
            for (id, vector) in &active {
                assert_eq!(index.search_active(vector, 1, None)[0].0, *id);
            }
        }
    }

    // ── namespace catalog reconciliation (B1) ───────────────────────────
    //
    // The catalog is a CACHE; `NAMESPACE_BY_NAME_TABLE` is the authority.
    // These tests pin that asymmetry, and pin the rule that an unrecognised
    // namespace directory is preserved rather than deleted.

    fn catalog_fixture() -> (TempDir, SharedMetadataDb) {
        let dir = TempDir::new().unwrap();
        brain_storage::ensure_dirs(dir.path()).expect("shard dirs");
        let md = MetadataDb::open(dir.path().join("metadata.redb")).expect("open metadata");
        (dir, Arc::new(md))
    }

    fn intern_ns(md: &MetadataDb, name: &str) -> u32 {
        let wtxn = md.write_txn().expect("write txn");
        let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, 1)
            .expect("intern namespace");
        wtxn.commit().expect("commit");
        id.raw()
    }

    fn fixture_namespace_bounds(capacity: usize) -> brain_core::bounds::MachineBounds {
        brain_core::bounds::MachineBounds {
            shards: 1,
            open_namespace_stores_per_shard: capacity,
            ..*brain_core::bounds::active()
        }
    }

    fn fixture_partition(capacity: usize) -> NamespaceStorePartition {
        let bounds = fixture_namespace_bounds(capacity);
        let boot = crate::machine::reserve_boot_memory(None, &bounds).unwrap();
        ShardRuntimeMemory::from_boot(&boot, 0).namespace_store_partition(&bounds)
    }

    #[test]
    fn shard_lexical_writer_pool_capacity_matches_machine_bounds() {
        let dir = TempDir::new().unwrap();
        let catalog = brain_storage::NamespaceCatalog::reconcile(dir.path(), &[]).unwrap();
        let dirs = brain_ops::test_support::lexical_dirs_for_tests(catalog, []);
        for count in [1, 3] {
            let bounds = brain_core::bounds::MachineBounds {
                text_writers_per_shard: count,
                ..*brain_core::bounds::active()
            };
            assert_eq!(
                shard_lexical_indexes(
                    dirs.clone(),
                    &bounds,
                    brain_ops::index::text_indexer::CommitPolicy::default()
                )
                .writers()
                .total(),
                count
            );
        }
    }

    #[test]
    fn shard_namespace_store_capacity_matches_the_boot_ledger() {
        use brain_metadata::{db::StoreAdmission, MetadataDbError};
        use brain_planner::executor::context::FixtureKeySources;

        let bounds = fixture_namespace_bounds(2);
        let capacity = bounds.open_namespace_stores_per_shard;
        let boot = crate::machine::reserve_boot_memory(Some(8 << 30), &bounds).unwrap();
        let dir = TempDir::new().unwrap();
        let cfg = stub_spawn_config(dir.path())
            .with_key_sources(Arc::new(FixtureKeySources))
            .with_runtime_memory(&boot, 0);
        let (handle, joiner) = spawn_shard_with_bounds(0, cfg, &bounds, None).expect("spawn");
        let stores = handle.namespace_stores.as_ref().unwrap();
        let namespaces: Vec<_> = (0..=capacity)
            .map(|n| {
                stores
                    .admit_namespace(&format!("ledger-tenant-{n}"))
                    .unwrap()
            })
            .collect();
        let held: Vec<_> = namespaces[..capacity]
            .iter()
            .map(|&namespace| stores.get(namespace))
            .collect::<Result<_, _>>()
            .expect("admit every slot reserved in the boot ledger");
        let Err(error) = stores.get(namespaces[capacity]) else {
            panic!("admitted a store beyond the boot ledger");
        };
        assert!(matches!(
            error,
            MetadataDbError::Admission(StoreAdmission::Saturated { capacity: bound })
                if bound.get() == capacity
        ));
        assert_eq!(
            brain_ops::OpError::from(error).error_code(),
            brain_ops::ErrorCode::Overloaded
        );
        assert_eq!(stores.sweep_namespaces().len(), held.len());
        drop(held);
        drop(handle);
        joiner.join().expect("join");
    }

    #[test]
    fn catalog_backlog_finishes_with_more_namespaces_than_store_capacity() {
        use brain_planner::executor::context::FixtureKeySources;

        let (dir, metadata) = catalog_fixture();
        let namespaces: Vec<_> = (0..3)
            .map(|n| intern_ns(&metadata, &format!("backlog-tenant-{n}")).into())
            .collect();
        let stores = activate_namespace_stores(0, dir.path(), metadata, fixture_partition(1))
            .unwrap()
            .with_key_sources(Arc::new(FixtureKeySources));
        let executor = LocalExecutorBuilder::new(Placement::Unbound)
            .make()
            .unwrap();
        let events = crate::logging::capture_json(|| {
            executor.run(open_namespace_backlog(
                stores.clone(),
                Rc::new(Cell::new(false)),
            ));
        });
        let summary = events
            .iter()
            .find(|event| event["fields"]["message"] == "namespace stores opened")
            .expect("activation backlog summary");
        assert_eq!(summary["fields"]["opened"], 3);
        assert_eq!(summary["fields"]["failed"], 0);
        assert_eq!(stores.sweep_namespaces().len(), 1);

        for (index, &namespace) in namespaces.iter().enumerate() {
            let store = stores.get(namespace).unwrap();
            let txn = store.write_txn().unwrap();
            brain_metadata::extraction_queue_enqueue(&txn, MemoryId::from(index as u128 + 1), 1)
                .unwrap();
            txn.commit().unwrap();
        }
        let held = stores.get(namespaces[0]).unwrap();
        let partial = extraction_backlog(&stores, &Default::default()).unwrap();
        assert!(!partial.is_complete());
        assert_eq!(partial.depth, 1);
        drop(held);

        let backlog = extraction_backlog(&stores, &Default::default()).unwrap();
        assert!(backlog.is_complete());
        assert_eq!(backlog.depth, 3);
        assert_eq!(stores.sweep_namespaces().len(), 1);
    }

    #[test]
    fn shard_activation_opens_the_catalog_backlog_on_blocking_threads() {
        use brain_planner::executor::context::{
            FixtureKeySources, NamespaceKeyError, NamespaceKeySources, NamespaceKeys,
        };

        struct RecordingKeys(flume::Sender<Option<String>>);

        impl NamespaceKeySources for RecordingKeys {
            fn key_sources(
                &self,
                paths: &brain_storage::NamespacePaths,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                self.0
                    .send(std::thread::current().name().map(str::to_owned))
                    .unwrap();
                FixtureKeySources.key_sources(paths)
            }
        }

        let dir = TempDir::new().unwrap();
        let shard_dir = dir.path().join("7");
        brain_storage::ensure_dirs(&shard_dir).unwrap();
        let paths = ShardPaths::at(&shard_dir);
        let metadata = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
        intern_ns(&metadata, "acme");
        intern_ns(&metadata, "other");
        let stores = NamespaceStores::new(metadata, shard_dir);
        let expected = stores.unopened().len();
        assert_eq!(
            expected, 2,
            "the two tenants, and no store for the system namespace"
        );
        drop(stores);

        let (opened, opens) = flume::unbounded();
        let cfg = stub_spawn_config(dir.path()).with_key_sources(Arc::new(RecordingKeys(opened)));
        let bounds = fixture_namespace_bounds(2);
        let (handle, joiner) = spawn_shard_with_bounds(7, cfg, &bounds, None).expect("spawn");
        let wait = std::time::Duration::from_secs(5);
        for _ in 0..expected {
            let thread = opens.recv_timeout(wait).expect("namespace open");
            assert!(
                !thread.as_deref().unwrap_or("").starts_with("brain-shard-7"),
                "opened on {thread:?}"
            );
        }
        let stores = handle.namespace_stores.as_ref().unwrap();
        let deadline = std::time::Instant::now() + wait;
        while !stores.unopened().is_empty() {
            assert!(
                std::time::Instant::now() < deadline,
                "backlog did not finish"
            );
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        drop(handle);
        joiner.join().expect("join");
    }

    #[test]
    fn shard_join_releases_namespace_backlog_stores() {
        use brain_planner::executor::context::{
            FixtureKeySources, NamespaceKeyError, NamespaceKeySources, NamespaceKeys,
        };

        struct BlockingKeys {
            started: flume::Sender<()>,
            release: flume::Receiver<()>,
        }

        impl NamespaceKeySources for BlockingKeys {
            fn key_sources(
                &self,
                paths: &brain_storage::NamespacePaths,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                self.started.send(()).unwrap();
                let _ = self.release.recv();
                FixtureKeySources.key_sources(paths)
            }
        }

        let dir = TempDir::new().unwrap();
        let shard_dir = dir.path().join("7");
        brain_storage::ensure_dirs(&shard_dir).unwrap();
        let paths = ShardPaths::at(&shard_dir);
        let metadata = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
        intern_ns(&metadata, "acme");
        intern_ns(&metadata, "other");
        let stores = NamespaceStores::new(metadata, shard_dir);
        let unopened = stores.unopened();
        assert_eq!(
            unopened.len(),
            2,
            "the two tenants, and no store for the system namespace"
        );
        let metadata_paths: Vec<_> = unopened
            .into_iter()
            .map(|namespace| stores.namespace_paths(namespace).unwrap().metadata_db())
            .collect();
        drop(stores);

        let (started, starts) = flume::unbounded();
        let (release, released) = flume::bounded(1);
        let cfg = stub_spawn_config(dir.path()).with_key_sources(Arc::new(BlockingKeys {
            started,
            release: released,
        }));
        let (handle, joiner) = spawn_shard(7, cfg).expect("spawn");
        starts
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("backlog open in flight");
        drop(handle);
        drop(release);
        joiner.join().expect("join");

        for path in metadata_paths {
            std::fs::create_dir_all(path.parent().unwrap()).expect("namespace metadata directory");
            MetadataDb::open(path).expect("reopen namespace metadata after shard join");
        }
    }

    #[test]
    fn shard_namespace_backlog_logs_one_summary() {
        let (dir, md) = catalog_fixture();
        intern_ns(&md, "acme");
        let stores = activate_namespace_stores(7, dir.path(), md, fixture_partition(1))
            .unwrap()
            .with_key_sources(Arc::new(
                brain_planner::executor::context::FixtureKeySources,
            ));
        let expected = stores.unopened().len();
        let executor = LocalExecutorBuilder::new(Placement::Unbound)
            .make()
            .expect("local executor for namespace opener");
        let events = crate::logging::capture_json(|| {
            let span = tracing::info_span!("shard", shard_id = 7);
            let stop = Rc::new(Cell::new(false));
            executor.run(open_namespace_backlog(stores, stop).instrument(span));
        });
        let [event] = events.as_slice() else {
            panic!("expected one opener summary, got {events:?}");
        };
        assert_eq!(event["span"]["shard_id"], 7);
        assert_eq!(event["level"], "INFO");
        assert_eq!(event["fields"]["message"], "namespace stores opened");
        assert_eq!(event["fields"]["opened"].as_u64(), Some(expected as u64));
        assert_eq!(event["fields"]["failed"], 0);
        assert!(event["fields"]["elapsed_ms"].is_u64());
    }

    #[test]
    fn catalog_absent_is_rebuilt_from_the_store() {
        let (dir, md) = catalog_fixture();
        let id = intern_ns(&md, "acme");
        assert!(
            brain_storage::load_catalog(dir.path()).is_err(),
            "no catalog yet"
        );
        activate_namespace_stores(7, dir.path(), md, fixture_partition(1)).expect("reconcile");
        let entries = brain_storage::load_catalog(dir.path()).expect("catalog written");
        assert!(entries.iter().any(|e| e.id == id && e.name == "acme"));
    }

    #[test]
    fn catalog_contradicting_the_store_loses() {
        let (dir, md) = catalog_fixture();
        let id = intern_ns(&md, "acme");
        drop(
            brain_storage::NamespaceCatalog::reconcile(dir.path(), &[(999, "ghost".into())])
                .expect("seed a wrong catalog"),
        );
        activate_namespace_stores(7, dir.path(), md, fixture_partition(1)).expect("reconcile");
        let entries = brain_storage::load_catalog(dir.path()).expect("catalog");
        assert!(
            entries.iter().any(|e| e.id == id && e.name == "acme"),
            "the store's namespace must win"
        );
        assert!(
            !entries.iter().any(|e| e.name == "ghost"),
            "a catalog row naming no directory must not survive"
        );
    }

    /// A rename moves no bytes: the address the directory is named by is
    /// allocated once and reconciliation never reallocates it.
    ///
    /// No rename operation exists yet, so the registry's name index is
    /// rewritten here directly — which is the whole of what a rename would do
    /// to the state this function reads.
    #[test]
    fn a_rename_leaves_the_namespace_directory_where_it_was() {
        let (dir, md) = catalog_fixture();
        let id = intern_ns(&md, "acme");
        let stores = activate_namespace_stores(7, dir.path(), md.clone(), fixture_partition(1))
            .expect("reconcile");
        stores
            .get(brain_core::NamespaceId::from(id))
            .expect("open store");
        drop(stores);
        let before = brain_storage::load_catalog(dir.path()).expect("catalog");
        let address = before.iter().find(|e| e.id == id).unwrap().uuid;

        {
            let wtxn = md.write_txn().expect("write txn");
            {
                let mut by_name = wtxn.open_table(NAMESPACE_BY_NAME_TABLE).expect("by name");
                by_name.remove("acme").expect("drop the old name");
                by_name.insert("acme-eu", &id).expect("take the new one");
            }
            wtxn.commit().expect("commit");
        }
        activate_namespace_stores(7, dir.path(), md, fixture_partition(1))
            .expect("reconcile after rename");

        let after = brain_storage::load_catalog(dir.path()).expect("catalog");
        let row = after.iter().find(|e| e.id == id).unwrap();
        assert_eq!(row.uuid, address, "the directory does not move");
        assert_eq!(row.name, "acme-eu", "only the label changed");
        assert!(ShardPaths::at(dir.path())
            .ns_root()
            .join(address.to_string())
            .is_dir());
    }

    /// Losing the catalog over a populated `ns/` stops the boot rather than
    /// rebuilding. Every directory there is named by an address recorded only
    /// in that file, so a rebuild would allocate new ones and leave a tenant's
    /// rows, indexes and key material on disk and unreachable.
    #[test]
    fn shard_activation_refuses_an_unreadable_catalog_over_existing_directories() {
        let dir = TempDir::new().unwrap();
        let shard_dir = dir.path().join("7");
        let paths = ShardPaths::at(&shard_dir);
        brain_storage::ensure_dirs(&shard_dir).unwrap();
        let metadata = Arc::new(MetadataDb::open(paths.metadata_db()).unwrap());
        let id = brain_core::NamespaceId::from(intern_ns(&metadata, "acme"));
        let stores = NamespaceStores::new(metadata, shard_dir);
        stores.get(id).expect("open store");
        let ns_dir = paths
            .ns_root()
            .join(stores.namespace_paths(id).unwrap().uuid().to_string());
        drop(stores);
        std::fs::write(paths.namespace_catalog(), b"{ unreadable catalog").unwrap();

        let error = match spawn_shard(7, stub_spawn_config(dir.path())) {
            Err(error) => error,
            Ok((handle, joiner)) => {
                drop(handle);
                joiner.join().expect("join");
                panic!("an unreadable catalog over a populated ns/ must stop the boot");
            }
        };
        assert!(matches!(
            error,
            ShardError::NamespaceCatalogActivation { shard_id: 7, .. }
        ));
        assert!(error.to_string().contains("shard 7"));
        assert!(
            ns_dir.is_dir(),
            "the refusal leaves the tenant's directory exactly where it was"
        );
    }

    #[test]
    fn a_truncated_catalog_refuses_activation_and_is_preserved() {
        let (dir, md) = catalog_fixture();
        intern_ns(&md, "acme");
        let path = ShardPaths::at(dir.path()).namespace_catalog();
        let truncated = b"{";
        std::fs::write(&path, truncated).unwrap();

        assert!(matches!(
            activate_namespace_stores(7, dir.path(), md, fixture_partition(1)),
            Err(ShardError::NamespaceCatalogActivation { shard_id: 7, .. })
        ));
        assert_eq!(std::fs::read(path).unwrap().as_slice(), truncated);
    }

    #[test]
    fn a_namespace_in_the_store_gets_its_directory() {
        let (dir, md) = catalog_fixture();
        let id = intern_ns(&md, "acme");
        let stores =
            activate_namespace_stores(7, dir.path(), md, fixture_partition(1)).expect("reconcile");
        stores
            .get(brain_core::NamespaceId::from(id))
            .expect("open store");
        drop(stores);
        let address = brain_storage::load_catalog(dir.path())
            .expect("catalog")
            .iter()
            .find(|e| e.id == id)
            .unwrap()
            .uuid;
        let ns_dir = ShardPaths::at(dir.path())
            .ns_root()
            .join(address.to_string());
        assert!(
            ns_dir.is_dir(),
            "a namespace in the store gets the directory its address names"
        );
        assert!(
            ns_dir.join("keystore").is_dir(),
            "and its key material lives inside it"
        );
    }

    /// Non-negotiable: an unrecognised directory may hold a tenant's data, so
    /// reconciliation reports it and leaves it exactly as it found it.
    #[test]
    fn unrecognised_namespace_directory_is_preserved() {
        let (dir, md) = catalog_fixture();
        intern_ns(&md, "acme");
        let stray = ShardPaths::at(dir.path()).ns_root().join("4242");
        // A bare integer was the directory name before addresses; it is not an
        // address now, so reconciliation reports it and leaves it alone.
        std::fs::create_dir_all(&stray).unwrap();
        let witness = stray.join("tenant.data");
        std::fs::write(&witness, b"a tenant's bytes").unwrap();
        activate_namespace_stores(7, dir.path(), md, fixture_partition(1)).expect("reconcile");
        assert!(
            stray.is_dir(),
            "an unrecognised namespace directory must never be deleted"
        );
        assert_eq!(
            std::fs::read(&witness).unwrap(),
            b"a tenant's bytes",
            "its contents must be untouched"
        );
    }

    #[test]
    fn a_directory_that_is_not_an_address_is_preserved() {
        let (dir, md) = catalog_fixture();
        intern_ns(&md, "acme");
        let stray = ShardPaths::at(dir.path()).ns_root().join("not-an-address");
        std::fs::create_dir_all(&stray).unwrap();
        activate_namespace_stores(7, dir.path(), md, fixture_partition(1)).expect("reconcile");
        assert!(
            stray.is_dir(),
            "a directory whose name is not an address is preserved too"
        );
    }

    /// First boot: nothing has been interned, so the name index may not exist
    /// yet. Reconciliation must not turn that into a failed boot.
    #[test]
    fn reconciliation_survives_a_store_with_no_namespaces_yet() {
        let (dir, md) = catalog_fixture();
        activate_namespace_stores(7, dir.path(), md, fixture_partition(1))
            .expect("a store with no interned namespace must not fail boot");
    }

    // ── WAL replay routes each record to the store that owns it ─────────
    //
    // Every tenant read resolves through the per-namespace store, so these
    // assert a SEPARATION rather than a presence: the namespace store holds
    // the row AND the shard store does not. Only the separation tells the
    // fix from the defect — a row in the shard store is present in a file no
    // tenant read resolves through, and that is indistinguishable from a
    // namespace that simply has no rows yet.

    /// A shard directory with its stores open and one namespace interned.
    ///
    /// The namespace is interned in the SHARD store, because that registry is
    /// the authority routing refuses against and the live path commits it there
    /// ahead of the WAL append of anything written under it.
    struct ReplayFixture {
        _dir: TempDir,
        paths: brain_storage::ShardPaths,
        shard_uuid: [u8; 16],
        stores: brain_planner::executor::context::NamespaceStores,
    }

    impl ReplayFixture {
        fn new() -> Self {
            Self::with_key_sources(Arc::new(
                brain_planner::executor::context::FixtureKeySources,
            ))
        }

        fn with_key_sources(
            keys: Arc<dyn brain_planner::executor::context::NamespaceKeySources>,
        ) -> Self {
            let dir = TempDir::new().expect("tempdir");
            brain_storage::ensure_dirs(dir.path()).expect("shard dirs");
            let paths = brain_storage::ShardPaths::at(dir.path());
            let shard: SharedMetadataDb =
                Arc::new(MetadataDb::open(paths.metadata_db()).expect("open shard store"));
            let stores = brain_planner::executor::context::NamespaceStores::new(
                shard,
                dir.path().to_path_buf(),
            )
            .with_key_sources(keys);
            Self {
                _dir: dir,
                paths,
                shard_uuid: [7u8; 16],
                stores,
            }
        }

        fn intern(&self, name: &str) -> brain_core::NamespaceId {
            let wtxn = self.stores.shared().write_txn().expect("write txn");
            let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, 1)
                .expect("intern namespace");
            wtxn.commit().expect("commit");
            id
        }

        /// Append `records` to a fresh WAL and shut it down cleanly — the state
        /// a crash leaves for replay: durable records, no store.
        fn write_wal(&self, records: Vec<WalRecord>) {
            let wal_dir = self.paths.wal_dir();
            let shard_uuid = self.shard_uuid;
            glommio::LocalExecutorBuilder::default()
                .name("shard-replay-routing-wal")
                .spawn(move || async move {
                    let wal = Wal::create(&wal_dir, shard_uuid).await.expect("create wal");
                    for record in records {
                        wal.append(record).await.expect("append");
                    }
                    wal.shutdown().await.expect("shutdown");
                })
                .expect("spawn")
                .join()
                .expect("join");
        }

        fn replay(&self) -> Result<u64, ShardError> {
            let mut arena =
                ArenaFile::open(self.paths.arena(), self.shard_uuid, 16).expect("open arena");
            let sinks = ShardRecoverySinks::new(self.stores.clone());
            let (report, _alloc) =
                recover(&mut arena, &self.paths.wal_dir(), self.shard_uuid, &sinks)?;
            Ok(report.records_replayed)
        }
    }

    /// An ENCODE record naming `namespace` in both of the places a record
    /// states one: the payload's own field and the namespace packed into the
    /// memory id.
    fn replay_encode_record(namespace: brain_core::NamespaceId, slot: u64) -> WalRecord {
        use brain_core::{MemoryKind, SessionId, SpaceId};
        use brain_storage::wal::payload::{EncodePayload, WalPayload};
        use brain_storage::wal::record::Lsn;

        let memory_id = MemoryId::pack(namespace.raw(), slot, 1);
        let keys = brain_metadata::tables::entity_mention::fixture_entity_keys();
        let sealed = brain_metadata::recovery::memory::seal_encode_payloads(
            Some(&keys),
            brain_metadata::RowScope::new(namespace, SpaceId::default()),
            memory_id,
            None,
            "hello",
            &[],
        )
        .expect("seal the fixture text under its memory and tenant binding");
        let payload = EncodePayload {
            sealed_source_context: Vec::new(),
            memory_id,
            request_id: [1u8; 16].into(),
            space_id: SpaceId::default(),
            namespace_id: namespace,
            session_id: SessionId(0),
            kind: MemoryKind::Episodic,
            salience_initial: 0.5,
            embedding_model_fp: [0xAB; 16],
            sealed_text: sealed.sealed_text,
            text_len: sealed.text_len,
            sealed_vector: sealed.sealed_vector,
            vector_dims: sealed.vector_dims,
            edges: Vec::new(),
            request_hash: [0; 32],
            response_payload: Vec::new(),
            created_at_unix_nanos: 1_700_000_000_000_000_000,
            subject: None,
            tier: brain_core::TrustTier::Observed as u8,
            content_hash: None,
        };
        WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_000,
            0,
            &WalPayload::Encode(payload),
        )
    }

    fn holds_memory(db: &MetadataDb, memory_id: MemoryId) -> bool {
        use brain_metadata::tables::memory::MEMORIES_TABLE;
        let rtxn = db.read_txn().expect("read txn");
        let Ok(table) = rtxn.open_table(MEMORIES_TABLE) else {
            return false;
        };
        let hit = table.get(&memory_id.to_be_bytes()).expect("memory lookup");
        hit.is_some()
    }

    fn replay_vector_encode(
        namespace: brain_core::NamespaceId,
        subject: Option<brain_metadata::tables::entity_mention::SubjectId>,
        keys: &dyn brain_metadata::tables::entity_mention::SubjectDataKeys,
    ) -> brain_storage::wal::payload::EncodePayload {
        use brain_metadata::tables::memory::MemorySubject;
        use brain_storage::wal::payload::WalPayload;

        let WalPayload::Encode(mut p) = replay_encode_record(namespace, 0).typed_payload().unwrap()
        else {
            unreachable!("the fixture produces an ENCODE");
        };
        p.space_id = brain_core::SpaceId::from([3; 16]);
        p.subject = subject.map(|subject| subject.to_bytes());
        let sealed = brain_metadata::recovery::memory::seal_encode_payloads(
            Some(keys),
            brain_metadata::RowScope::new(namespace, p.space_id),
            p.memory_id,
            subject.map(|subject| MemorySubject::new(subject).unwrap()),
            "hello",
            &[0.25; VECTOR_DIM],
        )
        .unwrap();
        p.sealed_text = sealed.sealed_text;
        p.text_len = sealed.text_len;
        p.sealed_vector = sealed.sealed_vector;
        p.vector_dims = sealed.vector_dims;
        p
    }

    #[test]
    fn replay_encode_commits_a_matching_frame_pointer_and_does_not_append_twice() {
        use brain_metadata::frame_crypto::FrameCrypto;
        use brain_metadata::tables::entity_mention::FIXTURE_SUBJECT;
        use brain_storage::frames::pipeline::open_frame;
        use brain_storage::frames::segment::{read_tip, VectorSegment};
        use brain_storage::frames::writer::FrameKey;
        use brain_storage::wal::payload::WalPayload;
        use brain_storage::wal::record::Lsn;

        for subject in [None, Some(FIXTURE_SUBJECT)] {
            let fixture = ReplayFixture::new();
            let namespace = fixture.intern("acme");
            let store = fixture.stores.get(namespace).unwrap();
            let p = replay_vector_encode(
                namespace,
                subject,
                &*store
                    .subject_keys(brain_metadata::RowScope::new(
                        namespace,
                        brain_core::SpaceId::from([3; 16]),
                    ))
                    .unwrap(),
            );
            let payload = WalPayload::Encode(p.clone());
            fixture.write_wal(vec![WalRecord::from_typed(Lsn(0), 0, 1, 0, &payload)]);

            assert_eq!(fixture.replay().unwrap(), 1);
            let paths = fixture
                .stores
                .namespace_paths(namespace)
                .unwrap()
                .space(p.space_id);
            let rtxn = store.read_txn().unwrap();
            let pointer = brain_metadata::memory_vector_pointer_get(&rtxn, p.memory_id)
                .unwrap()
                .expect("replayed vector pointer");
            assert_eq!(
                pointer.sealed_under,
                if subject.is_some() {
                    brain_metadata::SealedUnder::Subject
                } else {
                    brain_metadata::SealedUnder::Space
                },
            );
            let segment = VectorSegment::open(&paths, p.space_id, pointer.segment).unwrap();
            let scope = brain_metadata::RowScope::new(namespace, p.space_id);
            let keys = store.subject_keys(scope).unwrap();
            let crypto = FrameCrypto::new(scope, &*keys);
            let body = open_frame(
                &segment,
                &crypto,
                FrameKey {
                    space: p.space_id,
                    subject,
                },
                pointer.frame_offset,
                "memory_embedding",
            )
            .unwrap();
            let rows = brain_storage::frames::decode_body(&body).unwrap();
            let frame_vector =
                brain_metadata::memory_frames::read_memory_frame(&store, &rtxn, p.memory_id)
                    .unwrap()
                    .unwrap();
            assert_eq!(frame_vector, [0.25; VECTOR_DIM]);
            assert_eq!(rows.len(), 1);
            assert_eq!(
                rows[usize::from(pointer.row_index())],
                (p.memory_id.raw(), frame_vector),
            );
            drop(rtxn);

            let tip = brain_storage::frames::Tip {
                sequence: 0,
                frames: 1,
                rows: 1,
            };
            assert_eq!(read_tip(&paths).unwrap(), tip);
            fixture.replay().unwrap();
            // An existing memory row suppresses frame publication at the sink.
            ShardRecoverySinks::new(fixture.stores.clone())
                .namespace_sink(namespace)
                .unwrap()
                .apply(1, 1, &payload)
                .unwrap();
            assert_eq!(read_tip(&paths).unwrap(), tip);
            assert_eq!(
                brain_metadata::memory_vector_pointer_get(&store.read_txn().unwrap(), p.memory_id)
                    .unwrap(),
                Some(pointer),
            );
        }
    }

    #[test]
    fn replay_keeps_the_row_without_a_vector_when_its_key_is_destroyed() {
        use brain_metadata::tables::entity_mention::{fixture_entity_keys, FIXTURE_SUBJECT};
        use brain_planner::executor::context::{
            NamespaceKeyError, NamespaceKeySources, NamespaceKeys,
        };
        use brain_storage::wal::payload::WalPayload;
        use brain_storage::wal::record::Lsn;

        struct DestroyedKeySources {
            entity: Arc<brain_metadata::tables::entity_mention::InMemoryEntityKeys>,
        }

        impl NamespaceKeySources for DestroyedKeySources {
            fn key_sources(
                &self,
                _namespace: &brain_storage::NamespacePaths,
            ) -> Result<NamespaceKeys, NamespaceKeyError> {
                Ok(NamespaceKeys {
                    entity: Arc::new(brain_metadata::EveryScopeEntityKeys::new(
                        self.entity.clone(),
                    )),
                    space: Arc::new(brain_metadata::registry::keys::InMemorySpaceKeys::new()),
                })
            }
        }

        for subject in [Some(FIXTURE_SUBJECT), None] {
            let mut keys = fixture_entity_keys();
            let p = replay_vector_encode(brain_core::NamespaceId::from(1), subject, &keys);
            if subject.is_some() {
                assert!(keys.destroy_subject(FIXTURE_SUBJECT));
            } else {
                keys.destroy_space();
            }
            let fixture = ReplayFixture::with_key_sources(Arc::new(DestroyedKeySources {
                entity: Arc::new(keys),
            }));
            assert_eq!(fixture.intern("acme"), p.namespace_id);
            fixture.write_wal(vec![WalRecord::from_typed(
                Lsn(0),
                0,
                1,
                0,
                &WalPayload::Encode(p.clone()),
            )]);

            assert_eq!(fixture.replay().unwrap(), 1);
            let store = fixture.stores.get(p.namespace_id).unwrap();
            assert!(holds_memory(&store, p.memory_id));
            let rtxn = store.read_txn().unwrap();
            assert!(
                brain_metadata::memory_frames::read_memory_frame(&store, &rtxn, p.memory_id,)
                    .unwrap()
                    .is_none()
            );
            assert!(
                brain_metadata::memory_vector_pointer_get(&rtxn, p.memory_id)
                    .unwrap()
                    .is_none()
            );
            let paths = fixture
                .stores
                .namespace_paths(p.namespace_id)
                .unwrap()
                .space(p.space_id);
            assert!(!paths.vectors().exists());
        }
    }

    /// A replayed record lands in the store a tenant read consults.
    #[test]
    fn a_replayed_record_lands_in_the_store_a_tenant_read_consults() {
        let fixture = ReplayFixture::new();
        let namespace = fixture.intern("acme");
        let memory_id = MemoryId::pack(namespace.raw(), 0, 1);
        fixture.write_wal(vec![replay_encode_record(namespace, 0)]);

        assert_eq!(fixture.replay().expect("replay"), 1);

        let tenant = fixture.stores.get(namespace).expect("namespace store");
        assert!(
            holds_memory(&tenant, memory_id),
            "the replayed memory is in the store a tenant read of its namespace resolves \
             through, which is the one store that decides whether the row is visible",
        );
        assert!(
            !holds_memory(fixture.stores.shared(), memory_id),
            "and NOT in the shard store: a row there is present in a file no tenant read \
             resolves through, and looks exactly like a namespace with no rows",
        );

        let txn = tenant.read_txn().expect("tenant read transaction");
        let scope = brain_metadata::RowScope::new(namespace, brain_core::SpaceId::default());
        let keys = tenant.subject_keys(scope);
        let text = brain_metadata::tables::memory_payload::TextReader::open(
            &txn,
            keys.as_deref().map(|keys| keys as _),
            scope,
        )
        .expect("open the tenant's sealed text table");
        assert_eq!(
            text.get_string(memory_id).expect("open the replayed text"),
            Some("hello".to_owned()),
            "the tenant read must recover the payload bound to this memory",
        );
    }

    /// A phase body routes on the namespace inside the body.
    ///
    /// The half the storage crate cannot route on its own: a phase body is an
    /// rkyv row type `brain-storage` does not depend on, so the namespace is
    /// read here. It is readable in the clear for exactly this reason — the
    /// namespace chooses the store, so it cannot be sealed under a key that
    /// store holds.
    #[test]
    fn a_phase_body_routes_to_the_namespace_inside_its_body() {
        use brain_core::SpaceId;
        use brain_metadata::recovery::phase_bodies::{encode_space_create, SpaceCreateBody};
        use brain_storage::wal::kinds::WalRecordKind;
        use brain_storage::wal::payload::{PhaseBodyRecord, WalPayload};
        use brain_storage::wal::record::Lsn;

        let fixture = ReplayFixture::new();
        let namespace = fixture.intern("acme");
        let space = SpaceId::default();
        let body = encode_space_create(&SpaceCreateBody {
            namespace_id: namespace.raw(),
            space_id: space.into(),
            space_string: "acme/app/default".to_string(),
            created_at_unix_nanos: 1_700_000_000_000_000_000,
            metadata: None,
        });
        fixture.write_wal(vec![WalRecord::from_typed(
            Lsn(0),
            0,
            1_700_000_000_000_000_000,
            0,
            &WalPayload::PhaseBody(PhaseBodyRecord::new(
                WalRecordKind::SpaceCreate,
                space,
                body,
            )),
        )]);

        assert_eq!(fixture.replay().expect("replay"), 1);

        let registered = |db: &MetadataDb| -> bool {
            let rtxn = db.read_txn().expect("read txn");
            brain_metadata::space_get(&rtxn, namespace.raw(), space.into())
                .expect("space get")
                .is_some()
        };

        let tenant = fixture.stores.get(namespace).expect("namespace store");
        assert!(
            registered(&tenant),
            "the replayed space is in its own namespace's registry, which is where a live \
             create put it and where every read of it looks",
        );
        assert!(
            !registered(fixture.stores.shared()),
            "and not in the shard store's",
        );
    }

    /// A record naming an unknown namespace refuses the spawn.
    ///
    /// Not a fallback and not a skip. The shard store would accept the row and
    /// report a clean boot while no tenant read could ever see it; skipping
    /// would drop an acknowledged write. Both read as success, which is why
    /// this is the one place the boot stops.
    #[test]
    fn a_record_naming_an_unknown_namespace_refuses_the_spawn() {
        use brain_storage::recovery::SinkRouteError;

        let fixture = ReplayFixture::new();
        // Never interned: the only namespace in a fresh registry is the
        // reserved system one at id 0.
        let unknown = brain_core::NamespaceId::from(404);
        let memory_id = MemoryId::pack(404, 0, 1);
        fixture.write_wal(vec![replay_encode_record(unknown, 0)]);

        let error = fixture
            .replay()
            .expect_err("an unknown namespace must refuse");
        let message = error.to_string();
        match error {
            ShardError::Recovery(RecoveryError::Routing {
                source: SinkRouteError::UnknownNamespace(namespace),
                ..
            }) => assert_eq!(namespace, 404),
            other => panic!("expected a routing refusal, got {other:?} ({message})"),
        }

        assert!(
            !holds_memory(fixture.stores.shared(), memory_id),
            "nothing is written to the shard store on the way to the refusal",
        );
    }
}
