//! The background base build and view load of a resident generation's disk
//! IVF index.
//!
//! The shard build seat opens the index and prepares a base on the blocking
//! pool when one is needed. The generation's write lane publishes or repairs
//! membership before the view is offered under the shard's vector budget.

use std::num::{NonZeroU32, NonZeroUsize};
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use brain_core::bounds::SlotStoreBounds;
use brain_core::{MemoryId, NamespaceId};
use brain_index::ivf::chunk::{ChunkError, DecodedChunk};
use brain_metadata::memory_frames::GenerationFrameReader;
use brain_metadata::memory_ivf::{publish_with_membership, reconcile_at_load, MemoryIvfError};
use brain_metadata::tables::memory_ivf_list::{applied, erasure_epoch, PlacementCommit};
use brain_metadata::tables::memory_ivf_pending::{PendingIndexError, PendingReader};
use brain_metadata::tables::vector_pointer::PlacementReader;
use brain_metadata::{
    GenerationSubjectErased, MetadataDb, PublishedSpaceRecords, RowScope, SpaceSubjectErasureError,
    SubjectDataKeys, SubjectKeyState,
};
use brain_ops::handlers::recall::DEFAULT_RECALL_RESULTS;
use brain_ops::{BackpressureCause, OpError};
use brain_planner::executor::{
    build_base, with_vector_snapshot_on, BacklogBound, BaseRows, BaseSummary, BuildError,
    BuiltBase, ChunkKeys, ChunkLevel, ChunkOpenRefused, DiskIvfState, DiskIvfTails, DiskIvfView,
    IvfCalibration, IvfOffer, KeyDomain, PinnedIvf, ResidentSpaceRead, ResidentSpaceRecordsError,
    ResidentSpaceVectors, SnapshotPendingError, SpaceIvfKeys, SpaceVectorSnapshot,
    SpaceVectorsError, TailError, VectorAccessCosts, VectorBudget, ViewLoadError,
};
use brain_planner::query::{AnnState, VectorAccess, VectorPath};
use brain_storage::frames::{SegmentHandles, FRAME_MAX_ROWS, ROW_PLAINTEXT_BYTES};
use brain_storage::layout::SpacePaths;
use brain_storage::vector_index::{
    ChunkPointer, IndexBinding, Manifest, SealedChunk, VectorIndexError, VectorIndexStore,
};
use brain_storage::SpaceIdentity;
use tracing::Instrument;

use super::errors::unavailable;
use super::ivf_files::release_ivf_files;
use super::memory_ann_build::next_step_read;
use super::registry::{JobClass, Slot, SlotKey};
use super::writes::LaneReply;
use super::{LaneJob, SlotRead, SpaceOperations};

/// Why a build stopped before its view was offered to the budget.
#[derive(Debug, thiserror::Error)]
enum BuildFailure {
    #[error(transparent)]
    Build(#[from] BuildError),
    #[error(transparent)]
    Records(#[from] ResidentSpaceRecordsError),
    #[error("vector index: {0}")]
    Store(#[from] VectorIndexError),
    #[error(transparent)]
    Publish(#[from] MemoryIvfError),
    #[error("cannot access the disk IVF files: {0}")]
    Io(#[from] std::io::Error),
    #[error(transparent)]
    View(#[from] ViewLoadError),
    #[error(transparent)]
    Recovery(#[from] MemoryIvfError<RecoveryChunkError>),
    #[error(transparent)]
    Erasure(#[from] SpaceSubjectErasureError),
    #[error("disk IVF erasure records: {0}")]
    ErasureRecords(#[from] redb::Error),
    #[error("the space payload key is unavailable")]
    NoSpaceKey,
    #[error("the generation left residency during IVF publication")]
    Withdrawn,
    #[error("the IVF publication lane refused the job: {0}")]
    Lane(#[from] OpError),
}

/// How one build ended.
enum BuildOutcome {
    /// The view was offered to the budget and the index reads `state`.
    Offered {
        state: DiskIvfState,
        built: Option<BaseSummary>,
    },
    /// The generation left residency or another caller owns its load.
    Withdrawn,
    BudgetUnavailable,
    ErasureOvertookBuild,
    /// A step failed before the view reached the budget.
    Failed(BuildFailure),
}

impl BuildOutcome {
    fn name(&self) -> &'static str {
        match self {
            Self::Offered {
                state: DiskIvfState::Ready { .. },
                ..
            } => "ready",
            Self::Offered {
                state: DiskIvfState::OverBudget { .. },
                ..
            } => "over_budget",
            Self::Offered {
                state: DiskIvfState::Absent,
                ..
            } => "load_failed",
            Self::Offered { .. } | Self::Withdrawn => "withdrawn",
            Self::BudgetUnavailable => "build_over_budget",
            Self::ErasureOvertookBuild => "erasure_epoch_changed",
            Self::Failed(_) => "failed",
        }
    }

    /// A ready or over-budget index changes how the generation's recalls
    /// run, so an operator sees it; a failure is a fault. A view the
    /// residency slot refused was already reported by the slot, and a
    /// withdrawn build changes nothing.
    fn log(&self, elapsed: Duration) {
        let build_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
        let outcome = self.name();
        match self {
            Self::Offered {
                state: state @ (DiskIvfState::Ready { .. } | DiskIvfState::OverBudget { .. }),
                built,
            } => {
                let (lists, codes, seq, resident_bytes) = match *state {
                    DiskIvfState::Ready {
                        lists, codes, seq, ..
                    } => (lists, codes, seq, 0),
                    DiskIvfState::OverBudget { bytes } => (0, 0, 0, bytes),
                    _ => (0, 0, 0, 0),
                };
                tracing::info!(
                    outcome,
                    built = built.is_some(),
                    lists,
                    codes,
                    seq,
                    refused_bytes = resident_bytes,
                    chunks = built.map_or(0, |summary| summary.chunks()),
                    chunk_bytes = built.map_or(0, |summary| summary.chunk_bytes()),
                    calibration_queries = built.map_or(0, |summary| summary.calibration_queries()),
                    sample_vectors = built.map_or(0, |summary| summary.sample_vectors()),
                    sample_bytes = built.map_or(0, |summary| summary.sample_bytes()),
                    calibrated_depth = built
                        .and_then(|summary| summary.calibrated_depth())
                        .map_or(0, |depth| depth.get()),
                    build_ms,
                    "disk ivf index loaded"
                );
            }
            Self::Offered { .. }
            | Self::Withdrawn
            | Self::BudgetUnavailable
            | Self::ErasureOvertookBuild => {
                tracing::debug!(outcome, build_ms, "disk ivf index build ended");
            }
            Self::Failed(error) => tracing::warn!(
                outcome,
                build_ms,
                error = %error,
                "disk ivf index build failed"
            ),
        }
    }
}

impl SpaceOperations {
    /// Finish the swept generation's IVF erasure even if the request
    /// waiting on the result disconnects. The retirement completes the
    /// operator's erasure, so it is admitted as foreground work in admission
    /// order: it waits for the shard's write budget until its deadline and
    /// never for the lane's background seat, which derivation work fills.
    pub async fn retire_disk_ivf_erasure(
        self: &Arc<Self>,
        key: SlotKey,
        identity: SpaceIdentity,
    ) -> Result<u64, OpError> {
        let owner = Arc::clone(self);
        let (finished, answer) = flume::bounded(1);
        glommio::spawn_local(async move {
            let result = owner.finish_disk_ivf_erasure(key, identity).await;
            let _ = finished.send(result);
        })
        .detach();
        answer.recv_async().await.map_err(unavailable)?
    }

    async fn finish_disk_ivf_erasure(
        self: &Arc<Self>,
        key: SlotKey,
        identity: SpaceIdentity,
    ) -> Result<u64, OpError> {
        let _seat = self
            .disk_ivf_build_seat
            .acquire()
            .await
            .map_err(unavailable)?;
        let published = self.published(key, JobClass::Foreground, None).await?;
        if published.identity() != identity {
            return Err(unavailable(BuildFailure::Withdrawn));
        }
        let epoch = self
            .replace_erased_geometry(key, &published)
            .await
            .map_err(unavailable)?;
        #[cfg(test)]
        if let Some(hook) = &self.disk_ivf_publication_hook {
            hook.pause(PublicationPoint::RetirementSynced).await;
        }
        let (reply, answer) = LaneReply::channel();
        let step = DiskIvfPublication {
            generation: Arc::downgrade(published.vectors()),
            action: PublicationAction::Retirement { epoch, reply },
            span: tracing::Span::current(),
        };
        self.enqueue(key, LaneJob::DiskIvf(step), JobClass::Foreground, None)
            .await?
            .answer(answer)
            .await
            .map_err(unavailable)??
            .map_err(unavailable)?;
        Ok(epoch)
    }

    /// Resume derived-state erasure after WAL replay while startup has
    /// exclusive use of this generation's records and files.
    pub fn resume_disk_ivf_erasure(
        db: &MetadataDb,
        pin: &PublishedSpaceRecords,
        namespace: NamespaceId,
        keys: &dyn SubjectDataKeys,
    ) -> Result<(), OpError> {
        resume_erasure(db, pin, namespace, keys).map_err(unavailable)
    }

    async fn replace_erased_geometry(
        self: &Arc<Self>,
        key: SlotKey,
        published: &Arc<super::PublishedRead>,
    ) -> Result<u64, BuildFailure> {
        let vectors = published.vectors();
        let disk = vectors.disk_ivf();
        loop {
            let source = disk.pin();
            let read = published.read().map_err(OpError::from)?;
            let lease = read.clone();
            let budget = Arc::clone(&self.vector_budget);
            let prepared =
                brain_blocking::spawn(move || prepare_erasure_index(&read, &budget)).await;
            #[cfg(test)]
            tail_refresh_fixture::seat_holder_progressed();
            let prepared = match prepared {
                Ok(prepared) => prepared,
                Err(BuildFailure::Build(BuildError::ChangedSnapshot)) => continue,
                Err(error) => return Err(error),
            };
            let (view, paths) = match prepared {
                ErasureIndex::Absent { paths, epoch } => {
                    drop(source);
                    for (_, drained) in disk.older_publications(u64::MAX) {
                        let _ = drained.recv_async().await;
                    }
                    release_ivf_files(published.identity(), u64::MAX).await;
                    brain_blocking::spawn(move || {
                        let _lease = lease;
                        VectorIndexStore::discard(&paths)
                    })
                    .await?;
                    disk.acknowledge_retired_publications(u64::MAX);
                    return Ok(epoch);
                }
                ErasureIndex::Current { store, view } => (view, store.paths().clone()),
                ErasureIndex::Repair { store, view } => {
                    publish_on_lane(
                        self,
                        key,
                        Arc::downgrade(vectors),
                        Box::new(PreparedPublication::Recover { store, view }),
                        JobClass::Foreground,
                    )
                    .await?;
                    continue;
                }
                ErasureIndex::Replacement { paths, prepared } => {
                    #[cfg(test)]
                    if let Some(hook) = &self.disk_ivf_publication_hook {
                        hook.pause(PublicationPoint::Prepared).await;
                    }
                    match publish_on_lane(
                        self,
                        key,
                        Arc::downgrade(vectors),
                        prepared,
                        JobClass::Foreground,
                    )
                    .await
                    {
                        Ok((view, _)) => (view, paths),
                        Err(BuildFailure::Publish(MemoryIvfError::ErasureEpochChanged {
                            ..
                        })) => continue,
                        Err(error) => return Err(error),
                    }
                }
            };
            #[cfg(test)]
            tail_refresh_fixture::seat_holder_progressed();
            let sequence = view.sequence();
            let epoch = view.erasure_epoch();
            let binding = *view.binding();
            if let Some(source) = source {
                if source.sequence() < sequence
                    && !disk.install_recentered(&source, view, &*self.vector_budget)
                {
                    return Err(BuildError::OverBudget.into());
                }
            } else {
                disk.published(sequence);
                let ticket = disk.begin_load().ok_or(BuildFailure::Withdrawn)?;
                if !matches!(
                    disk.finish_load(ticket, Ok(view), &*self.vector_budget),
                    DiskIvfState::Ready { .. }
                ) {
                    return Err(BuildError::OverBudget.into());
                }
            }
            #[cfg(test)]
            if let Some(hook) = &self.disk_ivf_publication_hook {
                hook.pause(PublicationPoint::Retiring).await;
            }
            self.start_disk_ivf_tail_refresh(key, vectors);
            for (_, drained) in disk.older_publications(sequence) {
                let _ = drained.recv_async().await;
            }
            release_ivf_files(published.identity(), sequence).await;
            brain_blocking::spawn(move || {
                let _lease = lease;
                VectorIndexStore::open_retaining_history(paths, binding)?.retire_history()
            })
            .await?;
            disk.acknowledge_retired_publications(sequence);
            return Ok(epoch);
        }
    }

    /// Start the disk IVF build of `vectors`' generation in the background
    /// when no build of it runs yet and no view is published, calibrating
    /// its probe depth for `calibration`.
    pub fn start_disk_ivf_build(
        self: &Arc<Self>,
        key: SlotKey,
        vectors: &Arc<ResidentSpaceVectors>,
        calibration: IvfCalibration,
    ) {
        let Ok(seat) = Arc::clone(&self.disk_ivf_build_seat).try_acquire_owned() else {
            return;
        };
        if !vectors.disk_ivf().begin_build() {
            return;
        }
        let span = tracing::debug_span!(
            "space.disk_ivf_build",
            namespace_id = key.namespace().raw(),
            space_id = %key.space().0,
        );
        let build = build_disk_ivf(
            Arc::downgrade(self),
            key,
            Arc::downgrade(vectors),
            Arc::clone(&self.vector_budget),
            calibration,
        );
        glommio::spawn_local(async move {
            let _seat = seat;
            build.instrument(span).await;
        })
        .detach();
    }
}

/// Run the started build of `vectors`' generation to its end.
async fn build_disk_ivf(
    owner: Weak<SpaceOperations>,
    key: SlotKey,
    vectors: Weak<ResidentSpaceVectors>,
    budget: Arc<VectorBudget>,
    calibration: IvfCalibration,
) {
    if let Some(generation) = vectors.upgrade() {
        let disk = generation.disk_ivf();
        for (_, drained) in disk.older_publications(u64::MAX) {
            let _ = drained.recv_async().await;
        }
        release_ivf_files(generation.identity(), u64::MAX).await;
        disk.acknowledge_retired_publications(u64::MAX);
    }
    let started = Instant::now();
    let outcome = run_build(&owner, key, &vectors, &budget, calibration).await;
    if let Some(generation) = vectors.upgrade() {
        generation.disk_ivf().build_abandoned();
    }
    outcome.log(started.elapsed());
}

async fn run_build(
    owner: &Weak<SpaceOperations>,
    key: SlotKey,
    vectors: &Weak<ResidentSpaceVectors>,
    budget: &Arc<VectorBudget>,
    calibration: IvfCalibration,
) -> BuildOutcome {
    let Some((_, read)) = next_step_read(owner, key, vectors) else {
        return BuildOutcome::Withdrawn;
    };
    let Some(owner) = owner.upgrade() else {
        return BuildOutcome::Withdrawn;
    };
    let span = tracing::Span::current();
    let build_budget = Arc::clone(budget);
    let prepared = brain_blocking::spawn(move || {
        span.in_scope(|| prepare_index(&read, &build_budget, calibration))
    })
    .await;
    #[cfg(test)]
    tail_refresh_fixture::seat_holder_progressed();
    #[cfg(test)]
    if let (Some(hook), Ok(PreparedIndex::NeedsLane(_))) =
        (&owner.disk_ivf_publication_hook, &prepared)
    {
        hook.pause(PublicationPoint::Prepared).await;
    }
    let offered = match prepared {
        Ok(PreparedIndex::Current(view)) => Ok((*view, None)),
        Ok(PreparedIndex::NeedsLane(prepared)) => {
            publish_on_lane(&owner, key, vectors.clone(), prepared, JobClass::Background).await
        }
        Err(error) => Err(error),
    };
    #[cfg(test)]
    tail_refresh_fixture::seat_holder_progressed();
    let (view, built) = match offered {
        Ok(ready) => ready,
        Err(BuildFailure::Build(BuildError::OverBudget)) => return BuildOutcome::BudgetUnavailable,
        Err(BuildFailure::Publish(MemoryIvfError::ErasureEpochChanged { .. })) => {
            return BuildOutcome::ErasureOvertookBuild;
        }
        Err(BuildFailure::Withdrawn) => return BuildOutcome::Withdrawn,
        Err(error) => return BuildOutcome::Failed(error),
    };
    let Some(generation) = vectors.upgrade() else {
        return BuildOutcome::Withdrawn;
    };
    let disk = generation.disk_ivf();
    disk.published(view.sequence());
    let Some(ticket) = disk.begin_load() else {
        return BuildOutcome::Withdrawn;
    };
    let state = disk.finish_load(ticket, Ok(view), budget.as_ref());
    if matches!(state, DiskIvfState::Ready { .. }) {
        owner.start_disk_ivf_tail_refresh(key, &generation);
    }
    BuildOutcome::Offered { state, built }
}

impl SpaceOperations {
    /// Wake one worker for the resident generation. The records transaction
    /// and every frame read belong to the blocking refresh step.
    pub fn start_disk_ivf_tail_refresh(
        self: &Arc<Self>,
        key: SlotKey,
        vectors: &Arc<ResidentSpaceVectors>,
    ) {
        if vectors.disk_ivf().request_tail_refresh() {
            #[cfg(test)]
            tail_refresh_fixture::scheduled();
            glommio::spawn_local(refresh_tails(
                Arc::downgrade(self),
                key,
                Arc::downgrade(vectors),
            ))
            .detach();
        }
    }

    /// A loaded IVF view adds its exact suffix to ENCODE's processing-lag
    /// admission. Only work beyond the reference recall's share delays admission.
    pub async fn await_disk_ivf_lag(&self, key: SlotKey, deadline: Instant) -> Result<(), OpError> {
        loop {
            let Some(drained) = self
                .registry
                .resident(key)
                .and_then(|published| published.vectors().disk_ivf().wait_for_tail_lag())
            else {
                return Ok(());
            };
            let now = Instant::now();
            if now >= deadline {
                return Err(OpError::SpaceWriteBackpressure {
                    cause: BackpressureCause::ProcessingLag,
                    retry_after_ms: NonZeroU32::new(
                        super::flow::DEFAULT_WRITE_FLOW_WAIT.as_millis() as u32,
                    )
                    .expect("the flow wait is a positive millisecond interval"),
                });
            }
            futures_lite::future::or(
                async {
                    let _ = drained.recv_async().await;
                },
                glommio::timer::sleep(deadline - now),
            )
            .await;
        }
    }
}

async fn refresh_tails(
    owner: Weak<SpaceOperations>,
    key: SlotKey,
    vectors: Weak<ResidentSpaceVectors>,
) {
    loop {
        let Some(operations) = owner.upgrade() else {
            return;
        };
        let seat = Arc::clone(&operations.disk_ivf_build_seat);
        let deadline = operations.registry.bounds().service_deadline();
        let service = operations
            .registry
            .slot(key)
            .map_or(0, |slot| slot.lane().load().service_ewma_us);
        drop(operations);

        // Give one recall page's worth of foreground writes a chance to
        // join the refresh before reserving the shard seat.
        let coalescing_window = Duration::from_micros(service)
            .saturating_mul(DEFAULT_RECALL_RESULTS)
            .min(deadline);
        #[cfg(test)]
        tail_refresh_fixture::coalescing(coalescing_window);
        if !coalescing_window.is_zero() {
            glommio::timer::sleep(coalescing_window).await;
        }
        #[cfg(test)]
        tail_refresh_fixture::seat_queued();
        let acquired = seat.acquire().await;
        #[cfg(test)]
        tail_refresh_fixture::seat_wait_ended();
        let Ok(_seat) = acquired else {
            return;
        };
        let Some((generation, read)) = next_step_read(&owner, key, &vectors) else {
            if let Some(generation) = vectors.upgrade() {
                generation.disk_ivf().finish_tail_refresh();
            }
            return;
        };
        let Some(operations) = owner.upgrade() else {
            return;
        };
        let disk = generation.disk_ivf();
        let Some(source) = disk.begin_tail_refresh() else {
            disk.finish_tail_refresh();
            return;
        };
        let cost = Arc::clone(&operations.vector_costs);
        let budget = Arc::clone(&operations.vector_budget);

        let worker = Arc::clone(&generation);
        let prepared = brain_blocking::spawn(move || {
            let bound = refresh_bound(&source, &worker, &cost, deadline);
            let prepared = prepare_tails(&source, &read, &budget, bound);
            (source, prepared)
        })
        .await;
        #[cfg(test)]
        tail_refresh_fixture::seat_holder_progressed();
        #[cfg(test)]
        tail_refresh_fixture::prepared().await;
        let (source, prepared) = prepared;
        match prepared {
            Ok(PreparedTails {
                tails,
                suffix,
                bound,
            }) => {
                // The last reference to a retired tail may free a batch of codes.
                let worker = Arc::clone(&generation);
                brain_blocking::spawn(move || {
                    worker
                        .disk_ivf()
                        .publish_tail_refresh(&source, tails, suffix, bound);
                })
                .await;
                #[cfg(test)]
                tail_refresh_fixture::seat_holder_progressed();
            }
            Err(error) => {
                tracing::warn!(space = %key.space().0, %error, "disk ivf tail refresh failed")
            }
        }
        let again = disk.finish_tail_refresh();
        #[cfg(test)]
        tail_refresh_fixture::completed();
        if !again {
            return;
        }
    }
}

/// Price the indexed work of a reference unfiltered recall with an empty
/// suffix. The remainder can pay for exact pending reads.
fn refresh_bound(
    pin: &PinnedIvf,
    vectors: &ResidentSpaceVectors,
    costs: &VectorAccessCosts,
    deadline: Duration,
) -> Option<BacklogBound> {
    let offer = IvfOffer::new(pin.clone(), 0);
    let stats = costs.access_stats(vectors, AnnState::Absent, deadline, Some(&offer));
    let page =
        NonZeroUsize::new(DEFAULT_RECALL_RESULTS as usize).expect("a recall page is nonempty");
    let access = VectorAccess::plan(pin.codes(), &stats, page);
    match access.path() {
        VectorPath::Ivf { .. } => costs.backlog_bound(&access),
        _ => None,
    }
}

#[derive(Debug, thiserror::Error)]
enum TailRefreshError {
    #[error(transparent)]
    Records(#[from] ResidentSpaceRecordsError),
    #[error(transparent)]
    Index(#[from] PendingIndexError),
    #[error(transparent)]
    Frames(#[from] SpaceVectorsError),
    #[error(transparent)]
    Tail(#[from] TailError<SnapshotPendingError>),
}

struct PreparedTails {
    tails: Option<DiskIvfTails>,
    suffix: u64,
    bound: Option<BacklogBound>,
}

fn prepare_tails(
    pin: &PinnedIvf,
    read: &SlotRead,
    budget: &VectorBudget,
    bound: Option<BacklogBound>,
) -> Result<PreparedTails, TailRefreshError> {
    let snapshot = read.records().pin_snapshot()?;
    let phase = snapshot.phase();
    let txn = phase.transaction();
    let count = PendingReader::open(txn)?.count(pin.sequence())?;
    let tails = if count == 0 || bound.is_some_and(|limit| limit.rows() != 0) {
        match pin.rebuild_tails(read.records(), &phase, read.keys(), budget, bound, count) {
            Ok(tails) => Some(tails),
            Err(TailRefreshError::Tail(
                TailError::WorkspaceUnavailable { .. } | TailError::OverBudget { .. },
            )) => None,
            Err(error) => return Err(error),
        }
    } else {
        None
    };
    let suffix = match &tails {
        Some(tails) => count.saturating_sub(tails.len() as u64),
        None => pin.backlog_rows(txn)?,
    };
    Ok(PreparedTails {
        tails,
        suffix,
        bound,
    })
}

#[cfg(test)]
pub mod tail_refresh_fixture {
    use std::cell::RefCell;
    use std::time::{Duration, Instant};

    thread_local! {
        static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    pub struct Observation {
        pub prepared: flume::Receiver<()>,
        pub resume: flume::Sender<()>,
        pub completed: flume::Receiver<()>,
    }

    struct Hook {
        scheduled: usize,
        coalescing_until: Option<Instant>,
        seat_queued: usize,
        seat_queued_since: Option<Instant>,
        seat_wait_ended_at: Option<Instant>,
        seat_holder_progress_at: Option<Instant>,
        prepared: flume::Sender<()>,
        resume: flume::Receiver<()>,
        completed: flume::Sender<()>,
    }

    pub fn observe() -> Observation {
        let (prepared, rebuilding) = flume::bounded(1);
        let (resume, wait) = flume::bounded(1);
        let (completed, completions) = flume::unbounded();
        HOOK.with_borrow_mut(|hook| {
            *hook = Some(Hook {
                scheduled: 0,
                coalescing_until: None,
                seat_queued: 0,
                seat_queued_since: None,
                seat_wait_ended_at: None,
                seat_holder_progress_at: None,
                prepared,
                resume: wait,
                completed,
            })
        });
        Observation {
            prepared: rebuilding,
            resume,
            completed: completions,
        }
    }

    pub fn scheduled() {
        HOOK.with_borrow_mut(|hook| {
            if let Some(hook) = hook {
                hook.scheduled += 1;
            }
        });
    }

    pub fn scheduled_count() -> usize {
        HOOK.with_borrow(|hook| hook.as_ref().unwrap().scheduled)
    }

    /// A refresh step sleeps through its coalescing window before it
    /// prepares; the window is sized from the lane's measured service time.
    pub fn coalescing(window: Duration) {
        HOOK.with_borrow_mut(|hook| {
            if let Some(hook) = hook {
                let until = Instant::now() + window;
                hook.coalescing_until =
                    Some(hook.coalescing_until.map_or(until, |at| at.max(until)));
            }
        });
    }

    /// The latest instant a started refresh step committed to sleep until.
    pub fn coalescing_until() -> Option<Instant> {
        HOOK.with_borrow(|hook| hook.as_ref().and_then(|hook| hook.coalescing_until))
    }

    /// A refresh step queues for the shard's build seat after its coalescing
    /// window; another step or a build may hold the seat meanwhile.
    pub fn seat_queued() {
        HOOK.with_borrow_mut(|hook| {
            if let Some(hook) = hook {
                hook.seat_queued += 1;
                hook.seat_queued_since.get_or_insert_with(Instant::now);
            }
        });
    }

    /// A queued refresh step's wait for the build seat ended, acquired or
    /// refused.
    pub fn seat_wait_ended() {
        HOOK.with_borrow_mut(|hook| {
            if let Some(hook) = hook {
                hook.seat_queued = hook.seat_queued.saturating_sub(1);
                if hook.seat_queued == 0 {
                    hook.seat_queued_since = None;
                }
                hook.seat_wait_ended_at = Some(Instant::now());
            }
        });
    }

    /// Since when a refresh step has been queued for the build seat, while
    /// one is.
    pub fn seat_queued_since() -> Option<Instant> {
        HOOK.with_borrow(|hook| hook.as_ref().and_then(|hook| hook.seat_queued_since))
    }

    /// The latest instant a refresh step's wait for the build seat ended.
    pub fn seat_wait_ended_at() -> Option<Instant> {
        HOOK.with_borrow(|hook| hook.as_ref().and_then(|hook| hook.seat_wait_ended_at))
    }

    /// A holder of the shard's build seat finished a stage of its work: a
    /// build, a tail refresh step or an erasure prepared or published.
    pub fn seat_holder_progressed() {
        HOOK.with_borrow_mut(|hook| {
            if let Some(hook) = hook {
                hook.seat_holder_progress_at = Some(Instant::now());
            }
        });
    }

    /// The latest instant a holder of the build seat finished a stage.
    pub fn seat_holder_progress_at() -> Option<Instant> {
        HOOK.with_borrow(|hook| hook.as_ref().and_then(|hook| hook.seat_holder_progress_at))
    }

    pub async fn prepared() {
        let channels = HOOK.with_borrow(|hook| {
            hook.as_ref()
                .map(|hook| (hook.prepared.clone(), hook.resume.clone()))
        });
        if let Some((prepared, resume)) = channels {
            if prepared.send_async(()).await.is_ok() {
                let _ = resume.recv_async().await;
            }
        }
    }

    pub fn completed() {
        HOOK.with_borrow(|hook| {
            if let Some(hook) = hook {
                let _ = hook.completed.try_send(());
            }
        });
    }
}

fn resume_erasure(
    db: &MetadataDb,
    pin: &PublishedSpaceRecords,
    namespace: NamespaceId,
    keys: &dyn SubjectDataKeys,
) -> Result<(), BuildFailure> {
    let records = db.read_txn().map_err(redb::Error::from)?;
    let epoch = erasure_epoch(&records).map_err(BuildError::from)?;
    if GenerationSubjectErased::ivf_retired_epoch(&records)? >= epoch {
        return Ok(());
    }
    drop(records);
    let identity = pin.identity();
    let paths = pin
        .generation()
        .frame_paths()
        .map_err(brain_metadata::SpaceRecordsError::from)
        .map_err(ResidentSpaceRecordsError::from)?;
    if let Some(mut store) =
        VectorIndexStore::open_for_erasure(paths.clone(), identity, pin.file_identity())?
    {
        let ivf_keys = SpaceIvfKeys::new(keys, identity);
        let view = load_view(&store, &ivf_keys)?;
        reconcile_at_load(&store, db, |pointer, chunk| {
            recover_chunk(&view, &ivf_keys, pointer, chunk)
        })?;
        let budget =
            VectorBudget::new(brain_core::bounds::active().space_graph_cache_bytes_per_store);
        let records = db.read_txn().map_err(redb::Error::from)?;
        let scope = RowScope::new(namespace, identity.space());
        let staged = with_erasure_snapshot(&view, &paths, scope, &records, keys, |snapshot| {
            snapshot.stage_erasure_recentre(&view, &mut store, &ivf_keys, budget.as_ref())
        })?;
        if let Some(staged) = staged {
            let (manifest, membership, _reservation) = staged.into_parts();
            publish_with_membership(&mut store, manifest, db, &membership, epoch)?;
        }
        store.retire_history()?;
    } else {
        VectorIndexStore::discard(&paths)?;
    }
    let txn = db.write_txn().map_err(redb::Error::from)?;
    GenerationSubjectErased::record_ivf_retirement(&txn, epoch)?;
    txn.commit().map_err(redb::Error::from)?;
    Ok(())
}

enum ErasureIndex {
    Absent {
        paths: SpacePaths,
        epoch: u64,
    },
    Current {
        store: VectorIndexStore,
        view: DiskIvfView,
    },
    Repair {
        store: VectorIndexStore,
        view: DiskIvfView,
    },
    Replacement {
        paths: SpacePaths,
        prepared: Box<PreparedPublication>,
    },
}

fn with_erasure_snapshot<T>(
    view: &DiskIvfView,
    paths: &SpacePaths,
    scope: RowScope,
    txn: &redb::ReadTransaction,
    keys: &dyn SubjectDataKeys,
    stage: impl FnOnce(&mut SpaceVectorSnapshot<'_, '_, '_>) -> T,
) -> T {
    let bounds = SlotStoreBounds::for_machine(brain_core::bounds::active());
    // Re-centring reads alongside recall with a frame cache of its own.
    let mut handles = SegmentHandles::new(
        paths.clone(),
        view.identity().space(),
        bounds.segment_handles().get(),
        bounds.segment_index_bytes().get(),
    );
    let mut scan = handles.scan();
    let mut frames =
        GenerationFrameReader::new(&mut scan, txn, scope, FRAME_MAX_ROWS * ROW_PLAINTEXT_BYTES);
    let mut vectors = SpaceVectorSnapshot::new(
        view.identity(),
        scope.namespace(),
        txn,
        &mut frames,
        paths,
        keys,
    );
    stage(&mut vectors)
}

fn prepare_erasure_index(
    read: &SlotRead,
    budget: &VectorBudget,
) -> Result<ErasureIndex, BuildFailure> {
    let records = read.records();
    let paths = records.frame_paths()?;
    let pinned = records.pin_snapshot()?;
    let phase = pinned.phase();
    let epoch = erasure_epoch(phase.transaction()).map_err(BuildError::from)?;
    let Some(mut store) = VectorIndexStore::open_for_erasure(
        paths.clone(),
        records.identity(),
        records.records_file_identity(),
    )?
    else {
        return Ok(ErasureIndex::Absent { paths, epoch });
    };
    let keys = SpaceIvfKeys::new(read.keys(), records.identity());
    let view = load_view(&store, &keys)?;
    let applied = applied(phase.transaction()).map_err(BuildError::from)?;
    match applied.cmp(&view.sequence()) {
        std::cmp::Ordering::Greater => {
            return Err(BuildFailure::Publish(MemoryIvfError::AppliedAhead {
                applied,
                published: view.sequence(),
            }))
        }
        std::cmp::Ordering::Less => return Ok(ErasureIndex::Repair { store, view }),
        std::cmp::Ordering::Equal => {}
    }
    let staged = with_erasure_snapshot(
        &view,
        &paths,
        phase.scope(),
        phase.transaction(),
        read.keys(),
        |snapshot| snapshot.stage_erasure_recentre(&view, &mut store, &keys, budget),
    )?;
    let Some(staged) = staged else {
        return Ok(ErasureIndex::Current { store, view });
    };
    let (manifest, commit, reservation) = staged.into_parts();
    Ok(ErasureIndex::Replacement {
        paths,
        prepared: Box::new(PreparedPublication::Recentre {
            store,
            manifest,
            commit,
            epoch,
            reservation: Box::new(reservation),
        }),
    })
}

enum PreparedIndex {
    Current(Box<DiskIvfView>),
    NeedsLane(Box<PreparedPublication>),
}

enum PreparedPublication {
    Base {
        store: VectorIndexStore,
        base: BuiltBase,
        epoch: u64,
    },
    Recentre {
        store: VectorIndexStore,
        manifest: Manifest,
        commit: PlacementCommit,
        epoch: u64,
        reservation: Box<dyn Send>,
    },
    Recover {
        store: VectorIndexStore,
        view: DiskIvfView,
    },
}

type PublishedView = Result<(DiskIvfView, Option<BaseSummary>), BuildFailure>;

enum PublicationAction {
    View {
        prepared: Box<PreparedPublication>,
        reply: LaneReply<PublishedView>,
    },
    Retirement {
        epoch: u64,
        reply: LaneReply<Result<(), BuildFailure>>,
    },
}

pub struct DiskIvfPublication {
    generation: Weak<ResidentSpaceVectors>,
    action: PublicationAction,
    span: tracing::Span,
}

/// Publish `prepared` as a job on the lane of `key`, admitted as `class`:
/// a base build is background work, the replacement an erasure publishes is
/// foreground work of the erasure's caller.
async fn publish_on_lane(
    owner: &Arc<SpaceOperations>,
    key: SlotKey,
    generation: Weak<ResidentSpaceVectors>,
    prepared: Box<PreparedPublication>,
    class: JobClass,
) -> PublishedView {
    let (reply, answer) = LaneReply::channel();
    let step = DiskIvfPublication {
        generation,
        action: PublicationAction::View { prepared, reply },
        span: tracing::Span::current(),
    };
    owner
        .enqueue(key, LaneJob::DiskIvf(step), class, None)
        .await
        .map_err(OpError::from)?
        .answer(answer)
        .await
        .map_err(|_| BuildFailure::Withdrawn)?
        .map_err(BuildFailure::from)?
}

#[cfg(test)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PublicationPoint {
    Prepared,
    Publishing,
    Retiring,
    RetirementSynced,
}

#[cfg(test)]
pub struct PublicationHook {
    point: PublicationPoint,
    reached: flume::Sender<()>,
    resume: flume::Receiver<()>,
}

#[cfg(test)]
impl PublicationHook {
    pub fn new(
        point: PublicationPoint,
        reached: flume::Sender<()>,
        resume: flume::Receiver<()>,
    ) -> Self {
        Self {
            point,
            reached,
            resume,
        }
    }

    async fn pause(&self, point: PublicationPoint) {
        if self.point == point {
            self.reached.send_async(()).await.unwrap();
            self.resume.recv_async().await.unwrap();
        }
    }
}

impl DiskIvfPublication {
    pub async fn run(self, owner: Arc<SpaceOperations>, slot: Arc<Slot<LaneJob>>) {
        let Self {
            generation,
            action,
            span,
        } = self;
        match action {
            PublicationAction::View { prepared, reply } => {
                let result = publish_prepared(&owner, &slot, generation, *prepared)
                    .instrument(span)
                    .await;
                reply.send(Ok(result));
            }
            PublicationAction::Retirement { epoch, reply } => {
                let result = record_retirement(&slot, generation, epoch)
                    .instrument(span)
                    .await;
                reply.send(Ok(result));
            }
        }
    }

    pub fn refuse(self, error: OpError) {
        match self.action {
            PublicationAction::View { reply, .. } => reply.send(Err(error)),
            PublicationAction::Retirement { reply, .. } => reply.send(Err(error)),
        }
    }
}

async fn record_retirement(
    slot: &Slot<LaneJob>,
    generation: Weak<ResidentSpaceVectors>,
    epoch: u64,
) -> Result<(), BuildFailure> {
    let published = slot
        .published()
        .filter(|published| std::ptr::eq(generation.as_ptr(), Arc::as_ptr(published.vectors())))
        .ok_or(BuildFailure::Withdrawn)?;
    let writer = published.records().try_write(published.identity())?;
    brain_blocking::spawn(move || {
        writer.resident().commit_with_records(
            published.placement(),
            BuildFailure::from,
            |_, txn| {
                GenerationSubjectErased::record_ivf_retirement(&txn, epoch)?;
                txn.commit().map_err(redb::Error::from)?;
                Ok(())
            },
        )
    })
    .await
}

async fn publish_prepared(
    _owner: &SpaceOperations,
    slot: &Slot<LaneJob>,
    generation: Weak<ResidentSpaceVectors>,
    prepared: PreparedPublication,
) -> PublishedView {
    let published = slot
        .published()
        .filter(|published| std::ptr::eq(generation.as_ptr(), Arc::as_ptr(published.vectors())))
        .ok_or(BuildFailure::Withdrawn)?;
    let writer = published.records().try_write(published.identity())?;
    #[cfg(test)]
    if let Some(hook) = &_owner.disk_ivf_publication_hook {
        hook.pause(PublicationPoint::Publishing).await;
    }
    let span = tracing::Span::current();
    brain_blocking::spawn(move || {
        span.in_scope(|| {
            let keys = SpaceIvfKeys::new(published.keys().as_ref(), writer.identity());
            match prepared {
                PreparedPublication::Base {
                    mut store,
                    base,
                    epoch,
                } => {
                    let (manifest, commit, summary, workspace) = base.into_parts();
                    writer.publish_disk_ivf(&mut store, manifest, &commit, epoch)?;
                    drop((writer, commit, workspace));
                    Ok((load_view(&store, &keys)?, Some(summary)))
                }
                PreparedPublication::Recentre {
                    mut store,
                    manifest,
                    commit,
                    epoch,
                    reservation,
                } => {
                    writer.publish_disk_ivf(&mut store, manifest, &commit, epoch)?;
                    drop((writer, commit, reservation));
                    Ok((load_view(&store, &keys)?, None))
                }
                PreparedPublication::Recover { store, view } => {
                    if let Err(error) = writer.reconcile_disk_ivf(&store, |pointer, chunk| {
                        recover_chunk(&view, &keys, pointer, chunk)
                    }) {
                        let error = BuildFailure::from(error);
                        if error.requires_rebuild() {
                            let paths = store.paths().clone();
                            drop(store);
                            VectorIndexStore::discard(&paths)?;
                        }
                        return Err(error);
                    }
                    Ok((view, None))
                }
            }
        })
    })
    .await
}

fn prepare_index(
    read: &SlotRead,
    budget: &VectorBudget,
    calibration: IvfCalibration,
) -> Result<PreparedIndex, BuildFailure> {
    let records = read.records();
    let keys = SpaceIvfKeys::new(read.keys(), records.identity());
    let paths = records.frame_paths()?;
    if keys.state(KeyDomain::Space) != SubjectKeyState::Live {
        return Err(BuildFailure::NoSpaceKey);
    }
    if paths.memory_ivf().try_exists()? {
        match load_existing(records, &paths, &keys) {
            Ok(Some(index)) => return Ok(index),
            Ok(None) => {}
            Err(error) if error.requires_rebuild() => {
                VectorIndexStore::discard(&paths)?;
                tracing::warn!(error = %error, "discarded damaged disk IVF index");
            }
            Err(error) => return Err(error),
        }
    }

    let (store, base, epoch) = prepare_base(read, paths, &keys, budget, calibration)?;
    Ok(PreparedIndex::NeedsLane(Box::new(
        PreparedPublication::Base { store, base, epoch },
    )))
}

impl BuildFailure {
    fn requires_rebuild(&self) -> bool {
        match self {
            Self::Store(error) | Self::Recovery(MemoryIvfError::VectorIndex(error)) => {
                error.requires_rebuild()
            }
            Self::Recovery(
                MemoryIvfError::OpenChunk { .. } | MemoryIvfError::AppliedAhead { .. },
            )
            | Self::View(_) => true,
            _ => false,
        }
    }
}

fn binding(records: &ResidentSpaceRead, model: [u8; 16]) -> IndexBinding {
    IndexBinding::new(records.identity(), records.records_file_identity(), model)
}

/// Validate the stored model binding from records without reading frames or
/// taking a training reservation.
fn load_existing(
    records: &ResidentSpaceRead,
    paths: &SpacePaths,
    keys: &SpaceIvfKeys<'_>,
) -> Result<Option<PreparedIndex>, BuildFailure> {
    let (model, applied_seq) = records.with_scoped_snapshot(BuildFailure::from, |txn, scope| {
        let mut model = None;
        let placements = PlacementReader::open(txn, scope).map_err(BuildError::from)?;
        placements.visit_rows::<BuildError>(|row| {
            let domain = row.subject().map_or(KeyDomain::Space, KeyDomain::Subject);
            if row.is_active()
                && keys.state(domain) != SubjectKeyState::Erased
                && *model.get_or_insert(row.embedding_model_fp) != row.embedding_model_fp
            {
                return Err(BuildError::MixedModels);
            }
            Ok(())
        })?;
        Ok::<_, BuildFailure>((model, applied(txn).map_err(BuildError::from)?))
    })?;
    let Some(model) = model else {
        return Ok(None);
    };
    let store = VectorIndexStore::open(paths.clone(), binding(records, model))?;
    if store.chain().is_none() {
        return Ok(None);
    }
    let view = load_view(&store, keys)?;
    let prepared = match applied_seq.cmp(&view.sequence()) {
        std::cmp::Ordering::Equal => PreparedIndex::Current(Box::new(view)),
        std::cmp::Ordering::Less => {
            PreparedIndex::NeedsLane(Box::new(PreparedPublication::Recover { store, view }))
        }
        std::cmp::Ordering::Greater => {
            return Err(BuildFailure::Recovery(MemoryIvfError::AppliedAhead {
                applied: applied_seq,
                published: view.sequence(),
            }))
        }
    };
    Ok(Some(prepared))
}

fn load_view(
    store: &VectorIndexStore,
    keys: &SpaceIvfKeys<'_>,
) -> Result<DiskIvfView, BuildFailure> {
    let reads = store
        .chain()
        .into_iter()
        .flat_map(|chain| chain.manifests())
        .map(|manifest| (manifest.sequence(), manifest.as_bytes().to_vec()))
        .collect();
    Ok(DiskIvfView::load(reads, store.binding(), keys)?)
}

#[derive(Debug, thiserror::Error)]
enum RecoveryChunkError {
    #[error("chunk has no directory entry")]
    MissingEntry,
    #[error("chunk key state is unknown")]
    UnknownKey,
    #[error("chunk seal refused: {0}")]
    Seal(#[from] ChunkOpenRefused),
    #[error("chunk layout refused: {0}")]
    Layout(#[from] ChunkError),
    #[error("chunk holds {found} rows, its directory names {expected}")]
    RowCount { expected: u32, found: usize },
}

fn recover_chunk(
    view: &DiskIvfView,
    keys: &SpaceIvfKeys<'_>,
    pointer: ChunkPointer,
    chunk: SealedChunk<'_>,
) -> Result<Vec<(MemoryId, u32)>, RecoveryChunkError> {
    let entry = view
        .chunk(pointer)
        .ok_or(RecoveryChunkError::MissingEntry)?;
    match keys.state(entry.domain()) {
        SubjectKeyState::Erased => return Ok(Vec::new()),
        SubjectKeyState::Unknown => return Err(RecoveryChunkError::UnknownKey),
        SubjectKeyState::Live => {}
    }
    let decoded = DecodedChunk::from_plaintext(keys.open(entry.domain(), pointer, chunk)?)?;
    if decoded.rows() != entry.codes() as usize {
        return Err(RecoveryChunkError::RowCount {
            expected: entry.codes(),
            found: decoded.rows(),
        });
    }
    let chunk = &decoded;
    let rows = |list, range: std::ops::Range<usize>| {
        range.map(move |row| (MemoryId::from_be_bytes(*chunk.key(row)), list))
    };
    Ok(match entry.level() {
        ChunkLevel::L1 { list } => rows(*list, 0..decoded.rows()).collect(),
        ChunkLevel::L0(ranges) => ranges
            .iter()
            .flat_map(|range| {
                let start = range.first_code as usize;
                rows(range.list, start..start + range.codes as usize)
            })
            .collect(),
    })
}

/// Write a base's chunks from one pinned records snapshot.
fn prepare_base(
    read: &SlotRead,
    paths: SpacePaths,
    keys: &SpaceIvfKeys<'_>,
    budget: &VectorBudget,
    calibration: IvfCalibration,
) -> Result<(VectorIndexStore, BuiltBase, u64), BuildFailure> {
    let records = read.records();
    let pinned = records.pin_snapshot()?;
    let phase = pinned.phase();
    let epoch = erasure_epoch(phase.transaction()).map_err(BuildError::from)?;
    let rows =
        with_vector_snapshot_on::<_, BuildError>(records, &phase, read.keys(), |snapshot| {
            BaseRows::read(snapshot, budget, calibration)
        })?;
    let mut store = VectorIndexStore::open(paths, binding(records, rows.model_fingerprint()))?;
    let sequence = applied(phase.transaction())
        .map_err(BuildError::from)?
        .max(store.chain().map_or(0, |chain| chain.sequence()))
        .checked_add(1)
        .ok_or(VectorIndexError::SequenceExhausted)?;
    store.number_base_segment(sequence);
    let trained = rows.train()?;
    let base =
        with_vector_snapshot_on::<_, BuildError>(records, &phase, read.keys(), |snapshot| {
            build_base(trained, snapshot, &mut store, keys, sequence, calibration)
        })?;
    Ok((store, base, epoch))
}
