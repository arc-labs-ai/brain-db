//! The background base build and view load of a resident generation's disk
//! IVF index.
//!
//! The shard build seat opens the index and prepares a base on the blocking
//! pool when one is needed. The generation's write lane publishes or repairs
//! membership before the view is offered under the shard's vector budget.

use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use brain_core::MemoryId;
use brain_index::ivf::chunk::{ChunkError, DecodedChunk};
use brain_metadata::memory_ivf::MemoryIvfError;
use brain_metadata::tables::memory_ivf_list::{applied, erasure_epoch};
use brain_metadata::tables::vector_pointer::PlacementReader;
use brain_metadata::SubjectKeyState;
use brain_ops::OpError;
use brain_planner::executor::{
    build_base, with_vector_snapshot_on, BaseRows, BaseSummary, BuildError, BuiltBase, ChunkKeys,
    ChunkLevel, ChunkOpenRefused, DiskIvfState, DiskIvfView, IvfCalibration, KeyDomain,
    ResidentSpaceRead, ResidentSpaceRecordsError, ResidentSpaceVectors, SpaceIvfKeys, VectorBudget,
    ViewLoadError,
};
use brain_storage::layout::SpacePaths;
use brain_storage::vector_index::{
    ChunkPointer, IndexBinding, SealedChunk, VectorIndexError, VectorIndexStore,
};
use tracing::Instrument;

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
    if let (Some(hook), Ok(PreparedIndex::NeedsLane(_))) =
        (&owner.disk_ivf_publication_hook, &prepared)
    {
        hook.pause(PublicationPoint::Prepared).await;
    }
    let offered = match prepared {
        Ok(PreparedIndex::Current(view)) => Ok((*view, None)),
        Ok(PreparedIndex::NeedsLane(prepared)) => {
            publish_on_lane(&owner, key, vectors.clone(), prepared).await
        }
        Err(error) => Err(error),
    };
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
    BuildOutcome::Offered {
        state: disk.finish_load(ticket, Ok(view), budget.as_ref()),
        built,
    }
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
    Recover {
        store: VectorIndexStore,
        view: DiskIvfView,
    },
}

type PublishedView = Result<(DiskIvfView, Option<BaseSummary>), BuildFailure>;

pub struct DiskIvfPublication {
    generation: Weak<ResidentSpaceVectors>,
    prepared: Box<PreparedPublication>,
    reply: LaneReply<PublishedView>,
    span: tracing::Span,
}

async fn publish_on_lane(
    owner: &Arc<SpaceOperations>,
    key: SlotKey,
    generation: Weak<ResidentSpaceVectors>,
    prepared: Box<PreparedPublication>,
) -> PublishedView {
    let (reply, answer) = LaneReply::channel();
    let step = DiskIvfPublication {
        generation,
        prepared,
        reply,
        span: tracing::Span::current(),
    };
    owner
        .enqueue(key, LaneJob::DiskIvf(step), JobClass::Background, None)
        .await?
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
            prepared,
            reply,
            span,
        } = self;
        let result = publish_prepared(&owner, &slot, generation, *prepared)
            .instrument(span)
            .await;
        reply.send(Ok(result));
    }

    pub fn refuse(self, error: OpError) {
        self.reply.send(Err(error));
    }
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
