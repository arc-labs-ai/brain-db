//! The background base build and view load of a resident generation's disk
//! IVF index.
//!
//! A recall whose plan asked for the disk tier can take its shard’s build seat.
//! On the blocking
//! pool the build opens the generation's vector index store, writes and
//! publishes a base manifest with its placements when the store holds none,
//! then loads the published view under the shard's vector budget. A build
//! that fails leaves the index absent, so a later plan asks again.

use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use brain_core::MemoryId;
use brain_index::ivf::chunk::{ChunkError, DecodedChunk};
use brain_metadata::memory_ivf::MemoryIvfError;
use brain_metadata::tables::memory_ivf_list::applied;
use brain_metadata::tables::vector_pointer::PlacementReader;
use brain_metadata::SubjectKeyState;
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
use super::registry::SlotKey;
use super::{SlotRead, SpaceOperations};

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
            Self::Offered { .. } | Self::Withdrawn | Self::BudgetUnavailable => {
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
    let outcome = match next_step_read(&owner, key, &vectors) {
        Some((generation, read)) => {
            let span = tracing::Span::current();
            brain_blocking::spawn(move || {
                span.in_scope(|| build_and_load(&generation, &read, &budget, calibration))
            })
            .await
        }
        None => {
            if let Some(generation) = vectors.upgrade() {
                generation.disk_ivf().build_abandoned();
            }
            BuildOutcome::Withdrawn
        }
    };
    outcome.log(started.elapsed());
}

/// Offer a view only after its records membership is current.
fn build_and_load(
    vectors: &ResidentSpaceVectors,
    read: &SlotRead,
    budget: &VectorBudget,
    calibration: IvfCalibration,
) -> BuildOutcome {
    let disk = vectors.disk_ivf();
    let (view, built) = match load_or_build(read, budget, calibration) {
        Ok(ready) => ready,
        Err(BuildFailure::Build(BuildError::OverBudget)) => {
            disk.build_abandoned();
            return BuildOutcome::BudgetUnavailable;
        }
        Err(error) => {
            disk.build_abandoned();
            return BuildOutcome::Failed(error);
        }
    };
    disk.published(view.sequence());
    let Some(ticket) = disk.begin_load() else {
        return BuildOutcome::Withdrawn;
    };
    BuildOutcome::Offered {
        state: disk.finish_load(ticket, Ok(view), budget),
        built,
    }
}

fn load_or_build(
    read: &SlotRead,
    budget: &VectorBudget,
    calibration: IvfCalibration,
) -> Result<(DiskIvfView, Option<BaseSummary>), BuildFailure> {
    let records = read.records();
    let keys = SpaceIvfKeys::new(read.keys(), records.identity());
    let paths = records.frame_paths()?;
    if keys.state(KeyDomain::Space) != SubjectKeyState::Live {
        return Err(BuildFailure::NoSpaceKey);
    }
    if paths.memory_ivf().try_exists()? {
        match load_existing(records, &paths, &keys) {
            Ok(Some(view)) => return Ok((view, None)),
            Ok(None) => {}
            Err(error) if error.requires_rebuild() => {
                VectorIndexStore::discard(&paths)?;
                tracing::warn!(error = %error, "discarded damaged disk IVF index");
            }
            Err(error) => return Err(error),
        }
    }

    let (mut store, base) = prepare_base(read, paths, &keys, budget, calibration)?;
    let (manifest, commit, summary, workspace) = base.into_parts();
    records.publish_disk_ivf(&mut store, manifest, &commit)?;
    drop((commit, workspace));
    Ok((load_view(&store, &keys)?, Some(summary)))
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
) -> Result<Option<DiskIvfView>, BuildFailure> {
    let model = records.with_scoped_snapshot(BuildFailure::from, |txn, scope| {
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
        Ok::<_, BuildFailure>(model)
    })?;
    let Some(model) = model else {
        return Ok(None);
    };
    let store = VectorIndexStore::open(paths.clone(), binding(records, model))?;
    if store.chain().is_none() {
        return Ok(None);
    }
    let view = load_view(&store, keys)?;
    records.reconcile_disk_ivf(&store, |pointer, chunk| {
        recover_chunk(&view, keys, pointer, chunk)
    })?;
    Ok(Some(view))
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
) -> Result<(VectorIndexStore, BuiltBase), BuildFailure> {
    let records = read.records();
    let pinned = records.pin_snapshot()?;
    let phase = pinned.phase();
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
    Ok((store, base))
}
