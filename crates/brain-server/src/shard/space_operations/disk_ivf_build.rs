//! The background base build and view load of a resident generation's disk
//! IVF index.
//!
//! A recall whose plan asked for the disk tier starts at most one build per
//! generation (`DiskIvf::begin_build` admits one caller). On the blocking
//! pool the build opens the generation's vector index store, writes and
//! publishes a base manifest with its placements when the store holds none,
//! then loads the published view under the shard's vector budget. A build
//! that fails leaves the index absent, so a later plan asks again.

#![cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "recall starts the build when its plan asks for the disk tier"
    )
)]

use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use brain_metadata::memory_ivf::MemoryIvfError;
use brain_planner::executor::{
    build_base, with_vector_snapshot, BaseRows, BaseSummary, BuildError, DiskIvfState, DiskIvfView,
    IvfCalibration, ResidentSpaceRecordsError, ResidentSpaceVectors, SpaceIvfKeys, VectorBudget,
};
use brain_storage::vector_index::{IndexBinding, VectorIndexError, VectorIndexStore};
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
    #[error("cannot read a published manifest: {0}")]
    ManifestRead(#[from] std::io::Error),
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
                    calibrated_depth = built
                        .and_then(|summary| summary.calibrated_depth())
                        .map_or(0, |depth| depth.get()),
                    build_ms,
                    "disk ivf index loaded"
                );
            }
            Self::Offered { .. } | Self::Withdrawn => {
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
        if !vectors.disk_ivf().begin_build() {
            return;
        }
        let span = tracing::debug_span!(
            "space.disk_ivf_build",
            namespace_id = key.namespace().raw(),
            space_id = %key.space().0,
        );
        glommio::spawn_local(
            build_disk_ivf(
                Arc::downgrade(self),
                key,
                Arc::downgrade(vectors),
                Arc::clone(&self.vector_budget),
                calibration,
            )
            .instrument(span),
        )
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

/// Build and publish the base when the store holds none, then load the
/// published view. A failure before publication abandons the build; one
/// after it drops the published state, so the next plan starts again.
fn build_and_load(
    vectors: &ResidentSpaceVectors,
    read: &SlotRead,
    budget: &VectorBudget,
    calibration: IvfCalibration,
) -> BuildOutcome {
    let disk = vectors.disk_ivf();
    let records = read.records();
    let keys = SpaceIvfKeys::new(read.keys(), records.identity());
    let (store, binding, built) = match publish_base(read, &keys, calibration) {
        Ok(published) => published,
        Err(error) => {
            disk.build_abandoned();
            return BuildOutcome::Failed(error);
        }
    };
    let Some(chain) = store.chain() else {
        disk.build_abandoned();
        return BuildOutcome::Withdrawn;
    };
    disk.published(chain.sequence());
    let Some(ticket) = disk.begin_load() else {
        return BuildOutcome::Withdrawn;
    };
    let reads = match store
        .load_plan()
        .into_iter()
        .map(|manifest| Ok((manifest.sequence(), std::fs::read(manifest.path())?)))
        .collect::<std::io::Result<Vec<_>>>()
    {
        Ok(reads) => reads,
        Err(error) => {
            drop(ticket);
            disk.invalidate();
            return BuildOutcome::Failed(error.into());
        }
    };
    let view = DiskIvfView::load(reads, &binding, &keys);
    BuildOutcome::Offered {
        state: disk.finish_load(ticket, view, budget),
        built,
    }
}

/// Open the generation's vector index store and publish its base manifest
/// when it holds none.
fn publish_base(
    read: &SlotRead,
    keys: &SpaceIvfKeys<'_>,
    calibration: IvfCalibration,
) -> Result<(VectorIndexStore, IndexBinding, Option<BaseSummary>), BuildFailure> {
    let records = read.records();
    let rows = with_vector_snapshot::<_, BuildError>(records, read.keys(), |snapshot| {
        BaseRows::read(snapshot)
    })?;
    let binding = IndexBinding::new(
        records.identity(),
        records.records_file_identity(),
        rows.model_fingerprint(),
    );
    let mut store = VectorIndexStore::open(records.frame_paths()?, binding)?;
    if store.chain().is_some() {
        return Ok((store, binding, None));
    }
    // The first manifest of an index is its first base.
    let sequence = 1;
    let (manifest, commit, summary) =
        build_base(rows, &mut store, keys, sequence, calibration)?.into_parts();
    records.publish_disk_ivf(&mut store, manifest, &commit)?;
    Ok((store, binding, Some(summary)))
}
