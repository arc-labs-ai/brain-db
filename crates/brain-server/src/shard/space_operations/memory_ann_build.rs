//! The background build of a resident generation's memory ANN index.
//!
//! A recall whose plan asked for the index starts at most one build per
//! generation (`MemoryAnn::begin_build` admits one caller, and refuses an index
//! whose rows cannot fit the shard's budget before any build work). The build reads
//! the generation's memory rows in steps, each step on the blocking pool
//! under its own reader and vector snapshot, so the shard executor only
//! awaits it. A step codes and links its rows on the shard's share of the
//! machine's cores (the lanes its blocking pool keeps however idle it is), the
//! step's own lane among them. Between steps the build holds no reader: the space may be
//! evicted, and the build ends when its generation is no longer the one the
//! slot publishes.

use std::num::NonZeroUsize;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use brain_planner::executor::{
    with_vector_snapshot, AnnBuildStart, AnnBuildStep, AnnStepRead, ResidentSpaceVectors,
    SpaceVectorsError,
};
use tracing::Instrument;

use super::registry::SlotKey;
use super::{SlotRead, SpaceOperations};

/// How one build ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BuildOutcome {
    /// Every stored row was visited; recalls may probe the index.
    Ready,
    /// The shard's index budget refused a node; the index was dropped and
    /// recalls of this generation scan within their deadline share.
    OverBudget,
    /// The generation left residency, was replaced, or its index was
    /// invalidated while the build ran.
    Withdrawn,
    /// A row or frame could not be read; the index was dropped and a later
    /// recall asks for a new one.
    Failed,
}

impl BuildOutcome {
    fn name(self) -> &'static str {
        match self {
            Self::Ready => "ready",
            Self::OverBudget => "over_budget",
            Self::Withdrawn => "withdrawn",
            Self::Failed => "failed",
        }
    }
}

/// What one build did, logged once when it ends.
struct BuildSummary {
    outcome: BuildOutcome,
    steps: u64,
    nodes: u64,
    index_bytes: u64,
    elapsed: Duration,
    error: Option<String>,
}

impl BuildSummary {
    /// A ready or over-budget index changes how the generation's recalls
    /// run, so an operator sees it; a withdrawn build changes nothing; a
    /// read failure is a fault.
    fn log(&self) {
        let build_ms = u64::try_from(self.elapsed.as_millis()).unwrap_or(u64::MAX);
        match self.outcome {
            BuildOutcome::Ready | BuildOutcome::OverBudget => tracing::info!(
                outcome = self.outcome.name(),
                steps = self.steps,
                nodes = self.nodes,
                index_bytes = self.index_bytes,
                build_ms,
                "memory ann index built"
            ),
            BuildOutcome::Withdrawn => tracing::debug!(
                outcome = self.outcome.name(),
                steps = self.steps,
                build_ms,
                "memory ann index build ended"
            ),
            BuildOutcome::Failed => tracing::warn!(
                outcome = self.outcome.name(),
                steps = self.steps,
                build_ms,
                error = self.error.as_deref().unwrap_or_default(),
                "memory ann index build failed"
            ),
        }
    }
}

impl SpaceOperations {
    /// Start the memory ANN build of `vectors`' generation in the background
    /// when its index was asked for, fits the shard's budget, and no build of
    /// it runs yet. A refused index changes how the generation's recalls run,
    /// so its refusal is logged once, when it is decided.
    pub fn start_memory_ann_build(
        self: &Arc<Self>,
        key: SlotKey,
        vectors: &Arc<ResidentSpaceVectors>,
    ) {
        let span = tracing::debug_span!(
            "space.memory_ann_build",
            namespace_id = key.namespace().raw(),
            space_id = %key.space().0,
        );
        match vectors.memory_ann().begin_build(&self.vector_budget) {
            AnnBuildStart::Started => {}
            AnnBuildStart::Refused(refusal) => {
                span.in_scope(|| {
                    tracing::info!(
                        outcome = "refused",
                        rows = refusal.rows(),
                        bytes_per_node = refusal.bytes_per_node(),
                        needed_bytes = refusal.needed(),
                        available_bytes = refusal.available(),
                        "memory ann index refused"
                    );
                });
                return;
            }
            AnnBuildStart::NotWanted => return,
        }
        glommio::spawn_local(
            build_memory_ann(
                Arc::downgrade(self),
                key,
                Arc::downgrade(vectors),
                self.ann_build_workers,
            )
            .instrument(span),
        )
        .detach();
    }
}

/// Run the started build of `vectors`' generation to its end, one step at a
/// time. A build that stops before its index is ready or refused drops the
/// index, so its bytes return to the budget and a later plan asks again.
async fn build_memory_ann(
    owner: Weak<SpaceOperations>,
    key: SlotKey,
    vectors: Weak<ResidentSpaceVectors>,
    workers: NonZeroUsize,
) {
    let started = Instant::now();
    let mut summary = BuildSummary {
        outcome: BuildOutcome::Withdrawn,
        steps: 0,
        nodes: 0,
        index_bytes: 0,
        elapsed: Duration::ZERO,
        error: None,
    };
    loop {
        let Some((generation, read)) = next_step_read(&owner, key, &vectors) else {
            if let Some(generation) = vectors.upgrade() {
                generation.memory_ann().invalidate();
            }
            break;
        };
        let span = tracing::Span::current();
        let (step, nodes, bytes) = brain_blocking::spawn(move || {
            span.in_scope(|| {
                let ann = generation.memory_ann();
                // The rows are read under the generation's frame reader; the graph grows after
                // it is released, so recalls of the generation never wait on inserts.
                let step = with_vector_snapshot::<_, SpaceVectorsError>(
                    read.records(),
                    read.keys(),
                    |snapshot| ann.read_step(snapshot),
                )
                .map(|read| match read {
                    AnnStepRead::Rows(rows) => ann.absorb(rows, workers),
                    AnnStepRead::Finished(step) => step,
                });
                if step.is_err() {
                    ann.invalidate();
                }
                let nodes = ann.pin().graph().map_or(0, |graph| graph.nodes());
                (step, nodes, ann.bytes())
            })
        })
        .await;
        summary.steps += 1;
        summary.nodes = nodes;
        summary.index_bytes = bytes;
        match step {
            Ok(AnnBuildStep::Building { .. }) => {}
            Ok(AnnBuildStep::Ready) => {
                summary.outcome = BuildOutcome::Ready;
                break;
            }
            Ok(AnnBuildStep::OverBudget) => {
                summary.outcome = BuildOutcome::OverBudget;
                break;
            }
            Ok(AnnBuildStep::Idle) => break,
            Err(error) => {
                summary.outcome = BuildOutcome::Failed;
                summary.error = Some(error.to_string());
                break;
            }
        }
        glommio::yield_if_needed().await;
    }
    summary.elapsed = started.elapsed();
    summary.log();
}

/// A reader of `vectors`' generation for one step, while the shard runs and
/// its slot still publishes that generation; the step holds the reader, and
/// the build holds nothing between steps.
pub fn next_step_read(
    owner: &Weak<SpaceOperations>,
    key: SlotKey,
    vectors: &Weak<ResidentSpaceVectors>,
) -> Option<(Arc<ResidentSpaceVectors>, SlotRead)> {
    let published = owner.upgrade()?.registry.resident(key)?;
    if !std::ptr::eq(vectors.as_ptr(), Arc::as_ptr(published.vectors())) {
        return None;
    }
    let read = published.read().ok()?;
    Some((Arc::clone(published.vectors()), read))
}
