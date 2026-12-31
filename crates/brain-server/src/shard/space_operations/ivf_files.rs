//! A recall's disk IVF lane on the shard: the files it reads and the blocking
//! steps around those reads.
//!
//! A recall pins the generation's loaded disk view, opens its records snapshot
//! and plans on that snapshot. When the plan probes the disk index, blocking
//! CPU steps alternate with I/O rounds the shard awaits: the probed chunks,
//! then the rerank rows beside the snapshot's admission re-read, then the rest
//! of the recall on the same snapshot with the lane's candidates. Every chunk
//! and row byte comes from batched page reads, one batch per segment file and
//! round; nothing on this path reads a chunk or row on the blocking pool.
//!
//! Before each round the lane checks its share and the request deadline. Past
//! either, the round is skipped and the probe finishes with what it holds: no
//! candidates before the chunk round, the index estimates (re-read on the
//! snapshot) before the row round. The answer then reports the lane partial.
//!
//! The page files belong to the shard's executor: one registry of chunk
//! segments and one of vector frame segments per resident generation, kept for
//! the shard thread (as the blocking pool handle is) and dropped, with their
//! descriptors closed on the executor, once the generation leaves residency.

use std::cell::RefCell;
use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::ops::Range;
use std::rc::Rc;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use brain_metadata::GenerationReadKeys;
use brain_ops::handlers::recall::RecallTxnContext;
use brain_ops::handlers::recall::{PlannedResidentRecall, ResidentRecall, ResidentRecallStages};
use brain_ops::OpError;
use brain_planner::executor::{
    with_vector_snapshot_on, BacklogBound, Done, IvfOffer, ListStep, ListsRead, PendingTier,
    PinnedIvf, Planned, PreparedVectorLane, ProbeError, QueryDeadline, RecallSnapshot, RerankStep,
    Reranking, ResidentSpaceRead, ResidentSpaceVectors, RoundTiming, RowsRead, SpaceIvfKeys,
    SpaceVectorsError, VectorAccessCosts, VectorBudget,
};
use brain_planner::query::{VectorAccess, VectorPath};
use brain_protocol::ops::memory::RecallResponseFrame;
use brain_storage::page_source::{Extent, PageSource};
use brain_storage::vector_index::{SegmentRegistry, SegmentReleaseQueue, SegmentSet};
use brain_storage::SpaceIdentity;

use super::errors::unavailable;
use super::reads::execute_recall_on;

thread_local! {
    /// The shard's open disk IVF files, per resident generation. A shard is one executor
    /// thread, and a page file is read only on the executor that opened it.
    static SHARD_FILES: RefCell<HashMap<SpaceIdentity, GenerationFiles>> =
        RefCell::new(HashMap::new());
}

/// The segment descriptors one resident generation's probes share.
#[derive(Clone)]
struct GenerationFiles {
    owner: Weak<ResidentSpaceVectors>,
    chunks: Rc<RefCell<HashMap<u64, SegmentRegistry>>>,
    frames: SegmentRegistry,
}

/// The registries of `vectors`' generation, created on first use. Generations that left
/// residency give up theirs, and their descriptors close on the executor.
fn generation_files(
    identity: SpaceIdentity,
    vectors: &Arc<ResidentSpaceVectors>,
) -> GenerationFiles {
    let (files, evicted) = SHARD_FILES.with(|shard| {
        let mut shard = shard.borrow_mut();
        let mut evicted = Vec::new();
        shard.retain(|_, files| {
            let resident = files.owner.strong_count() > 0;
            if !resident {
                evicted.push(files.clone());
            }
            resident
        });
        let files = shard
            .entry(identity)
            .or_insert_with(|| GenerationFiles {
                owner: Arc::downgrade(vectors),
                chunks: Rc::default(),
                frames: SegmentRegistry::new(),
            })
            .clone();
        (files, evicted)
    });
    for files in evicted {
        let queues: Vec<_> = files
            .chunks
            .borrow()
            .values()
            .map(SegmentRegistry::release_queue)
            .chain(std::iter::once(files.frames.release_queue()))
            .collect();
        drop(files);
        glommio::spawn_local(close_released(queues)).detach();
    }
    files
}

/// Close every released descriptor on the executor. Removing a retired chunk segment's
/// file belongs to the build seat that retires it; no probe retires one.
async fn close_released(queues: impl IntoIterator<Item = SegmentReleaseQueue>) {
    for queue in queues {
        for released in queue.take_released() {
            match released.close().await {
                Ok(Some(removal)) => tracing::debug!(
                    segment = removal.segment(),
                    "retired disk ivf segment released; its file waits for the build seat"
                ),
                Ok(None) => {}
                Err(error) => tracing::warn!(error = %error, "disk ivf segment close failed"),
            }
        }
    }
}

/// Close the file registry of an older view after its last recall pin.
pub async fn release_ivf_files(identity: SpaceIdentity, before: u64) {
    let queues = SHARD_FILES.with(|shard| {
        let shard = shard.borrow();
        let Some(files) = shard.get(&identity) else {
            return Vec::new();
        };
        let mut queues = Vec::new();
        files.chunks.borrow_mut().retain(|sequence, registry| {
            if *sequence < before {
                queues.push(registry.release_queue());
                false
            } else {
                true
            }
        });
        queues
    });
    close_released(queues).await;
}

/// What a recall reads on its blocking steps: the generation, its keys and costs, and the
/// one records snapshot every step of the recall reads.
struct RecallRun {
    reader: ResidentSpaceRead,
    vectors: Arc<ResidentSpaceVectors>,
    costs: Arc<VectorAccessCosts>,
    budget: Arc<VectorBudget>,
    rerank_batch_bytes: NonZeroUsize,
    deadline: QueryDeadline,
}

/// The recall's inputs from the handler.
pub struct RecallLane {
    pub reader: ResidentSpaceRead,
    pub keys: Arc<GenerationReadKeys>,
    pub vectors: Arc<ResidentSpaceVectors>,
    pub costs: Arc<VectorAccessCosts>,
    pub budget: Arc<VectorBudget>,
    /// The row bytes one batch of the probe's exact rerank reads at most: the space's record
    /// page cache, sized from the machine's memory.
    pub rerank_batch_bytes: NonZeroUsize,
    pub deadline: QueryDeadline,
    /// Ends the lane's share at its chunk round, so the probe answers from its estimates.
    #[cfg(test)]
    pub share_ends_after_lists: bool,
}

/// How a recall ended: its answer, the stage ends it recorded, and its plan's vector access.
pub struct RecallEnd {
    pub result: Result<RecallResponseFrame, OpError>,
    pub stages: ResidentRecallStages,
    pub access: Option<VectorAccess>,
}

/// A planned recall whose lane probes the disk index.
struct ProbePlan {
    planned: PlannedResidentRecall,
    snapshot: Arc<RecallSnapshot<GenerationReadKeys>>,
    pin: PinnedIvf,
    access: VectorAccess,
    probe: Planned,
    backlog_bound: Option<BacklogBound>,
    share_from: Instant,
}

enum PlanStep {
    Answered(
        Box<Result<RecallResponseFrame, OpError>>,
        Option<VectorAccess>,
    ),
    Probe(Box<ProbePlan>),
}

/// Run `query` on the lane's generation: plan and answer in one blocking step, or drive the
/// disk probe the plan chose and answer with its candidates.
pub async fn run_recall(
    lane: RecallLane,
    query: ResidentRecall,
    txn_context: Option<RecallTxnContext>,
) -> RecallEnd {
    #[cfg(test)]
    let share_ends_after_lists = lane.share_ends_after_lists;
    let run = Arc::new(RecallRun {
        reader: lane.reader,
        vectors: lane.vectors,
        costs: lane.costs,
        budget: lane.budget,
        rerank_batch_bytes: lane.rerank_batch_bytes,
        deadline: lane.deadline,
    });
    let span = tracing::Span::current();
    let (step, mut stages) = brain_blocking::spawn({
        let run = Arc::clone(&run);
        let span = span.clone();
        move || {
            span.in_scope(|| {
                let mut stages = ResidentRecallStages::default();
                let step = plan_step(&run, lane.keys, query, txn_context, &mut stages);
                (step, stages)
            })
        }
    })
    .await;
    let plan = match step {
        Ok(PlanStep::Answered(result, access)) => {
            return RecallEnd {
                result: *result,
                stages,
                access,
            }
        }
        Ok(PlanStep::Probe(plan)) => plan,
        Err(error) => {
            return RecallEnd {
                result: Err(error),
                stages,
                access: None,
            }
        }
    };
    let access = Some(plan.access);
    #[cfg(test)]
    probe_fixture::planned().await;
    #[cfg(not(test))]
    let share_ends_after_lists = false;
    let result = probe(&run, *plan, &mut stages, share_ends_after_lists, &span).await;
    RecallEnd {
        result,
        stages,
        access,
    }
}

/// Open the snapshot, offer the pinned disk view, plan, and either answer or prepare the
/// probe's first round.
fn plan_step(
    run: &RecallRun,
    keys: Arc<GenerationReadKeys>,
    mut query: ResidentRecall,
    txn_context: Option<RecallTxnContext>,
    stages: &mut ResidentRecallStages,
) -> Result<PlanStep, OpError> {
    run.deadline.check().map_err(OpError::RecallInterrupted)?;
    let pin = run.vectors.disk_ivf().pin();
    let snapshot = query.open_with_published_statements(&run.reader, || {
        run.reader
            .open_recall_snapshot(Arc::clone(&keys))
            .map_err(unavailable)
    })?;
    let offer = match pin {
        Some(pin) => {
            let backlog = pin
                .backlog_rows(snapshot.records().phase().transaction())
                .map_err(unavailable)?;
            Some(IvfOffer::new(pin, backlog))
        }
        None => None,
    };
    let query = query.with_occurrence_names(Arc::clone(snapshot.keys()));
    let query = match &offer {
        Some(offer) => query.with_ivf_offer(offer.clone()),
        None => query,
    };
    let planned = query.plan(&run.reader, &run.deadline, txn_context)?;
    let access = planned.vector_access();
    let (Some(access), Some(offer)) = (access, offer) else {
        let result =
            execute_recall_on(planned, &run.reader, &snapshot, None, &run.deadline, stages);
        return Ok(PlanStep::Answered(Box::new(result), access));
    };
    let VectorPath::Ivf { lists } = access.path() else {
        let result =
            execute_recall_on(planned, &run.reader, &snapshot, None, &run.deadline, stages);
        return Ok(PlanStep::Answered(Box::new(result), Some(access)));
    };
    let (Some((_, vector)), Some(share_from)) =
        (planned.query_vector(), planned.vector_share_start())
    else {
        return Err(unavailable(
            "a disk probe plan carries the cue vector and its share start",
        ));
    };
    let share = access.share().unwrap_or_else(|| {
        run.deadline
            .expires_at()
            .saturating_duration_since(share_from)
    });
    let Some(candidates) = access.probe_candidates() else {
        return Err(unavailable("a disk probe plan carries its candidate depth"));
    };
    let pin = offer.pin().clone();
    let probe = Planned::new(
        Arc::clone(pin.view()),
        *vector,
        lists,
        candidates,
        share,
        &run.budget,
    )
    .map_err(|error| probe_failed(&run.vectors, error))?;
    let backlog_bound = run
        .costs
        .backlog_bound(&access)
        .map(|bound| bound.including_estimated(offer.backlog_rows()));
    Ok(PlanStep::Probe(Box::new(ProbePlan {
        planned,
        snapshot: Arc::new(snapshot),
        pin,
        access,
        probe,
        backlog_bound,
        share_from,
    })))
}

/// The probe's lane time and whether its share or the request deadline has ended.
struct LaneClock {
    share_from: Instant,
    share: Duration,
}

impl LaneClock {
    /// The lane's elapsed time for a round, reported as the whole share once the request
    /// deadline has passed, so the probe finishes with what it holds.
    fn elapsed(&self, deadline: &QueryDeadline) -> Duration {
        let elapsed = self.share_from.elapsed();
        if deadline.check().is_err() {
            elapsed.max(self.share)
        } else {
            elapsed
        }
    }

    fn expired(&self, deadline: &QueryDeadline) -> bool {
        self.elapsed(deadline) >= self.share
    }
}

/// Bytes one round read, in request order, with each extent's span in the shared buffer.
struct RoundPages {
    buffer: Vec<u8>,
    spans: Vec<Range<usize>>,
}

impl RoundPages {
    fn new() -> Self {
        Self {
            buffer: Vec::new(),
            spans: Vec::new(),
        }
    }

    fn clear(&mut self) {
        self.buffer.clear();
        self.spans.clear();
    }

    /// One page per extent.
    fn pages(&self) -> Vec<&[u8]> {
        self.spans
            .iter()
            .map(|span| &self.buffer[span.clone()])
            .collect()
    }

    /// One page per row: the row's consecutive head and record extents.
    fn row_pages(&self) -> Vec<&[u8]> {
        self.spans
            .as_chunks::<2>()
            .0
            .iter()
            .map(|[head, record]| &self.buffer[head.start..record.end])
            .collect()
    }
}

async fn probe(
    run: &Arc<RecallRun>,
    plan: ProbePlan,
    stages: &mut ResidentRecallStages,
    share_ends_after_lists: bool,
    span: &tracing::Span,
) -> Result<RecallResponseFrame, OpError> {
    let ProbePlan {
        planned,
        snapshot,
        pin,
        access,
        probe,
        backlog_bound,
        share_from,
    } = plan;
    let clock = LaneClock {
        share_from,
        share: access.share().unwrap_or(Duration::MAX),
    };
    let identity = run.reader.identity();
    let files = generation_files(identity, &run.vectors);
    let paths = run.reader.frame_paths().map_err(unavailable)?;
    // One buffer carries both rounds' bytes into their blocking steps.
    let mut pages = RoundPages::new();

    let lists_timing = if clock.expired(&run.deadline) || probe.chunk_reads().is_empty() {
        RoundTiming::new(clock.elapsed(&run.deadline), Duration::ZERO, None)
    } else {
        let reads: Vec<(u64, Extent)> = probe
            .chunk_reads()
            .iter()
            .map(|read| (read.pointer().segment(), read.extent()))
            .collect();
        let started = Instant::now();
        let chunks = files
            .chunks
            .borrow_mut()
            .entry(pin.sequence())
            .or_default()
            .clone();
        let set = chunks
            .pin(segments(&reads).map(|segment| (segment, paths.memory_ivf_chunk_segment(segment))))
            .await
            .map_err(unavailable)?;
        let open_wait = started.elapsed();
        let io_wait = open_wait.saturating_add(read_round(&set, &reads, &mut pages).await?);
        RoundTiming::new(clock.elapsed(&run.deadline), io_wait, None)
    };

    let stepped = Instant::now();
    let (step, returned, ran) = brain_blocking::spawn({
        let run = Arc::clone(run);
        let snapshot = Arc::clone(&snapshot);
        let span = span.clone();
        move || {
            span.in_scope(|| {
                let started = Instant::now();
                let step = read_lists(
                    &run,
                    &snapshot,
                    &pin,
                    probe,
                    &pages,
                    backlog_bound,
                    lists_timing,
                );
                (step, pages, started.elapsed())
            })
        }
    })
    .await;
    let hop = stepped.elapsed().saturating_sub(ran);
    let mut pages = returned;
    let lists = match step {
        LaneStep::Done(mut done) => {
            done.record_worker_hop(hop);
            *done
        }
        LaneStep::Rows(lists) => {
            rerank(
                run,
                (&planned, &snapshot, &files, &paths),
                (*lists, &mut pages),
                (&clock, hop, share_ends_after_lists),
                span,
            )
            .await?
        }
        LaneStep::Failed(error) => return Err(error),
    };
    #[cfg(test)]
    probe_fixture::scanned(lists.outcome().backlog_rows_scanned());
    run.costs.record_ivf(lists.outcome().samples());
    let lane = PreparedVectorLane::new(access, lists)
        .map_err(|error| unavailable(format!("disk probe lane: {error}")))?;
    let span = span.clone();
    let run = Arc::clone(run);
    let (result, returned) = brain_blocking::spawn(move || {
        span.in_scope(|| {
            let mut stages = ResidentRecallStages::default();
            let result = execute_recall_on(
                planned,
                &run.reader,
                &snapshot,
                Some(lane),
                &run.deadline,
                &mut stages,
            );
            (result, stages)
        })
    })
    .await;
    *stages = returned;
    result
}

/// The chunk round's blocking step's outcome.
enum LaneStep {
    Done(Box<Done>),
    Rows(Box<ListsRead>),
    Failed(OpError),
}

/// Open and score the chunk round on the snapshot, with the pending rows past the view's
/// tails scanned exactly within `bound`.
fn read_lists(
    run: &RecallRun,
    snapshot: &RecallSnapshot<GenerationReadKeys>,
    pin: &PinnedIvf,
    probe: Planned,
    pages: &RoundPages,
    bound: Option<BacklogBound>,
    timing: RoundTiming,
) -> LaneStep {
    let keys = SpaceIvfKeys::new(snapshot.keys().as_ref(), snapshot.identity());
    let phase = snapshot.records().phase();
    let stepped =
        with_vector_snapshot_on(&run.reader, &phase, snapshot.keys().as_ref(), |vectors| {
            let query = probe.query();
            let tier = {
                let pending = vectors.pending_rows();
                PendingTier::read(pin.tails(), &pending, bound, query).map_err(|error| {
                    StepError::Op(unavailable(format!("disk probe backlog: {error}")))
                })?
            };
            let rows = vectors.rerank_rows();
            let pages = pages.pages();
            Ok::<_, StepError>(probe.read_lists(&pages, tier, &keys, &rows, &run.budget, timing))
        });
    match stepped {
        Ok(Ok(ListStep::Done(done))) => LaneStep::Done(Box::new(done)),
        Ok(Ok(ListStep::ListsRead(lists))) => LaneStep::Rows(Box::new(lists)),
        Ok(Err(error)) => LaneStep::Failed(probe_failed(&run.vectors, error)),
        Err(error) => LaneStep::Failed(error.into()),
    }
}

/// Why a blocking step could not read the generation's vectors.
enum StepError {
    Vectors(SpaceVectorsError),
    Op(OpError),
}

impl From<SpaceVectorsError> for StepError {
    fn from(error: SpaceVectorsError) -> Self {
        Self::Vectors(error)
    }
}

impl From<StepError> for OpError {
    fn from(error: StepError) -> Self {
        match error {
            StepError::Vectors(error) => unavailable(format!("disk probe vectors: {error}")),
            StepError::Op(error) => error,
        }
    }
}

/// The row round: read the rerank rows batch by batch, the first while the snapshot re-reads
/// the candidates' records, and rerank each batch's admitted rows before reading the next.
async fn rerank(
    run: &Arc<RecallRun>,
    (planned, snapshot, files, paths): (
        &PlannedResidentRecall,
        &Arc<RecallSnapshot<GenerationReadKeys>>,
        &GenerationFiles,
        &brain_storage::layout::SpacePaths,
    ),
    (lists, pages): (ListsRead, &mut RoundPages),
    (clock, hop, share_ends_after_lists): (&LaneClock, Duration, bool),
    span: &tracing::Span,
) -> Result<Done, OpError> {
    let mut reranking = lists.rerank(run.rerank_batch_bytes);
    let expired = || share_ends_after_lists || clock.expired(&run.deadline);
    let mut admission = (!expired()).then(|| {
        let keys = reranking.record_keys();
        brain_blocking::spawn({
            let run = Arc::clone(run);
            let snapshot = Arc::clone(snapshot);
            let model = planned.query_vector().map(|(model, _)| model);
            let restorable = planned.restores_tombstones();
            let span = span.clone();
            move || {
                span.in_scope(|| {
                    let started = Instant::now();
                    let admitted = match model {
                        Some(model) => run
                            .reader
                            .admit_probe_keys(snapshot.records(), &keys, model, restorable)
                            .map_err(|error| unavailable(format!("disk probe admission: {error}"))),
                        None => Ok(Vec::new()),
                    };
                    (admitted, started.elapsed())
                })
            }
        })
    });
    let mut round_hop = Some(hop);
    let mut worker_hop = Duration::ZERO;
    loop {
        pages.clear();
        let mut io_wait = Duration::ZERO;
        if !expired() && !reranking.row_reads().is_empty() {
            let reads: Vec<(u64, Extent)> = reranking
                .row_reads()
                .iter()
                .flat_map(|read| {
                    let segment = read.pointer().segment;
                    [(segment, read.head()), (segment, read.record())]
                })
                .collect();
            let started = Instant::now();
            let set = files
                .frames
                .pin(segments(&reads).map(|segment| (segment, paths.vector_segment(segment))))
                .await
                .map_err(unavailable)?;
            let open_wait = started.elapsed();
            io_wait = open_wait.saturating_add(read_round(&set, &reads, pages).await?);
        }
        let verdict = match admission.take() {
            Some(admission) => {
                let (admitted, elapsed) = admission.await;
                Some((admitted?, elapsed))
            }
            None => None,
        };
        let lane_elapsed = if share_ends_after_lists {
            clock.share
        } else {
            clock.elapsed(&run.deadline)
        };
        let timing = RoundTiming::new(lane_elapsed, io_wait, round_hop.take());
        let buffer = std::mem::replace(pages, RoundPages::new());
        let span = span.clone();
        let worker = Arc::clone(run);
        let snapshot = Arc::clone(snapshot);
        let stepped = Instant::now();
        let (step, returned, ran) = brain_blocking::spawn(move || {
            span.in_scope(|| {
                let started = Instant::now();
                let run = worker;
                let phase = snapshot.records().phase();
                let step = with_vector_snapshot_on(
                    &run.reader,
                    &phase,
                    snapshot.keys().as_ref(),
                    |vectors| {
                        Ok::<_, StepError>(score_batch(
                            reranking,
                            verdict,
                            &vectors.rerank_rows(),
                            &buffer,
                            timing,
                        ))
                    },
                );
                (step, buffer, started.elapsed())
            })
        })
        .await;
        *pages = returned;
        worker_hop = worker_hop.saturating_add(stepped.elapsed().saturating_sub(ran));
        match step {
            Ok(Ok(RerankStep::Batch(next))) => reranking = *next,
            Ok(Ok(RerankStep::Read(read))) => {
                let mut done = RowsRead::finish(*read);
                done.record_worker_hop(worker_hop);
                return Ok(done);
            }
            Ok(Err(error)) => return Err(probe_failed(&run.vectors, error)),
            Err(error) => return Err(error.into()),
        }
    }
}

/// Take the snapshot's verdict when it arrived with this batch, then score the batch.
fn score_batch(
    mut reranking: Reranking,
    verdict: Option<(Vec<brain_core::MemoryId>, Duration)>,
    rows: &dyn brain_planner::executor::RerankRows,
    pages: &RoundPages,
    timing: RoundTiming,
) -> Result<RerankStep, ProbeError> {
    if let Some((admitted, elapsed)) = verdict {
        reranking.admit(admitted, Some(elapsed))?;
    }
    reranking.read_rows(&pages.row_pages(), rows, timing)
}

/// A failed probe: a chunk that fails authentication under a live key drops the view, so
/// the next plan scans or rebuilds; the recall reports the failure.
fn probe_failed(vectors: &ResidentSpaceVectors, error: ProbeError) -> OpError {
    if let ProbeError::IndexCorrupt(corrupt) = &error {
        vectors.disk_ivf().report_corrupt(corrupt);
    }
    unavailable(format!("disk ivf probe: {error}"))
}

/// The distinct segments of `reads`, in first-use order.
fn segments(reads: &[(u64, Extent)]) -> impl Iterator<Item = u64> + '_ {
    let mut seen = Vec::new();
    reads
        .iter()
        .map(|&(segment, _)| segment)
        .filter(move |segment| {
            let first = !seen.contains(segment);
            if first {
                seen.push(*segment);
            }
            first
        })
}

/// Read every extent of `reads` in one I/O round: one batch per segment file, all awaited
/// together, appended to `pages` in request order. Returns the time spent awaiting the batches.
async fn read_round(
    set: &Rc<SegmentSet>,
    reads: &[(u64, Extent)],
    pages: &mut RoundPages,
) -> Result<Duration, OpError> {
    let mut batches: Vec<(u64, Vec<usize>, Vec<Extent>)> = Vec::new();
    for (index, &(segment, extent)) in reads.iter().enumerate() {
        match batches.iter_mut().find(|(owner, _, _)| *owner == segment) {
            Some((_, indexes, extents)) => {
                indexes.push(index);
                extents.push(extent);
            }
            None => batches.push((segment, vec![index], vec![extent])),
        }
    }
    let reading: Vec<_> = batches
        .into_iter()
        .map(|(segment, indexes, extents)| {
            let set = Rc::clone(set);
            let task = glommio::spawn_local(async move {
                let file = set.file(segment).ok_or_else(|| {
                    unavailable(format!("disk ivf segment {segment} is not pinned"))
                })?;
                file.read_batch(&extents).await.map_err(unavailable)
            });
            (indexes, task)
        })
        .collect();
    let mut placed: Vec<Option<brain_storage::page_source::Page>> = vec![None; reads.len()];
    let mut wait = Duration::ZERO;
    for (indexes, task) in reading {
        let started = Instant::now();
        let batch = task.await?;
        wait += started.elapsed();
        for (index, page) in indexes.into_iter().zip(batch) {
            placed[index] = Some(page);
        }
    }
    let bytes: usize = reads.iter().map(|(_, extent)| extent.len().get()).sum();
    pages.buffer.reserve(bytes);
    for page in placed {
        let page =
            page.ok_or_else(|| unavailable("a page batch returned fewer pages than extents"))?;
        let start = pages.buffer.len();
        pages.buffer.extend_from_slice(&page);
        pages.spans.push(start..pages.buffer.len());
    }
    Ok(wait)
}

#[cfg(test)]
pub mod probe_fixture {
    use std::cell::RefCell;

    thread_local! {
        static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    struct Hook {
        pause: Option<(flume::Sender<()>, flume::Receiver<()>)>,
        scanned: flume::Sender<usize>,
    }

    pub struct Observation {
        pub planned: flume::Receiver<()>,
        pub resume: flume::Sender<()>,
        pub scanned: flume::Receiver<usize>,
    }

    pub fn observe() -> Observation {
        let (planned, reached) = flume::bounded(1);
        let (resume, wait) = flume::bounded(1);
        let (scanned, rows) = flume::unbounded();
        HOOK.with_borrow_mut(|hook| {
            *hook = Some(Hook {
                pause: Some((planned, wait)),
                scanned,
            })
        });
        Observation {
            planned: reached,
            resume,
            scanned: rows,
        }
    }

    pub async fn planned() {
        let pause = HOOK.with_borrow_mut(|hook| hook.as_mut().and_then(|hook| hook.pause.take()));
        if let Some((planned, resume)) = pause {
            if planned.send_async(()).await.is_ok() {
                let _ = resume.recv_async().await;
            }
        }
    }

    pub fn scanned(rows: usize) {
        HOOK.with_borrow(|hook| {
            if let Some(hook) = hook {
                let _ = hook.scanned.try_send(rows);
            }
        });
    }
}
