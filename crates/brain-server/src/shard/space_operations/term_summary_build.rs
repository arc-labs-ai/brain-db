//! Builds a resident generation's term summary on the blocking pool.
//! The write lane pins the snapshot and settles the build ticket. The
//! scan owns the snapshot between those lane jobs. A shard runs at most its
//! build limit at once and one build per generation. Refused builds wait in
//! the pending set until a seat frees. A build holds its generation's
//! records open while it runs, so closing the owner waits for every running
//! build to end.

use std::collections::{HashSet, VecDeque};
use std::num::NonZeroUsize;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use brain_metadata::{BuildStep, TermSummaryError};
use brain_planner::executor::{
    BuildTicket, FacetBuildJob, FacetBuildTicket, FinishedTermSummary, ResidentSpaceRecords,
    TermSummaryBuildJob, TermSummaryInstall, WARM_ROWS_PER_STEP,
};
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;
use tokio::sync::oneshot;
use tracing::Instrument;

use super::registry::{ContinuationRefusal, ResidentIdentity, Slot, SlotKey, SpaceRegistry};
use super::write_pipeline::WritePipelineStart;
use super::{LaneJob, OpError, SpaceOperations};

// One step takes the shard's unit of background work per blocking lane hold,
// the same batch bound as vector warming.
const STEP_KEYS: NonZeroUsize = NonZeroUsize::new(WARM_ROWS_PER_STEP).unwrap();

/// The term-summary builds a shard runs: at most one per resident generation
/// and at most `limit` at once. A refused build waits in the pending set until
/// a seat frees.
pub struct TermSummaryBuilds {
    running: Mutex<HashSet<SpaceIdentity>>,
    /// One token once a build ends; a waiter re-reads `running` on each.
    ended: (flume::Sender<()>, flume::Receiver<()>),
    pending: Mutex<PendingBuilds>,
    limit: NonZeroUsize,
    #[cfg(test)]
    build_threads: Mutex<Vec<std::thread::ThreadId>>,
}

struct PendingBuilds {
    order: VecDeque<(SlotKey, SpaceIdentity)>,
    queued: HashSet<SpaceIdentity>,
    bound: NonZeroUsize,
}

impl TermSummaryBuilds {
    pub fn new(max_resident: NonZeroUsize) -> Self {
        // Background builds use half the lanes a shard keeps however idle it
        // is, with a minimum of one. Foreground staging and recalls keep the rest.
        let limit = NonZeroUsize::new(brain_core::bounds::active().blocking_lanes().min() / 2)
            .unwrap_or(NonZeroUsize::MIN);
        Self {
            running: Mutex::new(HashSet::with_capacity(limit.get())),
            ended: flume::bounded(1),
            // A pending build names a resident generation, at most one per
            // generation, so the set is bounded by the shard's resident capacity.
            pending: Mutex::new(PendingBuilds {
                order: VecDeque::new(),
                queued: HashSet::new(),
                bound: max_resident,
            }),
            limit,
            #[cfg(test)]
            build_threads: Mutex::new(Vec::new()),
        }
    }

    #[cfg(test)]
    pub fn admit(self: &Arc<Self>, space: SpaceIdentity) -> Option<BuildSeat> {
        self.admit_with_owner(space, Weak::new())
    }

    fn admit_with_owner(
        self: &Arc<Self>,
        space: SpaceIdentity,
        owner: Weak<SpaceOperations>,
    ) -> Option<BuildSeat> {
        let mut running = self.running.lock();
        if running.len() == self.limit.get() || !running.insert(space) {
            return None;
        }
        Some(BuildSeat {
            builds: Arc::clone(self),
            space,
            owner,
        })
    }

    pub fn queue(
        &self,
        key: SlotKey,
        identity: SpaceIdentity,
        is_resident: impl Fn(SlotKey, SpaceIdentity) -> bool,
    ) {
        let mut pending = self.pending.lock();
        let PendingBuilds {
            order,
            queued,
            bound,
        } = &mut *pending;
        if queued.contains(&identity) {
            return;
        }
        if order.len() == bound.get() {
            order.retain(|&(key, identity)| {
                let resident = is_resident(key, identity);
                if !resident {
                    queued.remove(&identity);
                }
                resident
            });
            if order.len() == bound.get() {
                tracing::debug!(
                    pending = order.len(),
                    max_resident = bound.get(),
                    "term summary build not queued"
                );
                return;
            }
        }
        queued.insert(identity);
        order.push_back((key, identity));
    }

    /// Waits until no build runs. A build ends once its generation is no
    /// longer published, so after the registry closes this wait is bounded by
    /// one build step.
    pub async fn ended(&self) {
        while !self.running.lock().is_empty() {
            let _ = self.ended.1.recv_async().await;
        }
    }

    pub fn take_next(&self) -> Option<SlotKey> {
        // Taking from the queue always locks running before pending.
        let running = self.running.lock();
        if running.len() == self.limit.get() {
            return None;
        }
        let mut pending = self.pending.lock();
        let (key, identity) = pending.order.pop_front()?;
        pending.queued.remove(&identity);
        Some(key)
    }

    #[cfg(test)]
    pub fn pending_len(&self) -> usize {
        self.pending.lock().order.len()
    }

    #[cfg(test)]
    pub fn limit(&self) -> NonZeroUsize {
        self.limit
    }

    #[cfg(test)]
    pub fn build_threads(&self) -> Vec<std::thread::ThreadId> {
        self.build_threads.lock().clone()
    }
}

pub struct BuildSeat {
    builds: Arc<TermSummaryBuilds>,
    space: SpaceIdentity,
    owner: Weak<SpaceOperations>,
}

impl Drop for BuildSeat {
    fn drop(&mut self) {
        self.builds.running.lock().remove(&self.space);
        let _ = self.builds.ended.0.try_send(());
        if let Some(owner) = self.owner.upgrade() {
            owner.drain_term_summary_builds();
        }
    }
}

impl SpaceOperations {
    pub fn admit_term_summary_build(self: &Arc<Self>, space: SpaceIdentity) -> Option<BuildSeat> {
        self.term_summary_builds
            .admit_with_owner(space, Arc::downgrade(self))
    }

    fn drain_term_summary_builds(self: &Arc<Self>) {
        // A request that requeues for single flight waits for another seat release.
        let pending = self.term_summary_builds.pending.lock().order.len();
        for _ in 0..pending {
            let Some(key) = self.term_summary_builds.take_next() else {
                break;
            };
            self.start_term_summary_build(key);
        }
    }

    /// Start the wanted summary or queue its resident generation when all seats
    /// are occupied or the generation already has a build in flight.
    pub fn start_term_summary_build(self: &Arc<Self>, key: SlotKey) {
        let Some(published) = self.registry.resident(key) else {
            return;
        };
        if !published.records().term_summary_wanted() && !published.records().facet_counts_wanted()
        {
            return;
        }
        let Some(build) = TermSummaryBuild::for_generation(self, key, published.records()) else {
            return;
        };
        let Some(seat) = self.admit_term_summary_build(published.identity()) else {
            self.term_summary_builds
                .queue(key, published.identity(), |key, identity| {
                    self.registry
                        .resident(key)
                        .is_some_and(|read| read.identity() == identity)
                });
            return;
        };
        let span = tracing::debug_span!(
            "space.term_summary_build",
            namespace_id = key.namespace().raw(),
            space_id = %key.space().0,
        );
        glommio::spawn_local(build.run(seat).instrument(span)).detach();
    }
}

/// The resident publication a build may pin and settle.
pub struct TermSummaryBuild {
    owner: Arc<SpaceOperations>,
    key: SlotKey,
    identity: ResidentIdentity<LaneJob>,
    records: Weak<ResidentSpaceRecords>,
}

impl TermSummaryBuild {
    pub fn for_generation(
        owner: &Arc<SpaceOperations>,
        key: SlotKey,
        records: &Arc<ResidentSpaceRecords>,
    ) -> Option<Self> {
        let slot = owner.registry.slot(key)?;
        let identity = SpaceRegistry::resident_identity(&slot)?;
        (identity.space() == records.identity()).then(|| Self {
            owner: Arc::clone(owner),
            key,
            identity,
            records: Arc::downgrade(records),
        })
    }

    fn is_published(&self) -> bool {
        self.owner
            .registry
            .resident(self.key)
            .is_some_and(|read| std::ptr::eq(self.records.as_ptr(), Arc::as_ptr(read.records())))
    }

    async fn run(self, _seat: BuildSeat) {
        if let Err(BuildOutcome::Failed(error)) = self.build_facets().await {
            tracing::warn!(%error, "facet counts build failed");
        }
        let started = Instant::now();
        let mut steps = 0;
        let outcome = self.build(&mut steps).await;
        outcome.log(steps, started.elapsed());
    }

    async fn build_facets(&self) -> Result<(), BuildOutcome> {
        let Some(mut job) = self
            .on_lane(|reply| TermSummaryWork::BeginFacets { reply })
            .await?
            .map_err(BuildOutcome::Failed)?
        else {
            return Ok(());
        };
        loop {
            if !self.is_published() {
                offload(&self.owner, move || drop(job)).await;
                return Err(BuildOutcome::Withdrawn);
            }
            let (next, step) = offload(&self.owner, move || {
                let step = job.step(STEP_KEYS);
                (job, step)
            })
            .await;
            job = next;
            match step {
                Ok(false) => glommio::yield_if_needed().await,
                Ok(true) => break,
                Err(error) => {
                    let ticket = job.ticket();
                    offload(&self.owner, move || drop(job)).await;
                    let _ = self
                        .on_lane(|reply| TermSummaryWork::AbandonFacets { ticket, reply })
                        .await;
                    return Err(BuildOutcome::Failed(error.to_string()));
                }
            }
        }
        let finished = Arc::new(Mutex::new(Some(job)));
        self.on_lane(|reply| TermSummaryWork::InstallFacets {
            finished: Arc::clone(&finished),
            reply,
        })
        .await?
        .map_err(BuildOutcome::Failed)
    }

    async fn build(&self, steps: &mut u64) -> BuildOutcome {
        let mut job = match self.begin().await {
            Ok(job) => job,
            Err(outcome) => return outcome,
        };
        loop {
            if !self.is_published() {
                offload(&self.owner, move || drop(job)).await;
                return BuildOutcome::Withdrawn;
            }
            let (next, result) = self.step(job).await;
            job = next;
            *steps += 1;
            let outcome = match result {
                Ok(BuildStep::More) => "more",
                Ok(BuildStep::Done) => "done",
                Err(_) => "failed",
            };
            tracing::debug!(step = *steps, outcome, "term summary build step");
            match result {
                Ok(BuildStep::More) => glommio::yield_if_needed().await,
                Ok(BuildStep::Done) => break,
                Err(error) => {
                    let ticket = job.ticket();
                    offload(&self.owner, move || drop(job)).await;
                    self.abandon(ticket).await;
                    return BuildOutcome::Failed(error.to_string());
                }
            }
        }

        let finished = match self.finish(job).await {
            Ok(finished) => finished,
            Err((ticket, error)) => {
                self.abandon(ticket).await;
                return BuildOutcome::Failed(error.to_string());
            }
        };
        match self.install(finished).await {
            Ok(TermSummaryInstall::Installed) => BuildOutcome::Installed,
            Ok(TermSummaryInstall::Discarded) => BuildOutcome::Discarded,
            Ok(TermSummaryInstall::Stale) => BuildOutcome::Stale,
            Err(outcome) => outcome,
        }
    }

    pub async fn begin(&self) -> Result<TermSummaryBuildJob, BuildOutcome> {
        self.on_lane(|reply| TermSummaryWork::Begin { reply })
            .await?
            .map_err(BuildOutcome::Failed)?
            .ok_or(BuildOutcome::Idle)
    }

    pub async fn step(
        &self,
        mut job: TermSummaryBuildJob,
    ) -> (TermSummaryBuildJob, Result<BuildStep, TermSummaryError>) {
        offload(&self.owner, move || {
            let result = job.step(STEP_KEYS);
            (job, result)
        })
        .await
    }

    pub async fn finish(
        &self,
        job: TermSummaryBuildJob,
    ) -> Result<FinishedTermSummary, (BuildTicket, TermSummaryError)> {
        offload(&self.owner, move || job.finish()).await
    }

    pub async fn install(
        &self,
        finished: FinishedTermSummary,
    ) -> Result<TermSummaryInstall, BuildOutcome> {
        // An admitted job can still expire in the queue. The summary belongs
        // to the build until a lane job acquires the writer and takes it.
        let finished = Arc::new(Mutex::new(Some(finished)));
        self.on_lane(|reply| TermSummaryWork::Install {
            finished: Arc::clone(&finished),
            reply,
        })
        .await?
        .map_err(BuildOutcome::Failed)
    }

    async fn abandon(&self, ticket: BuildTicket) {
        let _ = self
            .on_lane(|reply| TermSummaryWork::Abandon { ticket, reply })
            .await;
    }

    /// A pinned build must settle its ticket while its generation is resident.
    /// Begin can leave the request wanted when its lane refuses it.
    async fn on_lane<T>(
        &self,
        work: impl Fn(oneshot::Sender<T>) -> TermSummaryWork,
    ) -> Result<T, BuildOutcome> {
        while self.is_published() {
            let (reply, answer) = oneshot::channel();
            let work = work(reply);
            let pinned = !matches!(
                work,
                TermSummaryWork::Begin { .. } | TermSummaryWork::BeginFacets { .. }
            );
            let step = TermSummaryStep {
                identity: self.identity.space(),
                work,
                span: tracing::Span::current(),
            };
            match self
                .owner
                .registry
                .continue_resident(
                    self.key,
                    &self.identity,
                    LaneJob::TermSummary(step),
                    WritePipelineStart::new(Arc::clone(&self.owner), self.key),
                )
                .await
            {
                Ok(()) => match answer.await {
                    Ok(answer) => return Ok(answer),
                    Err(_) if pinned => glommio::yield_if_needed().await,
                    Err(_) => break,
                },
                Err(ContinuationRefusal::Stale) => return Err(BuildOutcome::Withdrawn),
                Err(ContinuationRefusal::Backpressure(refusal)) if pinned => {
                    glommio::timer::sleep(Duration::from_millis(u64::from(
                        refusal.retry_after_ms().get(),
                    )))
                    .await;
                }
                Err(ContinuationRefusal::Backpressure(_)) => break,
            }
        }
        if self.is_published() {
            Err(BuildOutcome::Idle)
        } else {
            Err(BuildOutcome::Withdrawn)
        }
    }
}

#[derive(Debug)]
pub enum BuildOutcome {
    Idle,
    Withdrawn,
    Failed(String),
    Discarded,
    Stale,
    Installed,
}

impl BuildOutcome {
    fn log(&self, steps: u64, elapsed: Duration) {
        let (outcome, error) = match self {
            Self::Idle => ("idle", None),
            Self::Withdrawn => ("withdrawn", None),
            Self::Failed(error) => ("failed", Some(error.as_str())),
            Self::Discarded => ("discarded", None),
            Self::Stale => ("stale", None),
            Self::Installed => return,
        };
        let build_ms = u64::try_from(elapsed.as_millis()).unwrap_or(u64::MAX);
        tracing::debug!(outcome, steps, build_ms, error, "term summary build ended");
    }
}

pub struct TermSummaryStep {
    identity: SpaceIdentity,
    work: TermSummaryWork,
    span: tracing::Span,
}

enum TermSummaryWork {
    BeginFacets {
        reply: oneshot::Sender<Result<Option<FacetBuildJob>, String>>,
    },
    InstallFacets {
        finished: Arc<Mutex<Option<FacetBuildJob>>>,
        reply: oneshot::Sender<Result<(), String>>,
    },
    AbandonFacets {
        ticket: FacetBuildTicket,
        reply: oneshot::Sender<()>,
    },
    Begin {
        reply: oneshot::Sender<Result<Option<TermSummaryBuildJob>, String>>,
    },
    Install {
        finished: Arc<Mutex<Option<FinishedTermSummary>>>,
        reply: oneshot::Sender<Result<TermSummaryInstall, String>>,
    },
    Abandon {
        ticket: BuildTicket,
        reply: oneshot::Sender<()>,
    },
}

impl TermSummaryStep {
    pub async fn run(self, owner: Arc<SpaceOperations>, slot: Arc<Slot<LaneJob>>) {
        let Self {
            identity,
            work,
            span,
        } = self;
        offload(&owner, move || {
            let Some(published) = slot.published().filter(|read| read.identity() == identity)
            else {
                return;
            };
            let writer = match published.records().try_write(identity) {
                Ok(writer) => writer,
                Err(error) => {
                    match work {
                        TermSummaryWork::Begin { reply } => {
                            let _ = reply.send(Err(error.to_string()));
                        }
                        TermSummaryWork::BeginFacets { reply } => {
                            let _ = reply.send(Err(error.to_string()));
                        }
                        _ => {}
                    }
                    return;
                }
            };
            match work {
                TermSummaryWork::BeginFacets { reply } => {
                    let begun = writer
                        .begin_facet_build(published.keys().as_ref())
                        .map_err(|error| error.to_string());
                    drop(writer);
                    let _ = reply.send(begun);
                }
                TermSummaryWork::InstallFacets { finished, reply } => {
                    let job = finished.lock().take().expect("unsettled facet build");
                    let result = writer
                        .install_facet_build(job)
                        .map(|_| ())
                        .map_err(|error| error.to_string());
                    drop(writer);
                    let _ = reply.send(result);
                }
                TermSummaryWork::AbandonFacets { ticket, reply } => {
                    writer.abandon_facet_build(ticket);
                    drop(writer);
                    let _ = reply.send(());
                }
                TermSummaryWork::Begin { reply } => {
                    let begun = writer
                        .begin_term_summary_build(published.keys().as_ref())
                        .map_err(|error| error.to_string());
                    drop(writer);
                    let _ = reply.send(begun);
                }
                TermSummaryWork::Install { finished, reply } => {
                    let finished = finished.lock().take().expect("unsettled term summary");
                    let installed = writer
                        .install_term_summary(finished)
                        .map_err(|error| error.to_string());
                    drop(writer);
                    let _ = reply.send(installed);
                }
                TermSummaryWork::Abandon { ticket, reply } => {
                    writer.abandon_term_summary(ticket);
                    drop(writer);
                    let _ = reply.send(());
                }
            }
        })
        .instrument(span)
        .await;
    }

    pub fn refuse(self, refusal: OpError) {
        tracing::debug!(parent: &self.span, error = %refusal, "term summary step refused by lane");
    }
}

async fn offload<R: Send + 'static>(
    _owner: &Arc<SpaceOperations>,
    work: impl FnOnce() -> R + Send + 'static,
) -> R {
    let span = tracing::Span::current();
    #[cfg(test)]
    let builds = Arc::clone(&_owner.term_summary_builds);
    brain_blocking::spawn(move || {
        #[cfg(test)]
        builds
            .build_threads
            .lock()
            .push(std::thread::current().id());
        span.in_scope(work)
    })
    .await
}
