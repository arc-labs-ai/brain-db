//! The exact-space link worker: settles derived similarity (`AutoEdge`) and
//! temporal succession (`TemporalEdge`) edges for the memories queued in each
//! space whose `SpaceWork::Links` hint is set.
//!
//! The space owner is reached only through [`SpaceLinkPort`]. Per space the
//! worker loads at most [`MAX_LINK_SOURCES`] queued memories, asks the owner
//! to propose their links, and commits the proposal as one record; it repeats
//! until the queue is found empty, the pass budget or deadline is spent, or
//! the owner refuses. Every settled memory gets exactly one
//! `StageCompleted{AutoEdge}` and one `StageCompleted{TemporalEdge}` on the
//! shard's bus, carrying the space id. The link record the commit appended is
//! the events' only log record: subscribe replay derives the same two events
//! from it.
//!
//! The hint is cleared only when a load finds the queue empty and every
//! commit before it succeeded. A failed commit leaves the queue rows and the
//! hint in place, and the space is retried after its backoff.

use std::cell::RefCell;
use std::future::Future;
use std::num::NonZeroUsize;
use std::pin::Pin;
use std::rc::Rc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use brain_core::{MemoryId, MemoryKind, SessionId};
use brain_metadata::{LinkStageOutcome, SourceSettlement, MAX_LINK_SOURCES};
use brain_ops::subscribe::link_stage_outcome;
use brain_ops::EventEnvelope;
use brain_planner::executor::PlannedSpaceLinks;
use brain_protocol::shared::enums::{
    EventType, StageAutoEdgePayload, StageKind, StageOutcome, StagePayload,
    StageTemporalEdgePayload,
};
use tracing::{debug, warn};

use super::cycle_deadline::CycleDeadline;
use super::space_backoff::SpaceBackoff;
use super::space_derivation::{PortFuture, SpaceDerivationPortError, SpaceDerivationTarget};
use crate::config::{WorkerConfig, WorkerKind};
use crate::context::WorkerContext;
use crate::error::WorkerError;
use crate::worker::Worker;

/// Spaces listed per pass; the owner lists the resident space first.
pub const SPACE_LINK_TARGETS_PER_CYCLE: usize = 2;

/// Warming answers and commit retries a pass accepts across all its spaces.
/// Once a space spends the remaining steps, later spaces wait for the next pass.
pub const SPACE_LINK_WARM_STEPS_PER_CYCLE: usize = 8;

/// The owner's answer to a link proposal.
#[derive(Debug)]
pub enum SpaceLinkProposal {
    /// The owner warmed `rows` more rows of the similarity index or found
    /// that its snapshot was invalidated (`rows` is then zero). The same
    /// sources are proposed again.
    Warming { rows: u32 },
    /// Links planned for the proposed sources, ready to commit.
    Planned(PlannedSpaceLinks),
}

/// The result of trying to stage one link proposal.
#[derive(Debug)]
pub enum LinkCommit<T> {
    Committed(T),
    /// The proposal's memory revision changed before staging.
    Retry,
}

/// What one commit settled for one source: each stage's outcome and the
/// edges written for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinkSettled {
    source: MemoryId,
    auto: LinkStageOutcome,
    similar_written: u32,
    temporal: LinkStageOutcome,
    followed_written: u32,
}

impl LinkSettled {
    pub fn new(
        source: MemoryId,
        auto: LinkStageOutcome,
        similar_written: u32,
        temporal: LinkStageOutcome,
        followed_written: u32,
    ) -> Self {
        Self {
            source,
            auto,
            similar_written,
            temporal,
            followed_written,
        }
    }

    pub fn source(&self) -> MemoryId {
        self.source
    }

    /// The wire outcome of the similarity stage: `Failed` only for a space
    /// too large to index, `Ok` when an edge was written, `Empty` otherwise.
    pub fn auto_outcome(&self) -> StageOutcome {
        link_stage_outcome(self.auto, self.similar_written)
    }

    pub fn similar_written(&self) -> u32 {
        self.similar_written
    }

    /// The wire outcome of the temporal stage, by the same rule.
    pub fn temporal_outcome(&self) -> StageOutcome {
        link_stage_outcome(self.temporal, self.followed_written)
    }

    pub fn followed_written(&self) -> u32 {
        self.followed_written
    }
}

impl From<&SourceSettlement> for LinkSettled {
    fn from(settlement: &SourceSettlement) -> Self {
        Self::new(
            settlement.source(),
            settlement.auto(),
            settlement.similar_written(),
            settlement.temporal(),
            settlement.followed_written(),
        )
    }
}

/// The exact-space owner as the link worker sees it.
///
/// - `pending_spaces` lists spaces whose `SpaceWork::Links` hint is set.
/// - `load` answers at most `limit` queued memories of the space, oldest
///   first; an empty answer means the queue was empty at the read.
/// - `propose` plans the links of `sources` against the space's published
///   state without holding its write lane.
/// - `commit` appends and applies the batch as one record and answers one
///   settlement per source, in record order. A retry stages nothing and
///   requires a fresh proposal. An error commits nothing.
/// - `clear_pending` clears the space's `Links` hint only when its link
///   queue is still empty at the clear, and answers whether it cleared.
/// - `QueueFull` from any call means the space's write queue is full; the
///   worker does not reach that space again before `retry_after_ms`.
/// - `SpaceGone` means the space no longer exists; its hint goes with it.
pub trait SpaceLinkPort {
    fn pending_spaces(&self, limit: NonZeroUsize) -> PortFuture<'_, Vec<SpaceDerivationTarget>>;
    fn load(
        &self,
        target: SpaceDerivationTarget,
        limit: NonZeroUsize,
    ) -> PortFuture<'_, Vec<MemoryId>>;
    fn propose<'a>(
        &'a self,
        target: SpaceDerivationTarget,
        sources: &'a [MemoryId],
    ) -> PortFuture<'a, SpaceLinkProposal>;
    fn commit(
        &self,
        target: SpaceDerivationTarget,
        planned: PlannedSpaceLinks,
    ) -> PortFuture<'_, LinkCommit<Vec<LinkSettled>>>;
    fn clear_pending(&self, target: SpaceDerivationTarget) -> PortFuture<'_, bool>;
}

/// Where stage events go. Publishing appends nothing to the log and does
/// not wait.
trait StageEvents {
    fn publish(&self, envelope: EventEnvelope);
}

impl StageEvents for WorkerContext {
    fn publish(&self, envelope: EventEnvelope) {
        self.ops.publish_stage_event(envelope);
    }
}

/// The two `StageCompleted` events of one settled source.
fn stage_events(
    target: SpaceDerivationTarget,
    settled: &LinkSettled,
    at_unix_nanos: u64,
) -> [EventEnvelope; 2] {
    let envelope = |kind: StageKind, outcome: StageOutcome, payload: StagePayload| EventEnvelope {
        lsn: 0,
        event_type: EventType::StageCompleted,
        memory_id: settled.source(),
        session_id: SessionId::default(),
        kind: MemoryKind::Episodic,
        salience: 0.0,
        timestamp_unix_nanos: at_unix_nanos,
        text: None,
        graph_payload: None,
        edge_payload: None,
        stage_kind: Some(kind),
        stage_outcome: Some(outcome),
        stage_payload: Some(payload),
        space_id: target.space(),
        vector: None,
    };
    [
        envelope(
            StageKind::AutoEdge,
            settled.auto_outcome(),
            StagePayload::AutoEdge(StageAutoEdgePayload {
                edges_written: settled.similar_written(),
            }),
        ),
        envelope(
            StageKind::TemporalEdge,
            settled.temporal_outcome(),
            StagePayload::TemporalEdge(StageTemporalEdgePayload {
                edges_written: settled.followed_written(),
            }),
        ),
    ]
}

/// What one pass did.
#[derive(Debug, Default, PartialEq, Eq)]
struct LinkPassReport {
    /// Spaces the pass reached.
    spaces: usize,
    /// Sources committed, each with its two stage events published.
    settled: usize,
    more_work: bool,
    /// Commit attempts that succeeded or returned an error.
    batches: usize,
    /// Warming answers and commit retries, and the index rows warmed.
    warm_steps: usize,
    warm_rows: u64,
    /// Spaces whose hint the owner cleared.
    cleared: usize,
    /// Listed spaces skipped because their backoff had not elapsed.
    backing_off: usize,
    /// Spaces whose write queue was full, and the longest retry hint.
    queue_full: usize,
    max_retry_after_ms: u32,
    /// Spaces that answered `Refused` or `Unavailable`.
    faults: usize,
}

impl LinkPassReport {
    fn log(&self, pass_ms: u64) {
        if self.spaces == 0 && self.backing_off == 0 && self.queue_full == 0 && self.faults == 0 {
            return;
        }
        debug!(
            target: "brain_workers::space_link",
            spaces = self.spaces,
            settled = self.settled,
            batches = self.batches,
            warm_steps = self.warm_steps,
            warm_rows = self.warm_rows,
            cleared = self.cleared,
            backing_off = self.backing_off,
            queue_full = self.queue_full,
            max_retry_after_ms = self.max_retry_after_ms,
            faults = self.faults,
            pass_ms,
            "space link pass",
        );
    }
}

/// How one space's turn in a pass ended.
enum SpaceEnd {
    /// The queue was found empty and the owner answered the hint clear.
    Drained,
    /// The pass budget, warm steps, deadline or shutdown ended the turn; the
    /// rest of the queue waits for a later pass.
    Paused,
    Failed(SpaceDerivationPortError),
}

/// The bounds one pass shares across its spaces.
struct PassBudget<'s> {
    sources: usize,
    warm_steps: usize,
    stop: &'s dyn Fn() -> bool,
}

/// Settle the link queues of at most [`SPACE_LINK_TARGETS_PER_CYCLE`] hinted
/// spaces, committing at most `budget` sources in all.
///
/// A space whose backoff has not elapsed at `now` is skipped. A full write
/// queue or an owner fault backs off that space only; the pass goes on with
/// the next space. A refused pending-space listing with `QueueFull` holds
/// back the whole pass until its retry hint.
async fn run_link_pass(
    port: &dyn SpaceLinkPort,
    events: &dyn StageEvents,
    backoff: &RefCell<SpaceBackoff>,
    budget: usize,
    now: u64,
    stop: &dyn Fn() -> bool,
) -> LinkPassReport {
    let mut report = LinkPassReport::default();
    let Some(targets_limit) = NonZeroUsize::new(SPACE_LINK_TARGETS_PER_CYCLE) else {
        return report;
    };
    if budget == 0 || stop() || !backoff.borrow().phase_due(now) {
        return report;
    }
    let targets = match port.pending_spaces(targets_limit).await {
        Ok(targets) => targets,
        Err(SpaceDerivationPortError::QueueFull { retry_after_ms }) => {
            backoff.borrow_mut().defer_phase(now, retry_after_ms);
            report.queue_full += 1;
            report.max_retry_after_ms = retry_after_ms;
            return report;
        }
        Err(error) => {
            warn!(
                target: "brain_workers::space_link",
                %error,
                "listing spaces with pending links failed; retried next cycle",
            );
            report.faults += 1;
            return report;
        }
    };
    report.more_work = targets.len() >= targets_limit.get();
    let mut pass = PassBudget {
        sources: budget,
        warm_steps: SPACE_LINK_WARM_STEPS_PER_CYCLE,
        stop,
    };
    for target in targets.into_iter().take(targets_limit.get()) {
        if stop() || pass.sources == 0 || pass.warm_steps == 0 {
            report.more_work = true;
            break;
        }
        if !backoff.borrow().space_due(target, now) {
            report.backing_off += 1;
            continue;
        }
        report.spaces += 1;
        match drain_space(port, events, target, &mut pass, &mut report).await {
            SpaceEnd::Drained => backoff.borrow_mut().forget(target),
            SpaceEnd::Paused => {
                backoff.borrow_mut().forget(target);
                report.more_work = true;
            }
            SpaceEnd::Failed(SpaceDerivationPortError::SpaceGone) => {
                backoff.borrow_mut().forget(target)
            }
            SpaceEnd::Failed(SpaceDerivationPortError::QueueFull { retry_after_ms }) => {
                backoff.borrow_mut().queue_full(target, now, retry_after_ms);
                report.queue_full += 1;
                report.max_retry_after_ms = report.max_retry_after_ms.max(retry_after_ms);
            }
            SpaceEnd::Failed(error) => {
                let delay_ms = backoff.borrow_mut().fault(target, now);
                report.faults += 1;
                warn!(
                    target: "brain_workers::space_link",
                    namespace = target.namespace().raw(),
                    space = %target.space().0,
                    %error,
                    retry_after_ms = delay_ms,
                    "space link step failed; the queue and its hint are kept",
                );
            }
        }
    }
    report
}

/// Load, propose and commit one space's queued sources until the queue is
/// found empty or the pass bounds end the turn.
async fn drain_space(
    port: &dyn SpaceLinkPort,
    events: &dyn StageEvents,
    target: SpaceDerivationTarget,
    pass: &mut PassBudget<'_>,
    report: &mut LinkPassReport,
) -> SpaceEnd {
    loop {
        if (pass.stop)() {
            return SpaceEnd::Paused;
        }
        let Some(limit) = NonZeroUsize::new(pass.sources.min(MAX_LINK_SOURCES)) else {
            return SpaceEnd::Paused;
        };
        let mut sources = match port.load(target, limit).await {
            Ok(sources) => sources,
            Err(error) => return SpaceEnd::Failed(error),
        };
        if sources.is_empty() {
            return match port.clear_pending(target).await {
                Ok(cleared) => {
                    report.cleared += usize::from(cleared);
                    SpaceEnd::Drained
                }
                Err(error) => SpaceEnd::Failed(error),
            };
        }
        sources.truncate(limit.get());
        let settled = loop {
            let rows = match port.propose(target, &sources).await {
                Ok(SpaceLinkProposal::Warming { rows }) => rows,
                Ok(SpaceLinkProposal::Planned(planned)) => {
                    let batch = planned.batch();
                    if batch.namespace() != target.namespace()
                        || batch.identity().space() != target.space()
                    {
                        return SpaceEnd::Failed(SpaceDerivationPortError::Refused(
                            "the proposed batch names another space".into(),
                        ));
                    }
                    match port.commit(target, planned).await {
                        Ok(LinkCommit::Committed(settled)) => {
                            report.batches += 1;
                            break settled;
                        }
                        Ok(LinkCommit::Retry) => 0,
                        Err(error) => {
                            report.batches += 1;
                            return SpaceEnd::Failed(error);
                        }
                    }
                }
                Err(error) => return SpaceEnd::Failed(error),
            };
            report.warm_steps += 1;
            report.warm_rows = report.warm_rows.saturating_add(u64::from(rows));
            pass.warm_steps = pass.warm_steps.saturating_sub(1);
            if pass.warm_steps == 0 || (pass.stop)() {
                return SpaceEnd::Paused;
            }
        };
        pass.sources = pass.sources.saturating_sub(sources.len());
        report.settled += settled.len();
        let at = now_unix_nanos();
        for source in &settled {
            for envelope in stage_events(target, source, at) {
                events.publish(envelope);
            }
        }
    }
}

fn now_unix_nanos() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
}

/// Drains the link queues of exact spaces through their owner.
pub struct SpaceLinkWorker {
    config: WorkerConfig,
    port: Rc<dyn SpaceLinkPort>,
    backoff: RefCell<SpaceBackoff>,
    input: flume::Receiver<()>,
    retry_at: std::cell::Cell<Option<Instant>>,
    boot_probed: std::cell::Cell<bool>,
}

impl SpaceLinkWorker {
    pub fn new(port: Rc<dyn SpaceLinkPort>, input: flume::Receiver<()>) -> Self {
        Self {
            config: WorkerConfig::defaults_for(WorkerKind::SpaceLink),
            port,
            input,
            retry_at: std::cell::Cell::new(None),
            boot_probed: std::cell::Cell::new(false),
            backoff: RefCell::new(SpaceBackoff::default()),
        }
    }

    #[must_use]
    pub fn with_config(mut self, config: WorkerConfig) -> Self {
        self.config = config;
        self
    }
}

impl Worker for SpaceLinkWorker {
    fn name(&self) -> &'static str {
        WorkerKind::SpaceLink.name()
    }

    fn kind(&self) -> WorkerKind {
        WorkerKind::SpaceLink
    }

    fn config(&self) -> WorkerConfig {
        self.config.clone()
    }

    fn safety_interval(&self) -> Option<std::time::Duration> {
        Some(std::time::Duration::from_secs(60))
    }

    fn skip_first_tick(&self) -> bool {
        true
    }

    /// Link work recovered from the WAL wakes the worker immediately at boot.
    /// An idle boot waits for a write's link signal or the retry timer.
    fn wait_for_work(&self) -> Pin<Box<dyn Future<Output = ()> + '_>> {
        use futures_lite::FutureExt;

        Box::pin(async move {
            if self.config.batch_size == 0 {
                return std::future::pending().await;
            }
            if !self.boot_probed.get() {
                let listed = self.port.pending_spaces(NonZeroUsize::MIN).await;
                self.boot_probed.set(true);
                if !matches!(&listed, Ok(targets) if targets.is_empty()) {
                    return;
                }
            }
            let signal = async {
                if self.input.recv_async().await.is_err() {
                    std::future::pending().await
                }
            };
            let retry = async {
                match self.retry_at.get() {
                    Some(at) => {
                        glommio::timer::sleep(at.saturating_duration_since(Instant::now())).await
                    }
                    None => std::future::pending().await,
                }
            };
            signal.or(retry).await;
        })
    }

    fn run_cycle<'a>(
        &'a self,
        ctx: &'a WorkerContext,
    ) -> Pin<Box<dyn Future<Output = Result<usize, WorkerError>> + 'a>> {
        Box::pin(async move {
            let started = Instant::now();
            let deadline = CycleDeadline::new(started, self.config.max_runtime);
            let stop = || ctx.is_shutdown() || deadline.expired();
            let report = run_link_pass(
                self.port.as_ref(),
                ctx,
                &self.backoff,
                self.config.batch_size,
                now_unix_nanos(),
                &stop,
            )
            .await;
            let pending = report.more_work
                || report.backing_off > 0
                || report.queue_full > 0
                || report.faults > 0
                || !self.backoff.borrow().phase_due(now_unix_nanos());
            self.retry_at
                .set(pending.then(|| Instant::now() + self.config.interval));
            report.log(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX));
            Ok(report.settled)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::cell::{Cell, RefCell};
    use std::collections::{HashMap, HashSet, VecDeque};
    use std::num::NonZeroUsize;
    use std::rc::Rc;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::time::Duration;

    use brain_core::{MemoryId, NamespaceId, SpaceId};
    use brain_metadata::{
        LinkFailure, LinkStageOutcome, SourceLinks, SpaceLinkBatch, MAX_LINK_SOURCES,
    };
    use brain_ops::EventEnvelope;
    use brain_planner::executor::ResidentSpaceVectors;
    use brain_protocol::shared::enums::{EventType, StageKind, StageOutcome, StagePayload};
    use brain_storage::{NamespaceUuid, SpaceIdentity};
    use futures_lite::future::block_on;

    use super::{
        run_link_pass, LinkCommit, LinkPassReport, LinkSettled, PlannedSpaceLinks, SpaceBackoff,
        SpaceLinkPort, SpaceLinkProposal, SpaceLinkWorker, StageEvents,
    };
    use crate::context::WorkerContext;
    use crate::worker::Worker;
    use crate::workers::space_backoff::FAULT_BACKOFF_BASE_MS;
    use crate::workers::space_derivation::{
        PortFuture, SpaceDerivationPortError, SpaceDerivationTarget,
    };

    const NS: u32 = 7;
    const NOW: u64 = 1_700_000_000_000_000_000;
    const MS: u64 = 1_000_000;

    fn space_a() -> SpaceDerivationTarget {
        SpaceDerivationTarget::new(NamespaceId::from(NS), SpaceId::from([0x5A; 16]))
    }

    fn space_b() -> SpaceDerivationTarget {
        SpaceDerivationTarget::new(NamespaceId::from(NS), SpaceId::from([0x6B; 16]))
    }

    fn mem(slot: u64) -> MemoryId {
        MemoryId::pack(NS, slot, 1)
    }

    fn mems(from: u64, count: u64) -> Vec<MemoryId> {
        (from..from + count).map(mem).collect()
    }

    fn identity(target: SpaceDerivationTarget) -> SpaceIdentity {
        SpaceIdentity::new(
            NamespaceUuid::from_bytes([1; 16]),
            target.space(),
            uuid::Uuid::from_bytes([0x17; 16]),
        )
        .unwrap()
    }

    #[derive(Clone, Debug, PartialEq, Eq)]
    enum Call {
        Pending,
        Load(SpaceDerivationTarget, usize),
        Propose(SpaceDerivationTarget, usize),
        Commit(SpaceDerivationTarget, usize),
        Clear(SpaceDerivationTarget),
    }

    /// An owner holding one link queue and one hint bit per space. A commit
    /// removes its sources from the queue; a clear removes the hint only
    /// when the queue is empty. Scripted errors replace the next answers.
    struct FakePort {
        queues: RefCell<HashMap<SpaceDerivationTarget, VecDeque<MemoryId>>>,
        hinted: RefCell<Vec<SpaceDerivationTarget>>,
        warming: Cell<u32>,
        retry_commits: Cell<bool>,
        pending_errors: RefCell<VecDeque<SpaceDerivationPortError>>,
        commit_errors: RefCell<HashMap<SpaceDerivationTarget, VecDeque<SpaceDerivationPortError>>>,
        calls: RefCell<Vec<Call>>,
    }

    impl FakePort {
        fn new(queues: Vec<(SpaceDerivationTarget, Vec<MemoryId>)>) -> Self {
            Self {
                hinted: RefCell::new(queues.iter().map(|(t, _)| *t).collect()),
                queues: RefCell::new(
                    queues
                        .into_iter()
                        .map(|(t, q)| (t, q.into_iter().collect()))
                        .collect(),
                ),
                warming: Cell::new(0),
                retry_commits: Cell::new(false),
                pending_errors: RefCell::new(VecDeque::new()),
                commit_errors: RefCell::new(HashMap::new()),
                calls: RefCell::new(Vec::new()),
            }
        }

        fn fail_commit(&self, target: SpaceDerivationTarget, error: SpaceDerivationPortError) {
            self.commit_errors
                .borrow_mut()
                .entry(target)
                .or_default()
                .push_back(error);
        }

        fn take_calls(&self) -> Vec<Call> {
            std::mem::take(&mut *self.calls.borrow_mut())
        }

        fn queued(&self, target: SpaceDerivationTarget) -> usize {
            self.queues.borrow().get(&target).map_or(0, VecDeque::len)
        }

        fn is_hinted(&self, target: SpaceDerivationTarget) -> bool {
            self.hinted.borrow().contains(&target)
        }
    }

    impl SpaceLinkPort for FakePort {
        fn pending_spaces(
            &self,
            limit: NonZeroUsize,
        ) -> PortFuture<'_, Vec<SpaceDerivationTarget>> {
            Box::pin(async move {
                self.calls.borrow_mut().push(Call::Pending);
                if let Some(error) = self.pending_errors.borrow_mut().pop_front() {
                    return Err(error);
                }
                Ok(self
                    .hinted
                    .borrow()
                    .iter()
                    .copied()
                    .take(limit.get())
                    .collect())
            })
        }

        fn load(
            &self,
            target: SpaceDerivationTarget,
            limit: NonZeroUsize,
        ) -> PortFuture<'_, Vec<MemoryId>> {
            Box::pin(async move {
                self.calls
                    .borrow_mut()
                    .push(Call::Load(target, limit.get()));
                Ok(self
                    .queues
                    .borrow()
                    .get(&target)
                    .map(|q| q.iter().copied().take(limit.get()).collect())
                    .unwrap_or_default())
            })
        }

        fn propose<'a>(
            &'a self,
            target: SpaceDerivationTarget,
            sources: &'a [MemoryId],
        ) -> PortFuture<'a, SpaceLinkProposal> {
            Box::pin(async move {
                self.calls
                    .borrow_mut()
                    .push(Call::Propose(target, sources.len()));
                if self.warming.get() > 0 {
                    self.warming.set(self.warming.get() - 1);
                    return Ok(SpaceLinkProposal::Warming { rows: 512 });
                }
                let links = sources
                    .iter()
                    .map(|source| SourceLinks::empty(*source).unwrap())
                    .collect();
                let batch =
                    SpaceLinkBatch::new(identity(target), target.namespace(), [9; 16], NOW, links)
                        .unwrap();
                let vectors = ResidentSpaceVectors::new(identity(target), Default::default());
                let revision = vectors.memory_revision().unwrap();
                Ok(SpaceLinkProposal::Planned(PlannedSpaceLinks::new(
                    batch, revision,
                )))
            })
        }

        fn commit(
            &self,
            target: SpaceDerivationTarget,
            planned: PlannedSpaceLinks,
        ) -> PortFuture<'_, LinkCommit<Vec<LinkSettled>>> {
            Box::pin(async move {
                let batch = planned.batch();
                self.calls
                    .borrow_mut()
                    .push(Call::Commit(target, batch.sources().len()));
                if let Some(error) = self
                    .commit_errors
                    .borrow_mut()
                    .get_mut(&target)
                    .and_then(VecDeque::pop_front)
                {
                    return Err(error);
                }
                if self.retry_commits.get() {
                    return Ok(LinkCommit::Retry);
                }
                let committed: HashSet<MemoryId> =
                    batch.sources().iter().map(SourceLinks::source).collect();
                if let Some(queue) = self.queues.borrow_mut().get_mut(&target) {
                    queue.retain(|m| !committed.contains(m));
                }
                Ok(LinkCommit::Committed(
                    batch
                        .sources()
                        .iter()
                        .enumerate()
                        .map(|(at, source)| {
                            let similar = u32::from(at % 2 == 0);
                            LinkSettled::new(
                                source.source(),
                                if similar > 0 {
                                    LinkStageOutcome::Linked
                                } else {
                                    LinkStageOutcome::Empty
                                },
                                similar,
                                LinkStageOutcome::Empty,
                                0,
                            )
                        })
                        .collect(),
                ))
            })
        }

        fn clear_pending(&self, target: SpaceDerivationTarget) -> PortFuture<'_, bool> {
            Box::pin(async move {
                self.calls.borrow_mut().push(Call::Clear(target));
                if self.queued(target) > 0 {
                    return Ok(false);
                }
                let mut hinted = self.hinted.borrow_mut();
                let before = hinted.len();
                hinted.retain(|t| *t != target);
                Ok(hinted.len() < before)
            })
        }
    }

    #[derive(Default)]
    struct Recorded {
        events: RefCell<Vec<EventEnvelope>>,
    }

    impl StageEvents for Recorded {
        fn publish(&self, envelope: EventEnvelope) {
            self.events.borrow_mut().push(envelope);
        }
    }

    impl Recorded {
        fn per_source(&self) -> HashMap<MemoryId, Vec<StageKind>> {
            let mut out: HashMap<MemoryId, Vec<StageKind>> = HashMap::new();
            for event in self.events.borrow().iter() {
                out.entry(event.memory_id)
                    .or_default()
                    .push(event.stage_kind.unwrap());
            }
            out
        }
    }

    fn pass(
        port: &FakePort,
        events: &Recorded,
        backoff: &RefCell<SpaceBackoff>,
        budget: usize,
        now: u64,
    ) -> LinkPassReport {
        block_on(run_link_pass(port, events, backoff, budget, now, &|| false))
    }

    #[test]
    fn drains_a_hinted_space_and_clears_its_hint_after_the_last_commit() {
        let port = FakePort::new(vec![(space_a(), mems(1, 40))]);
        let events = Recorded::default();
        let backoff = RefCell::new(SpaceBackoff::default());

        let report = pass(&port, &events, &backoff, 256, NOW);

        assert_eq!(
            port.take_calls(),
            vec![
                Call::Pending,
                Call::Load(space_a(), MAX_LINK_SOURCES),
                Call::Propose(space_a(), 32),
                Call::Commit(space_a(), 32),
                Call::Load(space_a(), MAX_LINK_SOURCES),
                Call::Propose(space_a(), 8),
                Call::Commit(space_a(), 8),
                Call::Load(space_a(), MAX_LINK_SOURCES),
                Call::Clear(space_a()),
            ],
        );
        assert_eq!(port.queued(space_a()), 0);
        assert!(!port.is_hinted(space_a()));
        assert_eq!((report.settled, report.batches, report.cleared), (40, 2, 1));

        let per_source = events.per_source();
        assert_eq!(per_source.len(), 40);
        for kinds in per_source.values() {
            assert_eq!(kinds, &vec![StageKind::AutoEdge, StageKind::TemporalEdge]);
        }
        for event in events.events.borrow().iter() {
            assert_eq!(event.event_type, EventType::StageCompleted);
            assert_eq!(event.space_id, space_a().space());
        }
        let recorded = events.events.borrow();
        let first = &recorded[0];
        assert_eq!(first.stage_outcome, Some(StageOutcome::Ok));
        assert!(matches!(
            first.stage_payload,
            Some(StagePayload::AutoEdge(p)) if p.edges_written == 1
        ));
    }

    /// The calls one pass makes depend on its budget, never on how much is
    /// queued.
    #[test]
    fn a_pass_commits_at_most_its_budget_whatever_the_queue_holds() {
        let mut seen = Vec::new();
        for queued in [100, 5_000] {
            let port = FakePort::new(vec![
                (space_a(), mems(1, queued)),
                (space_b(), mems(10_000, 5)),
            ]);
            let events = Recorded::default();
            let backoff = RefCell::new(SpaceBackoff::default());

            let report = pass(&port, &events, &backoff, 40, NOW);

            assert_eq!(report.settled, 40);
            assert_eq!(port.queued(space_a()), (queued - 40) as usize);
            assert_eq!(
                port.queued(space_b()),
                5,
                "the budget was spent on the first space"
            );
            assert!(port.is_hinted(space_a()));
            assert_eq!(events.events.borrow().len(), 80);
            seen.push(port.take_calls());
        }
        assert_eq!(seen[0], seen[1]);
        assert_eq!(
            seen[0],
            vec![
                Call::Pending,
                Call::Load(space_a(), 32),
                Call::Propose(space_a(), 32),
                Call::Commit(space_a(), 32),
                Call::Load(space_a(), 8),
                Call::Propose(space_a(), 8),
                Call::Commit(space_a(), 8),
            ],
        );
    }

    #[test]
    fn warming_answers_are_bounded_per_pass() {
        let port = FakePort::new(vec![(space_a(), mems(1, 3))]);
        port.warming.set(100);
        let events = Recorded::default();
        let backoff = RefCell::new(SpaceBackoff::default());

        let report = pass(&port, &events, &backoff, 256, NOW);

        assert_eq!(report.warm_steps, super::SPACE_LINK_WARM_STEPS_PER_CYCLE);
        assert_eq!(report.settled, 0);
        assert!(port.is_hinted(space_a()));
        assert!(events.events.borrow().is_empty());
    }

    #[test]
    fn link_revision_retries_share_the_warming_budget() {
        let budget = super::SPACE_LINK_WARM_STEPS_PER_CYCLE;
        for size in [3, 100] {
            let port = FakePort::new(vec![(space_a(), mems(1, size)), (space_b(), mems(101, 1))]);
            port.warming.set(1);
            port.retry_commits.set(true);
            let events = Recorded::default();
            let backoff = RefCell::new(SpaceBackoff::default());

            let report = pass(&port, &events, &backoff, 256, NOW);
            let calls = port.take_calls();

            assert_eq!(report.warm_steps, budget);
            assert_eq!(report.warm_rows, 512);
            assert_eq!(report.batches, 0);
            assert_eq!(report.settled, 0);
            assert_eq!(port.queued(space_a()), size as usize);
            assert_eq!(port.queued(space_b()), 1);
            assert!(port.is_hinted(space_b()));
            assert!(port.is_hinted(space_a()));
            assert!(events.events.borrow().is_empty());
            assert_eq!(
                calls
                    .iter()
                    .filter(|call| matches!(call, Call::Propose(..)))
                    .count(),
                budget
            );
            assert_eq!(
                calls
                    .iter()
                    .filter(|call| matches!(call, Call::Commit(..)))
                    .count(),
                budget - 1
            );
            assert_eq!(
                calls
                    .iter()
                    .filter(|call| matches!(call, Call::Load(..)))
                    .count(),
                1
            );
            assert!(!calls.iter().any(|call| matches!(call, Call::Clear(..))));
        }
    }

    #[test]
    fn a_full_queue_backs_off_that_space_only() {
        let port = FakePort::new(vec![(space_a(), mems(1, 3)), (space_b(), mems(100, 2))]);
        port.fail_commit(
            space_a(),
            SpaceDerivationPortError::QueueFull {
                retry_after_ms: 500,
            },
        );
        let events = Recorded::default();
        let backoff = RefCell::new(SpaceBackoff::default());

        let report = pass(&port, &events, &backoff, 256, NOW);
        assert_eq!((report.queue_full, report.max_retry_after_ms), (1, 500));
        assert_eq!(port.queued(space_a()), 3);
        assert!(port.is_hinted(space_a()));
        assert_eq!(
            port.queued(space_b()),
            0,
            "the other space drains in the same pass"
        );
        assert!(!port.is_hinted(space_b()));
        assert!(events.per_source().keys().all(|m| mems(100, 2).contains(m)));
        port.take_calls();

        // Before the retry hint has passed the space is not reached at all.
        let report = pass(&port, &events, &backoff, 256, NOW + 499 * MS);
        assert_eq!(report.backing_off, 1);
        assert_eq!(port.take_calls(), vec![Call::Pending]);

        // Once it has, the space drains.
        let report = pass(&port, &events, &backoff, 256, NOW + 500 * MS);
        assert_eq!((report.settled, report.cleared), (3, 1));
        assert!(!port.is_hinted(space_a()));
    }

    #[test]
    fn the_hint_survives_a_failed_commit_and_the_space_retries_after_its_backoff() {
        let port = FakePort::new(vec![(space_a(), mems(1, 3))]);
        port.fail_commit(
            space_a(),
            SpaceDerivationPortError::Unavailable("lane faulted".into()),
        );
        let events = Recorded::default();
        let backoff = RefCell::new(SpaceBackoff::default());

        let report = pass(&port, &events, &backoff, 256, NOW);
        assert_eq!((report.faults, report.settled, report.cleared), (1, 0, 0));
        assert_eq!(
            port.take_calls(),
            vec![
                Call::Pending,
                Call::Load(space_a(), MAX_LINK_SOURCES),
                Call::Propose(space_a(), 3),
                Call::Commit(space_a(), 3),
            ],
            "no clear follows a failed commit",
        );
        assert!(port.is_hinted(space_a()));
        assert_eq!(port.queued(space_a()), 3);
        assert!(events.events.borrow().is_empty());

        let base = u64::from(FAULT_BACKOFF_BASE_MS) * MS;
        pass(&port, &events, &backoff, 256, NOW + base - 1);
        assert_eq!(port.take_calls(), vec![Call::Pending]);

        let report = pass(&port, &events, &backoff, 256, NOW + base);
        assert_eq!((report.settled, report.cleared), (3, 1));
        assert!(!port.is_hinted(space_a()));
        assert_eq!(events.events.borrow().len(), 6);
    }

    #[test]
    fn recovered_link_work_wakes_the_first_wait() {
        let hinted = FakePort::new(vec![(space_a(), mems(1, 1))]);
        let unavailable = FakePort::new(vec![]);
        unavailable
            .pending_errors
            .borrow_mut()
            .push_back(SpaceDerivationPortError::QueueFull { retry_after_ms: 50 });

        block_on(async {
            for port in [hinted, unavailable] {
                let port = Rc::new(port);
                let (_tx, rx) = flume::bounded(1);
                let worker = SpaceLinkWorker::new(port.clone(), rx);
                assert_eq!(
                    futures_lite::future::poll_once(worker.wait_for_work()).await,
                    Some(()),
                    "a pending space or a probe error must wake the first wait"
                );
                assert_eq!(port.take_calls(), vec![Call::Pending]);
            }
        });
    }

    #[test]
    fn idle_boot_waits_for_a_link_signal() {
        let port = Rc::new(FakePort::new(vec![]));
        let (tx, rx) = flume::bounded(1);
        let worker = SpaceLinkWorker::new(port.clone(), rx);
        glommio::LocalExecutor::default().run(async {
            for _ in 0..2 {
                assert!(glommio::timer::timeout(Duration::from_millis(50), async {
                    worker.wait_for_work().await;
                    Ok(())
                })
                .await
                .is_err());
            }
            assert_eq!(port.take_calls(), vec![Call::Pending]);

            tx.send(()).unwrap();
            assert_eq!(
                futures_lite::future::poll_once(worker.wait_for_work()).await,
                Some(())
            );
        });
    }

    #[test]
    fn no_pending_work_makes_no_owner_calls() {
        let port = FakePort::new(Vec::new());
        let events = Recorded::default();
        let backoff = RefCell::new(SpaceBackoff::default());

        let report = pass(&port, &events, &backoff, 256, NOW);
        assert_eq!(report, LinkPassReport::default());
        assert_eq!(port.take_calls(), vec![Call::Pending]);

        // A zero budget, a stop request or a held-back pass reach nothing.
        pass(&port, &events, &backoff, 0, NOW);
        block_on(run_link_pass(&port, &events, &backoff, 256, NOW, &|| true));
        port.pending_errors
            .borrow_mut()
            .push_back(SpaceDerivationPortError::QueueFull { retry_after_ms: 50 });
        pass(&port, &events, &backoff, 256, NOW);
        assert_eq!(port.take_calls(), vec![Call::Pending]);
        pass(&port, &events, &backoff, 256, NOW + 49 * MS);
        assert!(port.take_calls().is_empty());
        assert!(events.events.borrow().is_empty());
    }

    #[test]
    fn stage_outcomes_follow_edges_written_and_only_an_oversized_space_fails() {
        let target = space_a();
        let cases = [
            (LinkStageOutcome::Linked, 2, StageOutcome::Ok),
            (LinkStageOutcome::Linked, 0, StageOutcome::Empty),
            (LinkStageOutcome::Empty, 0, StageOutcome::Empty),
            (
                LinkStageOutcome::Failed(LinkFailure::NoVector),
                0,
                StageOutcome::Empty,
            ),
            (
                LinkStageOutcome::Failed(LinkFailure::Disabled),
                0,
                StageOutcome::Empty,
            ),
            (
                LinkStageOutcome::Failed(LinkFailure::SpaceTooLarge),
                0,
                StageOutcome::Failed,
            ),
        ];
        for (outcome, written, wire) in cases {
            let settled = LinkSettled::new(mem(1), outcome, written, outcome, written);
            let [auto, temporal] = super::stage_events(target, &settled, NOW);
            assert_eq!(auto.stage_outcome, Some(wire));
            assert_eq!(temporal.stage_outcome, Some(wire));
            assert_eq!(auto.stage_kind, Some(StageKind::AutoEdge));
            assert_eq!(temporal.stage_kind, Some(StageKind::TemporalEdge));
            assert_eq!(auto.space_id, target.space());
            assert!(matches!(
                temporal.stage_payload,
                Some(StagePayload::TemporalEdge(p)) if p.edges_written == written
            ));
        }
    }

    struct ZeroDispatcher;
    impl brain_embed::Dispatcher for ZeroDispatcher {
        fn embed<'a>(&'a self, _text: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move { Ok([0.0_f32; brain_embed::VECTOR_DIM]) })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move { Ok(vec![[0.0_f32; brain_embed::VECTOR_DIM]; texts.len()]) })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0u8; 16]
        }
    }

    /// Settling a batch appends one record, the link commit, whatever the
    /// number of sources it settles. Each settled source's two stage events
    /// reach the shard's bus as soon as the commit answers, with no further
    /// log append or wait between them.
    #[test]
    fn settled_sources_publish_stage_events_without_wal_records() {
        let dir = tempfile::tempdir().unwrap();
        let fixture = crate::test_support::shard_fixture_with_open_stores(
            dir.path(),
            Arc::new(ZeroDispatcher),
            3,
        );
        let ctx = WorkerContext {
            ops: Rc::new(
                brain_ops::test_support::ops_context_for_tests_owning_tempdir(fixture.executor),
            ),
            shutdown: Arc::new(AtomicBool::new(false)),
        };
        for queued in [1, 40] {
            let mut bus = ctx.ops.events.receiver();
            let port = FakePort::new(vec![(space_a(), mems(1, queued))]);
            let backoff = RefCell::new(SpaceBackoff::default());

            let report = block_on(run_link_pass(&port, &ctx, &backoff, 256, NOW, &|| false));

            let commits = port
                .take_calls()
                .into_iter()
                .filter(|call| matches!(call, Call::Commit(..)))
                .count();
            assert_eq!(commits, report.batches, "one record per committed batch");
            assert_eq!(report.batches, (queued as usize).div_ceil(MAX_LINK_SOURCES));
            assert_eq!(report.settled, queued as usize);

            let mut per_source: HashMap<MemoryId, Vec<StageKind>> = HashMap::new();
            while let Ok(event) = bus.try_recv() {
                assert_eq!(event.event_type, EventType::StageCompleted);
                assert_eq!(event.space_id, space_a().space());
                per_source
                    .entry(event.memory_id)
                    .or_default()
                    .push(event.stage_kind.unwrap());
            }
            assert_eq!(per_source.len(), queued as usize);
            for kinds in per_source.values() {
                assert_eq!(kinds, &vec![StageKind::AutoEdge, StageKind::TemporalEdge]);
            }
        }
    }
}
