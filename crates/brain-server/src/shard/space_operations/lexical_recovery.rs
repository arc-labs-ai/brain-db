//! Publishing the pending lexical changes of a space's records.
//!
//! Every committed change the space's statement documents must follow — a
//! derivation's statements, a directly asserted fact, a superseding edit's
//! new fact, a graph write's documents, a FORGET, a restore — stays pending
//! in the generation's records until it is published. A derivation's statements are
//! published inside its own lane job. Every pending change is published, in
//! commit order and as a job on the space's lane:
//!
//! - when its generation is admitted (the space is opened or made resident
//!   again), so a change the process did not live to publish is published;
//! - when a write that changed the space's statement documents is applied;
//! - when the statement indexer announces it committed a batch or resumed a
//!   space, for every resident generation with a publication that failed in
//!   this process.
//!
//! One page of changes is published as one statement publication. A lane
//! job dispatches it to the statement indexer; once the indexer has made it
//! searchable, a second lane job closes its changes. The space's foreground
//! writes are served while the indexer commits the page and between pages,
//! so a slow index commit never holds the space's lane.
//!
//! A publication consumes one attempt of each of its changes only when it
//! was refused, or could not be projected, written or completed. One the
//! statement indexer did not take (stopped, the space's writer away from it,
//! the acknowledgement lost) consumes none; nor does a retry the lane
//! refuses. Both stay marked for the indexer's next announcement. A change
//! is abandoned only after its last refused attempt, logged and counted.
//!
//! One recovery runs per generation at a time; a trigger while it runs is
//! coalesced into one more run after it, so triggers never race each other
//! for the same changes.
//!
//! A graceful close finishes every recovery triggered before it, the
//! triggers not yet started included, before the space lanes close: a change
//! a write left pending is published by the process that applied it, and the
//! next admission finds nothing a clean stop left behind. Triggers after the
//! close began are dropped.
//!
//! The work is proportional to the space's pending changes; a generation
//! with none reads one empty range, takes no lane job and publishes nothing.

use std::collections::HashMap;
use std::num::NonZeroUsize;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Weak};

use brain_metadata::PendingLexicalChange;
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;
use tracing::Instrument;

use super::registry::{ContinuationRefusal, ResidentIdentity, Slot, SlotKey};
use super::{
    LaneJob, LexicalPage, OpError, PublicationFailure, SpaceOperations, TrackedStatements,
};

/// Pending changes one recovery page reads: as many facts as one
/// statement publication writes. The publication's bounds may end the page
/// before the last change read; the next page starts after the last change
/// published.
pub const RECOVERY_PAGE: usize =
    brain_metadata::MAX_DERIVATIONS_PER_RECORD * brain_metadata::MAX_DERIVED_STATEMENTS;

/// Resident generations awaiting their recovery, the generations with a
/// publication the indexer has yet to take, and the generations whose
/// recovery is running. Each holds at most one entry per resident
/// generation. Counts the changes abandoned after their last attempt.
pub struct LexicalRecovery {
    state: Mutex<State>,
    abandoned: AtomicU64,
    /// Disconnects once the close has begun and every running recovery has
    /// ended.
    settled: flume::Receiver<()>,
}

#[derive(Default)]
struct State {
    pending: HashMap<SpaceIdentity, Admission>,
    failed: HashMap<SpaceIdentity, SlotKey>,
    /// One recovery runs per generation at a time. A trigger while it runs
    /// is kept here, the latest one only, and runs once it ends.
    running: HashMap<SpaceIdentity, Option<Admission>>,
    /// Held by every running recovery; dropped when the close begins.
    recovering: Option<flume::Sender<()>>,
    wake: Option<flume::Sender<()>>,
    stopped: bool,
    #[cfg(test)]
    finished: usize,
}

struct Admission {
    key: SlotKey,
    identity: ResidentIdentity<LaneJob>,
    span: tracing::Span,
}

/// A started recovery. It holds the close open until it ends.
struct Recovery {
    admission: Admission,
    _running: flume::Sender<()>,
}

impl State {
    /// Start a recovery of `admission`'s generation unless one is running;
    /// a running one takes `admission` up once it ends. Nothing starts once
    /// the close has begun.
    fn begin(&mut self, admission: Admission) -> Option<Recovery> {
        let running = self.recovering.clone()?;
        let space = admission.identity.space();
        match self.running.get_mut(&space) {
            Some(next) => {
                *next = Some(admission);
                None
            }
            None => {
                self.running.insert(space, None);
                Some(Recovery {
                    admission,
                    _running: running,
                })
            }
        }
    }

    /// Start every queued recovery.
    fn start_pending(&mut self) -> Vec<Recovery> {
        let pending: Vec<_> = self
            .pending
            .drain()
            .map(|(_, admission)| admission)
            .collect();
        pending
            .into_iter()
            .filter_map(|admission| self.begin(admission))
            .collect()
    }
}

impl LexicalRecovery {
    pub fn new(max_resident: NonZeroUsize) -> Self {
        let (recovering, settled) = flume::bounded(0);
        Self {
            state: Mutex::new(State {
                pending: HashMap::with_capacity(max_resident.get()),
                failed: HashMap::with_capacity(max_resident.get()),
                running: HashMap::with_capacity(max_resident.get()),
                recovering: Some(recovering),
                ..State::default()
            }),
            abandoned: AtomicU64::new(0),
            settled,
        }
    }

    /// Start recovering admitted generations for `owner`. Admissions before
    /// the first bind are recovered at once.
    pub fn bind(&self, owner: &Arc<SpaceOperations>) {
        let mut state = self.state.lock();
        if state.wake.is_some() || state.stopped {
            return;
        }
        let (notify, wake) = flume::bounded(1);
        if !state.pending.is_empty() && notify.try_send(()).is_err() {
            tracing::debug!("lexical recovery wake already pending");
        }
        state.wake = Some(notify);
        drop(state);
        let ready = owner.lexical.statement_ready().map(|ready| ready.watch());
        let owner = Arc::downgrade(owner);
        if let Some(ready) = ready {
            glommio::spawn_local(retry_when_ready(owner.clone(), ready).in_current_span()).detach();
        }
        glommio::spawn_local(dispatch(owner, wake).in_current_span()).detach();
    }

    /// Close: start every queued recovery, and return once every running
    /// recovery of `owner`'s generations has ended, while their lanes still
    /// take jobs. Triggers after the close began are dropped.
    pub async fn close(&self, owner: &Arc<SpaceOperations>) {
        let started = {
            let mut state = self.state.lock();
            if state.stopped {
                return;
            }
            state.stopped = true;
            state.wake = None;
            state.failed.clear();
            let started = state.start_pending();
            state.recovering = None;
            started
        };
        spawn_recoveries(Arc::downgrade(owner), started);
        // Nothing is sent: the last running recovery ending disconnects it.
        match self.settled.recv_async().await {
            Ok(()) | Err(flume::RecvError::Disconnected) => {}
        }
    }

    pub fn admitted(&self, key: SlotKey, identity: ResidentIdentity<LaneJob>) {
        self.queue(key, identity);
    }

    /// A write applied to the resident generation left pending lexical
    /// changes of its own.
    pub fn changed(&self, key: SlotKey, identity: ResidentIdentity<LaneJob>) {
        self.queue(key, identity);
    }

    fn queue(&self, key: SlotKey, identity: ResidentIdentity<LaneJob>) {
        let mut state = self.state.lock();
        if state.stopped {
            return;
        }
        let space = identity.space();
        state.failed.remove(&space);
        state.pending.insert(
            space,
            Admission {
                key,
                identity,
                span: tracing::Span::current(),
            },
        );
        if let Some(notify) = &state.wake {
            match notify.try_send(()) {
                Ok(()) | Err(flume::TrySendError::Full(())) => {}
                Err(flume::TrySendError::Disconnected(())) => {
                    tracing::debug!("lexical recovery dispatcher stopped");
                }
            }
        }
    }

    pub fn withdrawn(&self, space: SpaceIdentity) {
        let mut state = self.state.lock();
        state.pending.remove(&space);
        state.failed.remove(&space);
        if let Some(next) = state.running.get_mut(&space) {
            *next = None;
        }
    }

    /// A publication of `space`, the space `key` names, did not complete and
    /// its changes stay pending: the statement indexer's next announcement
    /// publishes them again.
    pub fn awaits_indexer(&self, space: SpaceIdentity, key: SlotKey) {
        let mut state = self.state.lock();
        if !state.stopped {
            state.failed.insert(space, key);
        }
    }

    /// Recoveries that ran to their end, for tests that wait on one.
    #[cfg(test)]
    pub fn finished(&self) -> usize {
        self.state.lock().finished
    }

    /// `changes` failed their last attempt with no write waiting on them.
    pub fn abandoned(&self, changes: u64) {
        self.abandoned.fetch_add(changes, Ordering::Relaxed);
    }

    /// Changes abandoned after their last attempt since the process started.
    pub fn abandoned_total(&self) -> u64 {
        self.abandoned.load(Ordering::Relaxed)
    }

    fn begin(&self, admission: Admission) -> Option<Recovery> {
        self.state.lock().begin(admission)
    }

    /// End the running recovery of `space`: the trigger that arrived while it
    /// ran, which runs next, or `None` when the recovery is over.
    fn end(&self, space: SpaceIdentity) -> Option<Admission> {
        let mut state = self.state.lock();
        let next = state.running.get_mut(&space).and_then(Option::take);
        if next.is_none() {
            state.running.remove(&space);
        }
        next
    }

    fn take_failed(&self) -> Vec<(SpaceIdentity, SlotKey)> {
        self.state.lock().failed.drain().collect()
    }

    fn start_pending(&self) -> Vec<Recovery> {
        self.state.lock().start_pending()
    }
}

fn spawn_recoveries(owner: Weak<SpaceOperations>, started: Vec<Recovery>) {
    for recovery in started {
        let span = recovery.admission.span.clone();
        glommio::spawn_local(recover(owner.clone(), recovery).instrument(span)).detach();
    }
}

async fn dispatch(owner: Weak<SpaceOperations>, wake: flume::Receiver<()>) {
    while wake.recv_async().await.is_ok() {
        let Some(operations) = owner.upgrade() else {
            return;
        };
        let started = operations.lexical_recovery.start_pending();
        drop(operations);
        spawn_recoveries(owner.clone(), started);
    }
}

/// On each announcement of the statement indexer, publish again the open
/// publications of every resident generation whose publication failed.
async fn retry_when_ready(
    owner: Weak<SpaceOperations>,
    mut ready: tokio::sync::watch::Receiver<u64>,
) {
    while ready.changed().await.is_ok() {
        let Some(operations) = owner.upgrade() else {
            return;
        };
        let failed = operations.lexical_recovery.take_failed();
        let mut retries = Vec::with_capacity(failed.len());
        for (space, key) in failed {
            let identity = operations
                .registry
                .slot(key)
                .and_then(|slot| super::SpaceRegistry::resident_identity(&slot))
                .filter(|identity| identity.space() == space);
            match identity {
                Some(identity) => retries.extend(operations.lexical_recovery.begin(Admission {
                    key,
                    identity,
                    span: tracing::Span::current(),
                })),
                None => tracing::debug!(
                    space_id = %space.space().0,
                    "failed lexical publication left residency; its next admission retries it",
                ),
            }
        }
        drop(operations);
        for retry in retries {
            glommio::spawn_local(recover(owner.clone(), retry).in_current_span()).detach();
        }
    }
}

/// Publish a resident generation's pending changes, one page at a time,
/// until none remain or the generation is no longer resident; then once more
/// for each trigger that arrived meanwhile, the latest only.
async fn recover(owner: Weak<SpaceOperations>, recovery: Recovery) {
    let Recovery {
        mut admission,
        _running,
    } = recovery;
    let space = admission.identity.space();
    loop {
        publish_open(&owner, &admission).await;
        let Some(operations) = owner.upgrade() else {
            return;
        };
        match operations.lexical_recovery.end(space) {
            Some(next) => admission = next,
            None => break,
        }
    }
    #[cfg(test)]
    if let Some(operations) = owner.upgrade() {
        operations.lexical_recovery.state.lock().finished += 1;
    }
}

async fn publish_open(owner: &Weak<SpaceOperations>, admission: &Admission) {
    if !holds_open(owner, admission).await {
        return;
    }
    let mut after = None;
    loop {
        let dispatched = on_lane(owner, admission, |reply| LexicalWork::Dispatch {
            after,
            reply,
        })
        .await;
        let (page, tracked) = match dispatched {
            Some(Ok(Some(dispatched))) => dispatched,
            Some(Ok(None)) | None => return,
            Some(Err(failure)) => return stopped(owner, admission, &failure),
        };
        let next = page.next;
        let searchable = tracked.searchable().await;
        let settled = on_lane(owner, admission, |reply| LexicalWork::Settle {
            page,
            searchable,
            reply,
        })
        .await;
        match settled {
            Some(Ok(())) => {}
            None => return,
            Some(Err(failure)) => return stopped(owner, admission, &failure),
        }
        match next {
            Some(last) => after = Some(last),
            None => return,
        }
    }
}

/// Run one step of `admission`'s recovery as a job on its lane and answer
/// its result; `None` when the lane refused the job or dropped it.
async fn on_lane<T>(
    owner: &Weak<SpaceOperations>,
    admission: &Admission,
    work: impl FnOnce(tokio::sync::oneshot::Sender<T>) -> LexicalWork,
) -> Option<T> {
    let operations = owner.upgrade()?;
    let (reply, answer) = tokio::sync::oneshot::channel();
    let step = LexicalStep {
        identity: admission.identity.space(),
        work: work(reply),
    };
    let admitted = operations
        .registry
        .continue_resident(
            admission.key,
            &admission.identity,
            LaneJob::Lexical(step),
            super::write_pipeline::WritePipelineStart::new(Arc::clone(&operations), admission.key),
        )
        .await;
    drop(operations);
    match admitted {
        Ok(()) => answer.await.ok(),
        Err(ContinuationRefusal::Stale) => None,
        Err(ContinuationRefusal::Backpressure(refusal)) => {
            if let Some(operations) = owner.upgrade() {
                operations
                    .lexical_recovery
                    .awaits_indexer(admission.identity.space(), admission.key);
            }
            tracing::warn!(
                space_id = %admission.identity.space().space().0,
                retry_after_ms = refusal.retry_after_ms().get(),
                "lexical publication recovery refused by a full lane; the indexer's next \
                 announcement or the space's next admission publishes its pending changes",
            );
            None
        }
    }
}

/// The recovery of `admission`'s generation stopped on `failure`; the
/// indexer's next announcement or the space's next admission resumes it.
fn stopped(owner: &Weak<SpaceOperations>, admission: &Admission, failure: &PublicationFailure) {
    if let Some(operations) = owner.upgrade() {
        operations
            .lexical_recovery
            .awaits_indexer(admission.identity.space(), admission.key);
    }
    tracing::debug!(
        space_id = %admission.identity.space().space().0,
        %failure,
        "lexical publication recovery stopped; the indexer's next announcement or \
         the space's next admission resumes it",
    );
}

/// Whether the resident generation holds a pending change, read off its
/// lane. A generation with none takes no lane job and changes no lane
/// counter. A generation whose records cannot be read now is marked failed,
/// so the indexer's next announcement checks it again.
async fn holds_open(owner: &Weak<SpaceOperations>, admission: &Admission) -> bool {
    let Some(operations) = owner.upgrade() else {
        return false;
    };
    let space = admission.identity.space();
    let Some(published) = operations
        .registry
        .resident(admission.key)
        .filter(|published| published.identity() == space)
    else {
        return false;
    };
    match operations
        .pending_lexical_changes(published, None, Lsn(u64::MAX), 1)
        .await
    {
        Ok(open) => !open.is_empty(),
        Err(error) => {
            operations
                .lexical_recovery
                .awaits_indexer(space, admission.key);
            tracing::debug!(
                space_id = %space.space().0,
                %error,
                "pending lexical changes could not be read; the indexer's next \
                 announcement checks them again",
            );
            false
        }
    }
}

/// One step of a resident generation's recovery, run on its lane.
pub struct LexicalStep {
    identity: SpaceIdentity,
    work: LexicalWork,
}

/// A page's publication holds the lane only to be dispatched and to be
/// settled: the space's writes are served while the statement indexer makes
/// it searchable.
enum LexicalWork {
    /// Dispatch the page of pending changes after `after`. Answers the page
    /// and its publication, `None` when nothing is pending.
    Dispatch {
        after: Option<PendingLexicalChange>,
        reply: tokio::sync::oneshot::Sender<DispatchAnswer>,
    },
    /// Close the dispatched page's changes with what its publication
    /// answered.
    Settle {
        page: LexicalPage,
        searchable: Result<(), PublicationFailure>,
        reply: tokio::sync::oneshot::Sender<Result<(), PublicationFailure>>,
    },
}

type DispatchAnswer = Result<Option<(LexicalPage, TrackedStatements)>, PublicationFailure>;

impl LexicalStep {
    pub async fn run(self, owner: Arc<SpaceOperations>, key: SlotKey, slot: Arc<Slot<LaneJob>>) {
        let published = slot
            .published()
            .filter(|published| published.identity() == self.identity);
        let delivered = match (self.work, published) {
            (LexicalWork::Dispatch { after, reply }, Some(published)) => reply
                .send(
                    owner
                        .dispatch_pending_lexical(key, published, after, Lsn(u64::MAX))
                        .await,
                )
                .is_ok(),
            (LexicalWork::Dispatch { reply, .. }, None) => reply.send(Ok(None)).is_ok(),
            (
                LexicalWork::Settle {
                    page,
                    searchable,
                    reply,
                },
                Some(published),
            ) => reply
                .send(
                    owner
                        .settle_lexical_page(key, published, page, searchable)
                        .await,
                )
                .is_ok(),
            // The generation left residency: its changes stay pending for
            // its next admission.
            (LexicalWork::Settle { reply, .. }, None) => reply.send(Ok(())).is_ok(),
        };
        if !delivered {
            tracing::debug!("lexical recovery receiver closed");
        }
    }

    pub fn refuse(self, refusal: OpError) {
        tracing::debug!(error = %refusal, "lexical recovery refused by lane");
    }
}
