//! Publishing the pending lexical changes of a space's records.
//!
//! Every pending lexical change, including a derivation's statements, is
//! published off the space's write lane in commit order. One page takes one
//! statement-index commit. The lane dispatches the page and later settles it.
//! Writes continue while the statement indexer makes the page searchable.
//! The next page takes changes committed during the previous publication,
//! up to one page, so index commits coalesce under load without a timer.
//!
//! A write that leaves changes, a generation's admission, or an indexer
//! announcement for a deferred or failed publication triggers the publisher.
//! One run per generation drains the pending changes. Triggers during a run
//! coalesce into one further run.
//!
//! A refused, unprojectable, unwritable or unrecordable publication consumes
//! an attempt per change when the failure can be recorded. A publication the
//! indexer did not take or the lane refused consumes none and waits for the
//! indexer's next announcement. Exhausted changes fail their obligations or
//! are abandoned when no write is waiting on them.
//!
//! Graceful close finishes runs triggered before close while the lanes still
//! take jobs. A generation with nothing pending takes no lane job.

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

/// Pending changes one page reads: as many facts as one
/// statement publication writes. The publication's bounds may end the page
/// before the last change read; the next page starts after the last change
/// published.
pub const PUBLICATION_PAGE: usize =
    brain_metadata::MAX_DERIVATIONS_PER_RECORD * brain_metadata::MAX_DERIVED_STATEMENTS;

/// Resident generations awaiting their publication run, the generations with a
/// publication the indexer has yet to take, and the generations whose
/// publication run is running. Each holds at most one entry per resident
/// generation. Counts the changes abandoned after their last attempt.
pub struct LexicalPublisher {
    state: Mutex<State>,
    abandoned: AtomicU64,
    /// Disconnects once the close has begun and every run has ended.
    settled: flume::Receiver<()>,
}

#[derive(Default)]
struct State {
    pending: HashMap<SpaceIdentity, Admission>,
    failed: HashMap<SpaceIdentity, SlotKey>,
    /// One run per generation. A trigger while it runs
    /// is kept here, the latest one only, and runs once it ends.
    running: HashMap<SpaceIdentity, Option<Admission>>,
    /// Held by every running publication run; dropped when the close begins.
    run_guard: Option<flume::Sender<()>>,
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

/// A started publication run. It holds the close open until it ends.
struct PublicationRun {
    admission: Admission,
    _running: flume::Sender<()>,
}

impl State {
    /// Start a publication run of `admission`'s generation unless one is running;
    /// a running one takes `admission` up once it ends. Nothing starts once
    /// the close has begun.
    fn begin(&mut self, admission: Admission) -> Option<PublicationRun> {
        let running = self.run_guard.clone()?;
        let space = admission.identity.space();
        match self.running.get_mut(&space) {
            Some(next) => {
                *next = Some(admission);
                None
            }
            None => {
                self.running.insert(space, None);
                Some(PublicationRun {
                    admission,
                    _running: running,
                })
            }
        }
    }

    /// Start every queued publication run.
    fn start_pending(&mut self) -> Vec<PublicationRun> {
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

impl LexicalPublisher {
    pub fn new(max_resident: NonZeroUsize) -> Self {
        let (run_guard, settled) = flume::bounded(0);
        Self {
            state: Mutex::new(State {
                pending: HashMap::with_capacity(max_resident.get()),
                failed: HashMap::with_capacity(max_resident.get()),
                running: HashMap::with_capacity(max_resident.get()),
                run_guard: Some(run_guard),
                ..State::default()
            }),
            abandoned: AtomicU64::new(0),
            settled,
        }
    }

    /// Start publishing for `owner`'s admitted generations, including those
    /// admitted before the first bind.
    pub fn bind(&self, owner: &Arc<SpaceOperations>) {
        let mut state = self.state.lock();
        if state.wake.is_some() || state.stopped {
            return;
        }
        let (notify, wake) = flume::bounded(1);
        if !state.pending.is_empty() && notify.try_send(()).is_err() {
            tracing::debug!("lexical publisher wake already pending");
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

    /// Close: start every queued publication run, and return once every running
    /// publication run of `owner`'s generations has ended, while their lanes still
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
            state.run_guard = None;
            started
        };
        spawn_runs(Arc::downgrade(owner), started);
        // Nothing is sent: the last running publication run ending disconnects it.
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
                    tracing::debug!("lexical publisher dispatcher stopped");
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

    fn begin(&self, admission: Admission) -> Option<PublicationRun> {
        self.state.lock().begin(admission)
    }

    /// End the publication run of `space`: the trigger that arrived while it
    /// ran, which runs next, or `None` when the run is over.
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

    fn start_pending(&self) -> Vec<PublicationRun> {
        self.state.lock().start_pending()
    }
}

fn spawn_runs(owner: Weak<SpaceOperations>, started: Vec<PublicationRun>) {
    for run in started {
        let span = run.admission.span.clone();
        glommio::spawn_local(publish(owner.clone(), run).instrument(span)).detach();
    }
}

async fn dispatch(owner: Weak<SpaceOperations>, wake: flume::Receiver<()>) {
    while wake.recv_async().await.is_ok() {
        let Some(operations) = owner.upgrade() else {
            return;
        };
        let started = operations.lexical_publisher.start_pending();
        drop(operations);
        spawn_runs(owner.clone(), started);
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
        let failed = operations.lexical_publisher.take_failed();
        let mut retries = Vec::with_capacity(failed.len());
        for (space, key) in failed {
            let identity = operations
                .registry
                .slot(key)
                .and_then(|slot| super::SpaceRegistry::resident_identity(&slot))
                .filter(|identity| identity.space() == space);
            match identity {
                Some(identity) => retries.extend(operations.lexical_publisher.begin(Admission {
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
            glommio::spawn_local(publish(owner.clone(), retry).in_current_span()).detach();
        }
    }
}

/// Publish a resident generation's pending changes, one page at a time,
/// until none remain or the generation is no longer resident; then once more
/// for each trigger that arrived meanwhile, the latest only.
async fn publish(owner: Weak<SpaceOperations>, run: PublicationRun) {
    let PublicationRun {
        mut admission,
        _running,
    } = run;
    let space = admission.identity.space();
    loop {
        publish_open(&owner, &admission).await;
        let Some(operations) = owner.upgrade() else {
            return;
        };
        match operations.lexical_publisher.end(space) {
            Some(next) => admission = next,
            None => break,
        }
    }
    #[cfg(test)]
    if let Some(operations) = owner.upgrade() {
        operations.lexical_publisher.state.lock().finished += 1;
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

/// Run one step of `admission`'s publication as a job on its lane and answer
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
                    .lexical_publisher
                    .awaits_indexer(admission.identity.space(), admission.key);
            }
            tracing::warn!(
                space_id = %admission.identity.space().space().0,
                retry_after_ms = refusal.retry_after_ms().get(),
                "lexical publication refused by a full lane; the indexer's next \
                 announcement or the space's next admission publishes its pending changes",
            );
            None
        }
    }
}

/// The publication run of `admission`'s generation stopped on `failure`; the
/// indexer's next announcement or the space's next admission resumes it.
fn stopped(owner: &Weak<SpaceOperations>, admission: &Admission, failure: &PublicationFailure) {
    if let Some(operations) = owner.upgrade() {
        operations
            .lexical_publisher
            .awaits_indexer(admission.identity.space(), admission.key);
    }
    tracing::debug!(
        space_id = %admission.identity.space().space().0,
        %failure,
        "lexical publication stopped; the indexer's next announcement or \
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
                .lexical_publisher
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

/// One step of a resident generation's publication on its lane.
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
            tracing::debug!("lexical publisher receiver closed");
        }
    }

    pub fn refuse(self, refusal: OpError) {
        tracing::debug!(error = %refusal, "lexical publisher refused by lane");
    }
}
