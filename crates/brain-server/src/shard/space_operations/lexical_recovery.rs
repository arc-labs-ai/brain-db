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
//! One lane job publishes one page of changes as one statement publication,
//! and the next page is a new lane job queued once the page is answered, so
//! the space's foreground writes are served between pages.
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
use super::{LaneJob, OpError, PublicationFailure, SpaceOperations};

/// Pending changes one recovery lane job reads: as many facts as one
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
}

#[derive(Default)]
struct State {
    pending: HashMap<SpaceIdentity, Admission>,
    failed: HashMap<SpaceIdentity, SlotKey>,
    /// One recovery runs per generation at a time. A trigger while it runs
    /// is kept here, the latest one only, and runs once it ends.
    running: HashMap<SpaceIdentity, Option<Admission>>,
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

impl LexicalRecovery {
    pub fn new(max_resident: NonZeroUsize) -> Self {
        Self {
            state: Mutex::new(State {
                pending: HashMap::with_capacity(max_resident.get()),
                failed: HashMap::with_capacity(max_resident.get()),
                running: HashMap::with_capacity(max_resident.get()),
                ..State::default()
            }),
            abandoned: AtomicU64::new(0),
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

    /// Stop recovering; admissions after this are dropped.
    pub fn stop(&self) {
        let mut state = self.state.lock();
        state.stopped = true;
        state.wake = None;
        state.pending.clear();
        state.failed.clear();
        state.running.clear();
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

    /// Start a recovery of `admission`'s generation unless one is running;
    /// a running one takes `admission` up once it ends.
    fn begin(&self, admission: Admission) -> Option<Admission> {
        let mut state = self.state.lock();
        let space = admission.identity.space();
        match state.running.get_mut(&space) {
            Some(next) => {
                *next = Some(admission);
                None
            }
            None => {
                state.running.insert(space, None);
                Some(admission)
            }
        }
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

    fn take_pending(&self) -> Vec<Admission> {
        self.state
            .lock()
            .pending
            .drain()
            .map(|(_, admission)| admission)
            .collect()
    }
}

async fn dispatch(owner: Weak<SpaceOperations>, wake: flume::Receiver<()>) {
    while wake.recv_async().await.is_ok() {
        let Some(operations) = owner.upgrade() else {
            return;
        };
        let pending = operations.lexical_recovery.take_pending();
        let started: Vec<_> = pending
            .into_iter()
            .filter_map(|admission| operations.lexical_recovery.begin(admission))
            .collect();
        drop(operations);
        for admission in started {
            let span = admission.span.clone();
            glommio::spawn_local(recover(owner.clone(), admission).instrument(span)).detach();
        }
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

/// Publish a resident generation's pending changes, one page per lane job,
/// until none remain or the generation is no longer resident; then once more
/// for each trigger that arrived meanwhile, the latest only.
async fn recover(owner: Weak<SpaceOperations>, admission: Admission) {
    let space = admission.identity.space();
    let mut admission = admission;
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
        let Some(operations) = owner.upgrade() else {
            return;
        };
        let (reply, answer) = tokio::sync::oneshot::channel();
        let step = LexicalStep {
            identity: admission.identity.space(),
            after,
            reply,
        };
        let admitted = operations
            .registry
            .continue_resident(
                admission.key,
                &admission.identity,
                LaneJob::Lexical(step),
                super::write_pipeline::WritePipelineStart::new(
                    Arc::clone(&operations),
                    admission.key,
                ),
            )
            .await;
        drop(operations);
        match admitted {
            Ok(()) => {}
            Err(ContinuationRefusal::Stale) => return,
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
                return;
            }
        }
        match answer.await {
            Ok(Ok(Some(last))) => after = Some(last),
            Ok(Ok(None)) | Err(_) => return,
            Ok(Err(failure)) => {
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
                return;
            }
        }
    }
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

/// One page of a resident generation's pending changes, published on its
/// lane. Answers the page's last change when more may follow.
pub struct LexicalStep {
    identity: SpaceIdentity,
    after: Option<PendingLexicalChange>,
    reply: tokio::sync::oneshot::Sender<Result<Option<PendingLexicalChange>, PublicationFailure>>,
}

impl LexicalStep {
    pub async fn run(self, owner: Arc<SpaceOperations>, key: SlotKey, slot: Arc<Slot<LaneJob>>) {
        let result = match slot.published() {
            Some(published) if published.identity() == self.identity => {
                owner
                    .republish_pending_lexical(key, published, self.after, Lsn(u64::MAX))
                    .await
            }
            _ => Ok(None),
        };
        if self.reply.send(result).is_err() {
            tracing::debug!("lexical recovery receiver closed");
        }
    }

    pub fn refuse(self, refusal: OpError) {
        tracing::debug!(error = %refusal, "lexical recovery refused by lane");
    }
}
