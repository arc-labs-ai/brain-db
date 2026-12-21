//! Completing the lexical publications a derivation's own lane job could not.
//!
//! A derivation's statements are published inside its lane job, after its
//! commit. A publication the process did not live to finish, or one that
//! failed, stays open in the generation's records. Each is published again,
//! in commit order and as a job on the space's lane:
//!
//! - when its generation is admitted (the space is opened or made resident
//!   again), from the generation's open publications;
//! - after a later publication of the same space succeeds, when one of the
//!   generation's publications failed in this process.
//!
//! The work is proportional to the space's open publications; a generation
//! with none reads one empty range and publishes nothing.

use std::collections::{HashMap, HashSet};
use std::num::NonZeroUsize;
use std::sync::{Arc, Weak};

use brain_metadata::OpenLexicalPublication;
use brain_storage::wal::Lsn;
use brain_storage::SpaceIdentity;
use parking_lot::Mutex;
use tracing::Instrument;

use super::registry::{ContinuationRefusal, ResidentIdentity, Slot, SlotKey};
use super::{LaneJob, OpError, SpaceOperations};

/// Open publications one recovery lane job publishes.
pub const RECOVERY_PAGE: usize = brain_metadata::MAX_DERIVATIONS_PER_RECORD;

/// Admitted generations awaiting their recovery, and the generations with a
/// publication that failed in this process. Each holds at most one entry per
/// resident generation.
pub struct LexicalRecovery(Mutex<State>);

#[derive(Default)]
struct State {
    pending: HashMap<SpaceIdentity, Admission>,
    failed: HashSet<SpaceIdentity>,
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
        Self(Mutex::new(State {
            pending: HashMap::with_capacity(max_resident.get()),
            failed: HashSet::with_capacity(max_resident.get()),
            ..State::default()
        }))
    }

    /// Start recovering admitted generations for `owner`. Admissions before
    /// the first bind are recovered at once.
    pub fn bind(&self, owner: &Arc<SpaceOperations>) {
        let mut state = self.0.lock();
        if state.wake.is_some() || state.stopped {
            return;
        }
        let (notify, wake) = flume::bounded(1);
        if !state.pending.is_empty() && notify.try_send(()).is_err() {
            tracing::debug!("lexical recovery wake already pending");
        }
        state.wake = Some(notify);
        drop(state);
        let owner = Arc::downgrade(owner);
        glommio::spawn_local(dispatch(owner, wake).in_current_span()).detach();
    }

    /// Stop recovering; admissions after this are dropped.
    pub fn stop(&self) {
        let mut state = self.0.lock();
        state.stopped = true;
        state.wake = None;
        state.pending.clear();
        state.failed.clear();
    }

    pub fn admitted(&self, key: SlotKey, identity: ResidentIdentity<LaneJob>) {
        let mut state = self.0.lock();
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
        let mut state = self.0.lock();
        state.pending.remove(&space);
        state.failed.remove(&space);
    }

    /// A publication of `space` failed and is queued for another attempt.
    pub fn failed(&self, space: SpaceIdentity) {
        self.0.lock().failed.insert(space);
    }

    /// Whether a publication of `space` failed in this process and may still
    /// be open.
    pub fn has_failed(&self, space: SpaceIdentity) -> bool {
        self.0.lock().failed.contains(&space)
    }

    /// The failed publications of `space` are being published again; one
    /// that fails again marks the space [`Self::failed`] anew.
    pub fn clear_failed(&self, space: SpaceIdentity) {
        self.0.lock().failed.remove(&space);
    }

    /// Recoveries that ran to their end, for tests that wait on one.
    #[cfg(test)]
    pub fn finished(&self) -> usize {
        self.0.lock().finished
    }

    fn take_pending(&self) -> Vec<Admission> {
        self.0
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
        drop(operations);
        for admission in pending {
            let span = admission.span.clone();
            glommio::spawn_local(recover(owner.clone(), admission).instrument(span)).detach();
        }
    }
}

/// Publish an admitted generation's open publications, one page per lane job,
/// until none remain or the generation is no longer resident.
async fn recover(owner: Weak<SpaceOperations>, admission: Admission) {
    publish_open(&owner, &admission).await;
    #[cfg(test)]
    if let Some(operations) = owner.upgrade() {
        operations.lexical_recovery.0.lock().finished += 1;
    }
}

async fn publish_open(owner: &Weak<SpaceOperations>, admission: &Admission) {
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
                tracing::warn!(
                    space_id = %admission.identity.space().space().0,
                    retry_after_ms = refusal.retry_after_ms().get(),
                    "lexical publication recovery refused by a full lane; the space's next \
                     admission publishes its open publications",
                );
                return;
            }
        }
        match answer.await {
            Ok(Ok(Some(last))) => after = Some(last),
            Ok(Ok(None)) | Err(_) => return,
            Ok(Err(error)) => {
                tracing::warn!(
                    space_id = %admission.identity.space().space().0,
                    %error,
                    "lexical publication recovery stopped; the space's next admission resumes it",
                );
                return;
            }
        }
    }
}

/// One page of an admitted generation's open publications, published on its
/// lane. Answers the page's last publication when more may follow.
pub struct LexicalStep {
    identity: SpaceIdentity,
    after: Option<OpenLexicalPublication>,
    reply: tokio::sync::oneshot::Sender<Result<Option<OpenLexicalPublication>, String>>,
}

impl LexicalStep {
    pub async fn run(self, owner: Arc<SpaceOperations>, key: SlotKey, slot: Arc<Slot<LaneJob>>) {
        let result = match slot.published() {
            Some(published) if published.identity() == self.identity => {
                owner
                    .republish_open_lexical(key, published, self.after, Lsn(u64::MAX))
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
