//! Bounded handoff from authenticated callers to one blocking create owner.
//! The caller owns worker execution, namespace resolution and shutdown.

use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use brain_core::SpaceId;
use brain_metadata::namespace::{validate_namespace_name, InvalidNamespaceName};
use brain_protocol::{SpaceCreateRequest, SpaceCreateResponse, MAX_PAYLOAD_BYTES};

use crate::SpaceCreateError;

#[derive(Debug, Clone, Copy, Eq, PartialEq, thiserror::Error)]
pub enum SpaceCreateInputError {
    #[error(transparent)]
    Namespace(#[from] InvalidNamespaceName),
    #[error("create delegation must be resolved before queue admission")]
    UnresolvedScope,
    #[error("effective create label and metadata exceed the native payload byte limit")]
    InputTooLarge,
}

/// Already authenticated effective identity and bounded owned input. This
/// value grants no authentication, lifecycle, custody or provisioning lease.
pub struct SpaceCreateJob {
    namespace: String,
    space: SpaceId,
    label: String,
    request: SpaceCreateRequest,
    operation_time: u64,
    deadline: Instant,
}

impl SpaceCreateJob {
    pub fn new(
        namespace: String,
        space: SpaceId,
        label: String,
        request: SpaceCreateRequest,
        operation_time: u64,
        deadline: Instant,
    ) -> Result<Self, SpaceCreateInputError> {
        validate_namespace_name(&namespace)?;
        if request.act_as.is_some() {
            return Err(SpaceCreateInputError::UnresolvedScope);
        }
        if label
            .len()
            .checked_add(request.metadata.as_ref().map_or(0, Vec::len))
            .is_none_or(|bytes| bytes > MAX_PAYLOAD_BYTES as usize)
        {
            return Err(SpaceCreateInputError::InputTooLarge);
        }
        Ok(Self {
            namespace,
            space,
            label,
            request,
            operation_time,
            deadline,
        })
    }

    #[must_use]
    pub fn namespace(&self) -> &str {
        &self.namespace
    }

    #[must_use]
    pub fn space(&self) -> SpaceId {
        self.space
    }

    #[must_use]
    pub fn deadline(&self) -> Instant {
        self.deadline
    }

    /// Transfer the input only to the admitted blocking operation. Its
    /// original operation timestamp is independent of queue/start clocks.
    pub fn into_parts(self) -> (String, SpaceId, String, SpaceCreateRequest, u64) {
        (
            self.namespace,
            self.space,
            self.label,
            self.request,
            self.operation_time,
        )
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq, thiserror::Error)]
pub enum SpaceCreateSubmitError {
    #[error("create queue is full")]
    Full,
    #[error("create worker is stopping")]
    Stopping,
}

/// A refusal returns input ownership without retaining a queued job or waiter.
pub struct RefusedSpaceCreateJob {
    reason: SpaceCreateSubmitError,
    job: SpaceCreateJob,
}

impl RefusedSpaceCreateJob {
    #[must_use]
    pub fn reason(&self) -> SpaceCreateSubmitError {
        self.reason
    }

    pub fn into_parts(self) -> (SpaceCreateSubmitError, SpaceCreateJob) {
        (self.reason, self.job)
    }
}

impl std::fmt::Debug for RefusedSpaceCreateJob {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RefusedSpaceCreateJob")
            .field("reason", &self.reason)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum SpaceCreateResultError {
    #[error("create deadline expired before execution started")]
    ExpiredBeforeStart,
    #[error(transparent)]
    Create(#[from] SpaceCreateError),
    #[error("create worker stopped without a result")]
    WorkerStopped,
}

type Reply = Result<SpaceCreateResponse, SpaceCreateResultError>;

struct Queued {
    job: SpaceCreateJob,
    reply: flume::Sender<Reply>,
}

enum SubmissionState {
    Accepting,
    Stopped,
}

/// The sole submission owner. Share by borrow; consuming close/drop closes
/// submission immediately and lets the blocking owner drain accepted jobs.
/// Observations contain no submission sender and cannot hold shutdown open.
pub struct SpaceCreateSubmitter {
    sender: flume::Sender<Queued>,
    state: Arc<Mutex<SubmissionState>>,
}

/// A move-only result observation. Dropping this value abandons only the
/// response; accepted work remains owned by the queue/blocking operation.
pub struct SpaceCreateObservation {
    reply: flume::Receiver<Reply>,
}

impl SpaceCreateObservation {
    pub async fn result(self) -> Reply {
        self.reply
            .recv_async()
            .await
            .map_err(|_| SpaceCreateResultError::WorkerStopped)?
    }

    pub fn try_result(&mut self) -> Result<Option<SpaceCreateResponse>, SpaceCreateResultError> {
        match self.reply.try_recv() {
            Ok(result) => result.map(Some),
            Err(flume::TryRecvError::Empty) => Ok(None),
            Err(flume::TryRecvError::Disconnected) => Err(SpaceCreateResultError::WorkerStopped),
        }
    }
}

impl SpaceCreateSubmitter {
    pub fn try_submit(
        &self,
        job: SpaceCreateJob,
    ) -> Result<SpaceCreateObservation, RefusedSpaceCreateJob> {
        let (reply, observation) = flume::bounded(1);
        let sent = {
            let state = self.state.lock().unwrap_or_else(|error| error.into_inner());
            if matches!(*state, SubmissionState::Stopped) {
                return Err(RefusedSpaceCreateJob {
                    reason: SpaceCreateSubmitError::Stopping,
                    job,
                });
            }
            self.sender.try_send(Queued { job, reply })
        };
        match sent {
            Ok(()) => Ok(SpaceCreateObservation { reply: observation }),
            Err(flume::TrySendError::Full(queued)) => Err(RefusedSpaceCreateJob {
                reason: SpaceCreateSubmitError::Full,
                job: queued.job,
            }),
            Err(flume::TrySendError::Disconnected(queued)) => Err(RefusedSpaceCreateJob {
                reason: SpaceCreateSubmitError::Stopping,
                job: queued.job,
            }),
        }
    }

    pub fn close(self) {
        drop(self);
    }
}

/// Move this single receiver onto the caller's blocking worker. No thread,
/// runtime, service, namespace initialization or secondary job queue is owned.
pub struct SpaceCreateReceiver {
    receiver: flume::Receiver<Queued>,
    state: Arc<Mutex<SubmissionState>>,
}

pub fn space_create_queue(capacity: NonZeroUsize) -> (SpaceCreateSubmitter, SpaceCreateReceiver) {
    let (sender, receiver) = flume::bounded(capacity.get());
    let state = Arc::new(Mutex::new(SubmissionState::Accepting));
    (
        SpaceCreateSubmitter {
            sender,
            state: Arc::clone(&state),
        },
        SpaceCreateReceiver { receiver, state },
    )
}

impl Drop for SpaceCreateReceiver {
    fn drop(&mut self) {
        {
            let mut state = self.state.lock().unwrap_or_else(|error| error.into_inner());
            *state = SubmissionState::Stopped;
        }
        // No submission can cross the stopped transition. The finite accepted
        // queue is now owned here, even while a submitter remains alive.
        while let Ok(queued) = self.receiver.try_recv() {
            let _ = queued
                .reply
                .try_send(Err(SpaceCreateResultError::WorkerStopped));
        }
    }
}

impl SpaceCreateReceiver {
    pub fn run<O>(self, operation: O) -> O
    where
        O: FnMut(SpaceCreateJob) -> Result<SpaceCreateResponse, SpaceCreateError>,
    {
        self.run_with_clock(operation, Instant::now)
    }

    /// The clock is sampled at actual execution admission, after dequeue.
    /// Once execution starts, deadline expiry or observer abandonment cannot
    /// cancel publication/cleanup. Reply delivery never blocks the worker.
    pub fn run_with_clock<O, C>(self, mut operation: O, mut clock: C) -> O
    where
        O: FnMut(SpaceCreateJob) -> Result<SpaceCreateResponse, SpaceCreateError>,
        C: FnMut() -> Instant,
    {
        while let Ok(queued) = self.receiver.recv() {
            let result = if clock() >= queued.job.deadline {
                Err(SpaceCreateResultError::ExpiredBeforeStart)
            } else {
                operation(queued.job).map_err(SpaceCreateResultError::Create)
            };
            let _ = queued.reply.try_send(result);
        }
        operation
    }
}
