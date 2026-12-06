//! Bounded handoff from authenticated callers to one blocking create owner.
//! The caller owns worker execution, namespace resolution and shutdown.

use std::num::NonZeroUsize;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use brain_core::SpaceId;
use brain_metadata::namespace::{validate_namespace_name, InvalidNamespaceName};
use brain_metadata::{PlacementError, SpacePublicationError, SpaceRegistrationError};
use brain_ops::{
    dispatch::{prepare_native_space_create, RequestCaller},
    OpError,
};
use brain_planner::executor::{
    ResidentSpaceDirectoryError, ResidentSpaceRecordsError, SpaceStoreBudgetError,
    SpaceUsePermitError,
};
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
            .is_none_or(|bytes| bytes > MAX_PAYLOAD_BYTES)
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
    job: Box<SpaceCreateJob>,
}

impl RefusedSpaceCreateJob {
    #[must_use]
    pub fn reason(&self) -> SpaceCreateSubmitError {
        self.reason
    }

    pub fn into_parts(self) -> (SpaceCreateSubmitError, SpaceCreateJob) {
        (self.reason, *self.job)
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
    Create(Box<SpaceCreateError>),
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
    /// Prepare the authenticated effective caller and submit at most once.
    /// Preparation and admission are nonblocking; the returned future owns
    /// only its response observation, so submission can close before await.
    pub fn dispatch_native(
        &self,
        caller: RequestCaller,
        request: SpaceCreateRequest,
        operation_time: u64,
        deadline: Instant,
    ) -> impl std::future::Future<Output = Result<SpaceCreateResponse, OpError>> + Send + 'static
    {
        let observation = (|| {
            let (namespace, space, label, request) =
                prepare_native_space_create(caller, request)?.into_parts();
            let job =
                SpaceCreateJob::new(namespace, space, label, request, operation_time, deadline)
                    .map_err(|error| OpError::InvalidRequest(error.to_string()))?;
            self.try_submit(job)
                .map_err(|refused| match refused.reason() {
                    SpaceCreateSubmitError::Full => {
                        OpError::Overloaded("space creation queue is full; retry".into())
                    }
                    SpaceCreateSubmitError::Stopping => OpError::NamespaceStorageUnavailable {
                        detail: "space create worker stopped before admission".into(),
                    },
                })
        })();
        async move {
            observation?.result().await.map_err(|error| match error {
                SpaceCreateResultError::ExpiredBeforeStart => OpError::Overloaded(
                    "space creation deadline expired before execution; retry".into(),
                ),
                SpaceCreateResultError::WorkerStopped => OpError::NamespaceStorageUnavailable {
                    detail: "space create worker stopped before returning a result".into(),
                },
                SpaceCreateResultError::Create(error) => native_create_failure(*error),
            })
        }
    }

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
                    job: Box::new(job),
                });
            }
            self.sender.try_send(Queued { job, reply })
        };
        match sent {
            Ok(()) => Ok(SpaceCreateObservation { reply: observation }),
            Err(flume::TrySendError::Full(queued)) => Err(RefusedSpaceCreateJob {
                reason: SpaceCreateSubmitError::Full,
                job: Box::new(queued.job),
            }),
            Err(flume::TrySendError::Disconnected(queued)) => Err(RefusedSpaceCreateJob {
                reason: SpaceCreateSubmitError::Stopping,
                job: Box::new(queued.job),
            }),
        }
    }

    pub fn close(self) {
        drop(self);
    }
}

fn native_create_failure(error: SpaceCreateError) -> OpError {
    use SpaceCreateError::{Directory, Publication, Records, Registration};
    match &error {
        Publication(SpacePublicationError::Placement(PlacementError::RequestConflict)) => {
            OpError::Conflict(
                "request_id was already used with different space create input".into(),
            )
        }
        SpaceCreateError::Pending(_) | SpaceCreateError::Opening(_) => {
            OpError::Overloaded("space creation is pending; retry".into())
        }
        Publication(SpacePublicationError::Placement(PlacementError::PendingCapacity))
        | Directory(ResidentSpaceDirectoryError::Budget(
            SpaceStoreBudgetError::Exhausted(_) | SpaceStoreBudgetError::Closing,
        )) => OpError::Overloaded("space storage capacity reached; retry".into()),
        Records(ResidentSpaceRecordsError::Admission(
            SpaceUsePermitError::AtCapacity | SpaceUsePermitError::Draining,
        ))
        | Directory(ResidentSpaceDirectoryError::Records(ResidentSpaceRecordsError::Admission(
            SpaceUsePermitError::AtCapacity | SpaceUsePermitError::Draining,
        ))) => OpError::Overloaded("space operation capacity reached; retry".into()),
        Registration(
            SpaceRegistrationError::InvalidScope | SpaceRegistrationError::InputTooLarge,
        )
        | Publication(SpacePublicationError::Registration(
            SpaceRegistrationError::InvalidScope | SpaceRegistrationError::InputTooLarge,
        )) => OpError::InvalidRequest("invalid space create input".into()),
        _ => OpError::NamespaceStorageUnavailable {
            detail: error.to_string(),
        },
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
                operation(queued.job)
                    .map_err(|error| SpaceCreateResultError::Create(Box::new(error)))
            };
            let _ = queued.reply.try_send(result);
        }
        operation
    }
}

#[cfg(test)]
mod native_create_dispatch_tests {
    use super::*;
    use brain_metadata::api_keys::bits;
    use brain_ops::ErrorCode;
    use std::future::Future;
    use std::time::Duration;

    fn caller(permissions: u32) -> RequestCaller {
        RequestCaller::from_scope(
            SpaceId::from([2; 16]),
            [1; 16],
            [3; 16],
            "tenant".into(),
            permissions,
        )
        .with_space_string("native-space".into())
    }

    fn request() -> SpaceCreateRequest {
        SpaceCreateRequest {
            request_id: [77; 16],
            metadata: None,
            act_as: None,
        }
    }

    fn response() -> SpaceCreateResponse {
        SpaceCreateResponse {
            space: "stored-space".into(),
            created: true,
            created_at_unix_nanos: 200,
            last_active_unix_nanos: 300,
            memory_count: 4,
            session_count: 5,
        }
    }

    fn ready<F: Future<Output = Result<SpaceCreateResponse, OpError>>>(
        future: F,
    ) -> Result<SpaceCreateResponse, OpError> {
        futures_lite::future::block_on(futures_lite::future::poll_once(future))
            .expect("completed handoff must have a ready outcome")
    }

    fn run<O>(
        caller: RequestCaller,
        request: SpaceCreateRequest,
        start: Instant,
        deadline: Instant,
        operation: O,
    ) -> Result<SpaceCreateResponse, OpError>
    where
        O: FnMut(SpaceCreateJob) -> Result<SpaceCreateResponse, SpaceCreateError>,
    {
        let (submit, receiver) = space_create_queue(NonZeroUsize::new(1).unwrap());
        let future = submit.dispatch_native(caller, request, 200, deadline);
        submit.close(); // the returned future cannot borrow or retain submission
        drop(receiver.run_with_clock(operation, || start));
        ready(future)
    }

    fn failure(error: SpaceCreateError) -> OpError {
        let now = Instant::now();
        let mut error = Some(error);
        let result = run(
            caller(bits::ENCODE),
            request(),
            now,
            now + Duration::from_secs(1),
            |_| Err(error.take().expect("only one storage attempt")),
        );
        assert!(error.is_none());
        result.unwrap_err()
    }

    fn identity() -> brain_storage::SpaceIdentity {
        brain_storage::SpaceIdentity::new(
            brain_storage::NamespaceUuid::from_bytes([1; 16]),
            SpaceId::from([2; 16]),
            SpaceId::from([3; 16]).0,
        )
        .unwrap()
    }

    #[test]
    fn native_create_dispatch_denied_callers_never_enter_queue() {
        let now = Instant::now();
        let cases = [
            caller(bits::RECALL),
            RequestCaller::from_scope(
                SpaceId::from([2; 16]),
                [1; 16],
                [3; 16],
                brain_metadata::system_schema::SYSTEM_SCHEMA_NAMESPACE.into(),
                bits::ENCODE,
            ),
            RequestCaller::from_scope(
                SpaceId::NIL,
                [1; 16],
                [3; 16],
                "tenant".into(),
                bits::ENCODE,
            ),
        ];
        for denied in cases {
            let mut called = false;
            let error = run(denied, request(), now, now + Duration::from_secs(1), |_| {
                called = true;
                Ok(response())
            })
            .unwrap_err();
            assert_eq!(error.error_code(), ErrorCode::Unauthorized);
            assert!(!called);
        }
        let error = run(caller(bits::RECALL), request(), now, now, |_| {
            unreachable!("denied before queueing")
        })
        .unwrap_err();
        assert!(
            matches!(error, OpError::Unauthorized(reason) if reason == "API key lacks permission: REGISTRY_CREATE")
        );
    }

    #[test]
    fn native_create_dispatch_direct_success_moves_input_and_observes_stored_reply() {
        let now = Instant::now();
        let metadata = vec![0, 1, 255];
        let allocation = metadata.as_ptr();
        let mut input = request();
        input.metadata = Some(metadata);
        let mut calls = 0;
        let actual = run(
            caller(bits::ENCODE),
            input,
            now,
            now + Duration::from_secs(1),
            |job| {
                calls += 1;
                let (namespace, space, label, request, time) = job.into_parts();
                assert_eq!(
                    (namespace.as_str(), space, label.as_str(), time),
                    ("tenant", SpaceId::from([2; 16]), "native-space", 200)
                );
                assert_eq!(request.request_id, [77; 16]);
                assert!(request.act_as.is_none());
                let metadata = request.metadata.unwrap();
                assert_eq!(metadata.as_ptr(), allocation);
                assert_eq!(metadata, [0, 1, 255]);
                Ok(response())
            },
        )
        .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(actual, response());
    }

    #[test]
    fn native_create_dispatch_delegated_target_comes_only_from_effective_caller() {
        let now = Instant::now();
        let effective_space = SpaceId::derive_from_string("effective-tenant", "support:42");
        let effective = RequestCaller::from_scope(
            effective_space,
            [1; 16],
            [3; 16],
            "effective-tenant".into(),
            bits::delegated_permissions(bits::ALL, bits::ENCODE),
        )
        .with_space_string("support:42".into())
        .delegated(None);
        let mut input = request();
        input.metadata = Some(Vec::new());
        input.act_as = Some(brain_protocol::ActAs {
            namespace: "untrusted-target".into(),
            space: "untrusted-space".into(),
            subject: "untrusted-subject".into(),
            grant: 0,
        });
        assert_eq!(
            run(effective, input, now, now + Duration::from_secs(1), |job| {
                let (namespace, space, label, request, time) = job.into_parts();
                assert_eq!(
                    (namespace.as_str(), space, label.as_str(), time),
                    ("effective-tenant", effective_space, "support:42", 200)
                );
                assert_eq!(
                    request,
                    SpaceCreateRequest {
                        request_id: [77; 16],
                        metadata: Some(Vec::new()),
                        act_as: None
                    }
                );
                Ok(response())
            })
            .unwrap(),
            response()
        );
    }

    #[test]
    fn native_create_dispatch_full_and_stopped_use_existing_native_taxonomy() {
        let now = Instant::now();
        let (submit, receiver) = space_create_queue(NonZeroUsize::new(1).unwrap());
        let _first = submit
            .try_submit(
                SpaceCreateJob::new(
                    "tenant".into(),
                    SpaceId::from([2; 16]),
                    "filler".into(),
                    request(),
                    1,
                    now + Duration::from_secs(1),
                )
                .unwrap(),
            )
            .unwrap();
        let denied =
            ready(submit.dispatch_native(caller(bits::RECALL), request(), 200, now)).unwrap_err();
        assert_eq!(denied.error_code(), ErrorCode::Unauthorized);
        let full =
            ready(submit.dispatch_native(caller(bits::ENCODE), request(), 200, now)).unwrap_err();
        assert_eq!(full.error_code(), ErrorCode::Overloaded);
        assert_eq!(
            full.to_string(),
            "overloaded: space creation queue is full; retry"
        );
        submit.close();
        let mut calls = 0;
        drop(receiver.run_with_clock(
            |_| {
                calls += 1;
                Ok(response())
            },
            || now,
        ));
        assert_eq!(calls, 1);

        let (submit, receiver) = space_create_queue(NonZeroUsize::new(1).unwrap());
        let queued = submit.dispatch_native(caller(bits::ENCODE), request(), 200, now);
        drop(receiver);
        let stopped_reply = ready(queued).unwrap_err();
        assert_eq!(stopped_reply.error_code(), ErrorCode::InternalError);
        assert!(matches!(
            stopped_reply,
            OpError::NamespaceStorageUnavailable { .. }
        ));
        let stopped_submit =
            ready(submit.dispatch_native(caller(bits::ENCODE), request(), 200, now)).unwrap_err();
        assert!(matches!(
            stopped_submit,
            OpError::NamespaceStorageUnavailable { .. }
        ));
        assert_eq!(
            stopped_submit.to_string(),
            "storage for this namespace is temporarily unavailable; retry"
        );
    }

    #[test]
    fn native_create_dispatch_deadline_is_pressure_before_operation() {
        let now = Instant::now();
        for deadline in [now, now + Duration::from_secs(1)] {
            let mut called = false;
            let error = run(
                caller(bits::ENCODE),
                request(),
                now + Duration::from_secs(1),
                deadline,
                |_| {
                    called = true;
                    Ok(response())
                },
            )
            .unwrap_err();
            assert_eq!(error.error_code(), ErrorCode::Overloaded);
            assert_eq!(
                error.to_string(),
                "overloaded: space creation deadline expired before execution; retry"
            );
            assert!(!called);
        }
    }

    #[test]
    fn native_create_dispatch_conflict_and_precise_resource_pressure_are_distinct() {
        let conflict = failure(SpaceCreateError::Publication(
            SpacePublicationError::Placement(PlacementError::RequestConflict),
        ));
        assert_eq!(conflict.error_code(), ErrorCode::Conflict);
        assert_eq!(
            conflict.to_string(),
            "conflict: request_id was already used with different space create input"
        );
        let mut pressure = vec![
            SpaceCreateError::Pending(identity()),
            SpaceCreateError::Opening(identity()),
            SpaceCreateError::Publication(SpacePublicationError::Placement(
                PlacementError::PendingCapacity,
            )),
            SpaceCreateError::Directory(ResidentSpaceDirectoryError::Budget(
                SpaceStoreBudgetError::Closing,
            )),
        ];
        for resource in [
            brain_planner::executor::SpaceStoreResource::Entries,
            brain_planner::executor::SpaceStoreResource::ColdOpens,
            brain_planner::executor::SpaceStoreResource::CacheBytes,
            brain_planner::executor::SpaceStoreResource::FileDescriptors,
        ] {
            pressure.push(SpaceCreateError::Directory(
                ResidentSpaceDirectoryError::Budget(SpaceStoreBudgetError::Exhausted(resource)),
            ));
        }
        for permit in [
            SpaceUsePermitError::AtCapacity,
            SpaceUsePermitError::Draining,
        ] {
            pressure.push(SpaceCreateError::Records(
                ResidentSpaceRecordsError::Admission(permit),
            ));
            pressure.push(SpaceCreateError::Directory(
                ResidentSpaceDirectoryError::Records(ResidentSpaceRecordsError::Admission(permit)),
            ));
        }
        for cause in pressure {
            assert_eq!(failure(cause).error_code(), ErrorCode::Overloaded);
        }
        for cause in [
            SpaceCreateError::Directory(ResidentSpaceDirectoryError::Budget(
                SpaceStoreBudgetError::InvalidCharge,
            )),
            SpaceCreateError::Directory(ResidentSpaceDirectoryError::Budget(
                SpaceStoreBudgetError::StaleAttempt,
            )),
            SpaceCreateError::Records(ResidentSpaceRecordsError::Admission(
                SpaceUsePermitError::WrongGeneration,
            )),
            SpaceCreateError::Records(ResidentSpaceRecordsError::Admission(
                SpaceUsePermitError::InvalidCapacity,
            )),
            SpaceCreateError::Selection(brain_metadata::ActiveSpaceSelectionError::KeyAbsent),
        ] {
            assert!(matches!(
                failure(cause),
                OpError::NamespaceStorageUnavailable { .. }
            ));
        }
    }

    #[test]
    fn native_create_dispatch_storage_causes_stay_out_of_client_text() {
        let private = "/owned-private/records.redb key-marker-do-not-disclose";
        let error = failure(SpaceCreateError::Selection(
            brain_metadata::ActiveSpaceSelectionError::Records(
                brain_metadata::SpaceRecordsError::Io(std::io::Error::other(private)),
            ),
        ));
        assert_eq!(error.error_code(), ErrorCode::InternalError);
        let public = error.to_string();
        assert_eq!(
            public,
            "storage for this namespace is temporarily unavailable; retry"
        );
        assert!(!public.contains("owned-private"));
        assert!(!public.contains("key-marker"));
        let OpError::NamespaceStorageUnavailable { detail } = error else {
            panic!("scoped storage error")
        };
        assert!(detail.contains(private));
    }

    #[test]
    fn native_create_dispatch_oversized_input_refuses_before_queueing() {
        let now = Instant::now();
        let mut input = request();
        input.metadata = Some(vec![0; MAX_PAYLOAD_BYTES]);
        let error = run(
            caller(bits::ENCODE),
            input,
            now,
            now + Duration::from_secs(1),
            |_| unreachable!("oversized input cannot execute"),
        )
        .unwrap_err();
        assert_eq!(error.error_code(), ErrorCode::InvalidRequest);
    }
}
