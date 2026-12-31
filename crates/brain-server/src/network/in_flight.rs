//! Owns admitted requests for one native connection.
//!
//! Admission refuses duplicate streams with `InvalidArgument` and exhausted
//! capacity with `StreamLimitExceeded`. Admission is non-blocking, so saturation
//! refuses a request without head-of-line blocking.
//!
//! Shutdown drains finished replies and answers outstanding cancellable requests
//! with `Cancelled` at the deadline. Outstanding non-cancellable work continues
//! with its reply suppressed, until the listener's task set cancels it at the
//! listener's drain deadline. Dropping the set aborts only cancellable requests.

use std::collections::{hash_map::Entry, HashMap};
use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use brain_protocol::error::ErrorCode;
use brain_protocol::Frame;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tokio::task::{JoinError, JoinHandle};
use tokio::time::{timeout_at, Instant};
use tracing::{debug, Instrument as _};

use super::super::dispatch::{error_frame, IngressRefusal};
use super::{ConnectionTasks, OutgoingFrame};
use crate::metrics::request::RequestMetrics;

type AdmissionError = (ErrorCode, &'static str);
const STREAM_LIMIT: AdmissionError = (
    ErrorCode::StreamLimitExceeded,
    "per-connection concurrent stream limit reached",
);

pub struct InFlightSet {
    requests: HashMap<u32, InFlightRequest>,
    limit: usize,
    permits: Arc<Semaphore>,
    tasks: ConnectionTasks,
}

impl InFlightSet {
    pub fn new(limit: usize, permits: Arc<Semaphore>, tasks: ConnectionTasks) -> Self {
        Self {
            requests: HashMap::new(),
            limit,
            permits,
            tasks,
        }
    }

    pub fn admit(
        &mut self,
        stream_id: u32,
        refusal: Option<IngressRefusal>,
    ) -> Result<Admission<'_>, AdmissionError> {
        let at_limit = self.requests.len() >= self.limit;
        match self.requests.entry(stream_id) {
            Entry::Occupied(_) => Err((
                ErrorCode::InvalidArgument,
                "stream already has an in-flight request",
            )),
            Entry::Vacant(entry) if !at_limit => {
                let permit = self
                    .permits
                    .clone()
                    .try_acquire_owned()
                    .map_err(|_| STREAM_LIMIT)?;
                Ok(Admission {
                    entry,
                    permit,
                    refusal,
                    tasks: &self.tasks,
                })
            }
            Entry::Vacant(_) => Err(STREAM_LIMIT),
        }
    }

    pub fn reap(&mut self) {
        self.requests
            .retain(|_, request| !request.task.is_finished() || request.pending_cancel.is_some());
    }

    pub fn get_mut(&mut self, stream_id: &u32) -> Option<&mut InFlightRequest> {
        self.requests.get_mut(stream_id)
    }

    /// Waits for admitted replies until the shared deadline and prepares
    /// terminal cancellation frames for the writer to flush.
    pub async fn drain(
        self,
        deadline: Instant,
        frame_tx: &flume::Sender<OutgoingFrame>,
        counts: &RequestMetrics,
    ) -> DrainReport {
        let mut report = DrainReport::default();
        for (stream_id, mut request) in self.requests {
            if let Some(pending) = request.pending_cancel.take() {
                report.queue_cancel(frame_tx, pending);
                continue;
            }

            // All tasks run concurrently and share a single deadline.
            let replied = if request.task.is_finished() {
                answered((&mut request.task).await)
            } else {
                match timeout_at(deadline, &mut request.task).await {
                    Ok(result) => answered(result),
                    Err(_elapsed) => false,
                }
            };
            if replied {
                report.answered += 1;
            } else if let Some(pending) = request.claim_cancel(stream_id, counts) {
                report.queue_cancel(frame_tx, pending);
            } else {
                request.terminal.claim();
                report.abandoned += 1;
            }
        }
        report
    }
}

fn answered(result: Result<Option<bool>, JoinError>) -> bool {
    match result {
        Ok(sent) => sent.unwrap_or(false),
        Err(error) => {
            if !error.is_cancelled() {
                debug!(%error, "in-flight request task failed");
            }
            false
        }
    }
}

pub struct Admission<'a> {
    entry: std::collections::hash_map::VacantEntry<'a, u32, InFlightRequest>,
    permit: OwnedSemaphorePermit,
    refusal: Option<IngressRefusal>,
    tasks: &'a ConnectionTasks,
}

impl Admission<'_> {
    pub fn spawn<F, Fut>(self, run: F)
    where
        F: FnOnce(TerminalClaim) -> Fut + Send + 'static,
        Fut: Future<Output = bool> + Send + 'static,
    {
        let Self {
            entry,
            permit,
            refusal,
            tasks,
        } = self;
        let terminal = TerminalClaim::default();
        let reply_terminal = terminal.clone();
        let task = tasks.spawn(
            async move {
                let _permit = permit;
                run(reply_terminal).await
            }
            .in_current_span(),
        );
        entry.insert(InFlightRequest {
            task,
            terminal,
            cancellation: refusal.map(RequestCancellation),
            pending_cancel: None,
        });
    }
}

/// The writer and the canceller compete for the terminal frame.
#[derive(Clone, Default)]
pub struct TerminalClaim(Arc<AtomicBool>);

impl TerminalClaim {
    pub fn is_claimed(&self) -> bool {
        self.0.load(Ordering::Relaxed)
    }

    pub fn claim(&self) -> bool {
        !self.0.swap(true, Ordering::Relaxed)
    }
}

pub struct InFlightRequest {
    task: JoinHandle<Option<bool>>,
    terminal: TerminalClaim,
    cancellation: Option<RequestCancellation>,
    pending_cancel: Option<PendingCancel>,
}

struct RequestCancellation(IngressRefusal);

struct PendingCancel {
    frame: Frame,
    publication: TerminalClaim,
}

impl PendingCancel {
    fn outgoing(&self) -> OutgoingFrame {
        OutgoingFrame::new(self.frame.encode()).with_publication(self.publication.clone(), true)
    }
}

impl Drop for InFlightRequest {
    fn drop(&mut self) {
        if self.cancellation.is_some() {
            self.task.abort();
        }
    }
}

impl InFlightRequest {
    fn claim_cancel(&self, stream_id: u32, counts: &RequestMetrics) -> Option<PendingCancel> {
        let cancel = self.cancellation.as_ref()?;
        if !self.terminal.claim() {
            return None;
        }
        self.task.abort();
        Some(PendingCancel {
            frame: cancel.0.attach(
                error_frame(stream_id, ErrorCode::Cancelled, "request cancelled"),
                counts,
            ),
            publication: TerminalClaim::default(),
        })
    }

    pub async fn cancel(
        &mut self,
        stream_id: u32,
        frame_tx: &flume::Sender<OutgoingFrame>,
        counts: &RequestMetrics,
    ) -> Result<(), flume::SendError<OutgoingFrame>> {
        if self.task.is_finished() {
            return Ok(());
        }
        self.pending_cancel = self.claim_cancel(stream_id, counts);
        if let Some(pending) = &self.pending_cancel {
            answered((&mut self.task).await);
            frame_tx.send_async(pending.outgoing()).await?;
            self.pending_cancel = None;
        }
        Ok(())
    }
}

#[derive(Default)]
pub struct DrainReport {
    /// Requests whose tasks queued their own replies.
    answered: usize,
    /// Requests with terminal cancellation frames queued or staged for flushing.
    cancelled: usize,
    /// Requests with neither a queued reply nor a pending cancellation frame.
    abandoned: usize,
    pending_frames: Vec<OutgoingFrame>,
}

impl DrainReport {
    fn queue_cancel(&mut self, tx: &flume::Sender<OutgoingFrame>, pending: PendingCancel) {
        match tx.try_send(pending.outgoing()) {
            Ok(()) => self.cancelled += 1,
            Err(flume::TrySendError::Full(frame)) => {
                self.cancelled += 1;
                self.pending_frames.push(frame);
            }
            Err(flume::TrySendError::Disconnected(_)) => self.abandoned += 1,
        }
    }

    pub async fn flush(self, tx: flume::Sender<OutgoingFrame>) {
        debug!(
            answered = self.answered,
            cancelled = self.cancelled,
            abandoned = self.abandoned,
            "native connection request drain ended"
        );
        for frame in self.pending_frames {
            if let Err(error) = tx.send_async(frame).await {
                debug!(%error, "shutdown cancellation response queue closed");
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::future::pending;
    use std::time::Duration;

    use brain_protocol::envelope::response::{ErrorCodeWire, ResponseBody};
    use brain_protocol::envelope::{RequestEnvelope, ResponseEnvelope};
    use brain_protocol::Opcode;
    use tokio::sync::oneshot;
    use tokio::time::timeout;

    use super::*;

    fn set() -> InFlightSet {
        InFlightSet::new(2, Arc::new(Semaphore::new(2)), ConnectionTasks::new())
    }

    async fn refusal() -> IngressRefusal {
        use super::super::super::dispatch::{
            dispatch_frame, Action, ConnPhase, ConnState, Topology,
        };
        use brain_protocol::connection::handshake::{
            AuthCredentials, AuthMethod, AuthPayload, ServerCapabilities,
        };
        use brain_protocol::envelope::request::RequestBody;
        use brain_protocol::{ExtractionMode, SpaceCreateRequest};

        let dir = tempfile::tempdir().expect("auth directory");
        let auth_store =
            Arc::new(crate::auth::AuthStore::open(dir.path().join("auth.redb")).unwrap());
        let key = auth_store
            .mint(
                [1; 16],
                [2; 16],
                "test".into(),
                [3; 16],
                brain_metadata::api_keys::bits::FULL,
                Vec::new(),
                1,
            )
            .expect("mint a fixture key");
        let topology = Topology {
            boot_nonce: crate::shard::BootNonce::from_clock(),
            connection_sequence: Arc::new(std::sync::atomic::AtomicU64::new(1)),
            shards: Arc::new(Vec::new()),
            routing: Arc::new(arc_swap::ArcSwap::from_pointee(
                crate::routing::RoutingTable::new(1, HashMap::new()).unwrap(),
            )),
            server_caps: Arc::new(ServerCapabilities::streaming_only(
                "brain-server/test",
                vec![AuthMethod::Token],
            )),
            request_metrics: Arc::new(RequestMetrics::new()),
            auth_store,
        };
        let mut state = ConnState::new(true);
        state.phase = ConnPhase::AwaitingAuth;
        let auth = AuthPayload {
            method: AuthMethod::Token,
            credentials: AuthCredentials::Token(key.secret_bytes.to_vec()),
        };
        let Action::Authenticate(auth) = dispatch_frame(
            Frame::new(Opcode::Auth.as_u16(), 0x80, 0, auth.encode()),
            &mut state,
            &topology,
        ) else {
            panic!("expected pending AUTH");
        };
        let action = auth.complete(&mut state, &topology).await;
        assert!(
            matches!(action, Action::Inline(ref frame) if frame.header.opcode_u16() == Opcode::AuthOk.as_u16())
        );

        let request = RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: ExtractionMode::Enabled,
        });
        let mut payload = Vec::new();
        RequestEnvelope::default()
            .encode_into(&mut payload)
            .expect("request envelope");
        payload.extend(request.encode());
        let action = dispatch_frame(
            Frame::new(request.opcode().as_u16(), 0x80, 7, payload),
            &mut state,
            &topology,
        );
        let Action::OpDispatch(op) = action else {
            panic!("expected operation admission");
        };
        op.ingress_refusal()
    }

    #[tokio::test]
    async fn finished_request_is_answered() {
        let mut requests = set();
        requests.admit(1, None).unwrap().spawn(|_| async { true });
        let request = requests.get_mut(&1).unwrap();
        while !request.task.is_finished() {
            tokio::task::yield_now().await;
        }
        let (tx, _rx) = flume::bounded(1);
        let report = requests
            .drain(Instant::now(), &tx, &RequestMetrics::new())
            .await;
        assert_eq!(
            (report.answered, report.cancelled, report.abandoned),
            (1, 0, 0)
        );
    }

    #[tokio::test]
    async fn read_finishing_during_drain_queues_its_reply() {
        use std::future::{poll_fn, Future};
        use std::task::Poll;

        let mut requests = set();
        let (release, wait) = oneshot::channel();
        let (tx, rx) = flume::bounded(1);
        let reply = Frame::new(Opcode::RecallResp.as_u16(), 0x80, 7, vec![]).encode();
        let reply_tx = tx.clone();
        let reply_bytes = reply.clone();
        requests
            .admit(7, Some(refusal().await))
            .unwrap()
            .spawn(move |terminal| async move {
                wait.await.expect("release the read");
                reply_tx
                    .send_async(OutgoingFrame::new(reply_bytes).with_publication(terminal, true))
                    .await
                    .expect("queue the read reply");
                true
            });

        let counts = RequestMetrics::new();
        let mut drain =
            std::pin::pin!(requests.drain(Instant::now() + Duration::from_secs(1), &tx, &counts));
        poll_fn(|cx| {
            assert!(
                drain.as_mut().poll(cx).is_pending(),
                "drain waits for the read"
            );
            Poll::Ready(())
        })
        .await;
        release.send(()).expect("read still running");
        let report = drain.await;
        assert_eq!(
            (report.answered, report.cancelled, report.abandoned),
            (1, 0, 0)
        );
        let outgoing = rx.try_recv().expect("the read's own reply");
        assert_eq!(outgoing.bytes, reply);
        assert_eq!(rx.try_recv().err(), Some(flume::TryRecvError::Empty));
    }

    #[tokio::test]
    async fn deadline_cancels_a_pending_read_once() {
        let mut requests = set();
        requests
            .admit(7, Some(refusal().await))
            .unwrap()
            .spawn(|_| pending());
        let (tx, rx) = flume::bounded(1);
        let report = requests
            .drain(Instant::now(), &tx, &RequestMetrics::new())
            .await;
        assert_eq!(
            (report.answered, report.cancelled, report.abandoned),
            (0, 1, 0)
        );
        report.flush(tx).await;
        let outgoing = rx.try_recv().expect("Cancelled frame");
        let (frame, rest) = Frame::decode(&outgoing.bytes).expect("frame");
        assert!(rest.is_empty());
        assert_eq!(frame.header.stream_id_u32(), 7);
        assert_eq!(frame.header.opcode_u16(), Opcode::Error.as_u16());
        let (_, payload) = ResponseEnvelope::decode_prefix(&frame.payload).expect("receipt");
        assert!(matches!(
            ResponseBody::decode(Opcode::Error, payload).expect("ERROR body"),
            ResponseBody::Error(error) if error.code == ErrorCodeWire::from(ErrorCode::Cancelled)
        ));
        assert_eq!(rx.try_recv().err(), Some(flume::TryRecvError::Disconnected));
    }

    #[tokio::test]
    async fn deadline_detaches_a_pending_write() {
        let mut requests = set();
        let (release, wait) = oneshot::channel();
        let (finished, done) = oneshot::channel();
        requests
            .admit(1, None)
            .unwrap()
            .spawn(move |terminal| async move {
                wait.await.expect("release write");
                finished.send(terminal.claim()).expect("observe write");
                true
            });
        let (tx, _rx) = flume::bounded(1);
        let report = requests
            .drain(Instant::now(), &tx, &RequestMetrics::new())
            .await;
        assert_eq!(
            (report.answered, report.cancelled, report.abandoned),
            (0, 0, 1)
        );
        release.send(()).expect("write still running");
        assert!(!timeout(Duration::from_secs(1), done)
            .await
            .expect("write finishes")
            .expect("write survived"));
    }

    #[tokio::test]
    async fn drop_aborts_only_cancellable_requests() {
        let mut requests = set();
        let (read_lifetime, read_dropped) = oneshot::channel::<()>();
        requests
            .admit(1, Some(refusal().await))
            .unwrap()
            .spawn(move |_| async move {
                pending::<()>().await;
                read_lifetime.send(()).expect("read observer");
                true
            });
        let (release, wait) = oneshot::channel();
        let (finished, done) = oneshot::channel();
        requests.admit(3, None).unwrap().spawn(move |_| async move {
            wait.await.expect("release write");
            finished.send(()).expect("observe write");
            true
        });
        drop(requests);
        assert!(timeout(Duration::from_secs(1), read_dropped)
            .await
            .expect("read task ends")
            .is_err());
        release.send(()).expect("write still running");
        timeout(Duration::from_secs(1), done)
            .await
            .expect("write finishes")
            .expect("write survived");
    }
}
