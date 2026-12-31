//! Accept loop + graceful drain.
//!
//! Loops on `listener.accept()`, races against the shutdown signal,
//! and tracks every spawned per-connection task in a
//! [`tokio::task::JoinSet`]. On shutdown, fresh connections, idle
//! keep-alive connections, and connections with unfinished request heads
//! close immediately. Requests already dispatched finish their responses
//! before the connection closes. Any connection tasks still
//! running after the drain deadline are aborted.

use std::future::Future;
use std::io::{self, IoSlice};
use std::net::SocketAddr;
use std::pin::Pin;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use hyper::rt::{Read, ReadBufCursor, Write};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper_util::rt::{TokioIo, TokioTimer};
use tokio::net::TcpListener;
use tokio::sync::Notify;
use tokio::task::JoinSet;
use tracing::{debug, warn, Instrument};

use crate::body::{Body, Frame, ResponseBody, SizeHint};
use crate::router::Router;
use crate::server::connection::handle_request;
use crate::server::limits::ServerLimits;
use crate::server::shutdown::ShutdownSignal;
use crate::tcp::BindConfig;

/// Default deadline for in-flight connections to drain after the
/// shutdown signal fires. Stragglers beyond this are abandoned.
pub const DEFAULT_DRAIN_TIMEOUT: Duration = Duration::from_secs(30);

/// How a server's stop ended: the connections open when it stopped
/// accepting, those aborted at the drain deadline, and how long the drain
/// took.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ServerStop {
    /// Connections open when the listener stopped accepting.
    pub connections: usize,
    /// Connections still open at the drain deadline, aborted there.
    pub cancelled: usize,
    /// Time from the end of accepting to the last connection ending.
    pub elapsed_ms: u64,
}

/// Run the accept loop until `shutdown` fires, then drain in-flight
/// connections. Resolves to how the drain ended, for the caller to report.
///
/// # Errors
///
/// Returns [`crate::Error::Io`] if reading the listener's bound
/// address fails. Per-connection errors are logged via `tracing` and
/// do not propagate.
pub async fn run(
    listener: TcpListener,
    router: Arc<Router<hyper::body::Incoming>>,
    limits: Arc<ServerLimits>,
    bind_config: Arc<BindConfig>,
    shutdown: ShutdownSignal,
) -> crate::Result<ServerStop> {
    let mut tasks: JoinSet<()> = JoinSet::new();
    let drain_signal = Arc::new(Notify::new());
    let local_addr: SocketAddr = listener.local_addr()?;
    debug!(addr = %local_addr, "brain-http accepting");

    loop {
        // Reap finished tasks opportunistically so the JoinSet doesn't
        // grow without bound on long-running servers.
        while let Some(res) = tasks.try_join_next() {
            if let Err(e) = res {
                if !e.is_cancelled() {
                    warn!(error = %e, "connection task panicked");
                }
            }
        }

        tokio::select! {
            biased;
            // A shutdown fired between passes takes priority over accepting.
            () = shutdown.wait() => {
                debug!(addr = %local_addr, "brain-http shutdown signalled");
                break;
            }
            accepted = listener.accept() => {
                let (stream, peer) = match accepted {
                    Ok(p) => p,
                    Err(e) => { warn!(error = %e, "accept failed"); continue; }
                };
                if let Err(e) = crate::tcp::apply_stream_opts(&stream, &bind_config) {
                    warn!(error = %e, peer = %peer, "apply_stream_opts failed");
                }

                let router_for_conn = router.clone();
                let request_timeout = limits.request_timeout;
                let activity = Arc::new(ConnectionActivity::default());
                let service_activity = activity.clone();
                let service = service_fn(move |req| {
                    let request = service_activity.start_request();
                    let response = handle_request(router_for_conn.clone(), request_timeout, req);
                    let future: Pin<Box<dyn Future<Output = _> + Send>> = Box::pin(async move {
                        response.await.map(|response| {
                            response.map(|body| DrainingBody { body, _request: request })
                        })
                    });
                    future
                });

                // `.with_upgrades()` keeps the connection alive past
                // a `101 Switching Protocols` response so the
                // application can drive the upgraded protocol (e.g.
                // WebSocket via `crate::ws::accept`). Costs nothing
                // for plain HTTP responses.
                let conn = http1::Builder::new()
                    .timer(TokioTimer::new())
                    .header_read_timeout(limits.connection_head_timeout())
                    .max_header_size(limits.max_header_bytes)
                    .max_buf_size(limits.max_header_bytes.max(8 * 1024))
                    .keep_alive(true)
                    .serve_connection(
                        DrainIo { io: TokioIo::new(stream), activity: activity.clone() },
                        service,
                    )
                    .with_upgrades();

                // Wrap the connection task in a `http.connection`
                // span so per-request spans inherit the peer
                // attributes via the OTel-semconv parent-child
                // relationship.
                let conn_span = crate::observability::connection_span(peer);
                // Register before spawning so a connection can drain even
                // if shutdown arrives before its task is first polled.
                let drain_requested = drain_signal.clone().notified_owned();
                tasks.spawn(
                    async move {
                        tokio::pin!(conn);
                        let result = tokio::select! {
                            biased;
                            () = drain_requested => {
                                conn.as_mut().graceful_shutdown();
                                if !activity.has_request() {
                                    return;
                                }
                                conn.await
                            }
                            result = conn.as_mut() => result,
                        };
                        if let Err(e) = result {
                            warn!(peer = %peer, error = %e, "connection task ended with error");
                        }
                    }
                    .instrument(conn_span),
                );
            }
        }
    }

    drop(listener);
    let started = tokio::time::Instant::now();
    while tasks.try_join_next().is_some() {}
    let connections = tasks.len();
    drain_signal.notify_waiters();
    let drain = async { while tasks.join_next().await.is_some() {} };
    let cancelled = match tokio::time::timeout(DEFAULT_DRAIN_TIMEOUT, drain).await {
        Ok(()) => 0,
        Err(_) => {
            let cancelled = tasks.len();
            tasks.shutdown().await;
            cancelled
        }
    };
    Ok(ServerStop {
        connections,
        cancelled,
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    })
}

/// A connection is busy from handler entry until the transport flushes the end of the response.
#[derive(Clone, Copy)]
#[repr(u8)]
enum RequestState {
    Idle = 0,
    Active,
    Flushing,
}

/// Shutdown immediately closes any connection that is not busy.
#[derive(Default)]
struct ConnectionActivity(AtomicU8);

impl ConnectionActivity {
    fn start_request(self: &Arc<Self>) -> ActiveRequest {
        self.0.store(RequestState::Active as u8, Ordering::Relaxed);
        ActiveRequest(self.clone())
    }

    fn has_request(&self) -> bool {
        self.0.load(Ordering::Relaxed) != RequestState::Idle as u8
    }

    fn response_finished(&self) {
        self.0
            .store(RequestState::Flushing as u8, Ordering::Relaxed);
    }

    fn response_flushed(&self) {
        if self.0.load(Ordering::Relaxed) == RequestState::Flushing as u8 {
            self.0.store(RequestState::Idle as u8, Ordering::Relaxed);
        }
    }
}

struct ActiveRequest(Arc<ConnectionActivity>);

impl Drop for ActiveRequest {
    fn drop(&mut self) {
        self.0.response_finished();
    }
}

struct DrainingBody {
    body: ResponseBody,
    _request: ActiveRequest,
}

impl Body for DrainingBody {
    type Data = bytes::Bytes;
    type Error = crate::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.body).poll_frame(cx)
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

struct DrainIo<I> {
    io: I,
    activity: Arc<ConnectionActivity>,
}

impl<I: Read + Unpin> Read for DrainIo<I> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: ReadBufCursor<'_>,
    ) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_read(cx, buf)
    }
}

impl<I: Write + Unpin> Write for DrainIo<I> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.io).poll_write(cx, buf)
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        bufs: &[IoSlice<'_>],
    ) -> Poll<io::Result<usize>> {
        Pin::new(&mut self.io).poll_write_vectored(cx, bufs)
    }

    fn is_write_vectored(&self) -> bool {
        self.io.is_write_vectored()
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        std::task::ready!(Pin::new(&mut self.io).poll_flush(cx))?;
        self.activity.response_flushed();
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        Pin::new(&mut self.io).poll_shutdown(cx)
    }
}
