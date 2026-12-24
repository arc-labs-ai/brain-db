//! Connection layer — Tokio TCP accept loop with optional rustls TLS.
//!
//! ## What it ships
//!
//! - `TcpListener::bind` on `config.server.listen_addr` with
//!   `SO_REUSEADDR`.
//! - Optional `tokio_rustls::TlsAcceptor` wrap on accepted streams.
//! - Per-connection task: applies `TCP_NODELAY` + `SO_KEEPALIVE`,
//!   reads one frame at a time with a per-frame read timeout, validates
//!   with [`brain_protocol::Frame::decode_with_max`], runs the
//!   HELLO/WELCOME/AUTH handshake, then the dispatch loop.
//! - Graceful shutdown via a `watch::channel`-based [`ShutdownSignal`]
//!   shared with `main`.
//! - Admission control at accept time via [`gate::ConnectionGate`]: a
//!   process-wide live-connection cap sized from the descriptor budget
//!   ([`brain_core::bounds::MachineBounds::max_connections`]) and a
//!   per-peer-IP cap that is a tenant's share of it
//!   ([`per_peer_connection_cap`]). A cap of `0` means unlimited for that
//!   dimension.
//!
//! ## Not wired
//!
//! - Per-space connection limits.
//! - mTLS.

#![cfg(target_os = "linux")]

use std::collections::HashMap;
use std::io;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::envelope::response::{
    ErrorCategoryWire, ErrorCodeWire, ErrorResponse, ResponseBody,
};
use brain_protocol::error::{ErrorCategory, ErrorCode};
use brain_protocol::{Frame, Header, HEADER_SIZE, MAX_PAYLOAD_BYTES};
use socket2::{SockRef, TcpKeepalive};
use tokio::io::{split, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::{TcpListener, TcpSocket, TcpStream};
use tokio::sync::{watch, Semaphore};
use tokio::task::{JoinHandle, JoinSet};
use tokio_rustls::rustls::ServerConfig;
use tokio_rustls::TlsAcceptor;
use tracing::{debug, info, warn, Instrument as _};

pub use super::dispatch::Topology;

use super::dispatch::{
    build_server_ping_frame, dispatch_frame, error_frame, error_frame_from_op_error,
    run_op_dispatch, Action, CancelSubscribe, ConnState, IdleTimer, SubscribeStart, Tick,
    TxnRouteOutcome,
};
use crate::shard::ShardHandle;
use crate::subscribe::{
    build_cancel_stream_ack_frame, build_unsubscribe_response_frame,
    empty_subscription_event_frame, ShardEventHub, SubscriptionRegistry, SubscriptionSetup,
    SubscriptionSlot,
};

// Declared as a child module here (rather than a sibling under `network`) so the
// relative `#[path]` resolves identically whether this file is compiled as
// `network::connection` in the binary or root-mounted as `connection` by each
// integration-test binary's `#[path]` mount.
#[path = "gate.rs"]
pub mod gate;
use gate::ConnectionGate;

const PRE_AUTH_MAX_PAYLOAD_BYTES: u32 = 64 * 1024;

// ---------------------------------------------------------------------------
// Shutdown signal
// ---------------------------------------------------------------------------

/// Edge-triggered shutdown channel. `signal()` flips the value to
/// `true`; every receiver (the listener + every per-connection task)
/// observes the flip either immediately via [`Self::is_signalled`] or
/// asynchronously via [`Self::recv`]. Built on `tokio::sync::watch` so
/// late observers don't miss the edge — unlike `Notify::notify_waiters`
/// which only wakes currently-parked tasks.
#[derive(Clone)]
pub struct ShutdownSignal(watch::Receiver<bool>);

/// Producer half: hold this in `main` (or the test scaffold). Dropping
/// it has no effect on receivers — call [`Self::signal`] explicitly.
pub struct ShutdownTrigger(watch::Sender<bool>);

impl ShutdownSignal {
    /// Create a fresh signal pair (un-signalled by default).
    #[must_use]
    pub fn channel() -> (ShutdownTrigger, ShutdownSignal) {
        let (tx, rx) = watch::channel(false);
        (ShutdownTrigger(tx), ShutdownSignal(rx))
    }

    /// Has the trigger fired yet? Non-blocking.
    pub fn is_signalled(&self) -> bool {
        *self.0.borrow()
    }

    /// Resolve when the trigger fires. Returns immediately if it has
    /// already fired (i.e. value is already `true` and the receiver
    /// hasn't acknowledged it).
    pub async fn recv(&mut self) {
        if self.is_signalled() {
            return;
        }
        // `changed()` returns `Err(_)` only when the sender drops; for
        // the connection layer that's equivalent to shutdown.
        let _ = self.0.changed().await;
    }
}

impl ShutdownTrigger {
    pub fn signal(&self) {
        let _ = self.0.send(true);
    }
}

// ---------------------------------------------------------------------------
// Public surface
// ---------------------------------------------------------------------------

/// Subscriptions one connection may hold open at once.
///
/// A subscription is a broadcast receiver and a task; it pins no request body
/// and takes no slot in a shard's queue, so what bounds it is how many live
/// receivers and tasks one connection may register, not what the shards can
/// admit. Over the cap `SUBSCRIBE` is answered `StreamLimitExceeded` rather
/// than registering an unbounded number of them.
pub const MAX_CONCURRENT_SUBSCRIPTIONS: u32 = 1024;

/// Per-listener tuning knobs.
#[derive(Clone, Debug)]
pub struct ConnectionLimits {
    /// Maximum payload bytes accepted by `Frame::decode_with_max`.
    /// Defaults to `brain_protocol::MAX_PAYLOAD_BYTES`, the whole range
    /// of the header's 24-bit length field (16 MiB - 1).
    pub max_payload_bytes: u32,
    /// Mid-frame read budget. Applies AFTER the first byte of a
    /// frame arrives — so a connection that starts a frame and then
    /// stalls mid-header / mid-payload is closed within this window.
    /// Inter-frame idle (the wait BETWEEN frames, while no bytes
    /// are on the wire) is governed by `idle_timeout` + the
    /// SERVER_PING path instead; bounding it here too closes idle
    /// connections before the application-level keepalive can fire.
    pub read_timeout: Duration,
    /// Interval before AUTH must arrive after WELCOME. Defaults to 30 s.
    pub auth_timeout: Duration,
    /// Idle window before the server emits SERVER_PING. Defaults to
    /// 300 s.
    pub idle_timeout: Duration,
    /// Window for CLIENT_PONG to arrive after SERVER_PING. Defaults to
    /// 30 s.
    pub ping_timeout: Duration,
    /// Outgoing-frame channel capacity. Bounds memory under sustained
    /// load; if the writer can't keep up, sub-tasks back-pressure on
    /// `send_async` and the read loop naturally slows down.
    pub outgoing_capacity: usize,
    /// Maximum concurrent connections accepted process-wide; `0` disables
    /// the cap. Excess connections are dropped at accept time, before any
    /// TLS or handshake work.
    pub max_connections: usize,
    /// Maximum concurrent connections accepted from a single peer IP; `0`
    /// disables the cap. Bounds the blast radius of a single noisy source.
    /// Sized by [`per_peer_connection_cap`].
    pub max_connections_per_ip: usize,
    /// In-flight op-dispatch requests one connection may hold at once.
    ///
    /// Each dispatched request pins its body — up to `max_payload_bytes` — and
    /// takes a slot in a shard's queue until the shard answers, so the cap is
    /// what the process can admit across every shard and not a figure of its
    /// own. Over it the server answers `StreamLimitExceeded` rather than
    /// spawning op tasks a shard cannot reach for.
    pub max_concurrent_requests: u32,
    /// Subscriptions one connection may hold open at once.
    ///
    /// Capped at [`MAX_CONCURRENT_SUBSCRIPTIONS`], which is its own bound: a
    /// subscription consumes neither a request body nor a shard queue slot.
    pub max_concurrent_subscriptions: u32,
}

impl ConnectionLimits {
    /// The limits a process sized by `bounds` enforces: the live-connection
    /// cap is the table's share of the descriptor limit and the request cap is
    /// what the process admits across every shard.
    #[must_use]
    pub fn for_bounds(bounds: &brain_core::bounds::MachineBounds) -> Self {
        Self {
            max_payload_bytes: MAX_PAYLOAD_BYTES as u32,
            read_timeout: Duration::from_secs(30),
            auth_timeout: Duration::from_secs(30),
            idle_timeout: Duration::from_secs(300),
            ping_timeout: Duration::from_secs(30),
            outgoing_capacity: 256,
            max_connections: bounds.max_connections,
            max_connections_per_ip: per_peer_connection_cap(bounds.max_connections),
            // The requests every shard together dispatches, each shard its
            // slice of the request share of available memory. A connection
            // allowed more would spawn op tasks that pin their bodies while
            // no shard can reach for them.
            max_concurrent_requests: u32::try_from(bounds.max_dispatched_requests)
                .unwrap_or(u32::MAX),
            max_concurrent_subscriptions: MAX_CONCURRENT_SUBSCRIPTIONS,
        }
    }
}

/// The live connections one peer IP may hold: a
/// [`brain_core::bounds::TENANT_SHARE_DIVISOR`]th of the process-wide
/// connection cap, and at least one.
///
/// A peer is held to the share of process capacity one tenant may hold, so
/// at least that many saturating peers are needed to fill the gate and the
/// rest stays open to every other source. The cap always leaves room for
/// another peer: `max_connections` is never below
/// [`brain_core::bounds::MIN_CONNECTIONS`], which exceeds one share's floor.
/// Request capacity does not narrow it further, because one connection may
/// already carry every request the shards dispatch
/// ([`brain_core::bounds::MachineBounds::max_dispatched_requests`]); the
/// connection count is bounded by descriptors alone. A gateway fronting many
/// clients connects from one IP and is held to the same share.
#[must_use]
pub fn per_peer_connection_cap(max_connections: usize) -> usize {
    (max_connections / brain_core::bounds::TENANT_SHARE_DIVISOR).max(1)
}

impl Default for ConnectionLimits {
    /// The limits of the installed sizing table, so these limits must be
    /// constructed after the bounds are installed.
    fn default() -> Self {
        Self::for_bounds(brain_core::bounds::active())
    }
}

/// Live connection counters surfaced via the admin `/metrics`
/// endpoint. Covers closed-by-reason + frame send/recv
/// counters and frame_size_bytes histograms.
pub struct ConnectionMetrics {
    pub active: AtomicU64,
    pub total: AtomicU64,
    /// Connections shed at accept time by the admission gate (global or
    /// per-IP cap), before any TLS/handshake work.
    pub rejected: AtomicU64,
    /// Per-reason close counters; indexed by [`CloseReason::idx`].
    pub closed_by_reason: [AtomicU64; CloseReason::COUNT],
    pub frame_send_total: AtomicU64,
    pub frame_recv_total: AtomicU64,
    /// Raw-mode histograms of
    /// outbound / inbound frame size in bytes. `Histogram::new` with
    /// [`FRAME_BYTES_BUCKETS`] gives an exact `_sum`.
    pub frame_send_bytes: crate::metrics::histogram::Histogram,
    pub frame_recv_bytes: crate::metrics::histogram::Histogram,
}

/// Frame-size histogram bucket bounds in **bytes**. Covers tiny
/// control frames (PONG, BYE, ~32 B) through the hard
/// 16 MiB payload max, with extra resolution in the 1-64 KiB band
/// where most request/response payloads land.
pub const FRAME_BYTES_BUCKETS: &[f64] = &[
    64.0,
    256.0,
    1_024.0,
    4_096.0,
    16_384.0,
    65_536.0,
    262_144.0,
    1_048_576.0,
    4_194_304.0,
    16_777_216.0,
];

impl Default for ConnectionMetrics {
    fn default() -> Self {
        Self {
            active: AtomicU64::new(0),
            total: AtomicU64::new(0),
            rejected: AtomicU64::new(0),
            closed_by_reason: Default::default(),
            frame_send_total: AtomicU64::new(0),
            frame_recv_total: AtomicU64::new(0),
            frame_send_bytes: crate::metrics::histogram::Histogram::new(FRAME_BYTES_BUCKETS),
            frame_recv_bytes: crate::metrics::histogram::Histogram::new(FRAME_BYTES_BUCKETS),
        }
    }
}

/// Stable close-reason set expects on
/// `brain_connections_closed_total{reason=}`. Order is the
/// label-emission order; the indexed array in
/// [`ConnectionMetrics::closed_by_reason`] uses this same order.
#[derive(Clone, Copy, Debug)]
pub enum CloseReason {
    Bye,
    ProtocolError,
    Timeout,
    Eof,
    Fatal,
}

impl CloseReason {
    pub const COUNT: usize = 5;

    /// Lookup label used by `brain_connections_closed_total{reason=}`.
    /// Reserved for diagnostics that report the close cause without
    /// going through the metric registry; the exposition path uses
    /// [`CLOSE_REASONS`] indexed by [`Self::idx`] instead.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            CloseReason::Bye => "bye",
            CloseReason::ProtocolError => "protocol_error",
            CloseReason::Timeout => "timeout",
            CloseReason::Eof => "eof",
            CloseReason::Fatal => "fatal",
        }
    }

    #[must_use]
    pub fn idx(self) -> usize {
        match self {
            CloseReason::Bye => 0,
            CloseReason::ProtocolError => 1,
            CloseReason::Timeout => 2,
            CloseReason::Eof => 3,
            CloseReason::Fatal => 4,
        }
    }
}

/// Label strings for `brain_connections_closed_total{reason=}` in
/// the same order as [`ConnectionMetrics::closed_by_reason`].
pub const CLOSE_REASONS: [&str; CloseReason::COUNT] =
    ["bye", "protocol_error", "timeout", "eof", "fatal"];

impl ConnectionMetrics {
    /// Bump the per-reason close counter.
    pub fn record_close(&self, reason: CloseReason) {
        self.closed_by_reason[reason.idx()].fetch_add(1, Ordering::Relaxed);
    }

    /// Bump the outbound frame counter and observe the frame size.
    pub fn observe_send(&self, bytes: usize) {
        self.frame_send_total.fetch_add(1, Ordering::Relaxed);
        self.frame_send_bytes.observe(bytes as f64);
    }

    /// Bump the inbound frame counter and observe the frame size.
    pub fn observe_recv(&self, bytes: usize) {
        self.frame_recv_total.fetch_add(1, Ordering::Relaxed);
        self.frame_recv_bytes.observe(bytes as f64);
    }
}

/// Decrement `active` when this guard drops. Survives panic and
/// early-return paths inside the per-connection task.
struct ConnectionGuard {
    metrics: Arc<ConnectionMetrics>,
}

impl Drop for ConnectionGuard {
    fn drop(&mut self) {
        self.metrics.active.fetch_sub(1, Ordering::Relaxed);
    }
}

/// Unbound listener config. Call [`ConnectionListener::bind`] to
/// produce a [`BoundConnectionListener`] (which exposes
/// [`BoundConnectionListener::local_addr`] before
/// [`BoundConnectionListener::serve`]).
pub struct ConnectionListener {
    listen_addr: SocketAddr,
    tls: Option<Arc<ServerConfig>>,
    topology: Topology,
    /// Cross-shard event hub. Built once per listener
    /// at construction time; spawns one bridge task per shard that
    /// drains the shard's per-process flume Receiver into a
    /// `broadcast::Sender`. Per-connection `SubscriptionRegistry`s
    /// subscribe to the right shard's broadcast.
    event_hub: ShardEventHub,
    /// Live counters surfaced by the admin server.
    metrics: Arc<ConnectionMetrics>,
    limits: ConnectionLimits,
    shutdown: ShutdownSignal,
    /// Whether a loopback peer on cleartext TCP counts as a confidential
    /// transport. See [`Self::with_loopback_confidential`].
    loopback_confidential: bool,
}

/// Listener that has already opened its TCP socket. The address is
/// observable via [`Self::local_addr`] before [`Self::serve`] is awaited.
pub struct BoundConnectionListener {
    listener: TcpListener,
    local_addr: SocketAddr,
    tls: Option<Arc<ServerConfig>>,
    topology: Topology,
    event_hub: ShardEventHub,
    metrics: Arc<ConnectionMetrics>,
    limits: ConnectionLimits,
    shutdown: ShutdownSignal,
    loopback_confidential: bool,
}

impl ConnectionListener {
    pub fn new(
        listen_addr: SocketAddr,
        tls: Option<Arc<ServerConfig>>,
        topology: Topology,
        metrics: Arc<ConnectionMetrics>,
        limits: ConnectionLimits,
        shutdown: ShutdownSignal,
    ) -> Self {
        // Spawn the per-shard event bridge tasks now so every
        // connection sees the same hub. The bridges live for the
        // lifetime of the process (or until the shards' flume
        // Receivers return Err — i.e., shard shutdown).
        let event_hub = ShardEventHub::spawn(&topology.shards);
        Self {
            listen_addr,
            tls,
            topology,
            event_hub,
            metrics,
            limits,
            shutdown,
            loopback_confidential: false,
        }
    }

    /// Whether a loopback peer on cleartext TCP counts as a confidential
    /// transport for a secret.
    ///
    /// Off by default: a loopback peer is not confidential, and a provider key
    /// is accepted over TLS only. A same-host forwarder (socat,
    /// `kubectl port-forward`, a plain TCP proxy) makes every remote client
    /// appear as a loopback peer, so turn this on only when nothing forwards
    /// to the port.
    #[must_use]
    pub fn with_loopback_confidential(mut self, trusted: bool) -> Self {
        self.loopback_confidential = trusted;
        self
    }

    /// Bind the TCP socket. The returned [`BoundConnectionListener`]
    /// exposes the actual bound address (useful when `listen_addr`
    /// specifies port 0 for ephemeral binding in tests).
    pub fn bind(self) -> io::Result<BoundConnectionListener> {
        let listener = bind_listener(self.listen_addr)?;
        let local_addr = listener.local_addr()?;
        debug!(
            addr = %local_addr,
            tls = self.tls.is_some(),
            "connection listener bound"
        );
        Ok(BoundConnectionListener {
            listener,
            local_addr,
            tls: self.tls,
            topology: self.topology,
            event_hub: self.event_hub,
            metrics: self.metrics,
            limits: self.limits,
            shutdown: self.shutdown,
            loopback_confidential: self.loopback_confidential,
        })
    }
}

impl BoundConnectionListener {
    /// The address the socket is actually bound to. With a `:0` port in
    /// `listen_addr`, this is the kernel-assigned ephemeral port.
    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Serve until the shutdown signal fires.
    ///
    /// Returns once the accept loop has exited. Per-connection tasks
    /// that were already running are NOT awaited here — they observe
    /// the same `shutdown` notify and unwind on their own. Graceful
    /// shutdown layers a JoinSet-based drain over this.
    pub async fn serve(mut self) -> io::Result<SocketAddr> {
        let local_addr = self.local_addr;
        debug!(addr = %local_addr, "connection listener accepting");

        let acceptor = self.tls.clone().map(TlsAcceptor::from);
        let gate = ConnectionGate::new(
            self.limits.max_connections,
            self.limits.max_connections_per_ip,
        );

        loop {
            tokio::select! {
                biased;
                () = self.shutdown.recv() => {
                    debug!(addr = %local_addr, "connection listener shutdown signalled");
                    return Ok(local_addr);
                }
                accepted = self.listener.accept() => {
                    let (stream, peer) = match accepted {
                        Ok(p) => p,
                        Err(e) => {
                            warn!(error = %e, "accept failed");
                            continue;
                        }
                    };
                    if let Err(e) = configure_tcp(&stream) {
                        warn!(peer = %peer, error = %e, "TCP option setup failed");
                    }
                    // Admission caps, enforced before any TLS or handshake work
                    // so a connection flood is shed as cheaply as possible. The
                    // guard rides with the per-connection task and frees its
                    // global + per-IP slot when that task ends, however it ends.
                    let admission = match gate.try_admit(peer.ip()) {
                        Some(guard) => guard,
                        None => {
                            self.metrics.rejected.fetch_add(1, Ordering::Relaxed);
                            debug!(peer = %peer, "connection rejected: admission cap reached");
                            continue;
                        }
                    };
                    let acceptor = acceptor.clone();
                    let shutdown = self.shutdown.clone();
                    let limits = self.limits.clone();
                    let topology = self.topology.clone();
                    let event_hub = self.event_hub.clone();
                    let metrics = self.metrics.clone();
                    let loopback_confidential = self.loopback_confidential;
                    // Counter bookkeeping. `_guard`
                    // decrements `active` on drop — handles every
                    // exit path including TLS handshake failure.
                    metrics.total.fetch_add(1, Ordering::Relaxed);
                    metrics.active.fetch_add(1, Ordering::Relaxed);
                    tokio::spawn(async move {
                        let _guard = ConnectionGuard {
                            metrics: metrics.clone(),
                        };
                        // Released when this task ends, freeing the gate slots.
                        let _admission = admission;
                        let result = match acceptor {
                            Some(acceptor) => match acceptor.accept(stream).await {
                                Ok(tls_stream) => {
                                    // TLS: the transport protects its contents,
                                    // so this connection may carry a secret.
                                    serve_connection(
                                        tls_stream, topology, event_hub, limits, shutdown,
                                        metrics.clone(), true,
                                    )
                                    .await
                                }
                                Err(e) => {
                                    debug!(peer = %peer, error = %e, "TLS handshake failed");
                                    return;
                                }
                            },
                            None => {
                                // Cleartext TCP. A loopback peer is
                                // confidential only when the operator has not
                                // turned that off: nothing leaves the host, so
                                // there is no network path to read it from,
                                // unless a same-host forwarder fronts the port.
                                serve_connection(
                                    stream, topology, event_hub, limits, shutdown,
                                    metrics.clone(),
                                    loopback_confidential && peer.ip().is_loopback(),
                                )
                                .await
                            }
                        };
                        if let Err(e) = result {
                            debug!(peer = %peer, error = %e, "connection ended");
                        }
                    });
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Per-connection task
// ---------------------------------------------------------------------------

/// One connection's lifetime. Splits the stream into
/// reader + writer halves and runs three loops:
///
/// 1. **Reader** — pulls frames from the socket, decides via
///    [`super::dispatch::dispatch_frame`] whether to handle inline,
///    spawn a per-op dispatch sub-task, or close. Drives the idle /
///    auth timer in the same `select!`.
/// 2. **Writer** — drains a per-connection `flume` queue and writes
///    bytes to the socket.
/// 3. **Op sub-tasks** — `tokio::spawn`-ed per data-plane request;
///    await the shard reply, encode the response frame, push it into
///    the writer queue.
///
/// The Tokio↔Glommio boundary lives in `ShardHandle::dispatch_op`
/// (which sends through a `flume::Sender<ShardRequest>`). The
/// per-connection task is fully Tokio-side; only the shard handler
/// runs inside Glommio.
/// What the receiver loop needs to know about the connection's channel: the
/// limits it enforces, and whether the transport protects its contents.
///
/// These travel together because both are fixed at accept time and describe
/// the same thing — the channel this connection speaks over.
struct Channel<'a> {
    limits: &'a ConnectionLimits,
    /// TLS, mTLS, or a loopback peer. Ops that accept a secret from the
    /// client refuse when this is false.
    confidential: bool,
}

/// `transport_confidential` says whether this connection's transport
/// protects its contents — TLS, mTLS, or a loopback peer. Ops that accept
/// a secret from the client refuse when it is false.
async fn serve_connection<S>(
    stream: S,
    topology: Topology,
    event_hub: ShardEventHub,
    limits: ConnectionLimits,
    shutdown: ShutdownSignal,
    metrics: Arc<ConnectionMetrics>,
    transport_confidential: bool,
) -> io::Result<()>
where
    S: AsyncRead + AsyncWrite + Send + Unpin + 'static,
{
    let (mut read_half, write_half) = split(stream);
    let (frame_tx, frame_rx) = flume::bounded::<OutgoingFrame>(limits.outgoing_capacity);
    let writer_metrics = metrics.clone();
    let writer = tokio::spawn(writer_loop(write_half, frame_rx, writer_metrics));

    // Each connection gets its own SubscriptionRegistry.
    // It reuses the listener-wide `ShardEventHub` to subscribe to per-
    // shard broadcasts.
    let subscriptions = Arc::new(SubscriptionRegistry::new(
        event_hub,
        limits.max_concurrent_subscriptions as usize,
    ));

    // The receiver loop returns the session id it minted at
    // HELLO/WELCOME (or all-zero when the connection died pre-handshake)
    // plus whether the connection ever opened a transaction. We need both
    // post-loop to drive the auto-abort sweep below.
    let (result, connection_id, opened_txn) = receiver_loop(
        &mut read_half,
        &topology,
        Channel {
            limits: &limits,
            confidential: transport_confidential,
        },
        shutdown,
        frame_tx.clone(),
        subscriptions,
        metrics.clone(),
    )
    .await;

    // Dropping the last frame_tx closes the writer queue → writer_loop
    // returns. (The op-dispatch sub-tasks each cloned the sender; we
    // can't await them here because we'd block shutdown. They drop
    // their senders as they complete, and the writer task awaits its
    // own channel close cooperatively.)
    drop(frame_tx);
    let _ = writer.await;

    // On TXN_ABORT or connection drop before commit, none of the
    // operations take effect. Any txn
    // this session opened (TXN_BEGIN without a matching COMMIT/ABORT)
    // is still buffering work on its target shard; sweep every shard
    // and discard the buffer. A connection that never opened a txn has
    // nothing to abort, so skip the per-shard sweep entirely (the common
    // case). Pre-handshake disconnects carry an all-zero connection_id and
    // can't have opened a txn, so they never reach the sweep either.
    if needs_orphan_sweep(opened_txn, connection_id) {
        abort_orphaned_transactions(&topology.shards, connection_id).await;
    }

    result
}

/// Whether the disconnect-time orphan-txn sweep needs to run for this
/// connection. Only a connection that actually opened a transaction can
/// have orphans to abort; everything else (the common case) skips the
/// per-shard fan-out entirely. An all-zero `connection_id` (pre-handshake
/// disconnect / in-process test) can never have opened a txn, so it is
/// excluded too — defense-in-depth alongside the `opened_txn` latch.
fn needs_orphan_sweep(opened_txn: bool, connection_id: [u8; 16]) -> bool {
    opened_txn && connection_id != [0u8; 16]
}

/// Fan an auto-abort sweep across every shard so any txn the
/// just-dropped session opened is discarded immediately, not lazily
/// at the per-txn timeout. Logs a single info line summarising the
/// abort count when at least one txn was swept; stays silent on the
/// common "session never opened a txn" path.
///
/// Callers gate this on [`needs_orphan_sweep`], so it is only reached for
/// connections that actually opened a transaction. The all-zero
/// `connection_id` short-circuit remains as a belt-and-suspenders guard —
/// `TxnStore::abort_orphaned_for_connection` enforces the same, but skipping
/// the cross-runtime hop avoids a wasted per-shard message.
async fn abort_orphaned_transactions(shards: &[ShardHandle], connection_id: [u8; 16]) {
    if connection_id == [0u8; 16] {
        return;
    }
    let mut total_aborted = 0usize;
    for shard in shards.iter() {
        match shard.abort_orphaned_for_connection(connection_id).await {
            Ok(n) => total_aborted += n,
            Err(e) => {
                debug!(
                    error = %e,
                    "auto-abort sweep: shard unreachable (already shutting down?)"
                );
            }
        }
    }
    if total_aborted > 0 {
        info!(
            connection_id = %uuid::Uuid::from_bytes(connection_id),
            aborted = total_aborted,
            "auto-aborted orphaned transactions on disconnect"
        );
    }
}

// One outgoing frame: bytes pre-encoded, with an optional "close after
// this frame" hint that lets the writer loop tear down on the right
// frame (BYE, fatal ERROR).
pub struct OutgoingFrame {
    bytes: Vec<u8>,
    close_after: bool,
}

impl OutgoingFrame {
    /// A pre-encoded frame after which the connection stays open.
    pub fn new(bytes: Vec<u8>) -> Self {
        Self {
            bytes,
            close_after: false,
        }
    }
}

async fn writer_loop<W>(
    mut write: W,
    rx: flume::Receiver<OutgoingFrame>,
    metrics: Arc<ConnectionMetrics>,
) where
    W: AsyncWrite + Unpin,
{
    while let Ok(out) = rx.recv_async().await {
        if let Err(e) = write.write_all(&out.bytes).await {
            debug!(error = %e, "writer flush failed");
            break;
        }
        if let Err(e) = write.flush().await {
            debug!(error = %e, "writer flush failed");
            break;
        }
        metrics.observe_send(out.bytes.len());
        if out.close_after {
            break;
        }
    }
}

async fn receiver_loop<R>(
    read: &mut R,
    topology: &Topology,
    channel: Channel<'_>,
    mut shutdown: ShutdownSignal,
    frame_tx: flume::Sender<OutgoingFrame>,
    subscriptions: Arc<SubscriptionRegistry>,
    metrics: Arc<ConnectionMetrics>,
) -> (io::Result<()>, [u8; 16], bool)
where
    R: AsyncRead + Unpin,
{
    let Channel {
        limits,
        confidential,
    } = channel;
    let mut state = ConnState::new(confidential);
    let mut idle = IdleTimer::new(limits.idle_timeout, limits.ping_timeout);
    let mut handshake_deadline = Some(tokio::time::Instant::now() + limits.auth_timeout);

    // Per-connection in-flight op budget — one owned permit per dispatched
    // request, held for the request's lifetime. Bounds the number of
    // concurrently-spawned op tasks (each pins its request body in memory
    // and a slot in the shard queue) to the requests this process admits
    // across every shard; without it a client that pipelines requests without
    // reading responses grows tasks + memory without limit.
    let request_limit = limits.max_concurrent_requests.max(1) as usize;
    let op_limiter = Arc::new(Semaphore::new(request_limit));

    let mut in_flight = HashMap::<u32, InFlightRequest>::new();

    // Dropping the setup task set aborts in-flight work on connection exit.
    let mut subscribe_setups = JoinSet::<()>::new();

    // The receiver loop owns the routing table. The sender stays alive for
    // the connection lifetime so the outcome receiver never sees closure.
    let (txn_outcome_tx, txn_outcome_rx) = flume::unbounded::<TxnRouteOutcome>();

    // Return helper so every exit path surfaces the session id the
    // caller needs for the disconnect-time txn sweep.
    macro_rules! exit {
        ($result:expr) => {{
            subscriptions.close();
            return ($result, state.connection_id, state.opened_txn);
        }};
    }

    loop {
        // Compute the next deadline: handshake timeout while pre-AUTH,
        // idle / ping timeout post-AUTH.
        let next_deadline = match handshake_deadline {
            Some(d) => d,
            None => idle.next_deadline(),
        };

        let max_payload_bytes = if handshake_deadline.is_some() {
            limits.max_payload_bytes.min(PRE_AUTH_MAX_PAYLOAD_BYTES)
        } else {
            limits.max_payload_bytes
        };

        tokio::select! {
            biased;
            () = shutdown.recv() => exit!(Ok(())),
            _ = tokio::time::sleep_until(next_deadline) => {
                if handshake_deadline.is_some() {
                    // — auth timeout before AUTH_OK.
                    let frame = build_close_error_frame(
                        ErrorCode::Unauthenticated,
                        "handshake timeout (no AUTH within auth_timeout)",
                    );
                    let _ = frame_tx.send_async(OutgoingFrame {
                        bytes: frame.encode(),
                        close_after: true,
                    }).await;
                    exit!(Ok(()));
                }
                match idle.fire() {
                    Tick::SendPing => {
                        let frame = build_server_ping_frame();
                        if frame_tx.send_async(OutgoingFrame {
                            bytes: frame.encode(),
                            close_after: false,
                        }).await.is_err() {
                            exit!(Ok(()));
                        }
                    }
                    Tick::Close => {
                        // SERVER_PING went unanswered past ping_timeout.
                        metrics.record_close(CloseReason::Timeout);
                        exit!(Ok(()));
                    }
                }
            }
            // Keep a partial frame read alive while settling route outcomes.
            result = async {
                let read_frame = read_one_frame(read, max_payload_bytes, limits.read_timeout);
                tokio::pin!(read_frame);
                loop {
                    tokio::select! {
                        biased;
                        outcome = txn_outcome_rx.recv_async() => {
                            if let Ok(outcome) = outcome {
                                state.txn_shards.apply_outcome(outcome);
                            }
                        }
                        Some(result) = subscribe_setups.join_next(), if !subscribe_setups.is_empty() => {
                            if let Err(error) = result {
                                warn!(panicked = error.is_panic(), "subscription setup task failed");
                            }
                        }
                        result = &mut read_frame => break result,
                    }
                }
            } => {
                idle.on_frame_received();
                match result {
                    Ok(frame) => {
                        // Wire size = fixed header + payload bytes.
                        metrics.observe_recv(HEADER_SIZE + frame.payload.len());
                        let action = dispatch_frame(frame, &mut state, topology);
                        // Once handshake is complete, drop the auth deadline.
                        if matches!(
                            state.phase,
                            super::dispatch::ConnPhase::Established { .. }
                        ) {
                            handshake_deadline = None;
                        }
                        match action {
                            Action::Inline(frame) => {
                                if frame_tx.send_async(OutgoingFrame {
                                    bytes: frame.encode(),
                                    close_after: false,
                                }).await.is_err() {
                                    exit!(Ok(()));
                                }
                            }
                            Action::OpDispatch(op) => {
                                // Latch that this connection opened (or tried to
                                // open) a transaction, so the disconnect-time
                                // orphan sweep runs for it. Connections that
                                // never send TXN_BEGIN skip the sweep entirely.
                                if matches!(
                                    op.req,
                                    brain_protocol::envelope::request::RequestBody::TxnBegin(_)
                                ) {
                                    state.opened_txn = true;
                                }
                                // Enforce the advertised per-connection stream
                                // cap: take a permit for this op's lifetime, or
                                // reject with StreamLimitExceeded. try_acquire
                                // (non-blocking) so a saturated connection gets a
                                // clear error instead of head-of-line-blocking
                                // unrelated control frames on the receiver loop.
                                in_flight.retain(|_, request| !request.task.is_finished());
                                let stream_limit = (
                                    ErrorCode::StreamLimitExceeded,
                                    "per-connection concurrent stream limit reached",
                                );
                                let admission = if in_flight.contains_key(&op.stream_id) {
                                    Err((ErrorCode::InvalidArgument, "stream already has an in-flight request"))
                                } else if in_flight.len() == request_limit {
                                    Err(stream_limit)
                                } else {
                                    op_limiter.clone().try_acquire_owned().map_err(|_| stream_limit)
                                };
                                let permit = match admission {
                                    Ok(p) => p,
                                    Err((code, message)) => {
                                        if let brain_protocol::envelope::request::RequestBody::TxnBegin(begin) = &op.req {
                                            state.txn_shards.reject_begin(&begin.txn_id);
                                        }
                                        let frame = op.refuse(error_frame(op.stream_id, code, message));
                                        if frame_tx
                                            .send_async(OutgoingFrame {
                                                bytes: frame.encode(),
                                                close_after: false,
                                            })
                                            .await
                                            .is_err()
                                        {
                                            exit!(Ok(()));
                                        }
                                        continue;
                                    }
                                };
                                let shards = topology.shards.clone();
                                let tx = frame_tx.clone();
                                // Only txn lifecycle ops report a route outcome;
                                // hand the sender to the task only for those so
                                // the common path pays no clone.
                                let txn_outcome_tx = if matches!(
                                    op.req,
                                    brain_protocol::envelope::request::RequestBody::TxnBegin(_)
                                        | brain_protocol::envelope::request::RequestBody::TxnCommit(_)
                                        | brain_protocol::envelope::request::RequestBody::TxnAbort(_)
                                ) {
                                    Some(txn_outcome_tx.clone())
                                } else {
                                    None
                                };
                                let stream_id = op.stream_id;
                                let cancellation = op.is_cancellable().then(|| RequestCancellation {
                                    terminal_claimed: Arc::new(AtomicBool::new(false)),
                                    refusal: op.ingress_refusal(),
                                });
                                let task_terminal = cancellation.as_ref().map(|cancel| Arc::clone(&cancel.terminal_claimed));
                                let task = tokio::spawn(
                                    async move {
                                        // Held until the task completes, then
                                        // dropped — releasing the stream slot.
                                        let _permit = permit;
                                        let frames =
                                            run_op_dispatch(op, shards, txn_outcome_tx).await;
                                        // Exactly one of the operation and CANCEL_STREAM publishes
                                        // on this stream. A response already being sent owns its EOS.
                                        if task_terminal
                                            .is_some_and(|claimed| claimed.swap(true, Ordering::Relaxed))
                                        {
                                            return;
                                        }
                                        for frame in frames {
                                            if tx
                                                .send_async(OutgoingFrame {
                                                    bytes: frame.encode(),
                                                    close_after: false,
                                                })
                                                .await
                                                .is_err()
                                            {
                                                break;
                                            }
                                        }
                                    }
                                    .in_current_span(),
                                );
                                in_flight.insert(stream_id, InFlightRequest { task, cancellation });
                            }
                            Action::Subscribe(start) => {
                                let stream_id = start.stream_id;
                                let receipt_id = start.receipt_id;
                                let counts = topology.request_metrics.clone();
                                let admission = op_limiter.clone().try_acquire_owned()
                                    .map_err(|_| crate::subscribe::OpError::StreamLimitExceeded)
                                    .and_then(|permit| {
                                        subscriptions.reserve(stream_id, start.space).map(|slot| (permit, slot))
                                    });
                                match admission {
                                    Ok((permit, slot)) => {
                                        let subscriptions = subscriptions.clone();
                                        let tx = frame_tx.clone();
                                        let shards = topology.shards.clone();
                                        let mut cancel = slot.cancellation();
                                        subscribe_setups.spawn(async move {
                                            let reply = tokio::select! {
                                                biased;
                                                result = cancel.wait_for(|cancelled| *cancelled) => {
                                                    result.ok().map(|_| empty_subscription_event_frame(stream_id))
                                                }
                                                result = handle_subscribe_start(
                                                    start, slot, &subscriptions, &tx, &shards,
                                                ) => match result {
                                                    Ok(SubscriptionSetup::Started | SubscriptionSetup::Closed) => None,
                                                    Ok(SubscriptionSetup::Cancelled) => {
                                                        Some(empty_subscription_event_frame(stream_id))
                                                    }
                                                    Err(frame) => Some(frame),
                                                },
                                            };
                                            if let Some(mut frame) = reply {
                                                counts.record_ingress_refusal(Opcode::SubscribeReq.as_u16());
                                                super::dispatch::attach_ingress_receipt(&mut frame, Opcode::SubscribeReq.as_u16(), receipt_id);
                                                let _ = tx.send_async(OutgoingFrame {
                                                    bytes: frame.encode(),
                                                    close_after: false,
                                                }).await;
                                            }
                                            drop(permit);
                                        }.in_current_span());
                                    }
                                    Err(error) => {
                                        counts.record_ingress_refusal(Opcode::SubscribeReq.as_u16());
                                        let mut frame = error.to_error_frame(stream_id);
                                        super::dispatch::attach_ingress_receipt(&mut frame, Opcode::SubscribeReq.as_u16(), receipt_id);
                                        if frame_tx.send_async(OutgoingFrame {
                                            bytes: frame.encode(),
                                            close_after: false,
                                        }).await.is_err() {
                                            exit!(Ok(()));
                                        }
                                    }
                                }
                            }
                            Action::CancelSubscribe(c) => {
                                if let CancelSubscribe::CancelStream { req, .. } = &c {
                                    let target = req.target_stream_id;
                                    if let Some(request) = in_flight.get_mut(&target) {
                                        if request.cancel(target, &frame_tx, &topology.request_metrics).await.is_err() {
                                            exit!(Ok(()));
                                        }
                                    }
                                }
                                if handle_cancel_subscribe(c, &subscriptions, &frame_tx)
                                    .await
                                    .is_err()
                                {
                                    exit!(Ok(()));
                                }
                            }
                            Action::CloseWith(frame) => {
                                let _ = frame_tx.send_async(OutgoingFrame {
                                    bytes: frame.encode(),
                                    close_after: true,
                                }).await;
                                // BYE handler routes here; other CloseWith
                                // arms (BadOpcode etc.) are protocol errors.
                                let reason = if frame.header.opcode_u16() == Opcode::Bye.as_u16() {
                                    CloseReason::Bye
                                } else {
                                    CloseReason::ProtocolError
                                };
                                metrics.record_close(reason);
                                exit!(Ok(()));
                            }
                            Action::Nothing => {}
                        }
                    }
                    Err(FrameReadError::Eof) => {
                        metrics.record_close(CloseReason::Eof);
                        exit!(Ok(()));
                    }
                    Err(FrameReadError::Protocol(code, category, detail)) => {
                        let frame = build_close_error_frame_with_category(code, category, &detail);
                        let _ = frame_tx.send_async(OutgoingFrame {
                            bytes: frame.encode(),
                            close_after: true,
                        }).await;
                        metrics.record_close(CloseReason::ProtocolError);
                        exit!(Ok(()));
                    }
                    Err(FrameReadError::Timeout) => {
                        // Per-frame read budget expired. Close quietly;
                        // the idle/SERVER_PING path is for application-
                        // level keepalive.
                        metrics.record_close(CloseReason::Timeout);
                        exit!(Ok(()));
                    }
                    Err(FrameReadError::Io(e)) => {
                        metrics.record_close(CloseReason::Fatal);
                        exit!(Err(e));
                    }
                }
            }
        }
    }
}

fn build_close_error_frame(code: ErrorCode, message: &str) -> Frame {
    build_close_error_frame_with_category(code, code.category(), message)
}

fn build_close_error_frame_with_category(
    code: ErrorCode,
    category: ErrorCategory,
    message: &str,
) -> Frame {
    let body = ResponseBody::Error(ErrorResponse {
        code: ErrorCodeWire::from(code),
        category: ErrorCategoryWire::from(category),
        message: message.to_owned(),
        details: None,
        retry_after_ms: None,
    });
    Frame::try_new(Opcode::Error.as_u16(), 0, 0, body.encode())
        .unwrap_or_else(|_| close_error_fallback_frame(code, category))
}

/// The close frame sent when a detail message does not fit a frame.
///
/// Fixed-shape and a few dozen bytes, so it fits by construction and the
/// fallback cannot re-enter itself. The connection is closing either way;
/// the code and category are what the peer needs, and the detail text is the
/// only part that can be lost.
fn close_error_fallback_frame(code: ErrorCode, category: ErrorCategory) -> Frame {
    let body = ResponseBody::Error(ErrorResponse {
        code: ErrorCodeWire::from(code),
        category: ErrorCategoryWire::from(category),
        message: "error detail exceeds the frame limit".to_owned(),
        details: None,
        retry_after_ms: None,
    });
    Frame::new(Opcode::Error.as_u16(), 0, 0, body.encode())
}

// ---------------------------------------------------------------------------
// SUBSCRIBE / UNSUBSCRIBE / CANCEL_STREAM helpers
// ---------------------------------------------------------------------------

/// Authorized access to one generation for the lifetime of a subscription.
pub struct SubscriptionOwnerLease {
    shard: ShardHandle,
    caller: brain_ops::RequestCaller,
    identity: brain_storage::SpaceIdentity,
    opening_tail: u64,
}

pub struct SubscriptionJournalPage {
    missed: Option<brain_metadata::MissedEvents>,
    events: Vec<(brain_metadata::JournalItem, Option<brain_core::MemoryId>)>,
}

impl SubscriptionJournalPage {
    pub fn missed(&self) -> Option<brain_metadata::MissedEvents> {
        self.missed
    }

    pub fn events(&self) -> &[(brain_metadata::JournalItem, Option<brain_core::MemoryId>)] {
        &self.events
    }
}

impl SubscriptionOwnerLease {
    pub fn identity(&self) -> brain_storage::SpaceIdentity {
        self.identity
    }

    pub fn opening_tail(&self) -> u64 {
        self.opening_tail
    }

    pub async fn read_events(
        &self,
        after: u64,
        limit: usize,
    ) -> Result<SubscriptionJournalPage, brain_ops::OpError> {
        let identity = self.identity;
        self.shard
            .subscription_read(self.caller.clone(), move |read| {
                if read.records().identity() != identity {
                    return Err(brain_ops::OpError::InvalidRequest(
                        "subscribe: space generation changed".into(),
                    ));
                }
                read.records()
                    .with_scoped_snapshot(subscription_storage_error, |txn, _| {
                        match brain_metadata::read_events(txn, after, limit) {
                            Ok(page) => {
                                let (missed, items) = page.into_parts();
                                let mut events = Vec::with_capacity(items.len());
                                for item in items {
                                    use brain_metadata::WriteEvent;

                                    let memory_id = match item.event() {
                                        WriteEvent::Superseded { memory_id, .. }
                                        | WriteEvent::Forgotten { memory_id, .. }
                                        | WriteEvent::Restored { memory_id, .. }
                                        | WriteEvent::HistoryChanged { memory_id, .. } => {
                                            Some(brain_core::MemoryId::from_be_bytes(memory_id))
                                        }
                                        WriteEvent::Accepted
                                        | WriteEvent::RepairStarted
                                        | WriteEvent::Queued(_)
                                        | WriteEvent::Started(_)
                                        | WriteEvent::Retrying(_)
                                        | WriteEvent::Completed { .. }
                                        | WriteEvent::Skipped(_)
                                        | WriteEvent::Replaced { .. }
                                        | WriteEvent::Failed(_)
                                        | WriteEvent::Settled
                                        | WriteEvent::Halted(_) => item
                                            .write()
                                            .memory_id(txn)
                                            .map_err(subscription_storage_error)?,
                                    };
                                    events.push((item, memory_id));
                                }
                                Ok(SubscriptionJournalPage { missed, events })
                            }
                            Err(brain_metadata::SettlementError::CursorAhead) => {
                                Err(brain_ops::OpError::InvalidRequest(
                                    "subscribe: cursor is ahead of the journal".into(),
                                ))
                            }
                            Err(error) => Err(subscription_storage_error(error)),
                        }
                    })
            })
            .await
    }
}

fn subscription_storage_error(error: impl std::fmt::Display) -> brain_ops::OpError {
    brain_ops::OpError::NamespaceStorageUnavailable {
        detail: error.to_string(),
    }
}

async fn handle_subscribe_start(
    start: SubscribeStart,
    slot: SubscriptionSlot,
    subscriptions: &SubscriptionRegistry,
    frame_tx: &flume::Sender<OutgoingFrame>,
    shards: &[ShardHandle],
) -> Result<SubscriptionSetup, Frame> {
    let SubscribeStart {
        stream_id,
        req,
        target_shard,
        space,
        caller,
        receipt_id,
    } = start;

    let refusal = |error: brain_ops::OpError| {
        error_frame_from_op_error(Opcode::SubscribeReq, stream_id, &error)
    };
    let shard = shards.get(usize::from(target_shard)).ok_or_else(|| {
        error_frame(
            stream_id,
            ErrorCode::ShardUnavailable,
            "subscribe: owner unavailable",
        )
    })?;
    let reference_id = req
        .filter
        .similar_to
        .as_ref()
        .map(|filter| brain_core::MemoryId::from(filter.reference_memory_id));
    let (identity, opening_tail, similarity_reference) = shard.subscription_read(caller.clone(), move |read| {
        let tail = read.records().with_scoped_snapshot(subscription_storage_error, |txn, _| {
            brain_metadata::read_status(txn)
                .map(|status| status.event_tail())
                .map_err(subscription_storage_error)
        })?;
        let similarity_reference = if let Some(id) = reference_id {
            let vector = brain_planner::executor::with_vector_snapshot::<_, brain_planner::executor::SpaceVectorsError>(
                read.records(),
                read.keys(),
                |snapshot| match snapshot.memory(id)? {
                    Some(row) if row.is_active() => snapshot.memory_vector(&row),
                    _ => Ok(None),
                },
            )
            .map_err(subscription_storage_error)?;
            Some(vector.ok_or_else(|| brain_ops::OpError::InvalidRequest(
                "subscribe: filter.similar_to.reference_memory_id does not resolve to a live memory in this space".into(),
            ))?)
        } else {
            None
        };
        Ok((read.records().identity(), tail, similarity_reference))
    })
    .await
    .map_err(refusal)?;
    let owner = SubscriptionOwnerLease {
        shard: shard.clone(),
        caller,
        identity,
        opening_tail,
    };

    let receipt = brain_protocol::receipt::Receipt::new(
        Opcode::SubscribeReq.as_u16(),
        receipt_id,
        brain_protocol::receipt::ReceiptOutcome::Ok,
    );
    let mut receipt = receipt;
    receipt.space = Some(*space.0.as_bytes());
    let mut payload = Vec::new();
    brain_protocol::envelope::ResponseEnvelope {
        server_request_id: receipt_id,
        receipt,
        trace_id: None,
    }
    .encode_into(&mut payload);
    let opening = Frame::new(Opcode::SubscribeEvent.as_u16(), 0, stream_id, payload);

    subscriptions
        .start_authorized(
            slot,
            owner,
            target_shard,
            &req,
            frame_tx.clone(),
            similarity_reference,
            Some(opening),
        )
        .await
        .map_err(|error| error.to_error_frame(stream_id))
}

struct InFlightRequest {
    task: JoinHandle<()>,
    cancellation: Option<RequestCancellation>,
}

struct RequestCancellation {
    terminal_claimed: Arc<AtomicBool>,
    refusal: super::dispatch::IngressRefusal,
}

impl Drop for InFlightRequest {
    fn drop(&mut self) {
        if self.cancellation.is_some() {
            self.task.abort();
        }
    }
}

impl InFlightRequest {
    async fn cancel(
        &mut self,
        stream_id: u32,
        frame_tx: &flume::Sender<OutgoingFrame>,
        counts: &crate::metrics::request::RequestMetrics,
    ) -> Result<(), flume::SendError<OutgoingFrame>> {
        let Some(cancel) = &self.cancellation else {
            return Ok(());
        };
        if self.task.is_finished() || cancel.terminal_claimed.swap(true, Ordering::Relaxed) {
            return Ok(());
        }

        self.task.abort();
        // Release the stream permit and shard reply receiver before acknowledging.
        let _ = (&mut self.task).await;
        let frame = cancel.refusal.attach(
            error_frame(stream_id, ErrorCode::Cancelled, "request cancelled"),
            counts,
        );
        frame_tx
            .send_async(OutgoingFrame {
                bytes: frame.encode(),
                close_after: false,
            })
            .await
    }
}

async fn handle_cancel_subscribe(
    c: CancelSubscribe,
    subscriptions: &SubscriptionRegistry,
    frame_tx: &flume::Sender<OutgoingFrame>,
) -> Result<(), flume::SendError<OutgoingFrame>> {
    let reply_frame = match c {
        CancelSubscribe::Unsubscribe {
            receipt_id,
            request_stream_id,
            req,
            bound_space,
        } => {
            let mut frame = match subscriptions.unsubscribe(req.target_stream_id, bound_space) {
                Ok(final_cursor) => {
                    build_unsubscribe_response_frame(request_stream_id, &req, final_cursor)
                }
                Err(error) => {
                    error_frame_from_op_error(Opcode::UnsubscribeReq, request_stream_id, &error)
                }
            };
            super::dispatch::attach_ingress_receipt(
                &mut frame,
                Opcode::UnsubscribeReq.as_u16(),
                receipt_id,
            );
            frame
        }
        CancelSubscribe::CancelStream {
            request_stream_id,
            req,
        } => {
            subscriptions.cancel(req.target_stream_id);
            let now_ns = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
                .unwrap_or(0);
            build_cancel_stream_ack_frame(request_stream_id, &req, now_ns)
        }
    };
    frame_tx
        .send_async(OutgoingFrame {
            bytes: reply_frame.encode(),
            close_after: false,
        })
        .await
}

// ---------------------------------------------------------------------------
// Frame I/O helpers
// ---------------------------------------------------------------------------

#[derive(Debug, thiserror::Error)]
enum FrameReadError {
    #[error("connection closed by peer")]
    Eof,
    #[error("io error: {0}")]
    Io(#[from] io::Error),
    #[error("read timed out")]
    Timeout,
    #[error("protocol error: {2}")]
    Protocol(ErrorCode, ErrorCategory, String),
}

async fn read_one_frame<S>(
    stream: &mut S,
    max_payload_bytes: u32,
    mid_frame_timeout: Duration,
) -> Result<Frame, FrameReadError>
where
    S: tokio::io::AsyncRead + Unpin,
{
    // Wait for the first byte of the next frame WITHOUT a timeout.
    // Inter-frame idle is governed by the connection layer's
    // [`ConnectionLimits::idle_timeout`] + SERVER_PING path.
    // Bounding it here too caused a real regression:
    // any client (e.g. the `brain` REPL) that paused > `read_timeout`
    // between two valid requests was silently closed before the
    // application-level keepalive could fire. `read_timeout`
    // applies only AFTER the first byte arrives — to keep mid-frame
    // stalls from holding a slot indefinitely. See the comment on
    // [`ConnectionLimits::read_timeout`] for the contract.
    let mut first_byte = [0u8; 1];
    match stream.read_exact(&mut first_byte).await {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Err(FrameReadError::Eof),
        Err(e) => return Err(FrameReadError::Io(e)),
    }

    // First byte in hand — now bound the rest of the frame.
    tokio::time::timeout(
        mid_frame_timeout,
        read_rest_of_frame(stream, first_byte[0], max_payload_bytes),
    )
    .await
    .map_err(|_| FrameReadError::Timeout)?
}

/// Read the remaining `HEADER_SIZE - 1` header bytes (the caller has
/// already consumed the first byte) plus the payload. Bounded by the
/// caller's `mid_frame_timeout` via [`read_one_frame`].
async fn read_rest_of_frame<S>(
    stream: &mut S,
    first_byte: u8,
    max_payload_bytes: u32,
) -> Result<Frame, FrameReadError>
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header_buf = [0u8; HEADER_SIZE];
    header_buf[0] = first_byte;
    match stream.read_exact(&mut header_buf[1..]).await {
        Ok(_) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Err(FrameReadError::Eof),
        Err(e) => return Err(FrameReadError::Io(e)),
    }

    let decode_error = |e| {
        FrameReadError::Protocol(
            ErrorCode::BadFrame,
            ErrorCategory::Protocol,
            format!("frame decode: {e}"),
        )
    };
    let header = Header::decode(&header_buf).map_err(decode_error)?;
    let payload_len = header.payload_len_u32();
    if payload_len > max_payload_bytes {
        return Err(FrameReadError::Protocol(
            ErrorCode::BadFrame,
            ErrorCategory::Protocol,
            format!("payload_len {payload_len} exceeds server max {max_payload_bytes}"),
        ));
    }

    let mut buf = Vec::with_capacity(HEADER_SIZE + payload_len as usize);
    buf.extend_from_slice(&header_buf);
    if payload_len > 0 {
        buf.resize(HEADER_SIZE + payload_len as usize, 0);
        stream
            .read_exact(&mut buf[HEADER_SIZE..])
            .await
            .map_err(|e| {
                if e.kind() == io::ErrorKind::UnexpectedEof {
                    FrameReadError::Eof
                } else {
                    FrameReadError::Io(e)
                }
            })?;
    }

    let (frame, rest) = Frame::decode_with_max(&buf, max_payload_bytes).map_err(decode_error)?;
    debug_assert!(rest.is_empty(), "frame should consume the whole buffer");
    Ok(frame)
}

// ---------------------------------------------------------------------------
// Socket setup
// ---------------------------------------------------------------------------

fn bind_listener(addr: SocketAddr) -> io::Result<TcpListener> {
    let socket = if addr.is_ipv4() {
        TcpSocket::new_v4()?
    } else {
        TcpSocket::new_v6()?
    };
    // — SO_REUSEADDR for graceful restart.
    socket.set_reuseaddr(true)?;
    socket.bind(addr)?;
    // Backlog 1024 is well above typical concurrent-accept rates and
    // below default kernel somaxconn (~4096 on stock Linux).
    socket.listen(1024)
}

fn configure_tcp(stream: &TcpStream) -> io::Result<()> {
    // TCP_NODELAY + SO_KEEPALIVE.
    stream.set_nodelay(true)?;
    let sock = SockRef::from(stream);
    let keepalive = TcpKeepalive::new()
        .with_time(Duration::from_secs(75))
        .with_interval(Duration::from_secs(15))
        .with_retries(9);
    sock.set_tcp_keepalive(&keepalive)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;
    use std::sync::atomic::Ordering as AtomicOrdering;

    use crate::shard::test_support::detached_handle;

    #[test]
    fn defaults_match_spec_caps() {
        let limits = ConnectionLimits::default();
        assert_eq!(limits.max_payload_bytes as usize, MAX_PAYLOAD_BYTES);
        assert_eq!(limits.read_timeout, Duration::from_secs(30));
        assert_eq!(
            limits.max_connections,
            brain_core::bounds::active().max_connections
        );
    }

    #[test]
    fn the_connection_cap_follows_the_descriptor_limit() {
        use brain_core::bounds::{
            resolve, Overrides, Probe, DEFAULT_FD_SOFT_LIMIT, MAX_CONNECTIONS, MIN_CONNECTIONS,
        };
        let at = |fds: usize| {
            let bounds = resolve(
                &Probe {
                    fd_soft_limit: Some(fds),
                    ..Probe::unconfigured()
                },
                &Overrides::default(),
            );
            (bounds, ConnectionLimits::for_bounds(&bounds))
        };
        let (small_bounds, small) = at(DEFAULT_FD_SOFT_LIMIT);
        let (_, raised) = at(4096);
        assert_eq!(small.max_connections, small_bounds.max_connections);
        assert!(small.max_connections < MAX_CONNECTIONS);
        assert!(raised.max_connections > small.max_connections);
        assert_eq!(at(1 << 20).1.max_connections, MAX_CONNECTIONS);
        // Zero would disable the gate; a starved limit keeps the floor.
        assert_eq!(at(0).1.max_connections, MIN_CONNECTIONS);
        assert_eq!(
            small.max_concurrent_requests as usize,
            small_bounds.max_dispatched_requests
        );
    }

    fn limits_at_descriptor_limit(fds: usize) -> ConnectionLimits {
        use brain_core::bounds::{resolve, Overrides, Probe};
        ConnectionLimits::for_bounds(&resolve(
            &Probe {
                fd_soft_limit: Some(fds),
                ..Probe::unconfigured()
            },
            &Overrides::default(),
        ))
    }

    fn peer(n: u32) -> std::net::IpAddr {
        std::net::IpAddr::V4(std::net::Ipv4Addr::from(n))
    }

    proptest::proptest! {
        #[test]
        fn the_per_peer_cap_is_a_tenant_share_of_the_connection_cap(
            fds in proptest::option::of(0usize..(1 << 21)),
            cores in proptest::option::of(1usize..256),
            memory in proptest::option::of(0u64..(1 << 40)),
        ) {
            use brain_core::bounds::{resolve, Overrides, Probe, TENANT_SHARE_DIVISOR};
            let bounds = resolve(
                &Probe {
                    fd_soft_limit: fds,
                    cores,
                    available_memory_bytes: memory,
                    ..Probe::unconfigured()
                },
                &Overrides::default(),
            );
            let limits = ConnectionLimits::for_bounds(&bounds);
            proptest::prop_assert_eq!(limits.max_connections, bounds.max_connections);
            proptest::prop_assert_eq!(
                limits.max_connections_per_ip,
                (bounds.max_connections / TENANT_SHARE_DIVISOR).max(1)
            );
            // Zero would disable the per-peer gate.
            proptest::prop_assert!(limits.max_connections_per_ip >= 1);
            // One peer never holds the whole gate.
            proptest::prop_assert!(limits.max_connections_per_ip < limits.max_connections);
        }
    }

    #[test]
    fn one_peer_holds_more_than_sixty_four_connections_when_descriptors_allow() {
        let limits = limits_at_descriptor_limit(1 << 20);
        assert!(limits.max_connections_per_ip > 64);
        let gate = ConnectionGate::new(limits.max_connections, limits.max_connections_per_ip);
        let held: Vec<_> = (0..limits.max_connections_per_ip)
            .map(|_| gate.try_admit(peer(1)).expect("within the peer share"))
            .collect();
        assert_eq!(gate.live_for_ip(peer(1)), limits.max_connections_per_ip);
        assert!(gate.try_admit(peer(1)).is_none());
        drop(held);
        assert_eq!(gate.live_total(), 0);
    }

    #[test]
    fn the_process_connection_cap_holds_across_peers() {
        for fds in [0, brain_core::bounds::DEFAULT_FD_SOFT_LIMIT, 4096, 1 << 20] {
            let limits = limits_at_descriptor_limit(fds);
            let gate = ConnectionGate::new(limits.max_connections, limits.max_connections_per_ip);
            let per_peer = limits.max_connections_per_ip;
            let held: Vec<_> = (0..limits.max_connections)
                .map(|i| {
                    let ip = peer(u32::try_from(i / per_peer).expect("peer index fits"));
                    gate.try_admit(ip).expect("within the process cap")
                })
                .collect();
            assert_eq!(gate.live_total(), limits.max_connections);
            assert!(gate.try_admit(peer(u32::MAX)).is_none());
            drop(held);
        }
    }

    #[test]
    fn one_peer_at_its_share_leaves_the_rest_of_the_gate_to_other_peers() {
        for fds in [0, brain_core::bounds::DEFAULT_FD_SOFT_LIMIT, 4096, 1 << 20] {
            let limits = limits_at_descriptor_limit(fds);
            let gate = ConnectionGate::new(limits.max_connections, limits.max_connections_per_ip);
            let greedy: Vec<_> = std::iter::from_fn(|| gate.try_admit(peer(1))).collect();
            assert_eq!(greedy.len(), limits.max_connections_per_ip);
            let others = limits.max_connections - greedy.len();
            assert!(others > 0);
            let per_peer = limits.max_connections_per_ip;
            let rest: Vec<_> = (0..others)
                .map(|i| {
                    let ip = peer(2 + u32::try_from(i / per_peer).expect("peer index fits"));
                    gate.try_admit(ip)
                        .expect("the rest of the gate is open to other peers")
                })
                .collect();
            assert_eq!(gate.live_total(), limits.max_connections);
            drop((greedy, rest));
        }
    }

    #[test]
    fn no_sweep_when_no_txn_opened() {
        // The common case: a handshook connection that never opened a txn
        // must skip the sweep entirely.
        let conn = [7u8; 16];
        assert!(!needs_orphan_sweep(false, conn));
    }

    #[test]
    fn sweep_when_txn_opened() {
        // A connection that opened a txn must be swept on close.
        let conn = [7u8; 16];
        assert!(needs_orphan_sweep(true, conn));
    }

    #[test]
    fn no_sweep_for_pre_handshake_connection() {
        // All-zero id can never have opened a txn; belt-and-suspenders.
        assert!(!needs_orphan_sweep(true, [0u8; 16]));
        assert!(!needs_orphan_sweep(false, [0u8; 16]));
    }

    // Build N mock shards whose request channels are drained by background
    // tasks that count `AbortOrphanedTxns` messages and reply. Returns the
    // shard handles and the shared counter.
    fn mock_shards(n: u16) -> (Vec<ShardHandle>, Arc<AtomicUsize>) {
        let counter = Arc::new(AtomicUsize::new(0));
        let mut shards = Vec::with_capacity(n as usize);
        for shard_id in 0..n {
            let (handle, inbox) = detached_handle(shard_id);
            let counter_for_task = counter.clone();
            tokio::spawn(inbox.answer_orphan_sweeps(move || {
                counter_for_task.fetch_add(1, AtomicOrdering::SeqCst);
            }));
            shards.push(handle);
        }
        (shards, counter)
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sweep_fans_out_to_every_shard() {
        // A connection that opened a txn aborts orphans on every shard.
        let (shards, counter) = mock_shards(4);
        abort_orphaned_transactions(&shards, [9u8; 16]).await;
        assert_eq!(counter.load(AtomicOrdering::SeqCst), 4);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn sweep_is_noop_for_zero_connection_id() {
        // The all-zero short-circuit inside the sweep issues no per-shard hop.
        let (shards, counter) = mock_shards(4);
        abort_orphaned_transactions(&shards, [0u8; 16]).await;
        assert_eq!(counter.load(AtomicOrdering::SeqCst), 0);
    }
}
