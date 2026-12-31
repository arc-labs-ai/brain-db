//! Admin / observability HTTP server.
//!
//! Built on `brain-http` (hyper 1.x).
//!
//! ## Two listeners
//!
//! Production binds **two** [`AdminServer`] instances:
//!
//! - **Public** (constructed via [`AdminServer::public`], bound to
//!   `cfg.server.metrics_addr`; `config/dev.toml` binds
//!   `127.0.0.1:9091`): liveness at `/healthz`, readiness at `/readyz`,
//!   and `GET /metrics`. The probes support GET and HEAD and use health JSON.
//!   Safe to expose to load balancers and Prometheus scrapers.
//! - **Admin** (constructed via [`AdminServer::admin`], bound to
//!   `cfg.server.admin_addr`; `config/dev.toml` binds `127.0.0.1:9092`,
//!   loopback): every `/v1/*` route (snapshots, rebuild, backfill,
//!   workers, config, audit, api-keys, spaces, memories, shards,
//!   schema review, diagnostics, subject erasure and legal holds).
//!   Operationally sensitive and the
//!   bootstrap channel for minting data-plane API keys, so every `/v1/*`
//!   request is gated on the operator admin secret (`[admin] token` /
//!   `BRAIN__ADMIN__TOKEN`) presented as `Authorization: Bearer <token>`.
//!   Boot preflight refuses to start the server without a nonblank token.
//!
//! The admin listener returns `401 Unauthorized` for unauthenticated requests
//! to `/v1` and paths under `/v1/`, regardless of method or route registration.
//! Authenticated requests reach routing, which returns `404 Not Found` for
//! unknown paths and `405 Method Not Allowed` for unsupported methods on a
//! registered path. `/v1/workers` on `metrics_addr` and `/metrics` on
//! `admin_addr` both return 404.
//!
//! [`AdminServer::new`] mounts both sets on one listener. Test-only;
//! production must not use it.

#![cfg(target_os = "linux")]

mod custody_reanchor;
pub mod handlers;
mod query;
mod router;
mod subject_eraser;
mod util;

use std::io;
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use brain_core::ShardId;
use brain_http::server::{BoundServer, HttpServer, ShutdownHandle};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};
use tracing::{debug, info, warn};

use crate::auth::AuthStore;
use crate::bootstrap::{RecentError, RecentErrors};
use crate::config::{Config, LiveConfig};
use crate::connection::{ConnectionMetrics, ShutdownSignal};
use crate::metrics::format::{BuildInfo, Snapshot as MetricsSnapshot};
use crate::metrics::request::RequestMetrics;
use crate::shard::ShardHandle;

// ---------------------------------------------------------------------------
// AdminState
// ---------------------------------------------------------------------------

/// Build the canonical [`BuildInfo`] from `env!` at compile time.
pub fn build_info_from_env() -> BuildInfo {
    BuildInfo {
        version: env!("CARGO_PKG_VERSION"),
        // build.rs records GIT_COMMIT, then tries `git rev-parse --short HEAD`, and defaults to "unknown".
        git_commit: crate::GIT_COMMIT,
    }
}

/// Shared server state used by the admin and metrics listeners.
pub struct AdminState {
    pub started_at: Instant,
    pub started_at_unix_secs: u64,
    pub build_info: BuildInfo,
    pub shards: Arc<Vec<ShardHandle>>,
    profile_slot: Arc<Semaphore>,
    profile_worker_slot: Arc<Semaphore>,
    recent_errors: Option<Arc<RecentErrors>>,
    pub connections: Arc<ConnectionMetrics>,
    /// Resolved startup configuration.
    pub config: Arc<Config>,
    live_config: Option<Arc<LiveConfig>>,
    telemetry_switches: Arc<brain_telemetry::TelemetrySwitches>,
    /// Per-op request counters / histograms / in-flight gauges.
    /// Same instance shared with `Topology::request_metrics`.
    pub request_metrics: Arc<RequestMetrics>,
    /// Scope-bound API key store. Mint / revoke / list endpoints
    /// read and write through this handle.
    pub auth_store: Arc<AuthStore>,
    /// Drives §9a's subject erasure and §8's legal holds against the shard
    /// that owns the row store and the keystore.
    ///
    /// `None` is a deployment that cannot record a destruction, and every
    /// erasure and hold route then answers `503` naming that. A deletion
    /// guarantee that cannot be honoured must not be offered, so nothing
    /// here degrades to a soft answer.
    pub subject_eraser: Option<Arc<dyn handlers::erasure::SubjectEraser>>,
    pub custody_reanchor: Option<Arc<dyn handlers::custody::CustodyReanchor>>,
}

impl AdminState {
    pub fn new(
        shards: Arc<Vec<ShardHandle>>,
        connections: Arc<ConnectionMetrics>,
        config: Arc<Config>,
        request_metrics: Arc<RequestMetrics>,
        auth_store: Arc<AuthStore>,
        keys: Option<Arc<crate::shard::keys::KeystoreKeySources>>,
    ) -> Self {
        let started_at_unix_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let custody_reanchor = keys.clone().map(|k| {
            Arc::new(custody_reanchor::StoreCustodyReanchor::new(
                shards.clone(),
                k,
            )) as Arc<dyn handlers::custody::CustodyReanchor>
        });
        let eraser = Arc::new(subject_eraser::StoreSubjectEraser::new(
            shards.clone(),
            keys,
        ));
        Self {
            started_at: Instant::now(),
            started_at_unix_secs,
            build_info: build_info_from_env(),
            shards,
            profile_slot: Arc::new(Semaphore::new(1)),
            profile_worker_slot: Arc::new(Semaphore::new(1)),
            recent_errors: None,
            connections,
            config,
            live_config: None,
            telemetry_switches: Arc::new(brain_telemetry::TelemetrySwitches::new(
                true,
                false,
                0,
                u32::MAX,
            )),
            request_metrics,
            auth_store,
            subject_eraser: None,
            custody_reanchor,
        }
        .with_subject_eraser(eraser)
    }

    fn try_begin_profile(&self) -> Option<OwnedSemaphorePermit> {
        self.profile_slot.clone().try_acquire_owned().ok()
    }

    fn try_reserve_profile_worker(&self) -> Option<OwnedSemaphorePermit> {
        self.profile_worker_slot.clone().try_acquire_owned().ok()
    }

    /// Attach the process's shard error histories.
    #[must_use]
    pub fn with_recent_errors(mut self, recent_errors: Arc<RecentErrors>) -> Self {
        self.recent_errors = Some(recent_errors);
        self
    }

    /// Return the recorded errors for a shard when its history is available.
    #[must_use]
    pub fn recent_errors(&self, shard_id: ShardId) -> Option<Vec<RecentError>> {
        self.recent_errors.as_ref()?.snapshot(shard_id)
    }

    /// Attach the live configuration shared by both listeners.
    #[must_use]
    pub fn with_live_config(mut self, live_config: Arc<LiveConfig>) -> Self {
        self.live_config = Some(live_config);
        self
    }

    #[must_use]
    pub fn live_config(&self) -> Option<&Arc<LiveConfig>> {
        self.live_config.as_ref()
    }

    /// Wire the driver §9a's erasure and §8's holds run against.
    ///
    /// Supplied by whoever opened the shard's row store and keystore, since
    /// those are the only handles that can record a destruction. Without it
    /// the erasure and hold routes refuse rather than report success.
    #[must_use]
    pub fn with_subject_eraser(
        mut self,
        eraser: Arc<dyn handlers::erasure::SubjectEraser>,
    ) -> Self {
        self.subject_eraser = Some(eraser);
        self
    }

    #[must_use]
    pub fn with_telemetry_switches(
        mut self,
        switches: Arc<brain_telemetry::TelemetrySwitches>,
    ) -> Self {
        self.telemetry_switches = switches;
        self
    }

    #[must_use]
    pub fn telemetry_switches(&self) -> &brain_telemetry::TelemetrySwitches {
        &self.telemetry_switches
    }

    /// Borrow-only view consumed by `crate::metrics::format::format`.
    /// Cheap; clones nothing.
    pub fn metrics_snapshot(&self) -> MetricsSnapshot<'_> {
        MetricsSnapshot {
            build_info: self.build_info,
            started_at: self.started_at,
            started_at_unix_secs: self.started_at_unix_secs,
            shards: self.shards.as_slice(),
            connections: self.connections.as_ref(),
            request_metrics: self.request_metrics.as_ref(),
            telemetry_switches: self.telemetry_switches(),
            config: self.config.as_ref(),
        }
    }
}

// ---------------------------------------------------------------------------
// AdminServer
// ---------------------------------------------------------------------------

/// Which router this listener serves. See module docs.
// `Public` and `Admin` are unused in the test build (tests construct
// `Unified` listeners); they ship for production wiring.
#[derive(Clone, Copy, Debug)]
enum RouterKind {
    /// `/healthz`, `/readyz`, and `/metrics`.
    Public,
    /// `/v1/*`.
    Admin,
    /// Both, on one listener. Test-only.
    Unified,
}

impl RouterKind {
    fn log_name(self) -> &'static str {
        match self {
            RouterKind::Public => "metrics server",
            RouterKind::Admin => "admin server",
            RouterKind::Unified => "admin server",
        }
    }

    /// The listener role its `listener bound` and `listener stopped` lines name.
    fn role(self) -> &'static str {
        match self {
            RouterKind::Public => "metrics",
            RouterKind::Admin | RouterKind::Unified => "admin",
        }
    }
}

/// What an HTTP listener's stop did: the connections open when it stopped
/// accepting, those aborted at the drain deadline, and how long it took.
struct HttpListenerStop {
    role: &'static str,
    addr: SocketAddr,
    stop: brain_http::server::ServerStop,
}

impl HttpListenerStop {
    fn log(&self) {
        let Self {
            role,
            addr,
            stop:
                brain_http::server::ServerStop {
                    connections,
                    cancelled,
                    elapsed_ms,
                },
        } = *self;
        if cancelled == 0 {
            info!(role, %addr, connections, cancelled, elapsed_ms, "listener stopped");
        } else {
            warn!(
                role,
                %addr,
                connections,
                cancelled,
                elapsed_ms,
                "listener stopped; connections cancelled at the drain deadline"
            );
        }
    }
}

/// Pre-bind admin server descriptor. Call [`Self::bind`] to acquire
/// the TCP listener, then [`BoundAdminServer::serve`] to enter the
/// accept loop.
pub struct AdminServer {
    listen_addr: SocketAddr,
    state: Arc<AdminState>,
    shutdown: ShutdownSignal,
    kind: RouterKind,
}

/// Admin server with its TCP listener already bound. Holds the
/// brain-http `BoundServer` plus the brain-server side shutdown
/// signal we bridge on `serve`.
pub struct BoundAdminServer {
    bound: BoundServer,
    local_addr: SocketAddr,
    shutdown: ShutdownSignal,
    log_name: &'static str,
    role: &'static str,
}

impl AdminServer {
    /// Public listener: `/healthz`, `/readyz`, and `/metrics`.
    // Unused in test builds (see [`RouterKind`]).
    pub fn public(
        listen_addr: SocketAddr,
        state: Arc<AdminState>,
        shutdown: ShutdownSignal,
    ) -> Self {
        Self {
            listen_addr,
            state,
            shutdown,
            kind: RouterKind::Public,
        }
    }

    /// Admin listener: `/v1/*` only.
    // Unused in test builds (see [`RouterKind`]).
    pub fn admin(
        listen_addr: SocketAddr,
        state: Arc<AdminState>,
        shutdown: ShutdownSignal,
    ) -> Self {
        Self {
            listen_addr,
            state,
            shutdown,
            kind: RouterKind::Admin,
        }
    }

    /// Test-only: serve every route on one listener. Production
    /// uses [`Self::public`] + [`Self::admin`] on separate ports.
    pub fn new(listen_addr: SocketAddr, state: Arc<AdminState>, shutdown: ShutdownSignal) -> Self {
        Self {
            listen_addr,
            state,
            shutdown,
            kind: RouterKind::Unified,
        }
    }

    /// Bind the admin HTTP socket. `async` since brain-http's
    /// listener bind sits behind an `async fn` (matches the underlying
    /// tokio TCP listener API).
    pub async fn bind(self) -> io::Result<BoundAdminServer> {
        let router = match self.kind {
            RouterKind::Public => router::build_public(self.state.clone()),
            RouterKind::Admin => router::build_admin(self.state.clone()),
            RouterKind::Unified => router::build_unified(self.state.clone()),
        };
        let log_name = self.kind.log_name();
        let bound = HttpServer::bind(self.listen_addr)
            .router(router)
            .listen()
            .await
            .map_err(|e| match e {
                brain_http::Error::Io(io_err) => io_err,
                other => io::Error::other(format!("brain-http bind: {other}")),
            })?;
        let local_addr = bound.local_addr()?;
        debug!(addr = %local_addr, "{log_name} bound");
        Ok(BoundAdminServer {
            bound,
            local_addr,
            shutdown: self.shutdown,
            log_name,
            role: self.kind.role(),
        })
    }
}

impl BoundAdminServer {
    /// The address the listener is bound to. Cheap accessor for tests
    /// that bind on port 0.
    #[must_use]
    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    /// Run the accept loop until the brain-server shutdown signal
    /// fires, then drain in-flight connections through brain-http's
    /// accept loop (30 s cap, then stragglers are aborted). Returns the
    /// bound local address.
    pub async fn serve(mut self) -> io::Result<SocketAddr> {
        let local_addr = self.local_addr;
        let log_name = self.log_name;
        let role = self.role;
        debug!(addr = %local_addr, "{log_name} accepting");

        // Bridge: brain-server::ShutdownSignal → brain-http::ShutdownHandle.
        // When the project-wide shutdown fires, trigger brain-http's
        // accept loop to stop and drain.
        let (http_handle, run_fut) = self.bound.into_runner();
        let bridge_handle: ShutdownHandle = http_handle;
        let bridge_task = tokio::spawn(async move {
            self.shutdown.recv().await;
            bridge_handle.shutdown();
        });

        // Drive the accept loop. Map errors back to io::Error for the
        // existing return-type contract.
        let result = run_fut.await;
        // Ensure the bridge task is cleaned up even if shutdown
        // happened by another path (e.g. fatal I/O error in accept).
        bridge_task.abort();

        match result {
            Ok(stop) => {
                HttpListenerStop {
                    role,
                    addr: local_addr,
                    stop,
                }
                .log();
                Ok(local_addr)
            }
            Err(brain_http::Error::Io(e)) => Err(e),
            Err(other) => {
                warn!(addr = %local_addr, error = %other, "{log_name} exited with error");
                Err(io::Error::other(format!("brain-http run: {other}")))
            }
        }
    }
}
