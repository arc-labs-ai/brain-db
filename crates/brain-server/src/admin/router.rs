//! Build the admin HTTP router from an [`AdminState`].
//!
//! Three public builders:
//!
//! - [`build_public`] — `/healthz`, `/readyz`, `/metrics`. Safe to
//!   expose to load balancers and Prometheus scrapers. Bound to
//!   `metrics_addr`.
//! - [`build_admin`] — all 34 `/v1/*` route registrations.
//!   Operationally sensitive (audit log, snapshots, worker control,
//!   config). Bound to `admin_addr` — loopback in the shipped config.
//! - [`build_unified`] — both of the above on one router (37
//!   registrations). Test-only.
//!
//! `with_state` and `with_state_prefix` hide the `Arc::clone`
//! boilerplate that state injection requires when the router has no
//! typed extractors.

use std::sync::Arc;

use brain_http::body::ResponseBody;
use brain_http::router::Router;
use http::{Method, Request, Response};
use hyper::body::Incoming;

use crate::admin::handlers::{
    api_keys, audit, backfill, bounds, config, diagnostics, erasure, extract, healthz, memory,
    metrics, readyz, rebuild, schema, shard, snapshot, space, space_archive, space_residency,
    worker,
};
use crate::admin::AdminState;

/// `/healthz` + `/readyz` + `/metrics`. Operator-safe to expose.
/// Three route registrations.
pub fn build_public(state: Arc<AdminState>) -> Router<Incoming> {
    let r = Router::new();
    let r = r.get("/healthz", healthz::handle);
    let r = with_state(r, Method::GET, "/readyz", state.clone(), readyz::handle);
    with_state(r, Method::GET, "/metrics", state, metrics::handle)
}

/// All 34 `/v1/*` admin route registrations over 26 distinct path
/// patterns. Bind to loopback or front with mTLS.
pub fn build_admin(state: Arc<AdminState>) -> Router<Incoming> {
    let r = Router::new();
    attach_v1_routes(r, state)
}

/// Test-only: register everything on one router. Production uses two
/// separate routers via [`build_public`] + [`build_admin`].
pub fn build_unified(state: Arc<AdminState>) -> Router<Incoming> {
    let r = Router::new();

    // ──────── /healthz — string OK, no state ───────────────────────────
    let r = r.get("/healthz", healthz::handle);

    // ──────── /readyz — shard-liveness readiness probe ─────────────────
    let r = with_state(r, Method::GET, "/readyz", state.clone(), readyz::handle);

    // ──────── /metrics — Prometheus text exposition ────────────────────
    let r = with_state(r, Method::GET, "/metrics", state.clone(), metrics::handle);

    attach_v1_routes(r, state)
}

/// True iff `req` presents the operator admin secret as
/// `Authorization: Bearer <token>`. Fail-closed: if no admin token is
/// configured, or the header is missing / malformed / wrong, returns
/// `false`. The token comparison is constant-time.
fn admin_authorized(req: &Request<Incoming>, state: &AdminState) -> bool {
    let Some(expected) = state.config.admin.token.as_deref() else {
        return false;
    };
    let Some(value) = req.headers().get(http::header::AUTHORIZATION) else {
        return false;
    };
    let Ok(value) = value.to_str() else {
        return false;
    };
    let Some(presented) = value.strip_prefix("Bearer ") else {
        return false;
    };
    crate::admin::util::constant_time_eq(presented.as_bytes(), expected.as_bytes())
}

/// Register every `/v1/*` route on `r`. Shared between
/// [`build_admin`] and [`build_unified`]. Every route is gated on the
/// operator admin secret.
fn attach_v1_routes(r: Router<Incoming>, state: Arc<AdminState>) -> Router<Incoming> {
    // ──────── Snapshot family (POST / GET / DELETE) ────────────────────
    // One handler dispatches on (method, path) internally.
    let r = with_state_prefix(
        r,
        Method::POST,
        "/v1/snapshots",
        state.clone(),
        snapshot::handle,
    );
    let r = with_state_prefix(
        r,
        Method::GET,
        "/v1/snapshots",
        state.clone(),
        snapshot::handle,
    );
    let r = with_state_prefix(
        r,
        Method::DELETE,
        "/v1/snapshots/",
        state.clone(),
        snapshot::handle,
    );

    // ──────── /v1/rebuild ──────────────────────────────────────────────
    let r = with_state(
        r,
        Method::POST,
        "/v1/rebuild",
        state.clone(),
        rebuild::handle_index,
    );

    // ──────── /v1/erasure/phase2 — §9a phase 2 ───────────────────────────
    let r = with_state(
        r,
        Method::POST,
        "/v1/erasure/phase2",
        state.clone(),
        erasure::phase2,
    );

    // ──────── /v1/space-archive ─────────────────────────────────────────
    let r = with_state(
        r,
        Method::GET,
        "/v1/space-archive",
        state.clone(),
        space_archive::handle,
    );

    // ──────── /v1/space-residency ───────────────────────────────────────
    let r = with_state(
        r,
        Method::POST,
        "/v1/space-residency",
        state.clone(),
        space_residency::handle,
    );

    // ──────── /v1/extract/backfill ─────────────────────────────────────
    let r = with_state(
        r,
        Method::POST,
        "/v1/extract/backfill",
        state.clone(),
        extract::handle,
    );

    // ──────── /v1/backfill (resumable worker) ─────────────────────────
    // Distinct from /v1/extract/backfill above (one-shot re-enqueue):
    // these drive the durable, checkpointed, cancellable BackfillWorker.
    let r = with_state(
        r,
        Method::POST,
        "/v1/backfill",
        state.clone(),
        backfill::submit,
    );
    let r = with_state(
        r,
        Method::GET,
        "/v1/backfill",
        state.clone(),
        backfill::status,
    );
    let r = with_state_prefix(
        r,
        Method::DELETE,
        "/v1/backfill/",
        state.clone(),
        backfill::cancel,
    );

    // ──────── /v1/workers ──────────────────────────────────────────────
    let r = with_state(r, Method::GET, "/v1/workers", state.clone(), worker::list);
    let r = with_state_prefix(
        r,
        Method::POST,
        "/v1/workers/",
        state.clone(),
        worker::control,
    );

    // ──────── /v1/schema ───────────────────────────────────────────────
    let r = with_state(
        r,
        Method::GET,
        "/v1/schema/review",
        state.clone(),
        schema::review,
    );

    // ──────── /v1/config ───────────────────────────────────────────────
    // ──────── /v1/bounds — the resolved sizing table ──────────────────
    let r = with_state(r, Method::GET, "/v1/bounds", state.clone(), bounds::get);

    let r = with_state(r, Method::GET, "/v1/config", state.clone(), config::get);
    let r = with_state(
        r,
        Method::POST,
        "/v1/config/reload",
        state.clone(),
        config::reload,
    );
    let r = with_state(r, Method::POST, "/v1/config", state.clone(), config::set);

    // ──────── /v1/audit ────────────────────────────────────────────────
    let r = with_state(r, Method::GET, "/v1/audit", state.clone(), audit::query);
    let r = with_state(
        r,
        Method::GET,
        "/v1/audit/export",
        state.clone(),
        audit::export,
    );

    // ──────── /v1/api-keys (W2.5) ──────────────────────────────────────
    let r = with_state(
        r,
        Method::POST,
        "/v1/api-keys",
        state.clone(),
        api_keys::handle,
    );
    let r = with_state(
        r,
        Method::GET,
        "/v1/api-keys",
        state.clone(),
        api_keys::handle,
    );
    let r = with_state_prefix(
        r,
        Method::DELETE,
        "/v1/api-keys/",
        state.clone(),
        api_keys::handle,
    );

    // ──────── /v1/spaces ───────────────────────────────────────────────
    let r = with_state(r, Method::GET, "/v1/spaces", state.clone(), space::list);
    // /v1/spaces/{id} prefix handler dispatches GET vs DELETE internally.
    // brain-http's match_route(MethodMismatch) handles wrong method;
    // we register both methods on the same prefix so they hit `by_id`.
    let r = with_state_prefix(r, Method::GET, "/v1/spaces/", state.clone(), space::by_id);
    let r = with_state_prefix(
        r,
        Method::DELETE,
        "/v1/spaces/",
        state.clone(),
        space::by_id,
    );

    // ──────── /v1/memories ─────────────────────────────────────────────
    // POST /v1/memories/{id}/restore — un-tombstone a soft-forgotten
    // memory (FORGET soft-cascade revert). Prefix route; the handler
    // parses the `{id}/restore` tail.
    let r = with_state_prefix(
        r,
        Method::POST,
        "/v1/memories/",
        state.clone(),
        memory::restore::handle,
    );

    // ──────── /v1/shards ───────────────────────────────────────────────
    let r = with_state(r, Method::GET, "/v1/shards", state.clone(), shard::list);
    let r = with_state(r, Method::POST, "/v1/shards", state.clone(), shard::create);
    let r = with_state_prefix(
        r,
        Method::DELETE,
        "/v1/shards/",
        state.clone(),
        shard::delete,
    );

    // ──────── /v1/erasure — §9a's subject erasure ──────────────────────
    // Hold, then phase 1, then the receipt. A legal hold refuses the whole
    // request and nothing is applied.
    let r = with_state(
        r,
        Method::POST,
        "/v1/erasure",
        state.clone(),
        erasure::erase,
    );

    // ──────── /v1/legal-holds — §8's hold ──────────────────────────────
    // A hold is set on a scope, never on a row: a space, or a
    // (space, subject). It refuses an erasure while it stands.
    let r = with_state(
        r,
        Method::GET,
        "/v1/legal-holds",
        state.clone(),
        erasure::holds_list,
    );
    let r = with_state(
        r,
        Method::POST,
        "/v1/legal-holds",
        state.clone(),
        erasure::hold_set,
    );
    let r = with_state(
        r,
        Method::DELETE,
        "/v1/legal-holds",
        state.clone(),
        erasure::hold_release,
    );

    // ──────── /v1/diagnostics ──────────────────────────────────────────
    let r = with_state(
        r,
        Method::POST,
        "/v1/diagnostics/profile",
        state.clone(),
        diagnostics::profile,
    );
    with_state(
        r,
        Method::GET,
        "/v1/diagnostics/debug-snapshot",
        state,
        diagnostics::debug_snapshot,
    )
}

/// Register an exact-match route bound to an `Arc<AdminState>`. Routes
/// under `/v1` are gated on the operator admin secret; public routes
/// (`/healthz`, `/readyz`, `/metrics`) are not.
fn with_state<F, Fut>(
    r: Router<Incoming>,
    method: Method,
    path: &'static str,
    state: Arc<AdminState>,
    handler: F,
) -> Router<Incoming>
where
    F: Fn(Request<Incoming>, Arc<AdminState>) -> Fut + Send + Sync + Copy + 'static,
    Fut: std::future::Future<Output = brain_http::Result<Response<ResponseBody>>> + Send + 'static,
{
    let gated = path.starts_with("/v1");
    r.route(method, path, move |req| {
        let s = state.clone();
        async move {
            if gated && !admin_authorized(&req, &s) {
                return Ok(crate::admin::util::unauthorized());
            }
            handler(req, s).await
        }
    })
}

/// Register a prefix-match route bound to an `Arc<AdminState>`. Routes
/// under `/v1` are gated on the operator admin secret.
fn with_state_prefix<F, Fut>(
    r: Router<Incoming>,
    method: Method,
    prefix: &'static str,
    state: Arc<AdminState>,
    handler: F,
) -> Router<Incoming>
where
    F: Fn(Request<Incoming>, Arc<AdminState>) -> Fut + Send + Sync + Copy + 'static,
    Fut: std::future::Future<Output = brain_http::Result<Response<ResponseBody>>> + Send + 'static,
{
    let gated = prefix.starts_with("/v1");
    r.route_prefix(method, prefix, move |req| {
        let s = state.clone();
        async move {
            if gated && !admin_authorized(&req, &s) {
                return Ok(crate::admin::util::unauthorized());
            }
            handler(req, s).await
        }
    })
}
