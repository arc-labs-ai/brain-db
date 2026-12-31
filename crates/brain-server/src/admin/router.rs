//! Build the admin HTTP router from an [`AdminState`].
//!
//! Three public builders:
//!
//! - [`build_public`] — `/healthz`, `/readyz`, `/metrics`. Safe to
//!   expose to load balancers and Prometheus scrapers. Bound to
//!   `metrics_addr`.
//! - [`build_admin`] — authenticated `/v1/*` operator routes.
//!   The shipped config binds `admin_addr` to loopback.
//! - [`build_unified`] — both of the above on one router. Test-only.
//!
//! `with_state` and `with_state_prefix` hide the `Arc::clone`
//! boilerplate that state injection requires when the router has no
//! typed extractors.

use std::sync::Arc;

use brain_http::body::ResponseBody;
use brain_http::problem::RequestProblem;
use brain_http::router::Router;
use http::{header, HeaderValue, Method, Request, Response};
use hyper::body::Incoming;

use crate::admin::handlers::{
    api_keys, audit, backfill, bounds, config, custody, diagnostics, erasure, extract,
    health::{healthz, readyz},
    memory, metrics, rebuild, schema, shard, snapshot, worker,
};
use crate::admin::AdminState;

/// `/healthz` + `/readyz` + `/metrics`. Operator-safe to expose.
/// The health probes serve GET and HEAD.
pub fn build_public(state: Arc<AdminState>) -> Router<Incoming> {
    let r = attach_health_probes(Router::new(), state.clone());
    with_state(r, Method::GET, "/metrics", state, metrics::handle)
}

/// Build the authenticated `/v1/*` operator router.
pub fn build_admin(state: Arc<AdminState>) -> Router<Incoming> {
    with_admin_gate(Router::new(), state)
}

/// Test-only: register everything on one router. Production uses two
/// separate routers via [`build_public`] + [`build_admin`].
pub fn build_unified(state: Arc<AdminState>) -> Router<Incoming> {
    with_admin_gate(build_public(state.clone()), state)
}

/// Register the liveness and shard readiness probes.
fn attach_health_probes(r: Router<Incoming>, state: Arc<AdminState>) -> Router<Incoming> {
    let r = r
        .get("/healthz", healthz::handle)
        .route(Method::HEAD, "/healthz", healthz::handle);
    let r = with_state(r, Method::GET, "/readyz", state.clone(), readyz::handle);
    with_state(r, Method::HEAD, "/readyz", state, readyz::handle)
}

/// Require the operator bearer token and compare its bytes in constant time.
fn authenticate(
    req: &Request<Incoming>,
    state: &AdminState,
) -> Result<(), RequestProblem<'static>> {
    const INVALID_KEY: RequestProblem<'static> = RequestProblem::InvalidKey {
        detail: "invalid admin credentials",
    };
    let value = req
        .headers()
        .get(header::AUTHORIZATION)
        .ok_or(RequestProblem::MissingKey {
            detail: "admin requests require Authorization: Bearer <admin token>",
        })?;
    let expected = state.config.admin.token.as_deref().ok_or(INVALID_KEY)?;
    let value = value.to_str().map_err(|_| INVALID_KEY)?;
    let (scheme, presented) = value.split_once(' ').ok_or(INVALID_KEY)?;
    let presented = presented.trim_start_matches(' ');
    // protocol-token: HTTP Authorization scheme (RFC 6750), case-insensitive (RFC 9110 §11.1)
    if !scheme.eq_ignore_ascii_case("Bearer")
        || presented.is_empty()
        || !crate::admin::util::constant_time_eq(presented.as_bytes(), expected.as_bytes())
    {
        return Err(INVALID_KEY);
    }
    Ok(())
}

/// The operator gate inserts the same ID it returns in the response `x-request-id` header.
#[derive(Clone)]
pub struct OperatorRequestId(String);

impl OperatorRequestId {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

/// Authenticate the operator before dispatching requests in the `/v1` namespace.
fn with_admin_gate(r: Router<Incoming>, state: Arc<AdminState>) -> Router<Incoming> {
    let routes = Arc::new(attach_v1_routes(Router::new(), state.clone()));
    r.fallback(move |mut req| {
        let request_id = uuid::Uuid::new_v4().to_string();
        let path = req.uri().path();
        let refusal = if path != "/v1" && !path.starts_with("/v1/") {
            Some(RequestProblem::NotFound.response(path, &request_id))
        } else {
            match authenticate(&req, &state) {
                Ok(()) => None,
                Err(problem) => Some(problem.response(path, &request_id)),
            }
        };
        let routes = routes.clone();
        async move {
            let mut response = match refusal {
                Some(response) => response,
                None => {
                    req.extensions_mut()
                        .insert(OperatorRequestId(request_id.clone()));
                    routes.dispatch_correlated(req, &request_id).await
                }
            };
            response.headers_mut().insert(
                "x-request-id",
                HeaderValue::from_str(&request_id).expect("UUID is a valid header value"),
            );
            Ok(response)
        }
    })
}

/// Register the operator routes behind the admin gate.
fn attach_v1_routes(r: Router<Incoming>, state: Arc<AdminState>) -> Router<Incoming> {
    let r = with_state(
        r,
        Method::PUT,
        "/v1/telemetry",
        state.clone(),
        crate::admin::handlers::telemetry::put,
    );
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

    // ──────── /v1/rebuild-ann ──────────────────────────────────────────
    let r = with_state(
        r,
        Method::POST,
        "/v1/rebuild-ann",
        state.clone(),
        rebuild::handle,
    );

    // ──────── /v1/rebuild ──────────────────────────────────────────────
    let r = with_state(
        r,
        Method::POST,
        "/v1/rebuild",
        state.clone(),
        rebuild::handle_index,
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

    let r = with_state_prefix(
        r,
        Method::POST,
        "/v1/admin/namespaces/",
        state.clone(),
        reanchor_route,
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

async fn reanchor_route(
    req: Request<Incoming>,
    state: Arc<AdminState>,
) -> brain_http::Result<Response<ResponseBody>> {
    custody::reanchor_with(req, state.custody_reanchor.clone()).await
}

/// Register an exact-match route bound to an `Arc<AdminState>`.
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
    r.route(method, path, move |req| handler(req, state.clone()))
}

/// Register a prefix-match route bound to an `Arc<AdminState>`.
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
    r.route_prefix(method, prefix, move |req| handler(req, state.clone()))
}
