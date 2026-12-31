//! Edges of the operator HTTP planes: the `/v1/*` admin router and the public
//! probe router, each brought up as production builds it
//! (`AdminServer::admin`, `AdminServer::public`).
//!
//! Guarantees this file proves:
//!
//! - **gate** — every `/v1` route registered in `admin/router.rs`
//!   `attach_v1_routes`, read from that source so a new route is covered the
//!   day it is added, answers `401` with `WWW-Authenticate: Bearer` for a
//!   missing header, a wrong token, an empty or bare `Bearer`, a token one byte
//!   longer or shorter, a `Basic` credential and a token without a scheme. No
//!   unauthenticated method on any `/v1` path reaches a handler. A refused
//!   request is answered without its body being read, and a refused mint or
//!   revoke leaves the key store as it was. The Bearer scheme is matched
//!   case-insensitively (RFC 7235 §2.1), and an unauthenticated caller learns
//!   no route's methods.
//! - **token** — an admin token configured with surrounding whitespace is
//!   either refused by startup preflight or trimmed, so the operator can
//!   always present it.
//! - **drain** — the admin and public listeners finish serving within the
//!   2 s budget the binary allows them, even with an idle keep-alive client
//!   attached.
//! - **readiness** — `/readyz` answers promptly while every shard executor is
//!   stalled, because it never dials a shard, and reports `503` once a shard
//!   executor has exited.
//!
//! Every wait is bounded, so a regression fails a test instead of hanging it.

#![cfg(target_os = "linux")]

use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::admin::{AdminServer, AdminState};
use brain_server::config;
use brain_server::metrics;
use brain_server::network::auth;
use brain_server::network::connection::{ConnectionMetrics, ShutdownSignal, ShutdownTrigger};
use brain_server::shard::{
    self, spawn_shard, DispatchError, ShardHandle, ShardJoiner, ShardSpawnConfig,
};

use brain_embed::{Dispatcher, VECTOR_DIM};
use brain_metadata::api_keys::bits as perm_bits;
use brain_ops::{DispatchOutcome, RequestCaller};
use brain_protocol::envelope::request::{
    EncodeRequest, RequestBody as WireRequestBody, SpaceCreateRequest,
};
use brain_protocol::envelope::response::ResponseBody as WireResponseBody;

// ---------------------------------------------------------------------------
// Shared fixtures
// ---------------------------------------------------------------------------

/// The admin secret `config::Config::for_tests` configures.
const ADMIN_TOKEN: &str = "test-admin-token";

/// One loopback HTTP exchange; generous for loopback, short enough that a
/// handler that waits on something fails the test quickly.
const IO_BUDGET: Duration = Duration::from_millis(750);

/// What the binary allows each HTTP listener to take after the data
/// listener ends (`lib.rs` `drain_http_listener(.., 2 s)`).
const LISTENER_DRAIN_BUDGET: Duration = Duration::from_secs(2);

/// How long a `/readyz` answer may take while every shard is stalled.
const READYZ_BUDGET: Duration = Duration::from_millis(250);

/// Upper bound for a shard to reach a state a test waits for.
const SHARD_STATE_BUDGET: Duration = Duration::from_secs(10);

/// A router constructor: `AdminServer::admin` or `AdminServer::public`.
type RouterKind = fn(SocketAddr, Arc<AdminState>, ShutdownSignal) -> AdminServer;

/// One HTTP listener on `127.0.0.1:0` over an [`AdminState`].
struct Listener {
    addr: SocketAddr,
    trigger: ShutdownTrigger,
    serving: tokio::task::JoinHandle<std::io::Result<SocketAddr>>,
    auth_store: Arc<auth::AuthStore>,
    _auth_dir: TempDir,
}

impl Listener {
    async fn start(kind: RouterKind, config: config::Config, shards: Vec<ShardHandle>) -> Self {
        let auth_dir = TempDir::new().expect("auth store dir");
        let auth_store = Arc::new(
            auth::AuthStore::open(auth_dir.path().join("api_keys.redb")).expect("auth store"),
        );
        let state = AdminState::new(
            Arc::new(shards),
            Arc::new(ConnectionMetrics::default()),
            Arc::new(config),
            Arc::new(metrics::request::RequestMetrics::new()),
            auth_store.clone(),
            None,
        );
        let (trigger, signal) = ShutdownSignal::channel();
        let bound = kind("127.0.0.1:0".parse().unwrap(), Arc::new(state), signal)
            .bind()
            .await
            .expect("bind listener");
        let addr = bound.local_addr();
        let serving = tokio::spawn(async move { bound.serve().await });
        Self {
            addr,
            trigger,
            serving,
            auth_store,
            _auth_dir: auth_dir,
        }
    }

    async fn admin() -> Self {
        Self::start(AdminServer::admin, config::Config::for_tests(), Vec::new()).await
    }

    async fn stop(mut self) {
        self.trigger.signal();
        if tokio::time::timeout(LISTENER_DRAIN_BUDGET, &mut self.serving)
            .await
            .is_err()
        {
            self.serving.abort();
        }
    }
}

/// A parsed HTTP/1.1 response.
struct Reply {
    status: u16,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Reply {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn body_text(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }
}

/// Split a response head (status line and headers, without the blank line).
fn parse_head(head: &str) -> (u16, Vec<(String, String)>) {
    let mut lines = head.split("\r\n");
    let status = lines
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .unwrap_or_else(|| panic!("not an HTTP status line: {head:?}"));
    let headers = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(n, v)| (n.trim().to_owned(), v.trim().to_owned()))
        .collect();
    (status, headers)
}

/// A request with `connection: close`, an optional `Authorization` value and
/// an optional JSON body.
fn request(method: &str, path: &str, authorization: Option<&str>, body: &str) -> String {
    let mut raw = format!("{method} {path} HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n");
    if let Some(value) = authorization {
        raw.push_str(&format!("authorization: {value}\r\n"));
    }
    if !body.is_empty() {
        raw.push_str("content-type: application/json\r\n");
    }
    raw.push_str(&format!("content-length: {}\r\n\r\n{body}", body.len()));
    raw
}

/// Send `raw` on a fresh connection and read the whole response.
async fn exchange(addr: SocketAddr, raw: &str) -> Reply {
    let work = async {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        stream.write_all(raw.as_bytes()).await.expect("send");
        stream.flush().await.expect("flush");
        let mut buf = Vec::new();
        stream.read_to_end(&mut buf).await.expect("read");
        buf
    };
    let buf = tokio::time::timeout(IO_BUDGET, work)
        .await
        .unwrap_or_else(|_| panic!("no complete response within {IO_BUDGET:?} for {raw:?}"));
    let split = buf
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| panic!("no response head for {raw:?}"));
    let (status, headers) = parse_head(&String::from_utf8_lossy(&buf[..split]));
    Reply {
        status,
        headers,
        body: buf[split + 4..].to_vec(),
    }
}

/// Read exactly one response from a kept-alive connection: the head, then
/// `content-length` bytes of body.
async fn read_one_response(stream: &mut TcpStream) -> Reply {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 4096];
    let split = loop {
        if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break at;
        }
        let n = stream.read(&mut chunk).await.expect("read head");
        assert!(n > 0, "connection closed before a response head");
        buf.extend_from_slice(&chunk[..n]);
    };
    let (status, headers) = parse_head(&String::from_utf8_lossy(&buf[..split]));
    let length: usize = headers
        .iter()
        .find(|(n, _)| n.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, v)| v.parse().ok())
        .expect("a keep-alive response carries content-length");
    let mut body = buf[split + 4..].to_vec();
    while body.len() < length {
        let n = stream.read(&mut chunk).await.expect("read body");
        assert!(n > 0, "connection closed inside a response body");
        body.extend_from_slice(&chunk[..n]);
    }
    Reply {
        status,
        headers,
        body,
    }
}

fn assert_refused(reply: &Reply, what: &str) {
    assert_eq!(
        reply.status, 401,
        "{what}: expected 401, got {}",
        reply.status
    );
    assert_eq!(
        reply.header("www-authenticate"),
        Some("Bearer"),
        "{what}: a 401 names the Bearer scheme"
    );
}

// ---------------------------------------------------------------------------
// Route table, read from the router's own source
// ---------------------------------------------------------------------------

const ROUTER_SOURCE: &str = include_str!("../src/admin/router.rs");

#[derive(Clone, Debug)]
struct V1Route {
    method: String,
    path: String,
    prefix: bool,
}

impl V1Route {
    /// Paths that reach this route: the literal, and for a prefix route also a
    /// path below it.
    fn probe_paths(&self) -> Vec<String> {
        if !self.prefix {
            return vec![self.path.clone()];
        }
        let below = if self.path.ends_with('/') {
            format!("{}deep-probe/restore", self.path)
        } else {
            format!("{}/deep-probe", self.path)
        };
        if self.path.ends_with('/') {
            vec![below]
        } else {
            vec![self.path.clone(), below]
        }
    }
}

/// Every route `attach_v1_routes` registers, in registration order: 31,
/// 23 exact and 8 prefix.
///
/// The operator gate is applied once, by the `with_admin_gate` fallback
/// that authenticates every `/v1` request before dispatching into these
/// routes; `with_state` / `with_state_prefix` only bind `AdminState`.
/// Refuses a registration made without those two helpers, which this
/// parser could not enumerate.
fn registered_v1_routes() -> Vec<V1Route> {
    let start = ROUTER_SOURCE
        .find("fn attach_v1_routes(")
        .expect("router.rs defines attach_v1_routes");
    let rest = &ROUTER_SOURCE[start..];
    let end = rest.find("\n}\n").expect("attach_v1_routes has a body");
    let body = &rest[..end];
    for direct in [
        ".route(",
        ".route_prefix(",
        ".get(",
        ".post(",
        ".put(",
        ".delete(",
    ] {
        assert!(
            !body.contains(direct),
            "attach_v1_routes registers a route with `{direct}`, which skips the operator gate"
        );
    }

    let mut routes = Vec::new();
    let mut cursor = body;
    loop {
        let exact = cursor.find("with_state(");
        let prefix = cursor.find("with_state_prefix(");
        let (at, is_prefix, len) = match (exact, prefix) {
            (None, None) => break,
            (Some(e), None) => (e, false, "with_state(".len()),
            (None, Some(p)) => (p, true, "with_state_prefix(".len()),
            (Some(e), Some(p)) if e < p => (e, false, "with_state(".len()),
            (_, Some(p)) => (p, true, "with_state_prefix(".len()),
        };
        let call = &cursor[at + len..];
        let m = call
            .find("Method::")
            .expect("a registration names its method")
            + 8;
        let method: String = call[m..]
            .chars()
            .take_while(char::is_ascii_uppercase)
            .collect();
        let q = call.find('"').expect("a registration names its path") + 1;
        let path_len = call[q..].find('"').expect("a closed path literal");
        let path = call[q..q + path_len].to_owned();
        assert!(
            path.starts_with("/v1"),
            "attach_v1_routes registers {path}, outside /v1"
        );
        routes.push(V1Route {
            method,
            path,
            prefix: is_prefix,
        });
        cursor = &call[q + path_len..];
    }
    assert_eq!(
        routes.len(),
        body.matches("\"/v1").count(),
        "every /v1 path literal in attach_v1_routes is one gated registration"
    );
    assert!(
        routes.len() > 20,
        "the route parser found only {} routes",
        routes.len()
    );
    routes
}

/// Authorization values that are not the operator secret.
fn refused_credentials() -> Vec<(&'static str, Option<String>)> {
    use base64::engine::general_purpose::STANDARD;
    use base64::Engine as _;
    vec![
        ("no header", None),
        ("wrong token", Some("Bearer wrong-admin-token".to_owned())),
        ("Bearer with an empty token", Some("Bearer ".to_owned())),
        ("bare Bearer scheme", Some("Bearer".to_owned())),
        (
            "token one byte longer",
            Some(format!("Bearer {ADMIN_TOKEN}x")),
        ),
        (
            "token one byte shorter",
            Some(format!("Bearer {}", &ADMIN_TOKEN[..ADMIN_TOKEN.len() - 1])),
        ),
        (
            "Basic credential of the token",
            Some(format!("Basic {}", STANDARD.encode(ADMIN_TOKEN))),
        ),
        (
            "Basic with the raw token",
            Some(format!("Basic {ADMIN_TOKEN}")),
        ),
        ("token without a scheme", Some(ADMIN_TOKEN.to_owned())),
    ]
}

/// A valid mint body for `POST /v1/api-keys`.
fn mint_body(space_hex: &str) -> String {
    serde_json::json!({
        "namespace": "deep-gate",
        "space_id_hex": space_hex,
        "permissions": ["ENCODE", "RECALL"],
    })
    .to_string()
}

mod gate {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn operator_dispatch_correlates_success_and_registered_refusals() {
        let server = Listener::admin().await;
        let credential = format!("BeArEr {ADMIN_TOKEN}");
        let bounds_path = "/v1/bounds";
        let unknown_path = "/v1/unregistered";
        let success = exchange(
            server.addr,
            &request("GET", bounds_path, Some(&credential), ""),
        )
        .await;
        assert_eq!(success.status, 200);
        assert_eq!(
            success.header("content-type"),
            Some("application/json; charset=utf-8")
        );
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&success.body).unwrap(),
            serde_json::to_value(brain_core::bounds::active()).unwrap()
        );
        let mut request_ids = std::collections::HashSet::new();
        request_ids.insert(
            success
                .header("x-request-id")
                .filter(|id| !id.is_empty())
                .expect("GET request ID")
                .to_owned(),
        );

        let missing = (
            401,
            "auth.missing_key",
            "auth/missing-key",
            "Unauthorized",
            "admin requests require Authorization: Bearer <admin token>",
        );
        let invalid = (
            401,
            "auth.invalid_key",
            "auth/invalid-key",
            "Unauthorized",
            "invalid admin credentials",
        );
        let not_found = (
            404,
            "resource.not_found",
            "resource/not-found",
            "Not Found",
            "no such route",
        );
        let wrong_method = (
            405,
            "request.method_not_allowed",
            "request/method-not-allowed",
            "Method Not Allowed",
            "method not allowed",
        );
        for (method, path, auth, expected, allow) in [
            ("GET", bounds_path, None, missing, None),
            ("POST", bounds_path, None, missing, None),
            (
                "POST",
                bounds_path,
                Some("Bearer wrong-admin-token"),
                invalid,
                None,
            ),
            ("GET", unknown_path, None, missing, None),
            (
                "GET",
                unknown_path,
                Some("Bearer wrong-admin-token"),
                invalid,
                None,
            ),
            (
                "GET",
                unknown_path,
                Some(credential.as_str()),
                not_found,
                None,
            ),
            (
                "GET",
                "/unregistered",
                Some(credential.as_str()),
                not_found,
                None,
            ),
            (
                "POST",
                bounds_path,
                Some(credential.as_str()),
                wrong_method,
                Some("GET"),
            ),
        ] {
            let (status, code, kind, title, detail) = expected;
            let target = format!("{path}?probe=gate");
            let reply = exchange(server.addr, &request(method, &target, auth, "")).await;
            assert_eq!(reply.status, status, "{method} {path}");
            assert_eq!(reply.header("allow"), allow, "{method} {path}");
            assert_eq!(
                reply.header("www-authenticate"),
                (status == 401).then_some("Bearer"),
                "{method} {path}"
            );
            assert_eq!(
                reply.header("content-type"),
                Some("application/problem+json")
            );
            let id = reply
                .header("x-request-id")
                .filter(|id| !id.is_empty())
                .expect("refusal request ID");
            assert!(request_ids.insert(id.to_owned()), "duplicate request ID");
            let body: serde_json::Value = serde_json::from_slice(&reply.body).unwrap();
            assert_eq!(body["code"], code);
            assert_eq!(body["type"], format!("https://errors.arc-labs.ai/{kind}"));
            assert_eq!(body["title"], title);
            assert_eq!(body["status"], status);
            assert_eq!(body["detail"], detail);
            assert_eq!(body["instance"], path);
            assert_eq!(body["trace_id"], id);
            assert!(body.get("errors").is_none());
        }
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn every_v1_route_refuses_a_missing_or_wrong_operator_token() {
        let server = Listener::admin().await;
        let authed = format!("Bearer {ADMIN_TOKEN}");
        let control = exchange(
            server.addr,
            &request("GET", "/v1/bounds", Some(&authed), ""),
        )
        .await;
        assert_eq!(
            control.status, 200,
            "the operator secret opens the gate, so every 401 below is the gate's"
        );

        let routes = registered_v1_routes();
        let credentials = refused_credentials();
        for route in &routes {
            for path in route.probe_paths() {
                for (label, credential) in &credentials {
                    let reply = exchange(
                        server.addr,
                        &request(&route.method, &path, credential.as_deref(), ""),
                    )
                    .await;
                    assert_refused(&reply, &format!("{} {path} with {label}", route.method));
                }
            }
        }
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn no_unauthenticated_method_on_any_v1_path_reaches_a_handler() {
        let server = Listener::admin().await;
        let routes = registered_v1_routes();
        let mut registered: HashMap<String, Vec<String>> = HashMap::new();
        for route in &routes {
            for path in route.probe_paths() {
                registered
                    .entry(path)
                    .or_default()
                    .push(route.method.clone());
            }
        }
        for (path, methods) in &registered {
            for method in ["GET", "HEAD", "POST", "PUT", "DELETE", "PATCH"] {
                let reply = exchange(server.addr, &request(method, path, None, "")).await;
                let owned = methods.iter().any(|m| m == method)
                    || routes
                        .iter()
                        .any(|r| r.prefix && r.method == method && path.starts_with(&r.path));
                if owned {
                    assert_refused(&reply, &format!("unauthenticated {method} {path}"));
                } else {
                    assert!(
                        matches!(reply.status, 401 | 405),
                        "unauthenticated {method} {path} answered {}: only the gate or the \
                         router may answer it",
                        reply.status
                    );
                }
            }
        }
        server.stop().await;
    }

    /// A refused request is answered at once: neither the handler nor any
    /// read of the declared body runs before the gate.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_refused_request_is_answered_without_reading_its_body() {
        let server = Listener::admin().await;
        for route in registered_v1_routes().iter().filter(|r| r.method != "GET") {
            for path in route.probe_paths() {
                let work = async {
                    let mut stream = TcpStream::connect(server.addr).await.expect("connect");
                    let head = format!(
                        "{} {path} HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\
                         content-type: application/json\r\ncontent-length: 8388608\r\n\r\n{{",
                        route.method
                    );
                    stream.write_all(head.as_bytes()).await.expect("send head");
                    stream.flush().await.expect("flush");
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 1024];
                    loop {
                        if let Some(at) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            break parse_head(&String::from_utf8_lossy(&buf[..at]));
                        }
                        let n = stream.read(&mut chunk).await.expect("read");
                        assert!(n > 0, "closed before a response head");
                        buf.extend_from_slice(&chunk[..n]);
                    }
                };
                let (status, headers) =
                    tokio::time::timeout(IO_BUDGET, work)
                        .await
                        .unwrap_or_else(|_| {
                            panic!(
                                "{} {path}: no answer while 8 MiB of declared body is unsent; \
                             something read the body before the gate",
                                route.method
                            )
                        });
                let reply = Reply {
                    status,
                    headers,
                    body: Vec::new(),
                };
                assert_refused(
                    &reply,
                    &format!("{} {path} with an unsent body", route.method),
                );
            }
        }
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_refused_mint_writes_no_key_and_the_operator_secret_mints_one() {
        let server = Listener::admin().await;
        let space = [0x5au8; 16];
        let space_hex: String = space.iter().map(|b| format!("{b:02x}")).collect();
        let body = mint_body(&space_hex);

        for (label, credential) in refused_credentials() {
            let reply = exchange(
                server.addr,
                &request("POST", "/v1/api-keys", credential.as_deref(), &body),
            )
            .await;
            assert_refused(&reply, &format!("mint with {label}"));
            assert!(
                server.auth_store.list_for_space(&space).unwrap().is_empty(),
                "a mint refused for {label} wrote a key"
            );
        }

        let authed = format!("Bearer {ADMIN_TOKEN}");
        let minted = exchange(
            server.addr,
            &request("POST", "/v1/api-keys", Some(&authed), &body),
        )
        .await;
        assert_eq!(minted.status, 201, "{}", minted.body_text());
        let rows = server.auth_store.list_for_space(&space).unwrap();
        assert_eq!(rows.len(), 1, "the same body, authorised, mints one key");
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_refused_revoke_leaves_the_key_live() {
        let server = Listener::admin().await;
        let space = [0x6bu8; 16];
        let space_hex: String = space.iter().map(|b| format!("{b:02x}")).collect();
        let authed = format!("Bearer {ADMIN_TOKEN}");
        let minted = exchange(
            server.addr,
            &request(
                "POST",
                "/v1/api-keys",
                Some(&authed),
                &mint_body(&space_hex),
            ),
        )
        .await;
        assert_eq!(minted.status, 201, "{}", minted.body_text());
        let minted: serde_json::Value = serde_json::from_slice(&minted.body).unwrap();
        let hash = minted["key_hash_hex"].as_str().expect("key_hash_hex");
        let path = format!("/v1/api-keys/{hash}");

        for (label, credential) in refused_credentials() {
            let reply = exchange(
                server.addr,
                &request("DELETE", &path, credential.as_deref(), ""),
            )
            .await;
            assert_refused(&reply, &format!("revoke with {label}"));
            let rows = server.auth_store.list_for_space(&space).unwrap();
            assert_eq!(rows.len(), 1);
            assert!(
                !rows[0].revoked,
                "a revoke refused for {label} revoked the key"
            );
        }
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn the_bearer_scheme_is_matched_case_insensitively() {
        let server = Listener::admin().await;
        for scheme in ["bearer", "BEARER", "BeArEr"] {
            let credential = format!("{scheme} {ADMIN_TOKEN}");
            let reply = exchange(
                server.addr,
                &request("GET", "/v1/bounds", Some(&credential), ""),
            )
            .await;
            assert_eq!(
                reply.status, 200,
                "RFC 7235 §2.1: the auth scheme is case-insensitive; `{scheme}` was refused"
            );
        }
        server.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_wrong_method_on_a_v1_route_is_refused_before_its_allow_header_is_revealed() {
        let server = Listener::admin().await;
        for (method, path) in [("PATCH", "/v1/config"), ("PUT", "/v1/api-keys")] {
            let reply = exchange(server.addr, &request(method, path, None, "")).await;
            assert_refused(&reply, &format!("unauthenticated {method} {path}"));
            assert_eq!(
                reply.header("allow"),
                None,
                "an unauthenticated {method} {path} learns the route's methods"
            );
        }
        server.stop().await;
    }
}

// ---------------------------------------------------------------------------
// Admin token whitespace
// ---------------------------------------------------------------------------

mod token {
    use super::*;

    /// The parts of a config file `Config::load_with_env` requires.
    const MINIMAL_CONFIG: &str = r#"
[server]
listen_addr = "127.0.0.1:0"
metrics_addr = "127.0.0.1:0"
admin_addr   = "127.0.0.1:0"

[storage]
data_dir = "./data"
shard_count = 1

[shard]
arena_capacity_bytes  = "1MiB"
wal_segment_size_bytes = "1MiB"

[hnsw]
m = 16
ef_search = 64
ef_construction = 200

[embedder]
kind = "openai"
base_url = "https://api.openai.com/v1"
model = "text-embedding-3-small"
key_env = "BRAIN_EMBED_OPENAI_KEY"

[llm]
"#;

    fn embed_key(name: &str) -> Option<String> {
        (name == "BRAIN_EMBED_OPENAI_KEY").then(|| "fixture-embed-key".to_owned())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_admin_token_with_surrounding_whitespace_is_refused_at_preflight_or_trimmed() {
        let cases: [(&str, Option<&str>, Option<&str>); 4] = [
            (
                "env value with a trailing newline",
                None,
                Some("test-admin-token\n"),
            ),
            (
                "env value with a trailing space",
                None,
                Some("test-admin-token "),
            ),
            (
                "TOML value with a trailing space",
                Some("test-admin-token "),
                None,
            ),
            (
                "TOML value with a trailing tab",
                Some("test-admin-token\t"),
                None,
            ),
        ];
        for (label, toml_token, env_token) in cases {
            let dir = TempDir::new().unwrap();
            let path = dir.path().join("deep.toml");
            let mut contents = MINIMAL_CONFIG.to_owned();
            if let Some(token) = toml_token {
                contents.push_str(&format!("\n[admin]\ntoken = {token:?}\n"));
            }
            std::fs::write(&path, contents).unwrap();
            let mut env = HashMap::new();
            if let Some(token) = env_token {
                env.insert("BRAIN__ADMIN__TOKEN".to_owned(), token.to_owned());
            }
            let (cfg, _) = config::Config::load_with_env(&path, &env)
                .unwrap_or_else(|e| panic!("{label}: the file loads: {e}"));
            if cfg.check_required(&embed_key).is_err() {
                continue;
            }

            let server = Listener::start(AdminServer::admin, cfg, Vec::new()).await;
            let authed = format!("Bearer {ADMIN_TOKEN}");
            let reply = exchange(
                server.addr,
                &request("GET", "/v1/bounds", Some(&authed), ""),
            )
            .await;
            server.stop().await;
            assert_eq!(
                reply.status, 200,
                "{label}: preflight admitted the token, so the operator must be able to \
                 present it; the trimmed secret was refused"
            );
        }
    }
}

// ---------------------------------------------------------------------------
// Listener drain with an idle keep-alive client
// ---------------------------------------------------------------------------

mod drain {
    use super::*;

    /// Open a keep-alive connection, complete one request on it, and leave
    /// it idle. Returns the open stream.
    async fn idle_client(addr: SocketAddr, path: &str, authorization: Option<&str>) -> TcpStream {
        let mut stream = TcpStream::connect(addr).await.expect("connect");
        let mut raw = format!("GET {path} HTTP/1.1\r\nhost: localhost\r\n");
        if let Some(value) = authorization {
            raw.push_str(&format!("authorization: {value}\r\n"));
        }
        raw.push_str("\r\n");
        stream.write_all(raw.as_bytes()).await.expect("send");
        let reply = tokio::time::timeout(IO_BUDGET, read_one_response(&mut stream))
            .await
            .expect("a response on the keep-alive connection");
        assert_eq!(reply.status, 200, "{}", reply.body_text());
        assert_ne!(
            reply.header("connection").map(str::to_ascii_lowercase),
            Some("close".to_owned()),
            "the connection stays open"
        );
        stream
    }

    async fn assert_serve_returns_within_budget(server: Listener, idle: TcpStream, what: &str) {
        let Listener {
            trigger,
            mut serving,
            ..
        } = server;
        let started = Instant::now();
        trigger.signal();
        let finished = tokio::time::timeout(LISTENER_DRAIN_BUDGET, &mut serving).await;
        let elapsed = started.elapsed();
        drop(idle);
        if finished.is_err() {
            serving.abort();
        }
        assert!(
            finished.is_ok(),
            "{what} still serving {elapsed:?} after shutdown with an idle keep-alive client; \
             the binary gives it {LISTENER_DRAIN_BUDGET:?} and then exits FAILURE"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn admin_server_serve_returns_within_two_seconds_with_an_idle_keep_alive_client() {
        let server = Listener::admin().await;
        let authed = format!("Bearer {ADMIN_TOKEN}");
        let idle = idle_client(server.addr, "/v1/bounds", Some(&authed)).await;
        assert_serve_returns_within_budget(server, idle, "the admin listener").await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn public_server_serve_returns_within_two_seconds_with_an_idle_scraper() {
        let server =
            Listener::start(AdminServer::public, config::Config::for_tests(), Vec::new()).await;
        let idle = idle_client(server.addr, "/healthz", None).await;
        assert_serve_returns_within_budget(server, idle, "the public listener").await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn admin_server_serve_returns_within_two_seconds_with_no_client() {
        let server = Listener::admin().await;
        let Listener {
            trigger,
            mut serving,
            ..
        } = server;
        trigger.signal();
        let finished = tokio::time::timeout(LISTENER_DRAIN_BUDGET, &mut serving).await;
        if finished.is_err() {
            serving.abort();
        }
        let served = finished.expect("an idle admin listener stops within its budget");
        served
            .expect("serve task")
            .expect("serve returns its address");
    }
}

// ---------------------------------------------------------------------------
// /readyz against stalled and exited shards
// ---------------------------------------------------------------------------

mod readiness {
    use super::*;

    const PASS: u8 = 0;
    const HOLD: u8 = 1;
    const PANIC: u8 = 2;

    /// The longest a held embed blocks, so a failed test cannot wedge a shard
    /// executor for good.
    const HOLD_CAP: Duration = Duration::from_secs(20);

    /// Decides what one shard's embedder does: answer, block the calling
    /// thread until released, or panic once.
    #[derive(Default)]
    struct EmbedGate {
        mode: AtomicU8,
        entered: AtomicUsize,
        released: Mutex<bool>,
        wake: Condvar,
    }

    impl EmbedGate {
        fn arm(&self, mode: u8) {
            self.mode.store(mode, Ordering::SeqCst);
        }

        fn release(&self) {
            self.mode.store(PASS, Ordering::SeqCst);
            *self.released.lock().unwrap() = true;
            self.wake.notify_all();
        }

        fn on_embed(&self) {
            match self.mode.load(Ordering::SeqCst) {
                HOLD => {
                    self.entered.fetch_add(1, Ordering::SeqCst);
                    let deadline = Instant::now() + HOLD_CAP;
                    let mut released = self.released.lock().unwrap();
                    while !*released {
                        let left = deadline.saturating_duration_since(Instant::now());
                        if left.is_zero() {
                            break;
                        }
                        released = self.wake.wait_timeout(released, left).unwrap().0;
                    }
                }
                PANIC => {
                    self.mode.store(PASS, Ordering::SeqCst);
                    self.entered.fetch_add(1, Ordering::SeqCst);
                    panic!("deep_admin_edges: injected embedder panic on the shard executor");
                }
                _ => {}
            }
        }
    }

    /// An embedder that runs on the calling shard executor, so a held embed
    /// stalls that executor and a panicking one unwinds it.
    struct GatedEmbedder(Arc<EmbedGate>);

    impl Dispatcher for GatedEmbedder {
        fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
            Box::pin(async move {
                self.0.on_embed();
                Ok([0.0; VECTOR_DIM])
            })
        }
        fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
            Box::pin(async move {
                self.0.on_embed();
                Ok(vec![[0.0; VECTOR_DIM]; texts.len()])
            })
        }
        fn query_prefix(&self) -> &str {
            ""
        }
        fn fingerprint(&self) -> [u8; 16] {
            [0; 16]
        }
        fn occupies_calling_thread(&self) -> bool {
            false
        }
    }

    /// Shards behind gated embedders, with the public listener over them.
    struct Fleet {
        public: Listener,
        handles: Vec<ShardHandle>,
        joiners: Vec<ShardJoiner>,
        gates: Vec<Arc<EmbedGate>>,
        _data: TempDir,
    }

    impl Fleet {
        async fn start(n_shards: usize) -> Self {
            let data = TempDir::new().expect("data dir");
            let keystore = config::KeystoreConfig {
                dir: Some(data.path().join("keystore")),
                replica_dir: Some(data.path().join("destruction-log")),
                signing_seed: None,
            };
            let key_sources = Arc::new(
                shard::keys::open(&keystore, data.path(), None).expect("key material opens"),
            );
            let mut handles = Vec::new();
            let mut joiners = Vec::new();
            let mut gates = Vec::new();
            for shard_id in 0..n_shards {
                let gate = Arc::new(EmbedGate::default());
                let dispatcher: Arc<dyn Dispatcher> = Arc::new(GatedEmbedder(gate.clone()));
                let cfg = ShardSpawnConfig::new(data.path(), dispatcher)
                    .with_key_sources(key_sources.clone())
                    .with_generation_custody(Some(key_sources.clone()))
                    .with_fixture_extractor_drain_disabled();
                let (h, j) = spawn_shard(shard_id as u16, cfg).expect("spawn shard");
                handles.push(h);
                joiners.push(j);
                gates.push(gate);
            }
            let public = Listener::start(
                AdminServer::public,
                config::Config::for_tests(),
                handles.clone(),
            )
            .await;
            Self {
                public,
                handles,
                joiners,
                gates,
                _data: data,
            }
        }

        async fn stop(self) {
            for gate in &self.gates {
                gate.release();
            }
            self.public.stop().await;
            drop(self.handles);
            for joiner in self.joiners {
                let joined = tokio::time::timeout(
                    SHARD_STATE_BUDGET,
                    tokio::task::spawn_blocking(move || joiner.join()),
                )
                .await;
                let _ = joined;
            }
        }
    }

    fn caller(namespace: &str) -> RequestCaller {
        RequestCaller::from_scope(
            brain_core::SpaceId::new(),
            [0u8; 16],
            [0u8; 16],
            namespace.to_owned(),
            perm_bits::FULL,
        )
    }

    async fn try_dispatch(
        shard: &ShardHandle,
        caller: RequestCaller,
        req: WireRequestBody,
    ) -> Result<WireResponseBody, DispatchError> {
        let outcome = tokio::time::timeout(
            SHARD_STATE_BUDGET,
            shard.dispatch_op(req, caller, tracing::Span::none()),
        )
        .await
        .expect("the shard answers")?;
        match outcome {
            DispatchOutcome::Single(body) => Ok(body),
            DispatchOutcome::Stream(_) => panic!("unexpected streaming response"),
        }
    }

    async fn dispatch(
        shard: &ShardHandle,
        caller: RequestCaller,
        req: WireRequestBody,
    ) -> WireResponseBody {
        try_dispatch(shard, caller, req).await.expect("dispatch")
    }

    async fn create_space(shard: &ShardHandle, caller: RequestCaller) {
        let created = dispatch(
            shard,
            caller,
            WireRequestBody::SpaceCreate(SpaceCreateRequest {
                metadata: None,
                act_as: None,
                extraction: brain_protocol::ExtractionMode::Disabled,
            }),
        )
        .await;
        assert!(
            matches!(created, WireResponseBody::SpaceCreate(ref c) if c.created),
            "space created: {created:?}"
        );
    }

    fn encode(text: &str) -> WireRequestBody {
        WireRequestBody::Encode(EncodeRequest {
            text: text.into(),
            session_id: 1,
            txn_id: None,
            source_context: None,
            act_as: None,
            wait: brain_protocol::WaitMode::Ack,
            allow_duplicates: false,
        })
    }

    /// Create a space on `shard` and write one memory into it, so the shard's
    /// embedding work reaches its embedder.
    async fn queue_embedding(shard: &ShardHandle, caller: RequestCaller, text: &str) {
        create_space(shard, caller.clone()).await;
        let encoded = dispatch(shard, caller, encode(text)).await;
        assert!(
            matches!(encoded, WireResponseBody::Encode(_)),
            "memory acknowledged: {encoded:?}"
        );
    }

    /// Like [`queue_embedding`], on a shard whose embedder is armed to panic:
    /// the write is either acknowledged or refused with `ShardDisconnected`
    /// because the panicking embed already took the executor down. Any other
    /// reply fails.
    async fn queue_embedding_until_fault(shard: &ShardHandle, caller: RequestCaller, text: &str) {
        create_space(shard, caller.clone()).await;
        match try_dispatch(shard, caller, encode(text)).await {
            Ok(WireResponseBody::Encode(_)) | Err(DispatchError::ShardDisconnected) => {}
            other => panic!("memory acknowledged or shard gone: {other:?}"),
        }
    }

    async fn wait_until(what: &str, mut done: impl FnMut() -> bool) {
        let deadline = Instant::now() + SHARD_STATE_BUDGET;
        while !done() {
            assert!(
                Instant::now() < deadline,
                "precondition not reached within {SHARD_STATE_BUDGET:?}: {what}"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    async fn readyz(addr: SocketAddr) -> (Reply, Duration) {
        let started = Instant::now();
        let reply = exchange(addr, &request("GET", "/readyz", None, "")).await;
        (reply, started.elapsed())
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn readyz_answers_while_every_shard_is_busy() {
        let fleet = Fleet::start(2).await;
        for (i, shard) in fleet.handles.iter().enumerate() {
            fleet.gates[i].arm(HOLD);
            queue_embedding(
                shard,
                caller(&format!("busy-ns-{i}")),
                "the harbour pilot logs each tide",
            )
            .await;
        }
        let gates = fleet.gates.clone();
        wait_until("every shard executor is inside its held embedder", || {
            gates.iter().all(|g| g.entered.load(Ordering::SeqCst) > 0)
        })
        .await;

        for _ in 0..5 {
            let (reply, took) = readyz(fleet.public.addr).await;
            assert_eq!(reply.status, 200, "{}", reply.body_text());
            assert!(
                took < READYZ_BUDGET,
                "/readyz took {took:?} while every shard was stalled; it must not dial a shard"
            );
            let body: serde_json::Value = serde_json::from_slice(&reply.body).unwrap();
            assert_eq!(body["checks"]["shards:alive"][0]["observedValue"], 2);
        }
        fleet.stop().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn readyz_fails_once_a_shard_executor_has_exited() {
        let fleet = Fleet::start(2).await;
        let (reply, _) = readyz(fleet.public.addr).await;
        assert_eq!(reply.status, 200, "both shards serve before the fault");

        fleet.gates[1].arm(PANIC);
        queue_embedding_until_fault(
            &fleet.handles[1],
            caller("dead-ns-1"),
            "the lamplighter counts the wicks",
        )
        .await;
        let dead = fleet.handles[1].clone();
        wait_until("shard 1's executor exits after its embedder panics", || {
            !dead.is_alive()
        })
        .await;
        assert!(fleet.handles[0].is_alive(), "shard 0 is untouched");

        let (reply, took) = readyz(fleet.public.addr).await;
        assert!(took < READYZ_BUDGET, "/readyz took {took:?}");
        assert_eq!(reply.status, 503, "{}", reply.body_text());
        let body: serde_json::Value = serde_json::from_slice(&reply.body).unwrap();
        assert_eq!(body["status"], "fail");
        assert_eq!(body["checks"]["shards:alive"][0]["observedValue"], 1);
        assert_eq!(body["checks"]["shards:alive"][0]["status"], "fail");
        assert_eq!(body["output"], "1 of 2 shards are serving");
        fleet.stop().await;
    }
}
