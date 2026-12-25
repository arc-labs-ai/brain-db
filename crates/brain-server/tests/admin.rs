//! Integration tests for the admin HTTP server.
//!
//! Each test brings up an `AdminServer` (and where needed, a
//! `ConnectionListener` + shards) on `127.0.0.1:0`, makes a single
//! HTTP/1.1 GET, and asserts the response.

#![cfg(target_os = "linux")]

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Duration;

use brain_protocol::connection::handshake::{AuthMethod, ServerCapabilities};
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::admin;
use brain_server::bootstrap::{RecentErrorLayer, RecentErrors};
use brain_server::config;
use brain_server::metrics;
use brain_server::network::auth;
use brain_server::network::connection;
use brain_server::network::routing;
use brain_server::shard;

use admin::{AdminServer, AdminState};
use brain_embed::{Dispatcher, VECTOR_DIM};
use connection::{
    ConnectionLimits, ConnectionListener, ConnectionMetrics, ShutdownSignal, ShutdownTrigger,
    Topology,
};
use routing::RoutingTable;
use shard::{spawn_shard, ShardHandle, ShardJoiner, ShardSpawnConfig};

use brain_metadata::api_keys::bits as perm_bits;
use brain_ops::{DispatchOutcome, RequestCaller};
use brain_protocol::envelope::request::{
    EncodeRequest, RequestBody as WireRequestBody, SpaceCreateRequest,
};
use brain_protocol::envelope::response::ResponseBody as WireResponseBody;

struct TestStubDispatcher;
impl Dispatcher for TestStubDispatcher {
    fn embed<'a>(&'a self, _: &'a str) -> brain_embed::EmbedFuture<'a> {
        Box::pin(async move { Ok([0.0; VECTOR_DIM]) })
    }
    fn embed_batch<'a>(&'a self, texts: &'a [&'a str]) -> brain_embed::EmbedBatchFuture<'a> {
        Box::pin(async move { Ok(vec![[0.0; VECTOR_DIM]; texts.len()]) })
    }
    fn query_prefix(&self) -> &str {
        ""
    }
    fn fingerprint(&self) -> [u8; 16] {
        [0; 16]
    }
}
fn stub_dispatcher() -> Arc<dyn Dispatcher> {
    Arc::new(TestStubDispatcher)
}

// ---------------------------------------------------------------------------
// Scaffold
// ---------------------------------------------------------------------------

struct Bringup {
    admin_addr: SocketAddr,
    conn_addr: Option<SocketAddr>,
    trigger: ShutdownTrigger,
    admin_handle: tokio::task::JoinHandle<std::io::Result<SocketAddr>>,
    listener_handle: Option<tokio::task::JoinHandle<std::io::Result<SocketAddr>>>,
    handles: Vec<ShardHandle>,
    joiners: Vec<Option<ShardJoiner>>,
    _data_dir: Option<TempDir>,
}

impl Bringup {
    async fn stop(mut self) {
        self.trigger.signal();
        let _ = tokio::time::timeout(Duration::from_secs(2), &mut self.admin_handle).await;
        if let Some(h) = self.listener_handle.as_mut() {
            let _ = tokio::time::timeout(Duration::from_secs(2), h).await;
        }
        drop(self.handles);
        for joiner in self.joiners.iter_mut().filter_map(|j| j.take()) {
            let _ = tokio::task::spawn_blocking(move || joiner.join())
                .await
                .map_err(|_| ());
        }
    }
}

/// Admin-only bringup. No shards spawned; the worker-counter test
/// uses `start_admin_with_shards` instead.
async fn start_admin_only() -> Bringup {
    start_admin_with_config(config::Config::for_tests(), None).await
}

async fn start_admin_with_config(
    config: config::Config,
    live: Option<Arc<config::LiveConfig>>,
) -> Bringup {
    let (trigger, signal) = ShutdownSignal::channel();
    let connections = Arc::new(ConnectionMetrics::default());
    let auth_store = {
        let tmp = tempfile::TempDir::new().expect("tmpdir");
        let p = tmp.path().join("api_keys.redb");
        let store = Arc::new(crate::auth::AuthStore::open(&p).expect("open auth store"));
        std::mem::forget(tmp);
        store
    };
    let mut state = AdminState::new(
        Arc::new(Vec::new()),
        connections,
        Arc::new(config),
        Arc::new(metrics::request::RequestMetrics::new()),
        auth_store,
        None,
    );
    if let Some(live) = live {
        state = state.with_live_config(live);
    }
    let admin = AdminServer::new("127.0.0.1:0".parse().unwrap(), Arc::new(state), signal);
    let bound = admin.bind().await.expect("bind admin");
    let admin_addr = bound.local_addr();
    let admin_handle = tokio::spawn(async move { bound.serve().await });

    Bringup {
        admin_addr,
        conn_addr: None,
        trigger,
        admin_handle,
        listener_handle: None,
        handles: Vec::new(),
        joiners: Vec::new(),
        _data_dir: None,
    }
}

/// Bring up shards + connection listener + admin server. Shares
/// connection metrics so a TCP connect on the connection listener
/// shows up in `/metrics`.
async fn start_admin_with_shards(n_shards: usize) -> Bringup {
    start_admin_with_shard_config(n_shards, |cfg| cfg).await
}

async fn start_admin_with_shard_config(
    n_shards: usize,
    configure: impl Fn(ShardSpawnConfig) -> ShardSpawnConfig,
) -> Bringup {
    start_admin_with_diagnostics(n_shards, configure, None).await
}

async fn start_admin_with_diagnostics(
    n_shards: usize,
    configure: impl Fn(ShardSpawnConfig) -> ShardSpawnConfig,
    recent_errors: Option<Arc<RecentErrors>>,
) -> Bringup {
    let data_dir = TempDir::new().expect("tmp");
    // The deployment's real key material, so a caller can create a space.
    let keystore = config::KeystoreConfig {
        dir: Some(data_dir.path().join("keystore")),
        replica_dir: Some(data_dir.path().join("destruction-log")),
        signing_seed: None,
    };
    let key_sources = Arc::new(
        shard::keys::open(&keystore, data_dir.path(), None)
            .expect("the deployment's key material opens"),
    );
    let mut handles = Vec::with_capacity(n_shards);
    let mut joiners = Vec::with_capacity(n_shards);
    for shard_id in 0..n_shards {
        let cfg = configure(
            ShardSpawnConfig::new(data_dir.path(), stub_dispatcher())
                .with_key_sources(key_sources.clone())
                .with_generation_custody(Some(key_sources.clone())),
        );
        let (h, j) = spawn_shard(shard_id as u16, cfg).expect("spawn shard");
        handles.push(h);
        joiners.push(Some(j));
    }
    let shards: Arc<Vec<ShardHandle>> = Arc::new(handles.clone());
    let routing = Arc::new(arc_swap::ArcSwap::from_pointee(
        RoutingTable::new(n_shards as u16, std::collections::HashMap::new()).unwrap(),
    ));
    let request_metrics = Arc::new(metrics::request::RequestMetrics::new());
    let __auth_store = {
        let tmp = tempfile::TempDir::new().expect("tmpdir");
        let p = tmp.path().join("api_keys.redb");
        let store = std::sync::Arc::new(crate::auth::AuthStore::open(&p).expect("open auth store"));
        std::mem::forget(tmp);
        store
    };
    let topology = Topology {
        boot_nonce: brain_server::shard::BootNonce::from_clock(),
        connection_sequence: std::sync::Arc::new(std::sync::atomic::AtomicU64::new(1)),
        shards: shards.clone(),
        routing,
        server_caps: Arc::new(ServerCapabilities::streaming_only(
            "brain-server/test",
            vec![AuthMethod::Token],
        )),
        request_metrics: request_metrics.clone(),
        auth_store: __auth_store.clone(),
    };
    let connections = Arc::new(ConnectionMetrics::default());

    let (trigger, signal) = ShutdownSignal::channel();
    let listener = ConnectionListener::new(
        "127.0.0.1:0".parse().unwrap(),
        None,
        topology,
        connections.clone(),
        ConnectionLimits::default(),
        signal.clone(),
    );
    let bound_listener = listener.bind().expect("bind listener");
    let conn_addr = bound_listener.local_addr();
    let listener_handle = tokio::spawn(async move { bound_listener.serve().await });

    let mut state = AdminState::new(
        shards,
        connections,
        Arc::new(config::Config::for_tests()),
        request_metrics,
        __auth_store.clone(),
        None,
    );
    if let Some(history) = recent_errors {
        state = state.with_recent_errors(history);
    }
    let admin = AdminServer::new("127.0.0.1:0".parse().unwrap(), Arc::new(state), signal);
    let bound_admin = admin.bind().await.expect("bind admin");
    let admin_addr = bound_admin.local_addr();
    let admin_handle = tokio::spawn(async move { bound_admin.serve().await });

    Bringup {
        admin_addr,
        conn_addr: Some(conn_addr),
        trigger,
        admin_handle,
        listener_handle: Some(listener_handle),
        handles,
        joiners,
        _data_dir: Some(data_dir),
    }
}

/// Single-shot GET. Returns (status_code, body).
async fn http_get(addr: SocketAddr, path: &str) -> (u16, String) {
    let (code, _, body) = http_request(addr, "GET", path).await;
    (code, body)
}

/// Single-shot public request. Returns status, headers and body.
async fn http_request(addr: SocketAddr, method: &str, path: &str) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let req = format!("{method} {path} HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await.expect("send");
    stream.flush().await.expect("flush");
    read_http_response(stream).await
}

/// Single-shot authenticated request. Returns status, headers and body.
async fn http_request_authed(addr: SocketAddr, method: &str, path: &str) -> (u16, String, String) {
    read_http_response(open_authed_request(addr, method, path).await).await
}

async fn read_http_response(mut stream: TcpStream) -> (u16, String, String) {
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.expect("read");
    let response = std::str::from_utf8(&buf).expect("UTF-8 response");
    let (headers, body) = response.split_once("\r\n\r\n").expect("HTTP response");
    let code = headers
        .lines()
        .next()
        .and_then(|line| line.split(' ').nth(1))
        .and_then(|code| code.parse().ok())
        .expect("HTTP status code");
    (code, headers.to_owned(), body.to_owned())
}

/// Admin bearer token configured by `config::Config::for_tests`. Every
/// `/v1/*` route is gated on it.
const ADMIN_TOKEN: &str = "test-admin-token";

/// Authed GET against a gated `/v1/*` route. Returns (status_code, body).
async fn http_get_authed(addr: SocketAddr, path: &str) -> (u16, String) {
    http_send(addr, "GET", path).await
}

/// Authed POST with an empty body against a gated `/v1/*` route.
async fn http_post_authed(addr: SocketAddr, path: &str) -> (u16, String) {
    http_send(addr, "POST", path).await
}

/// Single-shot authenticated request with an empty body.
async fn http_send(addr: SocketAddr, method: &str, path: &str) -> (u16, String) {
    let mut stream = open_authed_request(addr, method, path).await;
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.expect("read");
    let response = String::from_utf8_lossy(&buf).into_owned();
    let first_line = response.lines().next().unwrap_or("");
    let code = first_line
        .split(' ')
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    let body = response
        .split_once("\r\n\r\n")
        .map(|(_, b)| b.to_owned())
        .unwrap_or_default();
    (code, body)
}

async fn open_authed_request(addr: SocketAddr, method: &str, path: &str) -> TcpStream {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nhost: localhost\r\nauthorization: Bearer {ADMIN_TOKEN}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).await.expect("send");
    stream.flush().await.expect("flush");
    stream
}

/// Unauthenticated request; returns the whole raw response, lower-cased,
/// so header names and values can be checked.
async fn http_raw(addr: SocketAddr, method: &str, path: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let req = format!(
        "{method} {path} HTTP/1.1\r\nhost: localhost\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
    );
    stream.write_all(req.as_bytes()).await.expect("send");
    stream.flush().await.expect("flush");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.expect("read");
    String::from_utf8_lossy(&buf).to_lowercase()
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn healthz_reports_liveness_with_no_shards() {
    let server = start_admin_only().await;
    let body = health_probe(server.admin_addr, "/healthz", 200).await;
    assert_eq!(body["status"], "pass");
    assert_eq!(body["releaseId"], env!("CARGO_PKG_VERSION"));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn readyz_reports_serving_shards() {
    let shard_count = 1;
    let server = start_admin_with_shards(shard_count).await;
    let body = health_probe(server.admin_addr, "/readyz", 200).await;
    assert_eq!(body["status"], "pass");
    let check = &body["checks"]["shards:alive"][0];
    assert_eq!(check["observedValue"], shard_count);
    assert_eq!(check["status"], "pass");
    assert!(body.get("output").is_none());
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_cpu_profile_validates_query_and_auth() {
    let server = start_admin_only().await;
    let addr = server.admin_addr;
    const ROUTE: &str = "/v1/diagnostics/profile";
    let (status, headers, _) = http_request(addr, "POST", ROUTE).await;
    assert_eq!(status, 401);
    assert!(headers
        .to_ascii_lowercase()
        .contains("www-authenticate: bearer"));

    for query in [
        "shard=-1",
        "shard=+0",
        "shard=0&shard=0",
        "shard=",
        "duration_secs=0",
        "duration_secs=11",
        "duration_secs=1.5",
        "duration_secs=1&duration_secs=2",
        "duration_secs",
        "samples=100",
    ] {
        let (status, body) = http_post_authed(addr, &format!("{ROUTE}?{query}")).await;
        assert_eq!(status, 400, "{query}: {body}");
        let problem: serde_json::Value = serde_json::from_str(&body).expect("problem JSON");
        assert_eq!(problem["status"], 400);
    }

    let (status, body) = http_post_authed(addr, ROUTE).await;
    assert_eq!(status, 404, "{body}");
    let problem: serde_json::Value = serde_json::from_str(&body).expect("problem JSON");
    assert_eq!(problem["status"], 404);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_cpu_profile_limits_concurrent_captures_across_shards() {
    let server = start_admin_with_shards(2).await;
    let addr = server.admin_addr;
    let (zero, one) = tokio::join!(
        http_post_authed(addr, "/v1/diagnostics/profile?duration_secs=1"),
        http_post_authed(addr, "/v1/diagnostics/profile?shard=1&duration_secs=1"),
    );
    let statuses = (zero.0, one.0);
    match statuses {
        (200, 409) => assert_profile_response(0, &zero.1),
        (409, 200) => assert_profile_response(1, &one.1),
        (503, 503 | 409) | (409, 503) => {
            for (status, body) in [&zero, &one] {
                if *status == 503 {
                    let problem: serde_json::Value =
                        serde_json::from_str(body).expect("problem JSON");
                    assert_eq!(
                        problem["detail"],
                        "CPU profiling requires Linux perf event access"
                    );
                }
            }
        }
        _ => panic!("unexpected profile responses: {zero:?}, {one:?}"),
    }
    server.stop().await;
}

#[test]
fn admin_cpu_profile_recovers_after_blocking_pool_saturation() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime with one blocking worker");
    runtime.block_on(async {
        let server = start_admin_with_shards(1).await;
        let addr = server.admin_addr;
        const ROUTE: &str = "/v1/diagnostics/profile?duration_secs=1";
        let (occupied, pool_occupied) = tokio::sync::oneshot::channel();
        let (release_worker, wait_for_release) = std::sync::mpsc::channel::<()>();
        let blocker = tokio::task::spawn_blocking(move || {
            occupied.send(()).expect("pool saturation observer");
            let _ = wait_for_release.recv_timeout(Duration::from_secs(10));
        });
        pool_occupied.await.expect("blocking worker occupied");

        let (status, body) =
            tokio::time::timeout(Duration::from_secs(4), http_post_authed(addr, ROUTE))
                .await
                .expect("profile request returned within setup budget");
        assert_eq!(status, 503, "{body}");
        let problem: serde_json::Value = serde_json::from_str(&body).expect("problem JSON");
        if problem["detail"] == "CPU profiling requires Linux perf event access" {
            drop(release_worker);
            blocker.await.expect("blocking worker closed");
            server.stop().await;
            return;
        }
        assert_eq!(
            problem["detail"],
            "CPU profile worker did not become ready in time"
        );
        let (status, body) = http_post_authed(addr, ROUTE).await;
        assert_eq!(status, 503, "{body}");
        let problem: serde_json::Value = serde_json::from_str(&body).expect("problem JSON");
        assert_eq!(problem["detail"], "CPU profile worker is unavailable");

        drop(release_worker);
        blocker.await.expect("blocking worker closed");
        let (status, body) = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let (status, body) = http_post_authed(addr, ROUTE).await;
                if status != 503 {
                    return (status, body);
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("profile requests recovered after the worker became available");
        assert_eq!(status, 200, "{body}");
        assert_profile_response(0, &body);
        server.stop().await;
    });
}

fn assert_profile_response(shard: usize, body: &str) {
    let profile: serde_json::Value = serde_json::from_str(body).expect("profile JSON");
    assert_eq!(profile["shard"], shard);
    assert_eq!(profile["duration_secs"], 1);
    assert!(profile["duration_ms"].as_u64().expect("measured duration") >= 1_000);
    assert_eq!(profile["sample_period_ns"], 10_000_000);
    let resolved_samples: u64 = profile["hotspots"]
        .as_array()
        .expect("hotspots")
        .iter()
        .map(|entry| {
            assert!(!entry["symbol"].as_str().expect("symbol name").is_empty());
            entry["samples"].as_u64().expect("symbol sample count")
        })
        .sum();
    assert_eq!(
        profile["collected_samples"],
        resolved_samples
            + profile["unresolved_samples"]
                .as_u64()
                .expect("unresolved samples")
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn readyz_fails_with_no_shards() {
    let server = start_admin_only().await;
    let body = health_probe(server.admin_addr, "/readyz", 503).await;
    assert_eq!(body["status"], "fail");
    assert_eq!(body["checks"]["shards:alive"][0]["status"], "fail");
    assert_eq!(body["output"], "no shards");
    server.stop().await;
}

async fn health_probe(addr: SocketAddr, path: &str, expected_status: u16) -> serde_json::Value {
    let (code, headers, body) = http_request(addr, "GET", path).await;
    assert_eq!(code, expected_status);
    assert_health_headers(&headers);

    let (code, headers, head_body) = http_request(addr, "HEAD", path).await;
    assert_eq!(code, expected_status);
    assert_health_headers(&headers);
    assert!(head_body.is_empty());

    serde_json::from_str(&body).expect("health response JSON")
}

fn assert_health_headers(headers: &str) {
    assert!(headers
        .lines()
        .any(|line| line.eq_ignore_ascii_case("content-type: application/health+json")));
    assert!(headers
        .lines()
        .any(|line| line.eq_ignore_ascii_case("cache-control: no-store")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn metrics_emits_build_info_and_up() {
    let server = start_admin_only().await;
    let (code, body) = http_get(server.admin_addr, "/metrics").await;
    assert_eq!(code, 200);
    assert!(
        body.contains("brain_build_info{"),
        "missing brain_build_info; body:\n{body}"
    );
    assert!(
        body.contains("brain_up 1"),
        "missing brain_up; body:\n{body}"
    );
    assert!(
        body.contains("brain_shards_total 0"),
        "expected zero shards in admin-only mode; body:\n{body}"
    );
    assert!(
        body.contains("process_uptime_seconds"),
        "missing process_uptime_seconds"
    );
    // config_info + process resource metrics.
    assert!(
        body.contains("brain_config_info{"),
        "missing brain_config_info; body:\n{body}"
    );
    assert!(
        body.contains("process_cpu_seconds_total"),
        "missing process_cpu_seconds_total"
    );
    assert!(
        body.contains("process_open_fds "),
        "missing process_open_fds"
    );
    assert!(
        body.contains("process_memory_resident_bytes "),
        "missing process_memory_resident_bytes"
    );
    // Connection-extended family.
    assert!(
        body.contains("brain_connections_closed_total{reason=\"bye\"}"),
        "missing brain_connections_closed_total{{reason=\"bye\"}}"
    );
    assert!(
        body.contains("brain_frame_send_total"),
        "missing brain_frame_send_total"
    );
    assert!(
        body.contains("brain_frame_recv_total"),
        "missing brain_frame_recv_total"
    );
    // Frame-size histogram lines should appear once exposition
    // walks ConnectionMetrics. Empty histogram is fine — count=0
    // still emits the bucket + _sum + _count lines.
    assert!(
        body.contains("brain_frame_size_bytes_bucket{direction=\"send\""),
        "missing brain_frame_size_bytes send buckets"
    );
    assert!(
        body.contains("brain_frame_size_bytes_bucket{direction=\"recv\""),
        "missing brain_frame_size_bytes recv buckets"
    );
    server.stop().await;
}

/// Every space registry family reaches a real scrape, once per shard, with
/// every state, cause and outcome and no per-space label.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metrics_emits_space_registry_series() {
    let server = start_admin_with_shards(1).await;
    let (code, body) = http_get(server.admin_addr, "/metrics").await;
    assert_eq!(code, 200);
    let mut expected: Vec<String> = Vec::new();
    for state in [
        "cold",
        "opening",
        "ready",
        "faulted",
        "repair_faulted",
        "closing",
        "retiring",
    ] {
        expected.push(format!(
            "brain_space_slots{{shard=\"0\",state=\"{state}\"}} 0"
        ));
    }
    for class in ["foreground", "background"] {
        for cause in ["queue_full", "queue_deadline", "residency_full", "busy"] {
            expected.push(format!(
                "brain_space_write_backpressure_total{{shard=\"0\",class=\"{class}\",cause=\"{cause}\"}} 0"
            ));
        }
    }
    for outcome in ["retired", "aborted", "faulted"] {
        expected.push(format!(
            "brain_space_retirements_total{{shard=\"0\",outcome=\"{outcome}\"}} 0"
        ));
    }
    for structure in [
        "memory_vectors",
        "entity_vectors",
        "statement_vectors",
        "hype_vectors",
        "memory_ann",
    ] {
        expected.push(format!(
            "brain_space_footprint_bytes{{shard=\"0\",structure=\"{structure}\"}} 0"
        ));
    }
    for family in [
        "brain_space_resident_reserved_bytes",
        "brain_space_memories",
        "brain_space_memories_unmeasured_spaces",
        "brain_space_write_queue_depth_max",
        "brain_space_cold_opens_total",
        "brain_space_evictions_total",
        "brain_space_slot_faults_total",
    ] {
        expected.push(format!("{family}{{shard=\"0\"}} 0"));
    }
    for family in [
        "brain_space_write_wait_seconds",
        "brain_space_write_service_seconds",
        "brain_space_write_append_seconds",
        "brain_space_retire_seconds",
    ] {
        expected.push(format!("# TYPE {family} histogram"));
        expected.push(format!("{family}_bucket{{shard=\"0\",le=\"+Inf\"}} 0"));
        expected.push(format!("{family}_count{{shard=\"0\"}} 0"));
    }
    let samples = |name: &str| {
        body.lines()
            .filter(|line| line.split(['{', ' ', '\t']).next() == Some(name))
            .collect::<Vec<_>>()
    };
    for family in [
        "brain_space_eviction_skipped_busy_total",
        "brain_space_reads_total",
        "brain_space_read_reopen_total",
        "brain_space_replay_retired_skipped_total",
        "brain_space_lexical_changes_abandoned_total",
    ] {
        let header = format!("# TYPE {family} counter");
        assert!(body.lines().any(|line| line == header), "missing {header}");
        assert_eq!(samples(family), [format!("{family}{{shard=\"0\"}} 0")]);
    }

    let histogram = "brain_space_cold_open_seconds";
    let header = format!("# TYPE {histogram} histogram");
    assert!(body.lines().any(|line| line == header), "missing {header}");
    for suffix in ["sum", "count"] {
        let name = format!("{histogram}_{suffix}");
        assert_eq!(samples(&name), [format!("{name}{{shard=\"0\"}} 0")]);
    }
    let bucket_name = format!("{histogram}_bucket");
    let bucket_prefix = format!("{bucket_name}{{shard=\"0\",le=\"");
    let buckets = samples(&bucket_name);
    let mut infinity_buckets = 0;
    for line in buckets {
        let bound = line
            .strip_prefix(&bucket_prefix)
            .and_then(|rest| rest.strip_suffix("\"} 0"))
            .unwrap_or_else(|| panic!("invalid cold-open bucket: {line}"));
        if bound == "+Inf" {
            infinity_buckets += 1;
        } else {
            assert!(
                bound.parse::<f64>().is_ok_and(f64::is_finite),
                "invalid cold-open bucket bound: {line}"
            );
        }
    }
    assert_eq!(infinity_buckets, 1);
    for line in &expected {
        assert!(
            body.contains(line.as_str()),
            "missing {line}; body:\n{body}"
        );
    }
    for line in body.lines().filter(|line| line.starts_with("brain_space_")) {
        assert!(
            !line.contains("space_id") && !line.contains("namespace"),
            "a space registry series names a space: {line}"
        );
    }
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metrics_emits_retriever_and_query_series() {
    // The retriever_* / query_* families are always wired (recall runs
    // on every shard), so their series are present at startup with zero
    // values before the first recall.
    let server = start_admin_with_shards(1).await;
    let (code, body) = http_get(server.admin_addr, "/metrics").await;
    assert_eq!(code, 200);

    for retriever in ["semantic", "lexical", "graph"] {
        let needle =
            format!("brain_retriever_invocations_total{{shard=\"0\",retriever=\"{retriever}\"}}");
        assert!(body.contains(&needle), "missing {needle}; body:\n{body}");
        let needle =
            format!("brain_retriever_candidates_total{{shard=\"0\",retriever=\"{retriever}\"}}");
        assert!(body.contains(&needle), "missing {needle}");
    }
    assert!(
        body.contains("brain_retriever_latency_ms_bucket{shard=\"0\",retriever=\"semantic\","),
        "missing brain_retriever_latency_ms histogram; body:\n{body}"
    );

    assert!(
        body.contains("brain_query_total{shard=\"0\"}"),
        "missing brain_query_total; body:\n{body}"
    );
    for outcome in ["single", "many", "none"] {
        let needle = format!("brain_query_outcome_total{{shard=\"0\",outcome=\"{outcome}\"}}");
        assert!(body.contains(&needle), "missing {needle}");
    }
    assert!(
        body.contains("brain_query_latency_ms_bucket{shard=\"0\","),
        "missing brain_query_latency_ms histogram"
    );
    assert!(
        body.contains("brain_query_fusion_k_bucket{shard=\"0\","),
        "missing brain_query_fusion_k histogram"
    );
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metrics_increments_connections_total_on_accept() {
    let server = start_admin_with_shards(1).await;
    let conn_addr = server.conn_addr.expect("conn_addr");

    // Open + close two TCP connections (no handshake; just the
    // accept counter).
    for _ in 0..2 {
        let s = TcpStream::connect(conn_addr).await.expect("connect");
        drop(s);
    }
    // Allow the accept loop + ConnectionGuard to update the atomic.
    tokio::time::sleep(Duration::from_millis(100)).await;

    let (code, body) = http_get(server.admin_addr, "/metrics").await;
    assert_eq!(code, 200);
    // The count includes both test connections.
    let line = body
        .lines()
        .find(|l| l.starts_with("brain_connections_total "))
        .expect("brain_connections_total line missing");
    let value: u64 = line
        .split_whitespace()
        .last()
        .and_then(|v| v.parse().ok())
        .expect("parse counter");
    assert!(
        value >= 2,
        "expected ≥2 accepted connections, got {value}; body:\n{body}"
    );
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metrics_emits_worker_counters() {
    let server = start_admin_with_shards(1).await;
    let (code, body) = http_get(server.admin_addr, "/metrics").await;
    assert_eq!(code, 200);
    for worker in ["decay", "hnsw_maintenance"] {
        let needle = format!("brain_worker_cycles_total{{shard=\"0\",worker=\"{worker}\"}}");
        assert!(body.contains(&needle), "missing {needle}; body:\n{body}");
    }
    for worker in ["consolidation", "statement_embed"] {
        assert!(!body.contains(&format!("worker=\"{worker}\"")));
    }
    assert!(!body.contains("brain_statement_embed_"));
    assert!(!body.contains("brain_extractor_hype_"));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metrics_emits_worker_health_series() {
    // O7: panics_total / pending_work / cycle_duration_ms must be
    // rendered on /metrics, not just cycles/processed/errors/last_run.
    let server = start_admin_with_shards(1).await;
    let (code, body) = http_get(server.admin_addr, "/metrics").await;
    assert_eq!(code, 200);
    // HELP lines for the newly-rendered families.
    for help in [
        "# HELP brain_worker_panics_total",
        "# HELP brain_worker_pending_work",
        "# HELP brain_worker_cycle_duration_ms",
    ] {
        assert!(
            body.contains(help),
            "missing HELP line {help}; body:\n{body}"
        );
    }
    // Per-worker series for a well-known worker.
    for needle in [
        "brain_worker_panics_total{shard=\"0\",worker=\"decay\"}",
        "brain_worker_pending_work{shard=\"0\",worker=\"decay\"}",
        "brain_worker_cycle_duration_ms{shard=\"0\",worker=\"decay\"}",
    ] {
        assert!(body.contains(needle), "missing {needle}; body:\n{body}");
    }
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_list_reports_live_pending_work() {
    let server =
        start_admin_with_shard_config(1, ShardSpawnConfig::with_fixture_extractor_drain_disabled)
            .await;

    // A space memory is queued for extraction in its space generation; its
    // vector lives in the generation's memory frames, not the shard HNSW, so
    // the extractor is the worker whose backlog a space write grows.
    async fn depth(addr: SocketAddr) -> u64 {
        let (status, body) = http_get_authed(addr, "/v1/workers?shard=0").await;
        assert_eq!(status, 200);
        let response: serde_json::Value = serde_json::from_str(&body).unwrap();
        let workers = response["workers"].as_array().unwrap();
        workers
            .iter()
            .find(|worker| worker["name"].as_str() == Some("extractor"))
            .unwrap()["pending_work"]
            .as_u64()
            .unwrap()
    }

    assert_eq!(depth(server.admin_addr).await, 0);
    let shard = &server.handles[0];
    let caller = full_caller(brain_core::SpaceId::new(), "worker-depth-ns");
    create_space(shard, caller.clone()).await;
    encode_into(shard, caller.clone(), "Initial durable extraction work").await;
    assert_eq!(depth(server.admin_addr).await, 1);

    let ((), concurrent) = tokio::join!(
        encode_into(shard, caller, "Second durable extraction work"),
        depth(server.admin_addr),
    );
    assert!((1..=2).contains(&concurrent));
    assert_eq!(depth(server.admin_addr).await, 2);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_list_reports_paused_after_stop() {
    // O6: after POST /v1/workers/<w>/stop the LIST must report
    // paused=true for that worker.
    let server = start_admin_with_shards(1).await;

    let (code, body) = http_get_authed(server.admin_addr, "/v1/workers").await;
    assert_eq!(code, 200);
    assert!(
        body.contains("\"name\":\"decay\"") && body.contains("\"paused\":false"),
        "decay should start un-paused; body:\n{body}"
    );

    let (code, body) = http_post_authed(server.admin_addr, "/v1/workers/decay/stop").await;
    assert_eq!(code, 200, "stop should succeed; body:\n{body}");

    let (code, body) = http_get_authed(server.admin_addr, "/v1/workers").await;
    assert_eq!(code, 200);
    // The decay object must now carry paused=true. Parse it out to avoid
    // matching another worker's paused flag.
    let decay_obj = body
        .split("{\"shard\"")
        .find(|chunk| chunk.contains("\"name\":\"decay\""))
        .expect("decay object present");
    assert!(
        decay_obj.contains("\"paused\":true"),
        "decay must report paused=true after stop; obj:\n{decay_obj}"
    );
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn worker_control_rejects_c0_and_unknown() {
    // O4: a C0 always-on worker is rejected (403, C0 reason); an
    // unregistered name still 400s; a registered C2 worker is accepted.
    let server = start_admin_with_shards(1).await;

    // C0 worker → 403 with the C0 reason.
    let (code, body) = http_post_authed(server.admin_addr, "/v1/workers/extractor/stop").await;
    assert_eq!(code, 403, "extractor is C0; body:\n{body}");
    assert!(
        body.contains("C0 always-on"),
        "rejection must state the C0 reason; body:\n{body}"
    );

    for name in ["nonesuch", "schema_migration"] {
        let (code, body) =
            http_post_authed(server.admin_addr, &format!("/v1/workers/{name}/stop")).await;
        assert_eq!(code, 400, "{name}: {body}");
        assert!(body.contains("unknown worker"), "{name}: {body}");
    }

    // Registered C2 worker → 200.
    let (code, body) = http_post_authed(server.admin_addr, "/v1/workers/decay/stop").await;
    assert_eq!(code, 200, "decay is controllable C2; body:\n{body}");

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unknown_path_returns_404() {
    // An earlier hand-rolled admin server returned 400 for unknown
    // paths; brain-http's Router returns 404 (correct per RFC 9110
    // §15.5.5). External scrapers and admin clients are unaffected —
    // they don't hit unknown paths.
    let server = start_admin_only().await;
    let (code, _body) = http_get(server.admin_addr, "/unknown").await;
    assert_eq!(code, 404);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn errors_are_rfc9457_problems_with_required_headers() {
    let server = start_admin_with_shards(1).await;

    let not_found = http_raw(server.admin_addr, "GET", "/unknown").await;
    assert!(not_found.starts_with("http/1.1 404"), "{not_found}");
    assert!(
        not_found.contains("content-type: application/problem+json"),
        "{not_found}"
    );
    let (headers, body) = not_found.split_once("\r\n\r\n").expect("HTTP response");
    let request_id = headers
        .lines()
        .find_map(|line| line.strip_prefix("x-request-id: "))
        .expect("404 request ID");
    assert!(!request_id.is_empty());
    let problem: serde_json::Value = serde_json::from_str(body).expect("404 Problem");
    assert_eq!(problem["status"], 404);
    assert_eq!(problem["code"], "resource.not_found");
    assert_eq!(
        problem["type"],
        "https://errors.arc-labs.ai/resource/not-found"
    );
    assert_eq!(problem["instance"], "/unknown");
    assert_eq!(problem["trace_id"], request_id);

    // RFC 9110 §15.5.6: a 405 names the allowed methods.
    let wrong_method = http_raw(server.admin_addr, "POST", "/healthz").await;
    assert!(wrong_method.starts_with("http/1.1 405"), "{wrong_method}");
    assert!(wrong_method.contains("allow: get"), "{wrong_method}");

    // RFC 9110 §11.6.1: a 401 carries a challenge.
    let unauthorized = http_raw(server.admin_addr, "GET", "/v1/audit?by=time").await;
    assert!(unauthorized.starts_with("http/1.1 401"), "{unauthorized}");
    assert!(
        unauthorized.contains("www-authenticate: bearer"),
        "{unauthorized}"
    );
    assert!(
        unauthorized.contains("application/problem+json"),
        "{unauthorized}"
    );

    let (headers, body) = unauthorized.split_once("\r\n\r\n").expect("HTTP response");
    let request_id = headers
        .lines()
        .find_map(|line| line.strip_prefix("x-request-id: "))
        .expect("401 request ID");
    assert!(!request_id.is_empty());
    let problem: serde_json::Value = serde_json::from_str(body).expect("401 Problem");
    assert_eq!(problem["trace_id"], request_id);

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_live_config_get_returns_json_without_controller() {
    // (a) GET /v1/config works: returns the loaded config as JSON.
    let server = start_admin_only().await;
    let (code, body) = http_get_authed(server.admin_addr, "/v1/config").await;
    assert_eq!(code, 200, "GET /v1/config should 200; body:\n{body}");
    assert!(
        body.contains("\"monitoring\""),
        "expected monitoring section; body:\n{body}"
    );
    let config: serde_json::Value = serde_json::from_str(&body).expect("effective config JSON");
    assert_eq!(config["egress"]["allow_local_base_url"], false);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bounds_get_serves_every_resolved_sizing_value() {
    // Each of these bounds existed as a literal somewhere in the engine and
    // none of them was reported anywhere, which is why an in-flight bound that
    // left a thread idle, a batch width that forked across a build edge, a
    // per-shard request bound that was never assigned, and a clamp that could
    // only return its ceiling all survived. The endpoint is the fix.
    let server = start_admin_only().await;
    let (code, body) = http_get_authed(server.admin_addr, "/v1/bounds").await;
    assert_eq!(code, 200, "GET /v1/bounds should 200; body:\n{body}");
    for field in [
        "cores",
        "available_memory_bytes",
        "derivation_share_bytes",
        "derivation_budget_bytes",
        "shards",
        "cores_per_shard",
        "blocking_lanes_min",
        "blocking_lanes_ceiling",
        "text_writers_per_shard",
        "embed_passes_per_shard",
        "wal_flush_latency_us",
        "requests_per_shard",
        "max_requests_in_flight",
        "classifier_batch",
        "llm_fanout",
        "inflight_memories",
        "metadata_page_cache_bytes",
        "llm_page_cache_bytes",
        "text_writer_heap_bytes",
        "conn_worker_threads",
        "provider_worker_threads",
        "bridge_worker_threads",
        "runtime_threads_total",
        "blocking_threads_total",
    ] {
        assert!(
            body.contains(&format!("\"{field}\"")),
            "{field} is resolved but not served; body:\n{body}"
        );
    }
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn bounds_get_requires_the_operator_secret() {
    let server = start_admin_only().await;
    let (code, _body) = http_get(server.admin_addr, "/v1/bounds").await;
    assert_eq!(code, 401, "/v1/* is gated on the operator admin secret");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_live_config_reload_unavailable_without_path() {
    // The test harness constructs AdminState without a config file path
    // (Config::for_tests has no file behind it), so reload reports
    // unavailable rather than acting on a non-existent file.
    let server = start_admin_only().await;
    let (code, body) = http_post_authed(server.admin_addr, "/v1/config/reload").await;
    assert_eq!(code, 503, "reload w/o path should 503; body:\n{body}");
    assert!(
        body.contains("config file path"),
        "expected path detail; body:\n{body}"
    );
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_live_config_set_boot_fixed_key_returns_501() {
    // A boot-fixed key returns an honest 501 naming the key, not a no-op
    // success that pretends to apply a change nothing reads.
    let server = start_admin_only().await;
    let (code, body) = http_post_authed(
        server.admin_addr,
        "/v1/config?key=storage.shard_count&value=8",
    )
    .await;
    assert_eq!(code, 501, "boot-fixed set should 501; body:\n{body}");
    assert!(
        body.contains("storage.shard_count") && body.contains("restart"),
        "expected key + restart hint; body:\n{body}"
    );
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_live_config_set_missing_key_returns_400() {
    let server = start_admin_only().await;
    let (code, body) = http_post_authed(server.admin_addr, "/v1/config").await;
    assert_eq!(code, 400, "missing key should 400; body:\n{body}");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_live_config_set_level_missing_value_returns_400() {
    let server = start_admin_only().await;
    let (code, body) =
        http_post_authed(server.admin_addr, "/v1/config?key=monitoring.logging.level").await;
    assert_eq!(code, 400, "missing value should 400; body:\n{body}");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_live_config_set_level_unavailable_without_controller() {
    // The level key is runtime-settable, but the harness wires no logging
    // handle, so the endpoint reports the capability unavailable rather
    // than 200-ing a change it cannot apply.
    let server = start_admin_only().await;
    let (code, body) = http_post_authed(
        server.admin_addr,
        "/v1/config?key=monitoring.logging.level&value=debug",
    )
    .await;
    assert_eq!(code, 503, "set level w/o handle should 503; body:\n{body}");
    server.stop().await;
}

fn live_config_test_logging() -> brain_server::bootstrap::logging::LoggingHandle {
    use brain_server::bootstrap::logging::{init_pre_config, LoggingHandle};
    use std::sync::OnceLock;

    static LOGGING: OnceLock<LoggingHandle> = OnceLock::new();
    LOGGING.get_or_init(init_pre_config).clone()
}

#[test]
fn admin_live_config_recovers_after_blocking_pool_saturation() {
    use std::sync::mpsc;
    use tokio::sync::oneshot;
    use tokio::task::JoinHandle;
    use tokio::time::{sleep, timeout};

    const READ: &str = "/v1/config?key=workers.embedder_cache_eviction_interval_sec";

    async fn occupy_blocking_worker() -> (mpsc::Sender<()>, JoinHandle<()>) {
        let (occupied, pool_occupied) = oneshot::channel();
        let (release, wait_for_release) = mpsc::channel();
        let blocker = tokio::task::spawn_blocking(move || {
            occupied.send(()).expect("pool saturation observer");
            let _ = wait_for_release.recv_timeout(Duration::from_secs(10));
        });
        pool_occupied.await.expect("blocking worker occupied");
        (release, blocker)
    }

    async fn wait_for_edit_slot(live: &Arc<config::LiveConfig>, available: bool) {
        while live.try_edit().is_ok() != available {
            sleep(Duration::from_millis(5)).await;
        }
    }

    async fn read_eviction(addr: SocketAddr) -> u64 {
        let (status, body) = http_get_authed(addr, READ).await;
        assert_eq!(status, 200, "{body}");
        serde_json::from_str(&body).unwrap()
    }

    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(2)
        .max_blocking_threads(1)
        .enable_all()
        .build()
        .expect("runtime with one blocking worker");
    runtime.block_on(async {
        let mut boot = config::Config::for_tests();
        boot.workers.embedder_cache_eviction_interval_sec = Some(11);
        let live = Arc::new(
            config::LiveConfig::new("unused.toml".into(), &boot, live_config_test_logging())
                .unwrap(),
        );
        let server = start_admin_with_config(boot, Some(live.clone())).await;
        let addr = server.admin_addr;
        let (release, blocker) = occupy_blocking_worker().await;

        let (status, body) = timeout(
            Duration::from_secs(4),
            http_post_authed(addr, &format!("{READ}&value=19")),
        )
        .await
        .expect("queued edit returned within the start budget");
        assert_eq!(status, 503, "{body}");
        let problem: serde_json::Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            problem["detail"],
            "config edit worker did not become ready in time"
        );
        assert_eq!(read_eviction(addr).await, 11);

        drop(release);
        blocker.await.unwrap();
        timeout(Duration::from_secs(2), wait_for_edit_slot(&live, true))
            .await
            .expect("timed-out edit released its slot");
        assert_eq!(read_eviction(addr).await, 11);

        let (release, blocker) = occupy_blocking_worker().await;
        timeout(Duration::from_millis(800), async {
            let mut stream = open_authed_request(addr, "POST", &format!("{READ}&value=23")).await;
            wait_for_edit_slot(&live, false).await;
            stream.shutdown().await.expect("disconnect pending request");
            let mut byte = [0];
            assert_eq!(
                stream.read(&mut byte).await.unwrap(),
                0,
                "peer closed while queued"
            );
        })
        .await
        .expect("pending request disconnected before the start deadline");

        drop(release);
        blocker.await.unwrap();
        timeout(Duration::from_secs(2), wait_for_edit_slot(&live, true))
            .await
            .expect("disconnected edit released its slot");
        assert_eq!(read_eviction(addr).await, 11);

        let (status, body) = http_post_authed(addr, &format!("{READ}&value=29")).await;
        assert_eq!(status, 200, "{body}");
        assert_eq!(read_eviction(addr).await, 29);
        server.stop().await;
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_live_config_round_trips_effective_values_and_reload() {
    use serde_json::{json, Value};

    const LEVEL: &str = "monitoring.logging.level";
    const FORMAT: &str = "monitoring.logging.format";
    const EVICTION: &str = "workers.embedder_cache_eviction_interval_sec";
    const RELOAD: &str = "/v1/config/reload";

    fn file_config(ef_search: usize) -> String {
        format!(
            r#"
[server]
listen_addr = "127.0.0.1:0"
metrics_addr = "127.0.0.1:0"
admin_addr = "127.0.0.1:0"
[storage]
data_dir = "data"
shard_count = 1
[shard]
arena_capacity_bytes = "1MiB"
wal_segment_size_bytes = "1MiB"
[hnsw]
m = 16
ef_search = {ef_search}
ef_construction = 64
[embedder]
kind = "openai"
base_url = "https://api.openai.com/v1"
model = "text-embedding-3-small"
[monitoring.logging]
level = "info"
format = "compact"
[workers]
embedder_cache_eviction_interval_sec = 13
[admin]
token = "{ADMIN_TOKEN}"
"#
        )
    }

    async fn get_config(addr: SocketAddr, key: Option<&str>) -> Value {
        let path = key.map_or_else(
            || "/v1/config".to_owned(),
            |key| format!("/v1/config?key={key}"),
        );
        let (status, body) = http_get_authed(addr, &path).await;
        assert_eq!(status, 200, "{body}");
        serde_json::from_str(&body).unwrap()
    }

    async fn set_config(addr: SocketAddr, key: &str, value: &str) -> (u16, String) {
        http_post_authed(addr, &format!("/v1/config?key={key}&value={value}")).await
    }

    let data = TempDir::new().expect("config fixture directory");
    let file = data.path().join("fixture.toml");
    let original_file = file_config(64);
    std::fs::write(&file, &original_file).unwrap();
    let (boot, _) = config::Config::load_with_env(&file, &Default::default()).unwrap();

    let logging = live_config_test_logging();
    logging.reconfigure(&boot.monitoring.logging);
    let live = Arc::new(config::LiveConfig::new(file.clone(), &boot, logging).unwrap());
    let server = start_admin_with_config(boot.clone(), Some(live.clone())).await;
    let addr = server.admin_addr;
    let original = get_config(addr, None).await;
    assert_eq!(
        get_config(addr, Some("admin.token")).await,
        "***redacted***"
    );

    let permit = live.try_edit().unwrap();
    assert_eq!(set_config(addr, LEVEL, "warn").await.0, 409);
    assert_eq!(http_post_authed(addr, RELOAD).await.0, 409);
    assert_eq!(get_config(addr, Some(LEVEL)).await, "info");
    drop(permit);

    for (key, query_value, expected) in [
        (LEVEL, "debug", json!("debug")),
        (FORMAT, "json", json!("json")),
        (EVICTION, "23", json!(23)),
    ] {
        let (status, body) = set_config(addr, key, query_value).await;
        assert_eq!(status, 200, "{body}");
        let result: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(result["status"], "applied");
        assert_eq!(result["key"], key);
        assert_eq!(get_config(addr, Some(key)).await, expected);
    }
    let updated = get_config(addr, None).await;
    assert_eq!(updated["monitoring"]["logging"]["format"], "json");
    assert_eq!(
        updated["workers"]["embedder_cache_eviction_interval_sec"],
        23
    );

    for (key, value) in [
        (LEVEL, "fixture=invalid-level-marker"),
        (FORMAT, "invalid-format-marker"),
        (EVICTION, "0"),
        (EVICTION, "-1"),
    ] {
        let (status, body) = set_config(addr, key, value).await;
        assert_eq!(status, 400, "{body}");
        let problem: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(problem["detail"], format!("invalid value for {key}"));
    }
    assert_eq!(set_config(addr, "hnsw.ef_search", "80").await.0, 501);
    std::fs::write(&file, "monitoring = \"invalid-file-marker\"").unwrap();
    let (status, body) = http_post_authed(addr, RELOAD).await;
    assert_eq!(status, 400, "{body}");
    assert!(!body.contains("invalid-file-marker"), "{body}");
    assert_eq!(get_config(addr, None).await, updated);

    std::fs::write(&file, file_config(boot.hnsw.ef_search + 1)).unwrap();
    let (status, body) = http_post_authed(addr, RELOAD).await;
    assert_eq!(status, 200, "{body}");
    let report: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(report["status"], "reloaded");
    assert_eq!(report["reloaded"], json!([FORMAT, LEVEL, EVICTION]));
    assert_eq!(report["requires_restart"], json!(["hnsw.ef_search"]));
    assert_eq!(get_config(addr, None).await, original);

    std::fs::write(&file, original_file).unwrap();
    let (status, body) = http_post_authed(addr, RELOAD).await;
    assert_eq!(status, 200, "{body}");
    let report: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(report["status"], "unchanged");
    assert_eq!(report["reloaded"], json!([]));
    assert_eq!(report["requires_restart"], json!([]));
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rebuild_index_each_target_returns_201() {
    let server = start_admin_with_shards(1).await;
    for target in ["memory_hnsw", "entity_hnsw", "all"] {
        let path = format!("/v1/rebuild?index={target}");
        let (code, body) = http_post_authed(server.admin_addr, &path).await;
        assert_eq!(code, 201, "rebuild {target} should 201; body:\n{body}");
        assert!(
            body.contains("\"entries\""),
            "target {target} body:\n{body}"
        );
    }
    for target in ["hype_hnsw", "statement_question_hnsw"] {
        let (status, body) =
            http_post_authed(server.admin_addr, &format!("/v1/rebuild?index={target}")).await;
        assert_eq!(status, 400, "retired target {target}: {body}");
    }
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rebuild_index_tantivy_targets_rebuild_live() {
    // A live Tantivy rebuild returns an entries report.
    let server = start_admin_with_shards(1).await;
    for target in ["tantivy_memory", "tantivy_statement"] {
        let path = format!("/v1/rebuild?index={target}");
        let (code, body) = http_post_authed(server.admin_addr, &path).await;
        assert_eq!(code, 201, "tantivy target {target} must 201; body:\n{body}");
        assert!(
            body.contains("\"entries\""),
            "target {target} body:\n{body}"
        );
    }
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rebuild_index_unknown_returns_400() {
    let server = start_admin_with_shards(1).await;
    let (code, body) = http_post_authed(server.admin_addr, "/v1/rebuild?index=bogus").await;
    assert_eq!(code, 400, "unknown index must 400; body:\n{body}");
    assert!(body.contains("unknown index"), "body:\n{body}");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn rebuild_index_missing_param_returns_400() {
    let server = start_admin_with_shards(1).await;
    let (code, body) = http_post_authed(server.admin_addr, "/v1/rebuild").await;
    assert_eq!(code, 400, "missing ?index= must 400; body:\n{body}");
    server.stop().await;
}

// ---------------------------------------------------------------------------
// /v1/audit — historical audit-log query + export
// ---------------------------------------------------------------------------

/// What the audit-seeding bringup planted, so tests can address it.
struct AuditSeed {
    /// Hex of the memory all extraction rows are attributed to.
    memory_hex: String,
    /// The extractor id all extraction rows are attributed to.
    extractor_id: u32,
    /// Number of extraction rows seeded.
    extraction_count: usize,
}

/// Seed `count` extraction-audit rows (+ two resolution rows) into the store
/// of the namespace that owns them, then bring up a 1-shard deployment over
/// that data dir so the admin `/v1/audit` route reads them back. Audit ids are
/// `[1;16]..[count;16]` so index order is deterministic for pagination.
///
/// The rows go in `ns/<id>/metadata.redb`, not the shard root's, because an
/// audit row is written in the transaction that extracted the memory it
/// describes and that transaction runs in the memory's own namespace store.
/// Seeding the shard store would test a path production never writes.
async fn start_admin_with_seeded_audit(count: usize) -> (Bringup, AuditSeed) {
    use brain_metadata::tables::audit::{
        output_kind, resolution_outcome, ExtractionAudit, OutputRef, ResolutionAudit,
        ENTITY_RESOLUTION_AUDIT_TABLE, EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE,
        EXTRACTOR_AUDIT_BY_MEMORY_TABLE, EXTRACTOR_AUDIT_BY_TIME_TABLE, EXTRACTOR_AUDIT_TABLE,
    };

    let data_dir = TempDir::new().expect("tmp");
    let shard0 = data_dir.path().join("0");
    std::fs::create_dir_all(&shard0).expect("mkdir shard0");
    // Every seeded row belongs to one tenant, interned in shard 0's registry
    // so its store opens keyed and its sealed resolution candidates read back.
    let namespace = intern_tenant(&shard0, AUDIT_TENANT);
    let mut mbytes = [0xAA; 16];
    mbytes[..4].copy_from_slice(&namespace.raw().to_be_bytes());
    let memory = brain_core::MemoryId::from_be_bytes(mbytes);
    let extractor_id = 7u32;
    // Timestamps must be recent — the audit retention sweeper runs at
    // shard spawn and deletes rows older than the retention window.
    let now_nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;

    {
        let db = brain_metadata::MetadataDb::open(namespace_store_path(&shard0, mbytes))
            .expect("open md");
        let wtxn = db.write_txn().expect("wtxn");
        {
            let mut primary = wtxn.open_table(EXTRACTOR_AUDIT_TABLE).unwrap();
            let mut by_mem = wtxn.open_table(EXTRACTOR_AUDIT_BY_MEMORY_TABLE).unwrap();
            let mut by_ext = wtxn.open_table(EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE).unwrap();
            let mut by_time = wtxn.open_table(EXTRACTOR_AUDIT_BY_TIME_TABLE).unwrap();
            for i in 0..count {
                let audit_id = brain_core::AuditId::from_bytes([(i as u8) + 1; 16]);
                let started = now_nanos + i as u64;
                let row = ExtractionAudit::success(
                    audit_id,
                    memory,
                    extractor_id,
                    3,
                    started,
                    started + 5,
                    vec![OutputRef {
                        kind: output_kind::ENTITY,
                        id: [9u8; 16],
                    }],
                    [0x42u8; 32],
                );
                let aid = row.audit_id_bytes;
                primary.insert(&aid, &row).unwrap();
                by_mem.insert(&(row.memory_id_bytes, aid), &()).unwrap();
                by_ext.insert(&(extractor_id, aid), &()).unwrap();
                by_time.insert(&(started, aid), &()).unwrap();
            }

            // Two resolution rows in two different spaces, the earlier one
            // carrying the higher audit id. The audit is keyed by owning
            // scope, so a scan reaches them in an order that disagrees with
            // their creation order — which is the order a page is returned
            // in. Seeding the disagreement keeps paging honest about rows in
            // a scope the scan has not reached yet.
            let mut res = wtxn.open_table(ENTITY_RESOLUTION_AUDIT_TABLE).unwrap();
            for (i, space, audit_byte) in [(0u8, [0x11u8; 16], 0xB9u8), (1u8, [0x22u8; 16], 0xB0u8)]
            {
                let mut row = ResolutionAudit::new(
                    brain_core::AuditId::from_bytes([audit_byte; 16]),
                    1,
                    resolution_outcome::TIER_1_EXACT,
                    0.9,
                    now_nanos + 1_000 + i as u64,
                );
                // Sealed under the fixture subject, whose key the shard's
                // fixture key source also holds — so the admin read below
                // proves the shard opens a sealed surface with the row's own
                // scope.
                row.seal_candidate(
                    &brain_metadata::tables::entity_mention::fixture_entity_keys(),
                    brain_metadata::RowScope::from_bytes(
                        brain_core::NamespaceId::SYSTEM.raw(),
                        space,
                    ),
                    brain_metadata::tables::entity_mention::FIXTURE_SUBJECT,
                    &format!("cand{i}"),
                )
                .unwrap();
                res.insert(
                    &(
                        brain_core::NamespaceId::SYSTEM.raw(),
                        space,
                        row.audit_id_bytes,
                    ),
                    &row,
                )
                .unwrap();
            }
        }
        wtxn.commit().unwrap();
    }

    // Bring up a single shard over the seeded data dir.
    let cfg = ShardSpawnConfig::new(data_dir.path(), stub_dispatcher()).with_fixture_key_sources();
    let (handle, joiner) = spawn_shard(0, cfg).expect("spawn shard");
    let handles = vec![handle];
    let shards: Arc<Vec<ShardHandle>> = Arc::new(handles.clone());

    let request_metrics = Arc::new(metrics::request::RequestMetrics::new());
    let auth_store = {
        let tmp = tempfile::TempDir::new().expect("tmpdir");
        let p = tmp.path().join("api_keys.redb");
        let store = Arc::new(crate::auth::AuthStore::open(&p).expect("open auth store"));
        std::mem::forget(tmp);
        store
    };
    let connections = Arc::new(ConnectionMetrics::default());
    let (trigger, signal) = ShutdownSignal::channel();

    let state = Arc::new(AdminState::new(
        shards,
        connections,
        Arc::new(config::Config::for_tests()),
        request_metrics,
        auth_store,
        None,
    ));
    let admin = AdminServer::new("127.0.0.1:0".parse().unwrap(), state, signal);
    let bound_admin = admin.bind().await.expect("bind admin");
    let admin_addr = bound_admin.local_addr();
    let admin_handle = tokio::spawn(async move { bound_admin.serve().await });

    let bringup = Bringup {
        admin_addr,
        conn_addr: None,
        trigger,
        admin_handle,
        listener_handle: None,
        handles,
        joiners: vec![Some(joiner)],
        _data_dir: Some(data_dir),
    };
    (
        bringup,
        AuditSeed {
            memory_hex: hex16(&mbytes),
            extractor_id,
            extraction_count: count,
        },
    )
}

/// Lowercase hex of a 16-byte id (mirrors the handler's encoding).
fn hex16(bytes: &[u8; 16]) -> String {
    let mut s = String::with_capacity(32);
    for &b in bytes {
        s.push_str(&format!("{b:02x}"));
    }
    s
}

/// Number of rows in the parsed audit JSON envelope.
fn rows_len(body: &str) -> usize {
    let v: serde_json::Value = serde_json::from_str(body).expect("valid json");
    v["rows"].as_array().map(|a| a.len()).unwrap_or(0)
}

/// The `next_cursor` string (or `None` when null).
fn next_cursor(body: &str) -> Option<String> {
    let v: serde_json::Value = serde_json::from_str(body).expect("valid json");
    v["next_cursor"].as_str().map(str::to_owned)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_by_memory_returns_rows() {
    let (server, seed) = start_admin_with_seeded_audit(3).await;
    let (code, body) = http_get_authed(
        server.admin_addr,
        &format!("/v1/audit?by=memory&memory={}", seed.memory_hex),
    )
    .await;
    assert_eq!(code, 200, "body:\n{body}");
    assert_eq!(rows_len(&body), seed.extraction_count, "body:\n{body}");
    assert!(body.contains("\"kind\":\"extraction\""), "body:\n{body}");
    assert!(next_cursor(&body).is_none(), "single page → null cursor");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_by_extractor_and_time_work() {
    let (server, seed) = start_admin_with_seeded_audit(3).await;
    let (code, body) = http_get_authed(
        server.admin_addr,
        &format!("/v1/audit?by=extractor&extractor={}", seed.extractor_id),
    )
    .await;
    assert_eq!(code, 200, "body:\n{body}");
    assert_eq!(rows_len(&body), 3, "by=extractor body:\n{body}");

    let (code, body) = http_get_authed(server.admin_addr, "/v1/audit?by=time&since=0").await;
    assert_eq!(code, 200, "body:\n{body}");
    assert_eq!(rows_len(&body), 3, "by=time body:\n{body}");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_pagination_advances_and_terminates() {
    let (server, seed) = start_admin_with_seeded_audit(5).await;

    // Page 1: limit 2 → 2 rows + a cursor.
    let (code, body) = http_get_authed(
        server.admin_addr,
        &format!("/v1/audit?by=memory&memory={}&limit=2", seed.memory_hex),
    )
    .await;
    assert_eq!(code, 200, "body:\n{body}");
    assert_eq!(rows_len(&body), 2, "page1 body:\n{body}");
    let c1 = next_cursor(&body).expect("page1 cursor");

    // Page 2: resume → 2 more rows + a cursor.
    let (code, body) = http_get_authed(
        server.admin_addr,
        &format!(
            "/v1/audit?by=memory&memory={}&limit=2&cursor={c1}",
            seed.memory_hex
        ),
    )
    .await;
    assert_eq!(code, 200, "body:\n{body}");
    assert_eq!(rows_len(&body), 2, "page2 body:\n{body}");
    let c2 = next_cursor(&body).expect("page2 cursor");
    assert_ne!(c1, c2, "cursor must advance");

    // Page 3: final row, no cursor.
    let (code, body) = http_get_authed(
        server.admin_addr,
        &format!(
            "/v1/audit?by=memory&memory={}&limit=2&cursor={c2}",
            seed.memory_hex
        ),
    )
    .await;
    assert_eq!(code, 200, "body:\n{body}");
    assert_eq!(rows_len(&body), 1, "page3 body:\n{body}");
    assert!(next_cursor(&body).is_none(), "final page → null cursor");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_unknown_by_returns_400() {
    let (server, _seed) = start_admin_with_seeded_audit(1).await;
    let (code, body) = http_get_authed(server.admin_addr, "/v1/audit?by=bogus").await;
    assert_eq!(code, 400, "body:\n{body}");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_empty_result_is_200_not_500() {
    let (server, _seed) = start_admin_with_seeded_audit(3).await;
    // A memory with no audit rows → empty array, 200.
    let empty = hex16(&[0x11; 16]);
    let (code, body) = http_get_authed(
        server.admin_addr,
        &format!("/v1/audit?by=memory&memory={empty}"),
    )
    .await;
    assert_eq!(code, 200, "empty result must 200; body:\n{body}");
    assert_eq!(rows_len(&body), 0, "body:\n{body}");
    assert!(next_cursor(&body).is_none());
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_by_resolution_returns_rows() {
    let (server, _seed) = start_admin_with_seeded_audit(1).await;
    let (code, body) = http_get_authed(server.admin_addr, "/v1/audit?by=resolution").await;
    assert_eq!(code, 200, "body:\n{body}");
    assert!(body.contains("\"kind\":\"resolution\""), "body:\n{body}");
    assert_eq!(rows_len(&body), 2, "body:\n{body}");
    server.stop().await;
}

/// Paging the resolution audit returns every row in the window exactly
/// once, including rows owned by a space the scan reaches after the one the
/// cursor came from.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_by_resolution_pagination_returns_every_row() {
    let (server, _seed) = start_admin_with_seeded_audit(1).await;

    let (code, body) = http_get_authed(server.admin_addr, "/v1/audit?by=resolution&limit=1").await;
    assert_eq!(code, 200, "page1 body:\n{body}");
    assert_eq!(rows_len(&body), 1, "page1 body:\n{body}");
    let first = body.clone();
    let cursor = next_cursor(&body).expect("page1 cursor");

    let (code, body) = http_get_authed(
        server.admin_addr,
        &format!("/v1/audit?by=resolution&limit=1&cursor={cursor}"),
    )
    .await;
    assert_eq!(code, 200, "page2 body:\n{body}");
    assert_eq!(
        rows_len(&body),
        1,
        "the second space's row must be returned, not skipped:\n{body}"
    );
    assert!(
        next_cursor(&body).is_none(),
        "final page → null cursor:\n{body}"
    );

    // Both seeded surface forms came back, each on exactly one page.
    for cand in ["cand0", "cand1"] {
        assert_ne!(
            first.contains(cand),
            body.contains(cand),
            "{cand} must appear on exactly one of the two pages"
        );
    }
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_export_returns_all_rows_single_array() {
    let (server, seed) = start_admin_with_seeded_audit(4).await;
    let (code, body) = http_get_authed(
        server.admin_addr,
        &format!("/v1/audit/export?by=memory&memory={}", seed.memory_hex),
    )
    .await;
    assert_eq!(code, 200, "body:\n{body}");
    assert_eq!(rows_len(&body), 4, "export body:\n{body}");
    assert!(next_cursor(&body).is_none(), "export not truncated → null");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn audit_query_requires_admin_auth() {
    let server = start_admin_with_shards(1).await;
    // No Authorization header → the /v1 gate rejects.
    let (code, _body) = http_get(server.admin_addr, "/v1/audit?by=time").await;
    assert_eq!(code, 401, "unauthed /v1/audit must be rejected");
    server.stop().await;
}

// ---------------------------------------------------------------------------
// /v1/audit — deployment-wide (cross-shard merged) view
// ---------------------------------------------------------------------------

/// What a multi-shard audit seeding planted.
struct MultiSeed {
    extractor_id: u32,
    /// Total extraction rows across all shards.
    total: usize,
    /// Memory ids for rows seeded on each shard; deployment-wide `by=memory`
    /// returns the rows, and `?shard=N` narrows the search.
    memory_hex: Vec<String>,
}

/// The tenant every seeded audit row belongs to.
///
/// One name on every shard: an audit row is written in its memory's own
/// namespace store, and a deployment-wide query merges that one tenant's rows
/// from each shard its memories live on.
const AUDIT_TENANT: &str = "audit-tenant";

/// Intern `tenant` in `shard_dir`'s own registry and return the id that shard
/// allocated it, with the namespace's directories created.
///
/// Key material is addressed by the tenant's name, which a shard resolves from
/// this registry. A namespace with no registry row opens keyless: it refuses
/// every write and its sealed rows read back blank.
fn intern_tenant(shard_dir: &std::path::Path, tenant: &str) -> brain_core::NamespaceId {
    let id = {
        let shard = brain_metadata::MetadataDb::open(
            brain_storage::ShardPaths::at(shard_dir).metadata_db(),
        )
        .expect("open shard store");
        let wtxn = shard.write_txn().expect("registry txn");
        let id = brain_metadata::namespace::namespace_intern_or_get(&wtxn, tenant, 1)
            .expect("intern tenant");
        wtxn.commit().expect("registry commit");
        id
    };
    let paths =
        brain_storage::NamespaceCatalog::reconcile(shard_dir, &[(id.raw(), tenant.to_owned())])
            .expect("catalog")
            .resolve(id)
            .expect("namespace address");
    brain_storage::ensure_namespace_dirs_at(&paths).expect("namespace dirs");
    id
}

/// The store that owns `memory`'s rows, with its directory created.
///
/// A memory id carries its namespace in the leading four bytes, and every row
/// about that memory — audit rows included — lives in that namespace's store.
fn namespace_store_path(shard_dir: &std::path::Path, memory: [u8; 16]) -> std::path::PathBuf {
    let raw = u32::from_be_bytes([memory[0], memory[1], memory[2], memory[3]]);
    let namespace = brain_core::NamespaceId::from(raw);
    let shard = Arc::new(
        brain_metadata::MetadataDb::open(brain_storage::ShardPaths::at(shard_dir).metadata_db())
            .expect("open shard metadata"),
    );
    let stores = brain_planner::executor::context::NamespaceStores::try_new(shard, shard_dir)
        .expect("reconcile shard catalog");
    let paths = stores
        .catalog()
        .lookup(namespace)
        .expect("namespace address");
    brain_storage::ensure_namespace_dirs_at(&paths).expect("create namespace directories");
    paths.metadata_db()
}

/// The memory id attributed to rows seeded on shard `s`, owned by `namespace`.
///
/// The leading four bytes are the owning namespace, so a row about this memory
/// is reachable only from that namespace's store. The shard index sits below
/// them, which is what makes one tenant's memory on one shard addressable on
/// its own.
fn shard_memory_bytes(namespace: brain_core::NamespaceId, s: usize) -> [u8; 16] {
    let mut b = [0xCD; 16];
    b[..4].copy_from_slice(&namespace.raw().to_be_bytes());
    b[4] = (s >> 8) as u8;
    b[5] = s as u8;
    b
}

/// Seed `total` extraction rows round-robin across `n_shards` shards, plus
/// one resolution row per shard, then bring up an `n_shards` deployment.
/// Row `r` lands on shard `r % n_shards` with `audit_id = BE(r + 1)` and
/// `started_at = base + r`, so the global by-time and by-audit_id orders
/// both equal `r` order — deterministic for merge assertions.
async fn start_admin_with_multishard_audit(n_shards: usize, total: usize) -> (Bringup, MultiSeed) {
    use brain_metadata::tables::audit::{
        output_kind, resolution_outcome, ExtractionAudit, OutputRef, ResolutionAudit,
        ENTITY_RESOLUTION_AUDIT_TABLE, EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE,
        EXTRACTOR_AUDIT_BY_MEMORY_TABLE, EXTRACTOR_AUDIT_BY_TIME_TABLE, EXTRACTOR_AUDIT_TABLE,
    };

    let data_dir = TempDir::new().expect("tmp");
    let extractor_id = 7u32;
    let base = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as u64;

    let mut namespaces = Vec::with_capacity(n_shards);
    for s in 0..n_shards {
        let shard_dir = data_dir.path().join(s.to_string());
        std::fs::create_dir_all(&shard_dir).expect("mkdir shard");
        // One tenant, interned in every shard's own registry: a deployment-wide
        // query merges this tenant's rows from each shard, and each shard's
        // store needs its own registry row to open keyed.
        let namespace = intern_tenant(&shard_dir, AUDIT_TENANT);
        namespaces.push(namespace);
        let mem_bytes = shard_memory_bytes(namespace, s);
        let memory = brain_core::MemoryId::from_be_bytes(mem_bytes);

        let db = brain_metadata::MetadataDb::open(namespace_store_path(&shard_dir, mem_bytes))
            .expect("open md");
        let wtxn = db.write_txn().expect("wtxn");
        {
            let mut primary = wtxn.open_table(EXTRACTOR_AUDIT_TABLE).unwrap();
            let mut by_mem = wtxn.open_table(EXTRACTOR_AUDIT_BY_MEMORY_TABLE).unwrap();
            let mut by_ext = wtxn.open_table(EXTRACTOR_AUDIT_BY_EXTRACTOR_TABLE).unwrap();
            let mut by_time = wtxn.open_table(EXTRACTOR_AUDIT_BY_TIME_TABLE).unwrap();
            for r in (0..total).filter(|r| r % n_shards == s) {
                let audit_id = brain_core::AuditId::from_bytes((r as u128 + 1).to_be_bytes());
                let started = base + r as u64;
                let row = ExtractionAudit::success(
                    audit_id,
                    memory,
                    extractor_id,
                    3,
                    started,
                    started + 5,
                    vec![OutputRef {
                        kind: output_kind::ENTITY,
                        id: [9u8; 16],
                    }],
                    [0x42u8; 32],
                );
                let aid = row.audit_id_bytes;
                primary.insert(&aid, &row).unwrap();
                by_mem.insert(&(row.memory_id_bytes, aid), &()).unwrap();
                by_ext.insert(&(extractor_id, aid), &()).unwrap();
                by_time.insert(&(started, aid), &()).unwrap();
            }
            // One resolution row per shard so by=resolution merges too.
            let mut res = wtxn.open_table(ENTITY_RESOLUTION_AUDIT_TABLE).unwrap();
            let audit_id = brain_core::AuditId::from_bytes([0xB0 + s as u8; 16]);
            let row = ResolutionAudit::new(
                audit_id,
                1,
                resolution_outcome::TIER_1_EXACT,
                0.9,
                base + 1_000 + s as u64,
            );
            res.insert(
                &(
                    brain_core::NamespaceId::SYSTEM.raw(),
                    [0u8; 16],
                    row.audit_id_bytes,
                ),
                &row,
            )
            .unwrap();
        }
        wtxn.commit().unwrap();
    }

    let mut handles = Vec::with_capacity(n_shards);
    let mut joiners = Vec::with_capacity(n_shards);
    for s in 0..n_shards {
        let cfg =
            ShardSpawnConfig::new(data_dir.path(), stub_dispatcher()).with_fixture_key_sources();
        let (h, j) = spawn_shard(s as u16, cfg).expect("spawn shard");
        handles.push(h);
        joiners.push(Some(j));
    }
    let shards: Arc<Vec<ShardHandle>> = Arc::new(handles.clone());

    let auth_store = {
        let tmp = tempfile::TempDir::new().expect("tmpdir");
        let p = tmp.path().join("api_keys.redb");
        let store = Arc::new(crate::auth::AuthStore::open(&p).expect("open auth store"));
        std::mem::forget(tmp);
        store
    };
    let (trigger, signal) = ShutdownSignal::channel();
    let state = Arc::new(AdminState::new(
        shards,
        Arc::new(ConnectionMetrics::default()),
        Arc::new(config::Config::for_tests()),
        Arc::new(metrics::request::RequestMetrics::new()),
        auth_store,
        None,
    ));
    let admin = AdminServer::new("127.0.0.1:0".parse().unwrap(), state, signal);
    let bound_admin = admin.bind().await.expect("bind admin");
    let admin_addr = bound_admin.local_addr();
    let admin_handle = tokio::spawn(async move { bound_admin.serve().await });

    let bringup = Bringup {
        admin_addr,
        conn_addr: None,
        trigger,
        admin_handle,
        listener_handle: None,
        handles,
        joiners,
        _data_dir: Some(data_dir),
    };
    let memory_hex = (0..n_shards)
        .map(|s| hex16(&shard_memory_bytes(namespaces[s], s)))
        .collect();
    (
        bringup,
        MultiSeed {
            extractor_id,
            total,
            memory_hex,
        },
    )
}

/// The `started_at_unix_nanos` of each row, in order.
fn started_ats(body: &str) -> Vec<u64> {
    let v: serde_json::Value = serde_json::from_str(body).expect("valid json");
    v["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["started_at_unix_nanos"].as_u64().unwrap())
        .collect()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_by_time_merges_all_shards_in_global_order() {
    let (server, seed) = start_admin_with_multishard_audit(3, 9).await;
    let (code, body) = http_get_authed(server.admin_addr, "/v1/audit?by=time&limit=1000").await;
    assert_eq!(code, 200, "body:\n{body}");
    assert_eq!(
        rows_len(&body),
        seed.total,
        "all shards' rows; body:\n{body}"
    );
    // Global time order: strictly ascending started_at across shards.
    let ts = started_ats(&body);
    assert!(
        ts.windows(2).all(|w| w[0] < w[1]),
        "rows not in global time order: {ts:?}"
    );
    assert!(next_cursor(&body).is_none(), "single page → null cursor");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_deployment_wide_pagination_advances_and_terminates() {
    let (server, seed) = start_admin_with_multishard_audit(2, 6).await;

    let mut seen = Vec::new();
    let mut cursor: Option<String> = None;
    let mut pages = 0;
    loop {
        let path = match &cursor {
            Some(c) => format!("/v1/audit?by=time&limit=2&cursor={c}"),
            None => "/v1/audit?by=time&limit=2".to_string(),
        };
        let (code, body) = http_get_authed(server.admin_addr, &path).await;
        assert_eq!(code, 200, "body:\n{body}");
        seen.extend(started_ats(&body));
        pages += 1;
        assert!(pages <= 10, "pagination failed to terminate");
        match next_cursor(&body) {
            Some(c) => cursor = Some(c),
            None => break,
        }
    }
    assert_eq!(seen.len(), seed.total, "every row surfaced exactly once");
    assert!(
        seen.windows(2).all(|w| w[0] < w[1]),
        "cross-page global order broken: {seen:?}"
    );
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_by_extractor_merges_all_shards() {
    let (server, seed) = start_admin_with_multishard_audit(3, 7).await;
    let (code, body) = http_get_authed(
        server.admin_addr,
        &format!(
            "/v1/audit?by=extractor&extractor={}&limit=1000",
            seed.extractor_id
        ),
    )
    .await;
    assert_eq!(code, 200, "body:\n{body}");
    assert_eq!(rows_len(&body), seed.total, "body:\n{body}");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_by_resolution_merges_all_shards() {
    let (server, _seed) = start_admin_with_multishard_audit(3, 3).await;
    let (code, body) = http_get_authed(server.admin_addr, "/v1/audit?by=resolution").await;
    assert_eq!(code, 200, "body:\n{body}");
    assert!(body.contains("\"kind\":\"resolution\""), "body:\n{body}");
    // One resolution row per shard.
    assert_eq!(rows_len(&body), 3, "body:\n{body}");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_by_memory_hits_owning_shard() {
    let (server, seed) = start_admin_with_multishard_audit(3, 9).await;
    // Shard 1's rows: r ∈ {1,4,7} → 3 rows attributed to shard-1's memory.
    let (code, body) = http_get_authed(
        server.admin_addr,
        &format!("/v1/audit?by=memory&memory={}", seed.memory_hex[1]),
    )
    .await;
    assert_eq!(code, 200, "body:\n{body}");
    assert_eq!(rows_len(&body), 3, "shard-1 memory rows; body:\n{body}");
    assert!(next_cursor(&body).is_none());
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_explicit_shard_slices_one_shard() {
    let (server, _seed) = start_admin_with_multishard_audit(3, 9).await;
    // ?shard=0 → only shard 0's rows: r ∈ {0,3,6} = 3 rows.
    let (code, body) =
        http_get_authed(server.admin_addr, "/v1/audit?by=time&shard=0&limit=1000").await;
    assert_eq!(code, 200, "body:\n{body}");
    assert_eq!(rows_len(&body), 3, "single-shard slice; body:\n{body}");
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_export_is_deployment_wide() {
    let (server, seed) = start_admin_with_multishard_audit(3, 9).await;
    let (code, body) = http_get_authed(server.admin_addr, "/v1/audit/export?by=time").await;
    assert_eq!(code, 200, "body:\n{body}");
    assert_eq!(
        rows_len(&body),
        seed.total,
        "export spans all shards; body:\n{body}"
    );
    assert!(next_cursor(&body).is_none(), "not truncated → null");
    let ts = started_ats(&body);
    assert!(
        ts.windows(2).all(|w| w[0] < w[1]),
        "export not in global order: {ts:?}"
    );
    let (code, page) = http_get_authed(server.admin_addr, "/v1/audit?by=time&limit=2").await;
    assert_eq!(code, 200, "{page}");
    assert_eq!(started_ats(&page), ts[..2]);
    let cursor = next_cursor(&page).expect("compound continuation");
    let (code, resumed) = http_get_authed(
        server.admin_addr,
        &format!("/v1/audit/export?by=time&cursor={cursor}"),
    )
    .await;
    assert_eq!(code, 200, "{resumed}");
    assert_eq!(started_ats(&resumed), ts[2..]);
    assert!(next_cursor(&resumed).is_none());
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn audit_query_and_export_refuse_foreign_and_truncated_cursors() {
    let (server, _seed) = start_admin_with_multishard_audit(3, 6).await;
    let foreign = base64_url(b"AUDC\x00\x02\x02\x02");
    let truncated = base64_url(b"AUDC\x00\x03\x02\x02");
    for route in ["/v1/audit", "/v1/audit/export"] {
        for (cursor, reason) in [
            (&foreign, "shard count mismatch"),
            (&truncated, "truncated body"),
        ] {
            let (code, body) = http_get_authed(
                server.admin_addr,
                &format!("{route}?by=time&cursor={cursor}"),
            )
            .await;
            assert_eq!(code, 400, "{route}: {body}");
            assert!(body.contains(reason), "{route}: {body}");
        }
    }
    server.stop().await;
}

/// Minimal base64url-no-pad encoder for the malformed-cursor test.
fn base64_url(bytes: &[u8]) -> String {
    use base64::engine::general_purpose::URL_SAFE_NO_PAD;
    use base64::Engine as _;
    URL_SAFE_NO_PAD.encode(bytes)
}

/// A FULL-permission operator caller scoped to `(namespace, space)`.
fn full_caller(space: brain_core::SpaceId, namespace: &str) -> RequestCaller {
    RequestCaller::from_scope(
        space,
        [0u8; 16],
        [0u8; 16],
        namespace.to_owned(),
        perm_bits::FULL,
    )
}

/// Drive one fully-decoded op through a shard's dispatch, asserting a
/// single-frame response.
async fn dispatch_single(
    shard: &ShardHandle,
    caller: RequestCaller,
    req: WireRequestBody,
) -> WireResponseBody {
    match shard
        .dispatch_op(req, caller, tracing::Span::none())
        .await
        .expect("dispatch")
    {
        DispatchOutcome::Single(b) => b,
        DispatchOutcome::Stream(_) => panic!("unexpected streaming response"),
    }
}

/// Create `(namespace, space)` via in-process dispatch; every memory write
/// needs its space.
async fn create_space(shard: &ShardHandle, caller: RequestCaller) {
    let req = WireRequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    });
    match dispatch_single(shard, caller, req).await {
        WireResponseBody::SpaceCreate(created) => assert!(created.created),
        other => panic!("expected SpaceCreate response, got {other:?}"),
    }
}

/// Encode one memory into `(namespace, space)` via in-process dispatch.
async fn encode_into(shard: &ShardHandle, caller: RequestCaller, text: &str) {
    let req = WireRequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 1,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    });
    match dispatch_single(shard, caller, req).await {
        WireResponseBody::Encode(_) => {}
        other => panic!("expected Encode response, got {other:?}"),
    }
}

fn record_debug_snapshot_error(history: Arc<RecentErrors>, shard_id: u64) {
    use tracing::callsite::{DefaultCallsite, Identifier};
    use tracing::field::FieldSet;
    use tracing::metadata::Kind;
    use tracing::{Level, Metadata, Span};
    use tracing_subscriber::prelude::*;

    // Reproduce the executor's shard metadata within this integration crate.
    static CALLSITE: DefaultCallsite = DefaultCallsite::new(&METADATA);
    static METADATA: Metadata<'static> = Metadata::new(
        "shard",
        "brain_server::shard",
        Level::INFO,
        None,
        None,
        Some("brain_server::shard"),
        FieldSet::new(&["shard_id"], Identifier(&CALLSITE)),
        Kind::SPAN,
    );

    let subscriber = tracing_subscriber::registry().with(RecentErrorLayer::new(history));
    tracing::subscriber::with_default(subscriber, || {
        CALLSITE.register();
        Span::new(
            &METADATA,
            &METADATA.fields().value_set_all(&[Some(&shard_id)]),
        )
        .in_scope(|| {
            tracing::error!(
                target: "debug_snapshot_fixture",
                payload = "dynamic diagnostic payload",
                "dynamic diagnostic message"
            );
        });
    });
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_debug_snapshot_reports_complete_shard_diagnostics() {
    let recent_errors = Arc::new(RecentErrors::default());
    recent_errors.configure(2).unwrap();
    record_debug_snapshot_error(recent_errors.clone(), 1);
    let server = start_admin_with_diagnostics(
        2,
        ShardSpawnConfig::with_fixture_extractor_drain_disabled,
        Some(recent_errors),
    )
    .await;

    let shard0 = "/v1/diagnostics/debug-snapshot?shard=0";
    let shard1 = "/v1/diagnostics/debug-snapshot?shard=1";
    assert_eq!(http_get(server.admin_addr, shard0).await.0, 401);

    let caller = full_caller(brain_core::SpaceId::new(), "debug-snapshot-ns");
    create_space(&server.handles[1], caller.clone()).await;
    encode_into(&server.handles[1], caller, "Pending derivation").await;

    let (status, body) = http_get_authed(server.admin_addr, shard0).await;
    assert_eq!(status, 200, "{body}");
    let empty: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(empty["shard"], 0);
    assert_eq!(empty["partial"], false);
    assert_eq!(empty["derivation_queue"]["depth"], 0);
    assert_eq!(empty["recent_errors"], serde_json::json!([]));
    assert_eq!(empty["space_consolidation"]["failures"], 0);
    assert!(empty["space_consolidation"]["last_failure"].is_null());

    let (status, body) = http_get_authed(server.admin_addr, shard1).await;
    assert_eq!(status, 200, "{body}");
    assert!(!body.contains("dynamic diagnostic"), "{body}");
    let snapshot: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(snapshot["shard"], 1);
    assert_eq!(snapshot["partial"], false);
    assert!(snapshot.get("deferred").is_none());
    assert!(snapshot["captured_at_unix"].as_u64().unwrap() > 0);
    assert_eq!(snapshot["active_tasks"], 0);
    assert_eq!(snapshot["pending_requests"], 0);
    assert_eq!(snapshot["derivation_queue"]["depth"], 1);
    assert!(snapshot["derivation_queue"]["oldest_age_seconds"].is_u64());
    assert!(snapshot["in_memory_state_summary"]["arena"]["capacity_bytes"].is_u64());
    assert!(snapshot["workers"]
        .as_array()
        .is_some_and(|workers| !workers.is_empty()));

    let errors = snapshot["recent_errors"].as_array().unwrap();
    assert_eq!(errors.len(), 1);
    let error = errors[0].as_object().unwrap();
    assert_eq!(error.len(), 4);
    assert_eq!(error["target"], "debug_snapshot_fixture");
    assert_eq!(error["module_path"], module_path!());
    assert!(error["line"].as_u64().unwrap() > 0);
    assert!(error["timestamp_unix_ms"].as_u64().unwrap() > 0);

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_debug_snapshot_reports_missing_error_history_as_partial() {
    let server =
        start_admin_with_shard_config(1, ShardSpawnConfig::with_fixture_extractor_drain_disabled)
            .await;
    let caller = full_caller(brain_core::SpaceId::new(), "partial-debug-snapshot-ns");
    create_space(&server.handles[0], caller.clone()).await;
    encode_into(&server.handles[0], caller, "Pending derivation").await;
    let (status, body) =
        http_get_authed(server.admin_addr, "/v1/diagnostics/debug-snapshot?shard=0").await;
    assert_eq!(status, 200, "{body}");
    let snapshot: serde_json::Value = serde_json::from_str(&body).unwrap();
    assert_eq!(snapshot["partial"], true);
    assert_eq!(
        snapshot.get("recent_errors"),
        Some(&serde_json::Value::Null)
    );
    assert_eq!(snapshot["active_tasks"], 0);
    assert_eq!(snapshot["pending_requests"], 0);
    assert_eq!(snapshot["derivation_queue"]["depth"], 1);
    assert!(snapshot["in_memory_state_summary"].is_object());
    assert!(snapshot["workers"].is_array());
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_shard_routes_are_read_only() {
    let server = start_admin_with_shards(1).await;
    let addr = server.admin_addr;
    let path = "/v1/shards";

    let (code, headers, body) = http_request(addr, "POST", path).await;
    assert_eq!(code, 401, "{body}");
    assert!(
        !headers
            .lines()
            .filter_map(|line| line.split_once(':'))
            .any(|(name, _)| name.eq_ignore_ascii_case("allow")),
        "{headers}"
    );

    let (code, headers, body) = http_request_authed(addr, "POST", path).await;
    assert_eq!(code, 405, "{body}");
    assert!(
        headers
            .lines()
            .any(|line| line.eq_ignore_ascii_case("allow: GET")),
        "{headers}"
    );

    let (code, body) = http_send(addr, "DELETE", "/v1/shards/0").await;
    assert_eq!(code, 404, "{body}");

    assert_eq!(http_get(addr, path).await.0, 401);
    let (code, body) = http_get_authed(addr, path).await;
    assert_eq!(code, 200, "{body}");
    let catalog: serde_json::Value = serde_json::from_str(&body).expect("shard catalog JSON");
    assert_eq!(
        catalog,
        serde_json::json!({"shards": [{"index": 0, "shard_id": 0}]})
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_space_routes_are_absent() {
    let server = start_admin_only().await;
    let space_path = "/v1/spaces/00000000-0000-0000-0000-000000000001";
    // A registered DELETE would reject the missing namespace with 400.
    for (method, path) in [
        ("GET", "/v1/spaces"),
        ("GET", space_path),
        ("DELETE", space_path),
    ] {
        let (code, body) = http_send(server.admin_addr, method, path).await;
        assert_eq!(code, 404, "{method} {path} must return 404; body:\n{body}");
    }
    server.stop().await;
}
