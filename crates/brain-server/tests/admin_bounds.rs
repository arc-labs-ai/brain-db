#![cfg(target_os = "linux")]

use std::sync::{Arc, OnceLock};
use std::time::Duration;

use brain_core::bounds::{self, MachineBounds, Probe};
use brain_server::admin::{AdminServer, AdminState};
use brain_server::config::Config;
use brain_server::metrics::request::RequestMetrics;
use brain_server::network::auth::AuthStore;
use brain_server::network::connection::{ConnectionMetrics, ShutdownSignal};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

const OPERATOR_TOKEN: &str = "test-admin-token";
const DEADLINE: Duration = Duration::from_secs(5);

fn startup_config() -> Config {
    let mut config = Config::for_tests();
    config.bounds.inflight_memories_ceiling = Some(3);
    config
}

fn startup_sizing() -> &'static MachineBounds {
    static SIZING: OnceLock<MachineBounds> = OnceLock::new();
    SIZING.get_or_init(|| {
        const GIB: u64 = 1024 * 1024 * 1024;
        let probe = Probe {
            cores: Some(8),
            available_memory_bytes: Some(16 * GIB),
            metadata_cache_share_bytes: Some(2 * GIB),
            space_records_cache_share_bytes: Some(GIB),
            space_graph_cache_share_bytes: GIB / 2,
            fd_soft_limit: Some(8192),
            ..Probe::unconfigured()
        };
        let sizing = bounds::resolve(&probe, &startup_config().bounds_overrides());
        assert!(bounds::install(sizing));
        sizing
    })
}

async fn get_bounds(token: Option<&str>) -> (u16, String, Value) {
    let _sizing = startup_sizing();
    let data = tempfile::tempdir().expect("admin data directory");
    let (trigger, signal) = ShutdownSignal::channel();
    let state = AdminState::new(
        Arc::new(Vec::new()),
        Arc::new(ConnectionMetrics::default()),
        Arc::new(startup_config()),
        Arc::new(RequestMetrics::new()),
        Arc::new(AuthStore::open(data.path().join("api_keys.redb")).expect("open auth store")),
        None,
    );
    let admin = AdminServer::new(
        "127.0.0.1:0".parse().expect("loopback"),
        Arc::new(state),
        signal,
    );
    let bound = admin.bind().await.expect("bind admin");
    let addr = bound.local_addr();
    let response = tokio::time::timeout(DEADLINE, async {
        let server = bound.serve();
        let request = async {
            let mut stream = TcpStream::connect(addr).await.expect("connect to admin");
            let authorization = token
                .map(|token| format!("Authorization: Bearer {token}\r\n"))
                .unwrap_or_default();
            let request =
                format!("GET /v1/bounds HTTP/1.1\r\nHost: localhost\r\n{authorization}Connection: close\r\n\r\n");
            stream.write_all(request.as_bytes()).await.expect("send GET");
            let mut response = String::new();
            stream.read_to_string(&mut response).await.expect("read response");
            trigger.signal();
            response
        };
        let (server, response) = tokio::join!(server, request);
        server.expect("serve admin");
        response
    })
    .await
    .expect("GET and admin shutdown within deadline");
    let (headers, body) = response.split_once("\r\n\r\n").expect("HTTP response");
    let status = headers
        .split_whitespace()
        .nth(1)
        .expect("HTTP status")
        .parse()
        .expect("numeric HTTP status");
    (
        status,
        headers.to_owned(),
        serde_json::from_str(body).expect("JSON response"),
    )
}

#[tokio::test]
async fn bounds_get_serves_every_resolved_sizing_value() {
    let (status, _, body) = get_bounds(Some(OPERATOR_TOKEN)).await;
    assert_eq!(status, 200);
    assert_eq!(body["inflight_memories_ceiling"], 3);
    assert_eq!(body["inflight_memories"], 3);
    let expected = serde_json::to_value(startup_sizing()).expect("serialize startup sizing");
    for field in [
        "namespace_metadata_cache_bytes_per_store",
        "shard_metadata_cache_bytes_per_store",
        "space_records_cache_bytes_per_store",
        "space_graph_cache_bytes_per_store",
        "space_publication_cache_bytes_per_store",
        "aids_cache_bytes_per_store",
        "credentials_cache_bytes_per_store",
        "llm_response_cache_bytes_per_store",
        "api_keys_cache_bytes_per_store",
        "erasure_receipts_cache_bytes_per_store",
        "open_namespace_stores_per_shard",
    ] {
        assert!(
            body[field].is_u64(),
            "{field} must be a JSON unsigned integer, got {}",
            body[field]
        );
        assert_eq!(body[field], expected[field], "{field}");
    }
    assert_eq!(body, expected);
}

#[tokio::test]
async fn bounds_get_requires_operator() {
    let (status, headers, body) = get_bounds(None).await;
    assert_eq!(status, 401);
    let request_id = headers
        .lines()
        .find_map(|line| line.strip_prefix("x-request-id: "))
        .expect("401 request ID");
    assert!(!request_id.is_empty());
    assert!(headers
        .lines()
        .any(|header| header.eq_ignore_ascii_case("www-authenticate: Bearer")));
    assert_eq!(
        body,
        json!({
            "type": "https://errors.arc-labs.ai/auth/missing-key",
            "code": "auth.missing_key",
            "instance": "/v1/bounds",
            "trace_id": request_id,
            "title": "Unauthorized",
            "status": 401,
            "detail": "admin requests require Authorization: Bearer <admin token>",
        })
    );
}
