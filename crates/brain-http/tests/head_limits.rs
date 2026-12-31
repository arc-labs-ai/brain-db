//! HTTP/1 request-head limits below the connection buffer floor.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http::{Request, Response, StatusCode};
use hyper::body::Incoming;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::task::JoinHandle;

use brain_http::body::full;
use brain_http::router::Router;
use brain_http::server::{HttpServer, ServerLimits, ShutdownHandle};

const WAIT_BOUND: Duration = Duration::from_secs(3);
const HEADER_LIMIT: usize = 4 * 1024;

/// A server bound on an ephemeral loopback port with explicit limits.
struct LimitedServer {
    addr: SocketAddr,
    handle: ShutdownHandle,
    join: JoinHandle<brain_http::Result<brain_http::server::ServerStop>>,
}

impl LimitedServer {
    async fn start(router: Router<Incoming>, limits: ServerLimits) -> Self {
        let bound = tokio::time::timeout(
            WAIT_BOUND,
            HttpServer::bind("127.0.0.1:0".parse().expect("loopback addr"))
                .router(router)
                .limits(limits)
                .listen(),
        )
        .await
        .expect("bind deadline")
        .expect("bind");
        let addr = bound.local_addr().expect("local_addr");
        let (handle, run) = bound.into_runner();
        let join = tokio::spawn(run);
        Self { addr, handle, join }
    }

    async fn shutdown(self) {
        self.handle.shutdown();
        tokio::time::timeout(WAIT_BOUND, self.join)
            .await
            .expect("shutdown deadline")
            .expect("server task did not panic")
            .expect("run ok");
    }
}

/// A router whose only route counts how many requests reached it.
fn counting_router(hits: Arc<AtomicUsize>) -> Router<Incoming> {
    Router::new().get("/probe", move |_req: Request<Incoming>| {
        let hits = hits.clone();
        async move {
            hits.fetch_add(1, Ordering::SeqCst);
            Ok::<_, brain_http::Error>(
                Response::builder()
                    .status(StatusCode::OK)
                    .body(full(Bytes::from_static(b"reached")))
                    .expect("static response"),
            )
        }
    })
}

async fn send_padded_head(padding_bytes: usize) -> (u16, usize) {
    let hits = Arc::new(AtomicUsize::new(0));
    let limits = ServerLimits::new().with_max_header_bytes(HEADER_LIMIT);
    let server = LimitedServer::start(counting_router(hits.clone()), limits).await;
    let mut stream = tokio::time::timeout(WAIT_BOUND, TcpStream::connect(server.addr))
        .await
        .expect("connect deadline")
        .expect("connect");
    let head = format!(
        "GET /probe HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nX-Padding: {}\r\n\r\n",
        "a".repeat(padding_bytes),
    );
    tokio::time::timeout(WAIT_BOUND, stream.write_all(head.as_bytes()))
        .await
        .expect("write deadline")
        .expect("write complete request head");

    let mut response = Vec::new();
    tokio::time::timeout(WAIT_BOUND, stream.read_to_end(&mut response))
        .await
        .expect("response deadline")
        .expect("read response");
    server.shutdown().await;

    let status = std::str::from_utf8(&response)
        .expect("UTF-8 response")
        .lines()
        .next()
        .expect("response status line")
        .split_whitespace()
        .nth(1)
        .expect("response status code")
        .parse()
        .expect("numeric response status");
    (status, hits.load(Ordering::SeqCst))
}

#[tokio::test]
async fn a_complete_head_over_a_small_configured_limit_answers_431() {
    let (status, hits) = send_padded_head(6 * 1024).await;
    assert_eq!(status, StatusCode::REQUEST_HEADER_FIELDS_TOO_LARGE.as_u16());
    assert_eq!(hits, 0);
}

#[tokio::test]
async fn a_complete_head_under_a_small_configured_limit_is_served() {
    let (status, hits) = send_padded_head(3 * 1024).await;
    assert_eq!(status, StatusCode::OK.as_u16());
    assert_eq!(hits, 1);
}
