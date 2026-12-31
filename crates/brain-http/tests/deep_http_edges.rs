//! Wire-level limits of the brain-http server, driven over raw TCP.
//!
//! Guarantees this file proves:
//!
//! - **Slow clients:** a request head that never completes, and a
//!   keep-alive connection left idle, are closed by the server within the
//!   configured `ServerLimits` deadlines instead of holding a connection
//!   task open forever.
//! - **Shutdown:** an idle keep-alive connection does not hold the graceful
//!   drain open; `run` returns promptly after the shutdown signal.
//! - **Request timeout:** a handler slower than `request_timeout` answers
//!   `504` as an RFC 9457 problem, on time.
//! - **Head size:** a request head over `max_header_bytes` answers `431`
//!   without reaching the router, and a head under it is served (the limit
//!   is the configured one, not hyper's 8 KiB floor).
//!
//! Every wait is bounded by `tokio::time::timeout`, so a server that never
//! closes or never answers fails the test instead of hanging it.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use http::{Request, Response, StatusCode};
use hyper::body::Incoming;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::task::JoinHandle;

use brain_http::body::{full, ResponseBody};
use brain_http::router::Router;
use brain_http::server::{HttpServer, ServerLimits, ShutdownHandle};

/// Upper bound on any single wait in this file. Far above every configured
/// deadline, far below "the test hangs".
const WAIT_BOUND: Duration = Duration::from_secs(3);

/// A server bound on an ephemeral loopback port with explicit limits.
struct LimitedServer {
    addr: SocketAddr,
    handle: ShutdownHandle,
    join: JoinHandle<brain_http::Result<brain_http::server::ServerStop>>,
}

impl LimitedServer {
    async fn start(router: Router<Incoming>, limits: ServerLimits) -> Self {
        let bound = HttpServer::bind("127.0.0.1:0".parse().expect("loopback addr"))
            .router(router)
            .limits(limits)
            .listen()
            .await
            .expect("bind");
        let addr = bound.local_addr().expect("local_addr");
        let (handle, run) = bound.into_runner();
        let join = tokio::spawn(run);
        Self { addr, handle, join }
    }

    /// Signal shutdown and return how long `run` took to finish, or `None`
    /// if it did not finish within `bound`.
    async fn shutdown_within(self, bound: Duration) -> Option<Duration> {
        let started = Instant::now();
        self.handle.shutdown();
        match tokio::time::timeout(bound, self.join).await {
            Ok(joined) => {
                joined.expect("server task did not panic").expect("run ok");
                Some(started.elapsed())
            }
            Err(_) => None,
        }
    }
}

async fn ok_handler(_req: Request<Incoming>) -> brain_http::Result<Response<ResponseBody>> {
    Ok(Response::builder()
        .status(StatusCode::OK)
        .header("content-type", "text/plain; charset=utf-8")
        .body(full(Bytes::from_static(b"ok")))
        .expect("static response"))
}

fn ok_router() -> Router<Incoming> {
    Router::new().get("/healthz", ok_handler)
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

/// How a read on a connection the test is waiting on ended.
#[derive(Debug, PartialEq, Eq)]
enum ReadEnd {
    /// The server closed the connection (EOF or reset).
    Closed,
    /// The server sent bytes instead (e.g. a 408 before closing).
    Bytes(usize),
    /// Nothing happened within the bound: the connection is still held open.
    StillOpen,
}

async fn wait_for_close(stream: &mut TcpStream, bound: Duration) -> ReadEnd {
    let mut buf = [0u8; 1024];
    match tokio::time::timeout(bound, stream.read(&mut buf)).await {
        Ok(Ok(0)) | Ok(Err(_)) => ReadEnd::Closed,
        Ok(Ok(n)) => ReadEnd::Bytes(n),
        Err(_) => ReadEnd::StillOpen,
    }
}

/// Read one response (head + `content-length` body) off a keep-alive
/// connection. Returns `(status, head, body)`.
async fn read_one_response(stream: &mut TcpStream) -> (u16, String, String) {
    let fut = async {
        let mut raw = Vec::with_capacity(1024);
        let head_end = loop {
            let mut byte = [0u8; 1];
            let n = stream.read(&mut byte).await.expect("read head");
            assert!(n > 0, "connection closed before a full response head");
            raw.push(byte[0]);
            if raw.ends_with(b"\r\n\r\n") {
                break raw.len();
            }
        };
        let head = String::from_utf8_lossy(&raw[..head_end]).into_owned();
        let content_length = head
            .lines()
            .find_map(|l| {
                l.to_ascii_lowercase()
                    .strip_prefix("content-length:")
                    .map(|v| v.trim().parse::<usize>().expect("numeric content-length"))
            })
            .unwrap_or(0);
        let mut body = vec![0u8; content_length];
        stream.read_exact(&mut body).await.expect("read body");
        (
            status_of(&head),
            head,
            String::from_utf8_lossy(&body).into_owned(),
        )
    };
    tokio::time::timeout(WAIT_BOUND, fut)
        .await
        .expect("a full response within the wait bound")
}

/// Read everything until the server closes. Returns `(status, head, body)`.
async fn read_to_close(stream: &mut TcpStream) -> (u16, String, String) {
    let mut raw = Vec::with_capacity(1024);
    tokio::time::timeout(WAIT_BOUND, stream.read_to_end(&mut raw))
        .await
        .expect("the server answers and closes within the wait bound")
        .expect("read to end");
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .expect("a response head");
    let head = String::from_utf8_lossy(&raw[..split]).into_owned();
    let body = String::from_utf8_lossy(&raw[split + 4..]).into_owned();
    (status_of(&head), head, body)
}

fn status_of(head: &str) -> u16 {
    head.lines()
        .next()
        .and_then(|l| l.split_whitespace().nth(1))
        .and_then(|s| s.parse().ok())
        .unwrap_or(0)
}

async fn connect(addr: SocketAddr) -> TcpStream {
    tokio::time::timeout(WAIT_BOUND, TcpStream::connect(addr))
        .await
        .expect("connect within the wait bound")
        .expect("connect")
}

mod slow_clients {
    use super::*;

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_request_head_that_never_completes_is_closed() {
        let limits = ServerLimits::new()
            .with_idle_timeout(Duration::from_millis(300))
            .with_request_timeout(Duration::from_millis(300));
        let server = LimitedServer::start(ok_router(), limits).await;

        let mut stream = connect(server.addr).await;
        // Request line and one header, never the blank line that ends the head.
        stream
            .write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n")
            .await
            .expect("write partial head");

        let started = Instant::now();
        let end = wait_for_close(&mut stream, WAIT_BOUND).await;
        assert_ne!(
            end,
            ReadEnd::StillOpen,
            "a request head that never completes was held open for {:?}",
            started.elapsed()
        );
        if let ReadEnd::Bytes(_) = end {
            // A 408 is an acceptable way to end it, as long as the close follows.
            assert_eq!(
                wait_for_close(&mut stream, WAIT_BOUND).await,
                ReadEnd::Closed,
                "the server answered the half-sent head but kept the connection"
            );
        }
        assert!(
            server.shutdown_within(WAIT_BOUND).await.is_some(),
            "server did not stop"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_idle_keep_alive_connection_is_closed_after_idle_timeout() {
        let idle = Duration::from_millis(300);
        let limits = ServerLimits::new().with_idle_timeout(idle);
        let server = LimitedServer::start(ok_router(), limits).await;

        let mut stream = connect(server.addr).await;
        stream
            .write_all(
                b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n",
            )
            .await
            .expect("write request");
        let (status, _head, body) = read_one_response(&mut stream).await;
        assert_eq!(status, 200);
        assert_eq!(body, "ok");

        let idle_from = Instant::now();
        let end = wait_for_close(&mut stream, WAIT_BOUND).await;
        let waited = idle_from.elapsed();
        assert_eq!(
            end,
            ReadEnd::Closed,
            "an idle keep-alive connection was not closed (idle_timeout {idle:?}, waited {waited:?})"
        );
        assert!(
            waited >= idle / 2,
            "the connection closed after {waited:?}, well before idle_timeout {idle:?}: keep-alive was not honoured"
        );
        assert!(
            server.shutdown_within(WAIT_BOUND).await.is_some(),
            "server did not stop"
        );
    }
}

mod shutdown {
    use super::*;

    /// The per-listener drain budget brain-server gives a brain-http server
    /// on a graceful stop.
    const LISTENER_DRAIN_BUDGET: Duration = Duration::from_secs(2);

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_closes_idle_keep_alive_connections_promptly() {
        // Default limits: nothing but the shutdown itself may close the connection.
        let server = LimitedServer::start(ok_router(), ServerLimits::new()).await;

        let mut stream = connect(server.addr).await;
        stream
            .write_all(
                b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n",
            )
            .await
            .expect("write request");
        let (status, _head, body) = read_one_response(&mut stream).await;
        assert_eq!(status, 200);
        assert_eq!(body, "ok");

        // The client stays connected and idle, as a scraper between scrapes does.
        let took = server.shutdown_within(WAIT_BOUND).await;
        match took {
            Some(elapsed) => assert!(
                elapsed < LISTENER_DRAIN_BUDGET,
                "shutdown took {elapsed:?} with an idle keep-alive client attached"
            ),
            None => panic!(
                "shutdown did not finish within {WAIT_BOUND:?} with an idle keep-alive client attached"
            ),
        }
        assert_eq!(
            wait_for_close(&mut stream, WAIT_BOUND).await,
            ReadEnd::Closed,
            "the idle keep-alive connection was left open after shutdown"
        );
    }
}

mod request_timeout {
    use super::*;

    async fn sleepy_handler(_req: Request<Incoming>) -> brain_http::Result<Response<ResponseBody>> {
        tokio::time::sleep(Duration::from_secs(10)).await;
        Ok(Response::builder()
            .status(StatusCode::OK)
            .body(full(Bytes::from_static(b"too late")))
            .expect("static response"))
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_slow_handler_answers_504_at_request_timeout() {
        let timeout = Duration::from_millis(250);
        let limits = ServerLimits::new().with_request_timeout(timeout);
        let server = LimitedServer::start(Router::new().get("/slow", sleepy_handler), limits).await;

        let mut stream = connect(server.addr).await;
        let started = Instant::now();
        stream
            .write_all(b"GET /slow HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            .await
            .expect("write request");
        let (status, head, body) = read_to_close(&mut stream).await;
        let elapsed = started.elapsed();

        assert_eq!(status, 504, "head: {head}");
        assert!(
            head.to_ascii_lowercase()
                .contains("content-type: application/problem+json"),
            "a timeout is a problem response; head: {head}"
        );
        assert!(body.contains("\"status\":504"), "body: {body}");
        assert!(body.contains("\"type\":\"about:blank\""), "body: {body}");
        assert!(
            elapsed >= timeout,
            "answered after {elapsed:?}, before request_timeout {timeout:?}"
        );
        assert!(
            elapsed < Duration::from_secs(2),
            "answered after {elapsed:?}; request_timeout is {timeout:?}"
        );
        assert!(
            server.shutdown_within(WAIT_BOUND).await.is_some(),
            "server did not stop"
        );
    }
}

mod head_size {
    use super::*;

    const HEAD_PREFIX: &str = "GET /probe HTTP/1.1\r\nHost: localhost\r\nX-Pad: ";

    /// A head whose total length is exactly `total` bytes up to the padding,
    /// without the blank line that ends it.
    fn unterminated_head(total: usize) -> Vec<u8> {
        let mut head = HEAD_PREFIX.as_bytes().to_vec();
        head.resize(total, b'a');
        head
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_oversized_request_head_answers_431() {
        let max = 16 * 1024;
        let hits = Arc::new(AtomicUsize::new(0));
        let limits = ServerLimits::new().with_max_header_bytes(max);
        let server = LimitedServer::start(counting_router(hits.clone()), limits).await;

        let mut stream = connect(server.addr).await;
        // Just under the limit, still incomplete: the server buffers it.
        stream
            .write_all(&unterminated_head(max - 4))
            .await
            .expect("write head below the limit");
        tokio::time::sleep(Duration::from_millis(100)).await;
        // Eight more header bytes push the buffered head past the limit. Every
        // byte sent has been read by the server when it refuses, so its close
        // is a clean FIN after the response.
        stream
            .write_all(b"aaaaaaaa")
            .await
            .expect("write past the limit");

        let (status, head, _body) = read_to_close(&mut stream).await;
        assert_eq!(status, 431, "head: {head}");
        assert_eq!(
            hits.load(Ordering::SeqCst),
            0,
            "an oversized head reached the router"
        );
        assert!(
            server.shutdown_within(WAIT_BOUND).await.is_some(),
            "server did not stop"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn a_request_head_under_max_header_bytes_reaches_the_router() {
        // 12 KiB is over hyper's 8 KiB default and under the 16 KiB default
        // limit, so it proves the configured limit is the one applied.
        let hits = Arc::new(AtomicUsize::new(0));
        let server = LimitedServer::start(counting_router(hits.clone()), ServerLimits::new()).await;

        let mut request = unterminated_head(12 * 1024);
        request.extend_from_slice(b"\r\nConnection: close\r\n\r\n");
        let mut stream = connect(server.addr).await;
        stream.write_all(&request).await.expect("write request");

        let (status, head, body) = read_to_close(&mut stream).await;
        assert_eq!(status, 200, "head: {head}");
        assert_eq!(body, "reached");
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        assert!(
            server.shutdown_within(WAIT_BOUND).await.is_some(),
            "server did not stop"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn an_oversized_request_head_sent_in_one_write_answers_431() {
        let max = 16 * 1024;
        let hits = Arc::new(AtomicUsize::new(0));
        let limits = ServerLimits::new().with_max_header_bytes(max);
        let server = LimitedServer::start(counting_router(hits.clone()), limits).await;

        let mut request = unterminated_head(20 * 1024);
        request.extend_from_slice(b"\r\nConnection: close\r\n\r\n");
        let mut stream = connect(server.addr).await;
        stream.write_all(&request).await.expect("write request");

        let (status, head, _body) = read_to_close(&mut stream).await;
        assert_eq!(status, 431, "head: {head}");
        assert_eq!(
            hits.load(Ordering::SeqCst),
            0,
            "a 20 KiB head reached the router past a 16 KiB limit"
        );
        assert!(
            server.shutdown_within(WAIT_BOUND).await.is_some(),
            "server did not stop"
        );
    }
}
