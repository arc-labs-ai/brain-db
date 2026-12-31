//! HTTP/1.1 connection states at shutdown.

mod common;

use std::io::ErrorKind;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use brain_http::{body::full, router::Router};
use common::TestServer;
use http::Response;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;
use tokio::time::{sleep, timeout};

const DRAIN_BUDGET: Duration = Duration::from_secs(2);

async fn assert_unhandled_connection_closes(request: &[u8]) {
    let server = TestServer::start(Router::new()).await;
    let mut client = TcpStream::connect(server.addr()).await.expect("connect");
    if !request.is_empty() {
        client.write_all(request).await.expect("write partial head");
    }
    sleep(Duration::from_millis(100)).await;

    timeout(DRAIN_BUDGET, async {
        server.shutdown().await.expect("shutdown");
        match client.read(&mut [0]).await {
            Ok(0) => {}
            Err(error) if error.kind() == ErrorKind::ConnectionReset => {}
            result => panic!("expected EOF or reset, got {result:?}"),
        }
    })
    .await
    .expect("unhandled connection held the drain");
}

#[tokio::test]
async fn a_partial_request_head_is_closed_at_shutdown() {
    assert_unhandled_connection_closes(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\n").await;
}

#[tokio::test]
async fn a_fresh_connection_is_closed_at_shutdown() {
    assert_unhandled_connection_closes(b"").await;
}

#[tokio::test]
async fn an_in_flight_keep_alive_request_is_answered_then_closed() {
    let (handler_started, started) = oneshot::channel();
    let handler_started = Arc::new(Mutex::new(Some(handler_started)));
    let router = Router::new().get("/slow", move |_| {
        let handler_started = handler_started.clone();
        async move {
            handler_started
                .lock()
                .expect("handler start lock")
                .take()
                .expect("one request")
                .send(())
                .expect("test waiting for handler");
            sleep(Duration::from_millis(300)).await;
            Ok(Response::new(full("slow ok")))
        }
    });
    let server = TestServer::start(router).await;
    let mut client = TcpStream::connect(server.addr()).await.expect("connect");
    client
        .write_all(b"GET /slow HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
        .await
        .expect("write request");
    timeout(DRAIN_BUDGET, started)
        .await
        .expect("handler start deadline")
        .expect("handler started");

    timeout(DRAIN_BUDGET, async {
        let mut response = String::new();
        let (shutdown, read) =
            tokio::join!(server.shutdown(), client.read_to_string(&mut response));
        shutdown.expect("shutdown");
        read.expect("read response through EOF");
        let (head, body) = response.split_once("\r\n\r\n").expect("complete response");
        assert_eq!(head.lines().next(), Some("HTTP/1.1 200 OK"));
        assert_eq!(body, "slow ok");
    })
    .await
    .expect("in-flight response held the drain");
}

#[tokio::test]
async fn a_written_response_is_flushed_whole_before_the_connection_closes() {
    const SIZE: usize = 8 * 1024 * 1024;
    let router = Router::new().get("/big", |_| async {
        Ok(Response::new(full(vec![b'x'; SIZE])))
    });
    let server = TestServer::start(router).await;
    let mut client = TcpStream::connect(server.addr()).await.expect("connect");
    client
        .write_all(b"GET /big HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
        .await
        .expect("write request");

    // Delay reading so the response can still be flushing when shutdown starts.
    sleep(Duration::from_millis(200)).await;
    let mut response = Vec::new();
    let (shutdown, read) = timeout(DRAIN_BUDGET, async {
        tokio::join!(server.shutdown(), client.read_to_end(&mut response))
    })
    .await
    .expect("response flush and connection close exceeded the drain budget");
    shutdown.expect("shutdown");
    read.expect("read response through EOF");

    let head_end = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("complete response head");
    assert!(response.starts_with(b"HTTP/1.1 200 OK\r\n"));
    assert_eq!(
        response.len() - head_end - 4,
        SIZE,
        "response truncated at shutdown"
    );
}
