#![cfg(all(target_os = "linux", feature = "telemetry"))]

mod receipt_support;
mod support_harness;

use brain_server::config;

use brain_protocol::envelope::request::{RequestBody, SpaceListRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::envelope::{RequestEnvelope, TraceContext};
use brain_protocol::Opcode;
use receipt_support::{call, connect, create_space, raw_call};

fn list() -> RequestBody {
    RequestBody::SpaceList(SpaceListRequest {
        limit: 1,
        cursor: Vec::new(),
        spaces: Vec::new(),
        act_as: None,
    })
}

#[tokio::test]
async fn traceparent_becomes_brain_span_parent() {
    let dir = tempfile::tempdir().expect("data dir");
    let server = support_harness::start_with_sampled_tracing(dir.path()).await;
    let mut client = connect(&server).await;
    create_space(&mut client).await;
    let metadata = RequestEnvelope {
        trace_context: Some(TraceContext {
            traceparent: *b"00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01",
            tracestate: None,
        }),
        idempotency_key: None,
        client_request_id: None,
        timeout_ms: None,
    };
    let (answer, body) = call(&mut client, 3, list(), metadata).await;
    assert!(matches!(body, ResponseBody::SpaceList(_)));
    let (root, body) = call(&mut client, 5, list(), RequestEnvelope::default()).await;
    assert!(matches!(body, ResponseBody::SpaceList(_)));
    let spans = server.handles[0]
        .drain_spans(Vec::with_capacity(8))
        .await
        .expect("drain spans");
    let span = spans
        .iter()
        .find(|span| span.server_request_id() == answer.server_request_id)
        .expect("child span");
    assert_eq!(
        span.trace_id(),
        0x0af7651916cd43dd8448eb211c80319cu128.to_be_bytes()
    );
    assert_eq!(answer.trace_id, Some(span.trace_id()));
    assert_eq!(
        span.parent_span_id(),
        Some(0xb7ad6b7169203331u64.to_be_bytes())
    );
    let root_span = spans
        .iter()
        .find(|span| span.server_request_id() == root.server_request_id)
        .expect("root span");
    assert_eq!(root_span.parent_span_id(), None);
    assert_eq!(root.trace_id, Some(root_span.trace_id()));
    server.stop().await;
}

#[tokio::test]
async fn malformed_traceparent_is_counted_and_ignored() {
    let dir = tempfile::tempdir().expect("data dir");
    let server = support_harness::start_with_sampled_tracing(dir.path()).await;
    let mut client = connect(&server).await;
    create_space(&mut client).await;
    // A metadata map with a trace_context containing a short traceparent.
    let mut payload = b"\xa1\x6dtrace_context\xa1\x6btraceparent\x63bad".to_vec();
    payload.extend(list().encode());
    let (answer, body) = raw_call(&mut client, 3, Opcode::SpaceListReq, payload).await;
    assert!(matches!(body, ResponseBody::SpaceList(_)));
    assert_eq!(answer.trace_id, None);
    let metrics = reqwest::get(format!("http://{}/metrics", server.admin_addr))
        .await
        .expect("metrics response")
        .error_for_status()
        .expect("successful metrics response")
        .text()
        .await
        .expect("metrics body");
    assert!(metrics
        .lines()
        .any(|line| line == "brain_trace_context_malformed_total 1"));
    let spans = server.handles[0]
        .drain_spans(Vec::with_capacity(8))
        .await
        .expect("drain spans");
    assert!(
        !spans.is_empty(),
        "the sampled SPACE_CREATE provides a control span"
    );
    assert!(spans
        .iter()
        .all(|span| span.server_request_id() != answer.server_request_id));
    server.stop().await;
}
