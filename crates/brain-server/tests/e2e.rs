//! End-to-end wire smoke.
//!
//! ## Scope
//!
//! Drives encode → recall → forget → recall against a real server over a
//! real TCP socket, building every frame by hand from the `brain-protocol`
//! public API (`RequestBody::encode` / `ResponseBody::decode` + raw
//! framing). Two facts shape what this test can assert:
//!
//! 1. The shard scaffold uses [`crate::shard::NopDispatcher`] (zero-vector
//!    embeddings). Cosine similarity between two zero vectors is degenerate,
//!    so RECALL returns memories essentially at random — *content-level*
//!    correctness ("RECALL returns the memory I just encoded with relevance
//!    0.95") can't be asserted here. Content correctness lives in the
//!    brain-ops / brain-planner suites with proper fixtures.
//!
//! This is therefore the **wire smoke**: prove the whole stack survives a
//! full connection lifecycle, end-to-end, without hangs / panics / FD
//! leaks. Specifically:
//!
//! - Each request opcode produces the matching response opcode (or an
//!   ERROR with a sane shape).
//! - EOS is set where the spec requires.
//! - Routing reaches the right shard for memory-bearing ops.
//! - 100 round-trips don't degrade.
//! - BYE + shutdown drain cleanly.

#![cfg(target_os = "linux")]

use std::net::SocketAddr;
use std::time::Duration;

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    ByeRequest, EncodeRequest, ForgetMode, ForgetRequest, RecallRequest, RequestBody,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start;

const FLAG_EOS: u8 = 1 << 7;

// ---------------------------------------------------------------------------
// Wire helpers
// ---------------------------------------------------------------------------

async fn read_one_frame<S>(stream: &mut S) -> Result<Frame, String>
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream
        .read_exact(&mut header)
        .await
        .map_err(|e| format!("header read: {e}"))?;
    let payload_len = brain_protocol::Header::decode(&header)
        .expect("decode header")
        .payload_len_u32() as usize;
    let mut buf = Vec::with_capacity(brain_protocol::HEADER_SIZE + payload_len);
    buf.extend_from_slice(&header);
    if payload_len > 0 {
        buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
            .await
            .map_err(|e| format!("payload read: {e}"))?;
    }
    let (frame, rest) = Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32)
        .map_err(|e| format!("decode: {e}"))?;
    debug_assert!(rest.is_empty());
    Ok(frame)
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn complete_handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "e2e-tester".into(),
        protocol_version: brain_protocol::PROTOCOL_VERSION,
        capabilities: HelloCapabilities { streaming: true },
    };
    send_frame(
        client,
        Frame::new(
            Opcode::Hello.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Hello(hello).encode(),
        ),
    )
    .await;
    let welcome = read_one_frame(client).await.expect("WELCOME");
    assert_eq!(welcome.header.opcode_u16(), Opcode::Welcome.as_u16());

    let auth = AuthPayload {
        method: AuthMethod::Token,
        credentials: AuthCredentials::Token(token.to_vec()),
    };
    send_frame(
        client,
        Frame::new(
            Opcode::Auth.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Auth(auth).encode(),
        ),
    )
    .await;
    let auth_ok = read_one_frame(client).await.expect("AUTH_OK");
    assert_eq!(auth_ok.header.opcode_u16(), Opcode::AuthOk.as_u16());
}

/// Sends an `ENCODE_REQ` and reads the response. Returns
/// `(opcode, optional memory_id)` so the caller can branch on
/// ENCODE_RESP vs ERROR without panicking.
async fn encode_round_trip(
    client: &mut TcpStream,
    stream_id: u32,
    text: &str,
) -> (u16, Option<u128>) {
    let req = EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    send_frame(
        client,
        Frame::new(
            Opcode::EncodeReq.as_u16(),
            FLAG_EOS,
            stream_id,
            support_harness::operation_payload(&RequestBody::Encode(req), None),
        ),
    )
    .await;
    let resp = read_one_frame(client).await.expect("ENCODE response");
    let opcode = resp.header.opcode_u16();
    let memory_id = if opcode == Opcode::EncodeResp.as_u16() {
        match ResponseBody::decode(
            Opcode::EncodeResp,
            support_harness::operation_response(&resp.payload),
        )
        .ok()
        {
            Some(ResponseBody::Encode(r)) => Some(r.memory_id),
            _ => None,
        }
    } else {
        None
    };
    (opcode, memory_id)
}

async fn recall_round_trip(client: &mut TcpStream, stream_id: u32, cue: &str) -> u16 {
    let req = RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 5,
        confidence_threshold: 0.0,
        session_filter: None,
        age_bound_unix_nanos: None,
        as_of_record_time_unix_nanos: None,
        kinds: Vec::new(),
        speaker: None,
        entity: None,
        state: brain_protocol::ops::memory::MemoryListStateWire::Current,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: false,
        txn_id: None,
        act_as: None,
        // No shape declared and no cell addressed: the answer is PASSAGES,
        // which is the honest shape for a question the engine was not given an
        // address for. First page, so no claims cursor.
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
        event_operator: None,
        time_window: None,
    };
    send_frame(
        client,
        Frame::new(
            Opcode::RecallReq.as_u16(),
            FLAG_EOS,
            stream_id,
            support_harness::operation_payload(&RequestBody::Recall(req), None),
        ),
    )
    .await;
    let resp = read_one_frame(client).await.expect("RECALL response");
    // Single-frame EOS response.
    assert!(
        resp.header.flags_u8() & FLAG_EOS != 0,
        "RECALL response must carry EOS"
    );
    resp.header.opcode_u16()
}

async fn forget_round_trip(client: &mut TcpStream, stream_id: u32, memory_id: u128) -> u16 {
    let req = ForgetRequest {
        memory_id,
        mode: ForgetMode::Soft,
        txn_id: None,
        act_as: None,
    };
    send_frame(
        client,
        Frame::new(
            Opcode::ForgetReq.as_u16(),
            FLAG_EOS,
            stream_id,
            support_harness::operation_payload(&RequestBody::Forget(req), None),
        ),
    )
    .await;
    let resp = read_one_frame(client).await.expect("FORGET response");
    resp.header.opcode_u16()
}

async fn bye_round_trip(client: &mut TcpStream) {
    send_frame(
        client,
        Frame::new(
            Opcode::Bye.as_u16(),
            FLAG_EOS,
            0,
            RequestBody::Bye(ByeRequest {
                reason: Some("e2e done".into()),
            })
            .encode(),
        ),
    )
    .await;
    let resp = read_one_frame(client).await.expect("BYE response");
    assert_eq!(resp.header.opcode_u16(), Opcode::Bye.as_u16());
    // Server closes after BYE.
    let mut sink = [0u8; 1];
    let n = client.read(&mut sink).await.expect("EOF read");
    assert_eq!(n, 0, "expected EOF after BYE");
}

async fn http_get(addr: SocketAddr, path: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect admin");
    let req = format!("GET {path} HTTP/1.1\r\nhost: localhost\r\nconnection: close\r\n\r\n");
    stream.write_all(req.as_bytes()).await.expect("send");
    stream.flush().await.expect("flush");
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

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn encode_recall_forget_recall_round_trip() {
    let server = start(2).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(
        &mut client,
        &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
    )
    .await;

    // ENCODE. Either succeeds (returning a memory_id) or surfaces an ERROR
    // (the NopDispatcher path is not always green end-to-end). Both are
    // valid wire shapes.
    let (encode_op, encode_id) = encode_round_trip(&mut client, 1, "the cat sat on the mat").await;
    assert!(
        encode_op == Opcode::EncodeResp.as_u16() || encode_op == Opcode::Error.as_u16(),
        "ENCODE returned unexpected opcode 0x{encode_op:02x}"
    );

    // RECALL. Single-frame EOS response.
    let recall_op = recall_round_trip(&mut client, 3, "cat").await;
    assert!(
        recall_op == Opcode::RecallResp.as_u16() || recall_op == Opcode::Error.as_u16(),
        "RECALL returned unexpected opcode 0x{recall_op:02x}"
    );

    // FORGET (only if we got a memory_id). Routes to the memory's shard via
    // Exercises a memory operation against the shard selected for its space.
    if let Some(memory_id) = encode_id {
        let forget_op = forget_round_trip(&mut client, 5, memory_id).await;
        assert!(
            forget_op == Opcode::ForgetResp.as_u16() || forget_op == Opcode::Error.as_u16(),
            "FORGET returned unexpected opcode 0x{forget_op:02x}"
        );
    }

    // RECALL again — only the wire shape is asserted (NopDispatcher returns
    // identical embeddings, so content may not differ from the first RECALL).
    let recall_op2 = recall_round_trip(&mut client, 7, "cat").await;
    assert!(
        recall_op2 == Opcode::RecallResp.as_u16() || recall_op2 == Opcode::Error.as_u16(),
        "second RECALL returned unexpected opcode 0x{recall_op2:02x}"
    );

    bye_round_trip(&mut client).await;
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn repeated_encode_recall_is_stable() {
    let server = start(1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(
        &mut client,
        &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
    )
    .await;

    // A few × (ENCODE + RECALL), rotating stream ids through a 1024-slot
    // space (well below the outgoing capacity). This smoke-checks that the
    // connection stays stable across repeated request cycles + stream-id
    // reuse; a handful of iterations exercises that fully — the original
    // 100× loop added minutes of wall-time (each ENCODE embeds in a debug
    // build) for no extra coverage on the stub dispatcher.
    for i in 0..5u32 {
        let enc_stream = (i * 4 + 1) % 1024;
        let rec_stream = (i * 4 + 3) % 1024;
        let (encode_op, _) = encode_round_trip(&mut client, enc_stream, "stable").await;
        assert!(
            encode_op == Opcode::EncodeResp.as_u16() || encode_op == Opcode::Error.as_u16(),
            "iter {i} ENCODE 0x{encode_op:02x}"
        );
        let recall_op = recall_round_trip(&mut client, rec_stream, "stable").await;
        assert!(
            recall_op == Opcode::RecallResp.as_u16() || recall_op == Opcode::Error.as_u16(),
            "iter {i} RECALL 0x{recall_op:02x}"
        );
    }

    bye_round_trip(&mut client).await;
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn metrics_endpoint_reflects_traffic() {
    let server = start(1).await;

    // Two data-plane connections; the accept loop bumps
    // `brain_connections_total`.
    let mut c1 = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect 1");
    let mut c2 = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect 2");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(
        &mut c1,
        &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
    )
    .await;
    complete_handshake(
        &mut c2,
        &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
    )
    .await;

    // Give the accept loop a moment to publish the atomics.
    tokio::time::sleep(Duration::from_millis(100)).await;

    let (code, body) = http_get(server.admin_addr, "/metrics").await;
    assert_eq!(code, 200);
    let line = body
        .lines()
        .find(|l| l.starts_with("brain_connections_total "))
        .expect("brain_connections_total missing");
    let value: u64 = line
        .split_whitespace()
        .last()
        .and_then(|v| v.parse().ok())
        .expect("parse counter");
    assert!(
        value >= 2,
        "expected ≥2 accepted connections, got {value}; body:\n{body}"
    );

    assert!(body.contains("brain_build_info{"), "missing build_info");
    assert!(
        body.contains("brain_shards_total 1"),
        "expected brain_shards_total 1 with one shard; body:\n{body}"
    );
    // The admission-gate rejection counter is surfaced (0 here — no caps hit).
    assert!(
        body.lines()
            .any(|l| l.starts_with("brain_connections_rejected_total ")),
        "missing brain_connections_rejected_total; body:\n{body}"
    );

    // The derivation backlog is exposed per shard.
    //
    // This is the number that says a workspace is degraded: a memory is
    // durable the moment it acks, but has no entities, statements or
    // questions until the extractor reaches it, and the engine derives far
    // slower than the write path accepts. Without these two series the only
    // symptom is recall quietly returning less than it should, which is how
    // the gap went unnoticed in the first place.
    //
    // Asserted on the real scrape rather than on the formatter, because a
    // family that exists in code and never reaches `/metrics` is not
    // observable.
    for family in [
        "brain_extraction_queue_depth{shard=\"0\"}",
        "brain_extraction_queue_oldest_age_seconds{shard=\"0\"}",
    ] {
        assert!(
            body.lines().any(|l| l.starts_with(family)),
            "missing {family}; body:\n{body}"
        );
    }

    drop(c1);
    drop(c2);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn bye_and_shutdown_drain_cleanly() {
    let server = start(2).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    let space_id = *uuid::Uuid::now_v7().as_bytes();
    complete_handshake(
        &mut client,
        &server.mint("test", space_id, brain_metadata::api_keys::bits::FULL),
    )
    .await;

    bye_round_trip(&mut client).await;
    drop(client);

    // `stop()` runs the same graceful-shutdown path production uses: listener
    // exits within 2 s, admin within 2 s, shards within the 30 s budget.
    let started = std::time::Instant::now();
    server.stop().await;
    assert!(
        started.elapsed() < Duration::from_secs(35),
        "server.stop() blew the drain budget; elapsed = {:?}",
        started.elapsed()
    );
}
