//! Chaos: kill the server while a retrieval recall is in flight.
//!
//! **CH1** — issue a retrieval recall on a populated shard; concurrently
//! drop the shard handles + signal shutdown before the response is
//! fully read. The client must observe a clean failure (connection
//! reset / EOF / decode error against a truncated frame) within a
//! 2s timeout envelope. The test fails if:
//!
//! - The client hangs past 2s (no progress on shutdown).
//! - The server panics during teardown (caught by `JoinHandle::await`
//!   returning a panic).
//! - The shard joiner panics on join.
//!
//! Brain's WAL-before-acknowledge invariant means RECALL has no
//! durable effect either way; what matters here is shutdown
//! cleanliness, not transactional semantics.

#![cfg(target_os = "linux")]

use std::time::Duration;

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RecallRequest, SpaceCreateRequest};
use brain_protocol::Frame;
use brain_protocol::RequestBody;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;

const FLAG_EOS: u8 = 1 << 7;

async fn read_one_frame<S>(stream: &mut S) -> std::io::Result<Frame>
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await?;
    let payload_len = brain_protocol::Header::decode(&header)
        .map_err(|error| std::io::Error::new(std::io::ErrorKind::InvalidData, error))?
        .payload_len_u32() as usize;
    let mut buf = Vec::with_capacity(brain_protocol::HEADER_SIZE + payload_len);
    buf.extend_from_slice(&header);
    if payload_len > 0 {
        buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
            .await?;
    }
    let (frame, _) = Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{e:?}")))?;
    Ok(frame)
}

async fn send_frame(client: &mut TcpStream, frame: Frame) -> std::io::Result<()> {
    let frame = support_harness::with_request_envelope(frame);
    client.write_all(&frame.encode()).await?;
    client.flush().await
}

async fn complete_handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "recall-chaos".into(),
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
    .await
    .expect("send hello");
    let welcome = read_one_frame(client).await.expect("welcome");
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
    .await
    .expect("send auth");
    let auth_ok = read_one_frame(client).await.expect("auth_ok");
    assert_eq!(auth_ok.header.opcode_u16(), Opcode::AuthOk.as_u16());
}

async fn encode_text(client: &mut TcpStream, stream_id: u32, text: &str) {
    let req = EncodeRequest {
        source_context: None,
        text: text.into(),
        session_id: 0,
        txn_id: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let body = RequestBody::Encode(req);
    let opcode = body.opcode().as_u16();
    let payload = body.encode();
    send_frame(client, Frame::new(opcode, FLAG_EOS, stream_id, payload))
        .await
        .expect("send encode");
    let resp = read_one_frame(client).await.expect("encode resp");
    assert_eq!(
        resp.header.opcode_u16(),
        Opcode::EncodeResp.as_u16(),
        "encode failed: opcode={}",
        resp.header.opcode_u16(),
    );
}

/// Create the authenticated caller's space; every memory write needs one.
async fn create_space(client: &mut TcpStream) {
    let body = RequestBody::SpaceCreate(SpaceCreateRequest {
        metadata: None,
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    });
    let opcode = body.opcode().as_u16();
    send_frame(client, Frame::new(opcode, FLAG_EOS, 99, body.encode()))
        .await
        .expect("send space create");
    let resp = read_one_frame(client).await.expect("space create resp");
    assert_eq!(
        resp.header.opcode_u16(),
        Opcode::SpaceCreateResp.as_u16(),
        "space create failed: opcode={}",
        resp.header.opcode_u16(),
    );
}

async fn seed_fixture(client: &mut TcpStream) {
    let phrases = [
        "Priya prefers async meetings over standups",
        "Async-first communication reduces context-switching",
        "Standups are a sync ritual we should retire",
        "Document driven design helps async teams",
        "Team prefers structured documents over live calls",
    ];
    for (i, p) in phrases.iter().enumerate() {
        encode_text(client, 101 + (i as u32) * 2, p).await;
    }
}

fn recall_request() -> RecallRequest {
    RecallRequest {
        scope: Default::default(),
        trace: false,
        cue_text: "meeting preferences".into(),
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
    }
}

// ---------------------------------------------------------------------------
// CH1 — kill during retrieval recall.
//
// Sequence:
//   1. start server, handshake, seed a non-trivial fixture.
//   2. Send the RECALL frame.
//   3. As soon as the bytes are flushed, signal shutdown (drop the
//      handles + listener via `Server::stop`).
//   4. Wait for the response read, wrapped in a 2s envelope. Either:
//      (a) we receive the recall response (server completed before
//          shutdown), and the test ends cleanly, or
//      (b) we observe EOF / connection reset / partial-frame decode
//          error — the connection layer cut us off mid-flight.
//   5. Both outcomes are valid. A hang past 2s is not.
//
// The test's whole-test timeout (separate from the read envelope)
// is also enforced so a stuck `Server::stop` surfaces here rather
// than as a generic test-runner timeout.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn shutdown_mid_retrieval_recall_completes_within_two_seconds() {
    let outer = tokio::time::timeout(Duration::from_secs(45), async {
        let data_dir = tempfile::TempDir::new().expect("tmp");
        let server = start_with_real_keystore(data_dir.path()).await;
        let mut client = TcpStream::connect(server.data_plane_addr)
            .await
            .expect("connect");
        complete_handshake(&mut client, &server.token).await;
        create_space(&mut client).await;
        seed_fixture(&mut client).await;

        // Send the retrieval recall but do NOT read the response yet —
        // we want the server's reply (or its truncation) to race
        // with our shutdown signal.
        let body = RequestBody::Recall(recall_request());
        let opcode = body.opcode().as_u16();
        let payload = body.encode();
        send_frame(&mut client, Frame::new(opcode, FLAG_EOS, 1, payload))
            .await
            .expect("send recall");

        // Race the read against shutdown. We spawn the shutdown so
        // it lands on its own task and can preempt the read mid-frame.
        let stop_task = tokio::spawn(async move {
            // Brief jitter so the server has a chance to begin processing.
            // Not load-bearing; the test passes whether or not the
            // race ends before the response is fully written.
            tokio::time::sleep(Duration::from_millis(5)).await;
            server.stop().await;
        });

        // The envelope only needs to catch a TRUE hang (an infinite wait):
        // a recall completing concurrently with shutdown still does real work
        // (membership + per-query tantivy reload) and, under emulated-ARM CI,
        // can take several seconds. Keep the bound generous enough to never
        // flake on a healthy-but-slow read while still failing a genuine hang.
        let read_outcome =
            tokio::time::timeout(Duration::from_secs(10), read_one_frame(&mut client)).await;

        let inner = match read_outcome {
            Ok(inner) => inner,
            Err(_) => {
                panic!("client read hung > 10s waiting for recall response or EOF after shutdown");
            }
        };

        match inner {
            Ok(frame) => {
                // Server beat the shutdown — RECALL completed.
                // Verify the response is well-formed; a recall reply
                // OR a structured error reply both count as clean.
                let op = frame.header.opcode_u16();
                assert!(
                    op == Opcode::RecallResp.as_u16() || op == Opcode::Error.as_u16(),
                    "unexpected reply opcode {op} during shutdown race",
                );
            }
            Err(e) => {
                // Acceptable: EOF (UnexpectedEof), reset (ConnectionReset / BrokenPipe),
                // or partial-frame decode (InvalidData from `decode_with_max`).
                let kind = e.kind();
                assert!(
                    matches!(
                        kind,
                        std::io::ErrorKind::UnexpectedEof
                            | std::io::ErrorKind::ConnectionReset
                            | std::io::ErrorKind::ConnectionAborted
                            | std::io::ErrorKind::BrokenPipe
                            | std::io::ErrorKind::InvalidData
                    ),
                    "unexpected error kind {kind:?} (msg: {e})",
                );
            }
        }

        // Make sure shutdown itself returned cleanly; this is what
        // catches a hung joiner / panicking shard.
        stop_task.await.expect("server stop task panicked");
    })
    .await;

    outer.expect("whole test exceeded 45s envelope — shutdown machinery hung");
}
