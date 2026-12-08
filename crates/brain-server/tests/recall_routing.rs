//! Retrieval-default RECALL routing.
//!
//! Retrieval is the default for every deployment. These
//! tests pin the three routing outcomes:
//!
//! 1. **Schemaless** — retrieval runs. Encoded memories show up with
//!    `contributing_retrievers` populated by the semantic +
//!    lexical retrievers (graph contributes when substrate edges
//!    are present) and `fused_score > 0`.
//! 2. **Schema declared** — retrieval runs (same path; the schema
//!    is strictness-only, not a retrieval gate).
//! 3. **Txn attached** — the same retrieval pipeline runs over
//!    committed data, then the txn's pending ENCODE buffer is
//!    overlaid on top for read-your-writes. Committed hits carry
//!    `contributing_retrievers` exactly like a non-txn recall; only
//!    the overlaid (not-yet-retrieved) pending writes don't.

#![cfg(target_os = "linux")]

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, RecallRequest, SpaceCreateRequest, TxnBeginRequest,
};
use brain_protocol::envelope::response::{RecallResponseFrame, ResponseBody};
use brain_protocol::Frame;
use brain_protocol::RequestBody;
use brain_protocol::SchemaUploadRequest;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::{start_with_real_keystore, Server};
use tempfile::TempDir;

const FLAG_EOS: u8 = 1 << 7;
const OWNER_BUSY_MAX_RETRIES: u32 = 400;
const OWNER_BUSY_BACKOFF_CAP: std::time::Duration = std::time::Duration::from_millis(100);
/// Even, so a resent request keeps an odd (client-initiated) stream id.
const OWNER_BUSY_STREAM_STEP: u32 = 1_000_000;

// Declares the caller's own namespace ("test", the default token's namespace):
// a caller may only upload schema for its own namespace (tenant binding).
const USER_SCHEMA_V1: &str = "namespace test\n\
                       define entity_type Foo { attributes {} }\n";

// ---------------------------------------------------------------------------
// Wire helpers.
// ---------------------------------------------------------------------------

async fn read_one_frame<S>(stream: &mut S) -> Frame
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header");
    let payload_len = u32::from_be_bytes([0, header[16], header[17], header[18]]) as usize;
    let mut buf = Vec::with_capacity(brain_protocol::HEADER_SIZE + payload_len);
    buf.extend_from_slice(&header);
    if payload_len > 0 {
        buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
            .await
            .expect("payload");
    }
    let (frame, rest) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    debug_assert!(rest.is_empty());
    frame
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn complete_handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "recall-router".into(),
        supported_versions: vec![brain_protocol::VERSION],
        capabilities: HelloCapabilities {
            streaming: true,
            compression_zstd: false,
            server_push: false,
        },
        client_connection_token: None,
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
    let welcome = read_one_frame(client).await;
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
    let auth_ok = read_one_frame(client).await;
    assert_eq!(auth_ok.header.opcode_u16(), Opcode::AuthOk.as_u16());
}

async fn round_trip_once(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    let opcode = req.opcode().as_u16();
    let payload = req.encode();
    send_frame(client, Frame::new(opcode, FLAG_EOS, stream_id, payload)).await;
    let resp = read_one_frame(client).await;
    let resp_opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        &resp.payload,
    )
    .expect("decode resp");
    (resp_opcode, body)
}

/// One request, resent while the space owner answers Overloaded: the owner
/// serves one operation at a time and asks the client to retry. Each resend
/// takes a fresh odd stream id above every id these tests assign.
async fn round_trip(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    let mut attempt_stream_id = stream_id;
    for _ in 0..OWNER_BUSY_MAX_RETRIES {
        match round_trip_once(client, attempt_stream_id, req.clone()).await {
            (opcode, ResponseBody::Error(error))
                if opcode == Opcode::Error.as_u16()
                    && error.code
                        == brain_protocol::shared::enums::ErrorCodeWire::Overloaded as u16 =>
            {
                let hint =
                    std::time::Duration::from_millis(error.retry_after_ms.unwrap_or(50).into());
                tokio::time::sleep(hint.min(OWNER_BUSY_BACKOFF_CAP)).await;
                attempt_stream_id += OWNER_BUSY_STREAM_STEP;
            }
            answer => return answer,
        }
    }
    panic!("the space owner stayed busy through {OWNER_BUSY_MAX_RETRIES} retries");
}

fn recall_request(txn_id: Option<[u8; 16]>) -> RecallRequest {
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
        kind_filter: None,
        salience_floor: 0.0,
        include_edges: false,
        include_graph: false,
        include_text: false,
        request_id: Some(*uuid::Uuid::now_v7().as_bytes()),
        txn_id,
        act_as: None,
        // No shape declared and no cell addressed: the answer is PASSAGES,
        // which is the honest shape for a question the engine was not given an
        // address for. First page, so no claims cursor.
        want: None,
        resolved_cell: None,
        claims_cursor: Vec::new(),
    }
}

async fn create_space(client: &mut TcpStream) {
    let response = round_trip(
        client,
        99,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
        }),
    )
    .await;
    assert!(
        matches!(&response, (opcode, ResponseBody::SpaceCreate(created))
            if *opcode == Opcode::SpaceCreateResp.as_u16() && created.created),
        "SPACE_CREATE failed: {response:?}"
    );
}

/// Boot one shard on real key material and open a connection on the default
/// key with its space created: every memory operation requires a created
/// space.
async fn start_active_space() -> (TempDir, Server, TcpStream) {
    let data_dir = TempDir::new().expect("data dir");
    let server = start_with_real_keystore(data_dir.path()).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;
    create_space(&mut client).await;
    (data_dir, server, client)
}

async fn encode_text(client: &mut TcpStream, stream_id: u32, text: &str) {
    let req = EncodeRequest {
        text: text.into(),
        session_id: 0,
        request_id: *uuid::Uuid::now_v7().as_bytes(),
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Encode(req)).await;
    if opcode != Opcode::EncodeResp.as_u16() {
        panic!("encode failed: opcode={opcode} body={body:?}");
    }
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
        // Client-initiated streams must be odd per spec.
        encode_text(client, 101 + (i as u32) * 2, p).await;
    }
}

fn assert_retrieval(frame: &RecallResponseFrame) {
    assert!(
        !frame.memories.is_empty(),
        "expected retrieval hits, got none"
    );
    let mut any_with_retrievers = false;
    for r in &frame.memories {
        if !r.contributing_retrievers.is_empty() {
            any_with_retrievers = true;
            assert!(
                r.fused_score > 0.0,
                "retrieval hit reports retrievers but fused_score=0",
            );
        }
    }
    assert!(
        any_with_retrievers,
        "at least one hit must report contributing_retrievers on retrieval path",
    );
}

/// Re-issue RECALL until it returns hits or a deadline passes. The lexical
/// lane (tantivy memory_text) is populated by the async text-indexer on a
/// commit cadence, so a recall fired immediately after ENCODE can race ahead
/// of indexing and the read path's structural abstention then drops the
/// unanchored semantic-only hit. Recall is eventually consistent with encode;
/// this polls for that steady state. Each attempt mints a fresh request_id
/// (via `recall_request`) so RECALL idempotency never pins an early empty
/// result.
async fn recall_until_hits(
    client: &mut TcpStream,
    mut stream_id: u32,
    txn: Option<[u8; 16]>,
) -> RecallResponseFrame {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(3);
    loop {
        let (opcode, body) =
            round_trip(client, stream_id, RequestBody::Recall(recall_request(txn))).await;
        assert_eq!(opcode, Opcode::RecallResp.as_u16());
        let frame = match body {
            ResponseBody::Recall(r) => r,
            other => panic!("expected RecallResp, got {other:?}"),
        };
        if !frame.memories.is_empty() || std::time::Instant::now() >= deadline {
            return frame;
        }
        stream_id += 2;
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn recall_without_schema_uses_retrieval_path() {
    let (_data_dir, server, mut client) = start_active_space().await;

    seed_fixture(&mut client).await;

    // No schema, no txn, default strategy → retrieval runs.
    let r = recall_until_hits(&mut client, 1, None).await;
    assert!(r.is_final);
    assert_retrieval(&r);

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn recall_after_schema_upload_uses_retrieval_path() {
    let (_data_dir, server, mut client) = start_active_space().await;

    let (opcode, _body) = round_trip(
        &mut client,
        1,
        RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: USER_SCHEMA_V1.into(),
            dry_run: false,
            allow_breaking: false,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
            scope: brain_protocol::SchemaScope::Namespace,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::SchemaUploadResp.as_u16());

    seed_fixture(&mut client).await;

    let r = recall_until_hits(&mut client, 3, None).await;
    assert!(r.is_final);
    assert_retrieval(&r);

    server.stop().await;
}

#[tokio::test(flavor = "current_thread")]
async fn recall_inside_txn_returns_committed_pipeline_hits() {
    let (_data_dir, server, mut client) = start_active_space().await;

    let (opcode, _body) = round_trip(
        &mut client,
        1,
        RequestBody::SchemaUpload(SchemaUploadRequest {
            schema_document: USER_SCHEMA_V1.into(),
            dry_run: false,
            allow_breaking: false,
            request_id: *uuid::Uuid::now_v7().as_bytes(),
            act_as: None,
            scope: brain_protocol::SchemaScope::Namespace,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::SchemaUploadResp.as_u16());

    seed_fixture(&mut client).await;

    let txn_id = *uuid::Uuid::now_v7().as_bytes();
    let (opcode, _body) = round_trip(
        &mut client,
        3,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16());

    // In-txn recall runs the same pipeline over committed data (the fixture
    // was seeded before the txn began), so hits carry the retrieval signature
    // just like a non-txn recall — and likewise wait for the lexical index.
    let r = recall_until_hits(&mut client, 5, Some(txn_id)).await;
    assert!(r.is_final);
    assert_retrieval(&r);

    server.stop().await;
}

// ---------------------------------------------------------------------------
// E2 — cold-start safety. A retrieval recall against a server with zero
// memories must return an empty result, not an error or a hang. tantivy
// + HNSW have both historically returned errors on cold indexes; the
// retrieval path must surface this as an empty `RecallResp`.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn recall_against_zero_memories_returns_empty_response() {
    let (_data_dir, server, mut client) = start_active_space().await;
    // No seed_fixture: the shard has zero memories encoded.

    let (opcode, body) =
        round_trip(&mut client, 1, RequestBody::Recall(recall_request(None))).await;
    assert_eq!(opcode, Opcode::RecallResp.as_u16());
    match body {
        ResponseBody::Recall(r) => {
            assert!(r.is_final, "cold-start retrieval must mark response final");
            assert!(
                r.memories.is_empty(),
                "zero-memory shard must return an empty result, got {} hits",
                r.memories.len(),
            );
        }
        other => panic!("expected RecallResp, got {other:?}"),
    }

    server.stop().await;
}

// ---------------------------------------------------------------------------
// E3 — Unicode cue text. Both the embedding tokenizer and the tantivy
// analyser have historically truncated multibyte characters on byte
// boundaries instead of code-point boundaries. Encode and recall round
// trips with mixed scripts + emoji must succeed without panic and
// produce non-error responses.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn unicode_cue_text_roundtrips_through_retrieval_recall() {
    let (_data_dir, server, mut client) = start_active_space().await;

    let phrases = [
        "Niraj met Александра in 北京",
        "deploy day on Friday",
        "اللقاء غدا",
    ];
    for (i, p) in phrases.iter().enumerate() {
        encode_text(&mut client, 101 + (i as u32) * 2, p).await;
    }

    // Recall with one of the unicode strings as cue text. The
    // response must be a `RecallResp` (not Error), regardless of
    // hit count — the property under test is "no decode panic /
    // no tokenizer crash", not relevance.
    let mut req = recall_request(None);
    req.cue_text = "Александра 北京".into();
    let (opcode, body) = round_trip(&mut client, 1, RequestBody::Recall(req)).await;
    assert_eq!(opcode, Opcode::RecallResp.as_u16());
    match body {
        ResponseBody::Recall(r) => {
            assert!(r.is_final);
        }
        other => panic!("expected RecallResp, got {other:?}"),
    }

    server.stop().await;
}

// ---------------------------------------------------------------------------
// Txn recall invariant across request shapes. For varied request
// shapes (cue text, top_k, salience floor), an in-txn recall walks the
// same retrieval pipeline as a non-txn recall over the committed
// fixture (the txn buffers no writes here), then overlays its empty
// pending buffer. So whenever a recall returns hits — txn-attached or
// not — at least one carries populated `contributing_retrievers` and a
// non-zero `fused_score`. One shared server across iterations keeps
// wall time bounded; each recall is idempotent given a fresh
// request_id, so reuse is safe.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn txn_recall_invariants_hold_across_request_shapes() {
    use proptest::strategy::{Strategy, ValueTree};
    use proptest::test_runner::{Config, TestRunner};

    let (_data_dir, server, mut client) = start_active_space().await;
    seed_fixture(&mut client).await;

    // 16 cases — heavy fixture (server + handshake reused via
    // outer scope). We can't use TestRunner::run because its `Fn`
    // closure forbids awaits; instead we manually draw value-trees
    // from the strategy and await each round-trip inline.
    let mut runner = TestRunner::new(Config {
        cases: 16,
        ..Config::default()
    });
    let strategy = (
        proptest::collection::vec("[a-z]{1,8}", 1..=20),
        1u32..=10,
        proptest::num::f32::POSITIVE | proptest::num::f32::ZERO,
        proptest::bool::ANY,
    );
    let bounded_strategy = strategy.prop_map(|(tokens, top_k, salience_raw, attach_txn)| {
        let salience = if salience_raw.is_finite() {
            salience_raw.clamp(0.0, 1.0)
        } else {
            0.0
        };
        (tokens.join(" "), top_k, salience, attach_txn)
    });

    let mut sid: u32 = 1001;
    let mut txn_count: usize = 0;
    let mut retrieval_count: usize = 0;
    for _ in 0..16 {
        let tree = bounded_strategy
            .new_tree(&mut runner)
            .expect("strategy must produce a value tree");
        let (cue, top_k, salience, attach_txn) = tree.current();

        let txn_id = if attach_txn {
            let id = *uuid::Uuid::now_v7().as_bytes();
            let (opcode, _body) = round_trip(
                &mut client,
                sid,
                RequestBody::TxnBegin(TxnBeginRequest {
                    txn_id: id,
                    timeout_seconds: 30,
                    act_as: None,
                }),
            )
            .await;
            assert_eq!(opcode, Opcode::TxnBeginResp.as_u16());
            sid += 2;
            Some(id)
        } else {
            None
        };

        let mut req = recall_request(txn_id);
        req.cue_text = cue;
        req.max_results = top_k;
        req.salience_floor = salience;
        let (opcode, body) = round_trip(&mut client, sid, RequestBody::Recall(req)).await;
        sid += 2;
        assert_eq!(
            opcode,
            Opcode::RecallResp.as_u16(),
            "expected RecallResp; got opcode {opcode}",
        );
        match body {
            ResponseBody::Recall(r) => {
                if attach_txn {
                    txn_count += 1;
                } else {
                    retrieval_count += 1;
                }
                // Txn-attached or not, hits come from the same retrieval
                // pipeline over the committed fixture. Empty fixtures or
                // strict salience floors can legitimately return zero
                // hits, so only assert the retrieval shape when there's
                // something to inspect.
                if !r.memories.is_empty() {
                    assert_retrieval(&r);
                }
            }
            other => panic!("expected RecallResp, got {other:?}"),
        }
    }
    assert_eq!(
        txn_count + retrieval_count,
        16,
        "must execute exactly 16 proptest-drawn cases; ran txn={txn_count} retrieval={retrieval_count}",
    );

    server.stop().await;
}
