//! Native TCP RECALL is scoped to one effective space, including in transactions.
//!
//! Each key's space is created before it is written to, as every memory
//! operation requires. The tenants share one shard on real key material, so
//! the isolation asserted is the logical (namespace, space) scope.

#![cfg(target_os = "linux")]

use std::net::SocketAddr;

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthOkPayload, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, RecallRequest, RecallScopeWire, RequestBody, SpaceCreateRequest,
    TxnAbortRequest, TxnBeginRequest,
};
use brain_protocol::envelope::response::{ErrorCodeWire, ErrorResponse, ResponseBody};
use brain_protocol::{ActAs, Frame};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_with_real_keystore;
use tempfile::TempDir;

const FLAG_EOS: u8 = 1 << 7;
const OWNER_BUSY_MAX_RETRIES: u32 = 400;
const OWNER_BUSY_BACKOFF_CAP: std::time::Duration = std::time::Duration::from_millis(100);
/// Even, so a resent request keeps an odd (client-initiated) stream id.
const OWNER_BUSY_STREAM_STEP: u32 = 1_000_000;

// ---------------------------------------------------------------------------
// Wire helpers
// ---------------------------------------------------------------------------

async fn read_one_frame<S>(stream: &mut S) -> Frame
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header read");
    let payload_len = brain_protocol::Header::decode(&header)
        .expect("frame header")
        .payload_len_u32() as usize;
    let mut buf = Vec::with_capacity(brain_protocol::HEADER_SIZE + payload_len);
    buf.extend_from_slice(&header);
    if payload_len > 0 {
        buf.resize(brain_protocol::HEADER_SIZE + payload_len, 0);
        stream
            .read_exact(&mut buf[brain_protocol::HEADER_SIZE..])
            .await
            .expect("payload read");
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

async fn round_trip_once(
    client: &mut TcpStream,
    stream_id: u32,
    req: RequestBody,
) -> (u16, ResponseBody) {
    let opcode = req.opcode().as_u16();
    send_frame(
        client,
        Frame::new(
            opcode,
            FLAG_EOS,
            stream_id,
            support_harness::operation_payload(&req, None),
        ),
    )
    .await;
    let resp = read_one_frame(client).await;
    assert_eq!(resp.header.stream_id_u32(), stream_id);
    assert_ne!(
        resp.header.flags_u8() & FLAG_EOS,
        0,
        "expected a terminal response"
    );
    let resp_opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        support_harness::operation_response(&resp.payload),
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
                    && error.code == brain_protocol::shared::enums::ErrorCodeWire::Overloaded =>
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

async fn handshake_authok(client: &mut TcpStream, token: &[u8]) -> AuthOkPayload {
    let hello = HelloPayload {
        client_id: "space-recall-tester".into(),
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
    assert_eq!(
        auth_ok.header.opcode_u16(),
        Opcode::AuthOk.as_u16(),
        "expected AuthOk, got 0x{:04x}",
        auth_ok.header.opcode_u16()
    );
    AuthOkPayload::decode(&auth_ok.payload).expect("decode AuthOk")
}

/// Create the space this connection's key is bound to.
async fn create_space(client: &mut TcpStream, stream_id: u32) {
    let response = round_trip(
        client,
        stream_id,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Enabled,
        }),
    )
    .await;
    assert!(
        matches!(&response, (opcode, ResponseBody::SpaceCreate(created))
            if *opcode == Opcode::SpaceCreateResp.as_u16() && created.created),
        "SPACE_CREATE failed: {response:?}"
    );
}

async fn encode(client: &mut TcpStream, stream_id: u32, text: &str) -> u128 {
    let req = EncodeRequest {
        text: text.into(),
        session_id: 0,
        txn_id: None,
        source_context: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Encode(req)).await;
    match body {
        ResponseBody::Encode(r) if opcode == Opcode::EncodeResp.as_u16() => r.memory_id,
        other => panic!("encode failed: opcode={opcode} body={other:?}"),
    }
}

fn recall_request(cue: &str, scope: RecallScopeWire) -> RecallRequest {
    RecallRequest {
        scope,
        trace: false,
        cue_text: cue.into(),
        subject_name: String::new(),
        max_results: 20,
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
        include_text: true,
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

async fn seed(addr: SocketAddr, token: &[u8], text: &str) -> (TcpStream, AuthOkPayload, u128) {
    let mut client = TcpStream::connect(addr).await.expect("connect");
    let auth = handshake_authok(&mut client, token).await;
    create_space(&mut client, 99).await;
    let memory_id = encode(&mut client, 1, text).await;
    (client, auth, memory_id)
}

/// Retry while the asynchronous lexical index catches up with the encode ACK.
async fn assert_scoped_recall(
    client: &mut TcpStream,
    mut stream_id: u32,
    auth: &AuthOkPayload,
    expected_id: u128,
    expected_text: &str,
) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(15);
    loop {
        let (opcode, body) = round_trip(
            client,
            stream_id,
            RequestBody::Recall(recall_request(CUE, RecallScopeWire::Space)),
        )
        .await;
        assert_eq!(
            opcode,
            Opcode::RecallResp.as_u16(),
            "recall failed: {body:?}"
        );
        let ResponseBody::Recall(frame) = body else {
            panic!("expected RecallResp");
        };

        assert!(
            frame
                .memories
                .iter()
                .all(|item| item.memory_id == expected_id
                    && item.space_id == auth.space_id
                    && item.text == expected_text),
            "recall exposed a row outside the authenticated space: {:?}",
            frame.memories,
        );
        if !frame.memories.is_empty() {
            assert_eq!(frame.memories.len(), 1);
            return;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "expected the owned memory"
        );
        stream_id += 2;
        tokio::time::sleep(std::time::Duration::from_millis(150)).await;
    }
}

async fn assert_wide_recall_refused(
    client: &mut TcpStream,
    stream_id: u32,
    txn_id: Option<[u8; 16]>,
) {
    let mut req = recall_request(CUE, RecallScopeWire::Namespace);
    req.txn_id = txn_id;
    let error = recall_error(client, stream_id, req).await;
    assert_eq!(error.code, ErrorCodeWire::InvalidArgument);
    assert_eq!(error.message, "recall requires exactly one space");
}

async fn recall_error(client: &mut TcpStream, stream_id: u32, req: RecallRequest) -> ErrorResponse {
    let (opcode, body) = round_trip(client, stream_id, RequestBody::Recall(req)).await;
    assert_eq!(opcode, Opcode::Error.as_u16());
    let ResponseBody::Error(error) = body else {
        panic!("expected Error, got {body:?}");
    };
    error
}

const CUE: &str = "quarterly vault phrase";

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn wide_recall_refuses_and_single_space_recall_stays_isolated() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = TempDir::new().expect("data dir");
    let server = start_with_real_keystore(data_dir.path()).await;
    let addr = server.data_plane_addr;
    let foreign_namespace = "globex";

    let new_space = || *uuid::Uuid::now_v7().as_bytes();
    let own_space = new_space();
    let acme_key = server.mint_with_may_act(
        "acme",
        own_space,
        bits::FULL | bits::ACT_AS,
        vec!["acme".into()],
    );
    let sibling_key = server.mint("acme", new_space(), bits::FULL);
    let foreign_key = server.mint(foreign_namespace, new_space(), bits::FULL);
    let encode_only_key = server.mint("acme", own_space, bits::ENCODE);

    let own_text = "the quarterly vault phrase is alpha-one";
    let sibling_text = "the quarterly vault phrase is alpha-two";
    let foreign_text = "the quarterly vault phrase is omega";
    let (mut acme, acme_auth, own_id) = seed(addr, &acme_key, own_text).await;
    let (mut sibling, sibling_auth, sibling_id) = seed(addr, &sibling_key, sibling_text).await;
    let (mut foreign, foreign_auth, foreign_id) = seed(addr, &foreign_key, foreign_text).await;

    assert_eq!(acme_auth.namespace, "acme");
    assert_eq!(sibling_auth.namespace, acme_auth.namespace);
    assert_ne!(sibling_auth.space_id, acme_auth.space_id);
    assert_eq!(sibling_auth.bound_shard_id, acme_auth.bound_shard_id);
    assert_eq!(foreign_auth.namespace, foreign_namespace);

    assert_scoped_recall(&mut sibling, 3, &sibling_auth, sibling_id, sibling_text).await;
    assert_scoped_recall(&mut foreign, 3, &foreign_auth, foreign_id, foreign_text).await;

    let mut encode_only = TcpStream::connect(addr).await.expect("connect ENCODE key");
    let encode_only_auth = handshake_authok(&mut encode_only, &encode_only_key).await;
    assert_eq!(encode_only_auth.space_id, acme_auth.space_id);
    for (stream_id, scope) in [(1, RecallScopeWire::Namespace), (3, RecallScopeWire::Space)] {
        let error = recall_error(&mut encode_only, stream_id, recall_request(CUE, scope)).await;
        assert_eq!(error.code, ErrorCodeWire::PermissionDenied);
    }

    let mut invalid_delegation = recall_request(CUE, RecallScopeWire::Namespace);
    invalid_delegation.act_as = Some(ActAs {
        namespace: "acme".into(),
        space: String::new(),
        subject: "invalid subject".into(),
        grant: bits::RECALL,
    });
    let error = recall_error(&mut acme, 3, invalid_delegation).await;
    assert_eq!(error.code, ErrorCodeWire::ActAsDenied);

    assert_wide_recall_refused(&mut acme, 5, None).await;

    let txn_id = *uuid::Uuid::now_v7().as_bytes();
    let (opcode, body) = round_trip(
        &mut acme,
        7,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16(), "{body:?}");
    assert!(matches!(body, ResponseBody::TxnBegin(reply) if reply.txn_id == txn_id));
    assert_wide_recall_refused(&mut acme, 9, Some(txn_id)).await;

    let (opcode, body) = round_trip(
        &mut acme,
        11,
        RequestBody::TxnAbort(TxnAbortRequest {
            txn_id,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnAbortResp.as_u16(), "{body:?}");
    assert!(matches!(body, ResponseBody::TxnAbort(reply) if reply.txn_id == txn_id));

    assert_scoped_recall(&mut acme, 13, &acme_auth, own_id, own_text).await;

    server.stop().await;
}
