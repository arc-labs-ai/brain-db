//! Admin memory-restore (`POST /v1/memories/{id}/restore`), end-to-end.
//!
//! The route names a memory by id and its exact space by
//! `?namespace=<name>&space=<32 hex>`. A restore of a soft-forgotten memory
//! makes it active again and reverts the cascade its FORGET applied; a
//! hard-forgotten memory answers `409 hard_forgotten`. A memory outside the
//! named space is `404`, and a request without the full space selector is
//! `400`.

#![cfg(target_os = "linux")]

use std::net::SocketAddr;

use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use brain_protocol::SchemaScope;
use brain_protocol::{
    EncodeRequest, EntityCreateRequest, EvidenceRefWire, ForgetMode, ForgetRequest,
    StatementCreateRequest, StatementGetRequest, StatementKindWire, StatementObjectWire,
};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::{start, start_with_real_keystore, Server};

const FLAG_EOS: u8 = 1 << 7;
const ADMIN_TOKEN: &str = "test-admin-token";
/// `Person`'s entity-type id: the first type of the fixture vocabulary each
/// test declares on a fresh store.
const PERSON_TYPE_ID: u32 = 1;
/// The Fact predicate the fixture statements claim, declared in the
/// caller's space.
const FACTS: &str =
    "namespace test\ndefine predicate knows {\n    kind: Fact\n    object: Any\n}\n";

async fn read_one_frame<S>(stream: &mut S) -> Frame
where
    S: tokio::io::AsyncRead + Unpin,
{
    let mut header = [0u8; brain_protocol::HEADER_SIZE];
    stream.read_exact(&mut header).await.expect("header");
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

async fn round_trip(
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
    let resp_opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("opcode"),
        support_harness::operation_response(&resp.payload),
    )
    .expect("decode resp");
    (resp_opcode, body)
}

async fn handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "admin-restore".into(),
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
    assert_eq!(
        read_one_frame(client).await.header.opcode_u16(),
        Opcode::Welcome.as_u16()
    );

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
    assert_eq!(
        read_one_frame(client).await.header.opcode_u16(),
        Opcode::AuthOk.as_u16()
    );
}

/// Create the authenticated caller's space; every memory operation runs in it.
async fn create_space(client: &mut TcpStream, stream_id: u32) {
    let req = SpaceCreateRequest {
        metadata: None,
        act_as: None,
        extraction: brain_protocol::ExtractionMode::Enabled,
    };
    let (op, body) = round_trip(client, stream_id, RequestBody::SpaceCreate(req)).await;
    match body {
        ResponseBody::SpaceCreate(r) if op == Opcode::SpaceCreateResp.as_u16() => {
            assert!(r.created, "SPACE_CREATE must publish a fresh space")
        }
        other => panic!("SPACE_CREATE failed: op={op} body={other:?}"),
    }
}

fn prepare_namespace(data_dir: &std::path::Path) {
    let shard_root = data_dir.join("0");
    brain_storage::ensure_dirs(&shard_root).expect("shard directories");
    let db =
        brain_metadata::MetadataDb::open(shard_root.join("metadata.redb")).expect("shard registry");
    let txn = db.write_txn().expect("write namespace");
    brain_metadata::namespace::namespace_intern_or_get(&txn, "test", 1)
        .expect("register test namespace");
    txn.commit().expect("commit namespace");
}

/// Boot one shard on real key material and create the default caller's space.
async fn start_active_space(data_dir: &std::path::Path) -> (Server, TcpStream) {
    prepare_namespace(data_dir);
    let server = start_with_real_keystore(data_dir).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake(&mut client, &server.token).await;
    create_space(&mut client, 97).await;
    let (_, body) = round_trip(
        &mut client,
        95,
        support_harness::fixture_vocabulary_upload("test", SchemaScope::Space, None),
    )
    .await;
    support_harness::assert_vocabulary_declared(&body);
    let (_, body) = round_trip(
        &mut client,
        93,
        RequestBody::SchemaUpload(brain_protocol::SchemaUploadRequest {
            schema_document: FACTS.into(),
            dry_run: false,
            act_as: None,
            scope: SchemaScope::Space,
        }),
    )
    .await;
    assert!(
        matches!(&body, ResponseBody::SchemaUpload(upload) if upload.validation_errors.is_empty()),
        "fact predicate upload failed: {body:?}"
    );
    (server, client)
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
    let (op, body) = round_trip(client, stream_id, RequestBody::Encode(req)).await;
    match body {
        ResponseBody::Encode(r) if op == Opcode::EncodeResp.as_u16() => r.memory_id,
        other => panic!("encode failed: op={op} body={other:?}"),
    }
}

/// FORGET `memory_id`; returns whether it was already forgotten.
async fn forget(client: &mut TcpStream, stream_id: u32, memory_id: u128, mode: ForgetMode) -> bool {
    let req = ForgetRequest {
        memory_id,
        mode,
        txn_id: None,
        act_as: None,
    };
    let (op, body) = round_trip(client, stream_id, RequestBody::Forget(req)).await;
    match body {
        ResponseBody::Forget(r) if op == Opcode::ForgetResp.as_u16() => r.was_already_forgotten,
        other => panic!("forget failed: op={op} body={other:?}"),
    }
}

async fn create_entity(client: &mut TcpStream, stream_id: u32, name: &str) -> [u8; 16] {
    let req = EntityCreateRequest {
        entity_type_id: PERSON_TYPE_ID,
        canonical_name: name.into(),
        aliases: vec![],
        attributes_blob: Vec::new(),
        session_id: 0,
        act_as: None,
    };
    let (op, body) = round_trip(client, stream_id, RequestBody::EntityCreate(req)).await;
    match body {
        ResponseBody::EntityCreate(r) if op == Opcode::EntityCreateResp.as_u16() => r.entity_id,
        other => panic!("entity create failed: op={op} body={other:?}"),
    }
}

/// Create a Fact whose sole evidence is `memory_id`. Returns the statement id.
async fn create_statement_citing(
    client: &mut TcpStream,
    stream_id: u32,
    subject: [u8; 16],
    object: [u8; 16],
    memory_id: u128,
) -> [u8; 16] {
    let req = StatementCreateRequest {
        kind: StatementKindWire::Fact,
        subject,
        predicate: "test:knows".into(),
        object: StatementObjectWire::EntityRef(object),
        confidence: 0.9,
        evidence: EvidenceRefWire::Inline(vec![memory_id.to_be_bytes()]),
        extractor_id: 0,
        valid_from_unix_nanos: 0,
        valid_to_unix_nanos: 0,
        event_at_unix_nanos: 0,
        schema_version: 0,
        session_id: 0,
        act_as: None,
    };
    let (op, body) = round_trip(client, stream_id, RequestBody::StatementCreate(req)).await;
    match body {
        ResponseBody::StatementCreate(r) if op == Opcode::StatementCreateResp.as_u16() => {
            r.statement_id
        }
        other => panic!("statement create failed: op={op} body={other:?}"),
    }
}

async fn statement_tombstoned(client: &mut TcpStream, stream_id: u32, stmt_id: [u8; 16]) -> bool {
    let req = StatementGetRequest {
        statement_id: stmt_id,
        follow_supersession: false,
        act_as: None,
    };
    let (op, body) = round_trip(client, stream_id, RequestBody::StatementGet(req)).await;
    match body {
        ResponseBody::StatementGet(r) if op == Opcode::StatementGetResp.as_u16() => {
            r.statement.tombstoned
        }
        other => panic!("statement get failed: op={op} body={other:?}"),
    }
}

fn hex(bytes: [u8; 16]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn restore_path(memory_id: u128, space: [u8; 16]) -> String {
    format!(
        "/v1/memories/{memory_id}/restore?namespace=test&space={}",
        hex(space)
    )
}

/// Single-shot authed admin POST (empty body). Returns (status, body).
async fn admin_post(addr: SocketAddr, path: &str) -> (u16, String) {
    let mut stream = TcpStream::connect(addr).await.expect("connect admin");
    let req = format!(
        "POST {path} HTTP/1.1\r\nhost: localhost\r\nauthorization: Bearer {ADMIN_TOKEN}\r\ncontent-length: 0\r\nconnection: close\r\n\r\n"
    );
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

/// A soft-forgotten space memory is restored through the admin route: the
/// memory is active again and the statement its FORGET tombstoned is live
/// again. A second restore is an idempotent `already_active`, and the same
/// memory named under another space is `404`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn admin_restore_untombstones_memory_and_reverts_cascade() {
    let data_dir = tempfile::TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;

    let memory_id = encode(&mut client, 1, "Priya works with the platform team").await;
    let priya = create_entity(&mut client, 3, "Priya-restore").await;
    let team = create_entity(&mut client, 5, "Platform-restore").await;
    let stmt_id = create_statement_citing(&mut client, 7, priya, team, memory_id).await;
    assert!(!statement_tombstoned(&mut client, 9, stmt_id).await);

    assert!(!forget(&mut client, 11, memory_id, ForgetMode::Soft).await);
    assert!(
        statement_tombstoned(&mut client, 13, stmt_id).await,
        "the soft FORGET tombstones the statement it alone evidenced"
    );

    let (code, body) = admin_post(server.admin_addr, &restore_path(memory_id, [0x5A; 16])).await;
    assert_eq!(code, 404, "another space does not hold the memory: {body}");
    assert!(body.contains("\"outcome\":\"not_found\""), "body: {body}");

    let (code, body) = admin_post(
        server.admin_addr,
        &restore_path(memory_id, server.default_space),
    )
    .await;
    assert_eq!(code, 200, "restore should succeed: {body}");
    assert!(body.contains("\"outcome\":\"restored\""), "body: {body}");
    assert!(body.contains("\"restored\":true"), "body: {body}");

    assert!(
        !statement_tombstoned(&mut client, 15, stmt_id).await,
        "the restore reverts the statement the FORGET tombstoned"
    );

    let (code, body) = admin_post(
        server.admin_addr,
        &restore_path(memory_id, server.default_space),
    )
    .await;
    assert_eq!(code, 200, "a repeated restore is a no-op: {body}");
    assert!(
        body.contains("\"outcome\":\"already_active\""),
        "body: {body}"
    );

    assert!(
        !forget(&mut client, 17, memory_id, ForgetMode::Soft).await,
        "the restored memory is active, so a new FORGET forgets it"
    );

    server.stop().await;
}

/// A hard-forgotten memory is irreversible: `409 hard_forgotten`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn admin_restore_rejects_hard_forgotten() {
    let data_dir = tempfile::TempDir::new().expect("tmp");
    let (server, mut client) = start_active_space(data_dir.path()).await;

    let memory_id = encode(&mut client, 1, "ephemeral secret").await;
    assert!(!forget(&mut client, 3, memory_id, ForgetMode::Hard).await);

    let (code, body) = admin_post(
        server.admin_addr,
        &restore_path(memory_id, server.default_space),
    )
    .await;
    assert_eq!(code, 409, "hard-forgotten restore should be 409: {body}");
    assert!(
        body.contains("\"outcome\":\"hard_forgotten\""),
        "body: {body}"
    );
    assert!(body.contains("\"restored\":false"), "body: {body}");

    assert!(
        forget(&mut client, 5, memory_id, ForgetMode::Hard).await,
        "the memory stays forgotten"
    );

    server.stop().await;
}

/// An id the space does not hold resolves to 404.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_restore_unknown_memory_is_404() {
    let data_dir = tempfile::TempDir::new().expect("tmp");
    let (server, _client) = start_active_space(data_dir.path()).await;
    let missing = brain_core::MemoryId::pack(1, 9999, 1).raw();
    let (code, body) = admin_post(
        server.admin_addr,
        &restore_path(missing, server.default_space),
    )
    .await;
    assert_eq!(code, 404, "unknown memory restore should be 404: {body}");
    assert!(body.contains("\"outcome\":\"not_found\""), "body: {body}");
    server.stop().await;
}

/// A restore must name its exact space: a missing namespace or space is 400.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn admin_restore_requires_namespace_and_space() {
    let server = start(1).await;
    let some_id = brain_core::MemoryId::pack(0, 1, 1).raw();
    let space = hex(server.default_space);
    for path in [
        format!("/v1/memories/{some_id}/restore"),
        format!("/v1/memories/{some_id}/restore?space={space}"),
        format!("/v1/memories/{some_id}/restore?namespace=test"),
        format!("/v1/memories/{some_id}/restore?namespace=test&space=00ff"),
    ] {
        let (code, body) = admin_post(server.admin_addr, &path).await;
        assert_eq!(code, 400, "{path}: body = {body}");
    }
    server.stop().await;
}
