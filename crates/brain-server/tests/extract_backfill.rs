//! `POST /v1/extract/backfill` — end-to-end integration.
//!
//! Spawns a 1-shard server, encodes a few memories through the wire
//! protocol, then drives the admin endpoint with each of the three
//! selectors (`?memory=<id>`, `?since=<ts>`, `?all`) on one exact space
//! (`?namespace=<name>&space=<32 hex>`) and asserts the returned
//! `(enqueued, skipped, shards)` triple.
//!
//! The contract verified here is the admin route and the space requeue it
//! drives; derivation itself is `tests/extractor_pipeline.rs`'s job.

#![cfg(target_os = "linux")]

use std::io::{Read, Write};
use std::net::TcpStream as StdTcpStream;
use std::time::Duration;

use brain_core::MemoryId;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RequestBody, SpaceCreateRequest};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use tempfile::TempDir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use uuid::Uuid;

use brain_server::config;

mod support_harness;

use support_harness::{start_in, start_with_real_keystore, Server};

const FLAG_EOS: u8 = 1 << 7;

// ---------------------------------------------------------------------------
// Wire helpers (lifted from extractor_pipeline.rs — same pattern).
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
    let (frame, _) =
        Frame::decode_with_max(&buf, brain_protocol::MAX_PAYLOAD_BYTES as u32).expect("decode");
    frame
}

async fn send_frame(client: &mut TcpStream, frame: Frame) {
    client.write_all(&frame.encode()).await.expect("send");
    client.flush().await.expect("flush");
}

async fn handshake(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "extract-backfill-tester".into(),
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

async fn round_trip(client: &mut TcpStream, stream_id: u32, req: RequestBody) -> ResponseBody {
    let opcode = req.opcode().as_u16();
    let payload = support_harness::operation_payload(&req, None);
    send_frame(client, Frame::new(opcode, FLAG_EOS, stream_id, payload)).await;
    let resp = read_one_frame(client).await;
    let resp_opcode = resp.header.opcode_u16();
    ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        support_harness::operation_response(&resp.payload),
    )
    .expect("decode resp")
}

/// Create the authenticated caller's space; every memory operation runs in it.
async fn create_space(client: &mut TcpStream, stream_id: u32) {
    let req = SpaceCreateRequest {
        metadata: None,
        act_as: None,
    };
    match round_trip(client, stream_id, RequestBody::SpaceCreate(req)).await {
        ResponseBody::SpaceCreate(r) => {
            assert!(r.created, "SPACE_CREATE must publish a fresh space")
        }
        other => panic!("SPACE_CREATE failed: {other:?}"),
    }
}

fn prepare_namespaces(data_dir: &std::path::Path, names: &[&str]) {
    let shard_root = data_dir.join("0");
    brain_storage::ensure_dirs(&shard_root).expect("shard directories");
    let db =
        brain_metadata::MetadataDb::open(shard_root.join("metadata.redb")).expect("shard registry");
    let txn = db.write_txn().expect("write namespace");
    for name in names {
        brain_metadata::namespace::namespace_intern_or_get(&txn, name, 1)
            .expect("register namespace");
    }
    txn.commit().expect("commit namespace");
}

/// Boot one shard on real key material with each named namespace registered.
async fn start_with_namespaces(data_dir: &std::path::Path, names: &[&str]) -> Server {
    prepare_namespaces(data_dir, names);
    start_with_real_keystore(data_dir).await
}

/// Connect as `token` and create that key's space.
async fn connect_active_space(server: &Server, token: &[u8]) -> TcpStream {
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    handshake(&mut client, token).await;
    create_space(&mut client, 97).await;
    client
}

async fn encode_one(client: &mut TcpStream, stream_id: u32, text: &str) -> MemoryId {
    let req = EncodeRequest {
        text: text.into(),
        session_id: 1,
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let resp = round_trip(client, stream_id, RequestBody::Encode(req)).await;
    match resp {
        ResponseBody::Encode(ack) => MemoryId::from(ack.memory_id),
        other => panic!("expected Encode, got {other:?}"),
    }
}

/// Overall budget for an admin response, independent of the per-read
/// socket timeout below. Generous on purpose: this suite runs alongside
/// every other test binary, and a starved executor answering in 15s is a
/// slow server, not a broken one.
const HTTP_READ_DEADLINE: Duration = Duration::from_secs(60);

/// Blocking POST that runs inside a `spawn_blocking`. Returns
/// `(status_code, body_string)`. The admin server uses hyper 1.x but
/// we want to keep the test's HTTP surface tiny (no axum / hyper-client
/// dep), matching the rest of the CLI commands.
fn http_post_no_body(admin_addr: &str, path: &str) -> (u16, String) {
    let mut stream = StdTcpStream::connect_timeout(
        &admin_addr.parse().expect("admin addr"),
        Duration::from_secs(5),
    )
    .expect("connect admin");
    stream
        .set_read_timeout(Some(Duration::from_secs(10)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    // Admin /v1 routes are gated on the operator secret; Config::for_tests
    // sets it to "test-admin-token".
    let req = format!(
        "POST {path} HTTP/1.1\r\nHost: {admin_addr}\r\nContent-Length: 0\r\n\
         Authorization: Bearer test-admin-token\r\n\
         Connection: close\r\nAccept: */*\r\n\r\n",
    );
    stream.write_all(req.as_bytes()).unwrap();
    stream.flush().unwrap();

    // Read to EOF (the request sends `Connection: close`) against an overall
    // deadline rather than a single `read_to_end`.
    //
    // `read_to_end` on a socket carrying `SO_RCVTIMEO` fails the whole call
    // the first time the timeout expires and **discards the bytes already
    // read**, so a slow-but-healthy admin response is indistinguishable from
    // a dead one. On a loaded box that is exactly what happens: the busy
    // executor takes longer than one read timeout to produce the backfill
    // report, the `.unwrap()` panics inside `spawn_blocking`, and the test
    // fails at its `join.unwrap()` with no indication that the server was
    // merely slow. Retrying around a deadline keeps the partial buffer and
    // only gives up when the server has genuinely stopped talking.
    let deadline = std::time::Instant::now() + HTTP_READ_DEADLINE;
    let mut raw = Vec::with_capacity(1024);
    let mut chunk = [0u8; 4096];
    loop {
        match stream.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => raw.extend_from_slice(&chunk[..n]),
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock
                        | std::io::ErrorKind::TimedOut
                        | std::io::ErrorKind::Interrupted
                ) =>
            {
                assert!(
                    std::time::Instant::now() < deadline,
                    "admin {path} produced no response within {HTTP_READ_DEADLINE:?} \
                     ({} bytes buffered)",
                    raw.len(),
                );
            }
            Err(e) => panic!("admin {path} read failed after {} bytes: {e}", raw.len()),
        }
    }
    let split = raw
        .windows(4)
        .position(|w| w == b"\r\n\r\n")
        .unwrap_or_else(|| {
            panic!(
                "admin {path} response has no header/body delimiter ({} bytes): {:?}",
                raw.len(),
                String::from_utf8_lossy(&raw[..raw.len().min(256)]),
            )
        });
    let head = std::str::from_utf8(&raw[..split]).unwrap();
    let status: u16 = head
        .lines()
        .next()
        .unwrap()
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    let body = String::from_utf8_lossy(&raw[split + 4..]).to_string();
    (status, body)
}

fn hex(bytes: [u8; 16]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

/// The backfill path for `selector` on the default caller's space.
fn backfill_path(server: &Server, selector: &str) -> String {
    format!(
        "/v1/extract/backfill?{selector}&namespace=test&space={}",
        hex(server.default_space)
    )
}

// ---------------------------------------------------------------------------
// Tests.
// ---------------------------------------------------------------------------

/// Encode three memories, then POST `?all` and assert the report shape
/// + that the handler walked all three rows.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backfill_all_enqueues_every_memory() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = TempDir::new().expect("tmp");
    let server = start_with_namespaces(data_dir.path(), &["test"]).await;
    let mut client = connect_active_space(&server, &server.token).await;

    // Client op streams must be non-zero and ODD (1, 3, 5…).
    let _ = encode_one(&mut client, 1, "alpha memory one").await;
    let _ = encode_one(&mut client, 3, "beta memory two").await;
    let _ = encode_one(&mut client, 5, "gamma memory three").await;

    let admin_addr = server.admin_addr.to_string();
    let path = backfill_path(&server, "all");
    let (status, body) = tokio::task::spawn_blocking(move || http_post_no_body(&admin_addr, &path))
        .await
        .unwrap();
    assert_eq!(status, 200, "expected 200, got {status}: {body}");

    let report: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert_eq!(report["shards"].as_u64(), Some(1), "body = {body}");
    // The sum must hit every active memory the handler walked. The
    // worker may have drained the channel before backfill ran, so
    // we don't pin an exact `enqueued` value — we assert at least
    // the three encodes landed somewhere (enqueued + skipped).
    let enqueued = report["enqueued"].as_u64().expect("enqueued u64");
    let skipped = report["skipped"].as_u64().expect("skipped u64");
    assert!(
        enqueued + skipped >= 3,
        "expected ≥3 rows considered; enqueued={enqueued} skipped={skipped}",
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backfill_since_zero_matches_all_active() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = TempDir::new().expect("tmp");
    let server = start_with_namespaces(data_dir.path(), &["test"]).await;
    let mut client = connect_active_space(&server, &server.token).await;

    let _ = encode_one(&mut client, 1, "alpha").await;
    let _ = encode_one(&mut client, 3, "beta").await;

    let admin_addr = server.admin_addr.to_string();
    let path = backfill_path(&server, "since=0");
    let (status, body) = tokio::task::spawn_blocking(move || http_post_no_body(&admin_addr, &path))
        .await
        .unwrap();
    assert_eq!(status, 200, "body = {body}");

    let report: serde_json::Value = serde_json::from_str(&body).expect("json");
    let enqueued = report["enqueued"].as_u64().unwrap();
    let skipped = report["skipped"].as_u64().unwrap();
    assert!(
        enqueued + skipped >= 2,
        "since=0 must hit every active memory; enqueued={enqueued} skipped={skipped}",
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backfill_memory_id_targets_one_row() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = TempDir::new().expect("tmp");
    let server = start_with_namespaces(data_dir.path(), &["test"]).await;
    let mut client = connect_active_space(&server, &server.token).await;

    let mem = encode_one(&mut client, 1, "single memory body").await;
    let mem_u128: u128 = u128::from_be_bytes(mem.to_be_bytes());

    let admin_addr = server.admin_addr.to_string();
    let path = backfill_path(&server, &format!("memory={mem_u128}"));
    let (status, body) = tokio::task::spawn_blocking(move || http_post_no_body(&admin_addr, &path))
        .await
        .unwrap();
    assert_eq!(status, 200, "body = {body}");

    let report: serde_json::Value = serde_json::from_str(&body).expect("json");
    let enqueued = report["enqueued"].as_u64().unwrap();
    let skipped = report["skipped"].as_u64().unwrap();
    assert_eq!(
        enqueued + skipped,
        1,
        "memory selector must touch exactly one row; enqueued={enqueued} skipped={skipped}",
    );

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backfill_rejects_empty_selector_400() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = TempDir::new().expect("tmp");
    let server = start_in(data_dir.path(), 1).await;

    let admin_addr = server.admin_addr.to_string();
    let (status, body) =
        tokio::task::spawn_blocking(move || http_post_no_body(&admin_addr, "/v1/extract/backfill"))
            .await
            .unwrap();
    assert_eq!(status, 400, "body = {body}");
    assert!(body.contains("missing selector"), "body = {body}");

    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backfill_rejects_conflicting_selectors_400() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = TempDir::new().expect("tmp");
    let server = start_in(data_dir.path(), 1).await;

    let admin_addr = server.admin_addr.to_string();
    let (status, body) = tokio::task::spawn_blocking(move || {
        http_post_no_body(&admin_addr, "/v1/extract/backfill?memory=1&all")
    })
    .await
    .unwrap();
    assert_eq!(status, 400, "body = {body}");
    assert!(body.contains("conflicting"), "body = {body}");

    server.stop().await;
}

/// A backfill names one exact space. A memory is requeued only through the
/// space that holds it: another tenant's memory, the right memory under the
/// wrong namespace or space, a never-interned namespace and a nonexistent id
/// are all an indistinguishable `404`; a request without the full space
/// selector is `400`.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn backfill_is_scoped_to_one_space() {
    support_harness::install_multi_namespace_bounds();
    let data_dir = TempDir::new().expect("tmp");
    let server = start_with_namespaces(data_dir.path(), &["test", "other"]).await;

    // Default harness key → namespace "test", space `default_space`.
    let mut client = connect_active_space(&server, &server.token).await;
    let mine = encode_one(&mut client, 1, "tenant test memory").await;
    let mine = u128::from_be_bytes(mine.to_be_bytes());
    let my_space = hex(server.default_space);

    // A second tenant ("other") with its own space and memory.
    let their_space_bytes = *Uuid::now_v7().as_bytes();
    let other_token = server.mint(
        "other",
        their_space_bytes,
        brain_metadata::api_keys::bits::STANDARD_SPACE,
    );
    let mut other = connect_active_space(&server, &other_token).await;
    let theirs = encode_one(&mut other, 1, "tenant other memory").await;
    let theirs = u128::from_be_bytes(theirs.to_be_bytes());
    let their_space = hex(their_space_bytes);

    let post = |path: String| {
        let admin_addr = server.admin_addr.to_string();
        tokio::task::spawn_blocking(move || http_post_no_body(&admin_addr, &path))
    };
    let considered = |body: &str| {
        let report: serde_json::Value = serde_json::from_str(body).expect("json");
        report["enqueued"].as_u64().unwrap() + report["skipped"].as_u64().unwrap()
    };

    // Each tenant's own space: exactly the one row.
    for path in [
        format!("/v1/extract/backfill?memory={mine}&namespace=test&space={my_space}"),
        format!("/v1/extract/backfill?memory={theirs}&namespace=other&space={their_space}"),
    ] {
        let (status, body) = post(path.clone()).await.unwrap();
        assert_eq!(status, 200, "{path}: body = {body}");
        assert_eq!(considered(&body), 1, "{path}: body = {body}");
    }

    // A space-wide backfill sees only its own space's memories.
    let (status, body) = post(format!(
        "/v1/extract/backfill?all&namespace=test&space={my_space}"
    ))
    .await
    .unwrap();
    assert_eq!(status, 200, "body = {body}");
    assert_eq!(considered(&body), 1, "body = {body}");

    // Another tenant's memory, the right memory under the wrong namespace or
    // space, a never-interned namespace, an uncreated space and a
    // nonexistent id: all 404.
    for path in [
        format!("/v1/extract/backfill?memory={theirs}&namespace=test&space={my_space}"),
        format!("/v1/extract/backfill?memory={mine}&namespace=other&space={my_space}"),
        format!("/v1/extract/backfill?memory={mine}&namespace=test&space={their_space}"),
        format!("/v1/extract/backfill?memory={mine}&namespace=never-seen&space={my_space}"),
        format!(
            "/v1/extract/backfill?all&namespace=test&space={}",
            hex([0x5A; 16])
        ),
        format!(
            "/v1/extract/backfill?memory={}&namespace=test&space={my_space}",
            mine.wrapping_add(1 << 60)
        ),
    ] {
        let (status, body) = post(path.clone()).await.unwrap();
        assert_eq!(status, 404, "{path}: body = {body}");
    }

    // There is no namespace-wide or global form.
    for path in [
        format!("/v1/extract/backfill?memory={mine}"),
        "/v1/extract/backfill?all".to_owned(),
        "/v1/extract/backfill?all&namespace=test".to_owned(),
        format!("/v1/extract/backfill?all&space={my_space}"),
        "/v1/extract/backfill?all&namespace=test&space=00ff".to_owned(),
    ] {
        let (status, body) = post(path.clone()).await.unwrap();
        assert_eq!(status, 400, "{path}: body = {body}");
    }

    server.stop().await;
}
