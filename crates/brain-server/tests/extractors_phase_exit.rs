//! Extractor lifecycle exit integration test.
//!
//! Exercises the extractor lifecycle end-to-end:
//! - System schema seeds `brain.entity_mentions`, `brain.gliner`,
//!   `brain.llm_predicate`.
//! - ENCODE a memory whose text matches the pattern extractor's
//!   initials regex (`A. Cooper`), the one form that tier still carries.
//! - Extraction is async (the per-shard worker drains the queue), so the test
//!   waits on the shard's own admin audit answer and only then shuts down.
//! - Verify the worker wrote a pipeline audit row whose pattern tier RAN and
//!   produced at least one entity.
//! - ENCODE a second memory and confirm it also gets a pipeline audit row.
//!
//! Storage note: the worker records ONE [`ExtractorPipelineAuditEntry`] per
//! memory (via `record_extracted`), aggregating all tiers into per-tier status
//! bytes + a combined item count, AND one per-extractor `ExtractionAudit` row
//! per tier that ran, in the same transaction. The second is what
//! `GET /v1/audit?by=memory` serves, so it is the live signal that an
//! extraction committed.
//!
//! Every one of these rows is written in the transaction that extracted the
//! memory, which is the memory's OWN namespace store under `ns/<id>/`. The
//! shard-root `metadata.redb` holds no audit row, so a read of it reports
//! every row as absent.

#![cfg(target_os = "linux")]

use brain_metadata::{
    pipeline_audit_entry, pipeline_status, tier_status, ExtractorPipelineAuditEntry, MetadataDb,
};
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{EncodeRequest, RequestBody};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::Frame;
use brain_storage::ShardPaths;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

use brain_server::config;

mod support_harness;

use support_harness::start_in;
use tempfile::TempDir;

const FLAG_EOS: u8 = 1 << 7;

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
        client_id: "phase-20-exit".into(),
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

async fn round_trip(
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

fn encode_request(text: &str) -> RequestBody {
    RequestBody::Encode(EncodeRequest {
        text: text.into(),
        session_id: 0,
        request_id: *uuid::Uuid::now_v7().as_bytes(),
        txn_id: None,
        occurred_at_unix_nanos: None,
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    })
}

/// One authenticated admin GET. The operator secret is what `Config::for_tests`
/// sets it to.
async fn admin_get(addr: std::net::SocketAddr, path: &str) -> String {
    let mut stream = TcpStream::connect(addr).await.expect("connect admin");
    let req = format!(
        "GET {path} HTTP/1.1\r\nhost: localhost\r\n\
         authorization: Bearer test-admin-token\r\n\
         connection: close\r\n\r\n",
    );
    stream.write_all(req.as_bytes()).await.expect("send");
    stream.flush().await.expect("flush");
    let mut buf = Vec::new();
    stream.read_to_end(&mut buf).await.expect("read");
    String::from_utf8_lossy(&buf).into_owned()
}

/// Block until the worker has committed an extraction for every id, or the
/// deadline passes.
///
/// Extraction is asynchronous and the audit tables live in the shard's own redb
/// file, which cannot be opened while the shard holds it — so the detailed
/// field assertions have to wait for shutdown. What must NOT wait for a fixed
/// interval is the decision to shut down: a sleep long enough on an idle
/// machine is short under a parallel test sweep, and the test then reads a
/// store the worker had not finished writing. The admin audit route is served
/// by the live shard out of the same stores, so it is the signal that
/// extraction has committed. Returns whether every id was seen.
async fn wait_for_extraction(
    addr: std::net::SocketAddr,
    ids: &[brain_core::MemoryId],
    deadline: std::time::Duration,
) -> bool {
    let until = std::time::Instant::now() + deadline;
    loop {
        let mut all = true;
        for id in ids {
            let hex: String = id
                .to_be_bytes()
                .iter()
                .map(|b| format!("{b:02x}"))
                .collect();
            let body = admin_get(addr, &format!("/v1/audit?by=memory&memory={hex}")).await;
            // An empty page is `"rows":[]`; any committed row opens an object.
            if !body.contains("\"rows\":[{") {
                all = false;
                break;
            }
        }
        if all {
            return true;
        }
        if std::time::Instant::now() >= until {
            return false;
        }
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    }
}

/// Read a memory's pipeline audit row from the store that holds it: the
/// memory's OWN namespace database under `ns/<id>/`, named by the namespace
/// field of its `MemoryId`. The shard-root `metadata.redb` holds the namespace
/// registry and no tenant row, so an audit row is never there and a read of it
/// reports every row as absent.
///
/// MUST be called after `Server::stop()` — redb serialises opens and the shard
/// holds the lock while running.
fn read_pipeline_audit_after_stop(
    shard_root: &std::path::Path,
    memory_id: brain_core::MemoryId,
) -> Option<ExtractorPipelineAuditEntry> {
    let shard = std::sync::Arc::new(
        MetadataDb::open(ShardPaths::at(shard_root).metadata_db())
            .expect("open shard metadata after stop"),
    );
    let stores = brain_planner::executor::context::NamespaceStores::try_new(shard, shard_root)
        .expect("reconcile shard catalog");
    let path = stores
        .catalog()
        .lookup(memory_id.namespace())
        .expect("namespace address")
        .metadata_db();
    let db = MetadataDb::open(&path).expect("open the memory's namespace store after stop");
    let rtxn = db.read_txn().expect("read_txn");
    pipeline_audit_entry(&rtxn, memory_id).expect("pipeline_audit_entry")
}

// ---------------------------------------------------------------------------
// Phase exit lifecycle test.
// ---------------------------------------------------------------------------

#[tokio::test(flavor = "current_thread")]
async fn encode_dispatches_builtin_extractors_and_writes_audit_rows() {
    let data_dir = TempDir::new().expect("tmp");
    let server = start_in(data_dir.path(), 1).await;
    let mut client = TcpStream::connect(server.data_plane_addr)
        .await
        .expect("connect");
    complete_handshake(&mut client, &server.token).await;

    // 1. ENCODE a memory whose text matches the pattern extractor's
    //    initials regex.
    let (opcode, body) = round_trip(
        &mut client,
        1,
        encode_request("A. Cooper attended the planning session"),
    )
    .await;
    assert_eq!(opcode, Opcode::EncodeResp.as_u16());
    let memory_id_bytes = match body {
        ResponseBody::Encode(r) => {
            assert!(!r.was_deduplicated);
            r.memory_id
        }
        other => panic!("expected EncodeResp, got {other:?}"),
    };
    let memory_id = brain_core::MemoryId::from(memory_id_bytes);

    // 2. ENCODE a second memory.
    let (_, body) = round_trip(
        &mut client,
        3,
        encode_request("B. Smith showed up to the meeting"),
    )
    .await;
    let memory2_bytes = match body {
        ResponseBody::Encode(r) => r.memory_id,
        _ => unreachable!(),
    };
    let memory2 = brain_core::MemoryId::from(memory2_bytes);

    // 3. Extraction is asynchronous: ENCODE enqueues the memory, and the
    //    per-shard extractor worker drains the queue on its interval (~1s).
    //    Wait on the shard's own answer that both extractions committed,
    //    then stop and read the pipeline fields off the released store.
    let both = wait_for_extraction(
        server.admin_addr,
        &[memory_id, memory2],
        std::time::Duration::from_secs(60),
    )
    .await;
    server.stop().await;
    assert!(
        both,
        "the extractor worker must commit an extraction for both memories; \
         neither the pipeline audit nor the resolution audit exists until it does",
    );
    let shard_root = data_dir.path().join("0");

    // 4a. Memory 1 — the worker ran every enabled tier and committed one
    //     pipeline audit row. The pattern tier RAN and the deterministic
    //     entity_mentions initials regex matched "A. Cooper", so the combined item
    //     count carries at least one entity. The classifier / llm tiers may
    //     or may not add items depending on which models are present, so we
    //     assert only the deterministic pattern outcome.
    let entry = read_pipeline_audit_after_stop(&shard_root, memory_id)
        .expect("extractor worker must write a pipeline audit row for memory 1");
    assert!(
        matches!(
            entry.status,
            pipeline_status::SUCCESS | pipeline_status::PARTIAL_FAILURE
        ),
        "memory 1 pipeline must reach a committed outcome, got status {} reason {:?}",
        entry.status,
        entry.status_reason,
    );
    assert_eq!(
        entry.tier_pattern,
        tier_status::RAN,
        "pattern tier must have run for memory 1",
    );
    assert!(
        entry.item_counts.entities >= 1,
        "pattern extractor must surface at least one entity for memory 1, got {:?}",
        entry.item_counts,
    );
    assert_eq!(entry.memory_id(), memory_id);

    // Memory 2 — the worker ran for the second encode too, so a pipeline
    //     audit row exists.
    let entry2 = read_pipeline_audit_after_stop(&shard_root, memory2)
        .expect("extractor worker must write a pipeline audit row for memory 2");
    assert_eq!(entry2.memory_id(), memory2);

    drop(data_dir);
}
