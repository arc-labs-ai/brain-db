#![cfg(target_os = "linux")]

use brain_metadata::api_keys::bits;
use brain_protocol::codec::opcode::Opcode;
use brain_protocol::connection::handshake::{
    AuthCredentials, AuthMethod, AuthPayload, HelloCapabilities, HelloPayload,
};
use brain_protocol::envelope::request::{
    EncodeRequest, ForgetRequest, RequestBody, SpaceCreateRequest, TxnBeginRequest,
    TxnCommitRequest,
};
use brain_protocol::envelope::response::ResponseBody;
use brain_protocol::{ErrorCodeWire, ForgetMode, Frame};
use brain_server::config;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;

mod support_harness;
use support_harness::start_with_real_keystore;

const FLAG_EOS: u8 = 1 << 7;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn opaque_space_key_commit_retry_returns_durable_receipt() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    seed_test_namespace(data_dir.path());
    let space = [0xD7; 16];
    let server = start_with_real_keystore(data_dir.path()).await;
    let key = server.mint("test", space, bits::FULL);
    let mut writer = TcpStream::connect(server.data_plane_addr).await.unwrap();
    handshake_as(&mut writer, &key).await;
    let (opcode, body) = round_trip(
        &mut writer,
        1,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Disabled,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::SpaceCreateResp.as_u16(), "{body:?}");
    let txn_id = [0xD8; 16];
    let (opcode, body) = round_trip(
        &mut writer,
        3,
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16(), "{body:?}");
    encode_in_transaction(&mut writer, 5, "transaction member", [0xD9; 16], txn_id).await;
    let committed_at = commit_receipt(&mut writer, 7, txn_id, 1).await;
    drop(writer);

    let mut retry = TcpStream::connect(server.data_plane_addr).await.unwrap();
    handshake_as(&mut retry, &key).await;
    assert_eq!(commit_receipt(&mut retry, 1, txn_id, 1).await, committed_at);
    drop(retry);
    server.stop().await;

    let server = start_with_real_keystore(data_dir.path()).await;
    let key = server.mint("test", space, bits::FULL);
    let mut retry = TcpStream::connect(server.data_plane_addr).await.unwrap();
    handshake_as(&mut retry, &key).await;
    assert_eq!(commit_receipt(&mut retry, 1, txn_id, 1).await, committed_at);
    drop(retry);
    server.stop().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn empty_commit_receipt_survives_a_restart() {
    let data_dir = tempfile::tempdir().expect("isolated data directory");
    seed_test_namespace(data_dir.path());
    let space = [0xE1; 16];
    let txn_id = [0xE2; 16];
    let server = start_with_real_keystore(data_dir.path()).await;
    let key = server.mint("test", space, bits::FULL);
    let mut writer = TcpStream::connect(server.data_plane_addr).await.unwrap();
    handshake_as(&mut writer, &key).await;

    let (opcode, body) = round_trip(
        &mut writer,
        1,
        RequestBody::SpaceCreate(SpaceCreateRequest {
            metadata: None,
            act_as: None,
            extraction: brain_protocol::ExtractionMode::Disabled,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::SpaceCreateResp.as_u16(), "{body:?}");

    let (opcode, body) = round_trip(
        &mut writer,
        3,
        (
            RequestBody::Encode(EncodeRequest {
                source_context: None,
                text: "The lease ends in June.".into(),
                session_id: 0,
                txn_id: None,
                act_as: None,
                wait: brain_protocol::WaitMode::Ack,
                allow_duplicates: false,
            }),
            [0xE3; 16],
        ),
    )
    .await;
    assert_eq!(opcode, Opcode::EncodeResp.as_u16(), "{body:?}");
    let ResponseBody::Encode(encoded) = body else {
        panic!("expected ENCODE response, got {body:?}");
    };
    let forget = |txn_id| {
        RequestBody::Forget(ForgetRequest {
            memory_id: encoded.memory_id,
            mode: ForgetMode::Soft,
            txn_id,
            act_as: None,
        })
    };
    let begin = || {
        RequestBody::TxnBegin(TxnBeginRequest {
            txn_id,
            timeout_seconds: 30,
            act_as: None,
        })
    };
    let (opcode, body) = round_trip(&mut writer, 5, (forget(None), [0xE4; 16])).await;
    assert_eq!(opcode, Opcode::ForgetResp.as_u16(), "{body:?}");
    let (opcode, body) = round_trip(&mut writer, 7, begin()).await;
    assert_eq!(opcode, Opcode::TxnBeginResp.as_u16(), "{body:?}");
    let (opcode, body) = round_trip(&mut writer, 9, (forget(Some(txn_id)), [0xE5; 16])).await;
    assert_eq!(opcode, Opcode::ForgetResp.as_u16(), "{body:?}");
    let committed_at = commit_receipt(&mut writer, 11, txn_id, 0).await;
    drop(writer);
    server.stop().await;

    let server = start_with_real_keystore(data_dir.path()).await;
    let key = server.mint("test", space, bits::FULL);
    let mut retry = TcpStream::connect(server.data_plane_addr).await.unwrap();
    handshake_as(&mut retry, &key).await;
    assert_eq!(commit_receipt(&mut retry, 1, txn_id, 0).await, committed_at);
    let (_, body) = round_trip(&mut retry, 3, begin()).await;
    let ResponseBody::Error(error) = body else {
        panic!("expected TXN_BEGIN refusal, got {body:?}");
    };
    assert_eq!(error.code, ErrorCodeWire::InvalidArgument, "{error:?}");
    drop(retry);
    server.stop().await;
}

async fn commit_receipt(
    client: &mut TcpStream,
    stream_id: u32,
    txn_id: [u8; 16],
    operations_applied: u32,
) -> u64 {
    let (opcode, body) = round_trip(
        client,
        stream_id,
        RequestBody::TxnCommit(TxnCommitRequest {
            txn_id,
            act_as: None,
        }),
    )
    .await;
    assert_eq!(opcode, Opcode::TxnCommitResp.as_u16(), "{body:?}");
    let ResponseBody::TxnCommit(receipt) = body else {
        panic!("expected COMMIT receipt, got {body:?}");
    };
    assert_eq!(receipt.txn_id, txn_id);
    assert_eq!(receipt.operations_applied, operations_applied);
    receipt.committed_at_unix_nanos
}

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

struct OperationRequest(RequestBody, Option<[u8; 16]>);

impl From<RequestBody> for OperationRequest {
    fn from(body: RequestBody) -> Self {
        Self(body, None)
    }
}

impl From<(RequestBody, [u8; 16])> for OperationRequest {
    fn from((body, key): (RequestBody, [u8; 16])) -> Self {
        Self(body, Some(key))
    }
}

async fn round_trip(
    client: &mut TcpStream,
    stream_id: u32,
    request: impl Into<OperationRequest>,
) -> (u16, ResponseBody) {
    let OperationRequest(req, key) = request.into();
    let opcode = req.opcode().as_u16();
    send_frame(
        client,
        Frame::new(
            opcode,
            FLAG_EOS,
            stream_id,
            support_harness::operation_payload(&req, key),
        ),
    )
    .await;
    let resp = read_one_frame(client).await;
    let resp_opcode = resp.header.opcode_u16();
    let body = ResponseBody::decode(
        Opcode::from_u16(resp_opcode).expect("known opcode"),
        support_harness::operation_response(&resp.payload),
    )
    .expect("decode resp");
    (resp_opcode, body)
}

/// Handshake presenting `token` (a key minted for a specific space), so each
/// test connection is a distinct, controllable space. Identity is the key.
async fn handshake_as(client: &mut TcpStream, token: &[u8]) {
    let hello = HelloPayload {
        client_id: "isolation-tester".into(),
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
    assert_eq!(auth_ok.header.opcode_u16(), Opcode::AuthOk.as_u16());
}

async fn encode_in_transaction(
    client: &mut TcpStream,
    stream_id: u32,
    text: &str,
    request_id: [u8; 16],
    txn_id: [u8; 16],
) -> (u128, u64) {
    let req = EncodeRequest {
        source_context: None,
        text: text.into(),
        session_id: 0,
        txn_id: Some(txn_id),
        act_as: None,
        wait: brain_protocol::WaitMode::Ack,
        allow_duplicates: false,
    };
    let (opcode, body) =
        round_trip(client, stream_id, (RequestBody::Encode(req), request_id)).await;
    match body {
        ResponseBody::Encode(response) if opcode == Opcode::EncodeResp.as_u16() => {
            (response.memory_id, response.lsn)
        }
        other => panic!("transaction ENCODE failed: opcode={opcode} body={other:?}"),
    }
}

fn seed_test_namespace(data_dir: &std::path::Path) {
    seed_namespaces(data_dir, &["test"]);
}

fn seed_namespaces(data_dir: &std::path::Path, names: &[&str]) {
    let shard_root = data_dir.join("0");
    brain_storage::ensure_dirs(&shard_root).expect("create isolated shard directories");
    let db = brain_metadata::MetadataDb::open(shard_root.join("metadata.redb"))
        .expect("open isolated namespace registry");
    let wtxn = db.write_txn().expect("begin namespace seed");
    let namespaces: Vec<_> = names
        .iter()
        .map(|&name| {
            let namespace = brain_metadata::namespace::namespace_intern_or_get(&wtxn, name, 0)
                .expect("intern fixture namespace");
            (namespace.raw(), name.to_owned())
        })
        .collect();
    wtxn.commit().expect("commit namespace seed");
    brain_storage::NamespaceCatalog::reconcile(&shard_root, &namespaces)
        .expect("publish namespace storage addresses");
}
